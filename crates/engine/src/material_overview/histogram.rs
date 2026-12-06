use std::sync::atomic::{AtomicBool, Ordering};
use texturecraft_compose::{EffectHistogram, StackKey, ThumbOutput, ThumbPlan, ThumbTarget};
use texturecraft_core::{Channel, ChannelKind, CompareSource, ContentsOffset, EffectKind, LayerId, LayerKind, Project};

use super::{CompositeDevice, CompositeJob, GpuFailure, OverviewSnapshot, Session};

#[derive(Clone, Copy, PartialEq, Eq)]
/// Sampled properties previews. Explicit engine histogram commands retain their original semantics.
pub enum HistogramRequest {
    Levels(LayerId, Channel),
    Compare(LayerId),
}

pub enum PanelHistogram {
    Levels(EffectHistogram),
    Compare([Vec<u32>; 2]),
}

/// What the selected effect actually reads, excluding its own remap and the stages above it.
#[derive(PartialEq)]
pub struct HistogramInput {
    stack: StackKey,
    placement: ContentsOffset,
    compare: Option<(CompareSource, CompareSource, Channel, u32)>,
}

impl HistogramRequest {
    fn effect(self) -> LayerId {
        match self {
            Self::Levels(effect, _) | Self::Compare(effect) => effect,
        }
    }

    /// Whether this effect can supply the visible panel or an explicit Auto action.
    pub fn is_visible(self, session: &Session) -> bool {
        self.visible_owner(session.solo_view().as_ref().unwrap_or(&session.doc.project)).is_some()
    }

    fn visible_owner(self, project: &Project) -> Option<(LayerId, usize, bool)> {
        let (owner, effect) = project.effect(self.effect())?;
        let (ts, mut parent, _) = project.locate(owner)?;
        let layer = project.layers.get(&owner)?;
        let mask = layer.mask.as_ref().filter(|m| m.effects.iter().any(|e| e.id == effect.id));
        if !effect.visible || !layer.visible || mask.is_some_and(|m| !m.enabled) {
            return None;
        }
        while let Some(id) = parent {
            if !project.layers.get(&id)?.visible {
                return None;
            }
            parent = project.locate(id)?.1;
        }
        Some((owner, ts, mask.is_some()))
    }

    /// A bounded overview and the identity of its inputs, only for a visible, enabled effect.
    pub fn snapshot(self, session: &Session) -> Option<(HistogramInput, OverviewSnapshot)> {
        let solo = session.solo_view();
        let project = solo.as_ref().unwrap_or(&session.doc.project);
        let (owner, ts, mask) = self.visible_owner(project)?;
        let (_, effect) = project.effect(self.effect())?;
        let compare = match effect.kind {
            EffectKind::Compare { left, right, channel, value, .. } => {
                Some((left, right, channel, if [left, right].contains(&CompareSource::Constant) { value.to_bits() } else { 0 }))
            }
            EffectKind::Levels(_) => None,
            _ => return None,
        };
        // Single-threaded web builds count between frames on the smaller overview.
        let max_edge = if cfg!(target_arch = "wasm32") { 64 } else { 128 };
        let snap = session.overview_snapshot_with_project(ts, max_edge, solo.unwrap_or_else(|| session.doc.project.clone()))?;
        let mut cut = snap.project.clone();
        let owner_layer = cut.layers.get_mut(&owner)?;
        let stages = if mask { &mut owner_layer.mask.as_mut()?.effects } else { &mut owner_layer.content_effects };
        stages.truncate(stages.iter().position(|e| e.id == self.effect())?);
        stages.retain(|e| e.visible);
        let independent_mask = mask
            && stages.iter().all(|e| !e.kind.reads_stack() && !e.reads(None))
            && compare.is_none_or(|(a, b, _, _)| [a, b].iter().all(|s| matches!(s, CompareSource::ThisMask | CompareSource::Constant)));
        if independent_mask {
            owner_layer.content_effects.clear();
            owner_layer.kind = LayerKind::Paint;
            owner_layer.channels.clear();
        }
        let independent = independent_mask
            || (!mask
                && !owner_layer.reads_stack()
                && !owner_layer.content_effects.iter().any(|e| matches!(e.kind, EffectKind::Filter(texturecraft_core::Filter::EnvironmentLighting { .. }))));
        // The parent placement is a separate input even when surrounding material is irrelevant.
        let placement = cut.contents_around(owner);
        let mut top = owner;
        while let Some((_, Some(group), i)) = cut.locate(top) {
            if let LayerKind::Group { children, .. } = &mut cut.layers.get_mut(&group)?.kind {
                children.truncate(i + 1);
            }
            top = group;
        }
        let (_, _, i) = cut.locate(top)?;
        cut.texture_sets[ts].stack.truncate(i + 1);
        let roots = if independent { std::slice::from_ref(&owner) } else { &cut.texture_sets[ts].stack };
        let stack = StackKey::new(&cut, &snap.pixels, &snap.baked, &snap.images, ts, roots)?;
        Some((HistogramInput { stack, placement, compare }, snap))
    }

    pub fn count(self, snap: &OverviewSnapshot, device: Option<&dyn CompositeDevice>, cancel: &AtomicBool) -> Result<Option<PanelHistogram>, String> {
        if cancel.load(Ordering::Acquire) {
            return Ok(None);
        }
        if let (Self::Levels(effect, channel), Some(device)) = (self, device) {
            let (owner, _) = snap.project.effect(effect).ok_or("missing levels effect")?;
            let mut cut = snap.project.clone();
            let layer = cut.layers.get_mut(&owner).ok_or("missing levels owner")?;
            let output = if let Some((mask, i)) = layer.mask.as_mut().and_then(|m| m.effects.iter().position(|e| e.id == effect).map(|i| (m, i))) {
                mask.effects.truncate(i);
                Some(ThumbOutput::Mask(owner))
            } else {
                let i = layer.content_effects.iter().position(|e| e.id == effect).ok_or("missing content levels")?;
                layer.content_effects.truncate(i);
                // A flat thumbnail would also accumulate any surrounding draws kept for anchor inputs.
                let lights = layer
                    .content_effects
                    .iter()
                    .any(|e| e.visible && matches!(e.kind, EffectKind::Filter(texturecraft_core::Filter::EnvironmentLighting { .. })));
                let plan = ThumbPlan::new(&cut, snap.ts, ThumbTarget::Content { layer: owner, channel });
                plan.filter(|p| {
                    !lights && p.draws_alone(snap.ts) && cut.contents_around(owner) == ContentsOffset::default() && channel.kind() != ChannelKind::NormalMap
                })
                .map(|p| {
                    cut = p.project;
                    p.output
                })
            };
            if let Some(output) = output {
                let job = CompositeJob {
                    project: &cut,
                    ts: snap.ts,
                    pixels: &snap.pixels,
                    mesh: &snap.mesh,
                    gbuf: &snap.gbuf,
                    baked: &snap.baked,
                    images: &snap.images,
                    shift: snap.shift,
                    padding: None,
                    cancel: Some(cancel),
                };
                match device.histogram(&job, output) {
                    Ok(h) => {
                        if crate::log::gpu_diagnostics_enabled() {
                            crate::log::SessionLog::new().performance(format!("Levels histogram GPU: {} covered samples", h.luminance.iter().sum::<u32>()));
                        }
                        return Ok(Some(PanelHistogram::Levels(h)));
                    }
                    Err(GpuFailure::Device(e)) => return Err(e),
                    Err(GpuFailure::Refused(_)) => {}
                }
            }
        }
        if cancel.load(Ordering::Acquire) {
            return Ok(None);
        }
        if crate::log::gpu_diagnostics_enabled() {
            crate::log::SessionLog::new().performance("Properties histogram CPU worker: reduced grid");
        }
        Ok(snap.with_reduced_inputs(|inputs, _| match self {
            Self::Levels(effect, channel) => texturecraft_compose::effect_histogram(inputs, effect, channel, 64).map(PanelHistogram::Levels),
            Self::Compare(effect) => texturecraft_compose::compare_histograms(inputs, effect, 64).map(PanelHistogram::Compare),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use texturecraft_geom::primitives;

    #[test]
    fn only_a_visible_levels_input_changes_the_panel_histogram() {
        let mut s = Session::new_project("Histogram", primitives::plane(1.0, 1), "builtin:plane", None, 512).unwrap();
        let lower = crate::execute(&mut s, "layer.add.fill", &json!({})).unwrap()["layer"].as_u64().unwrap();
        let owner = crate::execute(&mut s, "layer.add.fill", &json!({})).unwrap()["layer"].as_u64().unwrap();
        crate::execute(&mut s, "mask.add.black", &json!({})).unwrap();
        let source = crate::execute(&mut s, "effect.add.generator", &json!({"generator":"position"})).unwrap()["effect"].as_u64().unwrap();
        let levels = crate::execute(&mut s, "effect.add.levels", &json!({"target":"mask"})).unwrap()["effect"].as_u64().unwrap();
        let request = HistogramRequest::Levels(LayerId(levels), Channel::BaseColor);
        let (initial, _) = request.snapshot(&s).unwrap();
        crate::execute(&mut s, "effect.set", &json!({"effect":levels,"gamma":1.5})).unwrap();
        crate::execute(&mut s, "layer.visible", &json!({"layer":lower,"visible":false})).unwrap();
        assert!(request.snapshot(&s).unwrap().0 == initial);
        crate::execute(&mut s, "effect.set", &json!({"effect":source,"offset":0.45})).unwrap();
        assert!(request.snapshot(&s).unwrap().0 != initial);
        for (command, id, field) in [("effect.set", levels, "visible"), ("layer.visible", owner, "visible"), ("mask.toggle", owner, "enabled")] {
            let param = if command == "effect.set" { "effect" } else { "layer" };
            crate::execute(&mut s, command, &json!({(param):id,(field):false})).unwrap();
            assert!(request.snapshot(&s).is_none());
            crate::execute(&mut s, command, &json!({(param):id,(field):true})).unwrap();
            assert!(request.snapshot(&s).is_some());
        }
        crate::execute(&mut s, "layer.visible", &json!({"layer":owner,"visible":false})).unwrap();
        crate::execute(&mut s, "view.solo", &json!({"layer":owner})).unwrap();
        assert!(request.snapshot(&s).is_some(), "solo shows a layer even when its eye is off");
        crate::execute(&mut s, "view.solo", &json!({"layer":owner,"ignoreMask":true})).unwrap();
        assert!(request.snapshot(&s).is_none(), "solo's ignored mask has no histogram");
    }
}
