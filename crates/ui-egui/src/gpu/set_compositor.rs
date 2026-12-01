#[cfg(not(target_arch = "wasm32"))]
use super::{GpuBrushStroke, LiveBrush, LiveBrushTarget, PaintTarget};

use super::{
    Arc, AtomicBool, CompositeKey, CompositeProgram, CompositeRegion, GPU_COMPOSITE_ERROR, LayerId, LitEnvironment, NO_COVERED_TEXELS, Ordering, Session, n_,
    view_project,
};

#[derive(Default)]
pub(super) struct SetCompositor {
    pub(super) current: Option<CompositeKey>,
    pub(super) stroke: Option<u64>,
    pub(super) rejected: Option<(CompositeKey, &'static str)>,
    pub(super) failed_key: Option<CompositeKey>,
    pub(super) failed: Arc<AtomicBool>,
    pub(super) reason: &'static str,
    pub(super) neutral: bool,
    pub(super) logged_status: Option<(&'static str, &'static str)>,
    /// The environment the current program lights with, when it reads it (P6's Baked Lighting
    /// Environment): a turned or changed environment compiles the program again
    pub(super) environment: Option<LitEnvironment>,
    /// The GPU reported the program's pipelines still compiling: keep the last result (no CPU
    /// fallback) and plan the program again
    pub(super) pending: Arc<AtomicBool>,
}

impl SetCompositor {
    pub(super) fn uses_gpu(&self) -> bool {
        self.current.is_some() && !self.failed.load(Ordering::Acquire)
    }

    pub(super) fn plan(
        &mut self,
        session: &Session,
        ts: usize,
        shift: u32,
        global_reason: &'static str,
        mask: Option<LayerId>,
    ) -> Result<Option<CompositeProgram>, &'static str> {
        let cache = session.caches.get(ts).ok_or(n_("The texture set is missing."))?;
        let key = CompositeKey { mesh: session.mesh_id, revision: cache.material_revision, size: cache.size, shift };
        if self.failed.load(Ordering::Acquire) {
            self.failed_key = self.current;
            self.failed = Arc::default();
            self.stroke = None;
        }
        if !global_reason.is_empty() {
            return Err(global_reason);
        }

        if self.failed_key == Some(key) {
            return Err(GPU_COMPOSITE_ERROR);
        }

        if mask.is_none() && cache.dilation.needs_seam_padding() {
            let reason = n_("Padding across UV seams uses CPU compositing.");
            self.rejected = Some((key, reason));
            return Err(reason);
        }

        let edits_view = !session.quick_mask.editing && mask.is_none_or(|id| session.stroke_mask_owner() == Some(session.doc.project.mask_owner(id)));
        let padding = mask.is_none().then(|| cache.dilation.mixed_coverage()).flatten();
        let uncovered = mask.is_none() && !cache.dilation.fully_covered() && padding.is_none();

        // A set fed by another set's stroke that is rejected for its material or coverage shows the stroke on release
        let fed = session.stroke_texture_set() != Some(ts);
        let fed_rejected = fed && (uncovered || self.rejected.is_some_and(|(rejected, _)| rejected == key));
        let stroke = session.pending_display_stroke(ts).filter(|_| edits_view && !fed_rejected);
        if edits_view && session.stroke_texture_set() == Some(ts) && stroke.is_none() {
            return Err(n_("This painting tool uses CPU compositing."));
        }

        if uncovered {
            return Err(NO_COVERED_TEXELS);
        }

        let stroke_id = stroke.map(|(id, _)| id);

        // A program lit by the environment is current only while the environment stays as it was
        let waited = self.pending.swap(false, Ordering::AcqRel);
        let current = self.current == Some(key) && !waited && self.environment.as_ref().is_none_or(|lit| lit.matches(session));
        let unchanged_stroke = self.stroke == stroke_id;
        if current && unchanged_stroke && stroke.is_none_or(|(_, tiles)| tiles.is_empty()) {
            return Ok(None);
        }

        if stroke.is_none()
            && let Some((_, reason)) = self.rejected.filter(|(rejected, _)| *rejected == key)
        {
            return Err(reason);
        }

        let changed_tiles = if current
            && (unchanged_stroke || self.stroke.is_none())
            && let Some((_, tiles)) = stroke
        {
            Some(tiles)
        } else if stroke.is_none()
            // Only over a preview the renderer accepted: a pending one never wrote its tiles
            && !waited
            && let Some(previous_id) = self.stroke
            && let Some(previous) = self.current.filter(|old| old.mesh == key.mesh && old.size == key.size && old.shift == key.shift)
        {
            session.finished_display_stroke(ts, previous_id, previous.revision)
        } else {
            None
        };
        let region = changed_tiles
            .and_then(|tiles| CompositeRegion::from_tiles(tiles.iter().copied()))
            .map(|r| if padding.is_some() { r.expanded(texturecraft_engine::texel::TILE) } else { r });
        if changed_tiles.is_some() && region.is_none() {
            self.current = Some(key);
            self.stroke = stroke_id;
            return Ok(None);
        }

        let preview = stroke.and_then(|_| {
            // Neighbourhood stages can sample uncommitted sparse dabs beyond the output region
            let project = &session.doc.project;
            let anchors = project
                .texture_sets
                .get(ts)
                .is_some_and(|set| project.render_tree(&set.stack).iter().any(|layer| project.layers.get(layer).is_some_and(|layer| layer.reads_anchor())));
            let bounds = if session.device_stroke().is_none() && (anchors || texturecraft_engine::compose::stack_reads_neighbours(project, ts)) {
                None
            } else {
                region.map(|r| r.expanded(texturecraft_engine::texel::TILE).bounds())
            };
            session.display_stroke_pixels(ts, bounds)
        });
        let pixels = preview.as_ref().unwrap_or(&session.doc.pixels);
        #[cfg(not(target_arch = "wasm32"))]
        // The stroke's coverage serves every set it feeds, in the same texels
        let brush = if let Some(brush) = session.device_stroke().filter(|_| stroke.is_some()) {
            let coverage = brush.stroke.as_any().downcast_ref::<GpuBrushStroke>().ok_or(n_("This painting tool uses CPU compositing."))?;
            let target = match brush.target {
                PaintTarget::Layer(layer) if brush.erase => {
                    // The channels the commit erases; their values are unused
                    let channels = texturecraft_engine::paint::commit::commit_channels(&session.doc.pixels, layer, brush.values, true);
                    LiveBrushTarget::Layer { layer, values: channels.into_iter().map(|channel| (channel, [0.0; 3])).collect() }
                }
                PaintTarget::Layer(layer) => LiveBrushTarget::Layer { layer, values: brush.values.clone() },
                PaintTarget::Mask(effect) => LiveBrushTarget::Mask { effect, value: brush.mask_value, image: brush.mask_image.map(str::to_owned) },
            };
            Some(LiveBrush { target, opacity: brush.opacity, erase: brush.erase, alpha: coverage.view(), stencil: coverage.stencil() })
        } else {
            None
        };
        #[cfg(target_arch = "wasm32")]
        let brush = None;
        let project = view_project(session, mask.is_some());
        let program = match mask {
            Some(owner) => CompositeProgram::try_compile_mask_preview(&project, pixels, ts, owner, region, brush),
            None => CompositeProgram::try_compile_with_brush(&project, pixels, ts, region, brush),
        };
        let mut program = match program {
            Ok(program) => program,
            Err(reason) => {
                if stroke_id.is_none() {
                    self.rejected = Some((key, reason));
                }
                return Err(reason);
            }
        };
        if let Some(padding) = padding {
            program.set_coverage(padding, texturecraft_engine::session::DISPLAY_PADDING);
        }
        if let Err(reason) = program.set_surface_inputs(&session.mesh, &cache.gbuf, session.doc.baked.get(&ts)) {
            if stroke_id.is_none() {
                self.rejected = Some((key, reason));
            }
            return Err(reason);
        }

        program.set_tile_images(&session.images);
        self.environment = program.environment().map(|_| LitEnvironment::of(session));
        self.neutral = program.is_neutral();
        if !current {
            self.failed = Arc::default();
        }
        self.current = Some(key);
        self.stroke = stroke_id;
        Ok(Some(program))
    }
}
