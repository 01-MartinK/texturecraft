//! Ordered paint operations and the raster images they completely describe.

use texturecraft_compose::{PaintTarget, PixelStore};
use texturecraft_core::{Channel, EffectKind, LayerKind, Project};
use texturecraft_geom::glam::Vec2;
use texturecraft_paint::UvStamp;
use texturecraft_texel::{TileIdentity, TileImage};

mod archived_target;
mod fingerprint;
mod journal;
mod paint_placement;
mod recorded_mesh;
mod recorded_paint;
mod recorded_target;
mod recorded_uv_dab;
mod replay_archive;
mod replay_budget;
mod replay_scene;
mod replay_visibility;
mod resize_replays;
mod stroke_replays;
mod target_id;
mod world_paint;

use archived_target::ArchivedTarget;
use fingerprint::{fingerprint, mesh_fingerprint};
use journal::Journal;
pub(crate) use paint_placement::PaintPlacement;
use recorded_mesh::RecordedMesh;
pub(crate) use recorded_paint::RecordedPaint;
use recorded_target::RecordedTarget;
use recorded_uv_dab::RecordedUvDab;
use replay_archive::ReplayArchive;
use replay_budget::ReplayBudget;
pub(crate) use replay_scene::ReplayScene;
use replay_visibility::ReplayVisibility;
pub(crate) use resize_replays::ResizeReplays;
pub(crate) use stroke_replays::StrokeReplays;
use target_id::TargetId;
pub(crate) use world_paint::WorldPaint;

const MAX_SAMPLES_PER_STROKE: usize = 16_384;
const MAX_STROKES: usize = 4_096;
const MAX_SAMPLES: usize = 262_144;
const ARCHIVE_VERSION: u32 = 2;
const MAX_RECORDED_DABS: usize = 16_384;
const WORLD_SAMPLE_WEIGHT: usize = 8;
const MAX_VIEW_SIDE: u32 = 4096;
const MAX_HIDDEN_MATERIALS: usize = 256;
/// Cap work amplified by tiny spacing or very large stamp footprints when resizing from a file.
const MAX_REPLAY_DABS: u64 = 1 << 20;
const MAX_REPLAY_TEXEL_VISITS: u64 = 1 << 28;
/// The set size the texel budget is written for; larger sets get a proportionally larger budget.
const REPLAY_BUDGET_TEXELS: u64 = 2048 * 2048;
const MAX_REPLAY_GEOMETRY_VISITS: u64 = 1 << 23;

type UvSample = [f32; 3];

pub(crate) fn record_sample(placement: &mut Option<PaintPlacement>, uv: Vec2, pressure: f32) {
    let Some(PaintPlacement::Uv { samples, .. }) = placement.as_mut() else { return };
    let sample = [uv.x, uv.y, pressure];
    if samples.len() < MAX_SAMPLES_PER_STROKE && valid_sample(sample) {
        samples.push(sample);
    } else {
        *placement = None;
    }
}

/// Freeze the inputs the rasterizer received, including the chosen angle and per-dab seed.
/// Keep pointer samples as a fallback for older readers and strokes over the dab limit.
pub(crate) fn record_uv_dabs(placement: &mut Option<PaintPlacement>, batch: &[UvStamp]) {
    let Some(PaintPlacement::Uv { dabs, .. }) = placement.as_mut() else { return };
    let Some(recorded) = dabs else { return };
    if batch.len() > MAX_RECORDED_DABS.saturating_sub(recorded.len()) {
        *dabs = None;
        return;
    }

    recorded.extend(batch.iter().map(|dab| RecordedUvDab([dab.center.x, dab.center.y, dab.radius, dab.angle, dab.flow, dab.hardness], dab.seed)));
}

fn valid_sample([u, v, pressure]: UvSample) -> bool {
    (-8.0..=9.0).contains(&u) && (-8.0..=9.0).contains(&v) && (0.0..=1.0).contains(&pressure)
}

fn images(target: PaintTarget, pixels: &PixelStore) -> impl Iterator<Item = (Option<Channel>, &TileImage)> {
    let (layer, mask) = match target {
        PaintTarget::Layer(id) => (Some(id), None),
        PaintTarget::Mask(id) => (None, pixels.masks.get(&id)),
    };
    Channel::ALL.into_iter().filter_map(move |channel| Some((Some(channel), pixels.layer(layer?, channel)?))).chain(mask.map(|image| (None, image)))
}

fn output_of(target: PaintTarget, pixels: &PixelStore) -> Vec<(Option<Channel>, TileIdentity)> {
    images(target, pixels).map(|(channel, img)| (channel, img.identity())).collect()
}

fn set_of(project: &Project, target: PaintTarget) -> Option<usize> {
    let owner = match target {
        PaintTarget::Layer(id) if project.layer(id).is_ok_and(|layer| matches!(layer.kind, LayerKind::Paint)) => id,
        PaintTarget::Layer(id) => match project.effect(id) {
            Some((owner, effect)) if matches!(effect.kind, EffectKind::Paint) && project.layer(owner).ok()?.content_effects.iter().any(|e| e.id == id) => owner,
            _ => return None,
        },
        PaintTarget::Mask(id) => {
            let (owner, effect) = project.effect(id)?;
            if !matches!(effect.kind, EffectKind::Paint) || !project.layer(owner).ok()?.mask.as_ref()?.effects.iter().any(|e| e.id == id) {
                return None;
            }

            owner
        }
    };
    project.locate(owner).map(|(ts, _, _)| ts)
}

fn ordinary_set(project: &Project, target: PaintTarget) -> Option<(usize, usize)> {
    let ts = set_of(project, target)?;
    let set = project.texture_sets.get(ts)?;
    set.uv_tiles.is_empty().then_some((ts, set.material))
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use texturecraft_core::Channel;
    use texturecraft_geom::{glam::Vec2, primitives};

    use texturecraft_paint::Stamp;

    use crate::{Session, execute, stroke_view::StrokeView};

    #[test]
    fn rejected_world_replay_targets_spend_the_planning_allowance() {
        use super::{PaintPlacement, RecordedPaint, ReplayScene, WorldPaint};
        use texturecraft_geom::glam::Vec3;

        const MESH_VERTEX_COUNT: usize = 100_000;
        let mut session = Session::new_project("Replay planning", primitives::plane(1.0, 1), "builtin:plane", None, 128).unwrap();
        std::sync::Arc::make_mut(&mut session.mesh).positions.resize(MESH_VERTEX_COUNT, Vec3::ZERO);
        let view = StrokeView::capture(session.camera, Vec2::splat(128.0), &[]);
        let broad_dab = Stamp {
            center: Vec3::ZERO,
            normal: Vec3::Y,
            tangent: Vec3::X,
            bitangent: Vec3::Z,
            radius: 2.0,
            flow: 1.0,
            hardness: 0.5,
            depth: 1.0,
            seed: 0,
            source: None,
        };
        let narrow_dab = Stamp { center: Vec3::splat(3.0), radius: 0.1, ..broad_dab };
        let rejected_targets = super::MAX_REPLAY_GEOMETRY_VISITS as usize / MESH_VERTEX_COUNT + 1;
        let raster = super::PixelStore::default();

        for index in 0..=rejected_targets {
            execute(&mut session, "layer.add.paint", &json!({})).unwrap();
            let target = super::PaintTarget::Layer(session.selected_layer().unwrap());
            let dabs = if index < rejected_targets { vec![broad_dab; 4] } else { vec![narrow_dab] };
            let placement = PaintPlacement::World { world: WorldPaint { view: view.clone(), dabs, material: 0 } };
            let operation =
                RecordedPaint { settings: texturecraft_paint::BrushSettings::default(), placement, values: Default::default(), mask_value: 1.0, erase: false };
            session.doc.stroke_replays.commit(target, Some(operation), &raster, &raster, &session.mesh, 0);
        }
        assert_eq!(session.doc.stroke_replays.0.targets.len(), rejected_targets + 1);
        let scene = ReplayScene { mesh: &session.mesh, bvh: &session.bvh, material: 0 };
        let progress = texturecraft_bake::Progress::default();

        let plan = session.doc.stroke_replays.prepare_resize(&session.doc.project, &raster, 0, (8192, 8192), &scene, &progress);

        assert_eq!(plan.deferred_count(), rejected_targets + 1, "rejected trial scans still consume the planning allowance");
        assert!(plan.replay.is_empty());
    }

    #[test]
    fn a_mask_stroke_painting_a_mask_image_is_not_recorded() {
        let mut session = Session::new_project("Mask image replay", primitives::plane(1.0, 1), "builtin:plane", None, 128).unwrap();
        execute(&mut session, "layer.add.fill", &json!({"color": [1.0, 0.0, 0.0]})).unwrap();
        execute(&mut session, "mask.add.black", &json!({})).unwrap();
        let records = |session: &mut Session| {
            session.begin_stroke_uv(Vec2::splat(0.5), 1.0).unwrap();
            let recorded = session.stroke.as_ref().is_some_and(|stroke| stroke.replay.is_some());
            session.cancel_stroke();
            recorded
        };
        let grays = crate::formats::gray16_png(2, 2, [0.2, 0.9, 0.5, 0.7].into_iter()).unwrap();
        let image = session.import_resource_bytes("gray.png", grays).unwrap();

        let with_value = records(&mut session);
        execute(&mut session, "tool.material", &json!({"maskImage": image})).unwrap();
        let with_image = records(&mut session);

        assert!(with_value, "a mask stroke painting one gray is recorded");
        assert!(!with_image, "a replay could not repaint the image's gray");
    }

    #[test]
    fn recorded_strokes_survive_save_and_reopen() {
        let mut session = Session::new_project("Saved replay", primitives::plane(1.0, 1), "builtin:plane", None, 128).unwrap();
        execute(&mut session, "layer.add.paint", &json!({})).unwrap();
        execute(&mut session, "tool.material", &json!({"channel": "baseColor", "solo": true, "color": [1.0, 0.0, 0.0]})).unwrap();
        session.begin_stroke_uv(Vec2::splat(0.5), 1.0).unwrap();
        session.end_stroke().unwrap();

        let saved = session.project_file();
        let bytes = crate::formats::save_project_bytes(&saved).unwrap();
        let reopened = Session::from_project_file(crate::formats::load_project_bytes(&bytes).unwrap()).unwrap();

        assert!(saved.stroke_replay.is_some(), "the save carries the recorded stroke");
        assert!(reopened.project_file().stroke_replay.is_some(), "the reopened project still records it");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn rebound_world_strokes_use_the_replacement_archive_fingerprint() {
        use std::sync::Arc;

        let mut session = Session::new_project("Rebound replay", primitives::plane(1.0, 1), "builtin:plane", None, 128).unwrap();
        execute(&mut session, "layer.add.paint", &json!({})).unwrap();
        let viewport = Vec2::splat(500.0);
        session.stroke_points(&[viewport * 0.5], viewport).unwrap();
        let before = session.project_file().stroke_replay.unwrap();
        before.bytes().unwrap();

        let mut replacement = session.mesh.as_ref().clone();
        replacement.normals[0].x = -replacement.normals[0].x;
        let replacement = Arc::new(replacement);
        assert_eq!(replacement, session.mesh, "the signed zero leaves the geometry equal");
        assert_ne!(super::mesh_fingerprint(&replacement), super::mesh_fingerprint(&session.mesh));
        let replays = &mut session.doc.stroke_replays;
        assert!(!replays.discard_for_mesh_change(&session.mesh, &replacement));

        let data = replays.archive(&session.doc.project, &session.doc.pixels, &replacement).unwrap();
        let (_, ignored) = super::StrokeReplays::load(&data, &session.doc.project, &session.doc.pixels, &replacement);

        assert!(!ignored, "the replacement geometry accepts the saved world strokes");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn mesh_replacement_keeps_clipped_raster_pixels_on_resize() {
        let quad = |right: f32| crate::formats::MeshFile {
            name: "quad.obj".into(),
            bytes: format!("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt {right} 0\nvt {right} 1\nvt 0 1\nf 1/1 2/2 3/3 4/4\n").into_bytes(),
            warnings: Vec::new(),
        };
        let mut session = Session::new_project("Replaced UVs", primitives::plane(1.0, 1), "builtin:plane", None, 128).unwrap();
        session.reimport_mesh(Some(quad(0.5)), false).unwrap();
        execute(&mut session, "layer.add.paint", &json!({})).unwrap();
        execute(&mut session, "tool.material", &json!({"channel": "baseColor", "solo": true, "color": [1.0, 0.0, 0.0]})).unwrap();
        execute(&mut session, "tool.brush", &json!({"size": 25})).unwrap();
        session.begin_stroke_uv(Vec2::new(0.49, 0.5), 1.0).unwrap();
        session.end_stroke().unwrap();
        let target = (session.selected_layer().unwrap(), Channel::BaseColor);
        let raster = session.doc.pixels.layers[&target].clone();
        let expected = raster.resampled(256, 256, &crate::layer_ops::empty_texel(Channel::BaseColor));
        assert!(session.project_file().stroke_replay.is_some());

        session.reimport_mesh(Some(quad(0.5)), false).unwrap();
        assert!(session.project_file().stroke_replay.is_some(), "the same UV coverage still supports replay");
        session.reimport_mesh(Some(quad(1.0)), false).unwrap();
        assert_eq!(session.doc.pixels.layers[&target], raster);
        execute(&mut session, "textureSet.resolution", &json!({"resolution": 256})).unwrap();

        assert!(session.doc.pixels.layers[&target] == expected, "new UV coverage must not restore clipped paint");
        assert!(session.project_file().stroke_replay.is_none());
    }

    #[test]
    fn resize_command_reports_paint_targets_resampled_over_budget() {
        let mut session = Session::new_project("Resize replay", primitives::plane(1.0, 1), "builtin:plane", None, 128).unwrap();
        execute(&mut session, "layer.add.paint", &json!({})).unwrap();
        execute(&mut session, "tool.material", &json!({"channel": "baseColor", "solo": true, "color": [1.0, 0.0, 0.0]})).unwrap();
        session.begin_stroke_uv(Vec2::splat(0.5), 1.0).unwrap();
        session.end_stroke().unwrap();
        let small = (session.selected_layer().unwrap(), Channel::BaseColor);
        let empty = crate::layer_ops::empty_texel(Channel::BaseColor);
        let small_resampled = session.doc.pixels.layers[&small].resampled(256, 256, &empty);

        let replayed = execute(&mut session, "textureSet.resolution", &json!({"resolution": 256})).unwrap();
        assert_eq!(replayed, json!({"ts": 0, "resolution": 256, "height": 256, "deferredReplayTargets": 0}));
        assert_ne!(session.doc.pixels.layers[&small], small_resampled);

        execute(&mut session, "layer.add.paint", &json!({})).unwrap();
        execute(&mut session, "tool.brush", &json!({"size": 100, "spacing": 1})).unwrap();
        session.begin_stroke_uv(Vec2::new(0.25, 0.5), 1.0).unwrap();

        // Hundreds of broad dabs exceed the replay budget at 1K
        for x in [0.75, 0.25].into_iter().cycle().take(8) {
            session.continue_stroke_uv(Vec2::new(x, 0.5), 1.0);
        }
        session.end_stroke().unwrap();
        let broad = (session.selected_layer().unwrap(), Channel::BaseColor);
        let broad_resampled = session.doc.pixels.layers[&broad].resampled(1024, 1024, &empty);

        let deferred = execute(&mut session, "textureSet.resolution", &json!({"resolution": 1024})).unwrap();
        assert_eq!(deferred, json!({"ts": 0, "resolution": 1024, "height": 1024, "deferredReplayTargets": 1}));
        assert_eq!(session.doc.pixels.layers[&broad], broad_resampled);
    }

    /// A stroke that replays at 2K replays at 4K too: the budget grows with the set's area
    #[test]
    fn broad_strokes_replay_at_4k_when_they_replay_at_2k() {
        let mut session = Session::new_project("Resize 4K", primitives::plane(1.0, 1), "builtin:plane", None, 128).unwrap();
        execute(&mut session, "layer.add.paint", &json!({})).unwrap();
        execute(&mut session, "tool.brush", &json!({"size": 3, "spacing": 1})).unwrap();
        session.begin_stroke_uv(Vec2::new(0.25, 0.5), 1.0).unwrap();
        for x in [0.75, 0.25].into_iter().cycle().take(8) {
            session.continue_stroke_uv(Vec2::new(x, 0.5), 1.0);
        }
        session.end_stroke().unwrap();

        let at_2k = execute(&mut session, "textureSet.resolution", &json!({"resolution": 2048})).unwrap();
        assert_eq!(at_2k["deferredReplayTargets"], 0);
        let at_4k = execute(&mut session, "textureSet.resolution", &json!({"resolution": 4096})).unwrap();
        assert_eq!(at_4k["deferredReplayTargets"], 0);
    }

    /// A resize that changes only the height of a set replays its recorded strokes too
    #[test]
    fn a_height_only_resize_replays_recorded_strokes() {
        let mut session = Session::new_project("Resize height", primitives::plane(1.0, 1), "builtin:plane", None, 128).unwrap();
        execute(&mut session, "layer.add.paint", &json!({})).unwrap();
        execute(&mut session, "tool.material", &json!({"channel": "baseColor", "solo": true, "color": [1.0, 0.0, 0.0]})).unwrap();
        session.begin_stroke_uv(Vec2::splat(0.5), 1.0).unwrap();
        session.end_stroke().unwrap();
        let painted = (session.selected_layer().unwrap(), Channel::BaseColor);
        let empty = crate::layer_ops::empty_texel(Channel::BaseColor);
        let resampled = session.doc.pixels.layers[&painted].resampled(128, 256, &empty);

        let replayed = execute(&mut session, "textureSet.resolution", &json!({"resolution": 128, "height": 256})).unwrap();
        assert_eq!(replayed, json!({"ts": 0, "resolution": 128, "height": 256, "deferredReplayTargets": 0}));
        let image = &session.doc.pixels.layers[&painted];
        assert_eq!((image.width(), image.height()), (128, 256));
        assert!(*image != resampled, "the stroke is painted again at the new height, not resampled");
    }
}
