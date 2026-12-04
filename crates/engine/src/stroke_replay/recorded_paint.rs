use super::{PaintPlacement, ReplayScene, ReplayVisibility};
use crate::{EngineError, Result, uv_stroke_state::UvStrokeState};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::Ordering::Relaxed},
};
use texturecraft_bake::Progress;
use texturecraft_compose::{MaskGray, PaintTarget, PixelStore};
use texturecraft_core::Channel;
use texturecraft_geom::{UvGBuffer, glam::Vec2};
use texturecraft_paint::{
    BrushSettings, CommitSource, RasterCtx, Shape, Staging, Stamp, StrokeCanvas, UvStamp, commit_layer, commit_mask, rasterize, rasterize_uv,
};

use crate::brush_device::{BrushSurface, BrushTiles};
use crate::gpu_failure::GpuFailure;

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct RecordedPaint {
    pub(crate) settings: Arc<BrushSettings>,
    #[serde(flatten)]
    pub(crate) placement: PaintPlacement,
    pub(crate) values: BTreeMap<Channel, [f32; 3]>,
    pub(crate) mask_value: f32,
    pub(crate) erase: bool,
}

impl RecordedPaint {
    pub(super) fn valid(&self) -> bool {
        self.placement.valid()
            && self.settings.alpha_image.is_none()
            && !self.settings.symmetry.any()
            && *self.settings == self.settings.sanitized()
            && (0.0..=1.0).contains(&self.mask_value)
            && self.values.values().flatten().all(|component| component.is_finite())
    }

    pub(super) fn replay(
        &self,
        target: PaintTarget,
        pixels: &mut PixelStore,
        gbuf: &Arc<UvGBuffer>,
        scene: &ReplayScene<'_>,
        visibility: &mut Option<ReplayVisibility>,
        progress: &Progress,
    ) -> Result<()> {
        let size = (gbuf.width, gbuf.height);
        let mut canvas = StrokeCanvas::new(size.0, size.1).with_stamp_blending(self.settings.stamp_blending);
        let cancelled = || progress.cancel.load(Relaxed);
        let dabs = match &self.placement {
            PaintPlacement::Uv { dabs: Some(dabs), .. } => ReplayDabs::Uv(dabs.iter().map(|dab| dab.stamp()).collect()),
            PaintPlacement::Uv { samples, .. } => {
                let mut stroke = UvStrokeState::default();
                let mut dabs = Vec::new();
                for &[u, v, pressure] in samples {
                    if cancelled() {
                        break;
                    }

                    stroke.sample(&self.settings, Vec2::new(u, v), pressure, |batch| dabs.extend_from_slice(batch));
                }
                ReplayDabs::Uv(dabs)
            }
            PaintPlacement::World { world } => {
                if visibility.as_ref().is_none_or(|cached| cached.view != world.view) {
                    // Release the old depth buffer before rendering the new view
                    let previous = visibility.take().map(|cached| (cached.view, cached.bvh));
                    let (bvh, depth) = world
                        .view
                        .visibility(scene.mesh, scene.bvh, previous.as_ref().map(|(view, bvh)| (view.as_ref(), bvh)), scene.depth)
                        .map_err(EngineError::Other)?;
                    *visibility = Some(ReplayVisibility { view: world.view.clone(), bvh, depth: Arc::new(depth) });
                }

                ReplayDabs::World(&world.dabs)
            }
        };

        let cached = visibility.as_ref().filter(|_| matches!(dabs, ReplayDabs::World(_)));
        if !self.replay_on_device(&mut canvas, &dabs, gbuf, scene, cached, &cancelled)? {
            self.replay_on_cpu(&mut canvas, &dabs, gbuf, scene, cached, &cancelled)?;
        }
        if progress.cancel.load(Relaxed) {
            return Err(EngineError::Other("Texture set resize was cancelled".into()));
        }

        if !canvas.dirty.is_empty() {
            let mut staging = Staging::default();
            let source = CommitSource {
                alpha: &canvas.alpha,
                tiles: &canvas.dirty,
                opacity: self.settings.opacity,
                erase: self.erase,
                per_texel: None,
                carried: None,
                carried_alpha: None,
                carried_mask: None,
            };
            match target {
                PaintTarget::Layer(id) => commit_layer(pixels, id, size, &self.values, source, &mut staging),
                PaintTarget::Mask(id) => commit_mask(pixels, id, size, &MaskGray::Value(self.mask_value), source, &mut staging),
            }
        }

        Ok(())
    }

    /// Repaint the dabs through the brush device. False when there is none or it refuses the
    /// stroke (the CPU repaints it); a GPU error fails the replay: the CPU does not repaint it.
    fn replay_on_device(
        &self,
        canvas: &mut StrokeCanvas,
        dabs: &ReplayDabs<'_>,
        gbuf: &Arc<UvGBuffer>,
        scene: &ReplayScene<'_>,
        visibility: Option<&ReplayVisibility>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<bool> {
        // Dabs per GPU submission, so a cancel stops between them
        const DABS_PER_BATCH: usize = 4096;

        let Some(brush) = scene.brush else { return Ok(false) };
        let surface = BrushSurface {
            mesh: scene.mesh.clone(),
            bvh: visibility.map_or_else(|| scene.bvh.clone(), |cached| cached.bvh.clone()),
            uv: gbuf.clone(),
            material: scene.material,
            depth: visibility.map(|cached| cached.depth.clone()),
            settings: (*self.settings).clone(),
            alpha_image: None,
            stencil: None,
            limit: None,
            clone: None,
            smudge: None,
        };
        let failed = |error: String| EngineError::Other(format!("The recorded strokes could not be repainted on the GPU: {error}"));
        let mut stroke = match brush.start(surface) {
            Ok(stroke) => stroke,
            Err(GpuFailure::Refused(_)) => return Ok(false),
            Err(GpuFailure::Device(error)) => return Err(failed(error)),
        };

        let mut tiles = BrushTiles::new();
        match dabs {
            ReplayDabs::Uv(dabs) => {
                for batch in dabs.chunks(DABS_PER_BATCH) {
                    if cancelled() {
                        break;
                    }

                    tiles.extend(stroke.append_uv(batch).map_err(failed)?);
                }
            }
            ReplayDabs::World(dabs) => {
                for batch in dabs.chunks(DABS_PER_BATCH) {
                    if cancelled() {
                        break;
                    }

                    tiles.extend(stroke.append_world(batch, true).map_err(failed)?);
                }
            }
        }
        if cancelled() {
            return Ok(true);
        }

        let alpha = stroke.read_alpha(&tiles).map_err(failed)?;
        canvas.dirty = alpha.allocated().collect();
        canvas.alpha = alpha;
        Ok(true)
    }

    /// Repaint the dabs on the CPU, one at a time (GPU off or absent, or a refused stroke)
    fn replay_on_cpu(
        &self,
        canvas: &mut StrokeCanvas,
        dabs: &ReplayDabs<'_>,
        gbuf: &UvGBuffer,
        scene: &ReplayScene<'_>,
        visibility: Option<&ReplayVisibility>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<()> {
        let library = self.settings.library_alpha_image();
        let shape = Shape::new(self.settings.alpha, None, library.as_deref(), self.settings.alpha_params);
        match dabs {
            ReplayDabs::Uv(dabs) => {
                for dab in dabs {
                    if cancelled() {
                        break;
                    }

                    rasterize_uv(canvas, gbuf, shape, std::slice::from_ref(dab));
                }
            }
            ReplayDabs::World(dabs) => {
                let cached = visibility.ok_or_else(|| EngineError::Other("World paint visibility could not be recreated".into()))?;
                let PaintPlacement::World { world } = &self.placement else { return Ok(()) };
                let context = RasterCtx {
                    mesh: scene.mesh,
                    bvh: &cached.bvh,
                    gbuf,
                    material: scene.material,
                    depth: Some(&cached.depth),
                    eye: world.view.camera.eye(),
                    backface_culling: self.settings.backface_culling,
                    angle_fade: self.settings.angle_fade,
                    shape,
                };
                for dab in *dabs {
                    if cancelled() {
                        break;
                    }

                    rasterize(canvas, &context, std::slice::from_ref(dab));
                }
            }
        }
        Ok(())
    }
}

/// The dabs a recorded stroke repaints: texture-space dabs, or world dabs seen from its view
enum ReplayDabs<'a> {
    Uv(Vec<UvStamp>),
    World(&'a [Stamp]),
}
