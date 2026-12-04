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

use crate::brush_device::{BrushSurface, BrushTiles, DeviceStroke};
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
        if let PaintPlacement::World { world } = &self.placement
            && visibility.as_ref().is_none_or(|cached| cached.view != world.view)
        {
            // Release the old depth buffer before rendering the new view
            let previous = visibility.take().map(|cached| (cached.view, cached.bvh));
            let (bvh, depth) = world
                .view
                .visibility(scene.mesh, scene.bvh, previous.as_ref().map(|(view, bvh)| (view.as_ref(), bvh)), scene.depth)
                .map_err(EngineError::Other)?;
            *visibility = Some(ReplayVisibility { view: world.view.clone(), bvh, depth: Arc::new(depth) });
        }

        // The backend is chosen first, so the dabs stream to it a batch at a time and a long
        // stroke never holds all of its dabs at once
        let cached = visibility.as_ref().filter(|_| matches!(self.placement, PaintPlacement::World { .. }));
        let mut painter = self.painter(gbuf, scene, cached)?;
        match &self.placement {
            PaintPlacement::Uv { dabs: Some(dabs), .. } => {
                for batch in dabs.chunks(DABS_PER_BATCH) {
                    if cancelled() {
                        break;
                    }

                    let batch: Vec<UvStamp> = batch.iter().map(|dab| dab.stamp()).collect();
                    painter.paint(self, &mut canvas, gbuf, scene, ReplayDabs::Uv(&batch), &cancelled)?;
                }
            }
            PaintPlacement::Uv { samples, .. } => {
                let mut stroke = UvStrokeState::default();
                let mut pending = Vec::new();
                let mut result = Ok(());
                for &[u, v, pressure] in samples {
                    if cancelled() || result.is_err() {
                        break;
                    }

                    stroke.sample(&self.settings, Vec2::new(u, v), pressure, |batch| {
                        pending.extend_from_slice(batch);
                        if result.is_ok() && pending.len() >= DABS_PER_BATCH && !cancelled() {
                            result = painter.paint(self, &mut canvas, gbuf, scene, ReplayDabs::Uv(&pending), &cancelled);
                            pending.clear();
                        }
                    });
                }
                result?;
                if !cancelled() && !pending.is_empty() {
                    painter.paint(self, &mut canvas, gbuf, scene, ReplayDabs::Uv(&pending), &cancelled)?;
                }
            }
            PaintPlacement::World { world } => {
                for batch in world.dabs.chunks(DABS_PER_BATCH) {
                    if cancelled() {
                        break;
                    }

                    painter.paint(self, &mut canvas, gbuf, scene, ReplayDabs::World(batch, cached), &cancelled)?;
                }
            }
        }
        if progress.cancel.load(Relaxed) {
            return Err(EngineError::Other("Texture set resize was cancelled".into()));
        }
        painter.finish(&mut canvas)?;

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

    /// The brush device's stroke when there is a device that accepts it; otherwise the CPU
    /// repaints the dabs (GPU off or absent, or a refused stroke). A GPU error fails the replay:
    /// the CPU does not repaint it.
    fn painter(&self, gbuf: &Arc<UvGBuffer>, scene: &ReplayScene<'_>, visibility: Option<&ReplayVisibility>) -> Result<ReplayPainter> {
        let Some(brush) = scene.brush else { return Ok(ReplayPainter::Cpu) };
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
        match brush.start(surface) {
            Ok(stroke) => Ok(ReplayPainter::Device { stroke, tiles: BrushTiles::new() }),
            Err(GpuFailure::Refused(_)) => Ok(ReplayPainter::Cpu),
            Err(GpuFailure::Device(error)) => Err(device_failed(error)),
        }
    }
}

/// Dabs per GPU submission (and per generated batch), so a cancel stops between them: the
/// batch a 2D stroke's sampling emits. A working chunk only; a stroke's dabs are not limited.
const DABS_PER_BATCH: usize = crate::uv_stroke_state::UV_STAMP_BATCH;

fn device_failed(error: String) -> EngineError {
    EngineError::Other(format!("The recorded strokes could not be repainted on the GPU: {error}"))
}

/// Where a replay paints its dabs
enum ReplayPainter {
    /// The brush device, with the tiles its dabs touched so far
    Device { stroke: Box<dyn DeviceStroke>, tiles: BrushTiles },
    /// The CPU, one dab at a time
    Cpu,
}

impl ReplayPainter {
    fn paint(
        &mut self,
        paint: &RecordedPaint,
        canvas: &mut StrokeCanvas,
        gbuf: &UvGBuffer,
        scene: &ReplayScene<'_>,
        dabs: ReplayDabs<'_>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<()> {
        match self {
            Self::Device { stroke, tiles } => {
                let touched = match dabs {
                    ReplayDabs::Uv(dabs) => stroke.append_uv(dabs),
                    ReplayDabs::World(dabs, _) => stroke.append_world(dabs, true),
                };
                tiles.extend(touched.map_err(device_failed)?);
            }
            Self::Cpu => {
                let library = paint.settings.library_alpha_image();
                let shape = Shape::new(paint.settings.alpha, None, library.as_deref(), paint.settings.alpha_params);
                match dabs {
                    ReplayDabs::Uv(dabs) => {
                        for dab in dabs {
                            if cancelled() {
                                break;
                            }

                            rasterize_uv(canvas, gbuf, shape, std::slice::from_ref(dab));
                        }
                    }
                    ReplayDabs::World(dabs, visibility) => {
                        let cached = visibility.ok_or_else(|| EngineError::Other("World paint visibility could not be recreated".into()))?;
                        let PaintPlacement::World { world } = &paint.placement else { return Ok(()) };
                        let context = RasterCtx {
                            mesh: scene.mesh,
                            bvh: &cached.bvh,
                            gbuf,
                            material: scene.material,
                            depth: Some(&cached.depth),
                            eye: world.view.camera.eye(),
                            backface_culling: paint.settings.backface_culling,
                            angle_fade: paint.settings.angle_fade,
                            shape,
                        };
                        for dab in dabs {
                            if cancelled() {
                                break;
                            }

                            rasterize(canvas, &context, std::slice::from_ref(dab));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Read the device's coverage into `canvas` (the CPU painted into it directly)
    fn finish(self, canvas: &mut StrokeCanvas) -> Result<()> {
        if let Self::Device { stroke, tiles } = self {
            let alpha = stroke.read_alpha(&tiles).map_err(device_failed)?;
            canvas.dirty = alpha.allocated().collect();
            canvas.alpha = alpha;
        }
        Ok(())
    }
}

/// The dabs a recorded stroke repaints: texture-space dabs, or world dabs seen from its view
enum ReplayDabs<'a> {
    Uv(&'a [UvStamp]),
    World(&'a [Stamp], Option<&'a ReplayVisibility>),
}
