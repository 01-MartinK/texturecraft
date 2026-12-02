use std::sync::{Arc, atomic::Ordering::Relaxed};

use texturecraft_bake::Progress;
use texturecraft_compose::{PaintTarget, PixelStore};
use texturecraft_core::Channel;
use texturecraft_geom::UvGBuffer;

use crate::{EngineError, Result};

use super::{RecordedPaint, ReplayScene, StrokeReplays};

#[derive(Default)]
pub(crate) struct ResizeReplays {
    pub(super) replay: Vec<(PaintTarget, Arc<Vec<Arc<RecordedPaint>>>)>,
    pub(super) deferred: Vec<PaintTarget>,
}

impl ResizeReplays {
    pub(crate) fn is_empty(&self) -> bool {
        self.replay.is_empty() && self.deferred.is_empty()
    }

    pub(crate) fn deferred_count(&self) -> usize {
        self.deferred.len()
    }

    pub(crate) fn remove_rasters(&self, pixels: &mut PixelStore) {
        for (target, _) in &self.replay {
            match *target {
                PaintTarget::Layer(id) => {
                    for channel in Channel::ALL {
                        pixels.layers.remove(&(id, channel));
                    }
                }
                PaintTarget::Mask(id) => {
                    pixels.masks.remove(&id);
                }
            }
        }
    }

    pub(crate) fn run(
        self,
        pixels: &mut PixelStore,
        replays: &mut StrokeReplays,
        gbuf: &UvGBuffer,
        scene: &ReplayScene<'_>,
        progress: &Progress,
    ) -> Result<usize> {
        // Keep original operations so resampled targets may replay at a smaller size
        for target in self.deferred {
            replays.finish_replay(target, pixels);
        }
        let total_operations: usize = self.replay.iter().map(|(_, operations)| operations.len()).sum();
        let mut completed = 0;
        let mut visibility = None;
        for (target, operations) in self.replay {
            for operation in operations.iter() {
                if progress.cancel.load(Relaxed) {
                    return Err(EngineError::Other("Texture set resize was cancelled".into()));
                }

                operation.replay(target, pixels, gbuf, scene, &mut visibility, progress)?;
                completed += 1;
                progress.done.store(3_000 + ((completed * 6_000) / total_operations) as u32, Relaxed);
            }
            replays.finish_replay(target, pixels);
        }
        Ok(completed)
    }
}
