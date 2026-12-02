use serde::{Deserialize, Serialize};

use super::{MAX_RECORDED_DABS, MAX_SAMPLES_PER_STROKE, RecordedUvDab, UvSample, WORLD_SAMPLE_WEIGHT, WorldPaint, valid_sample};

/// The first archive version stored UV samples directly on the operation.
#[derive(Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub(crate) enum PaintPlacement {
    Uv {
        samples: Vec<UvSample>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dabs: Option<Vec<RecordedUvDab>>,
    },
    World {
        world: WorldPaint,
    },
}

impl PaintPlacement {
    pub(super) fn world_material(&self) -> Option<usize> {
        match self {
            Self::World { world } => Some(world.material),
            Self::Uv { .. } => None,
        }
    }

    /// Weight more expensive world-space coordinates in the archive's aggregate sample limit.
    pub(super) fn sample_weight(&self) -> usize {
        match self {
            Self::Uv { samples, dabs } => samples.len().saturating_add(dabs.as_ref().map_or(0, Vec::len)),
            Self::World { world } => world.dabs.len().saturating_mul(WORLD_SAMPLE_WEIGHT).saturating_add(world.view.hidden_count()),
        }
    }

    pub(super) fn valid(&self) -> bool {
        match self {
            Self::Uv { samples, dabs } => {
                !samples.is_empty()
                    && samples.len() <= MAX_SAMPLES_PER_STROKE
                    && samples.iter().copied().all(valid_sample)
                    && dabs.as_ref().is_none_or(|dabs| !dabs.is_empty() && dabs.len() <= MAX_RECORDED_DABS && dabs.iter().all(RecordedUvDab::valid))
            }
            Self::World { world } => world.valid(),
        }
    }
}
