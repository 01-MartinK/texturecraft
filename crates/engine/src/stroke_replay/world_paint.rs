use serde::{Deserialize, Serialize};
use texturecraft_paint::Stamp;

use crate::stroke_view::StrokeView;

use super::{MAX_HIDDEN_MATERIALS, MAX_RECORDED_DABS, MAX_VIEW_SIDE};

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct WorldPaint {
    pub(crate) view: StrokeView,
    pub(crate) dabs: Vec<Stamp>,
    pub(crate) material: usize,
}

impl WorldPaint {
    pub(super) fn valid(&self) -> bool {
        let (width, height) = self.view.size;
        let camera = &self.view.camera;
        (64..=MAX_VIEW_SIDE).contains(&width)
            && (64..=MAX_VIEW_SIDE).contains(&height)
            && camera.eye().is_finite()
            && camera.view_proj(width as f32 / height.max(1) as f32).is_finite()
            && self.view.hidden_count() <= MAX_HIDDEN_MATERIALS
            && !self.dabs.is_empty()
            && self.dabs.len() <= MAX_RECORDED_DABS
            && self.dabs.iter().all(|dab| {
                dab.source.is_none()
                    && dab.center.is_finite()
                    && dab.normal.is_finite()
                    && dab.tangent.is_finite()
                    && dab.bitangent.is_finite()
                    && dab.radius.is_finite()
                    && dab.radius >= 0.0
                    && (0.0..=1.0).contains(&dab.flow)
                    && (0.0..=1.0).contains(&dab.hardness)
                    && (0.05..=4.0).contains(&dab.depth)
                    && dab.world_extent().is_finite()
            })
    }
}
