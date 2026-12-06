use std::collections::BTreeSet;
use std::sync::Arc;

use texturecraft_engine::geom::glam::Vec2;

/// Hints change the order of pending GPU material pages, without changing cache validity.
#[derive(Default)]
pub(crate) struct MaterialPriority {
    pub(crate) hover_uv: Option<Vec2>,
    pub(crate) camera_tiles: Arc<BTreeSet<(u32, u32)>>,
    pub(crate) camera_pending: bool,
}

#[cfg(not(target_arch = "wasm32"))]
mod camera;
#[cfg(not(target_arch = "wasm32"))]
pub(super) use camera::camera_tiles;
