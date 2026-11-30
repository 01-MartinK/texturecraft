use super::{Arc, BrushSettings, Bvh, EyeDepth, Mesh, Stencil, TileImage, UvGBuffer};

pub struct BrushSurface {
    pub mesh: Arc<Mesh>,
    pub bvh: Arc<Bvh>,
    pub uv: Arc<UvGBuffer>,
    pub material: usize,
    pub depth: Option<Arc<EyeDepth>>,
    pub settings: BrushSettings,
    pub stencil: Option<Stencil>,
    pub limit: Option<(TileImage, bool)>,
}
