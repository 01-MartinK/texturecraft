use std::sync::OnceLock;

use texturecraft_engine::depth_device::DepthDevice;
use texturecraft_engine::geom::{Mesh, OrbitCamera};
use texturecraft_engine::paint::EyeDepth;
use texturecraft_render::gpu_eye_depth::GpuEyeDepth;

use super::egui_wgpu;

/// The viewport's device rasterizing the paint camera's depth, its passes compiled on first use
pub(super) struct ViewportDepthDevice {
    pub(super) render_state: egui_wgpu::RenderState,
    pub(super) passes: OnceLock<GpuEyeDepth>,
}

impl DepthDevice for ViewportDepthDevice {
    fn eye_depth(&self, mesh: &Mesh, camera: &OrbitCamera, size: (u32, u32), record_triangles: bool, include: &dyn Fn(usize) -> bool) -> Result<EyeDepth, String> {
        let device = &self.render_state.device;
        let passes = self.passes.get_or_init(|| GpuEyeDepth::new(device));
        passes.render(device, &self.render_state.queue, mesh, camera, size, record_triangles, include)
    }
}
