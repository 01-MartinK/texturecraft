use std::sync::Mutex;

use texturecraft_engine::compose::DisplayKind;
use texturecraft_engine::composite_device::{CompositeDevice, CompositeJob};
use texturecraft_engine::gpu_failure::GpuFailure;
use texturecraft_render::gpu_preview::{PreviewCompositor, PreviewFailure, PreviewInputs};

use super::egui_wgpu;

/// The viewport's device compositing shelf and orb previews with a renderer of their own
pub(super) struct PreviewCompositeDevice {
    pub(super) render_state: egui_wgpu::RenderState,
    pub(super) compositor: Mutex<PreviewCompositor>,
}

impl CompositeDevice for PreviewCompositeDevice {
    fn display_maps(&self, job: &CompositeJob, kinds: &[DisplayKind]) -> Result<Vec<Vec<u8>>, GpuFailure> {
        let CompositeJob { project, ts, pixels, mesh, gbuf, baked, images } = *job;
        let inputs = PreviewInputs { project, ts, pixels, mesh, gbuf, baked, images };
        let mut compositor = self.compositor.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        compositor.display_maps(&self.render_state.device, &self.render_state.queue, &inputs, kinds).map_err(|failure| match failure {
            PreviewFailure::Refused(reason) => GpuFailure::Refused(reason),
            PreviewFailure::Device(error) => GpuFailure::Device(error),
        })
    }
}
