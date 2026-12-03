use std::sync::Mutex;

use texturecraft_engine::compose::{DisplayKind, ThumbImage, ThumbOutput};
use texturecraft_engine::composite_device::{CompositeDevice, CompositeJob};
use texturecraft_engine::gpu_failure::GpuFailure;
use texturecraft_render::gpu_preview::{PreviewCompositor, PreviewFailure, PreviewInputs};

use super::{egui_wgpu, wgpu};

/// The viewport's device compositing shelf and orb previews, layer thumbnails and the material
/// overview with a renderer of their own
pub(super) struct PreviewCompositeDevice {
    pub(super) render_state: egui_wgpu::RenderState,
    pub(super) compositor: Mutex<PreviewCompositor>,
}

impl CompositeDevice for PreviewCompositeDevice {
    fn display_maps(&self, job: &CompositeJob, kinds: &[DisplayKind]) -> Result<texturecraft_engine::composite_device::DisplayMaps, GpuFailure> {
        let mut compositor = self.compositor.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        display_maps(&mut compositor, (&self.render_state.device, &self.render_state.queue), job, kinds)
    }

    fn thumbnail(&self, job: &CompositeJob, output: ThumbOutput) -> Result<ThumbImage, GpuFailure> {
        let mut compositor = self.compositor.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        thumbnail(&mut compositor, (&self.render_state.device, &self.render_state.queue), job, output)
    }
}

fn inputs<'a>(job: &CompositeJob<'a>) -> PreviewInputs<'a> {
    let CompositeJob { project, ts, pixels, mesh, gbuf, baked, images, shift } = *job;
    PreviewInputs { project, ts, pixels, mesh, gbuf, baked, images, shift }
}

fn failure(failure: PreviewFailure) -> GpuFailure {
    match failure {
        PreviewFailure::Refused(reason) => GpuFailure::Refused(reason),
        PreviewFailure::Device(error) => GpuFailure::Device(error),
    }
}

/// [`CompositeDevice::display_maps`] on `compositor`
pub(super) fn display_maps(
    compositor: &mut PreviewCompositor,
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    job: &CompositeJob,
    kinds: &[DisplayKind],
) -> Result<texturecraft_engine::composite_device::DisplayMaps, GpuFailure> {
    compositor.display_maps(device, queue, &inputs(job), kinds).map_err(failure)
}

/// [`CompositeDevice::thumbnail`] on `compositor`
pub(super) fn thumbnail(
    compositor: &mut PreviewCompositor,
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    job: &CompositeJob,
    output: ThumbOutput,
) -> Result<ThumbImage, GpuFailure> {
    let (width, height, rgba) = compositor.thumbnail(device, queue, &inputs(job), output).map_err(failure)?;
    Ok(ThumbImage { width, height, rgba })
}
