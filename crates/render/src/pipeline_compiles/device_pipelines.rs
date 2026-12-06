#[cfg(not(target_arch = "wasm32"))]
use crate::pipeline_cache::DiskPipelineCache;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::OnceLock;

/// Compiled handles and driver data belong to a device. Each renderer keeps its own progress and inputs.
#[derive(Default)]
pub(crate) struct DevicePipelines {
    pub(crate) owner: std::sync::OnceLock<wgpu::Device>,
    pub(crate) variants: Arc<crate::gpu_composite::DeviceVariants>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) queue: Arc<crate::compile_queue::CompileQueue>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) filters: crate::gpu_neighbourhood::FilterPipelines,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) disk: OnceLock<DiskPipelineCache>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for DevicePipelines {
    fn drop(&mut self) {
        if let Some(cache) = self.disk.get()
            && let Err(error) = cache.save()
        {
            log::warn!("the GPU pipeline cache could not be saved: {error}");
        }
    }
}
