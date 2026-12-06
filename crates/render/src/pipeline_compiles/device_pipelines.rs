#[cfg(not(target_arch = "wasm32"))]
use crate::pipeline_cache::DiskPipelineCache;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::OnceLock;

/// Compiled handles and driver data belong to a device. Each renderer keeps its own progress and inputs.
#[derive(Default)]
pub(crate) struct DevicePipelines {
    pub(super) owner: std::sync::OnceLock<wgpu::Device>,
    pub(crate) variants: Arc<crate::gpu_composite::DeviceVariants>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) filters: crate::gpu_neighbourhood::FilterPipelines,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) disk: OnceLock<DiskPipelineCache>,
}
