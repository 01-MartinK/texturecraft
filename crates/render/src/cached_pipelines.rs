//! Every TextureCraft compute and render pass uses the cache registered for its actual device.
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Mutex, PoisonError, Weak};

#[cfg(not(target_arch = "wasm32"))]
use crate::pipeline_compiles::DevicePipelines;

#[cfg(not(target_arch = "wasm32"))]
static DEVICES: Mutex<Vec<Weak<DevicePipelines>>> = Mutex::new(Vec::new());

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn register(owner: &Arc<DevicePipelines>, disk: crate::pipeline_cache::DiskPipelineCache) -> bool {
    let mut devices = DEVICES.lock().unwrap_or_else(PoisonError::into_inner);
    devices.retain(|entry| entry.strong_count() > 0);
    if devices.iter().filter_map(Weak::upgrade).any(|entry| entry.owner.get() == owner.owner.get()) || owner.disk.set(disk).is_err() {
        return false;
    }
    devices.push(Arc::downgrade(owner));
    true
}

#[cfg(not(target_arch = "wasm32"))]
fn registered(device: &wgpu::Device) -> Option<Arc<DevicePipelines>> {
    DEVICES.lock().unwrap_or_else(PoisonError::into_inner).iter().filter_map(Weak::upgrade).find(|entry| entry.owner.get() == Some(device))
}

pub(crate) trait CachedPipelines {
    fn cached_compute_pipeline(&self, desc: wgpu::ComputePipelineDescriptor<'_>) -> wgpu::ComputePipeline;
    fn cached_render_pipeline(&self, desc: wgpu::RenderPipelineDescriptor<'_>) -> wgpu::RenderPipeline;
}

impl CachedPipelines for wgpu::Device {
    fn cached_compute_pipeline(&self, desc: wgpu::ComputePipelineDescriptor<'_>) -> wgpu::ComputePipeline {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(owner) = registered(self)
            && let Some(disk) = owner.disk.get()
            && desc.cache.is_none_or(|explicit| explicit == &disk.cache)
        {
            return disk.build(self, ("compute", desc.label, desc.entry_point), |cache| {
                self.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { cache: Some(cache), ..desc })
            });
        }
        self.create_compute_pipeline(&desc)
    }

    fn cached_render_pipeline(&self, desc: wgpu::RenderPipelineDescriptor<'_>) -> wgpu::RenderPipeline {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(owner) = registered(self)
            && let Some(disk) = owner.disk.get()
            && desc.cache.is_none_or(|explicit| explicit == &disk.cache)
        {
            return disk.build(self, ("render", desc.label, desc.fragment.as_ref().and_then(|stage| stage.entry_point)), |cache| {
                self.create_render_pipeline(&wgpu::RenderPipelineDescriptor { cache: Some(cache), ..desc })
            });
        }
        self.create_render_pipeline(&desc)
    }
}
