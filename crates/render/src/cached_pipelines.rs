//! Every TextureCraft compute and render pass uses the cache registered for its actual device.
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Mutex, PoisonError, Weak};

#[cfg(not(target_arch = "wasm32"))]
use crate::pipeline_compiles::DevicePipelines;

#[cfg(not(target_arch = "wasm32"))]
static DEVICES: Mutex<Vec<Weak<DevicePipelines>>> = Mutex::new(Vec::new());

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn register(owner: &Arc<DevicePipelines>) {
    let mut devices = DEVICES.lock().unwrap_or_else(PoisonError::into_inner);
    devices.retain(|entry| entry.strong_count() > 0);
    devices.push(Arc::downgrade(owner));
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
        {
            let pipeline = self.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { cache: Some(&disk.cache), ..desc });
            disk.mark_changed();
            return pipeline;
        }
        self.create_compute_pipeline(&desc)
    }

    fn cached_render_pipeline(&self, desc: wgpu::RenderPipelineDescriptor<'_>) -> wgpu::RenderPipeline {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(owner) = registered(self)
            && let Some(disk) = owner.disk.get()
        {
            let pipeline = self.create_render_pipeline(&wgpu::RenderPipelineDescriptor { cache: Some(&disk.cache), ..desc });
            disk.mark_changed();
            return pipeline;
        }
        self.create_render_pipeline(&desc)
    }
}
