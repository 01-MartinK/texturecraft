#[cfg(not(target_arch = "wasm32"))]
use crate::pipeline_cache::DiskPipelineCache;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::OnceLock;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, Ordering};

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
    /// A background save of the disk cache is queued
    #[cfg(not(target_arch = "wasm32"))]
    save_queued: AtomicBool,
}

#[cfg(not(target_arch = "wasm32"))]
impl DevicePipelines {
    /// Write newly compiled driver data soon, so a process that ends without closing (headless
    /// rendering, automation) keeps it. One background save is queued at a time and writes
    /// everything compiled until it runs.
    pub(crate) fn schedule_save(self: &Arc<Self>) {
        if !self.disk.get().is_some_and(DiskPipelineCache::unsaved) || self.save_queued.swap(true, Ordering::AcqRel) {
            return;
        }

        let owner = self.clone();
        let queued = self.queue.submit(crate::compile_queue::Priority::Background, move || {
            owner.save_queued.store(false, Ordering::Release);
            if let Some(cache) = owner.disk.get()
                && let Err(error) = cache.save()
            {
                log::warn!("the GPU pipeline cache could not be saved: {error}");
            }
        });
        if queued.is_err() {
            self.save_queued.store(false, Ordering::Release);
        }
    }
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
