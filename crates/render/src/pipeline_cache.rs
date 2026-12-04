//! The app's own pipeline cache on disk. Vulkan drivers hand out what they compiled for a
//! [`wgpu::PipelineCache`]; kept in a file per adapter, driver and app version, the next start
//! reads it back instead of compiling the composite pipelines again. Other backends have no such
//! cache in wgpu and keep relying on the driver's own.
//!
//! The one module of the workspace with `unsafe`: wgpu marks creating a pipeline cache from data
//! unsafe, since the data reaches the driver.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) struct DiskPipelineCache {
    pub(crate) cache: wgpu::PipelineCache,
    path: PathBuf,
    /// Pipelines compiled since the file was last written
    unsaved: AtomicBool,
}

/// The cache file's name for an adapter and app version: wgpu's key (the backend, vendor and
/// device), the driver and its version, and the app version, so an update of either starts a new
/// file instead of reading one that no longer fits. None where wgpu keeps no pipeline cache.
pub fn file_name(info: &wgpu::AdapterInfo, app_version: &str) -> Option<String> {
    let key = wgpu::util::pipeline_cache_key(info)?;
    let part = |text: &str| -> String { text.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '-') { c } else { '_' }).collect() };
    Some(format!("{key}_{}_{}_{}.bin", part(&info.driver), part(&info.driver_info), part(app_version)))
}

impl DiskPipelineCache {
    /// The cache for `device` from its file in `folder`, when the device keeps pipeline caches. A
    /// missing file, or one the device rejects (damaged, from another adapter or driver), starts
    /// an empty cache: pipelines then compile as without one.
    pub(crate) fn open(device: &wgpu::Device, folder: &Path, app_version: &str) -> Option<Self> {
        if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
            return None;
        }

        let path = folder.join(file_name(&device.adapter_info(), app_version)?);
        let data = std::fs::read(&path).ok();
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let cache = create(device, data.as_deref());
        let cache = match pollster::block_on(scope.pop()) {
            None => cache,
            Some(error) => {
                log::info!("the pipeline cache {} does not fit this GPU and starts empty: {error}", path.display());
                create(device, None)
            }
        };
        Some(Self { cache, path, unsaved: AtomicBool::new(false) })
    }

    /// A pipeline compiled with the cache: the next save writes the file
    pub(crate) fn mark_changed(&self) {
        self.unsaved.store(true, Ordering::Release);
    }

    /// Write what the driver holds now, when pipelines compiled since the last write. The file is
    /// replaced in one step (a new file renamed over it), so a reader never sees half of it.
    pub(crate) fn save(&self) -> std::io::Result<()> {
        if !self.unsaved.swap(false, Ordering::AcqRel) {
            return Ok(());
        }

        let Some(data) = self.cache.get_data() else { return Ok(()) };
        let written = (|| {
            if let Some(folder) = self.path.parent() {
                std::fs::create_dir_all(folder)?;
            }
            // A name of its own per write: a round's save and the exit save may overlap
            static WRITES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let temporary = self.path.with_extension(format!("{}-{}.tmp", std::process::id(), WRITES.fetch_add(1, Ordering::Relaxed)));
            std::fs::write(&temporary, &data)?;
            std::fs::rename(&temporary, &self.path)
        })();
        if written.is_err() {
            self.unsaved.store(true, Ordering::Release);
        }
        written
    }
}

#[allow(unsafe_code)]
fn create(device: &wgpu::Device, data: Option<&[u8]>) -> wgpu::PipelineCache {
    // SAFETY: `data` is a file this module wrote from `PipelineCache::get_data`, under a name that
    // holds the adapter's vendor and device, its driver and version, and the app version, and
    // replaced in one rename of a file of its own, so it is never half written. wgpu checks its header against the
    // device (format, backend, adapter, the driver's cache UUID, length) and with `fallback` starts
    // an empty cache when the data is damaged or outdated (`open` retries without data when the
    // device rejects it); the Vulkan driver checks its own header again. A
    // file changed on disk by something else is not ruled out (wgpu's documentation names this
    // limit of a cache kept on disk).
    unsafe { device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: Some("tc_pipeline_cache"), data, fallback: true }) }
}

#[cfg(test)]
mod tests {
    use super::{DiskPipelineCache, file_name};

    fn info(vendor: u32, device: u32, driver: &str, version: &str) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            vendor,
            device,
            driver: driver.into(),
            driver_info: version.into(),
            ..wgpu::AdapterInfo::new(wgpu::DeviceType::DiscreteGpu, wgpu::Backend::Vulkan)
        }
    }

    /// Each adapter, driver version and app version gets a file of its own; backends without a
    /// pipeline cache in wgpu get none.
    #[test]
    fn the_cache_file_differs_per_adapter_driver_and_app_version() {
        let base = file_name(&info(0x10de, 0x2684, "NVIDIA", "580.95.05"), "0.5.0");
        assert!(base.is_some());
        for other in [
            file_name(&info(0x10de, 0x2704, "NVIDIA", "580.95.05"), "0.5.0"),
            file_name(&info(0x10de, 0x2684, "NVIDIA", "590.10"), "0.5.0"),
            file_name(&info(0x10de, 0x2684, "NVIDIA", "580.95.05"), "0.5.1"),
        ] {
            assert!(other.is_some() && other != base, "{other:?} must differ from {base:?}");
        }
        let metal = wgpu::AdapterInfo { backend: wgpu::Backend::Metal, ..info(0x10de, 0x2684, "NVIDIA", "580.95.05") };
        assert_eq!(file_name(&metal, "0.5.0"), None);
    }

    /// A device with a pipeline cache, or None (the adapter keeps none: the tests then skip)
    fn device() -> Option<crate::headless::Headless> {
        let gpu = crate::headless::Headless::for_required_tests()?;
        gpu.device.features().contains(wgpu::Features::PIPELINE_CACHE).then_some(gpu)
    }

    fn compile(device: &wgpu::Device, cache: &DiskPipelineCache) {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tc_test_module"),
            source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage, read_write> v: array<u32>; @compute @workgroup_size(8) fn main(@builtin(global_invocation_id) i: vec3<u32>) { v[i.x] = v[i.x] * 3u + 1u; }".into()),
        });
        let _pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tc_test_pipeline"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: Some(&cache.cache),
        });
        cache.mark_changed();
    }

    /// What one start compiled is in the file the next start opens
    #[test]
    fn a_saved_cache_comes_back_on_the_next_open() {
        let Some(gpu) = device() else { return };
        let folder = tempfile::tempdir().unwrap();
        let empty = DiskPipelineCache::open(&gpu.device, folder.path(), "test").unwrap();
        let empty_size = empty.cache.get_data().map_or(0, |data| data.len());
        compile(&gpu.device, &empty);
        empty.save().unwrap();

        let reopened = DiskPipelineCache::open(&gpu.device, folder.path(), "test").unwrap();
        let reopened_size = reopened.cache.get_data().map_or(0, |data| data.len());
        assert!(reopened_size > empty_size, "the reopened cache holds the compiled pipeline: {reopened_size} bytes, empty {empty_size}");
    }

    /// A damaged file opens as an empty cache that pipelines compile with, and the next save
    /// replaces it
    #[test]
    fn a_damaged_cache_file_compiles_as_without_one() {
        let Some(gpu) = device() else { return };
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join(file_name(&gpu.device.adapter_info(), "test").unwrap());
        std::fs::write(&path, b"not a pipeline cache").unwrap();

        let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let cache = DiskPipelineCache::open(&gpu.device, folder.path(), "test").unwrap();
        compile(&gpu.device, &cache);
        let error = pollster::block_on(scope.pop());
        assert!(error.is_none(), "{error:?}");

        cache.save().unwrap();
        assert_ne!(std::fs::read(&path).unwrap(), b"not a pipeline cache", "the save replaced the damaged file");
    }
}
