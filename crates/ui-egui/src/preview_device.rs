//! The device the preview workers composite shelf and orb material previews on, set by the app
//! each frame (None: GPU compositing off or no GPU, the previews composite on the CPU)

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use texturecraft_engine::composite_device::CompositeDevice;

type Device = Option<Arc<dyn CompositeDevice>>;

static DEVICE: RwLock<Device> = RwLock::new(None);

/// The preview GPU errors logged since the device was set
static REPORTED: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

/// Composite the next previews on `device`
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) fn set(device: Device) {
    let same = |a: &Device, b: &Device| match (a, b) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    };
    if !same(&DEVICE.read().unwrap_or_else(PoisonError::into_inner), &device) {
        *DEVICE.write().unwrap_or_else(PoisonError::into_inner) = device;

        // A new device reports its own errors
        REPORTED.lock().unwrap_or_else(PoisonError::into_inner).clear();
    }
}

/// The device previews composite on now
pub(crate) fn current() -> Device {
    DEVICE.read().unwrap_or_else(PoisonError::into_inner).clone()
}

/// Log the GPU error of preview `id`, once per distinct error: when the device fails, every
/// preview reports the same error. True when it was logged.
pub(crate) fn report_error(id: &str, error: &str) -> bool {
    let new = REPORTED.lock().unwrap_or_else(PoisonError::into_inner).insert(error.to_string());
    if new {
        log::error!("The preview of {id} failed on the GPU: {error}");
    }
    new
}

#[cfg(test)]
mod tests {
    /// The same GPU error from several previews is logged once; another error is logged too
    #[test]
    fn a_preview_gpu_error_is_logged_once() {
        assert!(super::report_error("filter:a", "test device lost"));
        assert!(!super::report_error("filter:b", "test device lost"));
        assert!(super::report_error("filter:b", "test out of memory"));
    }
}
