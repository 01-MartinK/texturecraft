//! The device the preview workers composite shelf and orb material previews on, set by the app
//! each frame (None: GPU compositing off or no GPU, the previews composite on the CPU)

use std::sync::{Arc, PoisonError, RwLock};

use texturecraft_engine::composite_device::CompositeDevice;

type Device = Option<Arc<dyn CompositeDevice>>;

static DEVICE: RwLock<Device> = RwLock::new(None);

/// Composite the next previews on `device`
pub(crate) fn set(device: Device) {
    let same = |a: &Device, b: &Device| match (a, b) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    };
    if !same(&DEVICE.read().unwrap_or_else(PoisonError::into_inner), &device) {
        *DEVICE.write().unwrap_or_else(PoisonError::into_inner) = device;
    }
}

/// The device previews composite on now
pub(crate) fn current() -> Device {
    DEVICE.read().unwrap_or_else(PoisonError::into_inner).clone()
}
