use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Memory reserved for a background texture and cancellation shared with its owner.
pub(crate) struct UploadReservation {
    limit: u64,
    bytes: AtomicU64,
    cancelled: AtomicBool,
}

impl UploadReservation {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn new(limit: u64) -> Self {
        Self { limit, bytes: 0.into(), cancelled: false.into() }
    }

    pub(crate) fn reserve(&self, bytes: u64) -> Result<(), String> {
        self.check()?;
        if bytes > self.limit {
            return Err("The GPU cache budget has no room for this material input.".into());
        }

        self.bytes.store(bytes, Ordering::Relaxed);
        Ok(())
    }

    pub(crate) fn check(&self) -> Result<(), String> {
        if self.is_cancelled() { Err("The background material upload was cancelled.".into()) } else { Ok(()) }
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }
}

/// Submit the staged writes and retire their staging memory before the upload reports its result.
pub(crate) fn drain(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), String> {
    let submission = queue.submit([]);
    #[cfg(not(target_arch = "wasm32"))]
    device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None }).map_err(|error| error.to_string())?;
    #[cfg(target_arch = "wasm32")]
    let _ = (device, submission);
    Ok(())
}

/// Stage one band within the shared staging limit unless the owner cancelled the upload.
pub(crate) fn begin_band(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    reservation: Option<&UploadReservation>,
    staging: &mut super::UploadBudget,
    bytes: usize,
) -> Result<(), String> {
    staging.before(device, queue, bytes)?;
    if let Some(reservation) = reservation {
        reservation.check()?;
    }
    Ok(())
}
