use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Memory reserved for a background texture and cancellation shared with its owner.
pub(crate) struct UploadBudget {
    limit: u64,
    bytes: AtomicU64,
    cancelled: AtomicBool,
}

impl UploadBudget {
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

/// Submit the staged writes and retire their staging memory before starting the next window.
pub(crate) fn drain(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), String> {
    let submission = queue.submit([]);
    #[cfg(all(test, not(target_arch = "wasm32")))]
    crate::gpu_composite::UPLOAD_WAITS.set(crate::gpu_composite::UPLOAD_WAITS.get() + 1);
    #[cfg(not(target_arch = "wasm32"))]
    device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None }).map_err(|error| error.to_string())?;
    #[cfg(target_arch = "wasm32")]
    let _ = (device, submission);
    Ok(())
}

/// Submit a background upload's staged writes and let them retire without a blocking wait: the
/// worker polls, so the viewport's own submissions never queue behind its device wait.
pub(crate) fn settle(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), String> {
    let submission = queue.submit([]);
    #[cfg(not(target_arch = "wasm32"))]
    {
        // Short sleeps for quick writes, backing off to about 2 ms for long ones
        let mut sleep = std::time::Duration::from_micros(200);
        loop {
            match device.poll(wgpu::PollType::Wait { submission_index: Some(submission.clone()), timeout: Some(std::time::Duration::ZERO) }) {
                Ok(_) => return Ok(()),
                Err(wgpu::PollError::Timeout) => {
                    std::thread::sleep(sleep);
                    sleep = (sleep * 2).min(std::time::Duration::from_millis(2));
                }
                Err(error) => return Err(error.to_string()),
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (device, submission);
        Ok(())
    }
}

/// Limit live staging allocations independently of the size of the persistent texture.
/// Paint windows are also written in pieces of this size.
pub(crate) const MAX_PENDING_BYTES: u64 = 32 << 20;

pub(crate) fn begin_band(device: &wgpu::Device, queue: &wgpu::Queue, budget: Option<&UploadBudget>, pending: &mut u64, bytes: u64) -> Result<(), String> {
    if *pending + bytes > MAX_PENDING_BYTES {
        // A budget marks a background upload, which never blocks the device
        if budget.is_some() {
            settle(device, queue)?
        } else {
            drain(device, queue)?
        }
        *pending = 0;
    }
    if let Some(budget) = budget {
        budget.check()?;
    }
    *pending += bytes;
    Ok(())
}

/// Write `words` to `buffer` at byte `offset` in pieces of at most the pending limit, each
/// counted against it, so a window larger than the limit never goes through staging at once.
pub(crate) fn write_words(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    budget: Option<&UploadBudget>,
    pending: &mut u64,
    buffer: &wgpu::Buffer,
    offset: u64,
    words: &[u32],
) -> Result<(), String> {
    let piece = MAX_PENDING_BYTES as usize;
    for (i, bytes) in bytemuck::cast_slice::<u32, u8>(words).chunks(piece).enumerate() {
        begin_band(device, queue, budget, pending, bytes.len() as u64)?;
        queue.write_buffer(buffer, offset + (i * piece) as u64, bytes);
    }
    Ok(())
}
