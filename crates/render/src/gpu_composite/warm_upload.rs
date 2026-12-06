use std::sync::{Arc, Mutex, PoisonError, Weak, mpsc};

use super::{GPU_PIPELINES_PENDING, uploaded_input::UploadedInput};
use crate::gpu_memory::upload_budget::{UploadBudget, drain};

/// A replacement compositor on the same device must wait for an old worker's final fence.
pub(super) struct WarmSlot {
    device: wgpu::Device,
    active: Mutex<Weak<UploadBudget>>,
}

impl WarmSlot {
    pub(super) fn for_device(device: &wgpu::Device) -> Arc<Self> {
        static SLOTS: Mutex<Vec<Weak<WarmSlot>>> = Mutex::new(Vec::new());
        let mut slots = SLOTS.lock().unwrap_or_else(PoisonError::into_inner);
        slots.retain(|slot| slot.strong_count() > 0);
        if let Some(slot) = slots.iter().filter_map(Weak::upgrade).find(|slot| slot.device == *device) {
            return slot;
        }
        let slot = Arc::new(Self { device: device.clone(), active: Mutex::default() });
        slots.push(Arc::downgrade(&slot));
        slot
    }

    fn reserve(&self, available: u64) -> Result<Arc<UploadBudget>, String> {
        let mut active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
        if active.strong_count() > 0 {
            return Err(GPU_PIPELINES_PENDING.into());
        }
        let budget = Arc::new(UploadBudget::new(available));
        *active = Arc::downgrade(&budget);
        Ok(budget)
    }

    pub(super) fn busy(&self) -> bool {
        self.active.lock().unwrap_or_else(PoisonError::into_inner).strong_count() > 0
    }

    pub(super) fn bytes(&self) -> u64 {
        self.active.lock().unwrap_or_else(PoisonError::into_inner).upgrade().map_or(0, |budget| budget.bytes())
    }
}

/// Only one worker owns staging memory, including while its cancelled GPU submissions retire.
pub(super) struct WarmUpload {
    budget: Arc<UploadBudget>,
    worker: std::thread::JoinHandle<()>,
    result: Mutex<Option<mpsc::Receiver<Result<UploadedInput, String>>>>,
}

impl WarmUpload {
    pub(super) fn start(
        slot: &Arc<WarmSlot>,
        queue: &wgpu::Queue,
        available: u64,
        upload: impl FnOnce(&wgpu::Device, &wgpu::Queue, &UploadBudget) -> Result<UploadedInput, String> + Send + 'static,
    ) -> Result<Self, String> {
        let budget = slot.reserve(available)?;
        let control = budget.clone();
        let (slot, queue) = (slot.clone(), queue.clone());
        let (sender, receiver) = mpsc::sync_channel(1);
        let worker = std::thread::Builder::new()
            .name("material-input-upload".into())
            .spawn(move || {
                let device = &slot.device;
                let result = crate::gpu_trace::scoped(device, "background material input", || {
                    let input = upload(device, &queue, &control);
                    // Even cancellation or a partial final window can leave writes on the queue
                    drain(device, &queue)?;
                    input
                })
                .and_then(|input| input);
                let _ = sender.send(result);
            })
            .map_err(|error| error.to_string())?;

        Ok(Self { budget, worker, result: Mutex::new(Some(receiver)) })
    }

    pub(super) fn cancel(&mut self) {
        self.budget.cancel();
        // Drop a finished texture now, even if the user never requests another warm frame
        self.result.get_mut().unwrap_or_else(PoisonError::into_inner).take();
    }

    pub(super) fn bytes(&self) -> u64 {
        if self.budget.is_cancelled() && self.worker.is_finished() { 0 } else { self.budget.bytes() }
    }

    pub(super) fn poll(&mut self) -> Result<Option<UploadedInput>, String> {
        let Some(receiver) = self.result.get_mut().unwrap_or_else(PoisonError::into_inner) else {
            // Keep the worker's slot until its final fence retires the cancelled writes
            return if self.worker.is_finished() { Ok(None) } else { Err(GPU_PIPELINES_PENDING.into()) };
        };
        match receiver.try_recv() {
            Ok(result) => result.map(Some),
            Err(mpsc::TryRecvError::Empty) => Err(GPU_PIPELINES_PENDING.into()),
            Err(mpsc::TryRecvError::Disconnected) => Err("Background material upload stopped.".into()),
        }
    }
}

impl Drop for WarmUpload {
    fn drop(&mut self) {
        self.budget.cancel();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_composite::{IdBake, IdBakeCache, oracle};

    #[test]
    fn cancelled_upload_keeps_its_slot_and_never_publishes_the_old_texture() {
        let Some(gpu) = oracle::headless() else { return };
        let (ready, started) = mpsc::channel();
        let (resume, next) = mpsc::channel();
        let slot = WarmSlot::for_device(&gpu.device);
        let mut upload = WarmUpload::start(&slot, &gpu.queue, 64, move |device, queue, budget| {
            let input = IdBake { size: [2, 1], data: Arc::new(vec![1.0; 6]) };
            let cache = IdBakeCache::upload(device, queue, &input, Some(budget))?;
            ready.send(()).unwrap();
            next.recv().unwrap();
            Ok(UploadedInput::IdBake(0, cache))
        })
        .unwrap();
        started.recv_timeout(std::time::Duration::from_secs(30)).unwrap();
        assert_eq!(upload.bytes(), 32);

        upload.cancel();
        assert!(matches!(upload.poll(), Err(error) if error == GPU_PIPELINES_PENDING));
        assert_eq!(upload.bytes(), 32);
        drop(upload);
        drop(slot);
        let replacement = WarmSlot::for_device(&gpu.device);
        assert!(replacement.busy());
        assert_eq!(replacement.bytes(), 32);
        assert!(matches!(replacement.reserve(64), Err(error) if error == GPU_PIPELINES_PENDING));
        resume.send(()).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while replacement.busy() {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }

        assert_eq!(replacement.bytes(), 0);
        assert!(replacement.reserve(64).is_ok());
    }
}
