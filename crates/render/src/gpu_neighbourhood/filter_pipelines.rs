use std::sync::{Arc, Mutex, PoisonError, TryLockError, mpsc};

use super::{NeighbourhoodGpu, filter_compile_state::FilterCompileState};
use crate::PipelineCompiles;

/// One set of spatial filter kernels per live device, shared by its viewport and previews.
#[derive(Default)]
pub(crate) struct FilterPipelines(Mutex<FilterCompileState>);

impl FilterPipelines {
    pub(crate) fn get(
        &self,
        device: &wgpu::Device,
        compiles: &Arc<PipelineCompiles>,
        asynchronous: bool,
        shared_test_kernels: bool,
    ) -> Result<Option<NeighbourhoodGpu>, String> {
        let mut state = if asynchronous {
            match self.0.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::WouldBlock) => return Ok(None),
                Err(TryLockError::Poisoned(error)) => error.into_inner(),
            }
        } else {
            self.0.lock().unwrap_or_else(PoisonError::into_inner)
        };
        let compile = move |device: &wgpu::Device, compiles: &PipelineCompiles| {
            crate::gpu_trace::compile_checked(device, "GPU spatial filter pipelines", || {
                if shared_test_kernels { NeighbourhoodGpu::for_device(device, true) } else { NeighbourhoodGpu::new(device, compiles.cache()) }
            })
        };
        let result = match &*state {
            FilterCompileState::Empty if asynchronous => {
                let (send, receive) = mpsc::sync_channel(1);
                let (device, owner) = (device.clone(), compiles.clone());
                compiles.start();
                let worker = std::thread::Builder::new().name("gpu-filter-pipelines".into()).spawn(move || {
                    let result = compile(&device, &owner);
                    if result.is_ok() {
                        owner.compiled();
                    }
                    let last = owner.finish();
                    let _ = send.send(result);
                    if last {
                        owner.save();
                    }
                });
                if let Err(error) = worker {
                    compiles.finish();
                    return Err(error.to_string());
                }
                *state = FilterCompileState::Compiling(receive);
                return Ok(None);
            }
            FilterCompileState::Empty => compile(device, compiles).inspect(|_| compiles.compiled()),
            FilterCompileState::Compiling(worker) => {
                let result = if asynchronous { worker.try_recv() } else { worker.recv().map_err(|_| mpsc::TryRecvError::Disconnected) };
                match result {
                    Ok(result) => result,
                    Err(mpsc::TryRecvError::Empty) => return Ok(None),
                    Err(mpsc::TryRecvError::Disconnected) => Err("The GPU filter compilation worker stopped.".into()),
                }
            }
            FilterCompileState::Ready(kernels) => return Ok(Some(kernels.clone())),
            FilterCompileState::Failed(error) => return Err(error.clone()),
        };
        let kernels = result.inspect_err(|error| {
            *state = if crate::gpu_memory::is_out_of_memory(error) { FilterCompileState::Empty } else { FilterCompileState::Failed(error.clone()) };
        })?;
        *state = FilterCompileState::Ready(kernels.clone());
        Ok(Some(kernels))
    }
}
