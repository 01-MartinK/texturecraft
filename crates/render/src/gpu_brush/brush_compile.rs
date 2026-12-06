use std::sync::{Arc, mpsc};

use crate::PipelineCompiles;
use crate::compile_queue::{Priority, Ticket};

pub(super) enum BrushCompile<T> {
    Empty,
    Pending(mpsc::Receiver<Result<T, String>>, Ticket),
    Ready(T),
    Failed(String),
}

impl<T> Default for BrushCompile<T> {
    fn default() -> Self {
        Self::Empty
    }
}

impl<T: Clone + Send + 'static> BrushCompile<T> {
    pub(super) fn get(
        &mut self,
        device: &wgpu::Device,
        compiles: &Arc<PipelineCompiles>,
        foreground: bool,
        build: impl FnOnce(&wgpu::Device) -> Result<T, String> + Send + 'static,
    ) -> Result<Option<T>, String> {
        let result = match self {
            Self::Ready(pipeline) => return Ok(Some(pipeline.clone())),
            Self::Failed(error) => Err(error.clone()),
            Self::Pending(receiver, ticket) => {
                let result = if foreground {
                    // A cold stroke already compiles in place. Take its queued work, or wait
                    // for just this variant if a worker has started it.
                    ticket.run_now();
                    receiver.recv().map_err(|_| mpsc::TryRecvError::Disconnected)
                } else {
                    receiver.try_recv()
                };
                match result {
                    Ok(result) => result,
                    Err(mpsc::TryRecvError::Empty) => return Ok(None),
                    Err(mpsc::TryRecvError::Disconnected) => Err("The GPU brush compilation worker stopped.".into()),
                }
            }
            Self::Empty if foreground => build(device).inspect(|_| compiles.compiled()),
            Self::Empty => {
                let (send, receive) = mpsc::sync_channel(1);
                let (device, owner) = (device.clone(), compiles.clone());
                compiles.start();
                let queued = compiles.device_pipelines().queue.submit(Priority::Interactive, move || {
                    let result = build(&device);
                    if result.is_ok() {
                        owner.compiled();
                    }
                    let last = owner.finish();
                    let _ = send.send(result);
                    if last {
                        // A foreground handoff only takes the compile. Publish the disk snapshot on the worker.
                        let queue = owner.device_pipelines().queue.clone();
                        let _ = queue.submit(Priority::Background, move || owner.save());
                    }
                });
                match queued {
                    Ok(ticket) => *self = Self::Pending(receive, ticket),
                    Err(error) => {
                        compiles.finish();
                        *self = Self::Empty;
                        return Err(error.to_string());
                    }
                }
                return Ok(None);
            }
        };

        match result {
            Ok(pipeline) => {
                *self = Self::Ready(pipeline.clone());
                Ok(Some(pipeline))
            }
            Err(error) => {
                *self = if foreground && crate::gpu_memory::is_out_of_memory(&error) { Self::Empty } else { Self::Failed(error.clone()) };
                Err(error)
            }
        }
    }
}
