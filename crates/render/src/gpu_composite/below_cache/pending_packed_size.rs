use std::sync::mpsc::{self, TryRecvError};
use std::sync::{Mutex, PoisonError};

/// Allocator telemetry collected after the cache is usable. Shader decisions and
/// rendered texels stay on the GPU.
pub(in super::super) struct PendingPackedSize {
    pub(super) allocation: wgpu::Buffer,
    header_bytes: u64,
    readback: Option<wgpu::Buffer>,
    mapped: Mutex<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    packed_bytes: Option<u64>,
}

impl PendingPackedSize {
    pub(super) fn new(allocation: wgpu::Buffer, readback: wgpu::Buffer, header_bytes: u64) -> Self {
        let (send, mapped) = mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |result| drop(send.send(result)));
        Self { allocation, header_bytes, readback: Some(readback), mapped: Mutex::new(mapped), packed_bytes: None }
    }

    pub(super) fn size_bytes(&mut self) -> Option<Result<u64, String>> {
        if let Some(packed_bytes) = self.packed_bytes {
            return Some(Ok(packed_bytes));
        }

        match self.mapped.get_mut().unwrap_or_else(PoisonError::into_inner).try_recv() {
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(Err("The material cache allocator counter was interrupted.".into())),
            Ok(Err(error)) => Some(Err(error.to_string())),
            Ok(Ok(())) => {
                let readback = self.readback.take()?;
                let size = readback.slice(..).get_mapped_range().map(|data| {
                    let payload_words = bytemuck::pod_read_unaligned::<u32>(&data);
                    self.header_bytes + u64::from(payload_words) * size_of::<u32>() as u64
                });
                readback.unmap();
                self.packed_bytes = size.as_ref().ok().copied();
                Some(size.map_err(|error| error.to_string()))
            }
        }
    }
}
