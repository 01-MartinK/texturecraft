/// Keep successive large uploads inside the host-visible staging heap.
#[derive(Default)]
pub(crate) struct StagingBudget {
    staged: usize,
}

impl StagingBudget {
    pub(crate) const BYTES: usize = 8 << 20;

    /// Flush outstanding writes before staging another band. The receiving GPU buffer
    /// or texture may be much larger than one transfer.
    pub(crate) fn before(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bytes: usize) -> Result<(), String> {
        if self.staged > 0 && self.staged.saturating_add(bytes) > Self::BYTES {
            let submission = queue.submit([]);
            device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None }).map_err(|error| error.to_string())?;
            self.staged = 0;
        }
        self.staged += bytes;
        Ok(())
    }

    pub(crate) fn write_words(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer, words: &[u32]) -> Result<(), String> {
        for (i, chunk) in bytemuck::cast_slice::<u32, u8>(words).chunks(Self::BYTES).enumerate() {
            self.before(device, queue, chunk.len())?;
            queue.write_buffer(buffer, (i * Self::BYTES) as u64, chunk);
        }
        Ok(())
    }
}
