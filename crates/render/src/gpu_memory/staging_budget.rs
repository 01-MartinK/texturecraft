/// Keep successive large uploads inside the host-visible staging heap.
#[derive(Default)]
pub(crate) struct StagingBudget {
    staged: usize,
    submitted: bool,
}

impl StagingBudget {
    pub(crate) const BYTES: usize = 8 << 20;

    /// Flush outstanding writes before staging another band. The receiving GPU buffer
    /// or texture may be much larger than one transfer.
    pub(crate) fn before(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bytes: usize) -> Result<(), String> {
        if self.staged > 0 && self.staged.saturating_add(bytes) > Self::BYTES {
            super::upload_budget::drain(device, queue, false)?;
            self.staged = 0;
            self.submitted = true;
        }
        self.staged += bytes;
        Ok(())
    }

    /// Leave the next UI frame room after a large transfer or a refused allocation
    pub(crate) fn upload_mesh<T>(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        upload: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        let mut staging = Self::default();
        #[cfg(not(target_arch = "wasm32"))]
        let result = crate::gpu_trace::scoped(device, label, || upload(&mut staging)).flatten();
        // WebGPU reports asynchronous allocation errors to the device handler
        #[cfg(target_arch = "wasm32")]
        let result = {
            let _ = label;
            upload(&mut staging)
        };

        if staging.submitted || (result.is_err() && staging.staged > 0) {
            let drained = super::upload_budget::drain(device, queue, false);
            return result.and_then(|mesh| drained.map(|()| mesh));
        }
        result
    }

    /// The destination stays on the GPU while successive pieces reuse the staging heap
    pub(crate) fn write_buffer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffer: &wgpu::Buffer,
        mut offset: u64,
        bytes: &[u8],
    ) -> Result<(), String> {
        for piece in bytes.chunks(Self::BYTES) {
            self.before(device, queue, piece.len())?;
            let view = wgpu::BufferSize::new(piece.len() as u64).and_then(|size| queue.write_buffer_with(buffer, offset, size));
            let mut view = view.ok_or_else(|| "The GPU could not stage a mesh buffer upload.".to_owned())?;
            view.copy_from_slice(piece);
            offset += piece.len() as u64;
        }
        Ok(())
    }

    pub(crate) fn upload_buffer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        bytes: &[u8],
        usage: wgpu::BufferUsages,
    ) -> Result<wgpu::Buffer, String> {
        let buffer = Self::mesh_buffer(device, label, bytes.len() as u64, usage);
        self.write_buffer(device, queue, &buffer, 0, bytes)?;
        Ok(buffer)
    }

    pub(crate) fn mesh_buffer(device: &wgpu::Device, label: &str, bytes: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(wgpu::COPY_BUFFER_ALIGNMENT),
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }
}
