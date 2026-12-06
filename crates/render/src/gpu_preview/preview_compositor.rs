use super::{
    DisplayKind, DisplayMaps, GPU_PIPELINES_PENDING, Output, PreparedPreview, PreviewFailure, PreviewInputs, PreviewResult, Renderer, ThumbOutput, read,
    refused, run_until_ready,
};

/// A renderer for previews, created on first use
#[derive(Default)]
pub struct PreviewCompositor {
    pub(super) histogram_pipeline: Option<wgpu::ComputePipeline>,
    pub(super) renderer: Option<Renderer>,
    compiles: std::sync::Arc<crate::PipelineCompiles>,
    pub(super) asynchronous: bool,
    /// The user's optional cap on cached layer inputs (Auto: none of its own)
    pub(super) budget: crate::gpu_memory::GpuMemoryBudget,
}

impl PreviewCompositor {
    /// Apply the GPU memory setting to the preview renderer's cached inputs, as the viewport's
    pub fn set_memory_budget(&mut self, budget: crate::gpu_memory::GpuMemoryBudget) {
        self.budget = budget;
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.set_memory_budget(budget);
        }
    }

    /// A compositor whose new pipelines compile on worker threads ([`Self::run`] answers None
    /// meanwhile); synchronous on wasm
    pub fn asynchronous() -> PreviewCompositor {
        PreviewCompositor { asynchronous: !cfg!(target_arch = "wasm32"), ..Default::default() }
    }

    /// Previews for the viewport's device share its compiled pipelines and its on-disk cache.
    pub fn for_viewport(viewport: &Renderer) -> Self {
        Self { compiles: std::sync::Arc::new(viewport.pipeline_compiles().for_previews()), ..Self::asynchronous() }
    }

    /// The display maps `kinds` of `inputs` (row-major at the display size, packed as
    /// `texturecraft_compose::tile_bytes` packs them) and that size, composited on the GPU
    pub fn display_maps(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        inputs: &PreviewInputs,
        kinds: &[DisplayKind],
    ) -> Result<DisplayMaps, PreviewFailure> {
        let prepared = PreparedPreview::maps(inputs, kinds)?;
        match run_until_ready(&prepared, None, |prepared| self.run(device, queue, prepared))? {
            PreviewResult::Maps(maps) => Ok(maps),
            _ => Err(refused("the preview is not display maps")),
        }
    }

    /// The layer thumbnail `thumb` of `inputs` (whose project is already cut to the layer) as
    /// straight RGBA8 at the display size: gray masks opaque on covered texels, layer content
    /// with its coverage as alpha, texels no triangle covers transparent.
    pub fn thumbnail(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        inputs: &PreviewInputs,
        thumb: ThumbOutput,
    ) -> Result<(u32, u32, Vec<u8>), PreviewFailure> {
        let prepared = PreparedPreview::thumbnail(inputs, thumb)?;
        match run_until_ready(&prepared, None, |prepared| self.run(device, queue, prepared))? {
            PreviewResult::Thumbnail(width, height, rgba) => Ok((width, height, rgba)),
            _ => Err(refused("the preview is not a thumbnail")),
        }
    }

    /// Composite `prepared` on the preview renderer and read it back; None while an
    /// asynchronous compositor still compiles its pipelines (run it again later)
    pub fn run(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, prepared: &PreparedPreview) -> Result<Option<PreviewResult>, PreviewFailure> {
        let Some(renderer) = self.composite(device, queue, prepared)? else { return Ok(None) };
        let ts = prepared.ts;
        match &prepared.output {
            &Output::Histogram { color } => {
                let texture = renderer.aux_texture(ts).ok_or_else(|| refused("missing histogram preview"))?.clone();
                self.count_histogram(device, queue, &texture, color).map(PreviewResult::Histogram).map(Some)
            }
            Output::Maps(kinds) => {
                let (width, height) = renderer.display_extent(ts).ok_or_else(|| refused("texture set does not exist"))?;
                let textures = renderer.display_textures();
                let textures = textures.get(ts).ok_or_else(|| refused("texture set does not exist"))?;
                let maps = kinds
                    .iter()
                    .map(|&kind| {
                        let texture = textures.get(kind as usize).ok_or_else(|| refused("display map does not exist"))?;
                        let (w, h, bytes) = read(device, queue, texture)?;

                        // A map the material does not write is one neutral texel
                        match (w, h) {
                            (1, 1) => Ok(bytes.repeat((width * height) as usize)),
                            size if size == (width, height) => Ok(bytes),
                            _ => Err(refused("the GPU display map is not the display size")),
                        }
                    })
                    .collect::<Result<_, _>>()?;
                Ok(Some(PreviewResult::Maps(((width, height), maps))))
            }
            &Output::Thumbnail { mask } => {
                let extent = renderer.display_extent(ts);
                let texture = renderer.aux_texture(ts).ok_or_else(|| refused("texture set does not exist"))?;
                let (width, height, mut rgba) = read(device, queue, texture)?;
                if Some((width, height)) != extent {
                    return Err(refused("the GPU thumbnail is not the display size"));
                }

                // The mask view leaves uncovered texels opaque black; thumbnails show them transparent
                if mask {
                    let gbuf = &prepared.gbuf;
                    let step = gbuf.width.checked_div(width).unwrap_or(1).max(1);
                    for (offset, pixel) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        let (x, y) = (offset as u32 % width, offset as u32 / width);
                        if !gbuf.covered((y * step * gbuf.width + x * step) as usize) {
                            *pixel = [0; 4];
                        }
                    }
                }
                Ok(Some(PreviewResult::Thumbnail(width, height, rgba)))
            }
        }
    }

    /// Composite `prepared` on the preview renderer; None while its pipelines compile
    pub(super) fn composite(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        prepared: &PreparedPreview,
    ) -> Result<Option<&mut Renderer>, PreviewFailure> {
        if !self.compiles.accepts_device(device) {
            return Err(refused("The preview pipelines belong to a different GPU device."));
        }
        // Keep display textures at one texel until compositing and recreate the renderer after a setup error
        let (asynchronous, budget) = (self.asynchronous, self.budget);
        let setup = crate::gpu_trace::scoped(device, "preview renderer setup", || {
            let renderer = self.renderer.get_or_insert_with(|| {
                let mut renderer = Renderer::new_with_compiles(device, queue, wgpu::TextureFormat::Rgba8Unorm, self.compiles.clone());
                // A preview waits behind viewport and brush compiles, and paces its uploads like the
                // viewport so a worker never holds the device in a long wait while a frame presents
                renderer.set_background_compiles(true);
                renderer.set_asynchronous_compile(asynchronous);
                renderer.set_memory_budget(budget);
                renderer
            });
            #[cfg(test)]
            if super::FAIL_SETUP.replace(false) {
                // An invalid texture stands for an allocation the GPU refuses
                let size = wgpu::Extent3d { width: 0, height: 0, depth_or_array_layers: 1 };
                let _invalid = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("tc_test_failed_setup"),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
            }

            if asynchronous && !renderer.composite_pipelines_ready(device, &prepared.program)? {
                return Ok(false);
            }

            // One worker owns the display layout through its fenced upload slices and readback
            renderer.set_display_shift(prepared.shift);
            renderer.set_texture_sets(device, queue, &prepared.sets, prepared.materials);
            Ok::<_, String>(true)
        });
        match setup {
            Ok(Ok(true)) => {}
            Ok(Ok(false)) => return Ok(None),
            Ok(Err(error)) => return Err(preview_failure(error)),
            Err(error) => {
                self.renderer = None;
                return Err(PreviewFailure::Device(error));
            }
        }

        let renderer = self.renderer.as_mut().ok_or_else(|| refused("the preview renderer is missing"))?;

        // The composite frees its cached inputs and retries once when the GPU runs out of memory
        match renderer.composite_on_gpu(device, queue, prepared.ts, &prepared.program) {
            Ok(()) => Ok(Some(renderer)),
            Err(error) if matches!(error.as_str(), GPU_PIPELINES_PENDING | crate::gpu_composite::GPU_SURFACE_PENDING) => Ok(None),
            Err(error) => Err(preview_failure(error)),
        }
    }

    /// Tests: make the next `attempts` composites run out of GPU memory
    #[cfg(any(test, feature = "test-support"))]
    pub fn fail_next_gpu_attempts(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, attempts: u32) {
        self.renderer.get_or_insert_with(|| Renderer::new(device, queue, wgpu::TextureFormat::Rgba8Unorm)).fail_next_gpu_attempts(attempts);
    }
}

fn preview_failure(error: String) -> PreviewFailure {
    if crate::gpu_memory::is_device_error(&error) { PreviewFailure::Device(error) } else { PreviewFailure::Refused(error) }
}
