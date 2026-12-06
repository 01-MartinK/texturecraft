use super::preview_copies::poll;
use super::{
    DisplayKind, DisplayMaps, GPU_PIPELINES_PENDING, Output, PreparedPreview, PreviewCopies, PreviewFailure, PreviewInputs, PreviewResult, Renderer,
    ThumbOutput, refused, run_until_ready,
};
use std::sync::{Arc, Weak};

/// A renderer for previews, created on first use
#[derive(Default)]
pub struct PreviewCompositor {
    pub(super) histogram_pipeline: Option<wgpu::ComputePipeline>,
    pub(super) renderer: Option<Renderer>,
    compiles: std::sync::Arc<crate::PipelineCompiles>,
    pub(super) asynchronous: bool,
    /// The user's optional cap on cached layer inputs (Auto: none of its own)
    pub(super) budget: crate::gpu_memory::GpuMemoryBudget,
    /// Copies an asynchronous compositor submitted, by the preview they belong to
    copies: Vec<(Weak<()>, PreviewCopies)>,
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
    /// asynchronous compositor still compiles its pipelines or copies the result back (run it
    /// again later)
    pub fn run(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, prepared: &PreparedPreview) -> Result<Option<PreviewResult>, PreviewFailure> {
        // Collect what an earlier try submitted; a dropped preview's copies are discarded
        self.copies.retain(|(owner, _)| owner.strong_count() > 0);
        let owner = Arc::downgrade(&prepared.token);
        if let Some(index) = self.copies.iter().position(|(copied, _)| copied.ptr_eq(&owner)) {
            poll(device)?;
            let Some(result) = self.copies.get(index).and_then(|(_, copies)| copies.take(prepared)) else { return Ok(None) };
            self.copies.swap_remove(index);
            return result.map(Some);
        }

        let Some(renderer) = self.composite(device, queue, prepared)? else { return Ok(None) };
        let ts = prepared.ts;
        let copies = match &prepared.output {
            &Output::Histogram { color } => {
                let texture = renderer.aux_texture(ts).ok_or_else(|| refused("missing histogram preview"))?.clone();
                PreviewCopies::Histogram { counts: self.count_histogram(device, queue, &texture, color)?, color }
            }
            Output::Maps(kinds) => {
                let size = renderer.display_extent(ts).ok_or_else(|| refused("texture set does not exist"))?;
                let textures = renderer.display_textures();
                let textures = textures.get(ts).ok_or_else(|| refused("texture set does not exist"))?;
                let map = |kind: &DisplayKind| textures.get(*kind as usize).copied().ok_or_else(|| refused("display map does not exist"));
                let maps = kinds.iter().map(map).collect::<Result<Vec<_>, _>>()?;
                PreviewCopies::Maps { size, reads: PreviewCopies::copy(device, queue, &maps)? }
            }
            Output::Thumbnail { .. } => {
                let extent = renderer.display_extent(ts);
                let texture = renderer.aux_texture(ts).ok_or_else(|| refused("texture set does not exist"))?;
                let read = PreviewCopies::copy(device, queue, &[texture])?.pop().ok_or_else(|| refused("the preview texture cannot be read back"))?;
                PreviewCopies::Thumbnail { extent, read }
            }
        };
        if !self.asynchronous {
            return copies.wait(device, prepared).map(Some);
        }

        // The worker never waits on the GPU: the next try collects the pixels
        poll(device)?;
        if let Some(result) = copies.take(prepared) {
            return result.map(Some);
        }
        self.copies.push((owner, copies));
        Ok(None)
    }

    /// Tests: whether this compositor's pipelines are still compiling
    #[cfg(test)]
    pub(crate) fn compiling(&self) -> bool {
        self.compiles.progress().is_some()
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
                renderer.set_preview(true);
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
