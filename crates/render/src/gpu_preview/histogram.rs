use super::{PreviewCompositor, PreviewFailure};
use crate::cached_pipelines::CachedPipelines as _;
use std::sync::{Arc, Mutex, PoisonError};
use texturecraft_compose::EffectHistogram;

/// A histogram's counters on their way back from the device
pub(super) struct StagedCounts {
    staging: wgpu::Buffer,
    /// Set by the map callback: whether mapping worked
    mapped: Arc<Mutex<Option<bool>>>,
}

impl StagedCounts {
    /// The histogram once the counters are mapped: None while they are on their way
    pub(super) fn take(&self, color: bool) -> Option<Result<EffectHistogram, PreviewFailure>> {
        let mapped = (*self.mapped.lock().unwrap_or_else(PoisonError::into_inner))?;
        let failed = |error: String| PreviewFailure::Device(crate::gpu_memory::device_error("histogram readback", &error));
        if !mapped {
            return Some(Err(failed("the map could not be read".into())));
        }
        Some(self.counts(color).map_err(failed))
    }

    fn counts(&self, color: bool) -> Result<EffectHistogram, String> {
        let data = self.staging.slice(..).get_mapped_range().map_err(|e| e.to_string())?;
        let values: &[u32] = bytemuck::try_cast_slice(&data).map_err(|e| e.to_string())?;
        let mut histogram = EffectHistogram::new(64, color);
        if color {
            for (dst, src) in histogram.components.iter_mut().zip(values.as_chunks::<64>().0.iter()) {
                dst.copy_from_slice(src);
            }
            for (i, total) in histogram.all.iter_mut().enumerate() {
                *total = histogram.components.iter().map(|c| c[i]).sum();
            }
            histogram.luminance.copy_from_slice(&values[192..]);
        } else {
            histogram.all.copy_from_slice(values);
            histogram.luminance.copy_from_slice(values);
        }
        Ok(histogram)
    }
}

impl PreviewCompositor {
    /// Count a finished preview on the device and start copying the counters back. Only the
    /// counters cross back to the properties worker; nothing here waits on the GPU.
    pub(super) fn count_histogram(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        color: bool,
    ) -> Result<StagedCounts, PreviewFailure> {
        let size = if color { 4 * 64 * 4 } else { 64 * 4 };
        let staging = crate::gpu_trace::scoped(device, "effect histogram", || {
            let pipeline = self.histogram_pipeline.get_or_insert_with(|| {
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("tc_histogram"),
                    source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/preview_histogram.wgsl").into()),
                });
                device.cached_compute_pipeline(wgpu::ComputePipelineDescriptor {
                    label: Some("tc_histogram"),
                    layout: None,
                    module: &module,
                    entry_point: Some("count"),
                    compilation_options: Default::default(),
                    cache: None,
                })
            });
            let buffer = |usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some("tc_histogram_counts"), size, usage, mapped_at_creation: false });
            let counts = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
            let staging = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
            let view = texture.create_view(&wgpu::TextureViewDescriptor { mip_level_count: Some(1), ..Default::default() });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tc_histogram_inputs"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 1, resource: counts.as_entire_binding() },
                ],
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(texture.width().div_ceil(8), texture.height().div_ceil(8), 1);
            }
            encoder.copy_buffer_to_buffer(&counts, 0, &staging, 0, size);
            queue.submit([encoder.finish()]);
            staging
        })
        .map_err(PreviewFailure::Device)?;
        let mapped = Arc::new(Mutex::new(None));
        let flag = mapped.clone();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |result| *flag.lock().unwrap_or_else(PoisonError::into_inner) = Some(result.is_ok()));
        Ok(StagedCounts { staging, mapped })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_preview::PreviewInputs;
    use crate::gpu_preview::{PreparedPreview, PreviewResult};
    use std::sync::Arc;
    use texturecraft_compose::{BakedMaps, ImageStore, PixelStore, ThumbOutput};
    use texturecraft_core::{Channel, Effect, EffectKind, Fill, Layer, LayerKind, Levels, Mask, MaskBackground, Project, Source, TextureSet};
    use texturecraft_geom::{UvGBuffer, primitives};

    #[test]
    fn counts_covered_mask_samples_and_linear_content_channels_on_the_gpu() {
        let Some(gpu) = crate::headless::Headless::for_required_tests() else { return };
        let mut project = Project::new("Histogram", "builtin:plane");
        project.texture_sets.push(TextureSet::new("Plane", 0, 128));
        let owner = project.alloc_id();
        let mut fill = Fill::default();
        let input = [2.0, 0.0, 0.24];
        // The next display byte would cross the 9/64 bin edge.
        let scalar = 0.1405;
        let signed = scalar * 2.0 - 1.0;
        fill.sources.insert(Channel::BaseColor, Source::Uniform(input));
        fill.sources.insert(Channel::Roughness, Source::Uniform([scalar; 3]));
        fill.sources.insert(Channel::Height, Source::Uniform([signed; 3]));
        let mut layer = Layer::new(owner, "Fill", LayerKind::Fill(fill), &[Channel::BaseColor, Channel::Roughness, Channel::Height]);
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects.push(Effect::new(project.alloc_id(), EffectKind::Levels(Levels { out_low: scalar, ..Levels::default() })));
        layer.mask = Some(mask);
        project.insert_layer(0, layer, None, false).unwrap();
        let mesh = Arc::new(primitives::plane(1.0, 1));
        let mut grid = UvGBuffer::new(&mesh, 0, 128, 128);
        grid.tri[..128 * 32].fill(texturecraft_geom::NO_TRI);
        let covered = (0..128).step_by(2).flat_map(|y| (0..128).step_by(2).map(move |x| y * 128 + x)).filter(|&i| grid.covered(i)).count() as u32;
        assert!(covered > 0 && covered < 64 * 64);
        let grid = Arc::new(grid);
        let (pixels, baked, images) = (PixelStore::default(), BakedMaps::default(), ImageStore::default());
        let mut compositor = PreviewCompositor::default();
        for output in [
            ThumbOutput::Mask(owner),
            ThumbOutput::Flat(Channel::BaseColor),
            ThumbOutput::Composite(Channel::BaseColor),
            ThumbOutput::Flat(Channel::Roughness),
            ThumbOutput::Flat(Channel::Height),
        ] {
            if !matches!(output, ThumbOutput::Mask(_)) {
                project.layers.get_mut(&owner).unwrap().mask = None;
            }
            let inputs =
                PreviewInputs { project: &project, ts: 0, pixels: &pixels, mesh: &mesh, gbuf: &grid, baked: &baked, images: &images, shift: 1, padding: None };
            let prepared = PreparedPreview::histogram(&inputs, output).unwrap();
            let Some(PreviewResult::Histogram(got)) = compositor.run(&gpu.device, &gpu.queue, &prepared).unwrap() else { panic!("missing histogram") };
            let color = matches!(output, ThumbOutput::Flat(Channel::BaseColor) | ThumbOutput::Composite(Channel::BaseColor));
            let mut expected = EffectHistogram::new(64, color);
            for _ in 0..covered {
                if color {
                    expected.add_color(input);
                } else {
                    expected.add_value(scalar);
                }
            }
            assert_eq!(got, expected, "bin indices use the original inputs");
            assert_eq!(got.luminance.iter().sum::<u32>(), covered);
        }
    }
}
