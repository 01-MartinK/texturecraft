use std::sync::{Arc, Weak};

use super::gpu_compositor::upload_composite_buffer;
use super::{CompositeRegion, SeamCrossings};
use crate::cached_pipelines::CachedPipelines as _;
use crate::mips_dirty::MipsDirty;

/// Invocations of one `gather` workgroup (`seam_crossing.wgsl`)
const GATHER_GROUP: u32 = 64;

/// Bytes of one gathered value: four f32
const VALUE_BYTES: u64 = 16;

/// A padding map's list of texels past seams (`PaddingMaps::crossed`)
type CrossedList = Vec<(u32, u32)>;

/// Copies each padding texel past a UV seam from its source after the composite: a compute pass
/// reads the sources, then points drawn on the padding texels write the components that cross
pub(crate) struct SeamCrossingPass {
    module: wgpu::ShaderModule,
    gather: wgpu::ComputePipeline,
    /// One per target format and written components
    scatter: Vec<((wgpu::TextureFormat, wgpu::ColorWrites), wgpu::RenderPipeline)>,
    /// Each padding map's whole list, uploaded once
    pairs: Vec<(Weak<CrossedList>, wgpu::Buffer)>,
}

impl SeamCrossingPass {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tc_seam_crossing"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/seam_crossing.wgsl").into()),
        });
        let gather = device.cached_compute_pipeline(wgpu::ComputePipelineDescriptor {
            label: Some("tc_seam_crossing_gather"),
            layout: None,
            module: &module,
            entry_point: Some("gather"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { module, gather, scatter: Vec::new(), pairs: Vec::new() }
    }

    /// Free the uploaded lists
    pub(super) fn release(&mut self) {
        self.pairs.clear();
    }

    /// Copy the crossing padding texels a composite of `regions` (none: the whole set) touched in
    /// each display map of `maps`, in its components that cross, adding them to `submitted`
    pub(super) fn run(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        crossings: &SeamCrossings,
        regions: &[CompositeRegion],
        maps: &[(&wgpu::Texture, wgpu::ColorWrites)],
        submitted: &mut MipsDirty,
    ) -> Result<(), String> {
        if maps.is_empty() || crossings.pairs.is_empty() {
            return Ok(());
        }

        // The pairs count the set's texels, which a display halved by its shift does not have
        if maps.iter().any(|(texture, _)| (texture.width(), texture.height()) != crossings.size) {
            return Err("Padding across UV seams needs the display at the texture set's full resolution.".into());
        }

        let touched = crossings.touched_by(regions);
        if touched.is_empty() {
            return Ok(());
        }

        let count = u32::try_from(touched.len()).map_err(|_| "Too many texels pad across UV seams for the GPU.")?;
        let limits = device.limits();
        let largest = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        if u64::from(count) * VALUE_BYTES > largest {
            return Err("Padding across UV seams exceeds the adapter's storage-buffer limit.".into());
        }

        let pairs = if regions.is_empty() { self.whole_list(device, &crossings.pairs, &touched)? } else { upload_pairs(device, &touched)? };
        let values = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tc_seam_crossing_values"),
            size: u64::from(count) * VALUE_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX,
            mapped_at_creation: false,
        });
        let groups = count.div_ceil(GATHER_GROUP);
        let columns = groups.min(limits.max_compute_workgroups_per_dimension);
        let rows = groups.div_ceil(columns);
        let (width, height) = crossings.size;
        let uniform = upload_composite_buffer(
            device,
            "tc_seam_crossing_params",
            bytemuck::cast_slice(&[count, width, height, columns * GATHER_GROUP]),
            wgpu::BufferUsages::UNIFORM,
        )?;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("tc_seam_crossing") });
        for &(texture, components) in maps {
            let source = texture.create_view(&wgpu::TextureViewDescriptor { base_mip_level: 0, mip_level_count: Some(1), ..Default::default() });
            let gather = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tc_seam_crossing_gather"),
                layout: &self.gather.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&source) },
                    wgpu::BindGroupEntry { binding: 2, resource: pairs.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: values.as_entire_binding() },
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("tc_seam_crossing_gather"), timestamp_writes: None });
                pass.set_pipeline(&self.gather);
                pass.set_bind_group(0, &gather, &[]);
                pass.dispatch_workgroups(columns, rows, 1);
            }

            let scatter = self.scatter_pipeline(device, texture.format(), components);
            let placement = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tc_seam_crossing_place"),
                layout: &scatter.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() }],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tc_seam_crossing_place"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &source,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&scatter);
            pass.set_bind_group(0, &placement, &[]);
            pass.set_vertex_buffer(0, pairs.slice(..));
            pass.set_vertex_buffer(1, values.slice(..));
            pass.draw(0..count, 0..1);
        }
        queue.submit([encoder.finish()]);

        // The padding texels written, for the mip chain
        let mut min = [u32::MAX; 2];
        let mut max = [0; 2];
        for &[texel, _] in &touched {
            let at = [texel % width, texel / width];
            min = [min[0].min(at[0]), min[1].min(at[1])];
            max = [max[0].max(at[0] + 1), max[1].max(at[1] + 1)];
        }
        submitted.include(CompositeRegion::from_pixels(min, max));
        Ok(())
    }

    /// The whole list's buffer, uploaded the first time `crossed` is drawn
    fn whole_list(&mut self, device: &wgpu::Device, crossed: &Arc<CrossedList>, pairs: &[[u32; 2]]) -> Result<wgpu::Buffer, String> {
        self.pairs.retain(|(list, _)| list.strong_count() != 0);
        let key = Arc::downgrade(crossed);
        if let Some((_, buffer)) = self.pairs.iter().find(|(list, _)| list.ptr_eq(&key)) {
            return Ok(buffer.clone());
        }

        let buffer = upload_pairs(device, pairs)?;
        self.pairs.push((key, buffer.clone()));
        Ok(buffer)
    }

    fn scatter_pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat, components: wgpu::ColorWrites) -> wgpu::RenderPipeline {
        if let Some((_, pipeline)) = self.scatter.iter().find(|(key, _)| *key == (format, components)) {
            return pipeline.clone();
        }

        let buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: 8,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 0, shader_location: 0 }],
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: VALUE_BYTES,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 0, shader_location: 1 }],
            }),
        ];
        let pipeline = device.cached_render_pipeline(wgpu::RenderPipelineDescriptor {
            label: Some("tc_seam_crossing_place"),
            layout: None,
            vertex: wgpu::VertexState { module: &self.module, entry_point: Some("place"), buffers: &buffers, compilation_options: Default::default() },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::PointList, ..Default::default() },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &self.module,
                entry_point: Some("fill"),
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: components })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        self.scatter.push(((format, components), pipeline.clone()));
        pipeline
    }
}

fn upload_pairs(device: &wgpu::Device, pairs: &[[u32; 2]]) -> Result<wgpu::Buffer, String> {
    upload_composite_buffer(device, "tc_seam_crossing_pairs", bytemuck::cast_slice(pairs), wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX)
}
