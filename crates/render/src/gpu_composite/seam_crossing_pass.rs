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
    /// The Orm map's gather with the unmultiplied occlusion channel, made the first time a set needs it
    gather_occlusion: Option<wgpu::ComputePipeline>,
    /// One per target format, written components and whether it multiplies in the padding texel's bake
    scatter: Vec<((wgpu::TextureFormat, wgpu::ColorWrites, bool), wgpu::RenderPipeline)>,
    /// Each padding map's whole list, uploaded once per display shift
    pairs: Vec<(Weak<CrossedList>, u32, wgpu::Buffer)>,
}

impl SeamCrossingPass {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tc_seam_crossing"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/seam_crossing.wgsl").into()),
        });
        let gather = gather_pipeline(device, &module, "gather");
        Self { module, gather, gather_occlusion: None, scatter: Vec::new(), pairs: Vec::new() }
    }

    /// Free the uploaded lists
    pub(super) fn release(&mut self) {
        self.pairs.clear();
    }

    /// Copy the crossing padding texels a composite of `regions` (set texels, none: the whole set)
    /// touched in each display map of `maps`, in its components that cross, adding them to
    /// `submitted`. `occlusion`: the composite's seam occlusion output when the Orm map needs it.
    pub(super) fn run(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        crossings: &SeamCrossings,
        regions: &[CompositeRegion],
        (maps, occlusion): (&[(&wgpu::Texture, wgpu::ColorWrites, bool)], Option<&wgpu::Texture>),
        submitted: &mut MipsDirty,
    ) -> Result<(), String> {
        let Some(&(first, _, _)) = maps.first() else { return Ok(()) };
        if crossings.pairs.is_empty() {
            return Ok(());
        }

        // The display halves the set `shift` times (`display_dims`)
        let (width, height) = (first.width(), first.height());
        let shift = (0..u32::BITS)
            .find(|&shift| ((crossings.size.0 >> shift).max(1), (crossings.size.1 >> shift).max(1)) == (width, height))
            .ok_or("The display maps do not match the texture set's padding across UV seams.")?;
        if maps.iter().any(|(texture, _, _)| (texture.width(), texture.height()) != (width, height))
            || occlusion.is_some_and(|texture| (texture.width(), texture.height()) != (width, height))
        {
            return Err("The display maps do not match the texture set's padding across UV seams.".into());
        }

        let touched = crossings.touched_by(regions, shift);
        if touched.is_empty() {
            return Ok(());
        }

        let count = u32::try_from(touched.len()).map_err(|_| "Too many texels pad across UV seams for the GPU.")?;
        let limits = device.limits();
        let largest = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        if u64::from(count) * VALUE_BYTES > largest {
            return Err("Padding across UV seams exceeds the adapter's storage-buffer limit.".into());
        }

        let pairs = if regions.is_empty() { self.whole_list(device, (&crossings.pairs, shift), &touched)? } else { upload_pairs(device, &touched)? };
        let values = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tc_seam_crossing_values"),
            size: u64::from(count) * VALUE_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX,
            mapped_at_creation: false,
        });
        let groups = count.div_ceil(GATHER_GROUP);
        let columns = groups.min(limits.max_compute_workgroups_per_dimension);
        let rows = groups.div_ceil(columns);
        let uniform = upload_composite_buffer(
            device,
            "tc_seam_crossing_params",
            bytemuck::cast_slice(&[count, width, height, columns * GATHER_GROUP]),
            wgpu::BufferUsages::UNIFORM,
        )?;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("tc_seam_crossing") });
        let occlusion_view = occlusion.map(|texture| texture.create_view(&wgpu::TextureViewDescriptor::default()));
        for &(texture, components, multiplies) in maps {
            let occlusion_view = if multiplies { Some(occlusion_view.as_ref().ok_or("The seam occlusion output is missing.")?) } else { None };
            let source = texture.create_view(&wgpu::TextureViewDescriptor { base_mip_level: 0, mip_level_count: Some(1), ..Default::default() });
            let gather = match occlusion_view {
                Some(_) => self.gather_occlusion.get_or_insert_with(|| gather_pipeline(device, &self.module, "gather_occlusion")).clone(),
                None => self.gather.clone(),
            };
            let mut entries = vec![
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&source) },
                wgpu::BindGroupEntry { binding: 2, resource: pairs.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: values.as_entire_binding() },
            ];
            entries.extend(occlusion_view.map(|view| wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(view) }));
            let gathering = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tc_seam_crossing_gather"),
                layout: &gather.get_bind_group_layout(0),
                entries: &entries,
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("tc_seam_crossing_gather"), timestamp_writes: None });
                pass.set_pipeline(&gather);
                pass.set_bind_group(0, &gathering, &[]);
                pass.dispatch_workgroups(columns, rows, 1);
            }

            let scatter = self.scatter_pipeline(device, texture.format(), components, multiplies);
            let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() }];
            entries.extend(occlusion_view.map(|view| wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(view) }));
            let placement = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tc_seam_crossing_place"),
                layout: &scatter.get_bind_group_layout(0),
                entries: &entries,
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

    /// The whole list's buffer for a display halved `shift` times, uploaded the first time it is drawn
    fn whole_list(&mut self, device: &wgpu::Device, (crossed, shift): (&Arc<CrossedList>, u32), pairs: &[[u32; 2]]) -> Result<wgpu::Buffer, String> {
        self.pairs.retain(|(list, _, _)| list.strong_count() != 0);
        let key = Arc::downgrade(crossed);
        if let Some((_, _, buffer)) = self.pairs.iter().find(|(list, listed, _)| list.ptr_eq(&key) && *listed == shift) {
            return Ok(buffer.clone());
        }

        let buffer = upload_pairs(device, pairs)?;
        self.pairs.push((key, shift, buffer.clone()));
        Ok(buffer)
    }

    fn scatter_pipeline(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        components: wgpu::ColorWrites,
        multiplies: bool,
    ) -> wgpu::RenderPipeline {
        if let Some((_, pipeline)) = self.scatter.iter().find(|(key, _)| *key == (format, components, multiplies)) {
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
                entry_point: Some(if multiplies { "fill_occlusion" } else { "fill" }),
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: components })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        self.scatter.push(((format, components, multiplies), pipeline.clone()));
        pipeline
    }
}

fn gather_pipeline(device: &wgpu::Device, module: &wgpu::ShaderModule, entry_point: &'static str) -> wgpu::ComputePipeline {
    device.cached_compute_pipeline(wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: None,
        module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn upload_pairs(device: &wgpu::Device, pairs: &[[u32; 2]]) -> Result<wgpu::Buffer, String> {
    upload_composite_buffer(device, "tc_seam_crossing_pairs", bytemuck::cast_slice(pairs), wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX)
}
