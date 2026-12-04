//! The paint camera's eye-distance buffer ([`EyeDepth`]) rasterized on the GPU, from the same
//! screen points and depth keys as the software raster ([`DepthRaster`]) and to the same rules,
//! at any size the device's buffers allow.

use texturecraft_geom::{Mesh, OrbitCamera};
use texturecraft_paint::visibility::MIN_SCREEN_AREA;
use texturecraft_paint::{DepthRaster, EyeDepth};
use wgpu::util::DeviceExt;

/// Invocations per workgroup (`@workgroup_size` in eye_depth.wgsl)
const WORKGROUP: u32 = 64;

/// Invocations per dispatch row: WebGPU allows 65535 workgroups along one dimension
const ROW_STRIDE: u32 = 65_535 * WORKGROUP;

/// The compiled passes of eye_depth.wgsl
pub struct GpuEyeDepth {
    layout: wgpu::BindGroupLayout,
    clear: wgpu::ComputePipeline,
    depth: wgpu::ComputePipeline,
    nearest: wgpu::ComputePipeline,
    distance: wgpu::ComputePipeline,
}

impl GpuEyeDepth {
    /// The passes, or the device's error compiling them
    pub fn new(device: &wgpu::Device) -> Result<Self, String> {
        crate::gpu_trace::scoped(device, "GPU paint visibility pipelines", || Self::compile(device))
    }

    fn compile(device: &wgpu::Device) -> Self {
        let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tc_eye_depth"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                storage(1, true),
                storage(2, true),
                storage(3, false),
                storage(4, false),
                storage(5, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tc_eye_depth"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tc_eye_depth"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/eye_depth.wgsl").into()),
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("tc_eye_depth"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self { clear: pipeline("clear"), depth: pipeline("nearest_depth"), nearest: pipeline("nearest_triangle"), distance: pipeline("eye_distance"), layout }
    }

    /// [`EyeDepth::rasterize`] of `mesh` seen by `camera` at `width × height` on the GPU: only the
    /// triangles `include` accepts, and the nearest triangle per pixel when `record_triangles`.
    pub fn render(
        &self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        mesh: &Mesh,
        camera: &OrbitCamera,
        (width, height): (u32, u32),
        record_triangles: bool,
        include: impl Fn(usize) -> bool,
    ) -> Result<EyeDepth, String> {
        let raster = DepthRaster::new(mesh, camera, width, height, record_triangles)?;
        let pixels = u64::from(raster.width) * u64::from(raster.height);
        let bytes = pixels.checked_mul(4).filter(|&bytes| bytes <= device.limits().max_storage_buffer_binding_size && pixels <= u64::from(u32::MAX));
        let Some(bytes) = bytes else {
            return Err(format!("A {}×{} depth buffer exceeds this GPU's buffer limit.", raster.width, raster.height));
        };

        let vertices: Vec<[f32; 4]> =
            raster.screen.iter().zip(&raster.vertex_depth).map(|(point, &key)| point.map_or([0.0; 4], |point| [point.x, point.y, key, 1.0])).collect();
        let triangles: Vec<[u32; 4]> = (0..mesh.triangle_count())
            .filter(|&triangle| include(triangle))
            .filter_map(|triangle| {
                let [a, b, c] = mesh.tri(triangle)?;
                Some([a as u32, b as u32, c as u32, triangle as u32])
            })
            .collect();
        let params: [u32; 12] = [
            raster.width,
            raster.height,
            triangles.len() as u32,
            ROW_STRIDE,
            raster.depth_range.start().to_bits(),
            raster.depth_range.end().to_bits(),
            raster.edge_tolerance.to_bits(),
            MIN_SCREEN_AREA.to_bits(),
            raster.scale.x.to_bits(),
            raster.scale.y.to_bits(),
            u32::from(raster.ortho),
            0,
        ];

        // Allocation failures (out of memory) come back as errors, not as wgpu's default panic
        let staging = crate::gpu_trace::scoped(device, "GPU paint visibility", || {
            let init = |label: &str, contents: &[u8]| {
                // A binding needs at least one element
                let contents = if contents.is_empty() { &[0; 16][..] } else { contents };
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage: wgpu::BufferUsages::STORAGE })
            };
            let scratch = |label: &str, size: u64, usage: wgpu::BufferUsages| {
                device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
            };
            let readable = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
            // Only the recorded pass writes triangle numbers; otherwise the binding needs one element
            let nearest_bytes = if record_triangles { bytes } else { 16 };
            let (depth_keys, nearest, distance) = (
                scratch("tc_eye_depth_keys", bytes, readable),
                scratch("tc_eye_depth_nearest", nearest_bytes, readable),
                scratch("tc_eye_depth_distance", bytes, readable),
            );
            let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("tc_eye_depth_params"),
                contents: bytemuck::cast_slice(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let vertex_buffer = init("tc_eye_depth_vertices", bytemuck::cast_slice(&vertices));
            let triangle_buffer = init("tc_eye_depth_triangles", bytemuck::cast_slice(&triangles));
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tc_eye_depth"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: vertex_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: triangle_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: depth_keys.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: nearest.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: distance.as_entire_binding() },
                ],
            });

            let read_bytes = if record_triangles { bytes * 2 } else { bytes };
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tc_eye_depth_staging"),
                size: read_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("tc_eye_depth") });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("tc_eye_depth"), timestamp_writes: None });
                pass.set_bind_group(0, &bind, &[]);
                let mut dispatch = |pipeline: &wgpu::ComputePipeline, invocations: u64| {
                    let groups = invocations.div_ceil(u64::from(WORKGROUP)).max(1);
                    let row = u64::from(ROW_STRIDE / WORKGROUP);
                    pass.set_pipeline(pipeline);
                    pass.dispatch_workgroups(groups.min(row) as u32, groups.div_ceil(row) as u32, 1);
                };
                dispatch(&self.clear, pixels);
                dispatch(&self.depth, triangles.len() as u64);
                if record_triangles {
                    dispatch(&self.nearest, triangles.len() as u64);
                }
                dispatch(&self.distance, pixels);
            }
            encoder.copy_buffer_to_buffer(&distance, 0, &staging, 0, bytes);
            if record_triangles {
                encoder.copy_buffer_to_buffer(&nearest, 0, &staging, bytes, bytes);
            }
            queue.submit([encoder.finish()]);
            staging
        })?;

        let slice = staging.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| drop(sender.send(result)));
        device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).map_err(|error| error.to_string())?;
        receiver.recv().map_err(|error| error.to_string())?.map_err(|error| error.to_string())?;
        let data = slice.get_mapped_range().map_err(|error| error.to_string())?;
        let words: &[u32] = bytemuck::try_cast_slice(&data[..]).map_err(|error| error.to_string())?;
        let (dist, triangle) = words.split_at(pixels as usize);
        let dist: Vec<f32> = dist.iter().copied().map(f32::from_bits).collect();
        let triangle = triangle.to_vec();
        drop(data);
        staging.unmap();
        Ok(raster.finish(dist, triangle))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::headless::Headless;
    use texturecraft_geom::glam::Vec3;
    use texturecraft_geom::primitives;

    /// The GPU buffer is the software raster's (a few silhouette pixels may round the other way),
    /// for depth alone and with triangles, perspective and orthographic, at a size the software
    /// raster used to cap
    #[test]
    fn gpu_eye_depth_matches_the_software_raster() {
        let Some(gpu) = Headless::for_required_tests() else { return };
        let eye_depth = GpuEyeDepth::new(&gpu.device).unwrap();
        let mut mesh = primitives::sphere(1.0, 48, 24);
        mesh.append(&primitives::cube(0.6));
        for (ortho, size, record) in [(false, (5000, 40), true), (true, (96, 80), false)] {
            let mut camera = OrbitCamera { yaw: 0.6, pitch: 0.4, ortho, ..Default::default() };
            camera.frame(Vec3::splat(-1.0), Vec3::splat(1.0));
            let include = |triangle: usize| triangle % 7 != 3;
            let cpu = EyeDepth::rasterize(&mesh, &camera, size.0, size.1, record, include);
            let actual = eye_depth.render((&gpu.device, &gpu.queue), &mesh, &camera, size, record, include).unwrap();
            assert_eq!((actual.width, actual.height), size, "the GPU keeps the requested size");
            assert_eq!(actual.triangle.len(), cpu.triangle.len());
            let mut differing = 0;
            for (index, (gpu_distance, cpu_distance)) in actual.dist.iter().zip(&cpu.dist).enumerate() {
                let same_distance = if *cpu_distance == f32::MAX || *gpu_distance == f32::MAX {
                    gpu_distance == cpu_distance
                } else {
                    (gpu_distance - cpu_distance).abs() <= 1e-4 * cpu_distance.abs()
                };
                let same_triangle = cpu.triangle.get(index) == actual.triangle.get(index);
                differing += usize::from(!same_distance || !same_triangle);
            }
            let covered = cpu.dist.iter().filter(|distance| **distance != f32::MAX).count();
            assert!(covered > 0, "the camera sees the mesh");
            assert!(differing * 200 <= covered, "ortho {ortho}: {differing} of {covered} pixels differ");
        }
    }
}
