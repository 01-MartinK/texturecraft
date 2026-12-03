//! The projector depth grid rasterized on the GPU (shaders/projector_depth.wgsl), from the CPU
//! raster's own setup ([`GridSetup`]) and to its rules, on every cell of the grid: no coarser grid
//! for a mesh whose triangles cover many cells.

use texturecraft_compose::projector_depth::{EDGE_TOLERANCE, GridSetup, MAX_SLOPE, MIN_SCREEN_AREA};
use texturecraft_geom::Mesh;
use texturecraft_geom::glam::Vec2;
use wgpu::util::DeviceExt;

/// Invocations per workgroup (`@workgroup_size` in projector_depth.wgsl)
const WORKGROUP: u32 = 64;

/// Invocations per dispatch row: WebGPU allows 65535 workgroups along one dimension
const ROW_STRIDE: u32 = 65_535 * WORKGROUP;

/// What one grid rasterizes: the mesh's corners in the view and the triangles the view sees
#[derive(Debug)]
pub(crate) struct GridJob {
    corners: Vec<[f32; 4]>,
    triangles: Vec<[u32; 4]>,
    origin: Vec2,
    cell: Vec2,
    pub(crate) side: u32,
}

impl GridJob {
    pub(crate) fn new(setup: &GridSetup, mesh: &Mesh) -> Self {
        let corners = setup.projected.iter().map(|corner| corner.map_or([0.0; 4], |corner| corner.extend(1.0).to_array())).collect();
        let seen = |index: u32| setup.projected.get(index as usize).is_some_and(Option::is_some);
        let triangles =
            mesh.indices.as_chunks::<3>().0.iter().filter(|indices| indices.iter().all(|&index| seen(index))).map(|&[a, b, c]| [a, b, c, 0]).collect();
        Self { corners, triangles, origin: setup.origin, cell: setup.cell, side: setup.grid_side as u32 }
    }

    /// Words per output row: three per cell, padded to the copy alignment
    fn row_words(&self) -> u32 {
        (self.side * 3).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT / 4)
    }
}

/// The compiled passes of projector_depth.wgsl
pub(crate) struct GpuProjectorDepth {
    layout: wgpu::BindGroupLayout,
    clear: wgpu::ComputePipeline,
    nearness: wgpu::ComputePipeline,
    nearest: wgpu::ComputePipeline,
    write: wgpu::ComputePipeline,
}

impl GpuProjectorDepth {
    /// The passes, or the device's error compiling them
    pub(crate) fn new(device: &wgpu::Device) -> Result<Self, String> {
        crate::gpu_trace::scoped(device, "GPU projector depth pipelines", || Self::compile(device))
    }

    fn compile(device: &wgpu::Device) -> Self {
        let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tc_projector_depth"),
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
            label: Some("tc_projector_depth"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tc_projector_depth"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/projector_depth.wgsl").into()),
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("tc_projector_depth"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self { clear: pipeline("clear"), nearness: pipeline("nearest_nearness"), nearest: pipeline("nearest_triangle"), write: pipeline("write_cells"), layout }
    }

    /// Rasterize `job` and copy its plane (per cell its nearness and slope across and up, row by
    /// row) into `texture` at `origin` (x, y, layer).
    pub(crate) fn raster_into(
        &self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        job: &GridJob,
        texture: &wgpu::Texture,
        origin: [u32; 3],
    ) -> Result<(), String> {
        // A limit is a refusal (the CPU composites the set), not a device error
        let limits = device.limits();
        let binding = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        let largest = [job.corners.len() * 16, job.triangles.len() * 16, job.row_words() as usize * job.side as usize * 4].into_iter().max().unwrap_or(0);
        if largest as u64 > binding {
            return Err("The mesh's projector depth grid exceeds this GPU's buffer limit.".into());
        }

        crate::gpu_trace::scoped(device, "GPU projector depth", || {
            let (mut encoder, front) = self.encode(device, job);
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &front,
                    layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(job.row_words() * 4), rows_per_image: None },
                },
                wgpu::TexelCopyTextureInfo { origin: wgpu::Origin3d { x: origin[0], y: origin[1], z: origin[2] }, ..texture.as_image_copy() },
                wgpu::Extent3d { width: job.side * 3, height: job.side, depth_or_array_layers: 1 },
            );
            queue.submit([encoder.finish()]);
        })
    }

    /// The passes of `job` into a new encoder, and the buffer they write the plane to
    fn encode(&self, device: &wgpu::Device, job: &GridJob) -> (wgpu::CommandEncoder, wgpu::Buffer) {
        let cells = u64::from(job.side) * u64::from(job.side);
        let params: [u32; 12] = [
            job.origin.x.to_bits(),
            job.origin.y.to_bits(),
            job.cell.x.to_bits(),
            job.cell.y.to_bits(),
            job.side,
            job.triangles.len() as u32,
            ROW_STRIDE,
            job.row_words(),
            MAX_SLOPE.to_bits(),
            MIN_SCREEN_AREA.to_bits(),
            EDGE_TOLERANCE.to_bits(),
            0,
        ];
        let init = |label: &str, contents: &[u8]| {
            // A binding needs at least one element
            let contents = if contents.is_empty() { &[0; 16][..] } else { contents };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage: wgpu::BufferUsages::STORAGE })
        };
        let scratch = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tc_projector_depth_params"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let corners = init("tc_projector_depth_corners", bytemuck::cast_slice(&job.corners));
        let triangles = init("tc_projector_depth_triangles", bytemuck::cast_slice(&job.triangles));
        let nearness = scratch("tc_projector_depth_nearness", cells * 4);
        let nearest = scratch("tc_projector_depth_nearest", cells * 4);
        let front = scratch("tc_projector_depth_front", u64::from(job.row_words()) * u64::from(job.side) * 4);
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tc_projector_depth"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: corners.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: triangles.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: nearness.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: nearest.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: front.as_entire_binding() },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("tc_projector_depth") });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("tc_projector_depth"), timestamp_writes: None });
            pass.set_bind_group(0, &bind, &[]);
            let mut dispatch = |pipeline: &wgpu::ComputePipeline, invocations: u64| {
                let groups = invocations.div_ceil(u64::from(WORKGROUP)).max(1);
                let row = u64::from(ROW_STRIDE / WORKGROUP);
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups(groups.min(row) as u32, groups.div_ceil(row) as u32, 1);
            };
            dispatch(&self.clear, cells);
            dispatch(&self.nearness, job.triangles.len() as u64);
            dispatch(&self.nearest, job.triangles.len() as u64);
            dispatch(&self.write, cells);
        }
        (encoder, front)
    }

    /// The plane of `job` read back, row by row without padding (tests compare it with the CPU grid)
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn read(&self, (device, queue): (&wgpu::Device, &wgpu::Queue), job: &GridJob) -> Result<Vec<f32>, String> {
        let (mut encoder, front) = self.encode(device, job);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tc_projector_depth_staging"),
            size: front.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&front, 0, &staging, 0, front.size());
        queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).map_err(|error| error.to_string())?;
        let words: Vec<f32> = bytemuck::cast_slice(&slice.get_mapped_range().map_err(|error| error.to_string())?).to_vec();
        let (row, width) = (job.row_words() as usize, job.side as usize * 3);
        Ok(words.chunks(row).flat_map(|line| line[..width].iter().copied()).collect())
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::sync::Arc;

    use texturecraft_compose::projector_depth::{CELL_BUDGET, GRID_SIDE, ProjectorDepth};
    use texturecraft_compose::projector_view::ProjectorView;
    use texturecraft_core::{Projection, Projector, UvTransform};
    use texturecraft_geom::glam::Vec3;

    use super::*;
    use crate::headless::Headless;

    /// `count` tilted squares stacked along +Z, each covering most of the view: more cell visits
    /// than the CPU raster's budget at the full grid
    fn stacked_squares(count: usize) -> Mesh {
        let mut mesh = Mesh::default();
        for index in 0..count {
            let (z, left) = (index as f32 * 0.003, -1.0 + index as f32 * 0.002);
            let first = mesh.positions.len() as u32;
            mesh.positions.extend([
                Vec3::new(left, -1.0, z + 0.1 * left),
                Vec3::new(1.0, -1.0, z + 0.1),
                Vec3::new(1.0, 1.0, z + 0.1 + 0.05),
                Vec3::new(left, 1.0, z + 0.1 * left + 0.05),
            ]);
            mesh.indices.extend([first, first + 1, first + 2, first, first + 2, first + 3]);
        }
        mesh
    }

    /// The GPU keeps the full grid for a mesh past the CPU raster's cell budget, and each cell
    /// holds what the CPU raster finds at that grid without a budget
    #[test]
    fn the_gpu_grid_keeps_full_resolution_and_matches_the_cpu_raster() {
        let Some(gpu) = Headless::for_required_tests() else { return };
        let mesh = Arc::new(stacked_squares(300));
        let projection =
            Projection::Planar { scale: 1.0, axis: 2, offset: [0.0; 3], uv: UvTransform::default(), projector: Projector::depth_culled(), placed: None };
        let view = ProjectorView::of(&projection, mesh.bounds()).unwrap();
        assert!(mesh.triangle_count() * GRID_SIDE * GRID_SIDE / 2 > CELL_BUDGET, "the mesh exceeds the CPU budget");
        assert!(ProjectorDepth::build(view, &mesh).unwrap().grid().grid_side < GRID_SIDE, "the CPU raster falls back to a coarser grid");

        let grids = super::super::depth_grids(&mesh, &[(projection, None)]);
        let grid = grids[0].as_ref().unwrap()[0].clone().unwrap();
        assert_eq!(grid.side as usize, GRID_SIDE, "the GPU route keeps the full grid");

        let passes = GpuProjectorDepth::new(&gpu.device).unwrap();
        let actual = passes.read((&gpu.device, &gpu.queue), grid.plane.raster.as_deref().unwrap()).unwrap();
        let cpu = ProjectorDepth::build_for_copy(view, &mesh, None, GRID_SIDE, usize::MAX).unwrap();
        let expected = cpu.grid();
        assert_eq!((grid.origin, grid.cell, grid.unit), (expected.origin, expected.cell, expected.nearness_unit));
        assert_eq!(actual.len(), expected.front.len() * 3);
        let close = |gpu: f32, cpu: f32| if cpu.is_finite() { (gpu - cpu).abs() <= 1e-4 * (1.0 + cpu.abs()) } else { gpu == cpu };
        let differing =
            actual.as_chunks::<3>().0.iter().zip(expected.front).filter(|(gpu, cpu)| !gpu.iter().zip(cpu.iter()).all(|(&gpu, &cpu)| close(gpu, cpu))).count();
        let covered = expected.front.iter().filter(|cell| cell[0].is_finite()).count();
        assert!(covered > expected.front.len() / 2, "the squares cover the view");
        assert!(differing * 200 <= covered, "{differing} of {covered} cells differ");
    }
}
