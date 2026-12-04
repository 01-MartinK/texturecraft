//! The built-in library alphas generated on the GPU (`shaders/alpha_gen.wgsl`) at the size a
//! brush needs, with their mip chain: the brush's tip texture. The CPU generators in
//! `texturecraft_paint::alphas` stay the GPU-off path and the oracle.

use texturecraft_paint::alphas::{AA, AlphaSpec, MIN_LEVEL};
use wgpu::util::DeviceExt;

/// Texels one submission of the generator draws: larger tips split into bands of rows (the tests
/// split their tips too)
const BAND_TEXELS: u32 = if cfg!(test) { 1 << 18 } else { 1 << 22 };

/// The generator's compiled passes, created on first use
pub(crate) struct AlphaGenerator {
    generate: wgpu::ComputePipeline,
    downsample: wgpu::ComputePipeline,
}

/// Mip levels of a square alpha of `side` texels: halved down to [`MIN_LEVEL`], as the CPU image
pub(crate) fn alpha_levels(side: u32) -> u32 {
    let mut levels = 1;
    while side >> levels >= MIN_LEVEL as u32 {
        levels += 1;
    }
    levels
}

impl AlphaGenerator {
    pub(crate) fn new(device: &wgpu::Device) -> AlphaGenerator {
        let source = [include_str!("shaders/noise.wgsl"), include_str!("shaders/alpha_gen.wgsl")].join("\n");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("tc_alpha_gen"), source: wgpu::ShaderSource::Wgsl(source.into()) });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("tc_alpha_gen"),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        AlphaGenerator { generate: pipeline("generate"), downsample: pipeline("downsample") }
    }

    /// `spec` drawn at `side` texels a side (one sample per texel centre) into a new R32Float
    /// texture with its mip chain (each level the mean of 2×2 texels of the one above)
    pub(crate) fn generate(&self, device: &wgpu::Device, queue: &wgpu::Queue, spec: &AlphaSpec, side: u32) -> wgpu::Texture {
        let levels = alpha_levels(side);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tc_library_alpha"),
            size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let level = |mip: u32| texture.create_view(&wgpu::TextureViewDescriptor { base_mip_level: mip, mip_level_count: Some(1), ..Default::default() });

        let mut words = [0u32; 16];
        words[..4].copy_from_slice(&[spec.kind, side, spec.seed, spec.items.len() as u32]);
        for (word, value) in words[4..12].iter_mut().zip(spec.values) {
            *word = value.to_bits();
        }
        words[12] = AA.to_bits();

        // A storage binding is never empty
        let items: Vec<[f32; 4]> = if spec.items.is_empty() { vec![[0.0; 4]] } else { spec.items.clone() };
        let items = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tc_library_alpha_items"),
            contents: bytemuck::cast_slice(&items),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let top_level = level(0);

        // Large tips generate in bands of rows (the first row in word 13), each its own
        // submission, so no single dispatch runs long
        let band_rows = ((BAND_TEXELS / side).max(8) & !7).min(side);
        for top in (0..side).step_by(band_rows as usize) {
            words[13] = top;
            let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("tc_library_alpha_spec"),
                contents: bytemuck::cast_slice(&words),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let entries = [
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: items.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&top_level) },
            ];
            let bind_group =
                device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.generate.get_bind_group_layout(0), entries: &entries });
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("tc_library_alpha") });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("tc_library_alpha"), timestamp_writes: None });
            pass.set_pipeline(&self.generate);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(side.div_ceil(8), band_rows.min(side - top).div_ceil(8), 1);
            drop(pass);
            queue.submit([encoder.finish()]);
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("tc_library_alpha") });
        for mip in 1..levels {
            let (above, below) = (level(mip - 1), level(mip));
            let entries = [
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&below) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&above) },
            ];
            let bind_group =
                device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.downsample.get_bind_group_layout(0), entries: &entries });
            dispatch(&mut encoder, &self.downsample, &bind_group, side >> mip);
        }
        queue.submit([encoder.finish()]);
        texture
    }
}

fn dispatch(encoder: &mut wgpu::CommandEncoder, pipeline: &wgpu::ComputePipeline, bind_group: &wgpu::BindGroup, side: u32) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("tc_library_alpha"), timestamp_writes: None });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    let groups = side.div_ceil(8);
    pass.dispatch_workgroups(groups, groups, 1);
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use texturecraft_paint::alphas::{LibraryAlphaParams, library};

    use super::*;
    use crate::headless::Headless;
    use crate::readback::Readback;

    /// Every library alpha of `category` generated on the GPU at a side past the CPU image's
    /// 512 texels matches the CPU generator rendered at that side (one sample per texel), with
    /// its first mip level the mean of the finest level's 2×2 blocks
    fn family_matches_the_cpu(category: &str) {
        let Some(gpu) = Headless::for_required_tests() else { return };
        let generator = AlphaGenerator::new(&gpu.device);
        let side = 1024;
        let alphas: Vec<_> = library().iter().filter(|alpha| alpha.category == category).collect();
        assert!(!alphas.is_empty(), "{category}");
        for alpha in alphas {
            // The defaults, then every setting halfway through its range
            let halfway: LibraryAlphaParams = alpha.options().iter().map(|option| (option.control, (option.minimum + option.maximum) * 0.5)).collect();
            for params in [LibraryAlphaParams::new(), halfway] {
                let texture = generator.generate(&gpu.device, &gpu.queue, &alpha.gpu_spec(&params), side);
                let (width, height, bytes) = Readback::blocking(&gpu.device, &gpu.queue, &texture).unwrap();
                assert_eq!((width, height), (side, side));
                let on_gpu: Vec<f32> = bytemuck::pod_collect_to_vec(&bytes);
                let on_cpu = alpha.render_configured(side as usize, 1, &params);
                let differing = on_gpu.iter().zip(&on_cpu).filter(|(g, c)| (*g - *c).abs() > 0.02).count();
                assert!(differing * 200 <= on_cpu.len(), "{} {params:?}: {differing} texels differ", alpha.id);

                let (half, _, bytes) = Readback::blocking_level(&gpu.device, &gpu.queue, &texture, 1).unwrap();
                let level: Vec<f32> = bytemuck::pod_collect_to_vec(&bytes);
                let at = |x: u32, y: u32| on_gpu[(y * side + x) as usize];
                for (texel, value) in level.iter().enumerate() {
                    let (x, y) = (texel as u32 % half, texel as u32 / half);
                    let mean = (at(2 * x, 2 * y) + at(2 * x + 1, 2 * y) + at(2 * x, 2 * y + 1) + at(2 * x + 1, 2 * y + 1)) * 0.25;
                    assert!((value - mean).abs() < 1e-5, "{}: mip", alpha.id);
                }
            }
        }
    }

    #[test]
    fn basic_alphas_generate_on_the_gpu_as_on_the_cpu() {
        family_matches_the_cpu("Basic");
    }

    #[test]
    fn grunge_alphas_generate_on_the_gpu_as_on_the_cpu() {
        family_matches_the_cpu("Grunge");
    }

    #[test]
    fn organic_alphas_generate_on_the_gpu_as_on_the_cpu() {
        family_matches_the_cpu("Organic");
    }

    #[test]
    fn hard_surface_alphas_generate_on_the_gpu_as_on_the_cpu() {
        family_matches_the_cpu("Hard surface");
    }

    #[test]
    fn stencil_letters_generate_on_the_gpu_as_on_the_cpu() {
        family_matches_the_cpu("Stencil letters");
    }
}
