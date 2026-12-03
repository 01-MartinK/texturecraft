//! Small material pictures (shelf and orb previews) composited on the GPU by a renderer of their
//! own, so they never touch the viewport's texture sets.

use std::sync::Arc;

use texturecraft_compose::{BakedMaps, DisplayKind, ImageStore, PixelStore};
use texturecraft_core::Project;
use texturecraft_geom::{Mesh, UvGBuffer};

use crate::gpu_composite::CompositeProgram;
use crate::readback::Readback;
use crate::renderer::Renderer;

/// What a preview composites: texture set `ts` of `project` on `mesh`, at `gbuf`'s size, which
/// must be the set's size
pub struct PreviewInputs<'a> {
    pub project: &'a Project,
    pub ts: usize,
    pub pixels: &'a PixelStore,
    pub mesh: &'a Arc<Mesh>,
    pub gbuf: &'a Arc<UvGBuffer>,
    pub baked: &'a BakedMaps,
    pub images: &'a ImageStore,
}

/// Why a preview did not composite on the GPU
#[derive(Debug, PartialEq, Eq)]
pub enum PreviewFailure {
    /// The GPU compositor cannot take this material (the preview composites on the CPU)
    Refused(String),
    /// The GPU reported an error (after one retry when it ran out of memory)
    Device(String),
}

/// A renderer for previews, created on first use
#[derive(Default)]
pub struct PreviewCompositor {
    renderer: Option<Renderer>,
}

impl PreviewCompositor {
    /// The display maps `kinds` of `inputs` (row-major at the set's size, packed as
    /// `texturecraft_compose::tile_bytes` packs them), composited on the GPU. New pipelines
    /// compile before the composite returns (previews wait for them, the viewport does not).
    pub fn display_maps(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        inputs: &PreviewInputs,
        kinds: &[DisplayKind],
    ) -> Result<Vec<Vec<u8>>, PreviewFailure> {
        let refused = |reason: &str| PreviewFailure::Refused(reason.to_string());
        let set = inputs.project.texture_set(inputs.ts).map_err(|error| refused(&error.to_string()))?;
        let (width, height) = set.size();
        if (inputs.gbuf.width, inputs.gbuf.height) != (width, height) {
            return Err(refused("the preview's surface is not the texture set's size"));
        }

        let mut program = CompositeProgram::try_compile_region(inputs.project, inputs.pixels, inputs.ts, None).map_err(refused)?;
        program.set_surface_inputs(inputs.mesh, inputs.gbuf, Some(inputs.baked)).map_err(refused)?;
        program.set_tile_images(inputs.images);

        let renderer = self.renderer.get_or_insert_with(|| Renderer::new(device, queue, wgpu::TextureFormat::Rgba8Unorm));
        let sets: Vec<_> = inputs.project.texture_sets.iter().map(|set| (set.size(), set.material)).collect();
        let materials = inputs.project.texture_sets.iter().map(|set| set.material + 1).max().unwrap_or(1);
        renderer.set_texture_sets(device, queue, &sets, materials);

        // The composite frees its cached inputs and retries once when the GPU runs out of memory
        let classify = |error: String| {
            if crate::gpu_memory::is_device_error(&error) { PreviewFailure::Device(error) } else { PreviewFailure::Refused(error) }
        };
        renderer.composite_on_gpu(device, queue, inputs.ts, &program).map_err(classify)?;

        let textures = renderer.display_textures();
        let textures = textures.get(inputs.ts).ok_or_else(|| refused("texture set does not exist"))?;
        kinds
            .iter()
            .map(|&kind| {
                let texture = textures.get(kind as usize).ok_or_else(|| refused("display map does not exist"))?;
                let (w, h, bytes) = Readback::blocking(device, queue, texture)
                    .ok_or_else(|| PreviewFailure::Device(crate::gpu_memory::device_error("preview readback", "the map could not be read")))?;

                // A map the material does not write is one neutral texel
                match (w, h) {
                    (1, 1) => Ok(bytes.repeat((width * height) as usize)),
                    size if size == (width, height) => Ok(bytes),
                    _ => Err(refused("the GPU display map is not the texture set's size")),
                }
            })
            .collect()
    }

    /// Tests: make the next `attempts` composites run out of GPU memory
    #[cfg(any(test, feature = "test-support"))]
    pub fn fail_next_gpu_attempts(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, attempts: u32) {
        self.renderer.get_or_insert_with(|| Renderer::new(device, queue, wgpu::TextureFormat::Rgba8Unorm)).fail_next_gpu_attempts(attempts);
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use texturecraft_compose::{Composite, Inputs, all_tiles, composite_tiles, tile_bytes};
    use texturecraft_core::{AoMixing, Channel, Effect, EffectKind, Fill, Filter, Layer, LayerKind, Procedural, ProceduralKind, Source, TextureSet};
    use texturecraft_geom::primitives;
    use texturecraft_texel::TILE;

    use super::*;

    /// A procedural fill with a blur over it, the kind of material the shelf previews show
    fn material(size: u32) -> Project {
        let mut project = Project::new("preview", "");
        project.texture_sets.push(TextureSet::new("preview", 0, size));
        let mut fill = Fill::default();
        let clouds = Source::Procedural {
            pattern: Procedural { scale: 2.0, ..Procedural::new(ProceduralKind::Clouds) },
            low: [0.1; 3],
            high: [0.9, 0.5, 0.2],
            ramp: Vec::new(),
        };
        fill.sources.insert(Channel::BaseColor, clouds);
        let channels = [Channel::BaseColor, Channel::Metallic, Channel::Roughness, Channel::Height];
        let mut layer = Layer::new(project.alloc_id(), "sample", LayerKind::Fill(fill), &channels);
        layer.content_effects.push(Effect::new(project.alloc_id(), EffectKind::Filter(Filter::Invert)));
        project.insert_layer(0, layer, None, false).unwrap();
        project
    }

    /// The GPU preview's display maps match the CPU composite the previews used before
    #[test]
    fn a_preview_composites_on_the_gpu_as_the_cpu_does() {
        let Some(gpu) = crate::headless::Headless::for_required_tests() else { return };
        let size = 2 * TILE;
        let project = material(size);
        let mesh = Arc::new(primitives::sphere(1.0, 32, 16));
        let gbuf = Arc::new(UvGBuffer::new(&mesh, 0, size, size));
        let (pixels, baked, images) = (PixelStore::default(), BakedMaps::default(), ImageStore::default());
        let inputs = PreviewInputs { project: &project, ts: 0, pixels: &pixels, mesh: &mesh, gbuf: &gbuf, baked: &baked, images: &images };
        let kinds = [DisplayKind::BaseColor, DisplayKind::Orm, DisplayKind::Height];

        let mut compositor = PreviewCompositor::default();
        let maps = compositor.display_maps(&gpu.device, &gpu.queue, &inputs, &kinds).unwrap();

        let cpu_inputs = Inputs {
            project: &project,
            ts: 0,
            mesh: &mesh,
            gbuf: &gbuf,
            pixels: &pixels,
            baked: &baked,
            block_scales: project.texture_sets[0].block_scales(),
            preview: None,
            images: &images,
            bounds: mesh.bounds(),
        };
        let channels: Vec<Channel> = project.texture_sets[0].channels.iter().map(|&(channel, _)| channel).collect();
        let mut cpu = Composite::new(&channels, size);
        let tiles = all_tiles(size, size);
        composite_tiles(&cpu_inputs, &mut cpu, &tiles);
        for (&kind, gpu_map) in kinds.iter().zip(&maps) {
            let bytes = kind.bytes_per_texel();
            assert_eq!(gpu_map.len(), (size * size) as usize * bytes, "{kind:?}");
            let mut differing = 0;
            for &(tx, ty) in &tiles {
                let tile = tile_bytes(&cpu, &baked, AoMixing::Multiply, kind, tx, ty);
                for (y, row) in tile.chunks_exact(TILE as usize * bytes).enumerate() {
                    let start = ((ty * TILE + y as u32) * size + tx * TILE) as usize * bytes;
                    let near = |(g, c): (&u8, &u8)| g.abs_diff(*c) <= 2;
                    differing += usize::from(bytes == 4 && !gpu_map[start..start + row.len()].iter().zip(row).all(near));
                    if bytes == 8 {
                        let half = |b: &[u8]| -> Vec<f32> { b.as_chunks::<2>().0.iter().map(|&h| half::f16::from_le_bytes(h).to_f32()).collect() };
                        let (g, c) = (half(&gpu_map[start..start + row.len()]), half(row));
                        assert!(g.iter().zip(&c).all(|(g, c)| (g - c).abs() <= 1e-2), "{kind:?} row {y} of tile {tx},{ty}");
                    }
                }
            }
            assert!(differing * 200 <= tiles.len() * TILE as usize, "{kind:?}: {differing} rows differ");
        }
    }

    /// A composite that runs out of GPU memory twice is a device error, not a refusal
    #[test]
    fn a_preview_out_of_gpu_memory_is_a_device_error() {
        let Some(gpu) = crate::headless::Headless::for_required_tests() else { return };
        let size = TILE;
        let project = material(size);
        let mesh = Arc::new(primitives::sphere(1.0, 16, 8));
        let gbuf = Arc::new(UvGBuffer::new(&mesh, 0, size, size));
        let (pixels, baked, images) = (PixelStore::default(), BakedMaps::default(), ImageStore::default());
        let inputs = PreviewInputs { project: &project, ts: 0, pixels: &pixels, mesh: &mesh, gbuf: &gbuf, baked: &baked, images: &images };

        let mut compositor = PreviewCompositor::default();
        compositor.fail_next_gpu_attempts(&gpu.device, &gpu.queue, 2);
        let failure = compositor.display_maps(&gpu.device, &gpu.queue, &inputs, &[DisplayKind::BaseColor]).unwrap_err();

        assert!(matches!(failure, PreviewFailure::Device(_)), "{failure:?}");
    }
}
