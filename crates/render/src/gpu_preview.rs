//! Small material pictures (shelf and orb previews, layer thumbnails, the material overview)
//! composited on the GPU by a renderer of their own, so they never touch the viewport's texture
//! sets.

use std::sync::Arc;

use texturecraft_compose::{BakedMaps, DisplayKind, ImageStore, PixelStore, ThumbOutput};
use texturecraft_core::Project;
use texturecraft_geom::{Mesh, UvGBuffer};

use crate::gpu_composite::CompositeProgram;
use crate::readback::Readback;
use crate::renderer::Renderer;

/// What a preview composites: texture set `ts` of `project` on `mesh`, with `gbuf` at the set's
/// size, into maps of the set's size halved `shift` times (the compositor reads every
/// 2^shift-th texel)
pub struct PreviewInputs<'a> {
    pub project: &'a Project,
    pub ts: usize,
    pub pixels: &'a PixelStore,
    pub mesh: &'a Arc<Mesh>,
    pub gbuf: &'a Arc<UvGBuffer>,
    pub baked: &'a BakedMaps,
    pub images: &'a ImageStore,
    pub shift: u32,
}

/// The display maps' size and each map's bytes
pub type DisplayMaps = ((u32, u32), Vec<Vec<u8>>);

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
    /// The display maps `kinds` of `inputs` (row-major at the display size, packed as
    /// `texturecraft_compose::tile_bytes` packs them) and that size, composited on the GPU. New
    /// pipelines compile before the composite returns (previews wait for them, the viewport
    /// does not).
    pub fn display_maps(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        inputs: &PreviewInputs,
        kinds: &[DisplayKind],
    ) -> Result<DisplayMaps, PreviewFailure> {
        let mut program = CompositeProgram::try_compile_region(inputs.project, inputs.pixels, inputs.ts, None).map_err(refused)?;
        let renderer = self.composite(device, queue, inputs, &mut program)?;
        let (width, height) = renderer.display_extent(inputs.ts).ok_or_else(|| refused("texture set does not exist"))?;
        let textures = renderer.display_textures();
        let textures = textures.get(inputs.ts).ok_or_else(|| refused("texture set does not exist"))?;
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
        Ok(((width, height), maps))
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
        let mut program = match thumb {
            ThumbOutput::Mask(layer) => CompositeProgram::try_compile_mask_preview(inputs.project, inputs.pixels, inputs.ts, layer, None, None),
            ThumbOutput::Flat(channel) => CompositeProgram::try_compile_thumbnail(inputs.project, inputs.pixels, inputs.ts, channel, true),
            ThumbOutput::Composite(channel) => CompositeProgram::try_compile_thumbnail(inputs.project, inputs.pixels, inputs.ts, channel, false),
        }
        .map_err(refused)?;
        let renderer = self.composite(device, queue, inputs, &mut program)?;
        let extent = renderer.display_extent(inputs.ts);
        let texture = renderer.aux_texture(inputs.ts).ok_or_else(|| refused("texture set does not exist"))?;
        let (width, height, mut rgba) = read(device, queue, texture)?;
        if Some((width, height)) != extent {
            return Err(refused("the GPU thumbnail is not the display size"));
        }

        // The mask view leaves uncovered texels opaque black; thumbnails show them transparent
        if let ThumbOutput::Mask(_) = thumb {
            let step = inputs.gbuf.width.checked_div(width).unwrap_or(1).max(1);
            for (offset, pixel) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let (x, y) = (offset as u32 % width, offset as u32 / width);
                if !inputs.gbuf.covered((y * step * inputs.gbuf.width + x * step) as usize) {
                    *pixel = [0; 4];
                }
            }
        }
        Ok((width, height, rgba))
    }

    /// Compile and composite `program` for `inputs` on the preview renderer
    fn composite(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        inputs: &PreviewInputs,
        program: &mut CompositeProgram,
    ) -> Result<&mut Renderer, PreviewFailure> {
        let set = inputs.project.texture_set(inputs.ts).map_err(|error| refused(&error.to_string()))?;
        if (inputs.gbuf.width, inputs.gbuf.height) != set.size() {
            return Err(refused("the preview's surface is not the texture set's size"));
        }

        program.set_surface_inputs(inputs.mesh, inputs.gbuf, Some(inputs.baked)).map_err(refused)?;
        program.set_tile_images(inputs.images);

        // Display textures stay one texel until a composite writes them at the display size
        let renderer = self.renderer.get_or_insert_with(|| Renderer::new(device, queue, wgpu::TextureFormat::Rgba8Unorm));
        renderer.set_display_shift(inputs.shift);
        let sets: Vec<_> = inputs.project.texture_sets.iter().map(|set| (set.size(), set.material)).collect();
        let materials = inputs.project.texture_sets.iter().map(|set| set.material + 1).max().unwrap_or(1);
        renderer.set_texture_sets(device, queue, &sets, materials);

        // The composite frees its cached inputs and retries once when the GPU runs out of memory
        let classify = |error: String| {
            if crate::gpu_memory::is_device_error(&error) { PreviewFailure::Device(error) } else { PreviewFailure::Refused(error) }
        };
        renderer.composite_on_gpu(device, queue, inputs.ts, program).map_err(classify)?;
        Ok(renderer)
    }

    /// Tests: make the next `attempts` composites run out of GPU memory
    #[cfg(any(test, feature = "test-support"))]
    pub fn fail_next_gpu_attempts(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, attempts: u32) {
        self.renderer.get_or_insert_with(|| Renderer::new(device, queue, wgpu::TextureFormat::Rgba8Unorm)).fail_next_gpu_attempts(attempts);
    }
}

fn refused(reason: &str) -> PreviewFailure {
    PreviewFailure::Refused(reason.to_string())
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Result<(u32, u32, Vec<u8>), PreviewFailure> {
    Readback::blocking(device, queue, texture)
        .ok_or_else(|| PreviewFailure::Device(crate::gpu_memory::device_error("preview readback", "the map could not be read")))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use texturecraft_compose::{Composite, Inputs, all_tiles, composite_tiles, tile_bytes};
    use texturecraft_compose::{ThumbPlan, ThumbTarget, thumb};
    use texturecraft_core::{
        AoMixing, Channel, Effect, EffectKind, Fill, Filter, Layer, LayerKind, Mask, MaskBackground, Procedural, ProceduralKind, Source, TextureSet,
    };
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
        let inputs = PreviewInputs { project: &project, ts: 0, pixels: &pixels, mesh: &mesh, gbuf: &gbuf, baked: &baked, images: &images, shift: 0 };
        let kinds = [DisplayKind::BaseColor, DisplayKind::Orm, DisplayKind::Height];

        let mut compositor = PreviewCompositor::default();
        let (_, maps) = compositor.display_maps(&gpu.device, &gpu.queue, &inputs, &kinds).unwrap();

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

    /// Layer thumbnails on the GPU at half the set's size match the CPU thumbnails evaluated on
    /// the set's G-buffer at the texels the GPU reads: a paint layer's content with its coverage
    /// (color and scalar), its painted mask, a folder composited over the channel defaults and a
    /// fill of the channel's default value (opaque)
    #[test]
    fn layer_thumbnails_composite_on_the_gpu_as_the_cpu_does() {
        let Some(gpu) = crate::headless::Headless::for_required_tests() else { return };
        let size = 2 * TILE;
        let channels = [Channel::BaseColor, Channel::Roughness];
        let mut project = Project::new("thumbnails", "");
        project.texture_sets.push(TextureSet::new("thumbnails", 0, size));
        let paint = project.alloc_id();
        let mut layer = Layer::new(paint, "Paint", LayerKind::Paint, &channels);
        let mut mask = Mask::new(MaskBackground::Black);
        let mask_paint = project.alloc_id();
        mask.effects.push(Effect::new(mask_paint, EffectKind::Paint));
        layer.mask = Some(mask);
        project.insert_layer(0, layer, None, false).unwrap();
        let folder = project.alloc_id();
        project.insert_layer(0, Layer::new(folder, "Folder", LayerKind::folder(), &channels), None, false).unwrap();
        let mut fill = Fill::default();
        let clouds = Source::Procedural { pattern: Procedural::new(ProceduralKind::Clouds), low: [0.1; 3], high: [0.9, 0.5, 0.2], ramp: Vec::new() };
        fill.sources.insert(Channel::BaseColor, clouds);
        let filled = project.alloc_id();
        project.insert_layer(0, Layer::new(filled, "Fill", LayerKind::Fill(fill), &channels), Some(folder), true).unwrap();
        let neutral = project.alloc_id();
        project.insert_layer(0, Layer::new(neutral, "Default fill", LayerKind::Fill(Fill::default()), &channels), None, false).unwrap();

        // Paint whose coverage ramps across the set, a mask painted on its left half
        let mut pixels = PixelStore::default();
        let unit = |value: f32| (value.clamp(0.0, 1.0) * 65535.0).round() as u16;
        for y in 0..size {
            for x in 0..size {
                let coverage = x as f32 / size as f32;
                pixels.layer_mut(paint, Channel::BaseColor, (size, size)).set(x, y, &[0.8, 0.3, 0.1, 1.0].map(|v| unit(v * coverage)));
                pixels.layer_mut(paint, Channel::Roughness, (size, size)).set(x, y, &[unit(0.6 * coverage), unit(coverage)]);
                if x < size / 2 {
                    pixels.mask_mut(mask_paint, (size, size)).set(x, y, &[unit(y as f32 / size as f32), u16::MAX]);
                }
            }
        }
        let mesh = Arc::new(primitives::sphere(1.0, 32, 16));
        let gbuf = Arc::new(UvGBuffer::new(&mesh, 0, size, size));
        let (baked, images) = (BakedMaps::default(), ImageStore::default());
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

        let mut compositor = PreviewCompositor::default();
        let targets = [
            ThumbTarget::Content { layer: paint, channel: Channel::BaseColor },
            ThumbTarget::Content { layer: paint, channel: Channel::Roughness },
            ThumbTarget::Mask { layer: paint },
            ThumbTarget::Content { layer: folder, channel: Channel::BaseColor },
            ThumbTarget::Content { layer: neutral, channel: Channel::Roughness },
        ];
        for target in targets {
            let plan = ThumbPlan::new(&project, 0, target).unwrap();
            let inputs = PreviewInputs { project: &plan.project, ts: 0, pixels: &pixels, mesh: &mesh, gbuf: &gbuf, baked: &baked, images: &images, shift: 1 };
            let (width, height, rgba) = compositor.thumbnail(&gpu.device, &gpu.queue, &inputs, plan.output).unwrap();
            let cpu = thumb::render(&cpu_inputs, target).unwrap();

            assert_eq!((width, height), (size / 2, size / 2), "{target:?}");
            let mut differing = 0;
            let mut partly_covered = 0;
            for y in 0..height {
                for x in 0..width {
                    let gpu_texel = &rgba[((y * width + x) * 4) as usize..][..4];
                    let cpu_texel = &cpu.rgba[((2 * y * size + 2 * x) * 4) as usize..][..4];
                    let same =
                        gpu_texel[3].abs_diff(cpu_texel[3]) <= 2 && (cpu_texel[3] == 0 || gpu_texel.iter().zip(cpu_texel).all(|(g, c)| g.abs_diff(*c) <= 2));
                    differing += usize::from(!same);
                    partly_covered += usize::from(gpu_texel[3] > 0 && gpu_texel[3] < 255);
                }
            }
            assert!(differing * 100 <= (width * height) as usize, "{target:?}: {differing} texels differ");
            let paint_content = matches!(target, ThumbTarget::Content { layer, .. } if layer == paint);
            assert_eq!(partly_covered > 0, paint_content, "{target:?}: coverage is the paint's alpha");
            assert!(paint_content || rgba.as_chunks::<4>().0.iter().any(|texel| texel[3] == 255), "{target:?}: opaque where covered");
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
        let inputs = PreviewInputs { project: &project, ts: 0, pixels: &pixels, mesh: &mesh, gbuf: &gbuf, baked: &baked, images: &images, shift: 0 };

        let mut compositor = PreviewCompositor::default();
        compositor.fail_next_gpu_attempts(&gpu.device, &gpu.queue, 2);
        let failure = compositor.display_maps(&gpu.device, &gpu.queue, &inputs, &[DisplayKind::BaseColor]).unwrap_err();

        assert!(matches!(failure, PreviewFailure::Device(_)), "{failure:?}");
    }
}
