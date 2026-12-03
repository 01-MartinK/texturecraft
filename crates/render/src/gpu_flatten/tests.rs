//! The GPU flatten against the CPU's `compose::flatten_layer` and `compose::flatten_folder`
// Test support: failing loudly is the point
#![allow(clippy::unwrap_used, clippy::panic)]

use std::collections::BTreeMap;
use std::sync::Arc;

use texturecraft_compose::eval::{FlatMaskTile, FlatTile, Inputs, flatten_folder, flatten_layer};
use texturecraft_compose::{BakedMaps, ImageStore, PixelStore};
use texturecraft_core::{
    BlendMode, Channel, ChannelBlend, Effect, EffectKind, Fill, Layer, LayerId, LayerKind, Mask, MaskBackground, Project, Source, TextureSet,
};
use texturecraft_geom::{Mesh, UvGBuffer, primitives};
use texturecraft_texel::{TILE, to_u16};

use super::{FlattenInputs, flatten_folder as gpu_folder, flatten_layer as gpu_layer};
use crate::gpu_composite::oracle::headless;

/// Texels across the test set
const SIZE: u32 = 128;

/// Most a flattened u16 value may differ from the CPU's: f32 rounding on two devices (1/16384)
const TOLERANCE_LSB: u16 = 4;

/// A plane's set with a white fill at the bottom (left out of a layer's flatten, under a folder's)
fn project() -> Project {
    let mut project = Project::new("Flatten", "builtin:plane");
    project.texture_sets.push(TextureSet::new("Plane", 0, SIZE));
    let fill = Fill { sources: BTreeMap::from([(Channel::BaseColor, Source::Uniform([0.9, 0.9, 0.9]))]), ..Default::default() };
    let below = Layer::new(project.alloc_id(), "Below", LayerKind::Fill(fill), &[Channel::BaseColor, Channel::Roughness]);
    project.insert_layer(0, below, None, false).unwrap();
    project
}

/// A paint layer of base colour and roughness strokes, half covered in places, above `above`
fn paint_layer(project: &mut Project, pixels: &mut PixelStore, above: Option<(LayerId, bool)>) -> LayerId {
    let id = project.alloc_id();
    let layer = Layer::new(id, "Paint", LayerKind::Paint, &[Channel::BaseColor, Channel::Roughness]);
    let (place, inside) = above.map_or((None, false), |(layer, inside)| (Some(layer), inside));
    project.insert_layer(0, layer, place, inside).unwrap();
    for y in 0..SIZE {
        for x in 0..SIZE / 2 + y / 4 {
            let coverage = if x % 3 == 0 { 0.5 } else { 1.0 };
            let red = x as f32 / SIZE as f32;
            let color = [red * coverage, 0.25 * coverage, (1.0 - red) * coverage, coverage].map(to_u16);
            pixels.layer_mut(id, Channel::BaseColor, (SIZE, SIZE)).set(x, y, &color);
            pixels.layer_mut(id, Channel::Roughness, (SIZE, SIZE)).set(x, y, &[to_u16(0.7 * coverage), to_u16(coverage)]);
        }
    }
    id
}

/// A mask darker towards the right: a black mask with a painted ramp
fn ramp_mask(project: &mut Project, pixels: &mut PixelStore, layer: LayerId) {
    let paint = project.alloc_id();
    let mut mask = Mask::new(MaskBackground::Black);
    mask.effects.push(Effect::new(paint, EffectKind::Paint));
    project.layers.get_mut(&layer).unwrap().mask = Some(mask);
    let image = pixels.mask_mut(paint, (SIZE, SIZE));
    for y in 0..SIZE {
        for x in 0..SIZE {
            image.set(x, y, &[to_u16(1.0 - x as f32 / SIZE as f32), u16::MAX]);
        }
    }
}

fn inputs<'a>(
    project: &'a Project,
    pixels: &'a PixelStore,
    mesh: &'a Arc<Mesh>,
    gbuf: &'a Arc<UvGBuffer>,
    (baked, images): (&'a BakedMaps, &'a ImageStore),
) -> Inputs<'a> {
    Inputs { project, ts: 0, mesh, gbuf, pixels, baked, block_scales: project.texture_sets[0].block_scales(), preview: None, images, bounds: mesh.bounds() }
}

fn tiles() -> Vec<(u32, u32)> {
    (0..SIZE / TILE).flat_map(|ty| (0..SIZE / TILE).map(move |tx| (tx, ty))).collect()
}

/// The largest difference between the GPU's and the CPU's tiles, after checking they hold the same tiles
fn difference(gpu: &[FlatTile], cpu: &[FlatTile], label: &str) -> u16 {
    let keyed = |tiles: &[FlatTile]| tiles.iter().map(|(channel, tile, data)| ((channel.index(), *tile), data.clone())).collect::<BTreeMap<_, _>>();
    let (gpu, cpu) = (keyed(gpu), keyed(cpu));
    assert_eq!(gpu.keys().collect::<Vec<_>>(), cpu.keys().collect::<Vec<_>>(), "{label}: the same channels and tiles");
    gpu.values().zip(cpu.values()).flat_map(|(gpu, cpu)| gpu.iter().zip(cpu).map(|(gpu, cpu)| gpu.abs_diff(*cpu))).max().unwrap_or(0)
}

fn mask_difference(gpu: &[FlatMaskTile], cpu: &[FlatMaskTile]) -> u16 {
    assert_eq!(gpu.iter().map(|(tile, _)| *tile).collect::<Vec<_>>(), cpu.iter().map(|(tile, _)| *tile).collect::<Vec<_>>(), "the same mask tiles");
    gpu.iter().zip(cpu).flat_map(|((_, gpu), (_, cpu))| gpu.iter().zip(cpu).map(|(gpu, cpu)| gpu.abs_diff(*cpu))).max().unwrap_or(0)
}

/// A masked paint layer at half opacity flattens on the GPU as on the CPU: its content times its
/// mask, the fill below and its blending left out
#[test]
fn a_masked_paint_layer_flattens_on_the_gpu_as_on_the_cpu() {
    let mut project = project();
    let mut pixels = PixelStore::default();
    let layer = paint_layer(&mut project, &mut pixels, None);
    ramp_mask(&mut project, &mut pixels, layer);
    project.layers.get_mut(&layer).unwrap().channels.insert(Channel::BaseColor, ChannelBlend { mode: BlendMode::Multiply, opacity: 0.5 });
    let mesh = Arc::new(primitives::plane(1.0, 1));
    let gbuf = Arc::new(UvGBuffer::new(&mesh, 0, SIZE, SIZE));
    let (baked, images) = (BakedMaps::default(), ImageStore::default());
    let tiles = tiles();
    let cpu = flatten_layer(&inputs(&project, &pixels, &mesh, &gbuf, (&baked, &images)), layer, &tiles).unwrap();
    assert!(!cpu.is_empty(), "the layer lays something down");

    let Some(mut gpu) = headless() else { return };
    let request = FlattenInputs { project: &project, pixels: &pixels, images: &images, mesh: &mesh, gbuf: &gbuf, baked: &baked, ts: 0, tiles: &tiles };
    let flat = gpu_layer((&gpu.device, &gpu.queue), &mut gpu.renderer, &request, layer).unwrap();
    let difference = difference(&flat, &cpu, "masked paint layer");
    eprintln!("masked paint layer: largest difference {difference} of 65535");
    assert!(difference <= TOLERANCE_LSB, "masked paint layer differs by {difference}");
}

/// A masked folder of a fill at partial opacity over paint flattens on the GPU as on the CPU,
/// over the fill below it, with its mask baked apart
#[test]
fn a_masked_folder_flattens_on_the_gpu_as_on_the_cpu() {
    let mut project = project();
    let mut pixels = PixelStore::default();
    let below = project.texture_sets[0].stack[0];
    let folder = project.alloc_id();
    project.insert_layer(0, Layer::new(folder, "Folder", LayerKind::folder(), &[Channel::BaseColor, Channel::Roughness]), Some(below), false).unwrap();
    paint_layer(&mut project, &mut pixels, Some((folder, true)));
    let tint = Fill { sources: BTreeMap::from([(Channel::BaseColor, Source::Uniform([0.2, 0.5, 0.8]))]), ..Default::default() };
    let tint_id = project.alloc_id();
    let mut tint = Layer::new(tint_id, "Tint", LayerKind::Fill(tint), &[Channel::BaseColor]);
    tint.channels.insert(Channel::BaseColor, ChannelBlend { mode: BlendMode::Normal, opacity: 0.4 });
    let paint = project.layers[&folder].children()[0];
    project.insert_layer(0, tint, Some(paint), false).unwrap();
    ramp_mask(&mut project, &mut pixels, folder);
    let mesh = Arc::new(primitives::plane(1.0, 1));
    let gbuf = Arc::new(UvGBuffer::new(&mesh, 0, SIZE, SIZE));
    let (baked, images) = (BakedMaps::default(), ImageStore::default());
    let tiles = tiles();
    let (cpu, cpu_mask) = flatten_folder(&inputs(&project, &pixels, &mesh, &gbuf, (&baked, &images)), folder, &tiles).unwrap();
    assert!(!cpu.is_empty() && !cpu_mask.is_empty(), "the folder lays something down through its mask");

    let Some(mut gpu) = headless() else { return };
    let request = FlattenInputs { project: &project, pixels: &pixels, images: &images, mesh: &mesh, gbuf: &gbuf, baked: &baked, ts: 0, tiles: &tiles };
    let (flat, mask) = gpu_folder((&gpu.device, &gpu.queue), &mut gpu.renderer, &request, folder).unwrap().unwrap();
    let (difference, mask) = (difference(&flat, &cpu, "masked folder"), mask_difference(&mask, &cpu_mask));
    eprintln!("masked folder: largest difference {difference}, mask {mask} of 65535");
    assert!(difference <= TOLERANCE_LSB && mask <= TOLERANCE_LSB, "masked folder differs by {difference}, its mask by {mask}");
}
