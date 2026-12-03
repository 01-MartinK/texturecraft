//! Flatten a layer or a folder on the GPU. The compositor's capture programs
//! ([`FlattenCapture`]) give, per channel, what the CPU's `compose::flatten_layer` and
//! `compose::flatten_folder` work out per texel. An error leaves the flatten to the CPU.

use texturecraft_compose::FlattenFolderError;
use texturecraft_compose::eval::{FlatMaskTile, FlatTile, FlattenedFolder, folder_texel};
use texturecraft_core::{BlendMode, Channel, ChannelKind, Layer, LayerId, Mask, MaskBackground, Project};
use texturecraft_geom::NO_TRI;
use texturecraft_texel::{TILE, TILE_AREA, to_u16, to_u16_signed};

use crate::Renderer;
use crate::gpu_composite::{CompositeProgram, FlattenCapture, channel_slot};

mod flatten_inputs;

pub use flatten_inputs::FlattenInputs;

/// The device and queue a flatten runs on
type Gpu<'a> = (&'a wgpu::Device, &'a wgpu::Queue);

/// Layer `layer` alone (its content times its mask) as premultiplied (value, coverage) tiles per
/// channel, as `compose::flatten_layer` gives them. A layer reading anchor points or the stack
/// below it is refused: the capture leaves the other layers out.
pub fn flatten_layer(gpu: Gpu<'_>, renderer: &mut Renderer, inputs: &FlattenInputs<'_>, layer: LayerId) -> Result<Vec<FlatTile>, String> {
    let project = inputs.project;
    let content = project.content_layer(layer).ok_or("The layer's source is missing.")?;
    if content.is_group() {
        return Err("A folder is not a layer to flatten alone.".into());
    }
    if [layer, project.mask_owner(layer), content.id].iter().filter_map(|id| project.layers.get(id)).any(Layer::reads_stack) {
        return Err("The layer reads the stack below it.".into());
    }

    let set = project.texture_set(inputs.ts).map_err(|error| error.to_string())?;
    let channels = drawn_channels(content, &set.channel_list());
    let alone = alone_project(project, layer, content.id, &channels)?;
    let mut program = compile(inputs, &alone)?;
    let mut flat = Vec::new();
    for channel in channels {
        program.set_capture(FlattenCapture { slot: channel_slot(channel), alone: true, start: None });
        let values = renderer.capture_on_gpu(gpu.0, gpu.1, inputs.ts, set.size(), &program)?;
        flat.extend(inputs.tiles.iter().filter_map(|&tile| layer_tile(inputs, channel, &values, tile)));
    }
    Ok(flat)
}

/// Top-level folder `folder` (or folder instance) as `compose::flatten_folder` gives it: what its
/// layers lay down over the stack below, per channel, and its mask. A nested folder, one whose
/// layers or mask read anchor points or the stack, or whose mask has a geometry or height part,
/// is refused (the outer error).
pub fn flatten_folder(
    gpu: Gpu<'_>,
    renderer: &mut Renderer,
    inputs: &FlattenInputs<'_>,
    folder: LayerId,
) -> Result<Result<FlattenedFolder, FlattenFolderError>, String> {
    let project = inputs.project;
    let Some(drawn) = project.content_layer(folder).filter(|drawn| drawn.is_group()) else { return Ok(Err(FlattenFolderError::NotAFolder)) };
    let (ts, parent, index) = project.locate(folder).ok_or("The folder is not in a stack.")?;
    if ts != inputs.ts || parent.is_some() {
        return Err("Only a top-level folder flattens on the GPU.".into());
    }
    let mask_owner = project.layers.get(&project.mask_owner(folder)).ok_or("The folder's mask owner is missing.")?;
    let mut read = project.render_tree(&[folder]);
    read.extend([folder, mask_owner.id]);
    if read.iter().filter_map(|id| project.layers.get(id)).any(Layer::reads_stack) {
        return Err("The folder reads the stack below it.".into());
    }
    if mask_owner.geometry_mask.is_some() || mask_owner.height_mask.enabled {
        return Err("The folder's mask has a geometry or height part.".into());
    }

    let set = project.texture_set(inputs.ts).map_err(|error| error.to_string())?;
    let channels = drawn_channels(drawn, &set.channel_list());
    let stack = &set.stack;
    let below = stack.get(..index).ok_or("The folder's place is missing.")?;
    let with_folder = stack.get(..=index).ok_or("The folder's place is missing.")?;

    // Its mask, where it has one: the mask preview's value
    let masked = mask_owner.mask.as_ref().is_some_and(|mask| mask.enabled);
    let mask = if masked {
        let mut visible = project.clone();
        if let Some(layer) = visible.layers.get_mut(&folder) {
            layer.visible = true;
        }
        let mut program = CompositeProgram::try_compile_mask_preview(&visible, inputs.pixels, inputs.ts, folder, None, None)?;
        program.set_surface_inputs(inputs.mesh, inputs.gbuf, Some(inputs.baked))?;
        program.set_tile_images(inputs.images);
        program.set_capture(FlattenCapture { slot: 0, alone: false, start: None });
        Some(renderer.capture_on_gpu(gpu.0, gpu.1, inputs.ts, set.size(), &program)?)
    } else {
        None
    };

    // The stack below, the folder's layers over it, and over black and white
    let under = compile(inputs, &with_stack(project, inputs.ts, below, None)?)?;
    let shown = compile(inputs, &with_stack(project, inputs.ts, with_folder, Some((folder, drawn.id, &channels)))?)?;
    let alone = compile(inputs, &with_stack(project, inputs.ts, &[folder], Some((folder, drawn.id, &channels)))?)?;
    let mut probes = [under, shown, alone];
    let mut content = Vec::new();
    for &channel in &channels {
        let slot = channel_slot(channel);
        let mut values = Vec::with_capacity(4);
        for (program, start) in [(0, None), (1, None), (2, Some(0.0)), (2, Some(1.0))] {
            let program = &mut probes[program];
            program.set_capture(FlattenCapture { slot, alone: false, start });
            values.push(renderer.capture_on_gpu(gpu.0, gpu.1, inputs.ts, set.size(), program)?);
        }
        let [under, shown, low, high] = <[Vec<f32>; 4]>::try_from(values).map_err(|_| "A folder probe is missing.")?;
        for &tile in inputs.tiles {
            match folder_tile(inputs, channel, [&low, &high, &shown, &under], mask.as_deref(), tile) {
                Ok(Some(flat)) => content.push(flat),
                Ok(None) => {}
                Err(error) => return Ok(Err(error)),
            }
        }
    }

    let masks = mask.map_or_else(Vec::new, |values| inputs.tiles.iter().map(|&tile| mask_tile(inputs, &values, tile)).collect());
    Ok(Ok((content, masks)))
}

/// The channels of texture set channels `set` that `drawn` lays down (enabled, not off or at zero opacity)
fn drawn_channels(drawn: &Layer, set: &[Channel]) -> Vec<Channel> {
    set.iter().copied().filter(|&channel| drawn.blend(channel).is_some_and(|blend| blend.mode != BlendMode::Disable && blend.opacity > 0.0)).collect()
}

/// `project` drawing only `layer` in place, forced visible, its folders' masks left out and its
/// `channels` blending Normal at full opacity, so the capture sees its content and mask alone
fn alone_project(project: &Project, layer: LayerId, content: LayerId, channels: &[Channel]) -> Result<Project, String> {
    let mut alone = texturecraft_compose::solo_project(project, layer, false).ok_or("The layer is not in a stack.")?;
    let mut parent = project.locate(layer).and_then(|(_, parent, _)| parent);
    for _ in 0..=texturecraft_core::project::MAX_DEPTH {
        let Some(folder) = parent else { break };
        if let Some(folder) = alone.layers.get_mut(&folder) {
            mask_off(folder);
        }
        parent = project.locate(folder).and_then(|(_, parent, _)| parent);
    }
    full_blend(&mut alone, [layer, content], channels);
    Ok(alone)
}

/// `project` with texture set `ts` drawing `stack`; `folder` (a folder, the layer it draws, its
/// channels) drawn forced visible without its mask, its channels blending Normal at full opacity
fn with_stack(project: &Project, ts: usize, stack: &[LayerId], folder: Option<(LayerId, LayerId, &[Channel])>) -> Result<Project, String> {
    let mut changed = project.clone();
    changed.texture_sets.get_mut(ts).ok_or("The texture set is missing.")?.stack = stack.to_vec();
    if let Some((folder, drawn, channels)) = folder {
        if let Some(layer) = changed.layers.get_mut(&folder) {
            layer.visible = true;
            mask_off(layer);
        }
        full_blend(&mut changed, [folder, drawn], channels);
    }
    Ok(changed)
}

/// Leave `layer`'s mask out: an instance without a mask of its own gets a disabled one, as the solo view does
fn mask_off(layer: &mut Layer) {
    let instance = layer.instance_source().is_some();
    match layer.mask.as_mut() {
        Some(mask) => mask.enabled = false,
        None if instance => layer.mask = Some(Mask { enabled: false, ..Mask::new(MaskBackground::White) }),
        None => {}
    }
    layer.geometry_mask = None;
    layer.height_mask.enabled = false;
}

/// Channels `channels` of `layers` blending Normal at full opacity
fn full_blend(project: &mut Project, layers: [LayerId; 2], channels: &[Channel]) {
    for id in layers {
        let Some(layer) = project.layers.get_mut(&id) else { continue };
        for (channel, blend) in &mut layer.channels {
            if channels.contains(channel) {
                blend.mode = BlendMode::Normal;
                blend.opacity = 1.0;
            }
        }
    }
}

fn compile(inputs: &FlattenInputs<'_>, project: &Project) -> Result<CompositeProgram, String> {
    let mut program = CompositeProgram::try_compile_region(project, inputs.pixels, inputs.ts, None)?;
    program.set_surface_inputs(inputs.mesh, inputs.gbuf, Some(inputs.baked))?;
    program.set_tile_images(inputs.images);
    Ok(program)
}

/// The covered texels of tile `(tx, ty)`: (index in the set, offset in the tile)
fn covered<'a>(inputs: &'a FlattenInputs<'_>, (tx, ty): (u32, u32)) -> impl Iterator<Item = (usize, usize)> + 'a {
    let gbuf = inputs.gbuf.as_ref();
    let (width, height) = (gbuf.width, gbuf.height);
    (0..TILE).flat_map(|y| (0..TILE).map(move |x| (x, y))).filter_map(move |(x, y)| {
        let (px, py) = (tx * TILE + x, ty * TILE + y);
        let at = (py * width + px) as usize;
        (px < width && py < height && gbuf.tri.get(at).is_some_and(|tri| *tri != NO_TRI)).then_some((at, (y * TILE + x) as usize))
    })
}

/// A tile's buffer of `channel` with nothing laid down (signed channels at encoded zero)
fn empty_tile(channel: Channel) -> Vec<u16> {
    let comps = channel.components();
    let mut buffer = vec![0; TILE_AREA * (comps + 1)];
    if channel.kind() == ChannelKind::Signed {
        for pixel in buffer.chunks_exact_mut(comps + 1) {
            pixel.iter_mut().take(comps).for_each(|value| *value = to_u16_signed(0.0));
        }
    }
    buffer
}

/// Encode premultiplied `values` (and coverage last) of `channel` into texel `pixel`
fn encode(channel: Channel, pixel: &mut [u16], values: [f32; 4]) {
    let comps = channel.components();
    let signed = channel.kind() == ChannelKind::Signed;
    for (slot, value) in pixel.iter_mut().zip(values).take(comps) {
        *slot = if signed { to_u16_signed(value) } else { to_u16(value) };
    }
    if let Some(slot) = pixel.get_mut(comps) {
        *slot = to_u16(values[3]);
    }
}

/// Four f32 at texel `at` of a capture
fn texel(values: &[f32], at: usize) -> [f32; 4] {
    values.get(at * 4..at * 4 + 4).and_then(|texel| <[f32; 4]>::try_from(texel).ok()).unwrap_or_default()
}

/// One tile of a layer-alone capture of `channel`; None where it lays nothing down
fn layer_tile(inputs: &FlattenInputs<'_>, channel: Channel, values: &[f32], tile: (u32, u32)) -> Option<FlatTile> {
    let comps = channel.components();
    let mut buffer = empty_tile(channel);
    let mut laid_down = false;
    for (at, offset) in covered(inputs, tile) {
        let [r, g, b, coverage] = texel(values, at);
        let coverage = coverage.clamp(0.0, 1.0);
        if coverage <= 0.0 {
            continue;
        }

        laid_down = true;
        if let Some(pixel) = buffer.get_mut(offset * (comps + 1)..(offset + 1) * (comps + 1)) {
            encode(channel, pixel, [r, g, b, coverage]);
        }
    }
    laid_down.then_some((channel, tile, buffer))
}

/// One tile of a folder's `channel` from its probes `[low, high, shown, under]`; None where it
/// lays nothing down, an error where its result leaves the channel's range and its `mask` (none: shown everywhere) shows it
fn folder_tile(
    inputs: &FlattenInputs<'_>,
    channel: Channel,
    [low, high, shown, under]: [&[f32]; 4],
    mask: Option<&[f32]>,
    tile: (u32, u32),
) -> Result<Option<FlatTile>, FlattenFolderError> {
    let comps = channel.components();
    let mut buffer = empty_tile(channel);
    let mut laid_down = false;
    for (at, offset) in covered(inputs, tile) {
        let rgb = |values: &[f32]| {
            let [r, g, b, _] = texel(values, at);
            [r, g, b]
        };
        let (premultiplied, clipped) = folder_texel([&rgb(low), &rgb(high), &rgb(shown), &rgb(under)], comps, channel.kind() == ChannelKind::Signed);
        if clipped && mask.map_or(1.0, |mask| texel(mask, at)[0]) > 0.0 {
            return Err(FlattenFolderError::ValueOutOfRange);
        }
        let Some(premultiplied) = premultiplied else { continue };

        laid_down = true;
        if let Some(pixel) = buffer.get_mut(offset * (comps + 1)..(offset + 1) * (comps + 1)) {
            encode(channel, pixel, premultiplied);
        }
    }
    Ok(laid_down.then_some((channel, tile, buffer)))
}

/// One tile of a folder's mask capture: the mask value and full coverage on covered texels
fn mask_tile(inputs: &FlattenInputs<'_>, values: &[f32], tile: (u32, u32)) -> FlatMaskTile {
    let mut buffer = vec![0; TILE_AREA * 2];
    for (at, offset) in covered(inputs, tile) {
        if let Some(pixel) = buffer.get_mut(offset * 2..offset * 2 + 2) {
            pixel.copy_from_slice(&[to_u16(texel(values, at)[0]), u16::MAX]);
        }
    }
    (tile, buffer)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
