//! Flatten a layer or a folder on the GPU. The compositor's capture programs
//! ([`FlattenCapture`]) give, per channel, what the CPU's `compose::flatten_layer` and
//! `compose::flatten_folder` work out per texel. An error leaves the flatten to the CPU.

use texturecraft_compose::FlattenFolderError;
use texturecraft_compose::eval::{FlatMaskTile, FlatTile, FlattenedFolder, folder_texel, lights_material};
use texturecraft_core::{BlendMode, Channel, ChannelKind, Layer, LayerId, Mask, MaskBackground, Project};
use texturecraft_geom::NO_TRI;
use texturecraft_texel::{TILE, TILE_AREA, to_u16, to_u16_signed};

use crate::Renderer;
use crate::gpu_composite::{CompositeProgram, FlattenCapture, channel_slot};

mod flatten_inputs;

pub use flatten_inputs::FlattenInputs;

/// The device and queue a flatten runs on
type Gpu<'a> = (&'a wgpu::Device, &'a wgpu::Queue);

/// Rows a capture composites and reads back at once, so a large set never sits in host memory
/// whole. This bounds the work and the readback of one pass, not the capture texture: that stays
/// the size of the whole texture set (1 GiB at 8192 x 8192) for as long as the renderer keeps it.
const BAND_ROWS: u32 = 8 * TILE;

/// Layer `layer` alone (its content times its mask) as premultiplied (value, coverage) tiles per
/// channel, as `compose::flatten_layer` gives them. A layer reading anchor points, the stack below
/// it or its own other channels (lighting its base colour) is refused: the capture leaves them out.
pub fn flatten_layer(gpu: Gpu<'_>, renderer: &mut Renderer, inputs: &FlattenInputs<'_>, layer: LayerId) -> Result<Vec<FlatTile>, String> {
    let project = inputs.project;
    let content = project.content_layer(layer).ok_or("The layer's source is missing.")?;
    if content.is_group() {
        return Err("A folder is not a layer to flatten alone.".into());
    }

    let owners = [layer, project.mask_owner(layer), content.id];
    refuse_reads_or_lighting(owners.iter().filter_map(|id| project.layers.get(id)), "The layer")?;

    let set = project.texture_set(inputs.ts).map_err(|error| error.to_string())?;
    let channels = drawn_channels(content, &set.channel_list());
    let alone = alone_project(project, inputs.ts, layer, &[layer], (content.id, &channels))?;
    let mut program = compile(inputs, &alone)?;
    let mut flat = Vec::new();
    for channel in channels {
        program.set_capture(FlattenCapture { slot: channel_slot(channel), alone: true, start: None });
        for (rows, tiles) in bands(inputs) {
            let values = renderer.capture_on_gpu(gpu.0, gpu.1, (inputs.ts, set.size()), rows.clone(), &program)?;
            flat.extend(tiles.iter().filter_map(|&tile| layer_tile(inputs, channel, (&values, rows.start), tile)));
        }
    }
    Ok(flat)
}

/// Folder `folder` (or folder instance) as `compose::flatten_folder` gives it: what its layers lay
/// down over the stack below, per channel, and its mask. A folder whose layers or mask read anchor
/// points or the stack, whose layers light their own material, whose mask has a geometry or
/// height part, or an instance of a folder in its own texture set, is refused (the outer error).
pub fn flatten_folder(
    gpu: Gpu<'_>,
    renderer: &mut Renderer,
    inputs: &FlattenInputs<'_>,
    folder: LayerId,
) -> Result<Result<FlattenedFolder, FlattenFolderError>, String> {
    let project = inputs.project;
    let Some(drawn) = project.content_layer(folder).filter(|drawn| drawn.is_group()) else { return Ok(Err(FlattenFolderError::NotAFolder)) };
    if project.locate(folder).is_none_or(|(ts, _, _)| ts != inputs.ts) {
        return Err("The folder is not in the texture set.".into());
    }

    // An instance shares its source's blending with the source's own draw
    if drawn.id != folder && project.locate(drawn.id).is_some_and(|(ts, _, _)| ts == inputs.ts) {
        return Err("The folder instance's source is drawn in the same texture set.".into());
    }

    let mask_owner = project.layers.get(&project.mask_owner(folder)).ok_or("The folder's mask owner is missing.")?;
    let mut read = project.render_tree(&[folder]);
    read.extend([folder, mask_owner.id]);
    refuse_reads_or_lighting(read.iter().filter_map(|id| project.layers.get(id)), "The folder")?;
    if mask_owner.geometry_mask.is_some() || mask_owner.height_mask.enabled {
        return Err("The folder's mask has a geometry or height part.".into());
    }

    let set = project.texture_set(inputs.ts).map_err(|error| error.to_string())?;
    let channels = drawn_channels(drawn, &set.channel_list());

    // The stack below (drawn before the folder), the folder over it, and over black and white
    let walk = project.walk(inputs.ts);
    let at = walk.iter().position(|&(id, _)| id == folder).ok_or("The folder's place is missing.")?;
    let below: Vec<LayerId> = walk.iter().take(at).map(|&(id, _)| id).collect();

    // The probes draw a holding folder at full blend with the folder in it, so an instance of it below would change between them
    let holding = holding_folders(project, folder)?;
    let instances_below = below.iter().filter_map(|id| project.layers.get(id)?.instance_source());
    if instances_below.flat_map(|source| project.render_tree(&[source])).any(|id| holding.contains(&id)) {
        return Err("An instance of a folder holding the folder is drawn below it.".into());
    }
    let mut with_folder = below.clone();
    with_folder.push(folder);
    let under = compile(inputs, &alone_project(project, inputs.ts, folder, &below, (drawn.id, &[]))?)?;
    let shown = compile(inputs, &alone_project(project, inputs.ts, folder, &with_folder, (drawn.id, &channels))?)?;
    let alone = compile(inputs, &alone_project(project, inputs.ts, folder, &[folder], (drawn.id, &channels))?)?;
    let mut mask = folder_mask(inputs, folder, mask_owner)?;
    let mut probes = [under, shown, alone];
    let mut content = Vec::new();
    let mut masks = Vec::new();
    for (rows, tiles) in bands(inputs) {
        let mask = match &mut mask {
            Some(program) => Some(renderer.capture_on_gpu(gpu.0, gpu.1, (inputs.ts, set.size()), rows.clone(), program)?),
            None => None,
        };
        for &channel in &channels {
            let slot = channel_slot(channel);
            let mut values = Vec::with_capacity(4);
            for (program, start) in [(0, None), (1, None), (2, Some(0.0)), (2, Some(1.0))] {
                let program = &mut probes[program];
                program.set_capture(FlattenCapture { slot, alone: false, start });
                values.push(renderer.capture_on_gpu(gpu.0, gpu.1, (inputs.ts, set.size()), rows.clone(), program)?);
            }
            let [under, shown, low, high] = <[Vec<f32>; 4]>::try_from(values).map_err(|_| "A folder probe is missing.")?;
            for &tile in &tiles {
                match folder_tile(inputs, channel, ([&low, &high, &shown, &under], rows.start), mask.as_deref(), tile) {
                    Ok(Some(flat)) => content.push(flat),
                    Ok(None) => {}
                    Err(error) => return Ok(Err(error)),
                }
            }
        }
        if let Some(values) = &mask {
            masks.extend(tiles.iter().map(|&tile| mask_tile(inputs, (values, rows.start), tile)));
        }
    }
    Ok(Ok((content, masks)))
}

/// The mask preview program of `folder`'s enabled mask (none without one), forced visible
fn folder_mask(inputs: &FlattenInputs<'_>, folder: LayerId, owner: &Layer) -> Result<Option<CompositeProgram>, String> {
    if !owner.mask.as_ref().is_some_and(|mask| mask.enabled) {
        return Ok(None);
    }

    let mut visible = inputs.project.clone();
    if let Some(layer) = visible.layers.get_mut(&folder) {
        layer.visible = true;
    }
    let mut program = CompositeProgram::try_compile_mask_preview(&visible, inputs.pixels, inputs.ts, folder, None, None)?;
    program.set_surface_inputs(inputs.mesh, inputs.gbuf, Some(inputs.baked))?;
    program.set_tile_images(inputs.images);
    program.set_capture(FlattenCapture { slot: 0, alone: false, start: None });
    Ok(Some(program))
}

/// Rows of the set and the tiles to flatten in them
type Band = (std::ops::Range<u32>, Vec<(u32, u32)>);

/// The set's rows in bands of [`BAND_ROWS`], each with the tiles to flatten in it
fn bands(inputs: &FlattenInputs<'_>) -> Vec<Band> {
    let height = inputs.gbuf.height;
    (0..height.div_ceil(BAND_ROWS))
        .map(|band| {
            let rows = band * BAND_ROWS..((band + 1) * BAND_ROWS).min(height);
            let tiles = inputs.tiles.iter().copied().filter(|&(_, ty)| rows.contains(&(ty * TILE))).collect();
            (rows, tiles)
        })
        .filter(|(_, tiles): &(_, Vec<_>)| !tiles.is_empty())
        .collect()
}

/// Refuse (as `what`) when any of `layers` reads the stack below it or lights its own material
fn refuse_reads_or_lighting<'a>(mut layers: impl Iterator<Item = &'a Layer> + Clone, what: &str) -> Result<(), String> {
    if layers.clone().any(Layer::reads_stack) {
        return Err(format!("{what} reads the stack below it."));
    }
    if layers.any(lights_material_of) {
        return Err(format!("{what} lights its own material."));
    }
    Ok(())
}

/// Whether a base colour effect of `layer` reads its other channels as a material (lighting, PBR Validate)
fn lights_material_of(layer: &Layer) -> bool {
    layer.content_effects.iter().any(|effect| effect.visible && lights_material(&effect.kind))
}

/// The channels of texture set channels `set` that `drawn` lays down (enabled, not off or at zero opacity)
fn drawn_channels(drawn: &Layer, set: &[Channel]) -> Vec<Channel> {
    set.iter().copied().filter(|&channel| drawn.blend(channel).is_some_and(|blend| blend.mode != BlendMode::Disable && blend.opacity > 0.0)).collect()
}

/// `project` whose texture set `ts` draws only `shown` and the folders holding `target` (a shown
/// target folder with its contents). Those folders draw in place: forced visible, their masks
/// left out and every channel at Normal full opacity. A shown `target` is forced visible, its mask
/// left out when it is a folder, and `channels` of it and the layer it draws (`content`) blend
/// Normal at full opacity. Other instances of `content` then draw an untouched copy of it, and a
/// hidden folder's contents keep their own visibility for the instances of it that stay in view.
fn alone_project(project: &Project, ts: usize, target: LayerId, shown: &[LayerId], (content, channels): (LayerId, &[Channel])) -> Result<Project, String> {
    let mut alone = project.clone();
    let set_channels = alone.texture_set(ts).map_err(|error| error.to_string())?.channel_list();
    let holding = holding_folders(project, target)?;

    // Everything else in the set is hidden: the shown layers, a shown target folder's contents and the holding folders stay
    let walk = project.walk(ts);
    let mut kept: std::collections::BTreeSet<LayerId> = shown.iter().copied().chain(holding.iter().copied()).collect();
    if let Some((at, depth)) = walk.iter().position(|&(id, _)| id == target).filter(|_| shown.contains(&target)).and_then(|at| Some((at, walk.get(at)?.1))) {
        kept.extend(walk.iter().skip(at + 1).take_while(|&&(_, inner)| inner > depth).map(|&(id, _)| id));
    }

    // A hidden folder's contents keep their own visibility: an instance of the folder kept in view draws them
    let mut hidden = std::collections::BTreeSet::new();
    for (id, _) in &walk {
        if kept.contains(id) {
            continue;
        }

        hidden.insert(*id);
        let inside_hidden = project.locate(*id).and_then(|(_, parent, _)| parent).is_some_and(|parent| hidden.contains(&parent));
        if !inside_hidden && let Some(layer) = alone.layers.get_mut(id) {
            layer.visible = false;
        }
    }
    for folder in &holding {
        if let Some(layer) = alone.layers.get_mut(folder) {
            layer.visible = true;
            mask_off(layer);
            for &channel in &set_channels {
                layer.channels.insert(channel, texturecraft_core::ChannelBlend { mode: BlendMode::Normal, opacity: 1.0 });
            }
        }
    }
    if shown.contains(&target) {
        keep_other_instances(&mut alone, target, content);
    }
    if let Some(layer) = alone.layers.get_mut(&target).filter(|_| shown.contains(&target)) {
        layer.visible = true;
        if layer.is_group() || layer.instance_source().is_some_and(|source| project.layers.get(&source).is_some_and(Layer::is_group)) {
            mask_off(layer);
        }
    }
    full_blend(&mut alone, [target, content], channels);
    Ok(alone)
}

/// Point the instances of `content` other than `target` at an untouched copy of it, so they keep
/// its blending and mask while the shown target's are changed (a lower instance stays the stack
/// the target is laid over, as in the probe without the target)
fn keep_other_instances(project: &mut Project, target: LayerId, content: LayerId) {
    // The instances `target` itself draws through keep the changed content
    let mut chain = vec![target];
    while let Some(source) = chain.last().and_then(|id| project.layers.get(id)?.instance_source()).filter(|&source| source != content) {
        if chain.len() > texturecraft_core::project::MAX_DEPTH {
            break;
        }
        chain.push(source);
    }

    let instances: Vec<LayerId> =
        project.layers.values().filter(|layer| !chain.contains(&layer.id) && layer.instance_source() == Some(content)).map(|layer| layer.id).collect();
    if instances.is_empty() {
        return;
    }

    let Some(mut copy) = project.layers.get(&content).cloned() else { return };
    copy.id = project.alloc_id();
    let copy_id = copy.id;
    project.layers.insert(copy_id, copy);
    for id in instances {
        if let Some(layer) = project.layers.get_mut(&id) {
            layer.kind = texturecraft_core::LayerKind::Instance { source: copy_id };
        }
    }
}

/// The folders holding `id`, innermost first
fn holding_folders(project: &Project, id: LayerId) -> Result<Vec<LayerId>, String> {
    let mut holding = Vec::new();
    let mut parent = project.locate(id).ok_or("The layer is not in a stack.")?.1;
    for _ in 0..=texturecraft_core::project::MAX_DEPTH {
        let Some(folder) = parent else { break };
        holding.push(folder);
        parent = project.locate(folder).and_then(|(_, parent, _)| parent);
    }
    Ok(holding)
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
    let mut program = CompositeProgram::try_compile_flatten(project, inputs.pixels, inputs.ts)?;
    program.set_surface_inputs(inputs.mesh, inputs.gbuf, Some(inputs.baked))?;
    program.set_tile_images(inputs.images);
    Ok(program)
}

/// The covered texels of tile `(tx, ty)`: (index in a band of rows from `top`, offset in the tile)
fn covered<'a>(inputs: &'a FlattenInputs<'_>, (tx, ty): (u32, u32), top: u32) -> impl Iterator<Item = (usize, usize)> + 'a {
    let gbuf = inputs.gbuf.as_ref();
    let (width, height) = (gbuf.width, gbuf.height);
    (0..TILE).flat_map(|y| (0..TILE).map(move |x| (x, y))).filter_map(move |(x, y)| {
        let (px, py) = (tx * TILE + x, ty * TILE + y);
        let covered = px < width && py < height && py >= top && gbuf.tri.get((py * width + px) as usize).is_some_and(|tri| *tri != NO_TRI);
        covered.then(|| (((py - top) * width + px) as usize, (y * TILE + x) as usize))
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
fn layer_tile(inputs: &FlattenInputs<'_>, channel: Channel, (values, top): (&[f32], u32), tile: (u32, u32)) -> Option<FlatTile> {
    let comps = channel.components();
    let mut buffer = empty_tile(channel);
    let mut laid_down = false;
    for (at, offset) in covered(inputs, tile, top) {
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
    ([low, high, shown, under], top): ([&[f32]; 4], u32),
    mask: Option<&[f32]>,
    tile: (u32, u32),
) -> Result<Option<FlatTile>, FlattenFolderError> {
    let comps = channel.components();
    let mut buffer = empty_tile(channel);
    let mut laid_down = false;
    for (at, offset) in covered(inputs, tile, top) {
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
fn mask_tile(inputs: &FlattenInputs<'_>, (values, top): (&[f32], u32), tile: (u32, u32)) -> FlatMaskTile {
    let mut buffer = vec![0; TILE_AREA * 2];
    for (at, offset) in covered(inputs, tile, top) {
        if let Some(pixel) = buffer.get_mut(offset * 2..offset * 2 + 2) {
            pixel.copy_from_slice(&[to_u16(texel(values, at)[0]), u16::MAX]);
        }
    }
    (tile, buffer)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
