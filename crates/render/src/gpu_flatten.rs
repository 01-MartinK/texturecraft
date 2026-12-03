//! Flatten a layer or a folder on the GPU. The compositor's capture programs
//! ([`FlattenCapture`]) give, per channel, what the CPU's `compose::flatten_layer` and
//! `compose::flatten_folder` work out per texel. An error is what the flatten reports: the CPU
//! flattens only where [`available`] says there is no usable GPU.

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

/// Whether `device` can flatten at all (not in a browser, nor on an adapter the compositor refuses)
pub fn available(device: &wgpu::Device) -> bool {
    !cfg!(target_arch = "wasm32") && crate::gpu_composite::GpuCompositor::supports(device)
}

/// Rows a capture composites and reads back at once, so a large set never sits in host memory
/// whole. This bounds the work and the readback of one pass, not the capture texture: that stays
/// the size of the whole texture set (1 GiB at 8192 x 8192) for as long as the renderer keeps it.
const BAND_ROWS: u32 = 8 * TILE;

/// Layer `layer` alone (its content times its mask) as premultiplied (value, coverage) tiles per
/// channel, as `compose::flatten_layer` gives them. A layer reading anchor points or the stack
/// below it, or lighting its own material, draws over the stack below it, which composites as usual
/// so its anchor points and material reach it; any other layer draws alone.
pub fn flatten_layer(gpu: Gpu<'_>, renderer: &mut Renderer, inputs: &FlattenInputs<'_>, layer: LayerId) -> Result<Vec<FlatTile>, String> {
    let project = inputs.project;
    let content = project.content_layer(layer).ok_or("The layer's source is missing.")?;
    if content.is_group() {
        return Err("A folder is not a layer to flatten alone.".into());
    }

    let owners = [layer, project.mask_owner(layer), content.id];
    let over_stack = owners.iter().filter_map(|id| project.layers.get(id)).any(|owner| owner.reads_stack() || lights_material_of(owner));
    let mut shown = Vec::new();
    if over_stack {
        shown.extend(project.walk(inputs.ts).iter().map(|&(id, _)| id).take_while(|&id| id != layer));
    }
    shown.push(layer);

    let set = project.texture_set(inputs.ts).map_err(|error| error.to_string())?;
    let channels = drawn_channels(content, &set.channel_list());
    if over_stack && holding_folders(project, layer)?.iter().filter_map(|id| project.layers.get(id)).any(publishes_mask_anchor) {
        return Err("A folder holding the layer publishes an anchor point in its mask, which the GPU flatten leaves out.".into());
    }

    // Over the stack, each channel draws on its own: the layer's other channels keep their blending for the material it reads
    let mut flat = Vec::new();
    let mut shared = None;
    for channel in channels.iter().copied() {
        let mut own;
        let (program, from) = if over_stack {
            let alone = alone_project(project, inputs.ts, layer, &shown, (content.id, &[channel]))?;
            own = compile(inputs, &alone)?;
            let drawn = alone.drawn.filter(|&drawn| own.has_draw(drawn)).ok_or("The layer's draw is missing from its program.")?;

            // A layer drawing nothing in this channel lays nothing down
            let Some(from) = own.draw_start(drawn) else { continue };
            (&mut own, Some(from))
        } else {
            if shared.is_none() {
                shared = Some(compile(inputs, &alone_project(project, inputs.ts, layer, &shown, (content.id, &channels))?)?);
            }
            (shared.as_mut().ok_or("The layer's program is missing.")?, None)
        };
        program.set_capture(FlattenCapture { slot: channel_slot(channel), alone: true, from, start: None });
        for (rows, tiles) in bands(inputs) {
            let values = renderer.capture_on_gpu(gpu.0, gpu.1, (inputs.ts, set.size()), rows.clone(), program)?;
            flat.extend(tiles.iter().filter_map(|&tile| layer_tile(inputs, channel, (&values, rows.start), tile)));
        }
    }
    Ok(flat)
}

/// Folder `folder` (or folder instance) as `compose::flatten_folder` gives it: what its layers lay
/// down over the stack below, per channel, and its mask. A folder whose layers read anchor points
/// or the stack draws over the stack below with every slot started again where it draws. A folder
/// whose layers light their own material, or whose mask reads anchor points or the stack or has a
/// geometry or height part, is refused (the outer error).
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

    let mask_owner = project.layers.get(&project.mask_owner(folder)).ok_or("The folder's mask owner is missing.")?;
    let tree = drawn_tree(project, drawn);

    // The CPU lights a layer in the folder with the material of the stack as it is, also over black and white: a probe has one stack
    if tree.iter().any(|layer| lights_material_of(layer)) {
        return Err("A layer in the folder lights its own material, which the GPU flatten cannot draw over black and white yet.".into());
    }

    // The mask preview draws the folder's mask alone, without the stack below and the geometry and height parts
    if [folder, mask_owner.id].iter().filter_map(|id| project.layers.get(id)).any(mask_reads_stack) {
        return Err("The folder's mask reads anchor points or the stack below it.".into());
    }
    if mask_owner.geometry_mask.is_some() || mask_owner.height_mask.enabled {
        return Err("The folder's mask has a geometry or height part.".into());
    }

    let set = project.texture_set(inputs.ts).map_err(|error| error.to_string())?;
    let channels = drawn_channels(drawn, &set.channel_list());

    // The stack below (drawn before the folder), the folder over it, and over black and white
    let walk = project.walk(inputs.ts);
    let at = walk.iter().position(|&(id, _)| id == folder).ok_or("The folder's place is missing.")?;
    let below: Vec<LayerId> = walk.iter().take(at).map(|&(id, _)| id).collect();
    let mut with_folder = below.clone();
    with_folder.push(folder);
    let under = compile(inputs, &alone_project(project, inputs.ts, folder, &below, (drawn.id, &[]))?)?;
    let shown_project = alone_project(project, inputs.ts, folder, &with_folder, (drawn.id, &channels))?;
    let shown = compile(inputs, &shown_project)?;

    // Over black and white: alone, or with the shown probe, every slot started again where the
    // folder draws, when a layer in it reads anchor points or the stack (a folder drawing nothing lays nothing down either way)
    let draw = shown_project.drawn.filter(|&id| shown.has_draw(id)).ok_or("The folder's draw is missing from its program.")?;
    let from = shown.draw_start(draw).filter(|_| tree.iter().any(|layer| layer.reads_stack()));

    // The probes leave the masks of the folder and the folders holding it out, with the anchor points they publish
    let publishers = holding_folders(project, folder)?.into_iter().chain([folder, mask_owner.id]);
    let reads = from.is_some() || below.iter().filter_map(|id| project.layers.get(id)).any(Layer::reads_stack);
    if reads && publishers.filter_map(|id| project.layers.get(&id)).any(publishes_mask_anchor) {
        return Err("The folder or a folder holding it publishes an anchor point in its mask, which the GPU flatten leaves out.".into());
    }
    let alone = match from {
        Some(_) => None,
        None => Some(compile(inputs, &alone_project(project, inputs.ts, folder, &[folder], (drawn.id, &channels))?)?),
    };
    let mut mask = folder_mask(inputs, folder, mask_owner)?;
    let mut probes: Vec<CompositeProgram> = [Some(under), Some(shown), alone].into_iter().flatten().collect();
    let over_black_and_white = probes.len() - 1;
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
            for (program, start) in [(0, None), (1, None), (over_black_and_white, Some(0.0)), (over_black_and_white, Some(1.0))] {
                let program = &mut probes[program];
                program.set_capture(FlattenCapture { slot, alone: false, from: start.and(from), start });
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
    program.set_capture(FlattenCapture { slot: 0, alone: false, from: None, start: None });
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

/// Whether `layer`'s mask reads an anchor point or the stack below it
fn mask_reads_stack(layer: &Layer) -> bool {
    layer.mask.iter().flat_map(|mask| mask.effects.iter()).any(|effect| effect.visible && (effect.reads(None) || effect.kind.reads_stack()))
}

/// Whether `layer`'s mask publishes an anchor point
fn publishes_mask_anchor(layer: &Layer) -> bool {
    layer
        .mask
        .iter()
        .filter(|mask| mask.enabled)
        .flat_map(|mask| mask.effects.iter())
        .any(|effect| effect.visible && matches!(effect.kind, texturecraft_core::EffectKind::Anchor))
}

/// The visible layers folder `folder` draws, through folders and instances (an instance draws its source whatever the source's own visibility)
fn drawn_tree<'a>(project: &'a Project, folder: &Layer) -> Vec<&'a Layer> {
    let mut drawn = Vec::new();
    let mut todo: Vec<(LayerId, usize)> = folder.children().iter().map(|&id| (id, 0)).collect();
    while let Some((id, depth)) = todo.pop() {
        let Some(layer) = project.layers.get(&id).filter(|layer| layer.visible && depth <= 2 * texturecraft_core::project::MAX_DEPTH) else { continue };
        drawn.push(layer);
        if let Some(content) = project.content_layer(id).filter(|content| content.id != id) {
            drawn.push(content);
        }
        let children = project.content_layer(id).map_or(&[][..], Layer::children);
        todo.extend(children.iter().map(|&child| (child, depth + 1)));
    }
    drawn
}

/// Whether a base colour effect of `layer` reads its other channels as a material (lighting, PBR Validate)
fn lights_material_of(layer: &Layer) -> bool {
    layer.content_effects.iter().any(|effect| effect.visible && lights_material(&effect.kind))
}

/// The channels of texture set channels `set` that `drawn` lays down (enabled, not off or at zero opacity)
fn drawn_channels(drawn: &Layer, set: &[Channel]) -> Vec<Channel> {
    set.iter().copied().filter(|&channel| drawn.blend(channel).is_some_and(|blend| blend.mode != BlendMode::Disable && blend.opacity > 0.0)).collect()
}

/// What a probe draws: its document, what draws the shown target, and the copies of paint layers
/// with the layer whose painted pixels they read
struct Alone {
    project: Project,
    drawn: Option<LayerId>,
    aliases: Vec<(LayerId, LayerId)>,
}

/// `project` whose texture set `ts` draws only `shown` and the folders holding `target` (a shown
/// target folder with its contents). The probes change copies, never the layers themselves, so
/// every instance elsewhere (of the target, of a folder holding it or of the layer it draws) keeps
/// drawing them as they are. The holding folders' copies draw in place: visible, their masks left
/// out, every channel at Normal full opacity, and listing only what the probe keeps. A shown
/// `target` draws visible, its mask left out when it draws a folder, and `channels` of the layer
/// it draws (`content`) blend Normal at full opacity. The target itself is forced visible, as the
/// CPU's flatten forces it.
fn alone_project(project: &Project, ts: usize, target: LayerId, shown: &[LayerId], (content, channels): (LayerId, &[Channel])) -> Result<Alone, String> {
    let mut alone = project.clone();
    let set = alone.texture_set(ts).map_err(|error| error.to_string())?;
    let (set_channels, stack) = (set.channel_list(), set.stack.clone());
    let holding = holding_folders(project, target)?;
    if let Some(layer) = alone.layers.get_mut(&target) {
        layer.visible = true;
    }

    let mut aliases = Vec::new();
    let drawn = shown.contains(&target).then(|| isolated_target(&mut alone, (target, content), channels, &mut aliases));
    let probe = Probe { holding: &holding, shown, target: (target, drawn), set_channels: &set_channels };
    let stack = probe.list(&mut alone, &stack, 0);
    alone.texture_sets.get_mut(ts).ok_or("The texture set is missing.")?.stack = stack;
    Ok(Alone { project: alone, drawn, aliases })
}

/// What a probe of [`alone_project`] draws
struct Probe<'a> {
    holding: &'a [LayerId],
    shown: &'a [LayerId],
    /// The target and what draws in its place when it is shown
    target: (LayerId, Option<LayerId>),
    set_channels: &'a [Channel],
}

impl Probe<'_> {
    /// `list` (a stack or a folder's children) with only what the probe draws: a copy of each holding folder, the target's draw, and the shown layers
    fn list(&self, project: &mut Project, list: &[LayerId], depth: usize) -> Vec<LayerId> {
        let mut kept = Vec::new();
        for &id in list {
            if self.holding.contains(&id) && depth <= texturecraft_core::project::MAX_DEPTH {
                let Some(mut copy) = project.layers.get(&id).cloned() else { continue };
                let children = self.list(project, copy.children(), depth + 1);
                if let texturecraft_core::LayerKind::Group { children: listed, .. } = &mut copy.kind {
                    *listed = children;
                }
                copy.visible = true;
                mask_off(&mut copy);
                for &channel in self.set_channels {
                    copy.channels.insert(channel, texturecraft_core::ChannelBlend { mode: BlendMode::Normal, opacity: 1.0 });
                }
                kept.push(insert_copy(project, copy));
            } else if id == self.target.0 {
                kept.extend(self.target.1);
            } else if self.shown.contains(&id) {
                kept.push(id);
            }
        }
        kept
    }
}

/// What draws in place of a shown `target`: a copy of the layer it draws (`content`) with `channels`
/// at Normal full opacity, and a folder's mask left out, so the content's other draws keep it as it
/// is. A paint layer's copy reads its pixels (`aliases`).
fn isolated_target(project: &mut Project, (target, content): (LayerId, LayerId), channels: &[Channel], aliases: &mut Vec<(LayerId, LayerId)>) -> LayerId {
    let Some(copy) = project.layers.get(&content).cloned() else { return target };
    let (folder, paint) = (copy.is_group(), matches!(copy.kind, texturecraft_core::LayerKind::Paint));
    let drawn = insert_copy(project, copy);
    if paint {
        aliases.push((drawn, content));
    }
    full_blend(project, drawn, channels);
    if target == content {
        return content_drawn(project, drawn, folder);
    }

    // An instance, through any other instances, draws the content's copy
    let Some(mut copy) = project.layers.get(&target).cloned() else { return drawn };
    copy.kind = texturecraft_core::LayerKind::Instance { source: drawn };
    let copy = insert_copy(project, copy);
    content_drawn(project, copy, folder)
}

/// `id` forced visible, its mask left out when it draws a folder
fn content_drawn(project: &mut Project, id: LayerId, folder: bool) -> LayerId {
    if let Some(layer) = project.layers.get_mut(&id) {
        layer.visible = true;
        if folder {
            mask_off(layer);
        }
    }
    id
}

/// Add `copy` under a new id and give that id
fn insert_copy(project: &mut Project, mut copy: Layer) -> LayerId {
    copy.id = project.alloc_id();
    let id = copy.id;
    project.layers.insert(id, copy);
    id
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

/// Channels `channels` of layer `id` blending Normal at full opacity
fn full_blend(project: &mut Project, id: LayerId, channels: &[Channel]) {
    let Some(layer) = project.layers.get_mut(&id) else { return };
    for (channel, blend) in &mut layer.channels {
        if channels.contains(channel) {
            blend.mode = BlendMode::Normal;
            blend.opacity = 1.0;
        }
    }
}

/// A probe's program; a paint layer's copy reads the layer's pixels (shared tiles, packed once)
fn compile(inputs: &FlattenInputs<'_>, alone: &Alone) -> Result<CompositeProgram, String> {
    let mut pixels = std::borrow::Cow::Borrowed(inputs.pixels);
    for &(copy, layer) in &alone.aliases {
        for channel in Channel::ALL {
            if let Some(image) = inputs.pixels.layer(layer, channel) {
                pixels.to_mut().layers.insert((copy, channel), image.clone());
            }
        }
    }
    let mut program = CompositeProgram::try_compile_flatten(&alone.project, &pixels, inputs.ts)?;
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
