use rayon::prelude::*;
use texturecraft_compose::PaddingMaps;
use texturecraft_core::{TextureSet, TileGrid};
use texturecraft_texel::ColorSpace;

use super::rendered_map::RenderedMap;
use super::{
    At, Dest, ExportInput, ExportOptions, FileFormat, Padding, PlannedFile, Sampler, check_scaled_block, diffuse_blocks, layout, resize, scale_export_side,
    tile_side,
};
use crate::{FormatError, MAX_IMAGE_SIZE, Result};

/// Renders the output maps of one texture set's export: the padding and sampling every map shares
pub(super) struct MapRenderer<'a> {
    options: &'a ExportOptions,
    set: &'a TextureSet,
    sampler: Sampler<'a>,
    padding: Option<PaddingMaps>,
    grid: Option<TileGrid>,
    /// The composite's size
    width: u32,
    height: u32,
    /// Dimensions of an atlas block (the whole texture for a set without UV tiles)
    block: (u32, u32),
}

impl<'a> MapRenderer<'a> {
    pub(super) fn new(input: &ExportInput<'a>, options: &'a ExportOptions, planned: &[PlannedFile]) -> Result<MapRenderer<'a>> {
        let set = input.project.texture_set(input.ts)?;
        let (width, height) = (input.composite.resolution, input.composite.height);
        let grid = set.tile_grid();
        let (cols, rows) = grid.map_or((1, 1), |grid| (grid.cols.max(1), grid.rows.max(1)));
        let block = (width / cols, height / rows);
        if block.0.min(block.1) == 0 || block.0.max(block.1) > MAX_IMAGE_SIZE || (block.0 * cols, block.1 * rows) != (width, height) {
            return Err(FormatError::Invalid(format!("composite size {width}×{height} does not fit texture set \"{}\"", set.name)));
        }

        if input.coverage.len() as u64 != u64::from(width) * u64::from(height) {
            return Err(FormatError::Invalid(format!("coverage has {} texels, expected {width}×{height}", input.coverage.len())));
        }

        for map in planned.iter().flat_map(PlannedFile::maps) {
            check_scaled_block(set, block, options.map_size(map))?;
        }

        // All maps share one padding lookup for this texture set
        let make_padding = |reach| PaddingMaps::new(set.uv_padding, input.coverage, (width, height), reach, block, input.seams);
        let padding = match options.padding {
            Padding::None => None,
            Padding::Dilation(reach) | Padding::DilationDefault(reach) | Padding::DilationDiffusion(reach) => Some(make_padding(Some(reach))),
            Padding::Infinite => Some(make_padding(None)),
        };
        let sampler = Sampler::new(input, options, set, block, false);
        Ok(MapRenderer { options, set, sampler, padding, grid, width, height, block })
    }

    /// The export size of map `map_index`'s file of `tile` (None: the whole set)
    pub(super) fn size(&self, map_index: usize, tile: Option<u32>) -> Result<(u32, u32)> {
        let (_, _, w, h) = self.region(tile)?;

        // An atlas scales by the requested size per tile
        let scale = |value| scale_export_side(value, self.block.0, self.options.map_size(map_index));
        Ok((scale(w), scale(h)))
    }

    /// The most bytes map `map_index`'s file of `tile` holds while it renders and encodes as
    /// `format` at `bit_depth`: the render buffer beside the diffusion fill's scratch, then beside
    /// the resized one, then the resized one beside the encoder's samples and the file
    pub(super) fn working_bytes(&self, map_index: usize, tile: Option<u32>, format: FileFormat, bit_depth: u8) -> Result<u64> {
        let map = self.options.preset.maps.get(map_index).ok_or_else(|| FormatError::Invalid("planned map out of range".into()))?;
        let component_count = layout(self.set, map).len() as u64;
        let (_, _, width, height) = self.region(tile)?;
        let (size_width, size_height) = self.size(map_index, tile)?;
        let float_texel_bytes = component_count.saturating_mul(size_of::<f32>() as u64);
        let resized_texels = u64::from(size_width).saturating_mul(u64::from(size_height));
        let rendered_bytes = u64::from(width).saturating_mul(u64::from(height)).saturating_mul(float_texel_bytes);
        let resized_bytes = resized_texels.saturating_mul(float_texel_bytes);

        // Diffusion fills one block at a time: its coverage weights (one float per texel), a copy
        // of the block unless it is the whole region, and the coarser levels (a third of both)
        let diffusion_bytes = if matches!(self.options.padding, Padding::DilationDiffusion(_)) && self.padding.is_some() {
            let block = if tile.is_none() && self.grid.is_some() { self.block } else { (width, height) };
            let block_texels = u64::from(block.0.min(width)).saturating_mul(u64::from(block.1.min(height)));
            let weights = block_texels.saturating_mul(size_of::<f32>() as u64);
            let block_bytes = block_texels.saturating_mul(float_texel_bytes);
            let copy = if block == (width, height) { 0 } else { block_bytes };
            weights.saturating_add(copy).saturating_add(block_bytes.saturating_add(weights) / 3)
        } else {
            0
        };

        let encoding_bytes = encoding_bytes(format, bit_depth, component_count, resized_texels, resized_bytes);
        Ok(rendered_bytes.saturating_add(diffusion_bytes.max(resized_bytes)).max(encoding_bytes))
    }

    /// The composite texels a file of `tile` covers: one tile, or the whole set
    fn region(&self, tile: Option<u32>) -> Result<(u32, u32, u32, u32)> {
        match (tile, self.grid) {
            (Some(t), Some(g)) => {
                let (bx, by) = g.block(t).ok_or_else(|| FormatError::Invalid(format!("UV tile {t} is not in the set's grid")))?;

                // A tile smaller than its block fills the block's top-left corner
                let (width, height) = if self.set.tile_resolutions.is_empty() {
                    self.block
                } else {
                    let side = tile_side(self.set, t, self.block.0);
                    (side, side)
                };
                Ok((bx * self.block.0, by * self.block.1, width, height))
            }
            _ => Ok((0, 0, self.width, self.height)),
        }
    }

    /// Map `map_index` of the preset for `tile`, as `format` at `bit_depth` holds it
    pub(super) fn render(&self, map_index: usize, tile: Option<u32>, format: FileFormat, bit_depth: u8) -> Result<RenderedMap> {
        let options = self.options;
        let map = options.preset.maps.get(map_index).ok_or_else(|| FormatError::Invalid("planned map out of range".into()))?;
        let channel_layout = layout(self.set, map);
        let component_count = channel_layout.len();
        let inverted: Vec<bool> = channel_layout.iter().map(|(d, _)| map.inverted.contains(d)).collect();
        let pads_flat: Vec<bool> = channel_layout.iter().map(|(_, source)| source.pads_flat()).collect();
        let (x0, y0, w, h) = self.region(tile)?;
        let size = self.size(map_index, tile)?;
        let sampler = &self.sampler;
        let padding = self.padding.as_ref();
        let beyond_default = matches!(options.padding, Padding::DilationDefault(_) | Padding::Infinite);

        let mut data = vec![0.0f32; w as usize * h as usize * component_count];
        data.par_chunks_mut(w as usize * component_count).enumerate().for_each(|(row_y, row)| {
            let y = y0 + row_y as u32;
            for (column, x) in (x0..x0 + w).enumerate() {
                let at = |cross_seams| {
                    padding
                        .and_then(|padding| padding.source(cross_seams, x, y))
                        .map(|(sx, sy)| At::Texel(sx, sy))
                        .or_else(|| beyond_default.then_some(At::Default))
                };
                let (padded, flat) = if sampler.covered(x, y) { (Some(At::Texel(x, y)), Some(At::Texel(x, y))) } else { (at(true), at(false)) };

                // The normal cache is shared by virtual normal components, which all use flat padding
                let mut cache = None;
                for (component, (_, source)) in channel_layout.iter().enumerate() {
                    let Some(at) = (if pads_flat.get(component).copied().unwrap_or(false) { flat } else { padded }) else { continue };
                    if let Some(value) = row.get_mut(column * component_count + component) {
                        let sample = sampler.sample(source, at, &mut cache);
                        *value = if inverted.get(component).copied().unwrap_or(false) { 1.0 - sample } else { sample };
                    }
                }
            }
        });

        // Diffuse into the texels the dilation did not reach
        if let (Padding::DilationDiffusion(_), Some(padding)) = (options.padding, padding) {
            let block = if tile.is_none() && self.grid.is_some() { self.block } else { (w, h) };
            diffuse_blocks(
                &mut data,
                (w as usize, h as usize),
                component_count,
                &padding.flat,
                (x0 as usize, y0 as usize),
                (block.0 as usize, block.1 as usize),
            );
        }

        let mut data = resize(data, (w, h), component_count, size);

        // Integer sRGB converts in `encode`; other color spaces convert here
        let space = options.space_for_map(map, format, bit_depth);
        let float = format.holds_float(bit_depth);
        let convert = (space != ColorSpace::Srgb || float) && space != ColorSpace::LinearRec709;
        if convert {
            data.par_chunks_mut(component_count).for_each(|px| {
                if let [r, g, b, ..] = px {
                    [*r, *g, *b] = space.from_linear_rec709([*r, *g, *b]);
                }
            });
        }
        let srgb = channel_layout.iter().map(|(d, _)| *d != Dest::A && !float && space == ColorSpace::Srgb).collect();

        // A colour space the user chose is written into the colour maps (data maps have none)
        let embed = (options.color_space.is_some() && map.is_color() && component_count >= 3).then_some(space);
        Ok(RenderedMap { data, size, component_count, srgb, embed })
    }
}

/// The most bytes encoding `texels` samples of `component_count` components as `format` at
/// `bit_depth` holds, with the `resized_bytes` float samples it starts from: the encoder's samples
/// beside the file, and the wider copies formats that rearrange channels make first
fn encoding_bytes(format: FileFormat, bit_depth: u8, component_count: u64, texels: u64, resized_bytes: u64) -> u64 {
    let sample_bytes = u64::from(bit_depth.div_ceil(8)).max(1);
    let samples = |components: u64| texels.saturating_mul(components).saturating_mul(sample_bytes);

    // EXR keeps the codec image's bytes, the typed samples copied out of it and the planar
    // channels copied from those at once, so it holds a copy more than the other formats
    const EXR_SAMPLE_COPIES: u64 = 3;
    const OTHER_SAMPLE_COPIES: u64 = 2;
    let sample_copies = if format == FileFormat::Exr { EXR_SAMPLE_COPIES } else { OTHER_SAMPLE_COPIES };
    let mut peak = resized_bytes.saturating_add(samples(component_count).saturating_mul(sample_copies));

    // The TIFF codec holds the image's bytes, the typed samples it copies out of them and the
    // uncompressed output it reserves at once
    const TIFF_CODEC_BUFFERS: u64 = 3;
    // The HDR codec holds the image's bytes and the typed samples it copies out of them while it
    // writes the file: one byte per channel and a shared exponent a texel
    const HDR_OUTPUT_BYTES_PER_TEXEL: u64 = 4;

    // Float gray widens to RGB (or RGBA): the widened floats, then their bytes beside them
    let widened = match (format, component_count) {
        (FileFormat::Hdr, 1 | 2) | (FileFormat::Tiff, 1) if format.holds_float(bit_depth) => Some(3),
        (FileFormat::Tiff, 2) if format.holds_float(bit_depth) => Some(4),
        _ => None,
    };
    if let Some(components) = widened {
        let widened_bytes = texels.saturating_mul(components).saturating_mul(size_of::<f32>() as u64);
        peak = peak.max(resized_bytes.saturating_add(widened_bytes)).max(widened_bytes.saturating_mul(2));
        if format == FileFormat::Tiff {
            peak = peak.max(widened_bytes.saturating_mul(TIFF_CODEC_BUFFERS));
        }
        if format == FileFormat::Hdr {
            peak = peak.max(widened_bytes.saturating_mul(2).saturating_add(texels.saturating_mul(HDR_OUTPUT_BYTES_PER_TEXEL)));
        }
    }

    // Integer channel remaps and PGM's gray copy the floats first, then quantize beside them
    let remapped = match (format, component_count) {
        (FileFormat::Jpeg, 2) => Some((resized_bytes, 1)),
        (FileFormat::Jpeg, 4) => Some((resized_bytes, 3)),
        (FileFormat::Tiff, 2) if !format.holds_float(bit_depth) => Some((resized_bytes, 4)),
        (FileFormat::Pgm, 2..) => Some((texels.saturating_mul(size_of::<f32>() as u64), 1)),
        _ => None,
    };
    if let Some((copy_bytes, components)) = remapped {
        peak = peak.max(resized_bytes.saturating_add(copy_bytes).saturating_add(samples(components))).max(samples(components).saturating_mul(2));
    }

    peak
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exr_estimate_holds_the_floats_beside_the_codec_image_typed_and_planar_copies() {
        let texels = 1024 * 1024;
        let float_bytes = size_of::<f32>() as u64;
        let half_bytes = size_of::<u16>() as u64;
        let resized_bytes = texels * float_bytes;

        // 32-bit: the floats and three more buffers of four bytes per texel
        assert!(encoding_bytes(FileFormat::Exr, 32, 1, texels, resized_bytes) >= resized_bytes + 3 * texels * float_bytes);

        // 16-bit: the floats and three more buffers of two bytes per texel
        assert!(encoding_bytes(FileFormat::Exr, 16, 1, texels, resized_bytes) >= resized_bytes + 3 * texels * half_bytes);

        // An integer format keeps its smaller estimate
        assert!(encoding_bytes(FileFormat::Png, 8, 1, texels, resized_bytes) < resized_bytes + 3 * texels);
    }

    #[test]
    fn widened_float_estimates_hold_the_codec_buffers_together() {
        let texels = 1024 * 1024;
        let float_bytes = size_of::<f32>() as u64;

        // Gray widens to RGB and gray-alpha to RGBA: three buffers of the widened samples
        for (component_count, widened_components) in [(1, 3), (2, 4)] {
            let resized_bytes = texels * component_count * float_bytes;
            let widened_bytes = texels * widened_components * float_bytes;

            assert!(encoding_bytes(FileFormat::Tiff, 32, component_count, texels, resized_bytes) >= 3 * widened_bytes, "{component_count} components");
        }

        // Float gray HDR: the image bytes and their typed copy, beside the file it writes
        let widened_bytes = texels * 3 * float_bytes;
        assert!(encoding_bytes(FileFormat::Hdr, 32, 1, texels, texels * float_bytes) > 2 * widened_bytes, "the HDR file counts too");
    }
}
