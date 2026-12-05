//! Keep the device preview visible while a worker prepares a regular paint stroke for the document.

use super::*;
use texturecraft_texel::TileImage;

pub struct PreparePaint {
    reader: crate::brush_device::AlphaReader,
    tiles: BrushTiles,
    id: u64,
    target: PaintTarget,
    pixels: texturecraft_compose::PixelStore,
    values: BTreeMap<Channel, [f32; 3]>,
    gray: MaskGray,
    opacity: f32,
    erase: bool,
}

pub struct PreparedPaint {
    id: u64,
    alpha: TileImage,
    dirty: BrushTiles,
    staging: Staging,
}

impl PreparePaint {
    pub fn run(self) -> std::result::Result<PreparedPaint, String> {
        let mut staging = Staging::default();
        let mut dirty = BrushTiles::new();
        let alpha = (self.reader)(&self.tiles, &mut |alpha, coordinates| {
            let tiles: BrushTiles = coordinates.iter().copied().filter(|&(x, y)| alpha.is_allocated(x, y)).collect();
            let source = CommitSource {
                alpha,
                tiles: &tiles,
                opacity: self.opacity,
                erase: self.erase,
                per_texel: None,
                carried: None,
                carried_alpha: None,
                carried_mask: None,
            };
            match self.target {
                PaintTarget::Layer(id) => staging.stage_layer(&self.pixels, id, &self.values, &source),
                PaintTarget::Mask(id) => staging.stage_mask(&self.pixels, id, &self.gray, &source),
            }
            dirty.extend(tiles);
        })?;
        Ok(PreparedPaint { id: self.id, alpha, dirty, staging })
    }
}

impl Session {
    pub fn releasing_stroke(&self) -> Option<u64> {
        self.stroke.as_ref().filter(|s| s.releasing).map(|s| s.display_id)
    }

    pub fn prepare_paint_release(&mut self) -> Option<PreparePaint> {
        let stroke = self.stroke.as_mut()?;
        if stroke.releasing || stroke.stencil.is_some() || stroke.canvas.pickup.is_some() || stroke.device_error.is_some() || stroke.canvas.dirty.is_empty() {
            return None;
        }
        let task = PreparePaint {
            id: stroke.display_id,
            target: stroke.target?,
            reader: stroke.device.as_ref()?.release_reader()?,
            tiles: stroke.canvas.dirty.clone(),
            pixels: self.doc.pixels.clone(),
            values: stroke.values.clone(),
            gray: stroke.mask_gray.clone(),
            opacity: stroke.stroke.settings.opacity,
            erase: stroke.erase,
        };
        stroke.releasing = true;
        Some(task)
    }

    pub fn finish_paint_release(&mut self, paint: PreparedPaint) -> Result<()> {
        let stroke = self
            .stroke
            .as_mut()
            .filter(|s| s.releasing && s.display_id == paint.id)
            .ok_or_else(|| EngineError::Other("The released paint stroke is no longer active.".into()))?;
        stroke.releasing = false;
        stroke.device = None;
        stroke.canvas.alpha = paint.alpha;
        stroke.canvas.dirty = paint.dirty;
        stroke.display_tiles.extend(&stroke.canvas.dirty);
        stroke.staging = paint.staging;
        self.end_stroke_with(None)
    }
}
