//! Keep the device preview visible while a worker prepares a regular paint stroke for the document.

use super::*;
use texturecraft_texel::TileImage;

mod prepare_paint;
pub use prepare_paint::PreparePaint;

mod prepared_paint;
pub use prepared_paint::PreparedPaint;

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
