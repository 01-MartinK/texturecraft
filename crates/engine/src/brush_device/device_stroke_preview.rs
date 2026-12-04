use super::{BTreeMap, Channel, DeviceStroke, PaintTarget, TileImage};

pub struct DeviceStrokePreview<'a> {
    pub ts: usize,
    pub target: PaintTarget,
    pub values: &'a BTreeMap<Channel, [f32; 3]>,
    pub mask_value: f32,
    /// The image resource whose gray a mask stroke paints per texel in place of `mask_value`.
    pub mask_image: Option<&'a str>,
    pub opacity: f32,
    /// The Eraser: the stroke scales the target's paint and coverage down instead of painting.
    pub erase: bool,
    /// A clone stroke paints these values (straight, then full coverage where read) in place of
    /// `values` or the mask gray; a mask's are under `MASK_CHANNEL`.
    pub carried: Option<&'a BTreeMap<Channel, TileImage>>,
    pub stroke: &'a dyn DeviceStroke,
}
