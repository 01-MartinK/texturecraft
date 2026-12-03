/// What a flatten capture program writes instead of the display maps: four f32 per texel (the
/// `capture` words of `composite.wgsl`, band uniform package slot 3)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlattenCapture {
    /// The destination slot captured (`channel_slot`); a mask preview captures its mask
    pub slot: u32,
    /// The layer alone: its content times its mask over nothing, as premultiplied value and
    /// coverage, its blending left out. Otherwise the slot's composited value
    pub alone: bool,
    /// Every slot's starting value in place of the channel defaults
    pub start: Option<f32>,
}

impl FlattenCapture {
    /// The band uniform's package slot: the slot plus one (zero: no capture), the mode, the start
    pub(crate) fn band_uniform(capture: Option<FlattenCapture>) -> [u32; 4] {
        capture
            .map_or([0; 4], |capture| [capture.slot + 1, u32::from(capture.alone), u32::from(capture.start.is_some()), capture.start.unwrap_or(0.0).to_bits()])
    }
}
