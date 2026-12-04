use super::{BTreeMap, Channel, GpuStencil, LayerId, LiveBrushTarget};

/// The active stroke's GPU alpha, sampled in the corresponding paint layer or mask effect.
#[derive(Clone)]
pub struct LiveBrush {
    pub target: LiveBrushTarget,
    pub opacity: f32,
    /// The Eraser: the stroke scales the target's paint and coverage down. A layer target then
    /// lists the channels the commit erases, with unused values.
    pub erase: bool,
    pub alpha: wgpu::TextureView,
    /// Supplies opacity modulation and Base Color for a projection stroke.
    pub stencil: Option<GpuStencil>,
    /// A clone or smudge stroke paints the values it carries on the device instead of the
    /// target's values or gray; a mask's under `MASK_CHANNEL`.
    pub carried: Option<LiveCarried>,
}

/// Where a clone's or smudge's carried values live on the device: the compositor reads them at
/// each texel plus `offset` wherever the stroke has alpha (no readback while the stroke paints).
#[derive(Clone, Debug)]
pub struct LiveCarried {
    /// Scalar channels: R16 layers (smudge) or four channels per RGBA16 layer (clone source)
    pub scalars: wgpu::TextureView,
    /// Channels of three components, one RGBA16 layer each
    pub colors: wgpu::TextureView,
    /// The clone offset in texels (zero for a smudge)
    pub offset: [i32; 2],
    /// Per carried channel: in the color layers, its layer and its component
    pub channels: BTreeMap<Channel, CarriedSlot>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CarriedSlot {
    pub color: bool,
    pub layer: u32,
    pub component: u32,
    /// The channel's own stroke alpha, an R16 layer of the scalar map (a source with per-channel
    /// coverage); None: the stroke alpha
    pub alpha: Option<u32>,
}

/// `CarriedSlot::descriptor`'s bit for a channel's own alpha (composite.wgsl `CARRIED_ALPHA`)
pub(super) const CARRIED_ALPHA: u32 = 1 << 16;

impl CarriedSlot {
    /// The operation word `ext[3]` of a live paint operation that reads this slot (composite_brush.wgsl
    /// `carried_value`): bit 0 set, bit 1 color, bits 2-3 the component, bits 4-15 the layer; with
    /// the channel's own alpha bit 16 and its layer from bit 17
    pub(super) fn descriptor(self) -> u32 {
        let alpha = self.alpha.map_or(0, |layer| CARRIED_ALPHA | (layer << 17));
        1 | (u32::from(self.color) << 1) | ((self.component & 3) << 2) | ((self.layer & 0xfff) << 4) | alpha
    }
}

impl LiveBrush {
    pub(super) fn validate(&self, size: (u32, u32)) -> Result<(), &'static str> {
        let alpha = self.alpha.texture();
        if (alpha.width(), alpha.height()) != size || alpha.format() != wgpu::TextureFormat::R16Uint {
            return Err("The live brush alpha does not match the texture set.");
        }

        let valid = match &self.target {
            LiveBrushTarget::Layer { values, .. } => values.values().flatten().all(|v| v.is_finite()),
            LiveBrushTarget::Mask { value, .. } => value.is_finite(),
        };
        let fits = |view: &wgpu::TextureView| (view.texture().width(), view.texture().height()) == size;
        // The descriptor holds 12 bits of a value layer and 15 of an alpha layer
        let carried_fits = self.carried.as_ref().is_none_or(|carried| {
            fits(&carried.scalars)
                && fits(&carried.colors)
                && carried
                    .channels
                    .iter()
                    .all(|(channel, slot)| slot.color == (channel.components() == 3) && slot.layer < 1 << 12 && slot.alpha.is_none_or(|layer| layer < 1 << 15))
        });
        if !carried_fits {
            return Err("The live clone values do not match the texture set.");
        }

        if !valid || !self.opacity.is_finite() {
            return Err("The live brush has invalid paint values.");
        }

        Ok(())
    }

    /// Where the live compositor reads the carried values of `channel`
    pub(super) fn carried_slot(&self, channel: Channel) -> Option<CarriedSlot> {
        self.carried.as_ref()?.channels.get(&channel).copied()
    }

    /// The live paint of `channel` on paint layer or content paint effect `id`: its value, the
    /// stroke opacity and whether it erases.
    pub(super) fn value_for_layer(&self, id: LayerId, channel: Channel) -> Option<([f32; 3], f32, bool)> {
        let LiveBrushTarget::Layer { layer, values } = &self.target else { return None };
        if *layer != id {
            return None;
        }

        values.get(&channel).map(|&value| (value, self.opacity.clamp(0.0, 1.0), self.erase))
    }
}
