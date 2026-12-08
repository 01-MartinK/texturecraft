use std::sync::Arc;

use texturecraft_compose::{DisplayKind, PaddingMaps};
use texturecraft_core::Channel;

use super::CompositeRegion;

/// The display's padding texels that continue across UV seams, each copied from its source
/// texel after the composite, in the components that pad across seams (`compose::pad_tiles`)
#[derive(Clone, Debug)]
pub(crate) struct SeamCrossings {
    /// (texel, source texel) indices in the set, sorted by texel (`PaddingMaps::crossed`)
    pub(super) pairs: Arc<Vec<(u32, u32)>>,
    /// The set's texels across and down, which the indices count
    pub(super) size: (u32, u32),
    /// The components of each display map ([`DisplayKind::ALL`] order) that take the source's value
    pub(super) components: [wgpu::ColorWrites; DisplayKind::ALL.len()],
}

impl SeamCrossings {
    /// `(glossiness, mixes_baked_ao, ambient_occlusion)`: whether the Orm map shows 1 − glossiness,
    /// mixes a baked occlusion map into its red, and the set has an occlusion channel to mix
    pub(super) fn new(
        pairs: Arc<Vec<(u32, u32)>>,
        size: (u32, u32),
        (glossiness, mixes_baked_ao, ambient_occlusion): (bool, bool, bool),
    ) -> Result<Self, &'static str> {
        // The CPU multiplies the source's occlusion by the padding texel's own bake, which the copied texel no longer holds
        if mixes_baked_ao && ambient_occlusion {
            return Err("Padding across UV seams of an Ambient Occlusion channel over baked occlusion uses CPU compositing.");
        }

        let components = DisplayKind::ALL.map(|kind| {
            let mut shown = shown_channels(kind, glossiness);

            // Without an occlusion channel the red is the padding texel's own bake, which the composite already wrote
            if kind == DisplayKind::Orm && mixes_baked_ao {
                shown[0] = None;
            }
            let bits = [wgpu::ColorWrites::RED, wgpu::ColorWrites::GREEN, wgpu::ColorWrites::BLUE, wgpu::ColorWrites::ALPHA];
            shown
                .into_iter()
                .zip(bits)
                .filter(|(channel, _)| channel.is_some_and(PaddingMaps::crosses_seams))
                .fold(wgpu::ColorWrites::empty(), |all, (_, bit)| all | bit)
        });
        Ok(Self { pairs, size, components })
    }

    /// The pairs a composite of `regions` changes, the whole list when it has none: those whose
    /// padding texel was written again or whose source changed
    pub(super) fn touched_by(&self, regions: &[CompositeRegion]) -> Vec<[u32; 2]> {
        let width = self.size.0.max(1);
        let inside = |texel: u32| {
            let (x, y) = (texel % width, texel / width);
            regions.iter().any(|region| (region.min[0]..region.max[0]).contains(&x) && (region.min[1]..region.max[1]).contains(&y))
        };
        self.pairs.iter().filter(|&&(texel, source)| regions.is_empty() || inside(texel) || inside(source)).map(|&(texel, source)| [texel, source]).collect()
    }
}

/// The channel each component of `kind` shows, as `compose::display` packs it; None where it
/// shows something no channel's padding moves (a UV tile's scale)
fn shown_channels(kind: DisplayKind, glossiness: bool) -> [Option<Channel>; 4] {
    use Channel::*;
    match kind {
        DisplayKind::BaseColor => [Some(BaseColor), Some(BaseColor), Some(BaseColor), Some(Opacity)],
        DisplayKind::Orm => [Some(AmbientOcclusion), Some(if glossiness { Glossiness } else { Roughness }), Some(Metallic), Some(SpecularLevel)],
        DisplayKind::Normal => [Some(Normal), Some(Normal), Some(Normal), Some(SheenRoughness)],
        DisplayKind::Height => [Some(Height), Some(Specular), Some(Specular), Some(Specular)],
        DisplayKind::Emissive => [Some(Emissive), Some(Emissive), Some(Emissive), Some(ScatterWeight)],
        DisplayKind::Lobes => [Some(CoatWeight), Some(CoatRoughness), Some(AnisotropyLevel), Some(AnisotropyAngle)],
        DisplayKind::Sheen => [Some(SheenColor), Some(SheenColor), Some(SheenColor), Some(SheenWeight)],
        DisplayKind::Extra => [Some(CoatNormal), Some(CoatNormal), Some(Transmission), None],
    }
}
