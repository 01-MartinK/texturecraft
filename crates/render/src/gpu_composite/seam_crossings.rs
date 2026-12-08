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
    /// The Orm map's red is the source's occlusion channel times the padding texel's own baked
    /// occlusion, which the composite keeps apart for the copy (`SEAM_OCCLUSION_OUTPUT`)
    pub(super) occlusion: bool,
}

impl SeamCrossings {
    /// `(glossiness, mixes_baked_ao, ambient_occlusion)`: whether the Orm map shows 1 - glossiness,
    /// mixes a baked occlusion map into its red, and the set has an occlusion channel to mix
    pub(super) fn new(pairs: Arc<Vec<(u32, u32)>>, size: (u32, u32), (glossiness, mixes_baked_ao, ambient_occlusion): (bool, bool, bool)) -> Self {
        // The CPU multiplies the source's occlusion by the padding texel's own bake, not the source's
        let occlusion = mixes_baked_ao && ambient_occlusion;
        let components = DisplayKind::ALL.map(|kind| {
            let mut shown = shown_channels(kind, glossiness);

            // Without an occlusion channel the red is the padding texel's own bake, which the composite already wrote
            if kind == DisplayKind::Orm && mixes_baked_ao && !ambient_occlusion {
                shown[0] = None;
            }
            let bits = [wgpu::ColorWrites::RED, wgpu::ColorWrites::GREEN, wgpu::ColorWrites::BLUE, wgpu::ColorWrites::ALPHA];
            shown
                .into_iter()
                .zip(bits)
                .filter(|(channel, _)| channel.is_some_and(PaddingMaps::crosses_seams))
                .fold(wgpu::ColorWrites::empty(), |all, (_, bit)| all | bit)
        });
        Self { pairs, size, components, occlusion }
    }

    /// The pairs a composite of `regions` (set texels) changes, the whole list when it has none:
    /// those whose padding texel was written again or whose source changed. As texel indices of the
    /// display halved `shift` times, which shows each 2^shift-th set texel: only the padding texels
    /// it shows, each with the display texel holding its source (the source itself at full size)
    pub(super) fn touched_by(&self, regions: &[CompositeRegion], shift: u32) -> Vec<[u32; 2]> {
        let width = self.size.0.max(1);
        let display_width = (self.size.0 >> shift).max(1);
        let skipped = (1 << shift) - 1;
        let at = |texel: u32| (texel % width, texel / width);

        // The composite redraws each display texel a region meets, so whole 2^shift blocks
        let block = 1 << shift;
        let inside = |(x, y): (u32, u32)| {
            regions.iter().any(|region| {
                let (min, max) = (region.min.map(|side| side & !skipped), region.max.map(|side| side.next_multiple_of(block)));
                (min[0]..max[0]).contains(&x) && (min[1]..max[1]).contains(&y)
            })
        };
        let display = |(x, y): (u32, u32)| (y >> shift) * display_width + (x >> shift);
        self.pairs
            .iter()
            .map(|&(texel, source)| (at(texel), at(source)))
            .filter(|&((x, y), source)| x & skipped == 0 && y & skipped == 0 && (regions.is_empty() || inside((x, y)) || inside(source)))
            .map(|(texel, source)| [display(texel), display(source)])
            .collect()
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
