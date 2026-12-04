use super::Decal;

#[derive(Debug, PartialEq)]
pub(super) struct DecalSource {
    pub(super) frame: Decal,
    /// The images whose alpha crops the frame, the first one there at a texel
    pub(super) alpha_images: Vec<DecalAlpha>,
}

/// One candidate for a frame's alpha image
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum DecalAlpha {
    /// A registered image (`MaterialImages::register_image`)
    Image(u32),
    /// One image per UV tile: the offset of its tile-image table (`ProceduralInputs::pack_tile_images`)
    Tiles(u32),
}
