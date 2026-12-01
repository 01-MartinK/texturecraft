use super::{CurvatureDetail, CurvatureLevels, UvGBuffer, Weak};

pub(super) struct CurvatureCache {
    pub(super) gbuf: Weak<UvGBuffer>,
    pub(super) map: Weak<Vec<f32>>,
    pub(super) size: [u32; 2],
    pub(super) needed: [bool; CurvatureDetail::BLURRED_SIZES],
    pub(super) levels: CurvatureLevels,
}
