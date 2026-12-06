use super::{BrushAlpha, BrushSettings, IMAGE_ALPHA_KIND, LIBRARY_ALPHA_KIND};

/// The GPU brush specialization selected by the tip, UV layout and tool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BrushPipelineKey {
    pub(super) alpha_kind: u32,
    pub(super) shared_surfaces: bool,
    pub(super) smudge: bool,
}

impl BrushPipelineKey {
    /// An available project image takes precedence over a library or built-in tip. Clone uses
    /// the paint kernel with a runtime pickup source, while smudge needs additional passes.
    pub fn from_settings(settings: &BrushSettings, image_available: bool, shared_surfaces: bool, smudge: bool) -> Self {
        let alpha_kind = if image_available {
            IMAGE_ALPHA_KIND
        } else if settings.library_alpha().is_some() {
            LIBRARY_ALPHA_KIND
        } else {
            match settings.alpha {
                BrushAlpha::Round => 0,
                BrushAlpha::Square => 1,
                BrushAlpha::Spray => 2,
                BrushAlpha::Grunge => 3,
                BrushAlpha::Cloud => 4,
                BrushAlpha::Star => 5,
                BrushAlpha::Streaks => 6,
            }
        };
        Self { alpha_kind, shared_surfaces, smudge }
    }

    /// The kernels a stroke with these settings can start in the 3D and the 2D view. On shared UVs
    /// a 2D-view stroke without a stencil (`uv_stencil` false) samples only UV coverage, so it uses
    /// the kernel without shared surfaces as well.
    pub fn for_views(settings: &BrushSettings, image_available: bool, shared_surfaces: bool, smudge: bool, uv_stencil: bool) -> Vec<Self> {
        let mut keys = vec![Self::from_settings(settings, image_available, shared_surfaces, smudge)];
        if shared_surfaces && !uv_stencil {
            keys.push(Self::from_settings(settings, image_available, false, smudge));
        }
        keys
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_uvs_also_prepare_the_coverage_only_2d_kernel_unless_a_stencil_paints_there() {
        let settings = BrushSettings::default();
        let unshared = BrushPipelineKey::from_settings(&settings, false, false, false);
        assert_eq!(BrushPipelineKey::for_views(&settings, false, true, false, false)[1..], [unshared]);
        assert_eq!(BrushPipelineKey::for_views(&settings, false, true, false, true).len(), 1, "a projection keeps its stencil in 2D");
        assert_eq!(BrushPipelineKey::for_views(&settings, false, false, false, false), [unshared]);
    }
}
