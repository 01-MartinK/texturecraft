use super::{BrushAlpha, BrushSettings, IMAGE_ALPHA_KIND, LIBRARY_ALPHA_KIND};

/// The GPU brush specialization selected by the tip, UV layout and tool.
#[derive(Clone, Copy, PartialEq, Eq)]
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
}
