#[derive(Clone, Copy, Default)]
pub(in super::super) struct CompositeAvailability {
    pub(in super::super) reason: &'static str,
    /// An auxiliary view temporarily replaces the material display.
    pub(in super::super) temporarily_hidden: bool,
    /// The device's largest texture side, which can halve a set's display (0: no limit)
    pub(in super::super) max_texture_side: u32,
}
