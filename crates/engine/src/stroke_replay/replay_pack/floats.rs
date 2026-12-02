/// A stroke's value read for every dab: shared, or one per dab.
pub(crate) enum Floats {
    Same(f32),
    Each(Vec<f32>),
}
