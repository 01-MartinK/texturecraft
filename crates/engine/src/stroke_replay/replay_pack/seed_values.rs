/// A stroke's seeds read for every dab: counting up, or one per dab.
pub(crate) enum SeedValues {
    Counting(u32),
    Each(Vec<u32>),
}
