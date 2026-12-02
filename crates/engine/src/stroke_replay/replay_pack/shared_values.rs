use super::{DabValues, VALUE_BYTES, dab_shared::DabShared, floats::Floats, items, per_dab::PerDab, seed_values::SeedValues, seeds::Seeds};

/// A stroke's flow, hardness, depth and seed, read for each dab.
pub(crate) struct SharedValues {
    flow: Floats,
    hardness: Floats,
    depth: Floats,
    seeds: SeedValues,
}

impl SharedValues {
    pub(crate) fn read(shared: &DabShared, count: u64, blob: &[u8]) -> Option<Self> {
        let floats = |values: PerDab| match values {
            PerDab::Same(value) => Some(Floats::Same(value)),
            PerDab::Each(span) => (span.count == count).then(|| items(blob, span, VALUE_BYTES, |reader| reader.f32())).flatten().map(Floats::Each),
        };
        let seeds = match shared.seeds {
            Seeds::Counting(first) => SeedValues::Counting(first),
            Seeds::Each(span) => SeedValues::Each((span.count == count).then(|| items(blob, span, VALUE_BYTES, |reader| reader.u32())).flatten()?),
        };
        Some(Self { flow: floats(shared.flow)?, hardness: floats(shared.hardness)?, depth: floats(shared.depth)?, seeds })
    }

    /// The counts were checked against the dab count in `read`.
    pub(crate) fn at(&self, index: usize) -> DabValues {
        let float = |values: &Floats| match values {
            Floats::Same(value) => *value,
            Floats::Each(values) => values.get(index).copied().unwrap_or_default(),
        };
        let seed = match &self.seeds {
            SeedValues::Counting(first) => first.wrapping_add(index as u32),
            SeedValues::Each(seeds) => seeds.get(index).copied().unwrap_or_default(),
        };
        (float(&self.flow), float(&self.hardness), float(&self.depth), seed)
    }
}
