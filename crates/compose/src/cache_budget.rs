//! Settings › Preview options › Local cache budget: the memory TextureCraft's rebuildable caches may hold
//!
//! Each tile and field cache (whole-map fields, curvature sizes, micro details, the layers below an
//! edited one per texture set, evaluation fields and painted path tiles) may hold a sixth of it,
//! which at the default is the 256 MiB each held before; projector depth views and layer
//! thumbnails get smaller fractions. The shares limit each cache, not their sum. Caches count
//! bytes only, so a 4K or 8K set keeps as many maps as fit instead of a fixed number.

use std::sync::atomic::{AtomicUsize, Ordering};

/// The budget a new installation uses: what the caches held before the budget was a setting
pub const DEFAULT_CACHE_BUDGET_MIB: u32 = 1536;

/// The share of the budget each tile or field cache may hold: one over this (see the module documentation)
const TILE_CACHES: usize = 6;

/// Projector depth views get 1/48 of the budget: 32 MiB, about ten fills' grids, by default
const PROJECTOR_DEPTH_FRACTION: usize = 48;

/// Layer thumbnails get 1/1024 of the budget: 96 thumbnails of 64 x 64 texels by default
const THUMBNAIL_FRACTION: usize = 1024;

const BYTES_PER_MIB: usize = 1 << 20;

static CACHE_BUDGET_BYTES: AtomicUsize = AtomicUsize::new(DEFAULT_CACHE_BUDGET_MIB as usize * BYTES_PER_MIB);

/// Use `mib` MiB for all caches together; 0 keeps only what an evaluation in progress needs
pub fn set_cache_budget_mib(mib: u32) {
    let bytes = (mib as usize).saturating_mul(BYTES_PER_MIB);
    CACHE_BUDGET_BYTES.store(bytes, Ordering::Relaxed);
}

/// The bytes all caches may hold together
pub fn cache_budget_bytes() -> usize {
    CACHE_BUDGET_BYTES.load(Ordering::Relaxed)
}

/// The bytes each tile or field cache may hold
pub fn tile_cache_bytes() -> usize {
    cache_budget_bytes() / TILE_CACHES
}

/// The bytes the projector depth views of one mesh may hold
pub fn projector_depth_bytes() -> usize {
    cache_budget_bytes() / PROJECTOR_DEPTH_FRACTION
}

/// The bytes layer thumbnails may hold
pub fn thumbnail_bytes() -> usize {
    cache_budget_bytes() / THUMBNAIL_FRACTION
}

/// Entries from the newest end of `entries` (most recently used last) whose bytes fit `limit`,
/// at least `minimum` of them
pub fn newest_within<T>(entries: &[T], limit: usize, minimum: usize, bytes: impl Fn(&T) -> usize) -> usize {
    let mut held = 0usize;
    let fitting = entries
        .iter()
        .rev()
        .take_while(|entry| {
            held = held.saturating_add(bytes(entry));
            held <= limit
        })
        .count();

    fitting.max(minimum).min(entries.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_bytes_decide_how_many_entries_stay() {
        let entries = vec![10usize; 100];

        assert_eq!(newest_within(&entries, 1000, 1, |bytes| *bytes), 100, "a hundred small entries fit");
        assert_eq!(newest_within(&entries, 25, 1, |bytes| *bytes), 2);
        assert_eq!(newest_within(&entries, 5, 1, |bytes| *bytes), 1, "the newest stays whatever its size");
        assert_eq!(newest_within(&entries, 5, 0, |bytes| *bytes), 0);
    }
}
