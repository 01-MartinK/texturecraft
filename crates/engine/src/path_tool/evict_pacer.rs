use super::{Snap, TileImage, evict};

/// Runs [`evict`] only when the snapshots may have outgrown the budget. `evict` charges every
/// kept snapshot, so calling it after each appended path made a repaint of n paths cost n
/// scans of up to n snapshots. A snapshot differs from the one before it only in the tiles its
/// path painted, so those tiles bound what it adds: `held` is an upper bound on the bytes
/// charged, and the scan runs once it passes the budget (then `held` is exact again).
pub(super) struct EvictPacer {
    pub(super) held: usize,
}

impl EvictPacer {
    /// Scan the snapshots kept from the previous repaint once, trimming them to the budget.
    pub(super) fn start(snaps: &mut [Option<Snap>], edited: usize) -> Self {
        Self { held: evict(snaps, texturecraft_compose::cache_budget::tile_cache_bytes(), edited) }
    }

    /// A snapshot was appended after a path that painted `tiles` tile positions of `state`'s images.
    pub(super) fn appended(&mut self, snaps: &mut [Option<Snap>], edited: usize, state: &Snap, tiles: usize) {
        let tile_bytes: usize = state.values().map(|image| texturecraft_texel::TILE_AREA * image.comps() * 2).sum();

        // The new snapshot may also own a table per image (a write after the clone copies it)
        let table_bytes: usize = state.values().map(TileImage::table_bytes).sum();
        self.held = self.held.saturating_add(tiles.saturating_mul(tile_bytes)).saturating_add(table_bytes);
        let limit = texturecraft_compose::cache_budget::tile_cache_bytes();
        if self.held > limit {
            self.held = evict(snaps, limit, edited);
        }
    }
}
