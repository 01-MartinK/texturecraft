use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Weak};

use super::CompositeRegion;

mod page_storage;
pub(super) use page_storage::{PageCodec, PendingPage, RestoreRegion, StoredPage};

/// The size of one cache page in viewport pixels.
pub const MATERIAL_CACHE_PAGE: u32 = 128;
/// Maximum width and height of a background capture in pages.
pub const MATERIAL_CACHE_BATCH: [u32; 2] = [8, 4];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MaterialCacheState {
    Pending,
    Ready,
    Refused,
    Retry,
}

/// A request for a rectangle of viewport pages of the committed lower material.
#[derive(Clone, Debug)]
pub struct MaterialCacheJob {
    pub(crate) region: CompositeRegion,
    state: Arc<AtomicU8>,
    pub(super) occupied: Option<Arc<BTreeSet<(u32, u32)>>>,
}

impl MaterialCacheJob {
    pub fn new(region: CompositeRegion) -> Self {
        Self { region, state: Arc::default(), occupied: None }
    }

    /// Atlas pages the surface or its padding can sample. Empty gaps in a dirty
    /// rectangle need no cached lower material.
    pub fn with_occupied_pages(mut self, occupied: Arc<BTreeSet<(u32, u32)>>) -> Self {
        self.occupied = Some(occupied);
        self
    }

    pub fn state(&self) -> MaterialCacheState {
        match self.state.load(Ordering::Acquire) {
            1 => MaterialCacheState::Ready,
            2 => MaterialCacheState::Refused,
            3 => MaterialCacheState::Retry,
            _ => MaterialCacheState::Pending,
        }
    }

    pub(crate) fn set(&self, state: MaterialCacheState) {
        self.state.store(state as u8, Ordering::Release);
    }

    pub(super) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }
}

#[derive(Debug)]
pub(super) struct BelowPlan {
    pub(super) identity: Arc<()>,
    pub(super) cut: u32,
    pub(super) skip_fields: bool,
    pub(super) channels: u32,
    pub(super) words: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct CacheLayout {
    pub(super) extent: (u32, u32),
    pub(super) shift: u32,
    pub(super) padding: u32,
    pub(super) channels: u32,
}

pub(super) struct PreparingPage {
    pub(super) region: CompositeRegion,
    pub(super) pixels: PendingPage,
    pub(super) job: MaterialCacheJob,
}

struct ReadyPage {
    pixels: StoredPage,
    job: MaterialCacheJob,
}

#[derive(Default)]
pub(super) struct BelowCache {
    owner: Option<(usize, Weak<()>, CacheLayout)>,
    pages: BTreeMap<[u32; 2], ReadyPage>,
    pub(super) occupied: Option<Arc<BTreeSet<(u32, u32)>>>,
    pub(super) preparing: Option<PreparingPage>,
    bytes: u64,
    #[cfg(test)]
    pub(super) hits: usize,
}

impl BelowCache {
    pub(super) fn select(&mut self, ts: usize, identity: &Arc<()>, layout: CacheLayout) -> bool {
        let identity = Arc::downgrade(identity);
        if self.owner.as_ref().is_none_or(|(set, owner, old)| *set != ts || !owner.ptr_eq(&identity) || *old != layout) {
            *self = Self::default();
            self.owner = Some((ts, identity, layout));
            return true;
        }
        false
    }

    pub(super) fn owned_by(&self, ts: usize) -> bool {
        self.owner.as_ref().is_some_and(|(set, _, _)| *set == ts)
    }

    pub(super) fn has_owner(&self) -> bool {
        self.owner.is_some()
    }

    pub(super) fn bytes(&self, ts: usize) -> u64 {
        if self.owned_by(ts) { self.bytes } else { 0 }
    }

    pub(super) fn stored_bytes(&self) -> u64 {
        self.bytes
    }

    pub(super) fn release_if(&mut self, predicate: impl FnOnce(usize) -> bool) -> bool {
        if self.owner.as_ref().is_some_and(|(set, identity, _)| identity.strong_count() == 0 || predicate(*set)) {
            *self = Self::default();
            return true;
        }
        false
    }

    pub(super) fn get(&self, at: [u32; 2]) -> Option<&StoredPage> {
        self.pages.get(&at).map(|page| &page.pixels)
    }

    pub(super) fn reuse(&mut self, region: CompositeRegion, job: &MaterialCacheJob) -> bool {
        if !self.covers(region) {
            return false;
        }
        for at in page_coordinates(region) {
            if let Some(page) = self.pages.get_mut(&at) {
                page.job = job.clone();
            }
        }
        job.set(MaterialCacheState::Ready);
        true
    }

    pub(super) fn covers(&self, region: CompositeRegion) -> bool {
        page_coordinates(region).all(|at| self.pages.contains_key(&at))
    }

    pub(super) fn covers_surface(&self, region: CompositeRegion, has_coverage: bool) -> bool {
        page_coordinates(region)
            .all(|at| self.pages.contains_key(&at) || (has_coverage && self.occupied.as_ref().is_some_and(|pages| !pages.contains(&(at[0], at[1])))))
    }

    pub(super) fn intersects(&self, region: CompositeRegion) -> bool {
        page_coordinates(region).any(|at| self.pages.contains_key(&at))
    }

    pub(super) fn insert(&mut self, region: CompositeRegion, pages: Vec<StoredPage>, job: MaterialCacheJob) -> Result<(), String> {
        if page_coordinates(region).count() != pages.len() {
            return Err("The GPU material cache returned an incomplete batch.".into());
        }
        for (at, pixels) in page_coordinates(region).zip(pages) {
            self.bytes += pixels.bytes();
            if let Some(old) = self.pages.insert(at, ReadyPage { pixels, job: job.clone() }) {
                self.bytes -= old.pixels.bytes();
            }
        }
        job.set(MaterialCacheState::Ready);
        Ok(())
    }
}

fn page_coordinates(region: CompositeRegion) -> impl Iterator<Item = [u32; 2]> {
    let [left, top] = region.min.map(|p| p / MATERIAL_CACHE_PAGE);
    let [right, bottom] = region.max.map(|p| p.div_ceil(MATERIAL_CACHE_PAGE));
    (top..bottom).flat_map(move |y| (left..right).map(move |x| [x, y]))
}

impl Drop for BelowCache {
    fn drop(&mut self) {
        for page in self.pages.values() {
            page.job.set(MaterialCacheState::Retry);
        }
        if let Some(page) = &self.preparing {
            page.job.set(MaterialCacheState::Retry);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_distinguishes_empty_atlas_gaps_from_cold_material() {
        let mut cache = BelowCache::default();
        cache.occupied = Some(Arc::new(BTreeSet::from([(1, 0)])));
        let gap = CompositeRegion::from_pixels([0, 0], [MATERIAL_CACHE_PAGE; 2]);
        let both = CompositeRegion::from_pixels([0, 0], [2 * MATERIAL_CACHE_PAGE, MATERIAL_CACHE_PAGE]);

        assert!(cache.covers_surface(gap, true));
        assert!(!cache.covers_surface(gap, false));
        assert!(!cache.covers_surface(both, true));
    }
}
