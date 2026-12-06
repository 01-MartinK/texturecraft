use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use super::CompositeRegion;

mod page_storage;
mod pending_packed_size;

pub(super) use page_storage::{PageCodec, RestoreRegion, StoredPage};
use pending_packed_size::PendingPackedSize;

/// The size of one cache page in viewport pixels.
pub const MATERIAL_CACHE_PAGE: u32 = 128;
/// Maximum width and height of a background capture in pages.
pub const MATERIAL_CACHE_BATCH: [u32; 2] = [32, 8];

mod material_cache_state;
pub use material_cache_state::MaterialCacheState;

mod material_cache_job;
pub use material_cache_job::MaterialCacheJob;

mod below_plan;
pub(super) use below_plan::BelowPlan;

mod cache_layout;
pub(super) use cache_layout::CacheLayout;

#[derive(Default)]
pub(super) struct BelowCache {
    owner: Option<(usize, Weak<()>, CacheLayout)>,
    pages: BTreeMap<[u32; 2], StoredPage>,
    ready_jobs: Vec<Weak<AtomicU8>>,
    pub(super) occupied: Option<Arc<BTreeSet<(u32, u32)>>>,
    allocations: BTreeMap<wgpu::Buffer, BTreeSet<[u32; 2]>>,
    reclaim: Vec<PendingPackedSize>,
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
        self.pages.get(&at)
    }

    /// The end of a horizontal run of resident pages or of missing pages.
    pub(super) fn run_end(&self, left: u32, limit: u32, top: u32) -> u32 {
        let row = top / MATERIAL_CACHE_PAGE;
        let first = left / MATERIAL_CACHE_PAGE;
        let resident = self.pages.contains_key(&[first, row]);
        let mut next = first + 1;
        while next * MATERIAL_CACHE_PAGE < limit && self.pages.contains_key(&[next, row]) == resident {
            next += 1;
        }
        (next * MATERIAL_CACHE_PAGE).min(limit)
    }

    pub(super) fn restore_band(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        codec: &PageCodec,
        scratch: &wgpu::Buffer,
        target: RestoreRegion,
    ) -> Result<bool, String> {
        let [left, top] = target.origin;
        let [width, height] = target.size;

        // A partially resident region is split at page boundaries by the caller
        if self.get([left / MATERIAL_CACHE_PAGE, top / MATERIAL_CACHE_PAGE]).is_none() {
            return Ok(false);
        }

        let mut y = top;
        while y < top + height {
            let py = y / MATERIAL_CACHE_PAGE;
            let bottom = ((py + 1) * MATERIAL_CACHE_PAGE).min(top + height);
            let mut x = left;
            while x < left + width {
                let px = x / MATERIAL_CACHE_PAGE;
                let page = self.get([px, py]).ok_or("Missing page in a resident material band.")?;
                let mut next = px + 1;
                while next * MATERIAL_CACHE_PAGE < left + width && self.get([next, py]).is_some_and(|other| page.can_restore_together(other, next - px)) {
                    next += 1;
                }
                let right = (next * MATERIAL_CACHE_PAGE).min(left + width);
                let part = RestoreRegion {
                    origin: [x % MATERIAL_CACHE_PAGE, y % MATERIAL_CACHE_PAGE],
                    size: [right - x, bottom - y],
                    word: target.word + (y - top) * target.pitch + (x - left),
                    pitch: target.pitch,
                    plane_words: target.plane_words,
                };
                codec.restore(device, encoder, page, scratch, part)?;
                #[cfg(test)]
                {
                    self.hits += (next - px) as usize;
                }
                x = right;
            }
            y = bottom;
        }
        Ok(true)
    }

    pub(super) fn reuse(&mut self, region: CompositeRegion, job: &MaterialCacheJob) -> bool {
        if !self.covers(region) {
            return false;
        }

        self.mark_ready(job);
        true
    }

    fn mark_ready(&mut self, job: &MaterialCacheJob) {
        self.ready_jobs.retain(|state| state.strong_count() != 0);
        self.ready_jobs.push(Arc::downgrade(&job.state));
        job.set(MaterialCacheState::Ready);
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

    pub(super) fn insert(
        &mut self,
        region: CompositeRegion,
        (pages, pending): (Vec<StoredPage>, PendingPackedSize),
        job: MaterialCacheJob,
    ) -> Result<(), String> {
        if page_coordinates(region).count() != pages.len() {
            return Err("The GPU material cache returned an incomplete batch.".into());
        }

        for (at, pixels) in page_coordinates(region).zip(pages) {
            let allocation = pixels.allocation();
            self.allocations
                .entry(allocation.clone())
                .or_insert_with(|| {
                    self.bytes += allocation.size();
                    BTreeSet::new()
                })
                .insert(at);
            if let Some(old) = self.pages.insert(at, pixels) {
                let allocation = old.allocation();
                if let Some(pages) = self.allocations.get_mut(allocation) {
                    pages.remove(&at);
                    if pages.is_empty() {
                        self.allocations.remove(allocation);
                        self.bytes -= allocation.size();
                    }
                }
            }
        }
        self.reclaim.push(pending);
        self.mark_ready(&job);
        Ok(())
    }

    /// Trim completed allocations on the same queue as the pack and restore passes.
    /// The foreground can read the original allocation while the counter or budget is pending.
    pub(super) fn reclaim_unused_capacity(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mut available: u64, retiring: &Arc<AtomicU64>) {
        let mut copy_source_bytes = 0;
        for mut pending in std::mem::take(&mut self.reclaim) {
            if !self.allocations.contains_key(&pending.allocation) {
                continue;
            }

            let Some(size) = pending.size_bytes() else {
                self.reclaim.push(pending);
                continue;
            };

            let Ok(size) = size else { continue };
            if size >= pending.allocation.size() {
                continue;
            }

            if size > available {
                self.reclaim.push(pending);
                continue;
            }

            let old = pending.allocation;
            let new = crate::gpu_trace::scoped(device, "compacting GPU material cache storage", || {
                let new = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("tc_material_cache_compact_batch"),
                    size,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("tc_material_cache_trim") });
                encoder.copy_buffer_to_buffer(&old, 0, &new, 0, size);
                queue.submit([encoder.finish()]);
                new
            });
            let Ok(new) = new else { continue };
            let Some(pages) = self.allocations.remove(&old) else { continue };
            for at in &pages {
                if let Some(page) = self.pages.get_mut(at) {
                    page.use_allocation(new.clone());
                }
            }
            self.allocations.insert(new, pages);
            self.bytes -= old.size() - size;
            copy_source_bytes += old.size();
            available -= size;
        }

        // Submitted copies retain their source buffers across frames and cache replacements
        if copy_source_bytes != 0 {
            retiring.fetch_add(copy_source_bytes, Ordering::AcqRel);
            let retiring = retiring.clone();
            queue.on_submitted_work_done(move || {
                retiring.fetch_sub(copy_source_bytes, Ordering::AcqRel);
            });
        }
    }
}

fn page_coordinates(region: CompositeRegion) -> impl Iterator<Item = [u32; 2]> {
    let [left, top] = region.min.map(|p| p / MATERIAL_CACHE_PAGE);
    let [right, bottom] = region.max.map(|p| p.div_ceil(MATERIAL_CACHE_PAGE));
    (top..bottom).flat_map(move |y| (left..right).map(move |x| [x, y]))
}

impl Drop for BelowCache {
    fn drop(&mut self) {
        for state in self.ready_jobs.iter().filter_map(Weak::upgrade) {
            state.store(MaterialCacheState::Retry as u8, Ordering::Release);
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
