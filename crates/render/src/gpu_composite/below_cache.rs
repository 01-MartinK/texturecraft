use std::collections::VecDeque;
use std::sync::{Arc, Weak};

pub(super) const PAGE: u32 = 128;
const MAX_BYTES: u64 = 64 << 20;

/// The GPU material accumulator before conversion to the viewport's packed maps.
pub(super) const WORDS: u64 = 33;

#[derive(Debug)]
pub(super) struct BelowPlan {
    pub(super) identity: Arc<()>,
    pub(super) cut: u32,
    pub(super) skip_fields: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Page {
    pub(super) band: [u32; 4],
    pub(super) field: [u32; 4],
    pub(super) padding: Option<u32>,
    pub(super) shift: u32,
    pub(super) cut: u32,
}

#[derive(Default)]
pub(super) struct BelowCache {
    owner: Option<(usize, Weak<()>)>,
    pages: VecDeque<(Page, wgpu::Buffer)>,
    bytes: u64,
    budget: u64,
    #[cfg(test)]
    pub(super) hits: usize,
}

impl BelowCache {
    pub(super) fn select(&mut self, ts: usize, identity: &Arc<()>, budget: u64) {
        let identity = Arc::downgrade(identity);
        if self.owner.as_ref().is_none_or(|(set, owner)| *set != ts || !owner.ptr_eq(&identity)) {
            *self = Self { owner: Some((ts, identity)), ..Self::default() };
        }
        self.budget = budget.min(MAX_BYTES);
        self.trim(self.budget);
    }

    pub(super) fn bytes(&self, ts: usize) -> u64 {
        if self.owner.as_ref().is_some_and(|(set, _)| *set == ts) { self.bytes } else { 0 }
    }

    pub(super) fn total_bytes(&self) -> u64 {
        self.bytes
    }

    pub(super) fn release_if(&mut self, predicate: impl FnOnce(usize) -> bool) {
        if self.owner.as_ref().is_some_and(|(set, identity)| identity.strong_count() == 0 || predicate(*set)) {
            *self = Self::default();
        }
    }

    fn trim(&mut self, limit: u64) {
        while self.bytes > limit {
            let Some((_, buffer)) = self.pages.pop_front() else { break };
            self.bytes -= buffer.size();
        }
    }

    pub(super) fn get(&mut self, page: Page) -> Option<wgpu::Buffer> {
        let index = self.pages.iter().position(|(key, _)| *key == page)?;
        let entry = self.pages.remove(index)?;
        let buffer = entry.1.clone();
        self.pages.push_back(entry);
        Some(buffer)
    }

    pub(super) fn allocate(&mut self, device: &wgpu::Device, page: Page, size: u64) -> Option<wgpu::Buffer> {
        if size > self.budget {
            return None;
        }
        self.trim(self.budget - size);
        let buffer = crate::gpu_trace::scoped(device, "GPU material below the paint layer", || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tc_material_below"),
                size,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        })
        .ok()?;
        self.bytes += size;
        self.pages.push_back((page, buffer.clone()));
        Some(buffer)
    }
}
