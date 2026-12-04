use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use texturecraft_render::gpu_composite::CompositeProgram;

/// A queued texture-set composite and its feedback to the UI planner.
pub(super) struct CompositeSubmission {
    pub(super) ts: usize,
    pub(super) program: CompositeProgram,
    pub(super) failed: Arc<AtomicBool>,
    pub(super) pending: Arc<AtomicBool>,
    pub(super) underlay_drawn: Option<Arc<AtomicBool>>,
    /// Set when the renderer accepted the composite (not refused, pending or failed on the device)
    pub(super) written: AtomicBool,
}

impl CompositeSubmission {
    /// Whether the renderer accepted this composite, so its display kinds were written
    pub(super) fn written(&self) -> bool {
        self.written.load(Ordering::Acquire)
    }
}
