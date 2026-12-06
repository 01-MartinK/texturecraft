use std::sync::{Arc, Weak};

use texturecraft_geom::UvGBuffer;

use crate::gpu_composite::CompositeProgram;

/// One GPU allocation retry, including the frames spent restoring its surface.
pub(super) struct PaintRetry {
    pub(super) error: String,
    pub(super) word_limit: Option<usize>,
    surface: Option<Weak<UvGBuffer>>,
}

impl PaintRetry {
    pub(super) fn after_oom<T>(result: &Result<Result<T, String>, String>, program: &CompositeProgram, largest_words: usize) -> Option<Self> {
        let error = match result {
            Err(error) | Ok(Err(error)) if crate::gpu_memory::is_out_of_memory(error) => error.clone(),
            _ => return None,
        };
        Some(Self { error, word_limit: (largest_words > 1).then_some(largest_words / 2), surface: program.surface_grid().map(Arc::downgrade) })
    }

    pub(super) fn matches(&self, program: &CompositeProgram) -> bool {
        self.surface.as_ref().map(Weak::as_ptr) == program.surface_grid().map(Arc::as_ptr)
    }
}
