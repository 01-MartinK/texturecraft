use super::{pipeline_features::PipelineFeatures, pipeline_variants::PipelineVariants};
use std::collections::BTreeMap;
use std::sync::Mutex;

#[derive(Default)]
pub(crate) struct DeviceVariants(Mutex<BTreeMap<PipelineFeatures, PipelineVariants>>);

impl DeviceVariants {
    pub(super) fn try_lock(&self) -> Option<std::sync::MutexGuard<'_, BTreeMap<PipelineFeatures, PipelineVariants>>> {
        match self.0.try_lock() {
            Ok(guard) => Some(guard),
            Err(std::sync::TryLockError::WouldBlock) => None,
            Err(std::sync::TryLockError::Poisoned(error)) => Some(error.into_inner()),
        }
    }

    pub(super) fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<PipelineFeatures, PipelineVariants>> {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}
