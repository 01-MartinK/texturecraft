use super::*;

#[derive(Clone, Default)]
pub(super) struct CameraPriority {
    pub(super) ready: Option<(CameraKey, Pages)>,
    pub(super) running: Option<(CameraKey, Arc<OnceLock<Pages>>)>,
}
