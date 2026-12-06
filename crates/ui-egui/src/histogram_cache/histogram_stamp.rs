use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct HistogramStamp {
    pub(super) project: u64,
    pub(super) mesh: u64,
    pub(super) revision: u64,
    pub(super) request: HistogramRequest,
    pub(super) solo: Option<texturecraft_engine::Solo>,
}

impl HistogramStamp {
    pub(super) fn new(session: &Session, request: HistogramRequest) -> Self {
        Self { project: session.project_id, mesh: session.mesh_id, revision: session.revision, request, solo: session.solo }
    }
}
