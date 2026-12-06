use super::pipeline_slot::PipelineSlot;

#[derive(Default)]
pub(super) struct PipelineVariants {
    pub(super) module: std::sync::Arc<std::sync::Mutex<Option<wgpu::ShaderModule>>>,
    pub(super) render: [Option<PipelineSlot>; 2],
    pub(super) prepare: [Option<PipelineSlot>; 2],
}
