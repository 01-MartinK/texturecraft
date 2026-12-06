use super::NeighbourhoodGpu;
use std::sync::mpsc;

#[derive(Default)]
pub(super) enum FilterCompileState {
    #[default]
    Empty,
    Compiling(mpsc::Receiver<Result<NeighbourhoodGpu, String>>),
    Ready(NeighbourhoodGpu),
    Failed(String),
}
