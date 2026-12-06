use super::*;

pub(super) enum WarmProgram {
    Queued,
    Building(mpsc::Receiver<Option<Prepared>>),
    Prepared(Prepared),
    Unsupported,
}
