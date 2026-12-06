use super::*;

pub(in super::super) enum AfterPaintCommit {
    None,
    Scripted,
    UvAnchor(UvPaintPoint),
}
