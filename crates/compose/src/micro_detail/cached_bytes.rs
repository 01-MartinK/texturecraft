/// What a cached map holds, to keep the cache within its share of the cache budget
pub(super) trait CachedBytes {
    fn bytes(&self) -> usize;
}
