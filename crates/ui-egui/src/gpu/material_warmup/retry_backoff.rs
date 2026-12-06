use super::*;

#[derive(Default)]
pub(super) struct RetryBackoff {
    pub(super) delay: Duration,
    pub(super) deadline: Option<Instant>,
}

impl RetryBackoff {
    const INITIAL_DELAY: Duration = Duration::from_millis(100);
    const MAX_DELAY: Duration = Duration::from_secs(2);

    pub(super) fn failed(&mut self, now: Instant) {
        // Allow other renderers time to release allocations before retrying
        self.delay = (self.delay * 2).clamp(Self::INITIAL_DELAY, Self::MAX_DELAY);
        self.deadline = Some(now + self.delay);
    }

    pub(super) fn remaining(&self, now: Instant) -> Duration {
        self.deadline.map_or(Duration::ZERO, |deadline| deadline.saturating_duration_since(now))
    }
}
