use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};

use super::{CacheTicket, Evict, LEDGER};

/// Sets itself when the ledger evicts the cache that owns it
#[derive(Debug, Default)]
pub struct EvictFlag(AtomicBool);

impl Evict for EvictFlag {
    fn evict(&self, _entry: u64) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// A copy holds no entry: only the original counts its bytes
impl Clone for LedgerShare {
    fn clone(&self) -> Self {
        LedgerShare::default()
    }
}

/// A cache counted as one ledger entry whose size changes, for a cache one owner changes through
/// `&mut` (the ledger cannot reach into it): when the ledger evicts the entry, the owner empties
/// the cache at its next use ([`LedgerShare::evicted`])
#[derive(Debug, Default)]
pub struct LedgerShare {
    entry: Option<(CacheTicket, Arc<EvictFlag>)>,
    bytes: usize,
}

impl LedgerShare {
    /// Whether the ledger evicted the cache since its bytes were last set
    pub fn evicted(&self) -> bool {
        self.entry.as_ref().is_some_and(|(_, flag)| flag.0.load(Ordering::Relaxed))
    }

    /// The bytes the cache counts in the ledger (0 once evicted)
    pub fn bytes(&self) -> usize {
        if self.evicted() { 0 } else { self.bytes }
    }

    /// Count the cache's `bytes` as its most recently used entry (0 leaves the ledger)
    pub fn set_bytes(&mut self, bytes: usize) {
        if bytes == self.bytes && !self.evicted() && (bytes == 0) == self.entry.is_none() {
            return;
        }

        self.bytes = bytes;
        if bytes == 0 {
            self.entry = None;
            return;
        }

        match &self.entry {
            Some((ticket, _)) if !self.evicted() => ticket.ledger.resize(ticket.id, bytes),
            _ => {
                let flag = Arc::new(EvictFlag::default());
                let owner: Weak<dyn Evict> = Arc::downgrade(&flag) as Weak<dyn Evict>;
                let ticket = LEDGER.admit(owner, bytes);
                self.entry = Some((ticket, flag));
            }
        }
    }

    /// Mark the cache as the most recently used
    pub fn touch(&self) {
        if let Some((ticket, _)) = &self.entry {
            ticket.touch();
        }
    }
}
