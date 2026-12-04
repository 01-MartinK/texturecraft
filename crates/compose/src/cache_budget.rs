//! Settings › Preview options › Local cache budget: the memory TextureCraft's rebuildable caches hold
//!
//! Every rebuildable cache (whole-map fields, curvature sizes, micro details and anchor heights,
//! the layers below an edited one per texture set, projector depth views, painted path tiles and
//! layer thumbnails) counts its entries in one [`CacheLedger`]. The caches have no size of their
//! own: on Auto they keep entries while the system has memory to spare, and when memory gets tight
//! the ledger evicts the least recently used entries across all caches. Memory is tight when the
//! caches hold more than Max RAM for file work's share of the system's memory, or more than the
//! system still has available. A cap set in Local cache budget (in MB) also evicts at the cap.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError, Weak};

/// The system's memory, in bytes (0 when the system does not say)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Memory {
    pub total: u64,
    pub available: u64,
}

/// Reads the system's memory when the ledger checks for pressure
pub type MemoryProbe = Box<dyn Fn() -> Memory + Send + Sync>;

/// A cache whose entries the ledger can evict
pub trait Evict: Send + Sync {
    /// Drop the entry holding the ticket numbered `entry`, if it is still there
    fn evict(&self, entry: u64);

    /// Whether eviction only marks the entry and the owner frees it at its next use: nothing
    /// reads such an entry while the ledger evicts it, so it can go even when it is the only one
    fn deferred(&self) -> bool {
        false
    }
}

/// A cache entry that carries its ledger ticket
pub trait Ticketed {
    fn ticket(&self) -> &CacheTicket;
}

/// A cache kept as one list of ticketed entries: eviction drops the entry with the ticket
impl<E: Ticketed + Send> Evict for Mutex<Vec<E>> {
    fn evict(&self, entry: u64) {
        let evicted: Vec<E> = {
            let mut entries = self.lock().unwrap_or_else(PoisonError::into_inner);
            let (evicted, kept) = std::mem::take(&mut *entries).into_iter().partition(|cached| cached.ticket().id == entry);
            *entries = kept;
            evicted
        };

        // Dropped outside the lock: dropping an entry releases its ticket
        drop(evicted);
    }
}

/// One cache entry counted in a [`CacheLedger`]: using it marks it recently used, dropping it
/// takes its bytes off the count
pub struct CacheTicket {
    id: u64,
    ledger: Arc<CacheLedger>,
}

impl CacheTicket {
    /// Mark the entry as the most recently used of all caches
    pub fn touch(&self) {
        self.ledger.touch(self.id);
    }
}

impl Drop for CacheTicket {
    fn drop(&mut self) {
        self.ledger.release(self.id);
    }
}

impl std::fmt::Debug for CacheTicket {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("CacheTicket").field("id", &self.id).finish()
    }
}

/// An entry the ledger counts: its bytes and the cache holding it
struct Slot {
    id: u64,
    bytes: usize,
    owner: Weak<dyn Evict>,
    deferred: bool,
}

#[derive(Default)]
struct LedgerState {
    held: usize,
    next_id: u64,
    clock: u64,
    /// Entries by when they were last used, oldest first
    by_age: BTreeMap<u64, Slot>,
    /// When each entry was last used, by ticket
    ages: HashMap<u64, u64>,
    /// Evicted entries whose owner has not freed them yet, by ticket: their bytes stay in `held`
    pending: HashMap<u64, usize>,
    pending_bytes: usize,
    /// Local cache budget (in MB) in bytes; None is Auto
    cap: Option<usize>,
    /// Max RAM for file work, percent of the system's memory
    ram_percent: u8,
}

impl LedgerState {
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }
}

/// The bytes all rebuildable caches hold, and their entries from least to most recently used
pub struct CacheLedger {
    state: Mutex<LedgerState>,
    memory: MemoryProbe,
}

impl std::fmt::Debug for CacheLedger {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("CacheLedger").field("held", &self.held_bytes()).finish()
    }
}

impl CacheLedger {
    /// A ledger on Auto reading the system's memory through `memory`, with Max RAM for file work's default share
    pub fn new(memory: MemoryProbe) -> Arc<CacheLedger> {
        let state = LedgerState { ram_percent: DEFAULT_RAM_PERCENT, ..LedgerState::default() };
        Arc::new(CacheLedger { state: Mutex::new(state), memory })
    }

    /// Evict at `cap_mib` MiB as well as under memory pressure (None: Auto), and
    /// count more than `ram_percent` percent of the system's memory as pressure; 0 MiB is Auto too.
    /// Returns whether they changed.
    pub fn set_limits(&self, cap_mib: Option<u32>, ram_percent: u8) -> bool {
        let mut state = self.lock();
        let cap = cap_mib.filter(|&mib| mib > 0).map(|mib| (mib as usize).saturating_mul(BYTES_PER_MIB));
        let ram_percent = ram_percent.clamp(1, 100);
        let changed = (cap, ram_percent) != (state.cap, state.ram_percent);
        state.cap = cap;
        state.ram_percent = ram_percent;
        changed
    }

    /// Evict at `cap` bytes as well as under memory pressure (None: Auto)
    #[cfg(test)]
    pub(crate) fn set_cap_bytes(&self, cap: Option<usize>) {
        self.lock().cap = cap;
    }

    /// The bytes the caches hold together
    pub fn held_bytes(&self) -> usize {
        self.lock().held
    }

    /// Count a new entry of `bytes` held by `owner` as the most recently used, then evict the
    /// least recently used entries of every cache while memory is tight. Call it with the
    /// owner's lock released: eviction locks the caches it evicts from.
    pub fn admit(self: &Arc<Self>, owner: Weak<dyn Evict>, bytes: usize) -> CacheTicket {
        let ticket = self.register(owner, bytes);
        self.trim();

        ticket
    }

    /// Count a new entry of `bytes` held by `owner` as the most recently used without evicting:
    /// call it while holding the owner's lock and push the entry before the lock goes, then
    /// [`CacheLedger::trim`] with the lock released, so no eviction can miss the entry
    pub fn register(self: &Arc<Self>, owner: Weak<dyn Evict>, bytes: usize) -> CacheTicket {
        let deferred = owner.upgrade().is_some_and(|owner| owner.deferred());
        let id = {
            let mut state = self.lock();
            let id = state.next_id;
            state.next_id += 1;
            let age = state.tick();
            state.by_age.insert(age, Slot { id, bytes, owner, deferred });
            state.ages.insert(id, age);
            state.held = state.held.saturating_add(bytes);
            id
        };

        CacheTicket { id, ledger: self.clone() }
    }

    /// Evict least recently used entries across all caches while the caches hold more than the
    /// cap or memory is tight. The most recently used entry stays unless its owner frees it at
    /// its next use ([`Evict::deferred`]): otherwise the evaluation in progress reads it.
    /// Evicted bytes count until their entry is freed, so no cache is offered them meanwhile.
    pub fn trim(&self) {
        let victims = {
            let mut state = self.lock();
            if state.by_age.first_key_value().is_none_or(|(_, slot)| state.by_age.len() == 1 && !slot.deferred) {
                return;
            }

            let memory = (self.memory)();
            let share = usize::try_from(memory.total.saturating_mul(u64::from(state.ram_percent)) / 100).unwrap_or(usize::MAX);
            let available = usize::try_from(memory.available).unwrap_or(usize::MAX);
            let mut victims = Vec::new();
            loop {
                // Bytes on their way out go back to what the system has available
                let live = state.held.saturating_sub(state.pending_bytes);
                let over_cap = state.cap.is_some_and(|cap| live > cap);
                let over_share = memory.total != 0 && live > share;
                let over_available = memory.total != 0 && live > available.saturating_add(state.pending_bytes);
                if !(over_cap || over_share || over_available) {
                    break;
                }

                let lone = state.by_age.len() == 1;
                let Some(entry) = state.by_age.first_entry() else { break };
                if lone && !entry.get().deferred {
                    break;
                }
                let slot = entry.remove();
                state.ages.remove(&slot.id);
                state.pending.insert(slot.id, slot.bytes);
                state.pending_bytes = state.pending_bytes.saturating_add(slot.bytes);
                victims.push(slot);
            }
            victims
        };

        // Evict with the ledger unlocked: dropping an entry releases its ticket
        for slot in victims {
            if let Some(owner) = slot.owner.upgrade() {
                owner.evict(slot.id);
            }
        }
    }

    /// The bytes the caches can still take before memory gets tight (`usize::MAX` when nothing says)
    pub fn headroom(&self) -> usize {
        let (held, pending, cap, ram_percent) = {
            let state = self.lock();
            (state.held, state.pending_bytes, state.cap, state.ram_percent)
        };
        self.room(held, pending, 0, cap, ram_percent)
    }

    /// When `entry` was last used (None, or an entry the ledger no longer has: now), for
    /// [`Self::headroom_beside`]
    pub fn age(&self, entry: Option<u64>) -> u64 {
        let state = self.lock();
        entry.and_then(|id| state.ages.get(&id).copied()).unwrap_or(state.clock.saturating_add(1))
    }

    /// [`Self::headroom`] for a cache last used at `age` ([`Self::age`]), counting the entries
    /// used less recently than that as room too: its growth evicts them first, so a cache in use
    /// is not kept small by caches nothing has read since, while caches read since keep theirs
    pub fn headroom_beside(&self, age: u64) -> usize {
        let (held, pending, reclaimable, cap, ram_percent) = {
            let state = self.lock();
            let reclaimable = state.by_age.range(..age).fold(0usize, |sum, (_, slot)| sum.saturating_add(slot.bytes));
            (state.held, state.pending_bytes, reclaimable, state.cap, state.ram_percent)
        };
        self.room(held, pending, reclaimable, cap, ram_percent)
    }

    /// The room left with `held` bytes counted, `pending` of them evicted but not yet freed and
    /// `reclaimable` more of them evictable
    fn room(&self, held: usize, pending: usize, reclaimable: usize, cap: Option<usize>, ram_percent: u8) -> usize {
        let kept = held.saturating_sub(reclaimable);
        let mut room = cap.map_or(usize::MAX, |cap| cap.saturating_sub(kept));
        let memory = (self.memory)();
        if memory.total != 0 {
            let share = usize::try_from(memory.total.saturating_mul(u64::from(ram_percent)) / 100).unwrap_or(usize::MAX);
            let available = usize::try_from(memory.available).unwrap_or(usize::MAX);
            // Taking x leaves the system x less, and memory is tight once the caches hold more than it has left
            // Evicted bytes not yet freed come back to what is available, as in trim; evictable ones would too
            let free = available.saturating_add(pending).saturating_add(reclaimable);
            room = room.min(share.saturating_sub(kept)).min(free.saturating_sub(kept) / 2);
        }

        room
    }

    /// Change the bytes of entry `id` and mark it the most recently used, then evict while memory is tight
    fn resize(&self, id: u64, bytes: usize) {
        {
            let mut state = self.lock();
            let Some(age) = state.ages.get(&id).copied() else { return };
            let Some(mut slot) = state.by_age.remove(&age) else { return };
            state.held = state.held.saturating_sub(slot.bytes).saturating_add(bytes);
            slot.bytes = bytes;
            let newest = state.tick();
            state.by_age.insert(newest, slot);
            state.ages.insert(id, newest);
        }
        self.trim();
    }

    fn touch(&self, id: u64) {
        let mut state = self.lock();
        let Some(age) = state.ages.get(&id).copied() else { return };
        let Some(slot) = state.by_age.remove(&age) else { return };
        let newest = state.tick();
        state.by_age.insert(newest, slot);
        state.ages.insert(id, newest);
    }

    fn release(&self, id: u64) {
        let mut state = self.lock();
        if let Some(age) = state.ages.remove(&id) {
            if let Some(slot) = state.by_age.remove(&age) {
                state.held = state.held.saturating_sub(slot.bytes);
            }
        } else if let Some(bytes) = state.pending.remove(&id) {
            state.held = state.held.saturating_sub(bytes);
            state.pending_bytes = state.pending_bytes.saturating_sub(bytes);
        }
    }

    fn lock(&self) -> MutexGuard<'_, LedgerState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Max RAM for file work's default share, until the settings apply theirs
const DEFAULT_RAM_PERCENT: u8 = 50;

const BYTES_PER_MIB: usize = 1 << 20;

#[path = "cache_budget/ledger_share.rs"]
mod ledger_share;

pub use ledger_share::{EvictFlag, LedgerShare};

/// The ledger of the app's caches, reading the system's memory
static LEDGER: LazyLock<Arc<CacheLedger>> = LazyLock::new(|| CacheLedger::new(Box::new(system_memory)));

/// The ledger every cache of the app counts its entries in
pub fn ledger() -> &'static Arc<CacheLedger> {
    &LEDGER
}

/// Apply the settings: Local cache budget (in MB) as a cap (None: Auto) and Max RAM for file work's share
pub fn set_cache_limits(cap_mib: Option<u32>, ram_percent: u8) {
    if LEDGER.set_limits(cap_mib, ram_percent) {
        LEDGER.trim();
    }
}

/// Count a new cache entry of `bytes` held by `owner` in the app's ledger without evicting ([`CacheLedger::register`])
pub fn register(owner: Weak<dyn Evict>, bytes: usize) -> CacheTicket {
    LEDGER.register(owner, bytes)
}

/// Evict the least recently used entries of the app's caches while memory is tight
pub fn trim() {
    LEDGER.trim();
}

/// The bytes the app's caches can still take before memory gets tight
pub fn headroom() -> usize {
    LEDGER.headroom()
}

/// How long a reading of the system's memory stands: caches check it per tile, and a reading
/// costs several file reads
#[cfg(not(target_arch = "wasm32"))]
const MEMORY_READING_LIFETIME: std::time::Duration = std::time::Duration::from_millis(100);

/// The system's memory and what it can still give out, within the process's memory limit
#[cfg(not(target_arch = "wasm32"))]
fn system_memory() -> Memory {
    static READING: Mutex<Option<(std::time::Instant, Memory)>> = Mutex::new(None);
    let mut reading = READING.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((taken, memory)) = *reading
        && taken.elapsed() < MEMORY_READING_LIFETIME
    {
        return memory;
    }

    let memory = read_system_memory();
    *reading = Some((std::time::Instant::now(), memory));
    memory
}

#[cfg(not(target_arch = "wasm32"))]
fn read_system_memory() -> Memory {
    let Ok(mut system) = sysinfo::System::new() else { return Memory { total: 0, available: 0 } };
    system.refresh_memory();
    let (mut total, mut available) = (system.total_memory(), system.available_memory());
    if let Some(limits) = system.cgroup_limits() {
        total = total.min(limits.total_memory);
        available = available.min(limits.free_memory);
    }

    Memory { total, available }
}

/// Bytes of one WebAssembly memory page
#[cfg(target_arch = "wasm32")]
const WASM_PAGE_BYTES: u64 = 64 * 1024;

/// A wasm32 module addresses at most 4 GiB; what it has not grown into yet is what it can still take
#[cfg(target_arch = "wasm32")]
fn system_memory() -> Memory {
    let total = 1u64 << 32;
    let grown = core::arch::wasm32::memory_size::<0>() as u64 * WASM_PAGE_BYTES;
    Memory { total, available: total.saturating_sub(grown) }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    const GIB: u64 = 1 << 30;

    /// An entry of a declared size in a cache list
    struct Entry(CacheTicket);

    impl Ticketed for Entry {
        fn ticket(&self) -> &CacheTicket {
            &self.0
        }
    }

    type Cache = Arc<Mutex<Vec<Entry>>>;

    fn add(ledger: &Arc<CacheLedger>, cache: &Cache, bytes: u64) {
        let owner: Weak<dyn Evict> = Arc::downgrade(cache) as Weak<dyn Evict>;
        let ticket = ledger.admit(owner, bytes as usize);
        cache.lock().unwrap().push(Entry(ticket));
    }

    /// A ledger whose system reports `total` bytes and the available bytes `available` holds
    fn ledger_with(total: u64, available: &Arc<AtomicU64>) -> Arc<CacheLedger> {
        let available = available.clone();
        CacheLedger::new(Box::new(move || Memory { total, available: available.load(Ordering::Relaxed) }))
    }

    #[test]
    fn a_cache_may_grow_into_the_room_of_entries_used_less_recently_than_it() {
        let available = Arc::new(AtomicU64::new(48 * GIB));
        let ledger = ledger_with(64 * GIB, &available);
        ledger.set_cap_bytes(Some(4 * GIB as usize));
        let (cold, hot): (Cache, Cache) = (Arc::default(), Arc::default());
        add(&ledger, &cold, 3 * GIB);
        add(&ledger, &hot, GIB);
        let hot_id = hot.lock().unwrap()[0].0.id;

        assert_eq!(ledger.headroom(), 0, "the cap is full");
        assert_eq!(ledger.headroom_beside(ledger.age(None)) as u64, 4 * GIB, "a new cache counts every entry as room");
        assert_eq!(ledger.headroom_beside(ledger.age(Some(hot_id))) as u64, 3 * GIB, "the hot cache counts the cold entry, not itself");
        let cold_id = cold.lock().unwrap()[0].0.id;
        assert_eq!(ledger.headroom_beside(ledger.age(Some(cold_id))), 0, "the cold cache counts no entry used since");
    }

    #[test]
    fn auto_keeps_every_entry_while_memory_is_free() {
        let available = Arc::new(AtomicU64::new(48 * GIB));
        let ledger = ledger_with(64 * GIB, &available);
        let cache: Cache = Arc::default();

        (0..8).for_each(|_| add(&ledger, &cache, 2 * GIB));

        assert_eq!(cache.lock().unwrap().len(), 8, "Auto has no size of its own");
        assert_eq!(ledger.held_bytes() as u64, 16 * GIB);
    }

    #[test]
    fn memory_pressure_evicts_the_least_recently_used_entries_of_every_cache() {
        let available = Arc::new(AtomicU64::new(48 * GIB));
        let ledger = ledger_with(64 * GIB, &available);
        let (fields, thumbnails): (Cache, Cache) = (Arc::default(), Arc::default());
        add(&ledger, &fields, GIB);
        add(&ledger, &thumbnails, GIB);
        add(&ledger, &fields, GIB);
        fields.lock().unwrap()[0].0.touch();

        // Other programs leave 1.5 GiB: evicting gives memory back until the caches fit beside it
        available.store(GIB + GIB / 2, Ordering::Relaxed);
        add(&ledger, &fields, GIB);

        assert!(thumbnails.lock().unwrap().is_empty(), "the least recently used entry was another cache's");
        assert_eq!(fields.lock().unwrap().len(), 2, "the touched field and the newest stay");
        assert_eq!(ledger.held_bytes() as u64, 2 * GIB);
    }

    #[test]
    fn more_than_the_ram_share_of_the_system_is_pressure() {
        let available = Arc::new(AtomicU64::new(60 * GIB));
        let ledger = ledger_with(64 * GIB, &available);
        ledger.set_limits(None, 25);
        let cache: Cache = Arc::default();

        (0..20).for_each(|_| add(&ledger, &cache, GIB));

        assert_eq!(ledger.held_bytes() as u64, 16 * GIB, "a quarter of 64 GiB");
    }

    #[test]
    fn a_set_cap_evicts_at_the_cap_across_caches() {
        let available = Arc::new(AtomicU64::new(48 * GIB));
        let ledger = ledger_with(64 * GIB, &available);
        ledger.set_limits(Some(3 * 1024), 50);
        let (first, second): (Cache, Cache) = (Arc::default(), Arc::default());

        (0..4).for_each(|_| {
            add(&ledger, &first, GIB);
            add(&ledger, &second, GIB);
        });

        assert_eq!(ledger.held_bytes() as u64, 3 * GIB);
        assert_eq!(first.lock().unwrap().len() + second.lock().unwrap().len(), 3);
        let second_bytes = second.lock().unwrap().len() as u64 * GIB;
        drop(first);
        assert_eq!(ledger.held_bytes() as u64, second_bytes, "a dropped cache takes its bytes off");
    }

    #[test]
    fn headroom_leaves_the_system_at_least_as_much_free_as_the_caches_hold() {
        let available = Arc::new(AtomicU64::new(10 * GIB));
        let ledger = ledger_with(64 * GIB, &available);
        let cache: Cache = Arc::default();
        add(&ledger, &cache, 2 * GIB);

        let room = ledger.headroom() as u64;
        available.fetch_sub(room, Ordering::Relaxed);
        add(&ledger, &cache, room);

        assert_eq!(room, 4 * GIB, "(10 GiB free - 2 GiB held) / 2");
        assert_eq!(cache.lock().unwrap().len(), 2, "taking the headroom evicts nothing");
    }

    #[test]
    fn a_lone_cache_its_owner_empties_goes_over_the_cap_and_counts_until_freed() {
        let ledger = CacheLedger::new(Box::new(|| Memory { total: 0, available: 0 }));
        ledger.set_limits(Some(1), 50);
        let list: Cache = Arc::default();
        add(&ledger, &list, 2 << 20);
        assert_eq!(list.lock().unwrap().len(), 1, "a lone list entry stays: the evaluation in progress reads it");
        drop(list);

        let mut share = LedgerShare::in_ledger(ledger.clone());
        share.set_bytes(2 << 20);

        assert!(share.evicted(), "one cache of many tiles over the cap is evicted too");
        assert_eq!((ledger.held_bytes(), ledger.headroom()), (2 << 20, 0), "its bytes count until the owner frees them");
        drop(share);
        assert_eq!(ledger.held_bytes(), 0);
    }
}
