//! Settings › Resources › Cores kept for the UI, for all file work: export, import and bakes run
//! on a pool that leaves those cores free, like project saves do

use std::sync::{Arc, Mutex, PoisonError};

/// The file-work pool, rebuilt when the setting changes
static POOL: FileWorkPool = FileWorkPool::new("texturecraft-file-work");

/// A thread pool of [`file_work_threads`] threads that follows Cores kept for the UI: it is built
/// again when the setting changes, so applied settings take effect at the next job
pub struct FileWorkPool {
    name: &'static str,
    built: Mutex<Option<(usize, Arc<rayon::ThreadPool>)>>,
}

impl FileWorkPool {
    /// A pool whose threads are named `name-<index>`, built at its first use
    pub const fn new(name: &'static str) -> FileWorkPool {
        FileWorkPool { name, built: Mutex::new(None) }
    }

    /// The pool at today's [`file_work_threads`]; None where no pool can start
    pub fn get(&self) -> Option<Arc<rayon::ThreadPool>> {
        self.sized(file_work_threads())
    }

    fn sized(&self, threads: usize) -> Option<Arc<rayon::ThreadPool>> {
        let mut slot = self.built.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((built_threads, pool)) = slot.as_ref()
            && *built_threads == threads
        {
            return Some(pool.clone());
        }

        let name = self.name;
        let built = rayon::ThreadPoolBuilder::new().num_threads(threads).thread_name(move |index| format!("{name}-{index}")).build();
        let pool = Arc::new(built.ok()?);
        *slot = Some((threads, pool.clone()));
        Some(pool)
    }
}

/// Worker threads file work and background previews may use: the shared pool's threads less the
/// cores kept for the UI, at least one
pub fn file_work_threads() -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    let reserved_cores = crate::project_file::reserved_cores();
    // The browser works on one thread and has no UI cores to keep
    #[cfg(target_arch = "wasm32")]
    let reserved_cores = 0;

    threads_left(rayon::current_num_threads(), reserved_cores)
}

fn threads_left(pool_threads: usize, reserved_cores: usize) -> usize {
    pool_threads.saturating_sub(reserved_cores).max(1)
}

/// Run `work` on the file-work pool; with no cores kept, or where no pool can start, on the caller's
pub fn run_file_work<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    let threads = file_work_threads();
    if threads >= rayon::current_num_threads() {
        return work();
    }

    match pool(threads) {
        Some(pool) => pool.install(work),
        None => work(),
    }
}

fn pool(threads: usize) -> Option<Arc<rayon::ThreadPool>> {
    POOL.sized(threads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kept_cores_leave_at_least_one_worker() {
        assert_eq!(threads_left(16, 1), 15);
        assert_eq!(threads_left(4, 8), 1);
    }

    #[test]
    fn work_runs_on_fewer_threads_than_the_shared_pool_when_cores_are_kept() {
        let shared = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();

        let threads = shared.install(|| pool(threads_left(rayon::current_num_threads(), 1)).unwrap().install(rayon::current_num_threads));

        assert_eq!(threads, 3);
    }

    #[test]
    fn a_pool_follows_a_changed_thread_count() {
        let pool = FileWorkPool::new("test-pool");

        let first = pool.sized(2).unwrap().current_num_threads();
        let changed = pool.sized(3).unwrap().current_num_threads();

        assert_eq!((first, changed), (2, 3), "applied settings take effect at the next job");
    }
}
