/// A visible operation can move its already queued pipeline ahead of project warmup.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Priority {
    Interactive,
    Background,
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::Priority;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex, PoisonError, Weak};

    type Work = Box<dyn FnOnce() + Send>;

    struct Pending {
        interactive: VecDeque<(u64, Work)>,
        background: VecDeque<(u64, Work)>,
        next_id: u64,
        /// The interactive lane's worker is running
        interactive_worker: bool,
        /// Background workers running, at most `background_workers`
        background_running: usize,
        background_workers: usize,
    }

    /// One interactive lane per device for the viewport and the brush, and a pool for background
    /// and preview compiles. A running background job never holds up interactive work. Driver work
    /// and disk I/O run outside the queue lock.
    pub(crate) struct CompileQueue(Mutex<Pending>);

    impl Default for CompileQueue {
        /// Background compiles may use half the cores, leaving the rest to the UI and the painting work
        fn default() -> Self {
            let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
            Self::with_background_workers((cores / 2).max(1))
        }
    }

    /// Handle to an existing request. The worker and an immediate caller may each claim it only once.
    #[derive(Default)]
    pub(crate) struct Ticket {
        queue: Weak<CompileQueue>,
        id: u64,
        interactive: bool,
    }

    impl Ticket {
        pub(crate) fn promote(&mut self) {
            if self.interactive {
                return;
            }
            self.interactive = true;
            let Some(queue) = self.queue.upgrade() else { return };
            let mut pending = queue.0.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(position) = pending.background.iter().position(|(key, _)| *key == self.id) {
                // Without an interactive worker the job keeps its place in the background pool
                if queue.start_worker(&mut pending, Priority::Interactive).is_err() {
                    self.interactive = false;
                    return;
                }
                if let Some(job) = pending.background.remove(position) {
                    pending.interactive.push_back(job);
                }
            }
        }

        /// Run the job here if no worker has started it yet: an immediate brush action or a
        /// synchronous compile does its own cold compile, as it would without warmup. If a worker
        /// already started this job, the caller receives its result normally.
        pub(crate) fn run_now(&mut self) {
            let Some(queue) = self.queue.upgrade() else { return };
            let job = {
                let mut pending = queue.0.lock().unwrap_or_else(PoisonError::into_inner);
                let jobs = if self.interactive { &mut pending.interactive } else { &mut pending.background };
                jobs.iter().position(|(key, _)| *key == self.id).and_then(|pos| jobs.remove(pos))
            };
            self.queue = Weak::new();
            if let Some((_, job)) = job {
                job();
            }
        }
    }

    impl CompileQueue {
        pub(crate) fn with_background_workers(workers: usize) -> Self {
            Self(Mutex::new(Pending {
                interactive: VecDeque::new(),
                background: VecDeque::new(),
                next_id: 0,
                interactive_worker: false,
                background_running: 0,
                background_workers: workers.max(1),
            }))
        }

        pub(crate) fn submit(self: &Arc<Self>, priority: Priority, job: impl FnOnce() + Send + 'static) -> std::io::Result<Ticket> {
            let mut pending = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            self.start_worker(&mut pending, priority)?;
            let id = pending.next_id;
            pending.next_id = id.wrapping_add(1);
            let jobs = match priority {
                Priority::Interactive => &mut pending.interactive,
                Priority::Background => &mut pending.background,
            };
            jobs.push_back((id, Box::new(job)));
            Ok(Ticket { queue: Arc::downgrade(self), id, interactive: priority == Priority::Interactive })
        }

        /// Make sure a worker will take the next job of `lane`
        fn start_worker(self: &Arc<Self>, pending: &mut Pending, lane: Priority) -> std::io::Result<()> {
            let needed = match lane {
                Priority::Interactive => !pending.interactive_worker,
                Priority::Background => pending.background_running < pending.background_workers,
            };
            if !needed {
                return Ok(());
            }

            let name = match lane {
                Priority::Interactive => "gpu-pipeline-compiler",
                Priority::Background => "gpu-pipeline-background",
            };
            let queue = self.clone();
            std::thread::Builder::new().name(name.into()).spawn(move || queue.run(lane))?;
            match lane {
                Priority::Interactive => pending.interactive_worker = true,
                Priority::Background => pending.background_running += 1,
            }
            Ok(())
        }

        fn run(&self, lane: Priority) {
            loop {
                let job = {
                    let mut pending = self.0.lock().unwrap_or_else(PoisonError::into_inner);
                    let next = match lane {
                        Priority::Interactive => pending.interactive.pop_front(),
                        Priority::Background => pending.background.pop_front(),
                    };
                    let Some((_, job)) = next else {
                        match lane {
                            Priority::Interactive => pending.interactive_worker = false,
                            Priority::Background => pending.background_running -= 1,
                        }
                        return;
                    };
                    job
                };
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)).is_err() {
                    log::error!("A GPU pipeline worker stopped before publishing its result");
                }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::sync::mpsc;

        #[test]
        fn interactive_work_runs_beside_a_busy_background_pool_and_compiles_only_once() {
            let queue = Arc::new(CompileQueue::with_background_workers(1));
            let block = |priority| {
                let (unblock, blocked) = mpsc::channel::<()>();
                let (started, running) = mpsc::channel();
                queue
                    .submit(priority, move || {
                        started.send(()).unwrap();
                        let _ = blocked.recv();
                    })
                    .unwrap();
                running.recv().unwrap();
                unblock
            };
            let background = block(Priority::Background);
            let interactive = block(Priority::Interactive);

            let (send, results) = mpsc::channel();
            let enqueue = |priority, name| {
                let send = send.clone();
                queue.submit(priority, move || send.send(name).unwrap()).unwrap()
            };
            enqueue(Priority::Background, "other set");
            let mut selected = enqueue(Priority::Background, "selected set");
            enqueue(Priority::Interactive, "viewport");
            selected.promote();
            selected.promote();
            let mut brush = enqueue(Priority::Background, "brush");
            brush.promote();
            brush.run_now();
            assert_eq!(results.try_recv().unwrap(), "brush");

            // The background pool stays busy while the interactive lane finishes its work
            drop(interactive);
            assert_eq!([results.recv().unwrap(), results.recv().unwrap()], ["viewport", "selected set"]);
            drop(send);
            drop(background);
            assert_eq!(results.into_iter().collect::<Vec<_>>(), ["other set"]);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use native::{CompileQueue, Ticket};
