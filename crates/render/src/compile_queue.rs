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

    #[derive(Default)]
    struct Pending {
        interactive: VecDeque<(u64, Work)>,
        background: VecDeque<(u64, Work)>,
        next_id: u64,
        running: bool,
    }

    /// One compiler per device; driver work and disk I/O run outside the queue lock.
    #[derive(Default)]
    pub(crate) struct CompileQueue(Mutex<Pending>);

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
            if let Some(position) = pending.background.iter().position(|(key, _)| *key == self.id)
                && let Some(job) = pending.background.remove(position)
            {
                pending.interactive.push_back(job);
            }
        }

        /// An immediate brush action may perform its own cold compile, as it would without warmup.
        /// If the worker already started this job, the caller can receive its result normally.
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
        pub(crate) fn submit(self: &Arc<Self>, priority: Priority, job: impl FnOnce() + Send + 'static) -> std::io::Result<Ticket> {
            let mut pending = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            if !pending.running {
                let queue = self.clone();
                std::thread::Builder::new().name("gpu-pipeline-compiler".into()).spawn(move || queue.run())?;
                pending.running = true;
            }
            let id = pending.next_id;
            pending.next_id = id.wrapping_add(1);
            let jobs = match priority {
                Priority::Interactive => &mut pending.interactive,
                Priority::Background => &mut pending.background,
            };
            jobs.push_back((id, Box::new(job)));
            Ok(Ticket { queue: Arc::downgrade(self), id, interactive: priority == Priority::Interactive })
        }

        fn run(&self) {
            loop {
                let job = {
                    let mut pending = self.0.lock().unwrap_or_else(PoisonError::into_inner);
                    let Some((_, job)) = pending.interactive.pop_front().or_else(|| pending.background.pop_front()) else {
                        pending.running = false;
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
        fn a_requested_pipeline_overtakes_project_warmup_and_compiles_only_once() {
            let queue = Arc::new(CompileQueue::default());
            let (unblock, blocked) = mpsc::channel();
            let (started, running) = mpsc::channel();
            queue
                .submit(Priority::Background, move || {
                    started.send(()).unwrap();
                    blocked.recv().unwrap();
                })
                .unwrap();
            running.recv().unwrap();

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
            drop(send);
            unblock.send(()).unwrap();
            assert_eq!(results.into_iter().collect::<Vec<_>>(), ["viewport", "selected set", "other set"]);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use native::{CompileQueue, Ticket};
