//! One sampled properties histogram in flight. Obsolete results never reach the panel.
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use texturecraft_engine::{HistogramInput, HistogramRequest, OverviewSnapshot, PanelHistogram, Session};

#[cfg(test)]
pub(crate) const HISTOGRAM_BUCKETS: usize = 64;

struct Job {
    cancel: Arc<AtomicBool>,
    result: mpsc::Receiver<Result<Option<PanelHistogram>, String>>,
}

impl Drop for Job {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

#[derive(Default)]
pub(crate) struct Histograms {
    pub(crate) shown: bool,
    checked: Option<(u64, u64, u64, HistogramRequest)>,
    input: Option<HistogramInput>,
    next: Option<OverviewSnapshot>,
    job: Option<Job>,
    counts: Option<PanelHistogram>,
}

impl Histograms {
    pub(crate) fn hide(&mut self) {
        self.checked = None;
        self.input = None;
        self.next = None;
        self.counts = None;
        if let Some(job) = &self.job {
            job.cancel.store(true, Ordering::Release);
        }
        self.collect();
    }

    fn collect(&mut self) {
        let Some(job) = &self.job else { return };
        let result = match job.result.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => Err("Histogram worker stopped".into()),
        };
        if !job.cancel.load(Ordering::Acquire) {
            match result {
                Ok(counts) => self.counts = counts,
                Err(error) => {
                    crate::preview_device::report_error("effect histogram", &error);
                }
            }
        }
        self.job = None;
    }

    pub(crate) fn show(&mut self, session: &Session, ui: &mut egui::Ui, request: HistogramRequest) -> Option<&PanelHistogram> {
        let height = match request {
            HistogramRequest::Levels(..) => crate::levels_editor::EDITOR_HEIGHT,
            HistogramRequest::Compare(_) => crate::levels_editor::HISTOGRAM_HEIGHT,
        };
        let graph = egui::Rect::from_min_size(ui.next_widget_position(), egui::vec2(ui.available_width(), height));
        if !ui.is_rect_visible(graph) || !ui.is_enabled() {
            return None;
        }
        if cfg!(target_arch = "wasm32") {
            ui.weak(crate::i18n::tr("Live histogram unavailable without a background worker."));
            return None;
        }
        self.shown = true;
        let stamp = (session.project_id, session.mesh_id, session.revision, request);
        if self.checked != Some(stamp) {
            let same_target = self.checked.is_some_and(|(project, mesh, _, effect)| (project, mesh, effect) == (stamp.0, stamp.1, request));
            let snapshot = request.snapshot(session);
            if !same_target || snapshot.as_ref().map(|(key, _)| key) != self.input.as_ref() {
                if let Some(job) = &self.job {
                    job.cancel.store(true, Ordering::Release);
                }
                (self.input, self.next) = snapshot.unzip();
                self.counts = None;
            }
            self.checked = Some(stamp);
        }
        self.collect();
        if self.job.is_none()
            && !ui.input(|i| i.pointer.any_down())
            && let Some(snap) = self.next.take()
        {
            let device = crate::preview_device::current();
            let cancel = Arc::new(AtomicBool::new(false));
            let cancelled = cancel.clone();
            let (send, result) = mpsc::channel();
            let ctx = ui.ctx().clone();
            let spawn = std::thread::Builder::new().name("texturecraft-histogram".into()).spawn(move || {
                let counted = request.count(&snap, device.as_deref(), &cancelled);
                let _ = send.send(counted);
                ctx.request_repaint();
            });
            match spawn {
                Ok(_) => self.job = Some(Job { cancel, result }),
                Err(error) => {
                    crate::preview_device::show_error(error.to_string());
                }
            }
        }
        self.counts.as_ref()
    }
}
