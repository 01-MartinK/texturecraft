//! One sampled properties histogram in flight. Obsolete results never reach the panel.
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use texturecraft_engine::{HistogramInput, HistogramRequest, OverviewSnapshot, PanelHistogram, Session};

#[cfg(test)]
pub(crate) const HISTOGRAM_BUCKETS: usize = 64;

use crate::levels_display::LevelsDisplay;

#[derive(Clone, Copy, PartialEq, Eq)]
struct HistogramStamp {
    project: u64,
    mesh: u64,
    revision: u64,
    request: HistogramRequest,
    solo: Option<texturecraft_engine::Solo>,
}

impl HistogramStamp {
    fn new(session: &Session, request: HistogramRequest) -> Self {
        Self { project: session.project_id, mesh: session.mesh_id, revision: session.revision, request, solo: session.solo }
    }
}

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
    checked: Option<HistogramStamp>,
    auto: Option<(HistogramStamp, LevelsDisplay)>,
    visibility: Option<(HistogramStamp, bool)>,
    input: Option<HistogramInput>,
    next: Option<OverviewSnapshot>,
    job: Option<Job>,
    counts: Option<PanelHistogram>,
}

impl Histograms {
    pub(crate) fn hide(&mut self) {
        self.checked = None;
        self.auto = None;
        self.input = None;
        self.next = None;
        self.counts = None;
        if let Some(job) = &self.job {
            job.cancel.store(true, Ordering::Release);
        }
        self.collect();
    }

    pub(crate) fn request_auto(&mut self, session: &Session, request: HistogramRequest, display: LevelsDisplay) {
        if self.job.is_none() && self.next.is_none() && self.counts.is_none() {
            // An explicit retry may start a fresh snapshot after a failed count or worker launch
            self.checked = None;
        }
        self.auto = Some((HistogramStamp::new(session, request), display));
        self.shown = true;
    }

    pub(crate) fn can_request_auto(&mut self, session: &Session, request: HistogramRequest) -> bool {
        let stamp = HistogramStamp::new(session, request);
        if self.checked == Some(stamp) {
            return self.input.is_some();
        }
        if let Some((checked, visible)) = self.visibility
            && checked == stamp
        {
            return visible;
        }
        // A clipped chart needs only eligibility until Auto is clicked
        let visible = request.is_visible(session);
        self.visibility = Some((stamp, visible));
        visible
    }

    pub(crate) fn take_auto(&mut self, display: LevelsDisplay) -> bool {
        if self.auto.is_some_and(|(_, wanted)| wanted != display) {
            self.auto = None;
        }
        self.counts.is_some() && self.auto.take().is_some()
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
        let stamp = HistogramStamp::new(session, request);
        if self.auto.is_some_and(|(wanted, _)| wanted != stamp) {
            self.auto = None;
        }
        if !ui.is_enabled() {
            return None;
        }
        if !ui.is_rect_visible(graph) && self.auto.is_none() {
            // Auto stays usable below a clipped chart. Only an explicit click starts
            // new work in this case, and an edit cannot reuse stale counts.
            if self.checked == Some(stamp) && self.counts.is_some() {
                self.shown = true;
                return self.counts.as_ref();
            }
            return None;
        }
        self.shown = true;
        if self.checked != Some(stamp) {
            let same_target = self.checked.is_some_and(|old| HistogramStamp { revision: stamp.revision, ..old } == stamp);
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
            let count = move || {
                let counted = request.count(&snap, device.as_deref(), &cancelled);
                let _ = send.send(counted);
                ctx.request_repaint();
            };
            let spawn = schedule_count(count);
            match spawn {
                Ok(_) => self.job = Some(Job { cancel, result }),
                Err(error) => {
                    crate::preview_device::show_error(error);
                }
            }
        }
        self.counts.as_ref()
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn schedule_count(count: impl FnOnce() + Send + 'static) -> Result<(), String> {
    std::thread::Builder::new().name("texturecraft-histogram".into()).spawn(count).map(|_| ()).map_err(|error| error.to_string())
}

#[cfg(target_arch = "wasm32")]
fn schedule_count(count: impl FnOnce() + 'static) -> Result<(), String> {
    use wasm_bindgen::{JsCast, closure::Closure};
    // Single-threaded browsers sample the reduced overview between UI updates.
    let window = web_sys::window().ok_or("Histogram scheduling requires a browser window")?;
    let callback = Closure::once_into_js(count);
    let callback = callback.unchecked_ref();
    // A busy tab still needs to finish a requested Auto adjustment.
    const MAX_IDLE_DELAY_MS: u32 = 250;
    let options = web_sys::IdleRequestOptions::new();
    options.set_timeout(MAX_IDLE_DELAY_MS);
    window
        .request_idle_callback_with_options(callback, &options)
        .or_else(|_| window.set_timeout_with_callback_and_timeout_and_arguments_0(callback, 0).map(|_| 0))
        .map(|_| ())
        .map_err(|_| "Could not schedule the effect histogram".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use texturecraft_engine::{
        core::{Channel, LayerId},
        execute,
        geom::primitives,
    };

    #[test]
    fn auto_levels_can_request_and_reuse_counts_while_the_chart_is_scrolled_away() {
        let mut session = Session::new_project("Levels", primitives::plane(1.0, 1), "builtin:plane", None, 128).unwrap();
        execute(&mut session, "layer.add.fill", &json!({})).unwrap();
        execute(&mut session, "mask.add.black", &json!({})).unwrap();
        let levels = execute(&mut session, "effect.add.levels", &json!({"target":"mask"})).unwrap()["effect"].as_u64().unwrap();
        let request = HistogramRequest::Levels(LayerId(levels), Channel::BaseColor);
        let mut histograms = Histograms::default();
        let context = egui::Context::default();
        let clipped_frame = |histograms: &mut Histograms, session: &Session| {
            let mut ready = false;
            let mut output = context.run_ui(Default::default(), |ui| {
                ui.set_clip_rect(egui::Rect::NOTHING);
                ready = matches!(histograms.show(session, ui, request), Some(PanelHistogram::Levels(_)));
            });
            output.textures_delta.clear();
            ready
        };
        assert!(!clipped_frame(&mut histograms, &session));
        assert!(histograms.job.is_none());
        // A previous attempt reached the worker, which then reported a device error
        histograms.checked = Some(HistogramStamp::new(&session, request));
        histograms.input = request.snapshot(&session).map(|(input, _)| input);
        let (send, result) = mpsc::channel();
        histograms.job = Some(Job { result, cancel: Arc::new(AtomicBool::new(false)) });
        send.send(Err("transient histogram error".into())).unwrap();
        histograms.collect();
        histograms.request_auto(&session, request, LevelsDisplay::Luminance);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !clipped_frame(&mut histograms, &session) {
            assert!(std::time::Instant::now() < deadline, "a clipped chart never supplied the requested Auto counts");
            std::thread::yield_now();
        }
        assert!(histograms.take_auto(LevelsDisplay::Luminance));
        assert!(clipped_frame(&mut histograms, &session));
        assert!(!histograms.take_auto(LevelsDisplay::Luminance));
        execute(&mut session, "effect.set", &json!({"effect":levels,"visible":false})).unwrap();
        assert!(!clipped_frame(&mut histograms, &session));
    }
}
