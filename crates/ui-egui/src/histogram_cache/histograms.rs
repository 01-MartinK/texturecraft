use super::{
    Arc, AtomicBool, HistogramInput, HistogramJob, HistogramRequest, HistogramStamp, LevelsDisplay, Ordering, OverviewSnapshot, PanelHistogram, Session, mpsc,
    schedule_count,
};

#[derive(Default)]
pub(crate) struct Histograms {
    pub(crate) shown: bool,
    pub(super) checked: Option<HistogramStamp>,
    auto: Option<(HistogramStamp, LevelsDisplay)>,
    visibility: Option<(HistogramStamp, bool)>,
    pub(super) input: Option<HistogramInput>,
    next: Option<OverviewSnapshot>,
    pub(super) job: Option<HistogramJob>,
    pub(super) counts: Option<PanelHistogram>,
}

impl Histograms {
    pub(crate) fn hide(&mut self) {
        self.checked = None;
        self.auto = None;
        self.input = None;
        self.next = None;
        self.counts = None;
        self.cancel_job();
        self.collect();
    }

    fn cancel_job(&mut self) {
        // The browser can discard its scheduled snapshot immediately on this thread
        #[cfg(target_arch = "wasm32")]
        {
            self.job = None;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(job) = &self.job {
            job.cancel.store(true, Ordering::Release);
        }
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

    pub(super) fn collect(&mut self) {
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
            // A clipped chart reuses current counts but starts work only on explicit Auto
            if self.checked == Some(stamp) && self.counts.is_some() {
                self.shown = true;
                return self.counts.as_ref();
            }

            return None;
        }

        self.shown = true;
        if self.checked != Some(stamp) {
            let same_target = self.checked.is_some_and(|old| old.same_target(stamp));
            let previous = if same_target { self.input.as_ref() } else { None };
            match request.snapshot_if_changed(session, previous) {
                Some((_, None)) => {}
                None if same_target && self.input.is_none() => {}
                refresh => {
                    self.cancel_job();
                    (self.input, self.next) = refresh.map_or((None, None), |(input, snapshot)| (Some(input), snapshot));
                    self.counts = None;
                }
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
            match schedule_count(count) {
                Ok(schedule) => self.job = Some(HistogramJob::new(cancel, result, schedule)),
                Err(error) => {
                    crate::preview_device::show_error(error);
                }
            }
        }
        self.counts.as_ref()
    }
}
