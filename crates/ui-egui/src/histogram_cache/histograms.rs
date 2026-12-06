use super::*;

#[derive(Default)]
pub(crate) struct Histograms {
    pub(crate) shown: bool,
    pub(super) checked: Option<HistogramStamp>,
    pub(super) auto: Option<(HistogramStamp, LevelsDisplay)>,
    pub(super) visibility: Option<(HistogramStamp, bool)>,
    pub(super) input: Option<HistogramInput>,
    pub(super) next: Option<OverviewSnapshot>,
    pub(super) job: Option<Job>,
    pub(super) counts: Option<PanelHistogram>,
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
        let stamp = HistogramStamp::new(session, request);
        self.refresh_input(session, stamp);
        self.auto = Some((stamp, display));
        self.shown = true;
    }

    pub(super) fn refresh_input(&mut self, session: &Session, stamp: HistogramStamp) {
        if self.checked == Some(stamp) {
            return;
        }

        let same_target = self.checked.is_some_and(|old| HistogramStamp { revision: stamp.revision, ..old } == stamp);
        let snapshot = stamp.request.snapshot(session);
        if !same_target || snapshot.as_ref().map(|(input, _)| input) != self.input.as_ref() {
            if let Some(job) = &self.job {
                job.cancel.store(true, Ordering::Release);
            }

            (self.input, self.next) = snapshot.unzip();
            self.counts = None;
            self.auto = None;
        }

        self.checked = Some(stamp);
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
        if self.auto.is_some_and(|(wanted, _)| HistogramStamp { revision: stamp.revision, ..wanted } != stamp) {
            self.auto = None;
        }
        if !ui.is_enabled() {
            return None;
        }

        if !ui.is_rect_visible(graph) && self.auto.is_none() {
            // Only an explicit Auto click requests fresh counts for a clipped chart
            if self.checked == Some(stamp) && self.counts.is_some() {
                self.shown = true;
                return self.counts.as_ref();
            }
            return None;
        }

        self.shown = true;
        self.refresh_input(session, stamp);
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
