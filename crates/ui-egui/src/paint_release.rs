//! Mouse-up hands the document readback to a worker. The scene keeps drawing the
//! device stroke. Dependent input frames retain their order, including pen pressure.
use crate::{TextureCraftApp, uv_paint_point::UvPaintPoint};
use egui::{Context, Event, RawInput};
use std::collections::{HashMap, VecDeque};
#[cfg(not(target_arch = "wasm32"))]
use std::{sync::mpsc, time::Instant};
#[cfg(not(target_arch = "wasm32"))]
use texturecraft_engine::painting::PreparedPaint;

#[derive(Default)]
pub(super) struct PaintRelease {
    #[cfg(not(target_arch = "wasm32"))]
    job: Option<ReleaseJob>,
    input: HashMap<egui::ViewportId, VecDeque<InputFrame>>,
    navigation: HashMap<egui::ViewportId, u8>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) replayed_shortcuts: Option<(Vec<Event>, egui::Modifiers)>,
}

enum InputFrame {
    Raw(Vec<Event>, Vec<egui::DroppedFileHandle>),
    #[cfg(not(target_arch = "wasm32"))]
    Shortcuts(Vec<Event>, egui::Modifiers),
}

pub(super) enum AfterPaintCommit {
    None,
    Scripted,
    UvAnchor(UvPaintPoint),
}

#[cfg(not(target_arch = "wasm32"))]
struct ReleaseJob {
    after_commit: AfterPaintCommit,
    project: u64,
    stroke: u64,
    result: mpsc::Receiver<Result<PreparedPaint, String>>,
    started: Instant,
    tiles: usize,
    save: Option<DeferredSave>,
}

#[cfg(not(target_arch = "wasm32"))]
struct DeferredSave {
    path: String,
    adopt: bool,
    for_prompt: bool,
    remember: bool,
}

impl PaintRelease {
    pub(super) fn pending(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.job.is_some()
        }
        #[cfg(target_arch = "wasm32")]
        {
            false
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn defer_save(&mut self, path: &str, adopt: bool, for_prompt: bool, remember: bool) -> Option<bool> {
        let job = self.job.as_mut()?;
        if job.save.is_some() {
            return Some(false);
        }
        job.save = Some(DeferredSave { path: path.into(), adopt, for_prompt, remember });
        Some(true)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn defer_shortcuts(&mut self, events: &mut Vec<Event>, held: egui::Modifiers) -> bool {
        let root = egui::ViewportId::ROOT;
        if events.is_empty() || (!self.pending() && !self.input.contains_key(&root)) {
            return false;
        }

        self.input.entry(root).or_default().push_back(InputFrame::Shortcuts(std::mem::take(events), held));
        true
    }

    pub(super) fn order_input(&mut self, raw: &mut RawInput, ctx: &Context) {
        let pending = self.pending();
        let viewport = raw.viewport_id;
        if !self.input.contains_key(&viewport) && self.admit_input(raw, ctx, pending) {
            return;
        }

        let frames = self.input.entry(viewport).or_default();
        if !raw.events.is_empty() || !raw.dropped_files.is_empty() {
            frames.push_back(InputFrame::Raw(std::mem::take(&mut raw.events), std::mem::take(&mut raw.dropped_files)));
        }
        if !pending && let Some(frame) = frames.pop_front() {
            if frames.is_empty() {
                self.input.remove(&viewport);
            } else {
                ctx.request_repaint_of(viewport);
            }
            match frame {
                InputFrame::Raw(events, files) => {
                    raw.events = events;
                    raw.dropped_files = files;
                    self.admit_input(raw, ctx, false);
                }
                #[cfg(not(target_arch = "wasm32"))]
                InputFrame::Shortcuts(events, held) => self.replayed_shortcuts = Some((events, held)),
            }
        }
    }

    /// Retain the origin of gestures only for frames actually delivered to egui.
    fn admit_input(&mut self, raw: &RawInput, ctx: &Context, pending: bool) -> bool {
        if pending && !raw.dropped_files.is_empty() {
            return false;
        }

        let viewport = raw.viewport_id;
        let old = self.navigation.get(&viewport).copied().unwrap_or_default();
        let mut owned = old;
        for event in &raw.events {
            if !navigation(event, ctx, viewport, &mut owned) && pending {
                return false;
            }
        }
        if owned != old {
            if owned == 0 {
                self.navigation.remove(&viewport);
            } else {
                self.navigation.insert(viewport, owned);
            }
        }
        true
    }
}

fn navigation(event: &Event, ctx: &Context, viewport: egui::ViewportId, owned: &mut u8) -> bool {
    match event {
        Event::PointerMoved(_)
        | Event::MouseMoved(_)
        | Event::PointerGone
        | Event::Zoom(_)
        | Event::Rotate(_)
        | Event::ModifiersChanged(_)
        | Event::MouseWheel { .. } => true,
        Event::WindowFocused(false) => {
            *owned = 0;
            true
        }
        Event::PointerButton { pos, button, pressed, modifiers } => {
            let bit = 1u8 << (*button as u8);
            if !pressed {
                let active = *owned & bit != 0;
                *owned &= !bit;
                return active;
            }

            let navigation_button = match button {
                egui::PointerButton::Middle | egui::PointerButton::Secondary => true,
                egui::PointerButton::Primary => modifiers.alt,
                _ => false,
            };
            let navigates = navigation_button
                && viewport == ctx.viewport_id()
                && [crate::viewport::view_3d_id(), crate::viewport::view_2d_id()].into_iter().any(|id| {
                    ctx.widget_rect_last_pass(id).is_some_and(|view| {
                        let local = ctx.layer_transform_from_global(view.layer_id).map_or(*pos, |transform| transform * *pos);
                        view.enabled && view.sense.senses_drag() && view.interact_rect.contains(local) && ctx.layer_id_at(*pos) == Some(view.layer_id)
                    })
                });
            if navigates {
                *owned |= bit;
            } else {
                *owned &= !bit;
            }
            navigates
        }
        _ => false,
    }
}

impl TextureCraftApp {
    pub(super) fn release_paint(&mut self, ctx: &Context, after_commit: AfterPaintCommit) -> texturecraft_engine::Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if self.paint_release.pending() {
                return Ok(());
            }
            let started = Instant::now();
            if let Some(task) = self.session.prepare_paint_release()
                && let Some(stroke) = self.session.releasing_stroke()
            {
                let (send, result) = mpsc::channel();
                let wake = ctx.clone();
                let spawned = std::thread::Builder::new().name("texturecraft-paint-release".into()).spawn(move || {
                    let _ = send.send(task.run());
                    wake.request_repaint();
                });
                if let Err(error) = spawned {
                    self.session.cancel_stroke();
                    return Err(texturecraft_engine::EngineError::Other(format!("Could not record the paint stroke: {error}")));
                }
                let tiles = self.session.stroke_tiles();
                self.paint_release.job = Some(ReleaseJob { after_commit, result, project: self.session.project_id, stroke, started, tiles, save: None });
                if texturecraft_engine::log::gpu_diagnostics_enabled() {
                    self.session
                        .log
                        .performance(format!("GPU trace stroke released: tiles={tiles} dispatch_ms={:.2}", started.elapsed().as_secs_f64() * 1000.0));
                }
                return Ok(());
            }
        }
        #[cfg(target_arch = "wasm32")]
        let _ = ctx;
        self.session.end_stroke()?;
        self.after_paint_commit(after_commit);
        Ok(())
    }

    fn after_paint_commit(&mut self, after_commit: AfterPaintCommit) {
        match after_commit {
            AfterPaintCommit::None => {}
            AfterPaintCommit::Scripted => self.profiler.stroke_end = true,
            AfterPaintCommit::UvAnchor(point) => self.last_paint_uv = Some(point),
        }
    }

    pub(super) fn poll_paint_release(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let Some(job) = self.paint_release.job.as_ref() else { return };
            let answer = match job.result.try_recv() {
                Ok(result) => result,
                Err(mpsc::TryRecvError::Disconnected) => Err("The paint readback worker stopped.".into()),
                Err(mpsc::TryRecvError::Empty) => return,
            };
            let Some(job) = self.paint_release.job.take() else { return };
            if job.project != self.session.project_id {
                self.paint_release.input.clear();
                return;
            }
            if self.session.releasing_stroke() != Some(job.stroke) {
                return;
            }
            let start = Instant::now();
            let result = match answer {
                Ok(paint) => self.session.finish_paint_release(paint),
                Err(message) => {
                    self.session.cancel_stroke();
                    Err(texturecraft_engine::EngineError::Other(format!("GPU stroke readback failed: {message}")))
                }
            };
            if texturecraft_engine::log::gpu_diagnostics_enabled() {
                self.session.log.performance(format!(
                    "GPU trace stroke end: gpu=true tiles={} async=true elapsed_ms={:.1} publish_ms={:.1} ok={}",
                    job.tiles,
                    job.started.elapsed().as_secs_f64() * 1000.0,
                    start.elapsed().as_secs_f64() * 1000.0,
                    result.is_ok()
                ));
            }
            match result {
                Err(error) => {
                    if job.save.is_some_and(|save| save.for_prompt) {
                        self.saving_for_prompt = false;
                    }
                    self.toast(error.to_string(), true);
                }
                Ok(()) => {
                    self.after_paint_commit(job.after_commit);
                    if let Some(save) = job.save {
                        self.start_save(&save.path, save.adopt, save.for_prompt, save.remember);
                    }
                }
            }
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) mod tests {
    use super::*;
    use egui::{Modifiers, PointerButton, pos2};

    /// Keep publication pending without needing a GPU device in an input-handling test.
    pub(crate) fn held(project: u64) -> (PaintRelease, mpsc::Sender<Result<PreparedPaint, String>>) {
        let (hold, result) = mpsc::channel();
        let job = ReleaseJob { after_commit: AfterPaintCommit::None, result, project, stroke: 1, started: Instant::now(), tiles: 1, save: None };
        (PaintRelease { job: Some(job), ..Default::default() }, hold)
    }

    #[test]
    fn orbit_is_live_and_a_following_drag_and_shortcut_keep_frame_order() {
        let (mut release, _hold) = held(1);
        let ctx = Context::default();
        let canvas = egui::Rect::from_min_max(pos2(0.0, 0.0), pos2(100.0, 100.0));
        let mut output = ctx.run_ui(Default::default(), |ui| {
            let _ = ui.interact(canvas, crate::viewport::view_3d_id(), egui::Sense::click_and_drag());
        });
        output.textures_delta.clear();
        let button = |button, pressed| Event::PointerButton { pos: pos2(20.0, 30.0), button, pressed, modifiers: Modifiers::NONE };
        let mut input = RawInput { events: vec![button(PointerButton::Secondary, true)], ..Default::default() };
        release.order_input(&mut input, &ctx);
        assert_eq!(input.events.len(), 1);
        let outside_release = Event::PointerButton { pos: pos2(120.0, 30.0), button: PointerButton::Secondary, pressed: false, modifiers: Modifiers::NONE };
        input.events = vec![outside_release.clone()];
        release.order_input(&mut input, &ctx);
        assert_eq!(input.events, [outside_release]);
        input.events = vec![button(PointerButton::Secondary, true), button(PointerButton::Secondary, false)];
        release.order_input(&mut input, &ctx);
        assert_eq!(input.events.len(), 2);

        let panel_click = Event::PointerButton { pos: pos2(120.0, 30.0), button: PointerButton::Secondary, pressed: true, modifiers: Modifiers::NONE };
        let frames = [
            vec![panel_click],
            vec![button(PointerButton::Primary, true)],
            vec![Event::PointerMoved(pos2(34.0, 45.0))],
            vec![button(PointerButton::Primary, false)],
            vec![Event::Copy],
        ];
        for (i, frame) in frames.iter().enumerate() {
            input.events = frame.clone();
            release.order_input(&mut input, &ctx);
            assert!(input.events.is_empty());
            if i == 0 {
                assert!(release.defer_shortcuts(&mut vec![Event::Cut], Modifiers::SHIFT));
            }
        }
        release.job = None;
        for (i, frame) in frames.into_iter().enumerate() {
            input.events.clear();
            release.order_input(&mut input, &ctx);
            assert_eq!(input.events, frame);
            if i == 0 {
                input.events.clear();
                release.order_input(&mut input, &ctx);
                assert!(input.events.is_empty());
                assert_eq!(release.replayed_shortcuts.take(), Some((vec![Event::Cut], Modifiers::SHIFT)));
            }
        }
    }

    #[test]
    fn a_floating_panel_shortcut_blocked_by_key_capture_is_not_queued_behind_the_release() {
        let ctx = Context::default();
        let session = texturecraft_engine::Session::closed().unwrap();
        let mut app = TextureCraftApp::new(&eframe::CreationContext::_new_kittest(ctx.clone()), session);
        let (release, _hold) = held(app.session.project_id);
        app.paint_release = release;
        crate::keymap::start_capture(&ctx);
        crate::menus::forwarded_shortcuts(&mut app, &ctx, vec![Event::Cut], Modifiers::SHIFT);
        assert!(app.paint_release.input.is_empty(), "the blocked shortcut would run after the capture ends");
    }
}
