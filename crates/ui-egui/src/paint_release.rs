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
}

struct InputFrame {
    events: Vec<Event>,
    files: Vec<egui::DroppedFileHandle>,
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

    pub(super) fn order_input(&mut self, raw: &mut RawInput, ctx: &Context) {
        let pending = self.pending();
        let viewport = raw.viewport_id;
        if !self.input.contains_key(&viewport)
            && (!pending || (raw.dropped_files.is_empty() && raw.events.iter().all(|event| navigation(event, ctx, viewport))))
        {
            return;
        }
        let frames = self.input.entry(viewport).or_default();
        if !raw.events.is_empty() || !raw.dropped_files.is_empty() {
            frames.push_back(InputFrame { events: std::mem::take(&mut raw.events), files: std::mem::take(&mut raw.dropped_files) });
        }
        if !pending && let Some(frame) = frames.pop_front() {
            raw.events = frame.events;
            raw.dropped_files = frame.files;
            if frames.is_empty() {
                self.input.remove(&viewport);
            } else {
                ctx.request_repaint_of(viewport);
            }
        }
    }
}

fn navigation(event: &Event, ctx: &Context, viewport: egui::ViewportId) -> bool {
    match event {
        Event::PointerMoved(_)
        | Event::MouseMoved(_)
        | Event::PointerGone
        | Event::Zoom(_)
        | Event::Rotate(_)
        | Event::ModifiersChanged(_)
        | Event::MouseWheel { .. } => true,
        Event::PointerButton { pos, button, modifiers, .. } => {
            let navigation_button = match button {
                egui::PointerButton::Middle | egui::PointerButton::Secondary => true,
                egui::PointerButton::Primary => modifiers.alt,
                _ => false,
            };
            navigation_button
                && viewport == ctx.viewport_id()
                && [crate::viewport::view_3d_id(), crate::viewport::view_2d_id()].into_iter().any(|id| {
                    ctx.widget_rect_last_pass(id).is_some_and(|view| {
                        let local = ctx.layer_transform_from_global(view.layer_id).map_or(*pos, |transform| transform * *pos);
                        view.enabled && view.sense.senses_drag() && view.interact_rect.contains(local) && ctx.layer_id_at(*pos) == Some(view.layer_id)
                    })
                })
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
mod tests {
    use super::*;
    use egui::{Modifiers, PointerButton, pos2};

    #[test]
    fn orbit_is_live_and_a_following_drag_and_shortcut_keep_frame_order() {
        let (_hold, result) = mpsc::channel();
        let mut release = PaintRelease {
            job: Some(ReleaseJob { after_commit: AfterPaintCommit::None, result, project: 1, stroke: 1, started: Instant::now(), tiles: 1, save: None }),
            ..Default::default()
        };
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
        let panel_click = Event::PointerButton { pos: pos2(120.0, 30.0), button: PointerButton::Secondary, pressed: true, modifiers: Modifiers::NONE };
        let frames = [
            vec![panel_click],
            vec![button(PointerButton::Primary, true)],
            vec![Event::PointerMoved(pos2(34.0, 45.0))],
            vec![button(PointerButton::Primary, false)],
            vec![Event::Copy],
        ];
        for frame in &frames {
            input.events = frame.clone();
            release.order_input(&mut input, &ctx);
            assert!(input.events.is_empty());
        }
        release.job = None;
        for frame in frames {
            input.events.clear();
            release.order_input(&mut input, &ctx);
            assert_eq!(input.events, frame);
        }
    }
}
