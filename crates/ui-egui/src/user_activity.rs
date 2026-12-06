//! Whether the user is working: painting, committing a stroke, dragging a slider, gizmo or the
//! view, typing, or giving any input within the last moment. Preview and thumbnail work (shelf and
//! orb previews, layer thumbnails, material overviews, shelf pipeline warmup) starts only while
//! this is clear, after the user's action and never during it. Work already submitted finishes.

use std::sync::atomic::{AtomicBool, Ordering};

/// After the last input an edit keeps settling this long before previews start
const SETTLE_SECONDS: f64 = 0.3;

/// The flag preview work checks before it starts anything
#[derive(Default)]
pub(crate) struct UserActivity {
    active: AtomicBool,
}

impl UserActivity {
    pub(crate) fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    pub(crate) fn set_active(&self, active: bool) {
        self.active.store(active, Ordering::Release);
    }

    /// Wait on a worker thread until the user is idle: false when `cancel` is set first
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn wait_until_idle(&self, cancel: Option<&AtomicBool>) -> bool {
        while self.is_active() {
            if cancel.is_some_and(|cancel| cancel.load(Ordering::Acquire)) {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        true
    }
}

/// When the UI thread last saw input
pub(crate) struct ActivityClock {
    last_input: f64,
}

impl Default for ActivityClock {
    /// Idle until the first input
    fn default() -> Self {
        ActivityClock { last_input: f64::NEG_INFINITY }
    }
}

impl ActivityClock {
    /// Update `activity` from this frame and return it. `busy`: a stroke runs, a paint release
    /// commits or the camera moves. While active, a repaint after the settle time clears the flag
    /// once input stops.
    pub(crate) fn frame(&mut self, ctx: &egui::Context, busy: bool, activity: &UserActivity) -> bool {
        let (now, input, dragging) = ctx.input(|input| (input.time, input.events.iter().any(is_user_input), input.pointer.any_down()));
        if busy || input || dragging {
            self.last_input = now;
        }
        let active = now - self.last_input < SETTLE_SECONDS;
        activity.set_active(active);
        if active {
            ctx.request_repaint_after(std::time::Duration::from_secs_f64(SETTLE_SECONDS));
        }
        active
    }
}

/// Input the user gave, as opposed to a hovering pointer or a window or system change
fn is_user_input(event: &egui::Event) -> bool {
    use egui::Event;
    matches!(
        event,
        Event::Copy
            | Event::Cut
            | Event::Paste(_)
            | Event::PasteImage(_)
            | Event::MiddleClickPaste { .. }
            | Event::Text(_)
            | Event::Key { .. }
            | Event::PointerButton { .. }
            | Event::Zoom(_)
            | Event::Rotate(_)
            | Event::Touch { .. }
            | Event::MouseWheel { .. }
    )
}
