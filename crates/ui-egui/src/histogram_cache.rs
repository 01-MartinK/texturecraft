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

mod histogram_stamp;
use histogram_stamp::HistogramStamp;

mod job;
use job::Job;

mod histograms;
pub(crate) use histograms::Histograms;

#[cfg(not(target_arch = "wasm32"))]
fn schedule_count(count: impl FnOnce() + Send + 'static) -> Result<(), String> {
    std::thread::Builder::new().name("texturecraft-histogram".into()).spawn(count).map(|_| ()).map_err(|error| error.to_string())
}

#[cfg(target_arch = "wasm32")]
fn schedule_count(count: impl FnOnce() + 'static) -> Result<(), String> {
    use wasm_bindgen::{JsCast, closure::Closure};

    // Single-threaded browsers sample the reduced overview between UI updates
    let window = web_sys::window().ok_or("Histogram scheduling requires a browser window")?;
    let callback = Closure::once_into_js(count);
    let callback = callback.unchecked_ref();

    // A busy tab still needs to finish a requested Auto adjustment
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
        let previous_revision = session.revision;
        execute(&mut session, "layer.add.fill", &json!({})).unwrap();
        assert_ne!(session.revision, previous_revision);
        assert!(request.snapshot(&session).is_some_and(|(input, _)| Some(&input) == histograms.input.as_ref()));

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
