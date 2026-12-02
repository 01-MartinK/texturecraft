//! Reports failed autosaves and backups that were written without oversized stroke replay data.

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};

use crate::TextureCraftApp;
use crate::i18n::{tr, trf};

/// How one autosave ended.
struct Outcome {
    path: PathBuf,
    result: Result<bool, String>,
}

pub(crate) struct AutosaveNotice {
    sender: Sender<Outcome>,
    receiver: Receiver<Outcome>,
    /// The last warning or failure shown, cleared by a complete autosave.
    shown: Option<String>,
}

impl Default for AutosaveNotice {
    fn default() -> Self {
        let (sender, receiver) = channel();
        Self { sender, receiver, shown: None }
    }
}

/// Sends one autosave's result to the app, from any thread.
pub(crate) struct Reporter {
    sender: Sender<Outcome>,
    context: egui::Context,
}

impl Reporter {
    pub(crate) fn report(self, path: PathBuf, result: Result<bool, String>) {
        match &result {
            Ok(false) => log::info!("autosaved {}", path.display()),
            Ok(true) => log::warn!("autosaved {} with raster paint after omitting oversized stroke replay data", path.display()),
            Err(error) => log::warn!("autosave to {} failed: {error}", path.display()),
        }

        // A closed channel means the app is gone, so there is nobody left to tell
        if self.sender.send(Outcome { path, result }).is_ok() {
            self.context.request_repaint();
        }
    }
}

impl AutosaveNotice {
    pub(crate) fn reporter(&self, context: &egui::Context) -> Reporter {
        Reporter { sender: self.sender.clone(), context: context.clone() }
    }
}

/// Take in finished autosaves. Repeated warnings or failures are announced once.
pub(crate) fn poll(app: &mut TextureCraftApp) {
    while let Ok(Outcome { path, result }) = app.autosave_notice.receiver.try_recv() {
        let (message, failed) = match result {
            Ok(false) => (None, false),
            Ok(true) => (Some(tr(texturecraft_engine::file_cmds::REPLAY_OMITTED_WARNING).to_string()), false),
            Err(error) => (Some(trf("Autosave to {path} failed: {error}", &[("path", &path.display()), ("error", &error)])), true),
        };
        if message == app.autosave_notice.shown {
            continue;
        }

        if let Some(old) = app.autosave_notice.shown.take() {
            app.toasts.retain(|toast| toast.text != old);
        }

        if let Some(message) = &message {
            if failed {
                app.session.log.error("Autosave", message.clone());
                app.toast_sticky(message.clone());
            } else {
                app.session.log.warn("Autosave", message.clone());
                app.toast(message.clone(), false);
            }

            // The user's focus is elsewhere, so a screen reader hears the notice only as a live region
            app.announce_latest_toast();
        }

        app.autosave_notice.shown = message;
    }
}
