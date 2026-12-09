//! After a driver reset the viewport's GPU device is gone and the window cannot draw again. The
//! next frame saves the open project without the GPU (the engine works on the CPU) to its autosave
//! copy, never over the user's own file, and leaves a [`GpuReset`] for the host: it tells the user
//! in a native message box and starts TextureCraft again with the project.
//!
//! A window holds one project; another TextureCraft window is a process of its own with its own
//! device, and recovers by itself.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use texturecraft_engine::formats::RamReservation;

use crate::TextureCraftApp;
use crate::i18n::{tr, trf};

/// What the host does after a driver reset: tell the user, then restart with `reopen`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuReset {
    /// For the native message box, in the interface language
    pub message: String,
    /// The project file the restarted app opens; `None` starts without one
    pub reopen: Option<PathBuf>,
}

impl TextureCraftApp {
    /// Set once the driver reset the GPU: the window cannot draw any more, and the host should
    /// tell the user, restart and exit
    pub fn gpu_reset(&self) -> Option<&GpuReset> {
        self.gpu_reset.as_ref()
    }

    /// Checked at each step of a frame, since the device can be lost in the middle of one: whether
    /// the driver reset the GPU, so the rest of the frame must not use it
    pub(crate) fn gpu_was_reset(&mut self) -> bool {
        poll(self, &crate::user_dir(crate::autosave_name::AUTOSAVE_DIR))
    }
}

/// Marks a process started by [`relaunch`]
const RELAUNCHED_ENV: &str = "TEXTURECRAFT_RESTARTED_AFTER_GPU_RESET";

/// Start this program again with `arguments`, without waiting for it. An AppImage starts its
/// image, not the mounted copy that goes away when this process exits. A process that was itself
/// started this way does not start another: the device can be lost again at once (out of GPU
/// memory opening the same project), and restarts must not repeat without end
pub fn relaunch(arguments: &[std::ffi::OsString]) -> Result<(), String> {
    if std::env::var_os(RELAUNCHED_ENV).is_some() {
        return Err(tr("TextureCraft already restarted once after the graphics driver reset the GPU").to_owned());
    }

    let program = match std::env::var_os("APPIMAGE").filter(|image| !image.is_empty()) {
        Some(image) => PathBuf::from(image),
        None => std::env::current_exe().map_err(|error| error.to_string())?,
    };
    let mut command = craft_update::process::command(&program);
    command.args(arguments).env(RELAUNCHED_ENV, "1");
    craft_update::process::spawn_detached(command)
}

/// Save the project to `folder` once the viewport's device was reset. Whether the GPU is gone, so
/// the frame must not use it
pub(crate) fn poll(app: &mut TextureCraftApp, folder: &Path) -> bool {
    if app.device_lost.swap(false, Ordering::AcqRel) {
        log::error!("The graphics driver reset the GPU: saving the project to restart");
        // A stroke still painting or waiting for the GPU to release it has not reached the project
        let stroke_lost = app.session.stroke_active() || app.paint_release.pending();
        let mut reset = recover(app, folder);
        if stroke_lost && app.session.project_open {
            reset.message = format!("{} {}", reset.message, tr("The stroke in progress may be missing."));
        }
        log::error!("{}", reset.message);
        app.gpu_reset = Some(reset);
    }

    app.gpu_reset.is_some()
}

fn recover(app: &mut TextureCraftApp, folder: &Path) -> GpuReset {
    // A Save As still writing must land first, even when the project was closed since: the host
    // exits right after, and it decides below from the project's path and its changes
    let failed_save = app.finish_save_before_restart();
    let mut reset = recover_project(app, folder);

    // The user asked for that save: say that it failed, whichever file the restart opens
    if let Some(failed) = failed_save {
        reset.message = format!("{failed} {}", reset.message);
    }
    reset
}

fn recover_project(app: &mut TextureCraftApp, folder: &Path) -> GpuReset {
    if !app.session.project_open {
        return GpuReset { message: tr("The graphics driver reset the GPU. TextureCraft will restart.").to_owned(), reopen: None };
    }

    let own_file = app.session.path.as_deref().map(PathBuf::from);

    // The user's own file is the project, unless it was deleted or replaced behind the app's back,
    // which `modified` cannot tell: so the project is saved to its copy in every case
    if !app.session.modified
        && let Some(file) = own_file.as_ref().filter(|file| file.is_file())
    {
        let copy = save_copy(app, folder);
        let message = match copy {
            Ok(copy) => trf(
                "The graphics driver reset the GPU. The project has no unsaved changes. A copy was saved to {copy} in case the file changed on disk. TextureCraft will restart and open {file}.",
                &[("copy", &copy.display()), ("file", &file.display())],
            ),
            Err(error) => {
                log::warn!("The project could not be saved to a copy before the restart: {error}");
                trf(
                    "The graphics driver reset the GPU. The project has no unsaved changes. TextureCraft will restart and open {file}.",
                    &[("file", &file.display())],
                )
            }
        };
        return GpuReset { message, reopen: Some(file.clone()) };
    }

    match save_copy(app, folder) {
        Ok(copy) => GpuReset {
            message: trf(
                "The graphics driver reset the GPU. The project was saved to {file}. TextureCraft will restart and open it.",
                &[("file", &copy.display())],
            ),
            reopen: Some(copy),
        },
        Err(error) => {
            let message = match &own_file {
                Some(file) => trf(
                    "The graphics driver reset the GPU, and the project could not be saved: {error}. TextureCraft will restart and open the last saved version, {file}.",
                    &[("error", &error), ("file", &file.display())],
                ),
                None => trf(
                    "The graphics driver reset the GPU, and the project could not be saved: {error}. TextureCraft will restart without it.",
                    &[("error", &error)],
                ),
            };
            GpuReset { message, reopen: own_file }
        }
    }
}

/// Drop the results of finished MaterialCraft cooks and imports that nobody applied yet: each
/// owns the RAM allowance until it is dropped, and a save cannot start while one does. The cooks
/// are stopped by now, so every worker answers at once
fn release_cook_results(app: &mut TextureCraftApp) {
    for cook in std::mem::take(&mut app.link_cooks) {
        drop(cook.rx.recv());
    }

    for import in std::mem::take(&mut app.link_imports) {
        import.release_result();
    }
}

/// Write the project to its autosave copy in `folder`, as autosave does but at once
fn save_copy(app: &mut TextureCraftApp, folder: &Path) -> Result<PathBuf, String> {
    save_copy_after(app, folder, texturecraft_engine::link_cmds::stop_running_cooks)
}

/// [`save_copy`] with the way to stop the MaterialCraft cooks given (the tests must not end the
/// process-wide cook service)
fn save_copy_after(app: &mut TextureCraftApp, folder: &Path, stop_cooks: impl FnOnce()) -> Result<PathBuf, String> {
    // Waits for a save or autosave in progress; a MaterialCraft cook holding the allowance is stopped, as at exit
    let mut reservation = match RamReservation::for_save() {
        Ok(reservation) => reservation,
        Err(_) => {
            stop_cooks();
            release_cook_results(app);
            RamReservation::for_save().map_err(|error| error.to_string())?
        }
    };

    std::fs::create_dir_all(folder).map_err(|error| error.to_string())?;
    let path = app.autosave_path(folder);
    reservation.save(&path, &app.session.project_snapshot()).map_err(|error| error.to_string())?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use texturecraft_engine::Session;
    use texturecraft_engine::geom::primitives;

    use super::*;

    /// The RAM allowance is one per process, and every save in a parallel test takes it: a test
    /// that holds it as a cook runs in a private process, like the engine's MaterialCraft tests.
    /// Whether this call is that private run
    fn in_private_process() -> bool {
        const CHILD_TEST: &str = "TC_GPU_RESET_CHILD_TEST";

        let thread = std::thread::current();
        let name = thread.name().unwrap();
        if std::env::var(CHILD_TEST).as_deref() == Ok(name) {
            return true;
        }

        let status =
            std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", name, "--nocapture"]).env(CHILD_TEST, name).status().unwrap();
        assert!(status.success(), "{name} returned {status}");
        false
    }

    fn app(session: Session) -> TextureCraftApp {
        TextureCraftApp::new(&eframe::CreationContext::_new_kittest(egui::Context::default()), session)
    }

    /// What wgpu does when the viewport device is lost: run the callback `gpu::init` installs
    fn lose_device(app: &TextureCraftApp, reason: texturecraft_render::wgpu::DeviceLostReason) {
        crate::gpu::device_lost_callback(app.device_lost.clone(), egui::Context::default())(reason, "test".into());
    }

    #[test]
    fn a_driver_reset_saves_the_changed_project_to_a_copy_and_asks_to_reopen_it() {
        let folder = tempfile::tempdir().unwrap();
        let own = folder.path().join("own.tcraft");
        let mut app = app(Session::new_project("hero", primitives::cube(1.0), "builtin:cube", None, 128).unwrap());
        app.session.path = Some(own.display().to_string());
        app.session.modified = true;
        let autosave = folder.path().join("autosave");

        assert!(!poll(&mut app, &autosave), "nothing happens while the device works");
        lose_device(&app, texturecraft_render::wgpu::DeviceLostReason::Unknown);
        let stopped = poll(&mut app, &autosave);

        assert!(stopped, "the frame must not use the lost device");
        let reset = app.gpu_reset().cloned().expect("a restart is requested");
        let copy = reset.reopen.expect("the restart reopens the project");
        assert!(copy.starts_with(&autosave) && copy.is_file(), "the project is saved to its autosave copy: {copy:?}");
        assert!(!own.exists(), "the user's own file is not overwritten");
        assert!(reset.message.contains(&copy.display().to_string()), "the message names the copy: {}", reset.message);
        let reopened = texturecraft_engine::file_cmds::open_path(&copy.display().to_string()).unwrap();
        assert_eq!(reopened.doc.project.name, app.session.doc.project.name);
        assert!(poll(&mut app, &autosave) && std::fs::read_dir(&autosave).unwrap().count() == 1, "the project is saved once");
    }

    #[test]
    fn a_driver_reset_saves_a_copy_of_an_unchanged_project_and_reopens_its_file_while_it_exists() {
        let folder = tempfile::tempdir().unwrap();
        let own = folder.path().join("own.tcraft");
        let mut app = app(Session::new_project("hero", primitives::cube(1.0), "builtin:cube", None, 128).unwrap());
        assert!(app.start_save(&own.display().to_string(), true, false, false));
        app.finish_save_before_restart();
        assert!(!app.session.modified && own.is_file());
        let autosave = folder.path().join("autosave");

        lose_device(&app, texturecraft_render::wgpu::DeviceLostReason::Unknown);
        assert!(poll(&mut app, &autosave));
        let reset = app.gpu_reset().cloned().expect("a restart is requested");

        assert_eq!(reset.reopen, Some(own.clone()), "the restart opens the user's own file");
        assert_eq!(std::fs::read_dir(&autosave).unwrap().count(), 1, "the project is also saved to a copy");

        // The file is gone: only the copy still holds the project
        let mut app = app_with_clean_file_missing(&own);
        lose_device(&app, texturecraft_render::wgpu::DeviceLostReason::Unknown);
        assert!(poll(&mut app, &folder.path().join("autosave2")));
        let copy = app.gpu_reset().and_then(|reset| reset.reopen.clone()).expect("the restart reopens the copy");
        assert!(copy.starts_with(folder.path().join("autosave2")) && copy.is_file(), "the copy is reopened: {copy:?}");
    }

    /// An unchanged project whose file is no longer on disk
    fn app_with_clean_file_missing(own: &Path) -> TextureCraftApp {
        let mut app = app(Session::new_project("hero", primitives::cube(1.0), "builtin:cube", None, 128).unwrap());
        app.session.path = Some(own.display().to_string());
        app.session.modified = false;
        std::fs::remove_file(own).unwrap();
        app
    }

    #[test]
    fn a_driver_reset_reports_a_save_as_that_failed() {
        let folder = tempfile::tempdir().unwrap();
        let mut app = app(Session::new_project("hero", primitives::cube(1.0), "builtin:cube", None, 128).unwrap());

        // A folder cannot be the project file
        assert!(app.start_save(&folder.path().display().to_string(), true, false, false));
        lose_device(&app, texturecraft_render::wgpu::DeviceLostReason::Unknown);
        assert!(poll(&mut app, &folder.path().join("autosave")));

        let reset = app.gpu_reset().cloned().expect("a restart is requested");
        assert!(reset.message.starts_with("Could not save project:"), "the message names the failed save: {}", reset.message);
    }

    #[test]
    fn a_driver_reset_waits_for_a_save_as_and_reopens_the_file_it_wrote() {
        let folder = tempfile::tempdir().unwrap();
        let (old, new) = (folder.path().join("old.tcraft"), folder.path().join("new.tcraft"));
        let mut app = app(Session::new_project("hero", primitives::cube(1.0), "builtin:cube", None, 128).unwrap());
        app.session.path = Some(old.display().to_string());
        app.session.modified = false;
        assert!(app.start_save(&new.display().to_string(), true, false, false));

        lose_device(&app, texturecraft_render::wgpu::DeviceLostReason::Unknown);
        assert!(poll(&mut app, &folder.path().join("autosave")));

        let reset = app.gpu_reset().cloned().expect("a restart is requested");
        assert!(new.is_file(), "the file the user asked for is written before the restart");
        assert_eq!(reset.reopen, Some(new), "the restart opens the Save As file, not the previous one");
        assert!(app.save_job.is_none());
    }

    #[test]
    fn a_driver_reset_waits_for_a_save_as_started_before_the_project_was_closed() {
        let folder = tempfile::tempdir().unwrap();
        let new = folder.path().join("new.tcraft");
        let mut app = app(Session::new_project("hero", primitives::cube(1.0), "builtin:cube", None, 128).unwrap());
        app.session.modified = false;
        assert!(app.start_save(&new.display().to_string(), true, false, false));
        app.session.project_open = false;

        lose_device(&app, texturecraft_render::wgpu::DeviceLostReason::Unknown);
        assert!(poll(&mut app, &folder.path().join("autosave")));

        assert!(app.save_job.is_none() && new.is_file(), "the restart does not leave the user's save behind");
        assert_eq!(app.gpu_reset().and_then(|reset| reset.reopen.clone()), None);
    }

    #[test]
    fn a_recovery_save_drops_a_finished_cook_result_that_holds_the_allowance() {
        use texturecraft_engine::link_cmds::CookedMaterial;

        if !in_private_process() {
            return;
        }

        let folder = tempfile::tempdir().unwrap();
        let mut app = app(Session::new_project("hero", primitives::cube(1.0), "builtin:cube", None, 128).unwrap());
        let interface = serde_json::from_value(serde_json::json!({"name": "cooked", "graph": "", "parameters": [], "inputs": [], "presets": []})).unwrap();
        let (sender, rx) = std::sync::mpsc::channel();
        app.link_cooks.push(crate::LinkCook {
            layer: texturecraft_engine::core::LayerId(0),
            project: app.session.project_id,
            mesh: app.session.mesh_id,
            size: 128,
            baked_inputs: Vec::new(),
            canceled: Default::default(),
            values: Default::default(),
            rx,
        });

        // The result nobody applied yet owns the allowance
        let reservation = RamReservation::for_cook().unwrap();
        sender.send(Ok(CookedMaterial::new(interface, Vec::new(), 128).with_reservation(reservation))).unwrap();
        assert!(RamReservation::for_save().is_err(), "the finished cook holds the allowance");

        let copy = save_copy_after(&mut app, &folder.path().join("autosave"), || {});

        assert!(copy.is_ok_and(|copy| copy.is_file()), "the save starts once the cook result is dropped");
        assert!(app.link_cooks.is_empty());
    }

    #[test]
    fn a_device_the_app_destroys_is_no_reset() {
        let folder = tempfile::tempdir().unwrap();
        let mut app = app(Session::new_project("hero", primitives::cube(1.0), "builtin:cube", None, 128).unwrap());
        app.session.modified = true;

        lose_device(&app, texturecraft_render::wgpu::DeviceLostReason::Destroyed);

        assert!(!poll(&mut app, folder.path()) && app.gpu_reset().is_none(), "closing the app destroys its device without a restart");
    }
}
