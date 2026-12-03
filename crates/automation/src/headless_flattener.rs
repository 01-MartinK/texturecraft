//! CLI and MCP flattens run on a GPU device of their own, made at the first flatten.

use std::sync::{Mutex, PoisonError};

use texturecraft_engine::compose::FlattenFolderError;
use texturecraft_engine::compose::eval::{FlatTile, FlattenedFolder};
use texturecraft_engine::core::LayerId;
use texturecraft_engine::flatten_device::{FlattenDevice, FlattenRequest};
use texturecraft_render::gpu_flatten::{self, FlattenInputs};
use texturecraft_render::headless::Headless;

/// The GPU flatten device of a headless session; without an adapter every flatten stays on the CPU
#[derive(Default)]
pub struct HeadlessFlattener {
    gpu: Mutex<Option<Result<Headless, String>>>,
}

impl HeadlessFlattener {
    fn run<R>(&self, request: &FlattenRequest<'_>, flatten: impl FnOnce(&mut Headless, &FlattenInputs<'_>) -> Result<R, String>) -> Result<R, String> {
        let mut gpu = self.gpu.lock().unwrap_or_else(PoisonError::into_inner);
        let gpu = gpu.get_or_insert_with(Headless::new).as_mut().map_err(|error| error.clone())?;
        let inputs = FlattenInputs {
            project: request.project,
            pixels: request.pixels,
            images: request.images,
            mesh: request.mesh,
            gbuf: request.gbuf,
            baked: request.baked,
            ts: request.ts,
            tiles: request.tiles,
        };
        flatten(gpu, &inputs)
    }
}

impl FlattenDevice for HeadlessFlattener {
    fn flatten_layer(&self, request: &FlattenRequest<'_>, layer: LayerId) -> Result<Vec<FlatTile>, String> {
        self.run(request, |gpu, inputs| gpu_flatten::flatten_layer((&gpu.device, &gpu.queue), &mut gpu.renderer, inputs, layer))
    }

    fn flatten_folder(&self, request: &FlattenRequest<'_>, folder: LayerId) -> Result<Result<FlattenedFolder, FlattenFolderError>, String> {
        self.run(request, |gpu, inputs| gpu_flatten::flatten_folder((&gpu.device, &gpu.queue), &mut gpu.renderer, inputs, folder))
    }
}
