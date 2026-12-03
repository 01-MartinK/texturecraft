//! A desktop renderer or a headless GPU can flatten layers without making the engine depend on
//! wgpu. The CPU flattens when no device is set, and whenever the device refuses.

use texturecraft_compose::FlattenFolderError;
use texturecraft_compose::eval::{FlatTile, FlattenedFolder};
use texturecraft_core::LayerId;

mod flatten_request;

pub use flatten_request::FlattenRequest;

pub trait FlattenDevice: Send + Sync {
    /// Layer `layer` alone, as `compose::flatten_layer` gives it; an error leaves it to the CPU
    fn flatten_layer(&self, request: &FlattenRequest<'_>, layer: LayerId) -> Result<Vec<FlatTile>, String>;

    /// Folder `folder`, as `compose::flatten_folder` gives it; the outer error leaves it to the CPU
    fn flatten_folder(&self, request: &FlattenRequest<'_>, folder: LayerId) -> Result<Result<FlattenedFolder, FlattenFolderError>, String>;
}
