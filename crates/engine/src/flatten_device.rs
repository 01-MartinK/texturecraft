//! A desktop renderer or a headless GPU can flatten layers without making the engine depend on
//! wgpu. The CPU flattens when no device is set or the device has no usable GPU; a GPU that cannot
//! flatten a layer, or fails, stops the flatten with its reason.

use texturecraft_compose::FlattenFolderError;
use texturecraft_compose::eval::{FlatTile, FlattenedFolder};
use texturecraft_core::LayerId;

mod flatten_request;

pub use flatten_request::FlattenRequest;

/// Why a device did not flatten
#[derive(Clone, Debug, PartialEq)]
pub enum DeviceError {
    /// No usable GPU (no adapter, or one the compositor refuses): the CPU flattens instead
    Unavailable(String),
    /// The GPU cannot flatten this layer or failed: the flatten stops with this reason
    Failed(String),
}

pub trait FlattenDevice: Send + Sync {
    /// Layer `layer` alone, as `compose::flatten_layer` gives it
    fn flatten_layer(&self, request: &FlattenRequest<'_>, layer: LayerId) -> Result<Vec<FlatTile>, DeviceError>;

    /// Folder `folder`, as `compose::flatten_folder` gives it (its inner error stands as the CPU's would)
    fn flatten_folder(&self, request: &FlattenRequest<'_>, folder: LayerId) -> Result<Result<FlattenedFolder, FlattenFolderError>, DeviceError>;
}
