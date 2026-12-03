//! The flatten device: `layer.flatten` takes its tiles and its verdict on a folder, the CPU
//! flattens only when the device has no usable GPU, and a GPU that fails stops the flatten.

use std::sync::Arc;

use serde_json::json;
use texturecraft_engine::compose::FlattenFolderError;
use texturecraft_engine::compose::eval::{FlatTile, FlattenedFolder};
use texturecraft_engine::core::{Channel, LayerId};
use texturecraft_engine::flatten_device::{DeviceError, FlattenDevice, FlattenRequest};
use texturecraft_engine::geom::primitives;
use texturecraft_engine::{Session, execute};

/// Lays nothing down, has no usable GPU, or fails; finds every folder out of range
struct Device {
    error: Option<DeviceError>,
}

impl FlattenDevice for Device {
    fn flatten_layer(&self, _: &FlattenRequest<'_>, _: LayerId) -> Result<Vec<FlatTile>, DeviceError> {
        self.error.clone().map_or(Ok(Vec::new()), Err)
    }

    fn flatten_folder(&self, _: &FlattenRequest<'_>, _: LayerId) -> Result<Result<FlattenedFolder, FlattenFolderError>, DeviceError> {
        Ok(Err(FlattenFolderError::ValueOutOfRange))
    }
}

fn session(error: Option<DeviceError>) -> (Session, LayerId) {
    let mut s = Session::new_project("t", primitives::sphere(1.0, 24, 12), "builtin:sphere", None, 128).unwrap();
    let layer = LayerId(execute(&mut s, "layer.add.fill", &json!({"roughness": 0.3})).unwrap()["layer"].as_u64().unwrap());
    s.flatten_device = Some(Arc::new(Device { error }));
    (s, layer)
}

#[test]
fn layer_flatten_takes_the_devices_tiles_and_the_cpus_only_without_a_usable_gpu() {
    for (error, cpu) in [(None, false), (Some(DeviceError::Unavailable("no adapter".into())), true)] {
        let (mut s, layer) = session(error);

        execute(&mut s, "layer.flatten", &json!({"layer": layer.0})).unwrap();

        let painted = s.doc.pixels.layer(layer, Channel::Roughness).is_some();
        assert_eq!(painted, cpu, "the CPU flattened: {cpu}");
    }
}

#[test]
fn a_gpu_that_fails_stops_the_flatten_with_its_reason() {
    let (mut s, layer) = session(Some(DeviceError::Failed("out of memory".into())));
    let before = s.doc.project.clone();

    let error = execute(&mut s, "layer.flatten", &json!({"layer": layer.0})).unwrap_err().to_string();

    assert!(error.contains("the GPU could not flatten this layer: out of memory"), "{error}");
    assert_eq!(s.doc.project, before, "the layer stays as it was");
}

#[test]
fn a_folder_the_device_finds_out_of_range_is_not_flattened() {
    let (mut s, layer) = session(None);
    let folder = execute(&mut s, "layer.group", &json!({"layer": layer.0})).unwrap()["layer"].as_u64().unwrap();

    let error = execute(&mut s, "layer.flatten", &json!({"layer": folder})).unwrap_err().to_string();

    assert!(error.contains("flattening would clip them"), "{error}");
}
