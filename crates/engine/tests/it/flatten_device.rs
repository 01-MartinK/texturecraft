//! The flatten device: `layer.flatten` takes its tiles, and the CPU flattens when it refuses or
//! finds a folder it cannot flatten.

use std::sync::Arc;

use serde_json::json;
use texturecraft_engine::compose::FlattenFolderError;
use texturecraft_engine::compose::eval::{FlatTile, FlattenedFolder};
use texturecraft_engine::core::{Channel, LayerId, LayerKind};
use texturecraft_engine::flatten_device::{FlattenDevice, FlattenRequest};
use texturecraft_engine::geom::primitives;
use texturecraft_engine::{Session, execute};

/// Lays nothing down, or refuses every layer; finds every folder out of range
struct Device {
    refuse: bool,
}

impl FlattenDevice for Device {
    fn flatten_layer(&self, _: &FlattenRequest<'_>, _: LayerId) -> Result<Vec<FlatTile>, String> {
        if self.refuse { Err("refused".into()) } else { Ok(Vec::new()) }
    }

    fn flatten_folder(&self, _: &FlattenRequest<'_>, _: LayerId) -> Result<Result<FlattenedFolder, FlattenFolderError>, String> {
        Ok(Err(FlattenFolderError::ValueOutOfRange))
    }
}

fn session(refuse: bool) -> (Session, LayerId) {
    let mut s = Session::new_project("t", primitives::sphere(1.0, 24, 12), "builtin:sphere", None, 128).unwrap();
    let layer = LayerId(execute(&mut s, "layer.add.fill", &json!({"roughness": 0.3})).unwrap()["layer"].as_u64().unwrap());
    s.flatten_device = Some(Arc::new(Device { refuse }));
    (s, layer)
}

#[test]
fn layer_flatten_takes_the_devices_tiles_and_the_cpus_when_it_refuses() {
    for refuse in [false, true] {
        let (mut s, layer) = session(refuse);

        execute(&mut s, "layer.flatten", &json!({"layer": layer.0})).unwrap();

        let painted = s.doc.pixels.layer(layer, Channel::Roughness).is_some();
        assert_eq!(painted, refuse, "refused: {refuse}");
    }
}

#[test]
fn a_folder_the_device_finds_out_of_range_flattens_on_the_cpu() {
    let (mut s, layer) = session(false);
    let folder = execute(&mut s, "layer.group", &json!({"layer": layer.0})).unwrap()["layer"].as_u64().unwrap();

    let flat = LayerId(execute(&mut s, "layer.flatten", &json!({"layer": folder})).unwrap()["layer"].as_u64().unwrap());

    assert!(matches!(s.doc.project.layer(flat).unwrap().kind, LayerKind::Fill(_)), "the CPU's flattened fill");
}
