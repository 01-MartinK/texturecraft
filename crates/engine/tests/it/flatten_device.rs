//! The flatten device: `layer.flatten` takes its tiles, and the CPU flattens when it refuses.

use std::sync::Arc;

use serde_json::json;
use texturecraft_engine::compose::FlattenFolderError;
use texturecraft_engine::compose::eval::{FlatTile, FlattenedFolder};
use texturecraft_engine::core::{Channel, LayerId};
use texturecraft_engine::flatten_device::{FlattenDevice, FlattenRequest};
use texturecraft_engine::geom::primitives;
use texturecraft_engine::{Session, execute};

/// Lays nothing down, or refuses every flatten
struct Device {
    refuse: bool,
}

impl FlattenDevice for Device {
    fn flatten_layer(&self, _: &FlattenRequest<'_>, _: LayerId) -> Result<Vec<FlatTile>, String> {
        if self.refuse { Err("refused".into()) } else { Ok(Vec::new()) }
    }

    fn flatten_folder(&self, _: &FlattenRequest<'_>, _: LayerId) -> Result<Result<FlattenedFolder, FlattenFolderError>, String> {
        Err("refused".into())
    }
}

#[test]
fn layer_flatten_takes_the_devices_tiles_and_the_cpus_when_it_refuses() {
    for refuse in [false, true] {
        let mut s = Session::new_project("t", primitives::sphere(1.0, 24, 12), "builtin:sphere", None, 128).unwrap();
        let layer = LayerId(execute(&mut s, "layer.add.fill", &json!({"roughness": 0.5})).unwrap()["layer"].as_u64().unwrap());
        s.flatten_device = Some(Arc::new(Device { refuse }));

        execute(&mut s, "layer.flatten", &json!({"layer": layer.0})).unwrap();

        let painted = s.doc.pixels.layer(layer, Channel::Roughness).is_some();
        assert_eq!(painted, refuse, "refused: {refuse}");
    }
}
