use super::{BTreeMap, Channel, LayerId, TileImage};

#[derive(Default)]
pub(super) struct PaintInputs {
    pub(super) images: Vec<TileImage>,
    pub(super) indices: BTreeMap<(LayerId, Option<Channel>), u32>,
}

impl PaintInputs {
    pub(super) fn register(&mut self, id: LayerId, channel: Option<Channel>, image: &TileImage) -> u32 {
        *self.indices.entry((id, channel)).or_insert_with(|| {
            let index = self.images.len() as u32;
            self.images.push(image.clone());
            index
        })
    }
}
