use super::{BTreeMap, Channel, LayerId, TileImage};

#[derive(Default)]
pub(super) struct PaintInputs {
    pub(super) images: Vec<TileImage>,
    pub(super) indices: BTreeMap<(LayerId, Option<Channel>), u32>,
    /// A clone stroke's carried paint per channel (`LiveBrush::carried`)
    pub(super) carried: BTreeMap<Channel, u32>,
}

impl PaintInputs {
    /// The index of a clone stroke's carried paint of `channel`, which a live paint operation
    /// reads as its pigment (`Operation::ext[3]` holds it plus one).
    pub(super) fn register_carried(&mut self, channel: Channel, image: &TileImage) -> u32 {
        *self.carried.entry(channel).or_insert_with(|| {
            let index = self.images.len() as u32;
            self.images.push(image.clone());
            index
        })
    }

    pub(super) fn register(&mut self, id: LayerId, channel: Option<Channel>, image: &TileImage) -> u32 {
        *self.indices.entry((id, channel)).or_insert_with(|| {
            let index = self.images.len() as u32;
            self.images.push(image.clone());
            index
        })
    }
}
