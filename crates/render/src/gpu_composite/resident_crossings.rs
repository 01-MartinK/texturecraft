use std::collections::HashMap;
use std::sync::{Arc, Weak};

use texturecraft_texel::TILE;

use super::CompositeRegion;
use super::gpu_compositor::upload_composite_buffer;

/// Bytes of one gathered value: four f32
pub(super) const VALUE_BYTES: u64 = 16;

/// Bytes one pair holds on the device: its two texel indices, its place in the index buffer of a
/// whole update and its gathered value
pub(super) const PAIR_BYTES: u64 = 2 * size_of::<u32>() as u64 + size_of::<u32>() as u64 + VALUE_BYTES;

/// A padding map's list of texels past seams (`PaddingMaps::crossed`)
pub(super) type CrossedList = Vec<(u32, u32)>;

/// A padding map's pairs, uploaded once with room for their gathered values, and indexed by the
/// set tiles holding their padding texel or source, so an update selects the pairs of its tiles
/// instead of scanning every pair
pub(super) struct ResidentCrossings {
    list: Weak<CrossedList>,
    /// (padding texel, source) texel indices, the vertices the copy draws
    pub(super) pairs: wgpu::Buffer,
    /// One gathered source value per pair
    pub(super) values: wgpu::Buffer,
    /// Every pair's index, for a whole update
    all: wgpu::Buffer,
    count: u32,
    /// Each pair's padding texel, for the mip chain
    targets: Vec<u32>,
    /// Texels across
    width: u32,
    /// The pairs whose padding texel or source lies in each set tile
    by_tile: HashMap<(u32, u32), Vec<u32>>,
    /// The texels the whole list writes
    bounds: CompositeRegion,
}

impl ResidentCrossings {
    pub(super) fn new(device: &wgpu::Device, list: &Arc<CrossedList>, (width, largest): (u32, u64)) -> Result<Self, String> {
        let count = u32::try_from(list.len()).map_err(|_| "Too many texels pad across UV seams for the GPU.")?;
        if u64::from(count) * VALUE_BYTES > largest {
            return Err("Padding across UV seams exceeds the adapter's storage-buffer limit.".into());
        }

        let width = width.max(1);
        let tile_of = |texel: u32| ((texel % width) / TILE, (texel / width) / TILE);
        let mut by_tile: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        let (mut min, mut max) = ([u32::MAX; 2], [0; 2]);
        for (index, &(texel, source)) in (0u32..).zip(list.iter()) {
            let (target_tile, source_tile) = (tile_of(texel), tile_of(source));
            by_tile.entry(target_tile).or_default().push(index);
            if source_tile != target_tile {
                by_tile.entry(source_tile).or_default().push(index);
            }
            let at = [texel % width, texel / width];
            min = [min[0].min(at[0]), min[1].min(at[1])];
            max = [max[0].max(at[0] + 1), max[1].max(at[1] + 1)];
        }

        let storage = wgpu::BufferUsages::STORAGE;
        let shown: Vec<[u32; 2]> = list.iter().map(|&(texel, source)| [texel, source]).collect();
        let pairs = upload_composite_buffer(device, "tc_seam_crossing_pairs", bytemuck::cast_slice(&shown), storage | wgpu::BufferUsages::VERTEX)?;
        let all: Vec<u32> = (0..count).collect();
        let all = upload_composite_buffer(device, "tc_seam_crossing_all", bytemuck::cast_slice(&all), storage | wgpu::BufferUsages::INDEX)?;
        let values = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tc_seam_crossing_values"),
            size: (u64::from(count) * VALUE_BYTES).max(VALUE_BYTES),
            usage: storage | wgpu::BufferUsages::VERTEX,
            mapped_at_creation: false,
        });
        let targets = list.iter().map(|&(texel, _)| texel).collect();
        Ok(Self { list: Arc::downgrade(list), pairs, values, all, count, targets, width, by_tile, bounds: CompositeRegion::from_pixels(min, max) })
    }

    /// Whether this holds `list`
    pub(super) fn holds(&self, list: &Arc<CrossedList>) -> bool {
        self.list.ptr_eq(&Arc::downgrade(list))
    }

    /// Whether its padding map is gone
    pub(super) fn orphaned(&self) -> bool {
        self.list.strong_count() == 0
    }

    /// Bytes its buffers hold on the device
    pub(super) fn bytes(&self) -> u64 {
        self.pairs.size() + self.values.size() + self.all.size()
    }

    /// The pairs a composite of `regions` (set texels, none: the whole set) changes, those whose
    /// padding texel was drawn again or whose source changed, whole tiles of them, as an index
    /// buffer, their count and the texels they write; None when it changes none
    pub(super) fn select(&self, device: &wgpu::Device, regions: &[CompositeRegion]) -> Result<Option<(wgpu::Buffer, u32, CompositeRegion)>, String> {
        if regions.is_empty() {
            return Ok((self.count != 0).then(|| (self.all.clone(), self.count, self.bounds)));
        }

        let mut selected: Vec<u32> = Vec::new();
        for region in regions.iter().filter(|region| region.min[0] < region.max[0] && region.min[1] < region.max[1]) {
            let last = region.max.map(|side| side.saturating_sub(1) / TILE);
            for ty in region.min[1] / TILE..=last[1] {
                for tx in region.min[0] / TILE..=last[0] {
                    selected.extend(self.by_tile.get(&(tx, ty)).into_iter().flatten());
                }
            }
        }
        selected.sort_unstable();
        selected.dedup();
        if selected.is_empty() {
            return Ok(None);
        }

        let (mut min, mut max) = ([u32::MAX; 2], [0; 2]);
        for &index in &selected {
            let texel = self.targets[index as usize];
            let at = [texel % self.width, texel / self.width];
            min = [min[0].min(at[0]), min[1].min(at[1])];
            max = [max[0].max(at[0] + 1), max[1].max(at[1] + 1)];
        }
        let count = u32::try_from(selected.len()).map_err(|_| "Too many texels pad across UV seams for the GPU.")?;
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDEX;
        let buffer = upload_composite_buffer(device, "tc_seam_crossing_selected", bytemuck::cast_slice(&selected), usage)?;
        Ok(Some((buffer, count, CompositeRegion::from_pixels(min, max))))
    }
}
