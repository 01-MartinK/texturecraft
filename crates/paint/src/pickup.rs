//! Clone and smudge: strokes that carry channel values picked up from the texture set instead of
//! painting the tool's material. The carried values are kept straight (not premultiplied) per
//! channel next to the stroke alpha, so the live preview and the commit read them directly.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use texturecraft_compose::eval::FlatTile;
use texturecraft_compose::{Composite, MASK_CHANNEL, PaintTarget};
use texturecraft_core::Channel;
use texturecraft_geom::{NO_TRI, UvGBuffer};
use texturecraft_texel::{TILE, TILE_AREA, TileImage, from_u16, to_u16};

use crate::commit::{dec, enc};
use crate::{StampBlending, StampSource};

mod lane;
mod pickup_snapshot;

pub use pickup_snapshot::PickupSnapshot;

/// How a refusal to composite a smudge source on the GPU starts (the CPU then evaluates it)
pub const SMUDGE_SOURCE_REFUSED: &str = "The GPU compositor cannot write the smudge source: ";

use lane::Lane;

/// How a pickup stroke finds the values it deposits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PickupMode {
    /// Copy the values `offset` texels away (source = destination + offset).
    Clone { offset: [i64; 2] },
    /// Drag values along the stroke: each stamp deposits what lay under the previous stamp,
    /// blended by `strength` (0..1).
    Smudge { strength: f32 },
}

/// Where a clone stroke reads, for a GPU brush that weighs each dab by it: the texel offset and,
/// when the stroke clones one layer, that layer's coverage (None reads every covered texel fully).
#[derive(Clone, Debug)]
pub struct CloneSource {
    pub offset: [i64; 2],
    pub coverage: Option<TileImage>,
}

/// What a smudge stroke reads, for a GPU brush that drags it stamp by stamp: the strength, whether
/// every symmetry copy drags its own trail ([`Pickup::isolate_copies`]), and per carried channel (in
/// the order of [`Pickup::values`]) the source as encoded values, every tile with covered texels
/// present (absent ones hold the channel's default).
#[derive(Clone, Debug)]
pub struct SmudgeSource {
    pub strength: f32,
    pub isolated: bool,
    pub channels: Vec<(Channel, TileImage)>,
    /// A source the GPU composites itself from these inputs (the document's composite or a
    /// mask's values): `channels` then only name the channels, their images hold no tiles
    pub composited: Option<Arc<PickupSnapshot>>,
}

/// One symmetry copy's trail of a smudge a GPU brush painted so far (the stroke's only trail
/// unless copies drag their own): its previous stamp center and, for an isolated copy, its own
/// alpha and carried values, for a CPU stroke that continues it.
#[derive(Clone, Debug)]
pub struct SmudgeLane {
    pub source: Option<StampSource>,
    pub previous: Option<[f32; 2]>,
    pub carried: Option<(TileImage, BTreeMap<Channel, TileImage>)>,
}

/// The values a clone or smudge stroke carries.
#[derive(Clone, Debug)]
pub struct Pickup {
    pub mode: PickupMode,
    /// The composite when the stroke began (what the stroke reads).
    source: Composite,
    /// How much of `source` there is to read per texel (a single layer's coverage); None reads
    /// everywhere.
    coverage: Option<TileImage>,
    mask: bool,
    snapshot: Option<Arc<PickupSnapshot>>,
    loaded: BTreeSet<(u32, u32)>,
    /// Texels outside the texture set's UV islands are never read.
    gbuf: Arc<UvGBuffer>,
    /// Straight values per painted channel; the stroke alpha lives in the stroke canvas.
    pub values: BTreeMap<Channel, TileImage>,
    /// Previous smudge stamp center (texels).
    prev: Option<[f32; 2]>,
    /// Smudge with symmetry: each copy drags its own trail (see [`Pickup::isolate_copies`]).
    isolated: bool,
    lanes: Vec<Lane>,
    /// Per-stamp scratch: texels that receive values, and the values read for them.
    reads: Vec<(u32, u32, f32)>,
    read_values: Vec<[f32; 3]>,
    /// A GPU clone stroke's carried values as paint (values plus full coverage where the source
    /// is read), for the live compositor; see [`Pickup::fill_clone`].
    carried_paint: BTreeMap<Channel, TileImage>,
}

fn get(img: &TileImage, c: Channel, x: u32, y: u32) -> [f32; 3] {
    let raw = img.get(x, y).map(|v| dec(c.kind(), v));
    if c.components() == 3 { [raw[0], raw[1], raw[2]] } else { [raw[0]; 3] }
}

fn put(img: &mut TileImage, c: Channel, x: u32, y: u32, v: [f32; 3]) {
    img.set(x, y, &v.map(|x| enc(c.kind(), x))[..c.components().min(3)]);
}

impl Pickup {
    /// A pickup reading `source` (whose resolution is the stroke's) for `channels`.
    pub fn new(mode: PickupMode, source: Composite, gbuf: Arc<UvGBuffer>, channels: impl IntoIterator<Item = Channel>) -> Pickup {
        let values = channels.into_iter().map(|c| (c, TileImage::new(source.resolution, source.height, c.components()))).collect();
        Pickup {
            mode,
            source,
            coverage: None,
            mask: false,
            snapshot: None,
            loaded: BTreeSet::new(),
            gbuf,
            values,
            prev: None,
            isolated: false,
            lanes: Vec::new(),
            reads: Vec::new(),
            read_values: Vec::new(),
            carried_paint: BTreeMap::new(),
        }
    }

    /// A pickup reading one layer alone, from its flattened tiles (premultiplied values plus
    /// coverage per channel, see `texturecraft_compose::flatten_layer`) at `size`: where the
    /// layer is empty the stroke deposits nothing.
    pub fn from_layer(mode: PickupMode, flat: &[FlatTile], size: (u32, u32), gbuf: Arc<UvGBuffer>, channels: impl IntoIterator<Item = Channel>) -> Pickup {
        let channels: Vec<Channel> = channels.into_iter().collect();
        let source = Composite::with_size(&channels, size.0, size.1);
        let mut pickup = Self::new(mode, source, gbuf, channels);
        pickup.coverage = Some(TileImage::new(size.0, size.1, 1));
        pickup.add_layer_tiles(flat);
        pickup
    }

    fn add_layer_tiles(&mut self, flat: &[FlatTile]) {
        let Some(coverage) = self.coverage.as_mut() else { return };

        for (c, (tx, ty), data) in flat {
            let Some(img) = self.source.channels.get_mut(c) else { continue };
            let (n, kind) = (c.components(), c.kind());
            let mut straight = vec![0u16; TILE_AREA * n];
            let Some(cov) = coverage.tile_mut(*tx, *ty, &[0]) else { continue };
            for (o, px) in data.chunks_exact(n + 1).enumerate() {
                let a = px.get(n).copied().unwrap_or(0);
                if a == 0 {
                    continue;
                }
                let inv = 1.0 / from_u16(a);
                for (k, v) in px.iter().take(n).enumerate() {
                    if let Some(slot) = straight.get_mut(o * n + k) {
                        *slot = enc(kind, dec(kind, *v) * inv);
                    }
                }
                if let Some(slot) = cov.get_mut(o) {
                    *slot = (*slot).max(a);
                }
            }
            img.set_tile(*tx, *ty, Some(Arc::new(straight)));
        }
    }

    /// A pickup reading mask `values` (one component per texel, at the stroke's size): the stroke
    /// carries mask values under [`MASK_CHANNEL`].
    pub fn from_mask(mode: PickupMode, values: TileImage, gbuf: Arc<UvGBuffer>) -> Pickup {
        let mut source = Composite::with_size(&[MASK_CHANNEL], values.width(), values.height());
        source.channels.insert(MASK_CHANNEL, values);
        let mut pickup = Pickup::new(mode, source, gbuf, [MASK_CHANNEL]);
        pickup.mask = true;
        pickup
    }

    /// Evaluate only the source tiles read by this stroke, sharing each tile across its stamps.
    pub fn from_snapshot(mode: PickupMode, snapshot: PickupSnapshot, gbuf: Arc<UvGBuffer>, channels: impl IntoIterator<Item = Channel>) -> Self {
        let mask = matches!(snapshot.target, Some(PaintTarget::Mask(_)));
        let channels = if mask { vec![MASK_CHANNEL] } else { channels.into_iter().collect() };
        let source = Composite::with_size(&channels, gbuf.width, gbuf.height);
        let coverage = matches!(snapshot.target, Some(PaintTarget::Layer(_))).then(|| TileImage::new(gbuf.width, gbuf.height, 1));
        let mut pickup = Self::new(mode, source, gbuf, channels);
        pickup.coverage = coverage;
        pickup.mask = mask;
        pickup.snapshot = Some(Arc::new(snapshot));
        pickup
    }

    /// Only a mask pickup can supply coverage to a mask preview or commit.
    pub fn mask_values(&self) -> Option<&TileImage> {
        self.mask.then(|| self.values.get(&MASK_CHANNEL)).flatten()
    }

    fn load_tiles(&mut self, texels: &[(u32, u32, f32)], shift: [i64; 2]) {
        let Some(snapshot) = &self.snapshot else { return };
        let mut missing = Vec::new();
        let mut previous = None;
        for &(x, y, alpha) in texels {
            let Ok(x) = u32::try_from(i64::from(x).saturating_add(shift[0])) else { continue };
            let Ok(y) = u32::try_from(i64::from(y).saturating_add(shift[1])) else { continue };
            let tile = (x / TILE, y / TILE);
            if previous == Some(tile) || alpha <= 0.0 || !covered(&self.gbuf, x, y) {
                continue;
            }

            previous = Some(tile);
            if self.loaded.insert(tile) {
                missing.push(tile);
            }
        }
        if missing.is_empty() {
            return;
        }

        let Some(inputs) = snapshot.inputs(&self.gbuf) else { return };
        match snapshot.target {
            Some(PaintTarget::Layer(id)) => {
                if let Some(flat) = texturecraft_compose::flatten_layer(&inputs, id, &missing) {
                    self.add_layer_tiles(&flat);
                }
            }
            Some(PaintTarget::Mask(owner)) => {
                if let Some(output) = self.source.channels.get_mut(&MASK_CHANNEL) {
                    texturecraft_compose::eval::mask_values_into(&inputs, owner, &missing, output);
                }
            }
            None => texturecraft_compose::composite_tiles(&inputs, &mut self.source, &missing),
        }
    }

    /// Smudge with symmetry: every copy of the stamp (told apart by its [`StampSource`]) drags
    /// its own trail. A copy reads the texture as it was when the stroke began plus what it
    /// deposited itself, never what another copy deposited, so copies where they overlap (at the
    /// mirror plane) do not smear each other. Their deposits combine according to the brush's
    /// stamp blending mode.
    pub fn isolate_copies(&mut self) {
        self.isolated = true;
    }

    /// Blend one stamp's texels `(x, y, alpha)` (stamp center `center` in texels, `source` the
    /// symmetry copy it belongs to, None for the stroke itself) into the stroke `alpha` and the
    /// carried values. False when nothing was deposited: the first smudge stamp only picks up.
    pub fn stamp(&mut self, alpha: &mut TileImage, texels: &[(u32, u32, f32)], center: [f32; 2], source: Option<StampSource>, blending: StampBlending) -> bool {
        if texels.is_empty() {
            return false;
        }

        let mut lane = if self.isolated && matches!(self.mode, PickupMode::Smudge { .. }) { Some(self.take_lane(source, alpha)) } else { None };
        let (shift, strength, smudge) = match self.mode {
            PickupMode::Clone { offset } => (offset, 1.0, false),
            PickupMode::Smudge { strength } => {
                let prev = match &mut lane {
                    Some(l) => l.prev.replace(center),
                    None => self.prev.replace(center),
                };
                let Some(prev) = prev else { return self.put_back(lane, false) };
                let d = [center[0] - prev[0], center[1] - prev[1]];

                // A jump across a UV seam or lifted cursor has nothing to drag along
                if d[0].hypot(d[1]) > extent(texels) {
                    return self.put_back(lane, false);
                }

                // Nearest-texel pickup avoids smoothing sub-texel stamp spacing
                ([-(d[0].round() as i64), -(d[1].round() as i64)], strength.clamp(0.0, 1.0), true)
            }
        };
        self.load_tiles(texels, shift);
        let (w, h) = (i64::from(self.source.resolution), i64::from(self.source.height));
        self.reads.clear();
        self.read_values.clear();
        for &(x, y, a) in texels {
            // Saturate hostile offsets so the bounds check rejects them without overflow
            let (sx, sy) = (i64::from(x).saturating_add(shift[0]), i64::from(y).saturating_add(shift[1]));
            if !(a > 0.0 && (0..w).contains(&sx) && (0..h).contains(&sy) && covered(&self.gbuf, sx as u32, sy as u32)) {
                continue;
            }

            let (sx, sy) = (sx as u32, sy as u32);
            let a = a * strength * self.coverage.as_ref().map_or(1.0, |c| from_u16(c.get(sx, sy)[0]));
            if a <= 0.0 {
                continue;
            }

            // Each smudge copy reads its own deposits over the original source
            let (seen_alpha, seen_values) = match &lane {
                Some(l) => (&l.alpha, &l.values),
                None => (&*alpha, &self.values),
            };
            let m = if smudge { from_u16(seen_alpha.get(sx, sy)[0]) } else { 0.0 };
            for c in self.values.keys() {
                let base = self.source.value(*c, sx, sy);
                let v = match seen_values.get(c) {
                    Some(img) if m > 0.0 => {
                        let carried = get(img, *c, sx, sy);
                        std::array::from_fn(|k| carried[k] * m + base[k] * (1.0 - m))
                    }
                    _ => base,
                };
                self.read_values.push(v);
            }
            self.reads.push((x, y, a));
        }
        if let Some(l) = &mut lane {
            deposit(&mut l.alpha, &mut l.values, &self.reads, &self.read_values, blending);
        }
        deposit(alpha, &mut self.values, &self.reads, &self.read_values, blending);
        let painted = !self.reads.is_empty();
        self.put_back(lane, painted)
    }

    /// A clone stroke's source for a GPU brush (None for smudge). A pickup evaluating its source
    /// lazily (a mask, or the brush material's fill, which covers every texel it reaches) reads
    /// every covered texel fully; a cloned layer weighs by its coverage.
    pub fn clone_source(&self) -> Option<CloneSource> {
        let PickupMode::Clone { offset } = self.mode else { return None };
        let coverage = if self.snapshot.is_some() { None } else { self.coverage.clone() };
        Some(CloneSource { offset, coverage })
    }

    /// Clone on a GPU brush: the device paints the stroke alpha (weighed by [`Pickup::clone_source`]),
    /// and the carried values of the destination `tiles` are the source's values at the offset,
    /// what [`Pickup::stamp`] deposits wherever it reads. The same values go to
    /// [`Pickup::carried_paint`] for the live compositor. Smudge carries nothing here.
    pub fn fill_clone(&mut self, tiles: impl IntoIterator<Item = (u32, u32)>) {
        let PickupMode::Clone { offset } = self.mode else { return };
        let (w, h) = (i64::from(self.source.resolution), i64::from(self.source.height));
        let mut texels = Vec::with_capacity(TILE_AREA);
        let mut reads = Vec::with_capacity(TILE_AREA);
        for (tile_x, tile_y) in tiles {
            if self.carried_paint.values().next().is_some_and(|paint| paint.is_allocated(tile_x, tile_y)) {
                continue;
            }

            texels.clear();
            texels.extend((0..TILE_AREA as u32).map(|index| (tile_x * TILE + index % TILE, tile_y * TILE + index / TILE, 1.0)));
            self.load_tiles(&texels, offset);

            // The texels of the tile whose source is read, with their source texel
            reads.clear();
            for (index, &(x, y, _)) in texels.iter().enumerate() {
                let (sx, sy) = (i64::from(x).saturating_add(offset[0]), i64::from(y).saturating_add(offset[1]));
                if !((0..w).contains(&sx) && (0..h).contains(&sy) && covered(&self.gbuf, sx as u32, sy as u32)) {
                    continue;
                }

                let (sx, sy) = (sx as u32, sy as u32);
                if self.coverage.as_ref().is_none_or(|coverage| coverage.get(sx, sy)[0] != 0) {
                    reads.push((index, sx, sy));
                }
            }

            // One tile per channel; a tile whose source has nothing to read is still done
            for (channel, image) in &mut self.values {
                let (components, kind) = (channel.components(), channel.kind());
                let paint = self.carried_paint.entry(*channel).or_insert_with(|| TileImage::new(image.width(), image.height(), components + 1));
                let Some(paint_tile) = paint.tile_mut(tile_x, tile_y, &[]) else { continue };
                if reads.is_empty() {
                    continue;
                }

                let Some(value_tile) = image.tile_mut(tile_x, tile_y, &[]) else { continue };
                for &(index, sx, sy) in &reads {
                    let value = self.source.value(*channel, sx, sy);
                    for (component, &v) in value.iter().take(components).enumerate() {
                        let encoded = enc(kind, v);
                        value_tile[index * components + component] = encoded;
                        paint_tile[index * (components + 1) + component] = encoded;
                    }
                    paint_tile[index * (components + 1) + components] = u16::MAX;
                }
            }
        }
    }

    /// A smudge stroke's source for a GPU brush; None for a clone. The document's composite or a
    /// mask's values evaluated lazily are composited by the GPU from their snapshot.
    pub fn smudge_source(&self) -> Option<SmudgeSource> {
        let PickupMode::Smudge { strength } = self.mode else { return None };
        let Some(snapshot) = &self.snapshot else { return self.loaded_smudge_source(strength) };
        if matches!(snapshot.target, Some(PaintTarget::Layer(_))) {
            return None;
        }

        let channels = self.values.iter().map(|(channel, image)| (*channel, TileImage::new(image.width(), image.height(), channel.components()))).collect();
        Some(SmudgeSource { strength: strength.clamp(0.0, 1.0), isolated: self.isolated, channels, composited: Some(snapshot.clone()) })
    }

    /// Whether the pickup evaluates the document's composite lazily from its snapshot
    pub fn composites_lazily(&self) -> bool {
        self.snapshot.as_ref().is_some_and(|snapshot| snapshot.target.is_none())
    }

    /// A pickup evaluating the document's composite lazily reads `whole` (the composite of every
    /// covered tile) instead: a smudge whose source the GPU compositor does not write.
    pub fn read_whole(&mut self, whole: Composite) {
        if self.composites_lazily() {
            self.source = whole;
            self.snapshot = None;
            self.loaded.clear();
        }
    }

    /// A pickup evaluating a mask's values lazily evaluates every covered tile now: a smudge whose
    /// source the GPU compositor does not write reads them whole.
    pub fn evaluate_mask_whole(&mut self) {
        let Some(snapshot) = &self.snapshot else { return };
        let Some(PaintTarget::Mask(owner)) = snapshot.target else { return };
        let missing: Vec<(u32, u32)> = covered_tiles(&self.gbuf).into_iter().filter(|tile| !self.loaded.contains(tile)).collect();
        if !missing.is_empty()
            && let Some(inputs) = snapshot.inputs(&self.gbuf)
            && let Some(output) = self.source.channels.get_mut(&MASK_CHANNEL)
        {
            texturecraft_compose::eval::mask_values_into(&inputs, owner, &missing, output);
        }
        self.snapshot = None;
        self.loaded.clear();
    }

    /// The smudge source from the values loaded so far, every tile with covered texels present
    fn loaded_smudge_source(&self, strength: f32) -> Option<SmudgeSource> {
        let tiles = covered_tiles(&self.gbuf);
        let channels = self
            .values
            .keys()
            .map(|channel| {
                let (components, kind) = (channel.components(), channel.kind());
                let mut image = self
                    .source
                    .channels
                    .get(channel)
                    .filter(|image| image.comps() == components)
                    .cloned()
                    .unwrap_or_else(|| TileImage::new(self.source.resolution, self.source.height, components));
                let default: Vec<u16> = channel.default_value().iter().take(components).map(|value| enc(kind, *value)).collect();
                let default_tile = Arc::new(default.iter().copied().cycle().take(TILE_AREA * components).collect::<Vec<u16>>());
                for &(tile_x, tile_y) in &tiles {
                    if !image.is_allocated(tile_x, tile_y) {
                        image.set_tile(tile_x, tile_y, Some(default_tile.clone()));
                    }
                }
                (*channel, image)
            })
            .collect();
        Some(SmudgeSource { strength: strength.clamp(0.0, 1.0), isolated: self.isolated, channels, composited: None })
    }

    /// A GPU smudge's carried values of some tiles (straight, encoded) with the stroke `alpha`
    /// there: kept in [`Pickup::values`] for the commit and, with full coverage wherever the
    /// stroke has alpha, in [`Pickup::carried_paint`] for the live compositor.
    pub fn carry_device_values(&mut self, alpha: &TileImage, values: BTreeMap<Channel, TileImage>) {
        for (channel, carried) in values {
            let Some(image) = self.values.get_mut(&channel) else { continue };
            let components = channel.components();
            if carried.comps() != components {
                continue;
            }

            let paint = self.carried_paint.entry(channel).or_insert_with(|| TileImage::new(image.width(), image.height(), components + 1));
            for (tile_x, tile_y) in carried.allocated() {
                let Some(data) = carried.tile_handle(tile_x, tile_y) else { continue };
                image.set_tile(tile_x, tile_y, Some(data.clone()));
                let coverage = alpha.tile(tile_x, tile_y);
                let Some(paint_tile) = paint.tile_mut(tile_x, tile_y, &[]) else { continue };
                for (index, texel) in data.chunks_exact(components).enumerate() {
                    let covered = coverage.and_then(|tile| tile.get(index)).is_some_and(|a| *a != 0);
                    let out = &mut paint_tile[index * (components + 1)..][..components + 1];
                    out[..components].copy_from_slice(texel);
                    out[components] = if covered { u16::MAX } else { 0 };
                }
            }
        }
    }

    /// Continue a GPU smudge on the CPU from its `lanes` ([`SmudgeLane`]); the carried values
    /// themselves were kept by [`Pickup::carry_device_values`].
    pub fn resume_smudge(&mut self, lanes: Vec<SmudgeLane>) {
        if !self.isolated {
            self.prev = lanes.into_iter().next().and_then(|lane| lane.previous);
            return;
        }

        self.lanes = lanes
            .into_iter()
            .map(|lane| {
                let (alpha, values) = lane.carried.unwrap_or_else(|| (TileImage::new(self.source.resolution, self.source.height, 1), BTreeMap::new()));
                let values = self
                    .values
                    .iter()
                    .map(|(channel, image)| {
                        let carried = values.get(channel).cloned().unwrap_or_else(|| TileImage::new(image.width(), image.height(), channel.components()));
                        (*channel, carried)
                    })
                    .collect();
                Lane { source: lane.source, prev: lane.previous, alpha, values }
            })
            .collect();
    }

    /// The values [`Pickup::fill_clone`] carried, as paint images (straight values, then a full
    /// coverage component where the source is read).
    pub fn carried_paint(&self) -> &BTreeMap<Channel, TileImage> {
        &self.carried_paint
    }

    /// Actual deposits of the last successful stamp, in footprint order.
    pub(crate) fn deposits(&self) -> &[(u32, u32, f32)] {
        &self.reads
    }

    /// The lane of the copy `source`, started when the copy first stamps.
    fn take_lane(&mut self, source: Option<StampSource>, alpha: &TileImage) -> Lane {
        match self.lanes.iter().position(|l| l.source == source) {
            Some(i) => self.lanes.swap_remove(i),
            None => {
                let values = self.values.iter().map(|(c, img)| (*c, TileImage::new(img.width(), img.height(), c.components()))).collect();
                Lane { source, prev: None, alpha: TileImage::new(alpha.width(), alpha.height(), 1), values }
            }
        }
    }

    fn put_back(&mut self, lane: Option<Lane>, painted: bool) -> bool {
        self.lanes.extend(lane);
        painted
    }
}

/// Tiles with texels on the UV islands, the only ones a smudge reads
fn covered_tiles(gbuf: &UvGBuffer) -> Vec<(u32, u32)> {
    let (tiles_x, tiles_y) = (gbuf.width.div_ceil(TILE), gbuf.height.div_ceil(TILE));
    let mut covered = vec![false; (tiles_x * tiles_y) as usize];
    for (texel, triangle) in gbuf.tri.iter().enumerate() {
        if *triangle != NO_TRI {
            let (x, y) = (texel as u32 % gbuf.width, texel as u32 / gbuf.width);
            covered[((y / TILE) * tiles_x + x / TILE) as usize] = true;
        }
    }
    covered.iter().enumerate().filter(|(_, covered)| **covered).map(|(index, _)| (index as u32 % tiles_x, index as u32 / tiles_x)).collect()
}

fn covered(gbuf: &UvGBuffer, x: u32, y: u32) -> bool {
    if x >= gbuf.width || y >= gbuf.height {
        return false;
    }

    let i = u64::from(y) * u64::from(gbuf.width) + u64::from(x);
    usize::try_from(i).ok().and_then(|i| gbuf.tri.get(i)).is_some_and(|t| *t != NO_TRI)
}

/// Lower bound when normalizing a nearly transparent pickup
const MIN_BLEND_WEIGHT: f32 = 1e-6;

/// Blend the texels `reads` `(x, y, alpha)` with their `read_values` (one entry per channel of
/// `values`, in order) into `alpha` and `values`.
fn deposit(alpha: &mut TileImage, values: &mut BTreeMap<Channel, TileImage>, reads: &[(u32, u32, f32)], read_values: &[[f32; 3]], blending: StampBlending) {
    let channel_count = values.len();
    for (texel_index, &(x, y, coverage)) in reads.iter().enumerate() {
        let old_coverage = from_u16(alpha.get(x, y)[0]);
        let (previous, stamp) = blending.weights(old_coverage, coverage);
        let weight = previous + stamp;
        let denominator = weight.max(MIN_BLEND_WEIGHT);

        for (channel_index, (channel, image)) in values.iter_mut().enumerate() {
            let Some(source) = read_values.get(texel_index * channel_count + channel_index) else { continue };
            let destination = get(image, *channel, x, y);
            put(image, *channel, x, y, std::array::from_fn(|component| (source[component] * stamp + destination[component] * previous) / denominator));
        }
        alpha.set(x, y, &[to_u16(weight)]);
    }
}

/// Largest side of a stamp's texel bounding box.
fn extent(texels: &[(u32, u32, f32)]) -> f32 {
    let (mut lo, mut hi) = ([u32::MAX; 2], [0u32; 2]);
    for &(x, y, _) in texels {
        lo = [lo[0].min(x), lo[1].min(y)];
        hi = [hi[0].max(x), hi[1].max(y)];
    }
    hi[0].saturating_sub(lo[0]).max(hi[1].saturating_sub(lo[1])) as f32 + 1.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use texturecraft_geom::primitives;
    use texturecraft_texel::{TILE, to_u16};

    /// A 64² plane (fully covered) whose roughness is `f(x)`.
    fn setup(f: impl Fn(u32) -> f32) -> (Composite, Arc<UvGBuffer>) {
        let m = primitives::plane(2.0, 4);
        let g = Arc::new(UvGBuffer::new(&m, 0, TILE, TILE));
        let mut c = Composite::new(&[Channel::Roughness], TILE);
        if let Some(img) = c.channels.get_mut(&Channel::Roughness) {
            for y in 0..TILE {
                for x in 0..TILE {
                    img.set(x, y, &[to_u16(f(x))]);
                }
            }
        }
        (c, g)
    }

    fn disc(cx: u32, cy: u32, r: u32) -> Vec<(u32, u32, f32)> {
        let mut v = Vec::new();
        for y in cy - r..=cy + r {
            for x in cx - r..=cx + r {
                if (x.abs_diff(cx).pow(2) + y.abs_diff(cy).pow(2)) <= r * r {
                    v.push((x, y, 1.0));
                }
            }
        }
        v
    }

    #[test]
    fn lazy_pickups_only_evaluate_the_shifted_tiles_the_stroke_reads() {
        use texturecraft_core::{Fill, Layer, LayerKind, Mask, MaskBackground, Project, Source, TextureSet};

        let size = 4 * TILE;
        let mesh = Arc::new(primitives::plane(2.0, 4));
        let gbuf = Arc::new(UvGBuffer::new(&mesh, 0, size, size));
        let mut project = Project::new("test", "builtin:plane");
        project.texture_sets.push(TextureSet::new("Set", 0, size));
        let id = project.alloc_id();
        let fill = Fill {
            sources: [(Channel::Roughness, Source::Uniform([0.25; 3]))].into(),
            projection: Default::default(),
            sampling: Default::default(),
            link: None,
            material: None,
        };
        let mut layer = Layer::new(id, "fill", LayerKind::Fill(fill), &[Channel::Roughness]);
        layer.mask = Some(Mask::new(MaskBackground::White));
        project.insert_layer(0, layer, None, false).unwrap();

        for (target, expected) in [(Some(PaintTarget::Layer(id)), 0.25), (Some(PaintTarget::Mask(id)), 1.0), (None, 0.25)] {
            let snapshot = PickupSnapshot {
                project: project.clone(),
                ts: 0,
                target,
                mesh: mesh.clone(),
                bounds: mesh.bounds(),
                pixels: Default::default(),
                baked: Default::default(),
                images: Default::default(),
            };
            let mut pickup = Pickup::from_snapshot(PickupMode::Clone { offset: [i64::from(TILE), 0] }, snapshot, gbuf.clone(), [Channel::Roughness]);
            let mut alpha = TileImage::new(size, size, 1);

            assert!(pickup.loaded.is_empty());

            for x in [8, 12, TILE + 8] {
                assert!(pickup.stamp(&mut alpha, &[(x, 8, 1.0)], [x as f32, 8.0], None, StampBlending::Normal));
                let image = &pickup.values[&Channel::Roughness];
                assert!((from_u16(image.get(x, 8)[0]) - expected).abs() < 1e-4);
                assert_eq!(pickup.mask_values().is_some(), matches!(target, Some(PaintTarget::Mask(_))));
            }

            assert_eq!(pickup.loaded, [(1, 0), (2, 0)].into());
            assert_eq!(pickup.source.channels[&Channel::Roughness].allocated_count(), 2);
        }
    }

    #[test]
    fn clone_copies_values_from_the_offset() {
        let (c, g) = setup(|x| if x < 32 { 0.9 } else { 0.1 });
        let mut p = Pickup::new(PickupMode::Clone { offset: [-30, 0] }, c, g, [Channel::Roughness]);
        let mut alpha = TileImage::new(TILE, TILE, 1);
        assert!(p.stamp(&mut alpha, &disc(45, 32, 4), [45.0, 32.0], None, StampBlending::Normal));
        let v = get(&p.values[&Channel::Roughness], Channel::Roughness, 45, 32);
        assert!((v[0] - 0.9).abs() < 1e-3, "{v:?}");
        assert!(from_u16(alpha.get(45, 32)[0]) > 0.99);

        // Sources outside the image are skipped
        assert!(!p.stamp(&mut alpha, &disc(5, 5, 2), [5.0, 5.0], None, StampBlending::Normal));
    }

    #[test]
    fn clone_skips_offsets_outside_the_coordinate_range() {
        for offset in [[i64::MAX, 0], [0, i64::MAX], [i64::MIN, 0], [0, i64::MIN]] {
            let (composite, gbuf) = setup(|_| 0.5);
            let mut pickup = Pickup::new(PickupMode::Clone { offset }, composite, gbuf, [Channel::Roughness]);
            let mut alpha = TileImage::new(TILE, TILE, 1);

            let painted = pickup.stamp(&mut alpha, &[(1, 1, 1.0)], [1.0, 1.0], None, StampBlending::Normal);

            assert!(!painted);
            assert_eq!(alpha.allocated_count(), 0);
            assert_eq!(pickup.values[&Channel::Roughness].allocated_count(), 0);
        }
    }

    #[test]
    fn layer_clones_copy_only_where_the_layer_has_paint() {
        let (_, g) = setup(|_| 0.0);

        // The layer has roughness 0.8 at half coverage on its left half
        let mut data = vec![0u16; TILE_AREA * 2];
        for y in 0..TILE {
            for x in 0..TILE / 2 {
                let o = (y * TILE + x) as usize * 2;
                data[o] = to_u16(0.4);
                data[o + 1] = to_u16(0.5);
            }
        }
        let flat = vec![(Channel::Roughness, (0, 0), data)];
        let mut p = Pickup::from_layer(PickupMode::Clone { offset: [-30, 0] }, &flat, (TILE, TILE), g.clone(), [Channel::Roughness]);
        let mut alpha = TileImage::new(TILE, TILE, 1);
        assert!(p.stamp(&mut alpha, &disc(45, 32, 3), [45.0, 32.0], None, StampBlending::Normal));
        let v = get(&p.values[&Channel::Roughness], Channel::Roughness, 45, 32)[0];
        assert!((v - 0.8).abs() < 1e-3, "straight value: {v}");
        assert!((from_u16(alpha.get(45, 32)[0]) - 0.5).abs() < 1e-3, "the layer's coverage scales the stroke");

        // Reading the layer's empty right half deposits nothing
        let mut q = Pickup::from_layer(PickupMode::Clone { offset: [30, 0] }, &flat, (TILE, TILE), g, [Channel::Roughness]);
        assert!(!q.stamp(&mut TileImage::new(TILE, TILE, 1), &disc(20, 32, 3), [20.0, 32.0], None, StampBlending::Normal), "the source is the empty half");
    }

    #[test]
    fn smudge_drags_values_along_the_stroke() {
        let (c, g) = setup(|x| if x < 20 { 1.0 } else { 0.0 });
        let mut p = Pickup::new(PickupMode::Smudge { strength: 1.0 }, c, g, [Channel::Roughness]);
        let mut alpha = TileImage::new(TILE, TILE, 1);
        assert!(!p.stamp(&mut alpha, &disc(18, 32, 5), [18.0, 32.0], None, StampBlending::Normal), "the first stamp only picks up");
        for cx in 20..30 {
            p.stamp(&mut alpha, &disc(cx, 32, 5), [cx as f32, 32.0], None, StampBlending::Normal);
        }
        let v = get(&p.values[&Channel::Roughness], Channel::Roughness, 30, 32)[0];
        assert!(v > 0.5 && from_u16(alpha.get(30, 32)[0]) > 0.99, "white dragged to the right: {v}");

        // A jump larger than the stamp deposits nothing
        assert!(!p.stamp(&mut alpha, &disc(50, 10, 3), [50.0, 10.0], None, StampBlending::Normal));
    }

    /// Two copies smudging through the same texels: copy B drags exactly what it would alone.
    #[test]
    fn mirrored_smudge_copies_do_not_feed_each_other() {
        use texturecraft_geom::glam::{Mat3, Vec3};
        let source = |x: f32| Some(StampSource { origin: Vec3::ZERO, to_source: Mat3::from_diagonal(Vec3::new(x, 1.0, 1.0)) });
        let (a, b) = (source(1.0), source(-1.0));
        let smudge = || {
            let (c, g) = setup(|x| if x < 20 { 1.0 } else { 0.0 });
            Pickup::new(PickupMode::Smudge { strength: 1.0 }, c, g, [Channel::Roughness])
        };

        // A drags white right along row 32 while B drags left through the same texels
        let (mut alone, mut isolated) = (smudge(), smudge());
        isolated.isolate_copies();
        let (mut alpha_alone, mut alpha_isolated) = (TileImage::new(TILE, TILE, 1), TileImage::new(TILE, TILE, 1));
        for i in 0..24 {
            let (xa, xb) = (18.0 + i as f32, 46.0 - i as f32);
            for (pickup, alpha, copies) in [(&mut isolated, &mut alpha_isolated, true), (&mut alone, &mut alpha_alone, false)] {
                if copies {
                    pickup.stamp(alpha, &disc(xa as u32, 32, 5), [xa, 32.0], a, StampBlending::Normal);
                }
                pickup.stamp(alpha, &disc(xb as u32, 32, 5), [xb, 32.0], b, StampBlending::Normal);
            }
        }
        let lane_b = isolated.lanes.iter().find(|l| l.source == b).expect("copy B has its lane");
        let (mut stroke_differs, mut lane_differs) = (false, false);
        for x in 14..52 {
            let alone_value = get(&alone.values[&Channel::Roughness], Channel::Roughness, x, 32)[0];
            lane_differs |= (get(&lane_b.values[&Channel::Roughness], Channel::Roughness, x, 32)[0] - alone_value).abs() > 1e-4;
            stroke_differs |= (get(&isolated.values[&Channel::Roughness], Channel::Roughness, x, 32)[0] - alone_value).abs() > 1e-4;
        }
        assert!(!lane_differs, "copy B drags what it would drag alone");
        assert!(stroke_differs, "the stroke shows both copies where they overlap");
    }
}
