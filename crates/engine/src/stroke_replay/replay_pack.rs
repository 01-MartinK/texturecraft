//! The binary form of a replay archive. The operations stay JSON, with each brush and view stored once and named by
//! index; their dabs and samples, nearly all of the data, are packed as little-endian numbers after it.
//!
//! A world dab keeps its center and radius as `f32`, its normal octahedron-encoded in two `u16` and its turn about the
//! normal as one `u16` (both well under a texel at 8K). Its bitangent is `normal × tangent`, as the brush makes it.
//! Flow, hardness, depth and seed are stored once per stroke when every dab shares them (seeds counting up), else per dab.
//!
//! Layout: `TCSR`, the JSON length as `u64`, the JSON (`PackedArchive`), then the packed numbers.

use std::{collections::BTreeMap, f32::consts::TAU};

use serde::{Deserialize, Serialize};
use texturecraft_core::Channel;
use texturecraft_geom::glam::{Vec2, Vec3};
use texturecraft_paint::{BrushSettings, Stamp};

use super::{ArchivedTarget, PaintPlacement, RecordedPaint, RecordedUvDab, ReplayArchive, WorldPaint};
use crate::stroke_view::StrokeView;

const MAGIC: &[u8; 4] = b"TCSR";
const SAMPLE_BYTES: usize = 12;
const UV_DAB_BYTES: usize = 16;
const WORLD_DAB_BYTES: usize = 22;

/// Where a list lives among the packed numbers: the byte offset of its first item and how many items there are.
#[derive(Clone, Copy, Serialize, Deserialize)]
struct Span {
    at: u64,
    count: u64,
}

/// A value every dab of a stroke shares, or the span of one value per dab.
#[derive(Clone, Copy, Serialize, Deserialize)]
enum PerDab {
    Same(f32),
    Each(Span),
}

/// The seeds of a stroke's dabs: counting up from `Counting`, or one per dab.
#[derive(Clone, Copy, Serialize, Deserialize)]
enum Seeds {
    Counting(u32),
    Each(Span),
}

#[derive(Serialize, Deserialize)]
struct DabShared {
    flow: PerDab,
    hardness: PerDab,
    depth: PerDab,
    seeds: Seeds,
}

#[derive(Serialize, Deserialize)]
enum PackedPlacement {
    Uv { samples: Span, dabs: Option<(Span, DabShared)> },
    World { view: usize, dabs: Span, shared: DabShared, material: usize },
}

#[derive(Serialize, Deserialize)]
pub(super) struct PackedPaint {
    brush: usize,
    placement: PackedPlacement,
    values: BTreeMap<Channel, [f32; 3]>,
    mask_value: f32,
    erase: bool,
}

#[derive(Serialize, Deserialize)]
struct PackedArchive {
    version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    world_mesh: Option<u64>,
    brushes: Vec<BrushSettings>,
    views: Vec<StrokeView>,
    targets: Vec<ArchivedTarget<PackedPaint>>,
}

/// One dab's flow, hardness, depth and seed.
type DabValues = (f32, f32, f32, u32);

/// Collects the brushes, views and packed numbers of every operation of one archive.
#[derive(Default)]
pub(super) struct Packer {
    brushes: Vec<BrushSettings>,
    views: Vec<StrokeView>,
    blob: Vec<u8>,
}

impl Packer {
    pub(super) fn pack(&mut self, paint: &RecordedPaint) -> PackedPaint {
        let placement = match &paint.placement {
            PaintPlacement::Uv { samples, dabs } => PackedPlacement::Uv {
                samples: self.span(samples.len(), |blob| samples.iter().flatten().for_each(|value| put_f32(blob, *value))),
                dabs: dabs.as_ref().map(|dabs| {
                    let span = self.span(dabs.len(), |blob| {
                        for RecordedUvDab([u, v, radius, angle, _, _], _) in dabs {
                            [u, v, radius, angle].into_iter().for_each(|value| put_f32(blob, *value));
                        }
                    });
                    let values: Vec<DabValues> = dabs.iter().map(|RecordedUvDab([.., flow, hardness], seed)| (*flow, *hardness, 0.0, *seed)).collect();
                    (span, self.shared(&values))
                }),
            },
            PaintPlacement::World { world } => {
                let view = index_of(&mut self.views, &world.view);
                let dabs = self.span(world.dabs.len(), |blob| world.dabs.iter().for_each(|stamp| put_world_dab(blob, stamp)));
                let values: Vec<DabValues> = world.dabs.iter().map(|stamp| (stamp.flow, stamp.hardness, stamp.depth, stamp.seed)).collect();
                PackedPlacement::World { view, dabs, shared: self.shared(&values), material: world.material }
            }
        };
        let brush = index_of(&mut self.brushes, &paint.settings);
        PackedPaint { brush, placement, values: paint.values.clone(), mask_value: paint.mask_value, erase: paint.erase }
    }

    fn span(&mut self, count: usize, write: impl FnOnce(&mut Vec<u8>)) -> Span {
        let at = self.blob.len() as u64;
        write(&mut self.blob);
        Span { at, count: count as u64 }
    }

    /// Flow, hardness, depth and seed of each dab, kept once when they do not change along the stroke.
    fn shared(&mut self, dabs: &[DabValues]) -> DabShared {
        let mut floats = |pick: fn(&DabValues) -> f32| {
            let first = dabs.first().map(pick).unwrap_or_default();
            if dabs.iter().all(|dab| pick(dab).to_bits() == first.to_bits()) {
                PerDab::Same(first)
            } else {
                PerDab::Each(self.span(dabs.len(), |blob| dabs.iter().for_each(|dab| put_f32(blob, pick(dab)))))
            }
        };
        let (flow, hardness, depth) = (floats(|dab| dab.0), floats(|dab| dab.1), floats(|dab| dab.2));

        let first = dabs.first().map_or(0, |dab| dab.3);
        let seeds = if dabs.iter().enumerate().all(|(index, dab)| dab.3 == first.wrapping_add(index as u32)) {
            Seeds::Counting(first)
        } else {
            Seeds::Each(self.span(dabs.len(), |blob| dabs.iter().for_each(|dab| blob.extend(dab.3.to_le_bytes()))))
        };
        DabShared { flow, hardness, depth, seeds }
    }

    /// The archive file: header, JSON, packed numbers.
    pub(super) fn finish(self, version: u32, world_mesh: Option<u64>, targets: Vec<ArchivedTarget<PackedPaint>>) -> Result<Vec<u8>, serde_json::Error> {
        let archive = PackedArchive { version, world_mesh, brushes: self.brushes, views: self.views, targets };
        let json = serde_json::to_vec(&archive)?;
        let mut out = Vec::with_capacity(MAGIC.len() + 8 + json.len() + self.blob.len());
        out.extend(MAGIC);
        out.extend((json.len() as u64).to_le_bytes());
        out.extend(json);
        out.extend(self.blob);
        Ok(out)
    }
}

fn index_of<T: Clone + PartialEq>(table: &mut Vec<T>, value: &T) -> usize {
    table.iter().position(|known| known == value).unwrap_or_else(|| {
        table.push(value.clone());
        table.len() - 1
    })
}

/// Whether the bytes are a packed archive rather than the older all-JSON one.
pub(super) fn is_packed(bytes: &[u8]) -> bool {
    bytes.starts_with(MAGIC)
}

/// Read a packed archive back into operations; `None` when it is cut short or does not fit together.
pub(super) fn unpack(bytes: &[u8]) -> Option<ReplayArchive<RecordedPaint>> {
    let rest = bytes.strip_prefix(MAGIC)?;
    let (length, rest) = rest.split_first_chunk::<8>()?;
    let (json, blob) = rest.split_at_checked(usize::try_from(u64::from_le_bytes(*length)).ok()?)?;
    let archive: PackedArchive = serde_json::from_slice(json).ok()?;
    let targets = archive
        .targets
        .into_iter()
        .map(|target| {
            let operations =
                target.operations.into_iter().map(|paint| unpack_paint(paint, &archive.brushes, &archive.views, blob)).collect::<Option<Vec<_>>>()?;
            Some(ArchivedTarget { target: target.target, raster: target.raster, operations })
        })
        .collect::<Option<Vec<_>>>()?;
    Some(ReplayArchive { version: archive.version, world_mesh: archive.world_mesh, targets })
}

fn unpack_paint(paint: PackedPaint, brushes: &[BrushSettings], views: &[StrokeView], blob: &[u8]) -> Option<RecordedPaint> {
    let placement = match paint.placement {
        PackedPlacement::Uv { samples, dabs } => PaintPlacement::Uv {
            samples: items(blob, samples, SAMPLE_BYTES, |reader| Some([reader.f32()?, reader.f32()?, reader.f32()?]))?,
            dabs: match dabs {
                Some((span, shared)) => {
                    let shared = SharedValues::read(&shared, span.count, blob)?;
                    let mut index = 0;
                    Some(items(blob, span, UV_DAB_BYTES, |reader| {
                        let (flow, hardness, _, seed) = shared.at(index);
                        index += 1;
                        Some(RecordedUvDab([reader.f32()?, reader.f32()?, reader.f32()?, reader.f32()?, flow, hardness], seed))
                    })?)
                }
                None => None,
            },
        },
        PackedPlacement::World { view, dabs, shared, material } => {
            let shared = SharedValues::read(&shared, dabs.count, blob)?;
            let mut index = 0;
            let dabs = items(blob, dabs, WORLD_DAB_BYTES, |reader| {
                let values = shared.at(index);
                index += 1;
                reader.world_dab(values)
            })?;
            PaintPlacement::World { world: WorldPaint { view: views.get(view)?.clone(), dabs, material } }
        }
    };
    let settings = brushes.get(paint.brush)?.clone();
    Some(RecordedPaint { settings, placement, values: paint.values, mask_value: paint.mask_value, erase: paint.erase })
}

/// A stroke's flow, hardness, depth and seed, read for each dab.
struct SharedValues {
    flow: Floats,
    hardness: Floats,
    depth: Floats,
    seeds: SeedValues,
}

enum Floats {
    Same(f32),
    Each(Vec<f32>),
}

enum SeedValues {
    Counting(u32),
    Each(Vec<u32>),
}

impl SharedValues {
    fn read(shared: &DabShared, count: u64, blob: &[u8]) -> Option<Self> {
        let floats = |values: PerDab| match values {
            PerDab::Same(value) => Some(Floats::Same(value)),
            PerDab::Each(span) => (span.count == count).then(|| items(blob, span, 4, |reader| reader.f32())).flatten().map(Floats::Each),
        };
        let seeds = match shared.seeds {
            Seeds::Counting(first) => SeedValues::Counting(first),
            Seeds::Each(span) => SeedValues::Each((span.count == count).then(|| items(blob, span, 4, |reader| reader.u32())).flatten()?),
        };
        Some(Self { flow: floats(shared.flow)?, hardness: floats(shared.hardness)?, depth: floats(shared.depth)?, seeds })
    }

    /// The counts were checked against the dab count in `read`.
    fn at(&self, index: usize) -> DabValues {
        let float = |values: &Floats| match values {
            Floats::Same(value) => *value,
            Floats::Each(values) => values.get(index).copied().unwrap_or_default(),
        };
        let seed = match &self.seeds {
            SeedValues::Counting(first) => first.wrapping_add(index as u32),
            SeedValues::Each(seeds) => seeds.get(index).copied().unwrap_or_default(),
        };
        (float(&self.flow), float(&self.hardness), float(&self.depth), seed)
    }
}

/// `span.count` items read in turn from `span.at`. The list cannot be longer than the bytes left.
fn items<T>(blob: &[u8], span: Span, least_bytes: usize, mut read: impl FnMut(&mut Reader<'_>) -> Option<T>) -> Option<Vec<T>> {
    let mut reader = Reader { rest: blob.get(usize::try_from(span.at).ok()?..)? };
    let count = usize::try_from(span.count).ok().filter(|count| *count <= reader.rest.len() / least_bytes)?;
    (0..count).map(|_| read(&mut reader)).collect()
}

struct Reader<'a> {
    rest: &'a [u8],
}

impl Reader<'_> {
    fn bytes<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (bytes, rest) = self.rest.split_first_chunk::<N>()?;
        self.rest = rest;
        Some(*bytes)
    }

    fn f32(&mut self) -> Option<f32> {
        self.bytes().map(f32::from_le_bytes)
    }

    fn u32(&mut self) -> Option<u32> {
        self.bytes().map(u32::from_le_bytes)
    }

    fn u16(&mut self) -> Option<u16> {
        self.bytes().map(u16::from_le_bytes)
    }

    fn world_dab(&mut self, (flow, hardness, depth, seed): DabValues) -> Option<Stamp> {
        let center = Vec3::new(self.f32()?, self.f32()?, self.f32()?);
        let radius = self.f32()?;
        let normal = octahedron_decode([self.u16()?, self.u16()?]);
        let tangent = tangent_from_turn(normal, self.u16()?);
        Some(Stamp { center, normal, tangent, bitangent: normal.cross(tangent), radius, flow, hardness, depth, seed, source: None })
    }
}

fn put_f32(blob: &mut Vec<u8>, value: f32) {
    blob.extend(value.to_le_bytes());
}

fn put_world_dab(blob: &mut Vec<u8>, stamp: &Stamp) {
    [stamp.center.x, stamp.center.y, stamp.center.z, stamp.radius].into_iter().for_each(|value| put_f32(blob, value));
    let encoded = octahedron_encode(stamp.normal);
    encoded.into_iter().for_each(|value| blob.extend(value.to_le_bytes()));

    // The turn is measured against the normal as it reads back, so the tangent comes back perpendicular to it
    let (first, second) = octahedron_decode(encoded).any_orthonormal_pair();
    let turn = stamp.tangent.dot(second).atan2(stamp.tangent.dot(first));
    blob.extend(unit_to_u16(turn / TAU + 0.5).to_le_bytes());
}

fn tangent_from_turn(normal: Vec3, turn: u16) -> Vec3 {
    let (first, second) = normal.any_orthonormal_pair();
    let angle = (f32::from(turn) / f32::from(u16::MAX) - 0.5) * TAU;
    first * angle.cos() + second * angle.sin()
}

fn unit_to_u16(value: f32) -> u16 {
    (value.clamp(0.0, 1.0) * f32::from(u16::MAX)).round() as u16
}

/// A unit vector on the octahedron folded into the square, as two `u16`.
fn octahedron_encode(normal: Vec3) -> [u16; 2] {
    let normal = normal / (normal.x.abs() + normal.y.abs() + normal.z.abs()).max(f32::MIN_POSITIVE);
    let folded = if normal.z >= 0.0 {
        Vec2::new(normal.x, normal.y)
    } else {
        Vec2::new((1.0 - normal.y.abs()) * normal.x.signum(), (1.0 - normal.x.abs()) * normal.y.signum())
    };
    [unit_to_u16(folded.x * 0.5 + 0.5), unit_to_u16(folded.y * 0.5 + 0.5)]
}

fn octahedron_decode([x, y]: [u16; 2]) -> Vec3 {
    let x = f32::from(x) / f32::from(u16::MAX) * 2.0 - 1.0;
    let y = f32::from(y) / f32::from(u16::MAX) * 2.0 - 1.0;
    let z = 1.0 - x.abs() - y.abs();
    let fold = (-z).max(0.0);
    let x = x - fold * x.signum();
    let y = y - fold * y.signum();
    Vec3::new(x, y, z).normalize_or(Vec3::Z)
}
