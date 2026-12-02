//! The binary form of a replay archive. The operations stay JSON, with each brush and view stored once and named by
//! index; their dabs and samples, nearly all of the data, are packed as little-endian numbers after it.
//!
//! A world dab keeps its center and radius as `f32`, its normal octahedron-encoded in two `u16` and its turn about the
//! normal as one `u16` (both well under a texel at 8K). Its bitangent is `normal × tangent`, as the brush makes it.
//! Flow, hardness, depth and seed are stored once per stroke when every dab shares them (seeds counting up), else per dab.
//!
//! Layout: `TCSR`, the JSON length as `u64`, the JSON (`PackedArchive`), then the packed numbers.

mod dab_shared;
mod floats;
mod packed_archive;
mod packed_paint;
mod packed_placement;
mod packer;
mod per_dab;
mod reader;
mod seed_values;
mod seeds;
mod shared_values;
mod span;

use std::f32::consts::TAU;

use texturecraft_geom::glam::{Vec2, Vec3};
use texturecraft_paint::{BrushSettings, Stamp};

use super::{ArchivedTarget, PaintPlacement, RecordedPaint, RecordedUvDab, ReplayArchive, WorldPaint};
use crate::stroke_view::StrokeView;
use packed_archive::PackedArchive;
use packed_paint::PackedPaint;
use packed_placement::PackedPlacement;
pub(crate) use packer::Packer;
use reader::Reader;
use shared_values::SharedValues;
use span::Span;

const MAGIC: &[u8; 4] = b"TCSR";
/// Bytes of one `f32` or `u32`.
const VALUE_BYTES: usize = 4;
const SAMPLE_BYTES: usize = 12;
const UV_DAB_BYTES: usize = 16;
const WORLD_DAB_BYTES: usize = 22;

/// One dab's flow, hardness, depth and seed.
type DabValues = (f32, f32, f32, u32);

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

/// `span.count` items read in turn from `span.at`. The list cannot be longer than the bytes left.
fn items<T>(blob: &[u8], span: Span, least_bytes: usize, mut read: impl FnMut(&mut Reader<'_>) -> Option<T>) -> Option<Vec<T>> {
    let mut reader = Reader { rest: blob.get(usize::try_from(span.at).ok()?..)? };
    let count = usize::try_from(span.count).ok().filter(|count| *count <= reader.rest.len() / least_bytes)?;
    (0..count).map(|_| read(&mut reader)).collect()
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
pub(super) fn octahedron_encode(normal: Vec3) -> [u16; 2] {
    let normal = normal / (normal.x.abs() + normal.y.abs() + normal.z.abs()).max(f32::MIN_POSITIVE);
    let folded = if normal.z >= 0.0 {
        Vec2::new(normal.x, normal.y)
    } else {
        Vec2::new((1.0 - normal.y.abs()) * normal.x.signum(), (1.0 - normal.x.abs()) * normal.y.signum())
    };
    [unit_to_u16(folded.x * 0.5 + 0.5), unit_to_u16(folded.y * 0.5 + 0.5)]
}

pub(super) fn octahedron_decode([x, y]: [u16; 2]) -> Vec3 {
    let x = f32::from(x) / f32::from(u16::MAX) * 2.0 - 1.0;
    let y = f32::from(y) / f32::from(u16::MAX) * 2.0 - 1.0;
    let z = 1.0 - x.abs() - y.abs();
    let fold = (-z).max(0.0);
    let x = x - fold * x.signum();
    let y = y - fold * y.signum();
    Vec3::new(x, y, z).normalize_or(Vec3::Z)
}
