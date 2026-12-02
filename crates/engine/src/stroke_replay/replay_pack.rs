//! The binary form of a replay archive. The operations stay JSON; their dabs and samples, which are nearly all of the
//! data, are packed as little-endian numbers after it, so a long session costs bytes per dab instead of text.
//!
//! Layout: `TCSR`, the JSON length as `u64`, the JSON (`ReplayArchive<PackedPaint>`), then the packed numbers.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use texturecraft_core::Channel;
use texturecraft_geom::glam::{Mat3, Vec3};
use texturecraft_paint::{BrushSettings, Stamp, stamp_source::StampSource};

use super::{ArchivedTarget, PaintPlacement, RecordedPaint, RecordedUvDab, ReplayArchive, WorldPaint};
use crate::stroke_view::StrokeView;

const MAGIC: &[u8; 4] = b"TCSR";
const SAMPLE_BYTES: usize = 12;
const UV_DAB_BYTES: usize = 28;
const STAMP_MIN_BYTES: usize = 69;

/// Where a list lives among the packed numbers: the byte offset of its first item and how many items there are.
#[derive(Clone, Copy, Serialize, Deserialize)]
struct Span {
    at: u64,
    count: u64,
}

#[derive(Serialize, Deserialize)]
enum PackedPlacement {
    Uv { samples: Span, dabs: Option<Span> },
    World { view: StrokeView, dabs: Span, material: usize },
}

#[derive(Serialize, Deserialize)]
pub(super) struct PackedPaint {
    settings: BrushSettings,
    placement: PackedPlacement,
    values: BTreeMap<Channel, [f32; 3]>,
    mask_value: f32,
    erase: bool,
}

/// Collects the packed numbers of every operation of one archive.
#[derive(Default)]
pub(super) struct Packer {
    blob: Vec<u8>,
}

impl Packer {
    pub(super) fn pack(&mut self, paint: &RecordedPaint) -> PackedPaint {
        let placement = match &paint.placement {
            PaintPlacement::Uv { samples, dabs } => PackedPlacement::Uv {
                samples: self.span(samples.len(), |blob| samples.iter().for_each(|sample| sample.iter().for_each(|value| put_f32(blob, *value)))),
                dabs: dabs.as_ref().map(|dabs| {
                    self.span(dabs.len(), |blob| {
                        for dab in dabs {
                            dab.0.iter().for_each(|value| put_f32(blob, *value));
                            blob.extend(dab.1.to_le_bytes());
                        }
                    })
                }),
            },
            PaintPlacement::World { world } => PackedPlacement::World {
                view: world.view.clone(),
                dabs: self.span(world.dabs.len(), |blob| world.dabs.iter().for_each(|stamp| put_stamp(blob, stamp))),
                material: world.material,
            },
        };
        PackedPaint { settings: paint.settings.clone(), placement, values: paint.values.clone(), mask_value: paint.mask_value, erase: paint.erase }
    }

    fn span(&mut self, count: usize, write: impl FnOnce(&mut Vec<u8>)) -> Span {
        let at = self.blob.len() as u64;
        write(&mut self.blob);
        Span { at, count: count as u64 }
    }

    /// The archive file: header, JSON, packed numbers.
    pub(super) fn finish(self, archive: &ReplayArchive<PackedPaint>) -> Result<Vec<u8>, serde_json::Error> {
        let json = serde_json::to_vec(archive)?;
        let mut out = Vec::with_capacity(MAGIC.len() + 8 + json.len() + self.blob.len());
        out.extend(MAGIC);
        out.extend((json.len() as u64).to_le_bytes());
        out.extend(json);
        out.extend(self.blob);
        Ok(out)
    }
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
    let archive: ReplayArchive<PackedPaint> = serde_json::from_slice(json).ok()?;
    let targets = archive
        .targets
        .into_iter()
        .map(|target| {
            let operations = target.operations.into_iter().map(|paint| unpack_paint(paint, blob)).collect::<Option<Vec<_>>>()?;
            Some(ArchivedTarget { target: target.target, raster: target.raster, operations })
        })
        .collect::<Option<Vec<_>>>()?;
    Some(ReplayArchive { version: archive.version, world_mesh: archive.world_mesh, targets })
}

fn unpack_paint(paint: PackedPaint, blob: &[u8]) -> Option<RecordedPaint> {
    let placement = match paint.placement {
        PackedPlacement::Uv { samples, dabs } => PaintPlacement::Uv {
            samples: items(blob, samples, SAMPLE_BYTES, |reader| Some([reader.f32()?, reader.f32()?, reader.f32()?]))?,
            dabs: match dabs {
                Some(span) => Some(items(blob, span, UV_DAB_BYTES, |reader| {
                    Some(RecordedUvDab([reader.f32()?, reader.f32()?, reader.f32()?, reader.f32()?, reader.f32()?, reader.f32()?], reader.u32()?))
                })?),
                None => None,
            },
        },
        PackedPlacement::World { view, dabs, material } => {
            PaintPlacement::World { world: WorldPaint { view, dabs: items(blob, dabs, STAMP_MIN_BYTES, |reader| reader.stamp())?, material } }
        }
    };
    Some(RecordedPaint { settings: paint.settings, placement, values: paint.values, mask_value: paint.mask_value, erase: paint.erase })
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
    fn word(&mut self) -> Option<[u8; 4]> {
        let (word, rest) = self.rest.split_first_chunk::<4>()?;
        self.rest = rest;
        Some(*word)
    }

    fn f32(&mut self) -> Option<f32> {
        self.word().map(f32::from_le_bytes)
    }

    fn u32(&mut self) -> Option<u32> {
        self.word().map(u32::from_le_bytes)
    }

    fn vec3(&mut self) -> Option<Vec3> {
        Some(Vec3::new(self.f32()?, self.f32()?, self.f32()?))
    }

    fn stamp(&mut self) -> Option<Stamp> {
        let (center, normal, tangent, bitangent) = (self.vec3()?, self.vec3()?, self.vec3()?, self.vec3()?);
        let (radius, flow, hardness, depth, seed) = (self.f32()?, self.f32()?, self.f32()?, self.f32()?, self.u32()?);
        let (flag, rest) = self.rest.split_first()?;
        self.rest = rest;
        let source = match flag {
            0 => None,
            1 => {
                let origin = self.vec3()?;
                let mut columns = [0.0; 9];
                for column in &mut columns {
                    *column = self.f32()?;
                }
                Some(StampSource { origin, to_source: Mat3::from_cols_array(&columns) })
            }
            _ => return None,
        };
        Some(Stamp { center, normal, tangent, bitangent, radius, flow, hardness, depth, seed, source })
    }
}

fn put_f32(blob: &mut Vec<u8>, value: f32) {
    blob.extend(value.to_le_bytes());
}

fn put_vec3(blob: &mut Vec<u8>, value: Vec3) {
    value.to_array().iter().for_each(|component| put_f32(blob, *component));
}

fn put_stamp(blob: &mut Vec<u8>, stamp: &Stamp) {
    [stamp.center, stamp.normal, stamp.tangent, stamp.bitangent].into_iter().for_each(|vector| put_vec3(blob, vector));
    [stamp.radius, stamp.flow, stamp.hardness, stamp.depth].into_iter().for_each(|value| put_f32(blob, value));
    blob.extend(stamp.seed.to_le_bytes());
    match &stamp.source {
        None => blob.push(0),
        Some(source) => {
            blob.push(1);
            put_vec3(blob, source.origin);
            source.to_source.to_cols_array().iter().for_each(|value| put_f32(blob, *value));
        }
    }
}
