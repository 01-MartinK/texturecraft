use texturecraft_geom::glam::Vec3;
use texturecraft_paint::Stamp;

use super::{DabValues, octahedron_decode, tangent_from_turn};

/// Reads packed numbers in turn.
pub(crate) struct Reader<'a> {
    pub(crate) rest: &'a [u8],
}

impl Reader<'_> {
    fn bytes<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (bytes, rest) = self.rest.split_first_chunk::<N>()?;
        self.rest = rest;
        Some(*bytes)
    }

    pub(crate) fn f32(&mut self) -> Option<f32> {
        self.bytes().map(f32::from_le_bytes)
    }

    pub(crate) fn u32(&mut self) -> Option<u32> {
        self.bytes().map(u32::from_le_bytes)
    }

    fn u16(&mut self) -> Option<u16> {
        self.bytes().map(u16::from_le_bytes)
    }

    pub(crate) fn world_dab(&mut self, (flow, hardness, depth, seed): DabValues) -> Option<Stamp> {
        let center = Vec3::new(self.f32()?, self.f32()?, self.f32()?);
        let radius = self.f32()?;
        let normal = octahedron_decode([self.u16()?, self.u16()?]);
        let tangent = tangent_from_turn(normal, self.u16()?);
        Some(Stamp { center, normal, tangent, bitangent: normal.cross(tangent), radius, flow, hardness, depth, seed, source: None })
    }
}
