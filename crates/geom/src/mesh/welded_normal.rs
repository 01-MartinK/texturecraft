use glam::Vec3;

use super::{
    area_direction,
    welded_face::{WeldedFace, directions_are_coplanar},
};

#[derive(Clone, Default)]
struct WeldedNormal {
    anchor_direction: Vec3,
    sums: [Vec3; 2],
    has_tilted_face: bool,
    has_wide_angle: bool,
    has_opposing_face: bool,
}

impl WeldedNormal {
    fn accumulate_by_direction(&mut self, area: Vec3, direction: Vec3) -> usize {
        if self.anchor_direction == Vec3::ZERO {
            self.anchor_direction = direction;
        }

        let cosine = self.anchor_direction.dot(direction);
        let coplanar = directions_are_coplanar(self.anchor_direction, direction, cosine);
        let opposite = cosine < 0.0;

        // Faces within 45 degrees of the anchor cannot oppose one another
        self.has_wide_angle |= cosine < std::f32::consts::FRAC_1_SQRT_2;
        self.has_tilted_face |= !coplanar;
        self.has_opposing_face |= coplanar && opposite;

        let side = usize::from(opposite);
        self.sums[side] += area;
        side
    }

    fn needs_connectivity(&self) -> bool {
        // A common plane already fixes the two sides even when triangulations differ
        self.has_tilted_face && self.has_wide_angle
    }

    fn sum_for(&self, incident_sides: [bool; 2]) -> Option<Vec3> {
        if !self.has_opposing_face {
            return Some(self.sums[0] + self.sums[1]);
        }

        match incident_sides {
            // A shared index can store only one normal for its incident faces
            [true, true] => None,
            [false, true] => Some(self.sums[1]),
            [_, false] => Some(self.sums[0]),
        }
    }
}

pub(super) fn smooth_welded_normals(
    welded_vertices: &[u32],
    welded_count: usize,
    triangles: &[[u32; 3]],
    face_at: impl Fn([u32; 3]) -> Option<([usize; 3], Vec3)>,
) -> Vec<Vec3> {
    let mut vertex_normals = vec![Vec3::ZERO; welded_vertices.len()];
    let mut incident_sides = vec![[false; 2]; welded_vertices.len()];
    let mut welded_normals = vec![WeldedNormal::default(); welded_count];

    for (indices, area) in triangles.iter().copied().filter_map(&face_at) {
        let Some(direction) = area_direction(area) else { continue };

        for index in indices {
            let weld = welded_vertices[index] as usize;
            let side = welded_normals[weld].accumulate_by_direction(area, direction);
            incident_sides[index][side] = true;
            vertex_normals[index] += area;
        }
    }

    if welded_normals.iter().any(WeldedNormal::needs_connectivity) {
        resolve_connected_sides(welded_vertices, triangles, &face_at, &mut welded_normals, &mut incident_sides);
    }

    for ((&weld, normal), sides) in welded_vertices.iter().zip(&mut vertex_normals).zip(incident_sides) {
        let welded_sum = welded_normals[weld as usize].sum_for(sides);
        *normal = welded_sum.and_then(area_direction).or_else(|| area_direction(*normal)).unwrap_or(Vec3::Y);
    }

    vertex_normals
}

fn resolve_connected_sides(
    welded_vertices: &[u32],
    triangles: &[[u32; 3]],
    face_at: &impl Fn([u32; 3]) -> Option<([usize; 3], Vec3)>,
    welded_normals: &mut [WeldedNormal],
    incident_sides: &mut [[bool; 2]],
) {
    let source_indices = triangles.as_flattened();
    let weld_at = |index: u32| {
        let weld = *welded_vertices.get(index as usize)? as usize;
        welded_normals[weld].needs_connectivity().then_some(weld)
    };

    let mut offsets = vec![0; welded_normals.len() + 1];
    for weld in source_indices.iter().copied().filter_map(weld_at) {
        offsets[weld] += 1;
    }

    // Reserve one contiguous range per unresolved weld and a final end offset
    let mut corner_count = 0;
    for offset in &mut offsets {
        corner_count += *offset;
        *offset = corner_count;
    }

    // Fill each range backwards so face sums follow the mesh's input order
    let mut corners = vec![0; corner_count];
    for (corner, &index) in source_indices.iter().enumerate().rev() {
        let Some(weld) = weld_at(index) else { continue };

        offsets[weld] -= 1;
        corners[offsets[weld]] = corner;
        incident_sides[index as usize] = [false; 2];
    }

    let mut faces = Vec::new();
    let mut edges = Vec::new();
    let mut pending = Vec::new();
    for (welded_normal, range) in welded_normals.iter_mut().zip(offsets.windows(2)) {
        let group = &corners[range[0]..range[1]];
        if group.is_empty() {
            continue;
        }

        faces.clear();
        for &corner in group {
            let triangle = triangles[corner / 3];
            let corner_in_triangle = corner % 3;

            let Some((indices, area)) = face_at(triangle) else { continue };
            let Some(direction) = area_direction(area) else { continue };

            let source_index = indices[corner_in_triangle];
            let neighbours = [indices[(corner_in_triangle + 1) % 3], indices[(corner_in_triangle + 2) % 3]].map(|index| welded_vertices[index]);
            faces.push(WeldedFace { source_index, neighbours, area, direction, opposite_side: None });
        }

        welded_normal.has_opposing_face |= classify_sides(&mut faces, &mut edges, &mut pending);
        if !welded_normal.has_opposing_face {
            continue;
        }

        welded_normal.sums = [Vec3::ZERO; 2];
        for face in &faces {
            let side = usize::from(face.opposite_side == Some(true));
            welded_normal.sums[side] += face.area;
            incident_sides[face.source_index][side] = true;
        }
    }
}

fn classify_sides(faces: &mut [WeldedFace], edges: &mut Vec<(u32, usize)>, pending: &mut Vec<usize>) -> bool {
    let mut has_opposing_face = false;
    edges.clear();
    edges.extend(faces.iter().enumerate().flat_map(|(index, face)| face.neighbours.map(|neighbour| (neighbour, index))));
    edges.sort_unstable();

    // Propagate side membership along welded edges so a remote face stays with its sheet
    for seed in 0..faces.len() {
        if faces[seed].opposite_side.is_some() {
            continue;
        }

        // Use direction only to orient a component disconnected from classified faces
        faces[seed].opposite_side = Some(disconnected_side(faces[0].direction, faces[seed].direction));
        pending.push(seed);

        while let Some(index) = pending.pop() {
            let side = faces[index].opposite_side == Some(true);
            for neighbour in faces[index].neighbours {
                let first_edge = edges.partition_point(|&(edge, _)| edge < neighbour);
                for &(_, adjacent) in edges[first_edge..].iter().take_while(|&&(edge, _)| edge == neighbour) {
                    if index == adjacent {
                        continue;
                    }

                    let Some(opposite) = faces[index].side_across_edge(&faces[adjacent]) else { continue };

                    has_opposing_face |= opposite;
                    if faces[adjacent].opposite_side.is_none() {
                        faces[adjacent].opposite_side = Some(side ^ opposite);
                        pending.push(adjacent);
                    }
                }
            }
        }
    }

    has_opposing_face
}

fn disconnected_side(anchor: Vec3, direction: Vec3) -> bool {
    let cosine = anchor.dot(direction);
    if cosine.abs() <= f32::EPSILON { dominant_component_is_negative(anchor) != dominant_component_is_negative(direction) } else { cosine < 0.0 }
}

fn dominant_component_is_negative(direction: Vec3) -> bool {
    let absolute = direction.abs();
    if absolute.x >= absolute.y && absolute.x >= absolute.z {
        direction.x < 0.0
    } else if absolute.y >= absolute.z {
        direction.y < 0.0
    } else {
        direction.z < 0.0
    }
}
