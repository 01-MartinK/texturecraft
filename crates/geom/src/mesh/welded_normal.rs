use glam::Vec3;

use super::SAME_NORMAL_MIN_COSINE;

#[derive(Clone, Copy, Default)]
pub(super) struct WeldedNormal {
    anchor_direction: Vec3,
    anchor_neighbours: [u32; 2],
    sums: [Vec3; 2],
    has_opposing_face: bool,
}

impl WeldedNormal {
    pub(super) fn add_face(&mut self, face: Vec3, direction: Vec3, [next, previous]: [u32; 2]) -> usize {
        // Require a turn of at least 120 degrees before splitting a weld
        const OPPOSITE_SIDE_COSINE: f32 = -0.5;

        // Allow for rounding when normalizing the same plane from different corners
        const UNIT_DIRECTION_TOLERANCE: f32 = 8.0 * f32::EPSILON;

        if self.anchor_direction == Vec3::ZERO {
            self.anchor_direction = direction;
            self.anchor_neighbours = [next, previous];
        }

        let [anchor_next, anchor_previous] = self.anchor_neighbours;
        let shares_next = next == anchor_next || next == anchor_previous;
        let shares_previous = previous == anchor_next || previous == anchor_previous;
        let cosine = self.anchor_direction.dot(direction);
        let reversed = cosine < 0.0;
        let coplanar = cosine.abs() >= SAME_NORMAL_MIN_COSINE
            && direction.abs_diff_eq(if reversed { -self.anchor_direction } else { self.anchor_direction }, UNIT_DIRECTION_TOLERANCE);

        // Coplanar sheets can overlap an edge while using different triangulations
        let opposite = if coplanar {
            reversed
        } else if shares_next != shares_previous {
            // Opposite winding across one shared edge stays on the same sheet at a bend
            next == anchor_next || previous == anchor_previous
        } else if cosine.abs() <= f32::EPSILON {
            // A perpendicular face with no single shared edge has no winding match
            dominant_component_is_negative(self.anchor_direction) != dominant_component_is_negative(direction)
        } else {
            reversed
        };

        // Distant faces of a single cone can face away from each other across its tip
        self.has_opposing_face |= opposite && cosine <= OPPOSITE_SIDE_COSINE && (coplanar || shares_next || shares_previous);

        let side = usize::from(opposite);
        self.sums[side] += face;
        side
    }

    pub(super) fn sum_for(&self, incident_sides: [bool; 2]) -> Option<Vec3> {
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
