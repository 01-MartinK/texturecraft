use glam::Vec3;

use super::SAME_NORMAL_MIN_COSINE;

pub(super) struct WeldedFace {
    pub(super) source_index: usize,
    pub(super) neighbours: [u32; 2],
    pub(super) area: Vec3,
    pub(super) direction: Vec3,
    pub(super) representative: usize,
    pub(super) opposite_side: Option<bool>,
}

impl WeldedFace {
    pub(super) fn side_across_edge(&self, other: &Self) -> Option<bool> {
        // Require a turn of at least 120 degrees to split a noncoplanar overlap
        const OPPOSITE_SIDE_COSINE: f32 = -0.5;

        let cosine = self.direction.dot(other.direction);

        // Coplanar overlaps can use either winding along an edge when triangulations differ
        if directions_are_coplanar(self.direction, other.direction, cosine) {
            return Some(cosine < 0.0);
        }

        let [next, previous] = self.neighbours;
        let [other_next, other_previous] = other.neighbours;
        let shares_both_edges = next == other_previous && previous == other_next;

        // Opposite winding along one shared edge continues the sheet around a bend
        if !shares_both_edges && (next == other_previous || previous == other_next) {
            return Some(false);
        }

        (cosine <= OPPOSITE_SIDE_COSINE).then_some(true)
    }
}

pub(super) fn triangle_area(positions: [Vec3; 3]) -> Vec3 {
    // Preserve the direction through cancellation on thin faces
    let [a, b, c] = positions.map(|position| position.as_dvec3());
    (b - a).cross(c - a).as_vec3()
}

pub(super) fn directions_are_coplanar(anchor: Vec3, direction: Vec3, cosine: f32) -> bool {
    // Allow for rounding when normalizing the same plane from different corners
    const UNIT_DIRECTION_TOLERANCE: f32 = 8.0 * f32::EPSILON;

    let aligned = if cosine < 0.0 { -anchor } else { anchor };
    cosine.abs() >= SAME_NORMAL_MIN_COSINE && direction.abs_diff_eq(aligned, UNIT_DIRECTION_TOLERANCE)
}
