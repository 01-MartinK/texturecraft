//! Stamps → stroke alpha in texture space. Every texel whose surface point lies inside a
//! stamp's oriented volume receives paint, so UV seams are seamless by construction.

use std::collections::BTreeSet;

use rayon::prelude::*;

use texturecraft_geom::glam::{Vec2, Vec3};
use texturecraft_geom::{Bvh, Mesh, NO_TRI, Surface, UvGBuffer, surface_at};
use texturecraft_texel::{TILE, TileImage, from_u16, to_u16};

use crate::brush::Shape;
use crate::pickup::Pickup;
use crate::stamp_source::StampSource;
use crate::stroke::Stamp;
use crate::visibility::EyeDepth;

/// The stroke alpha being accumulated for one texture set.
#[derive(Clone, Debug)]
pub struct StrokeCanvas {
    pub alpha: TileImage,
    /// Every tile the stroke touched.
    pub dirty: BTreeSet<(u32, u32)>,
    /// Tiles touched since the caller last cleared this set (incremental preview updates).
    pub recent: BTreeSet<(u32, u32)>,
    /// Quick mask: paint only where this coverage image (1 component) is set; inverted when
    /// the flag is true.
    pub limit: Option<(TileImage, bool)>,
    /// Clone and smudge: the channel values the stroke carries.
    pub pickup: Option<Pickup>,
    /// The stamp being added: `(x, y, alpha)` per texel (reused between stamps).
    texels: Vec<(u32, u32, f32)>,
}

impl StrokeCanvas {
    pub fn new(width: u32, height: u32) -> StrokeCanvas {
        StrokeCanvas { alpha: TileImage::new(width, height, 1), dirty: BTreeSet::new(), recent: BTreeSet::new(), limit: None, pickup: None, texels: Vec::new() }
    }

    /// Start over when the canvas is not the size of `gbuf`.
    fn fit(&mut self, gbuf: &UvGBuffer) {
        if (self.alpha.width(), self.alpha.height()) != (gbuf.width, gbuf.height) {
            *self = StrokeCanvas::new(gbuf.width, gbuf.height);
        }
    }

    fn touch(&mut self, x: u32, y: u32) {
        let t = (x / TILE, y / TILE);
        self.dirty.insert(t);
        self.recent.insert(t);
    }

    /// Blend the gathered stamp texels (stamp center `center` in texels) into the stroke: the
    /// quick mask scales them, then the pickup deposits its values or the alpha accumulates
    /// ("over": `m = a + m·(1 − a)`).
    fn add_stamp(&mut self, center: [f32; 2], source: Option<StampSource>) {
        let mut texels = std::mem::take(&mut self.texels);
        if let Some((mask, invert)) = &self.limit {
            for t in &mut texels {
                let m = from_u16(mask.get(t.0, t.1)[0]);
                t.2 *= if *invert { 1.0 - m } else { m };
            }
        }
        let painted = match &mut self.pickup {
            Some(p) => p.stamp(&mut self.alpha, &texels, center, source),
            None => {
                for &(x, y, a) in &texels {
                    let m = from_u16(self.alpha.get(x, y)[0]);
                    self.alpha.set(x, y, &[to_u16(a + m * (1.0 - a))]);
                }
                true
            }
        };
        if painted {
            for &(x, y, a) in &texels {
                if a > 0.0 {
                    self.touch(x, y);
                }
            }
        }
        texels.clear();
        self.texels = texels;
    }
}

/// Most a texel's eye distance may exceed the nearest surface in its 3×3 pixel neighbourhood, in pixels along the surface
const NEIGHBOUR_REACH: f32 = 1.5;

/// Facing (cosine) below which the allowance stops growing
const MIN_FACING: f32 = 0.05;

/// Height of the view in normalized device coordinates (−1 to 1)
const NDC_HEIGHT: f32 = 2.0;

/// How far toward the eye to test a texel turned `facing` away: at grazing angles the neighbouring pixels of the same surface are much nearer, and the depth test would speckle
fn grazing_allowance(depth: &EyeDepth, point: Vec3, facing: f32, pixels_per_unit: f32) -> f32 {
    // Back faces get none, so painting with culling off doesn't reach through thin parts
    if facing <= 0.0 {
        return 0.0;
    }

    let clip_w = (depth.view_proj * point.extend(1.0)).w.max(0.0);
    let world_per_pixel = clip_w * NDC_HEIGHT / pixels_per_unit;
    let facing = facing.clamp(MIN_FACING, 1.0);
    world_per_pixel * NEIGHBOUR_REACH * (1.0 - facing * facing).sqrt() / facing
}

/// How far off the surface [`ray_reaches_eye`] starts its ray, so it doesn't hit the texel's own
/// triangle, as a fraction of [`EyeDepth::bias`] (itself 0.4 % of the mesh radius: this is
/// 0.001 % of the radius)
const RAY_START_PER_BIAS: f32 = 0.0025;

/// Whether a ray from `point` toward the eye along `to_eye` reaches
/// the eye without hitting the mesh. The coarse depth buffer is checked first; this ray resolves
/// uncertain texels and those made apparently visible only by the grazing allowance. Orthographic
/// rays travel parallel to the view direction up to the eye plane.
fn ray_reaches_eye(context: &RasterCtx, depth: &EyeDepth, point: Vec3, geometric_normal: Vec3, to_eye: Vec3) -> bool {
    let direction = depth.orthographic_to_eye.unwrap_or(to_eye);
    let eye_distance = (context.eye - point).dot(direction);
    let lift = depth.bias * RAY_START_PER_BIAS;
    if !eye_distance.is_finite() {
        return true;
    }

    // Orthographic points on or behind the eye plane cannot be visible
    if eye_distance <= 0.0 {
        return false;
    }

    if lift >= eye_distance {
        return true;
    }

    // Lift off the surface on the eye's side to avoid self-hits without skipping nearby occluders
    let side = if geometric_normal.dot(direction) < 0.0 { -geometric_normal } else { geometric_normal };
    let origin = point + side * lift + direction * lift;
    !context.bvh.occluded(origin, direction, eye_distance - lift)
}

/// Resolve coarse depth uncertainty without letting a grazing allowance hide nearby geometry
fn surface_visible(context: &RasterCtx, depth: &EyeDepth, point: Vec3, geometric_normal: Vec3, to_eye: Vec3, grazing_offset: f32, off_surface: f32) -> bool {
    // Mirror displacement may cross the source surface; grazing displacement may cross an occluder
    let allowed_point = point + to_eye * off_surface;
    let tested = allowed_point + to_eye * grazing_offset;
    let (visible, uncertain) = depth.visibility(tested);
    if visible {
        // Confirm past mirror displacement so a grazing offset cannot skip a foreground sheet
        return (grazing_offset <= 0.0 || depth.visible(allowed_point)) || ray_reaches_eye(context, depth, allowed_point, geometric_normal, to_eye);
    }

    uncertain && ray_reaches_eye(context, depth, allowed_point, geometric_normal, to_eye)
}

/// What the rasterizer reads.
pub struct RasterCtx<'a> {
    pub mesh: &'a Mesh,
    pub bvh: &'a Bvh,
    pub gbuf: &'a UvGBuffer,
    pub material: usize,
    /// Camera visibility (None paints hidden surfaces too, e.g. for scripted strokes).
    pub depth: Option<&'a EyeDepth>,
    pub eye: Vec3,
    pub backface_culling: bool,
    /// Angle fade from/to in degrees.
    pub angle_fade: (f32, f32),
    pub shape: Shape<'a>,
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Accumulate `stamps` into `canvas` ("over": `m = a + m·(1 − a)`).
pub fn rasterize(canvas: &mut StrokeCanvas, context: &RasterCtx, stamps: &[Stamp]) {
    // Broad-phase padding for rotated stamp footprints
    const STAMP_QUERY_PADDING: f32 = 1.42;

    // Keep small batches serial to avoid scheduling overhead
    const PARALLEL_TRIANGLE_THRESHOLD: usize = 16;

    let (width, height) = (context.gbuf.width, context.gbuf.height);
    canvas.fit(context.gbuf);
    let fade_lo = context.angle_fade.1.to_radians().cos();
    let fade_hi = context.angle_fade.0.to_radians().cos();

    // The camera scale is shared by every candidate texel in this batch
    let pixels_per_unit = context.depth.map_or(1.0, |depth| {
        let ndc_per_unit = depth.view_proj.row(1).truncate().length();
        (depth.height as f32 * ndc_per_unit).max(f32::EPSILON)
    });

    let mut triangles = Vec::new();
    for stamp in stamps {
        if stamp.radius.is_nan() || stamp.radius <= 0.0 || !stamp.center.is_finite() {
            continue;
        }

        let extent = Vec3::splat(stamp.radius * stamp.depth.max(1.0) * STAMP_QUERY_PADDING);
        triangles.clear();
        context.bvh.query_box(stamp.center - extent, stamp.center + extent, |triangle| triangles.push(triangle));

        // Triangles scan independently (in parallel for large stamps); stamp alphas combine
        // commutatively, so the order does not matter
        let scan = |&triangle: &u32| scan_triangle(context, stamp, triangle, width, height, fade_lo, fade_hi, pixels_per_unit);
        let parts: Vec<TriTexels> = if triangles.len() > PARALLEL_TRIANGLE_THRESHOLD {
            triangles.par_iter().filter_map(scan).collect()
        } else {
            triangles.iter().filter_map(scan).collect()
        };

        // The footprint texel nearest the stamp center supplies the pickup's center
        let mut center = ([0.0f32; 2], f32::MAX);
        let mut shared = false;
        for (texels, nearest, sh) in parts {
            if nearest.1 < center.1 {
                center = nearest;
            }
            shared |= sh;
            canvas.texels.extend(texels);
        }
        if shared {
            // Texels reached through shared UVs can be painted by several triangles (every part
            // mapped to those UVs): keep each texel once, with its strongest alpha.
            canvas.texels.sort_unstable_by(|a, b| (a.1, a.0).cmp(&(b.1, b.0)).then(b.2.total_cmp(&a.2)));
            canvas.texels.dedup_by_key(|t| (t.0, t.1));
        }

        canvas.add_stamp(center.0, stamp.source);
    }
}

/// Texels of one triangle a stamp covers, and the one nearest the stamp center.
/// The flag is set when some painted texels are owned by another triangle in the G-buffer
/// (the mesh has parts sharing UVs).
type TriTexels = (Vec<(u32, u32, f32)>, ([f32; 2], f32), bool);

/// Two surface points count as the same one when their squared distance is within this
/// fraction of twice the triangle's area (a distance of about a thousandth of its size).
const SAME_POINT_AREA_FRACTION: f32 = 1e-6;
/// Two shading normals count as the same when the cosine between them is at least this. Only
/// then does the owner's scan accept and reject the texel exactly as this triangle's would.
const SAME_NORMAL_COS: f32 = 0.9999;
/// A texel-space triangle with less double area than this (texels squared) has no usable barycentrics.
const MIN_UV_TRIANGLE_AREA: f32 = 1e-12;
/// How far outside an edge a texel center may sit and still count as on it, as a share of the double area.
const UV_EDGE_SLACK: f32 = 1e-6;

#[allow(clippy::too_many_arguments)]
fn scan_triangle(
    context: &RasterCtx,
    stamp: &Stamp,
    triangle: u32,
    width: u32,
    height: u32,
    fade_lo: f32,
    fade_hi: f32,
    pixels_per_unit: f32,
) -> Option<TriTexels> {
    if context.mesh.material_of(triangle as usize) != Some(context.material) {
        return None;
    }

    let [first, second, third] = context.mesh.tri(triangle as usize)?;
    let (uv_a, uv_b, uv_c) = (context.mesh.uvs.get(first)?, context.mesh.uvs.get(second)?, context.mesh.uvs.get(third)?);
    let (position_a, position_b, position_c) = (context.mesh.positions.get(first)?, context.mesh.positions.get(second)?, context.mesh.positions.get(third)?);
    let (normal_a, normal_b, normal_c) = (context.mesh.normals.get(first)?, context.mesh.normals.get(second)?, context.mesh.normals.get(third)?);
    let seen_geometric_normal = (*position_b - *position_a)
        .cross(*position_c - *position_a)
        .try_normalize()
        .map(|normal| stamp.source.map_or(normal, |source| source.direction(normal)));
    let x0 = (uv_a.x.min(uv_b.x).min(uv_c.x) * width as f32).floor().max(0.0) as u32;
    let x1 = ((uv_a.x.max(uv_b.x).max(uv_c.x) * width as f32).ceil().max(0.0) as u32).min(width);
    let y0 = (uv_a.y.min(uv_b.y).min(uv_c.y) * height as f32).floor().max(0.0) as u32;
    let y1 = ((uv_a.y.max(uv_b.y).max(uv_c.y) * height as f32).ceil().max(0.0) as u32).min(height);

    // Stamp radius in texels on this triangle: texel area over world area
    let uv_area = (*uv_b - *uv_a).perp_dot(*uv_c - *uv_a).abs() * width as f32 * height as f32;
    let world_area = (*position_b - *position_a).cross(*position_c - *position_a).length();
    let shape = context.shape.at_radius(stamp.radius * (uv_area / world_area).sqrt());

    // Only a layout with overlapping UVs can have texels owned by another triangle of a
    // different surface point; without overlaps every texel has its single owner, and the
    // scan below stays exactly the single-owner path.
    let shared_uvs = context.gbuf.overlaps > 0;
    let texel_size = Vec2::new(width as f32, height as f32);
    let uv_texels = [*uv_a * texel_size, *uv_b * texel_size, *uv_c * texel_size];
    let same_point_tolerance2 = world_area * SAME_POINT_AREA_FRACTION;

    let mut texels = Vec::new();
    let mut center = ([0.0f32; 2], f32::MAX);
    let mut shared = false;

    for y in y0..y1 {
        for x in x0..x1 {
            let texel = (y * width + x) as usize;
            let owner = context.gbuf.tri.get(texel).copied().unwrap_or(NO_TRI);
            let mut via_other_owner = false;
            let [b1, b2] = if owner == triangle {
                let Some(bary) = context.gbuf.bary.get(texel).copied() else { continue };
                bary
            } else if owner != NO_TRI && shared_uvs {
                // The texel is owned by another triangle. When UVs overlap, this triangle can
                // be another part mapped to the same UVs (mirrored or instanced): paint that
                // part's surface point here too — unless the owner has the same surface point and
                // normal (a plain edge two neighbours share), so its own scan paints it the same
                // way. A coincident owner facing the other way (a double-sided card) rejects the
                // texel for its normal, so this triangle still paints it.
                let Some(bary) = uv_bary(uv_texels, [x as f32 + 0.5, y as f32 + 0.5]) else { continue };
                let b0 = 1.0 - bary[0] - bary[1];
                let point = *position_a * b0 + *position_b * bary[0] + *position_c * bary[1];
                let normal = (*normal_a * b0 + *normal_b * bary[0] + *normal_c * bary[1]).try_normalize();
                // Skip only when the owner's own point lies in the dab: two close parallel shells
                // can be within the same-point tolerance yet farther apart than a thin dab is deep,
                // and then the owner rejects the texel, so this triangle must paint it.
                if same_as_owner(context.mesh, context.gbuf, owner, texel, point, normal, same_point_tolerance2)
                    && owner_surface(context.mesh, context.gbuf, owner, texel).is_some_and(|(q, _)| in_dab(stamp, q))
                {
                    continue;
                }
                via_other_owner = true;
                bary
            } else {
                continue;
            };
            let b0 = 1.0 - b1 - b2;
            let position = *position_a * b0 + *position_b * b1 + *position_c * b2;
            if !in_dab(stamp, position) {
                continue;
            }
            let offset = position - stamp.center;
            let local_x = offset.dot(stamp.tangent) / stamp.radius;
            let local_y = offset.dot(stamp.bitangent) / stamp.radius;

            let distance_squared = offset.length_squared();
            if distance_squared < center.1 {
                center = ([x as f32 + 0.5, y as f32 + 0.5], distance_squared);
            }

            let normal = (*normal_a * b0 + *normal_b * b1 + *normal_c * b2).try_normalize().unwrap_or(stamp.normal);
            if normal.dot(stamp.normal) <= 0.0 {
                continue;
            }

            // Allow half the stamp depth when the mirrored point is off an asymmetric surface
            let (seen, seen_normal) = stamp.source.map_or((position, normal), |source| (source.point(position), source.direction(normal)));
            let off_surface = if stamp.source.is_some() { stamp.radius * stamp.depth } else { 0.0 };
            let to_eye =
                context.depth.and_then(|depth| depth.orthographic_to_eye).unwrap_or_else(|| (context.eye - seen).try_normalize().unwrap_or(seen_normal));
            let facing = seen_normal.dot(to_eye);
            if context.backface_culling && facing <= 0.0 {
                continue;
            }

            if let Some(depth) = context.depth {
                let grazing_offset = grazing_allowance(depth, seen, facing, pixels_per_unit);
                if !surface_visible(context, depth, seen, seen_geometric_normal.unwrap_or(seen_normal), to_eye, grazing_offset, off_surface) {
                    continue;
                }
            }

            let fade = if context.backface_culling { smoothstep(fade_lo, fade_hi, facing) } else { 1.0 };
            let alpha = shape.sample(local_x, local_y, stamp.hardness, stamp.seed) * stamp.flow * fade;
            if alpha > 0.0 {
                texels.push((x, y, alpha));
                shared |= via_other_owner;
            }
        }
    }

    (center.1 < f32::MAX || !texels.is_empty()).then_some((texels, center, shared))
}

/// The surface point and shading normal the G-buffer's owner triangle `owner` has at texel `texel`.
fn owner_surface(mesh: &Mesh, gbuf: &UvGBuffer, owner: u32, texel: usize) -> Option<(Vec3, Option<Vec3>)> {
    let [a, b, c] = mesh.tri(owner as usize)?;
    let [b1, b2] = gbuf.bary.get(texel).copied()?;
    let b0 = 1.0 - b1 - b2;
    let (positions, normals) = (&mesh.positions, &mesh.normals);
    let point = *positions.get(a)? * b0 + *positions.get(b)? * b1 + *positions.get(c)? * b2;
    let normal = (*normals.get(a)? * b0 + *normals.get(b)? * b1 + *normals.get(c)? * b2).try_normalize();
    Some((point, normal))
}

/// Whether the G-buffer owner of `texel` has the same surface point (within `tolerance2`, squared
/// distance) and shading normal (cosine at least [`SAME_NORMAL_COS`]) as `point`/`normal`: then
/// the owner's own scan decides the texel exactly as this one would, so this one can skip it.
fn same_as_owner(mesh: &Mesh, gbuf: &UvGBuffer, owner: u32, texel: usize, point: Vec3, normal: Option<Vec3>, tolerance2: f32) -> bool {
    owner_surface(mesh, gbuf, owner, texel)
        .is_some_and(|(q, n)| q.distance_squared(point) <= tolerance2 && normal.zip(n).is_some_and(|(a, b)| a.dot(b) >= SAME_NORMAL_COS))
}

/// Whether `point` lies in the dab of `stamp`: within its footprint (`sqrt 2` radii in the
/// stamp plane) and within its depth along the stamp normal.
fn in_dab(stamp: &Stamp, point: Vec3) -> bool {
    let offset = point - stamp.center;
    let local_x = offset.dot(stamp.tangent) / stamp.radius;
    let local_y = offset.dot(stamp.bitangent) / stamp.radius;
    local_x * local_x + local_y * local_y <= 2.0 && offset.dot(stamp.normal).abs() <= stamp.radius * stamp.depth
}

/// Barycentric weights (of vertices 1 and 2) of texel point `p` in the texel-space triangle
/// `uv`, edges included as in the G-buffer; None outside or for a degenerate triangle.
fn uv_bary(uv: [Vec2; 3], p: [f32; 2]) -> Option<[f32; 2]> {
    let edge = |a: Vec2, b: Vec2, p: Vec2| (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
    let [pa, pb, pc] = uv;
    let p = Vec2::from(p);
    let area = edge(pa, pb, pc);
    if area.abs() < MIN_UV_TRIANGLE_AREA {
        return None;
    }
    let sign = area.signum();
    let (w0, w1, w2) = (edge(pb, pc, p) * sign, edge(pc, pa, p) * sign, edge(pa, pb, p) * sign);
    let eps = -UV_EDGE_SLACK * area.abs();
    if w0 < eps || w1 < eps || w2 < eps {
        return None;
    }
    let inv = 1.0 / area.abs();
    Some([w1 * inv, w2 * inv])
}

/// Stroke alpha covering whole triangles (polygon fill): every texel of `tris` gets alpha 1.
/// With overlapping UVs a selected triangle also fills the texels it covers that another part
/// owns in the G-buffer.
pub fn fill_triangles(canvas: &mut StrokeCanvas, mesh: &Mesh, material: usize, gbuf: &UvGBuffer, tris: &BTreeSet<u32>) {
    fill_coverage_surfaces(canvas, mesh, material, gbuf, |_, surface| if tris.contains(&surface.tri) { 1.0 } else { 0.0 });
}

/// One-shot fill of the texture set's texels: `coverage(texel index, triangle)` gives each
/// covered texel's alpha (lasso and polygon fills).
pub fn fill_coverage(canvas: &mut StrokeCanvas, gbuf: &UvGBuffer, coverage: impl Fn(usize, u32) -> f32 + Sync) {
    let w = gbuf.width.max(1);
    canvas.fit(gbuf);
    canvas.texels = gbuf
        .tri
        .par_iter()
        .enumerate()
        .filter(|(_, t)| **t != NO_TRI)
        .filter_map(|(i, t)| {
            let a = coverage(i, *t).min(1.0);
            (a > 0.0).then_some(((i as u32) % w, (i as u32) / w, a))
        })
        .collect();
    canvas.add_stamp([0.0; 2], None);
}

/// One-shot fill considering every part that covers each texel: `coverage(texel, surface)` runs
/// for the G-buffer owner's surface and, when the layout has overlapping UVs, for every other
/// triangle of `material` covering that texel too; a texel takes the strongest coverage of the
/// parts evaluated. A part with the owner's surface point and normal (a plain edge two
/// neighbours share) is not evaluated where the owner already has coverage: it is taken to get
/// the owner's coverage there, so `coverage` must give such coincident points the same value.
/// Where the owner has none (a polygon fill can select a coincident part but not its owner),
/// that part is evaluated. Without overlaps this is exactly the single-owner fill.
pub fn fill_coverage_surfaces(canvas: &mut StrokeCanvas, mesh: &Mesh, material: usize, gbuf: &UvGBuffer, coverage: impl Fn(usize, &Surface) -> f32 + Sync) {
    let w = gbuf.width.max(1);
    canvas.fit(gbuf);
    let mut texels: Vec<(u32, u32, f32)> = gbuf
        .tri
        .par_iter()
        .enumerate()
        .filter(|(_, t)| **t != NO_TRI)
        .filter_map(|(i, _)| {
            let alpha = gbuf.surface(mesh, i).map_or(0.0, |surface| coverage(i, &surface).min(1.0));
            (alpha > 0.0).then_some(((i as u32) % w, (i as u32) / w, alpha))
        })
        .collect();

    // Only a layout with overlapping UVs can have another part covering an owned texel;
    // without overlaps the fill stays exactly the single-owner path. Only the texels a
    // non-owner part actually covers are kept, so a small fill on a large mirrored mesh stays
    // small in memory.
    if gbuf.overlaps > 0 {
        let mut owner_covered = vec![false; gbuf.tri.len()];
        for &(x, y, _) in &texels {
            if let Some(covered) = owner_covered.get_mut((y * w + x) as usize) {
                *covered = true;
            }
        }
        let triangles: Vec<usize> = mesh.triangles_of(material).collect();
        let shared: Vec<(u32, u32, f32)> = triangles
            .par_iter()
            .flat_map_iter(|&triangle| {
                let mut covered = Vec::new();
                let skip_same = |texel: usize| owner_covered.get(texel).copied().unwrap_or(false);
                for_each_non_owner_texel(mesh, gbuf, triangle, skip_same, |texel, bary| {
                    let alpha = surface_at(mesh, triangle as u32, bary[0], bary[1]).map_or(0.0, |surface| coverage(texel, &surface).min(1.0));
                    if alpha > 0.0 {
                        covered.push(((texel as u32) % w, (texel as u32) / w, alpha));
                    }
                });
                covered
            })
            .collect();
        if !shared.is_empty() {
            // The strongest coverage of each texel wins, as for a stamp crossing shared UVs
            texels.extend(shared);
            texels.sort_unstable_by(|a, b| (a.1, a.0).cmp(&(b.1, b.0)).then(b.2.total_cmp(&a.2)));
            texels.dedup_by_key(|t| (t.0, t.1));
        }
    }
    canvas.texels = texels;
    canvas.add_stamp([0.0; 2], None);
}

/// Calls `visit(texel, barycentrics)` for every texel `triangle` covers that another triangle
/// owns in the G-buffer, except where the owner has the same surface point and shading normal
/// (a plain edge two neighbours share, as in [`scan_triangle`]) and `skip_same(texel)` holds.
fn for_each_non_owner_texel(mesh: &Mesh, gbuf: &UvGBuffer, triangle: usize, skip_same: impl Fn(usize) -> bool, mut visit: impl FnMut(usize, [f32; 2])) {
    let Some([a, b, c]) = mesh.tri(triangle) else { return };
    let (Some(uv_a), Some(uv_b), Some(uv_c)) = (mesh.uvs.get(a), mesh.uvs.get(b), mesh.uvs.get(c)) else { return };
    let (Some(pa), Some(pb), Some(pc)) = (mesh.positions.get(a), mesh.positions.get(b), mesh.positions.get(c)) else { return };
    let (Some(na), Some(nb), Some(nc)) = (mesh.normals.get(a), mesh.normals.get(b), mesh.normals.get(c)) else { return };

    let size = Vec2::new(gbuf.width as f32, gbuf.height as f32);
    let uv_texels = [*uv_a * size, *uv_b * size, *uv_c * size];
    let x0 = (uv_a.x.min(uv_b.x).min(uv_c.x) * gbuf.width as f32).floor().max(0.0) as u32;
    let x1 = ((uv_a.x.max(uv_b.x).max(uv_c.x) * gbuf.width as f32).ceil().max(0.0) as u32).min(gbuf.width);
    let y0 = (uv_a.y.min(uv_b.y).min(uv_c.y) * gbuf.height as f32).floor().max(0.0) as u32;
    let y1 = ((uv_a.y.max(uv_b.y).max(uv_c.y) * gbuf.height as f32).ceil().max(0.0) as u32).min(gbuf.height);
    let world_area = (*pb - *pa).cross(*pc - *pa).length();
    let tolerance2 = world_area * SAME_POINT_AREA_FRACTION;

    for y in y0..y1 {
        for x in x0..x1 {
            let texel = (y * gbuf.width + x) as usize;
            let owner = gbuf.tri.get(texel).copied().unwrap_or(NO_TRI);
            if owner == NO_TRI || owner == triangle as u32 {
                continue;
            }
            let Some(bary) = uv_bary(uv_texels, [x as f32 + 0.5, y as f32 + 0.5]) else { continue };
            let b0 = 1.0 - bary[0] - bary[1];
            let point = *pa * b0 + *pb * bary[0] + *pc * bary[1];
            let normal = (*na * b0 + *nb * bary[0] + *nc * bary[1]).try_normalize();
            if skip_same(texel) && same_as_owner(mesh, gbuf, owner, texel, point, normal, tolerance2) {
                continue;
            }
            visit(texel, bary);
        }
    }
}

/// Every non-owner cover of `material`'s texels as `(texel, triangle, barycentrics)`.
#[cfg(test)]
fn non_owner_covers(mesh: &Mesh, material: usize, gbuf: &UvGBuffer) -> Vec<(usize, u32, [f32; 2])> {
    let mut covers = Vec::new();
    for triangle in mesh.triangles_of(material) {
        for_each_non_owner_texel(mesh, gbuf, triangle, |_| true, |texel, bary| covers.push((texel, triangle as u32, bary)));
    }
    covers
}

#[cfg(test)]
mod tests {
    use super::*;
    use texturecraft_geom::primitives;

    #[test]
    fn tilted_normals_do_not_hide_a_visible_grazing_plane() {
        let mut plane = primitives::plane(2.0, 8);
        plane.normals.fill(Vec3::new(0.0, 0.866_025_4, -0.5));
        let camera = looking_down(3.0);
        let all = painted(&plane, &camera, Vec3::ZERO, 0.3, false, false);
        let visible = painted(&plane, &camera, Vec3::ZERO, 0.3, false, true);

        let to_eye = camera.eye().normalize();
        assert!(plane.normals.first().is_some_and(|normal| normal.dot(to_eye) < 0.0));
        assert!(Vec3::Y.dot(to_eye) > 0.0, "the geometric plane faces the eye");
        assert!(all > 1000, "the stamp reaches the plane");
        assert_eq!(visible, all, "tilted shading normals must not move the ray below the plane");
    }

    #[test]
    fn mirrored_stamp_accepts_a_source_behind_its_surface() {
        use texturecraft_geom::glam::{Mat3, Vec2};

        let corners = [Vec3::new(-1.0, 0.03, -1.0), Vec3::new(1.0, 0.03, -1.0), Vec3::new(1.0, 0.03, 1.0), Vec3::new(-1.0, 0.03, 1.0)];
        let source_corners = corners.map(|point| Vec3::new(point.x, -0.02, point.z));
        let uvs = [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y].into_iter().chain([Vec2::ZERO; 4]).collect();
        let indices = [0, 2, 1, 0, 3, 2, 4, 6, 5, 4, 7, 6].to_vec();
        let mesh = Mesh::from_parts(corners.into_iter().chain(source_corners).collect(), None, uvs, indices, "asymmetric mirror").unwrap();
        let camera = looking_down(45.0);
        let bvh = Bvh::new(&mesh);
        let gbuf = UvGBuffer::new(&mesh, 0, 128, 128);
        let depth = EyeDepth::render(&mesh, &camera, 480, 270);
        let context = RasterCtx {
            mesh: &mesh,
            bvh: &bvh,
            gbuf: &gbuf,
            material: 0,
            depth: Some(&depth),
            eye: camera.eye(),
            backface_culling: false,
            angle_fade: (89.0, 90.0),
            shape: Shape { alpha: crate::BrushAlpha::Round, image: None, library: None, params: Default::default(), level: 0 },
        };
        let stamp = Stamp {
            center: Vec3::new(0.0, 0.03, 0.0),
            normal: Vec3::Y,
            tangent: Vec3::X,
            bitangent: Vec3::Z,
            radius: 0.3,
            flow: 1.0,
            hardness: 0.9,
            depth: 1.0,
            seed: 0,
            source: Some(crate::StampSource { origin: Vec3::ZERO, to_source: Mat3::from_diagonal(Vec3::new(1.0, -1.0, 1.0)) }),
        };
        let mut canvas = StrokeCanvas::new(128, 128);
        let mapped = Vec3::new(0.0, -0.03, 0.0);
        let to_eye = (camera.eye() - mapped).normalize();

        assert_eq!(stamp.source.map(|source| source.point(stamp.center)), Some(mapped));
        assert!(stamp.radius * stamp.depth > 0.01, "the mapped point is inside the off-surface allowance");
        assert!(bvh.closest(mapped, to_eye, stamp.radius * stamp.depth).is_some(), "the old exact ray hits the source surface");
        assert!(!depth.visible(mapped), "the unshifted depth query rejects the mapped point");
        assert!(depth.visible(mapped + to_eye * stamp.radius * stamp.depth), "the off-surface query accepts it");
        rasterize(&mut canvas, &context, &[stamp]);

        assert!(from_u16(canvas.alpha.get(64, 64)[0]) > 0.9, "the mirrored stamp paints the visible copy texel");
    }

    #[test]
    fn grazing_ray_detects_a_sheet_inside_the_depth_allowance() {
        let positions = vec![Vec3::new(-0.2, -0.2, 0.005), Vec3::new(0.2, -0.2, 0.005), Vec3::new(0.0, 0.2, 0.005)];
        let mesh = Mesh::from_parts(positions, None, vec![texturecraft_geom::glam::Vec2::ZERO; 3], vec![0, 1, 2], "thin sheet").unwrap();
        let camera = looking_down(3.0);
        let mesh_bvh = Bvh::new(&mesh);
        let uv_buffer = UvGBuffer::new(&mesh, 0, 4, 4);
        let depth = EyeDepth::render(&mesh, &camera, 480, 270);
        let context = RasterCtx {
            mesh: &mesh,
            bvh: &mesh_bvh,
            gbuf: &uv_buffer,
            material: 0,
            depth: Some(&depth),
            eye: camera.eye(),
            backface_culling: true,
            angle_fade: (89.0, 90.0),
            shape: Shape { alpha: crate::BrushAlpha::Round, image: None, library: None, params: Default::default(), level: 0 },
        };
        let point = Vec3::ZERO;
        let to_eye = (camera.eye() - point).normalize();
        let pixels_per_unit = depth.height as f32 * depth.view_proj.row(1).truncate().length();
        let facing = Vec3::Y.dot(to_eye);
        let skip = grazing_allowance(&depth, point, facing, pixels_per_unit);

        assert!(skip > 0.005 / to_eye.z, "the sheet lies inside the allowance band");
        assert_eq!(depth.visibility(point), (false, true));
        assert!(depth.visible(point + to_eye * skip), "the allowance alone marks the hidden point visible");
        assert!(!surface_visible(&context, &depth, point, Vec3::Y, to_eye, skip, 0.0));
    }

    #[test]
    fn orthographic_occlusion_ray_stays_above_an_off_axis_point() {
        let positions = vec![Vec3::new(0.9, -0.2, 1.0), Vec3::new(1.1, -0.2, 1.0), Vec3::new(1.0, 0.2, 1.0)];
        let mesh = Mesh::from_parts(positions, None, vec![texturecraft_geom::glam::Vec2::ZERO; 3], vec![0, 1, 2], "blocker").unwrap();
        let camera = texturecraft_geom::OrbitCamera { pitch: 0.0, ortho: true, ..Default::default() };
        let mesh_bvh = Bvh::new(&mesh);
        let uv_buffer = UvGBuffer::new(&mesh, 0, 4, 4);
        let depth = EyeDepth::render(&mesh, &camera, 128, 128);
        let context = RasterCtx {
            mesh: &mesh,
            bvh: &mesh_bvh,
            gbuf: &uv_buffer,
            material: 0,
            depth: Some(&depth),
            eye: camera.eye(),
            backface_culling: true,
            angle_fade: (89.0, 90.0),
            shape: Shape { alpha: crate::BrushAlpha::Round, image: None, library: None, params: Default::default(), level: 0 },
        };
        let point = Vec3::new(1.0, 0.0, 0.0);
        let to_eye = (camera.eye() - point).normalize();

        assert!(!ray_reaches_eye(&context, &depth, point, Vec3::Z, to_eye));
    }

    #[test]
    fn orthographic_ray_rejects_points_on_or_behind_the_eye_plane() {
        let mesh = primitives::plane(2.0, 8);
        let camera = texturecraft_geom::OrbitCamera { ortho: true, ..Default::default() };
        let bvh = Bvh::new(&mesh);
        let gbuf = UvGBuffer::new(&mesh, 0, 4, 4);
        let mut depth = EyeDepth::render(&mesh, &camera, 4, 4);
        depth.dist.fill(0.1);
        depth.dist[10] = f32::MAX;
        let context = RasterCtx {
            mesh: &mesh,
            bvh: &bvh,
            gbuf: &gbuf,
            material: 0,
            depth: Some(&depth),
            eye: camera.eye(),
            backface_culling: false,
            angle_fade: (89.0, 90.0),
            shape: Shape { alpha: crate::BrushAlpha::Round, image: None, library: None, params: Default::default(), level: 0 },
        };
        let to_eye = -camera.forward();
        let behind = context.eye + to_eye;
        let near = context.eye - to_eye * (depth.bias * RAY_START_PER_BIAS * 0.5);

        assert_eq!(depth.visibility(behind), (false, true), "the uncertain depth reaches the exact ray fallback");
        assert!(!surface_visible(&context, &depth, behind, to_eye, to_eye, 0.0, 0.0));
        assert!(!ray_reaches_eye(&context, &depth, context.eye, to_eye, to_eye));
        assert!(ray_reaches_eye(&context, &depth, near, to_eye, to_eye), "the existing near-eye fallback remains accepted");
        assert!(ray_reaches_eye(&context, &depth, Vec3::splat(f32::NAN), to_eye, to_eye), "nonfinite input retains its fallback");
    }

    #[test]
    fn orthographic_stamps_do_not_paint_behind_an_off_axis_shelf() {
        let floor = [Vec3::new(-2.0, 0.0, -2.0), Vec3::new(2.0, 0.0, -2.0), Vec3::new(2.0, 0.0, 2.0), Vec3::new(-2.0, 0.0, 2.0)];
        let shelf = [Vec3::new(0.95, 0.025, -2.0), Vec3::new(1.05, 0.025, -2.0), Vec3::new(1.05, 0.025, 2.0), Vec3::new(0.95, 0.025, 2.0)];
        let floor_uvs = floor.iter().map(|point| texturecraft_geom::glam::Vec2::new((point.x + 2.0) / 4.0, (point.z + 2.0) / 4.0));
        let uvs = floor_uvs.chain([texturecraft_geom::glam::Vec2::ZERO; 4]).collect();
        let quad_indices = [0u32, 2, 1, 0, 3, 2];
        let indices = quad_indices.iter().copied().chain(quad_indices.iter().map(|index| index + 4)).collect();
        let mesh = Mesh::from_parts(floor.into_iter().chain(shelf).collect(), None, uvs, indices, "floor and shelf").unwrap();
        let camera = texturecraft_geom::OrbitCamera { ortho: true, ..looking_down(3.0) };
        let center = Vec3::new(1.0, 0.0, 0.0);
        let depth = EyeDepth::render(&mesh, &camera, 480, 270);
        let to_eye = -camera.forward();
        let pixels_per_unit = depth.height as f32 * depth.view_proj.row(1).truncate().length();
        let skip = grazing_allowance(&depth, center, Vec3::Y.dot(to_eye), pixels_per_unit);

        assert_eq!(depth.visibility(center + to_eye * skip), (false, true), "the stamp center requires the exact visibility test");

        let all = painted_texels(&mesh, &camera, center, 0.2, false, false);
        let visible = painted_texels(&mesh, &camera, center, 0.2, false, true);

        // Columns 191 and 192 lie strictly beneath the shelf at x = 1
        assert!(all.iter().any(|&(x, _)| (191..=192).contains(&x)), "the stamp covers the hidden floor");
        assert!(!visible.is_empty(), "the floor beside the shelf remains paintable");
        assert!(!visible.iter().any(|&(x, _)| (191..=192).contains(&x)), "the shelf hides the floor in the orthographic view");
    }

    /// Texels a stamp of `radius` at `center` paints (alpha above 1 %) on `mesh` seen by `camera`,
    /// with the brush's visibility test (as a 3D stroke) or without it.
    fn painted(mesh: &Mesh, camera: &texturecraft_geom::OrbitCamera, center: Vec3, radius: f32, culling: bool, visibility: bool) -> usize {
        painted_texels(mesh, camera, center, radius, culling, visibility).len()
    }

    fn painted_texels(mesh: &Mesh, camera: &texturecraft_geom::OrbitCamera, center: Vec3, radius: f32, culling: bool, visibility: bool) -> Vec<(u32, u32)> {
        let mesh_bvh = Bvh::new(mesh);
        let uv_buffer = UvGBuffer::new(mesh, 0, 256, 256);
        let mut canvas = StrokeCanvas::new(256, 256);

        // Half a 960×540 viewport, as the session renders it for a stroke
        let depth = EyeDepth::render(mesh, camera, 480, 270);
        let context = RasterCtx {
            mesh,
            bvh: &mesh_bvh,
            gbuf: &uv_buffer,
            material: 0,
            depth: visibility.then_some(&depth),
            eye: camera.eye(),
            backface_culling: culling,
            angle_fade: (89.0, 90.0),
            shape: Shape { alpha: crate::BrushAlpha::Round, image: None, library: None, params: Default::default(), level: 0 },
        };
        let stamp =
            Stamp { center, normal: Vec3::Y, tangent: Vec3::X, bitangent: Vec3::Z, radius, flow: 1.0, hardness: 0.9, depth: 1.0, seed: 0, source: None };

        rasterize(&mut canvas, &context, &[stamp]);

        (0..256).flat_map(|y| (0..256).map(move |x| (x, y))).filter(|&(x, y)| from_u16(canvas.alpha.get(x, y)[0]) > 0.01).collect()
    }

    fn looking_down(pitch_degrees: f32) -> texturecraft_geom::OrbitCamera {
        texturecraft_geom::OrbitCamera { pitch: pitch_degrees.to_radians(), ..Default::default() }
    }

    /// A plane seen almost edge-on: every texel of the stamp is in plain view, so the brush must
    /// paint all of them. The coarse depth buffer used to call many hidden, and strokes painted at
    /// a steep angle came out in stripes and jagged gaps.
    #[test]
    fn a_surface_seen_at_a_grazing_angle_takes_the_whole_stamp() {
        let plane = primitives::plane(2.0, 8);

        for pitch in [10.0, 3.0, 1.0] {
            let all = painted(&plane, &looking_down(pitch), Vec3::ZERO, 0.3, true, false);
            let seen = painted(&plane, &looking_down(pitch), Vec3::ZERO, 0.3, true, true);

            assert!(all > 1000, "the stamp covers the plane: {all}");
            assert_eq!(seen, all, "at {pitch}° every texel the stamp covers is visible");
        }
    }

    /// A shelf over half of a floor: under it the brush paints nothing, steep angle or not, while
    /// the open half takes the stamp.
    #[test]
    fn geometry_in_front_still_hides_what_is_behind_it() {
        let floor = [Vec3::new(-1.0, 0.0, -1.0), Vec3::new(1.0, 0.0, -1.0), Vec3::new(1.0, 0.0, 1.0), Vec3::new(-1.0, 0.0, 1.0)];
        let shelf = [Vec3::new(-1.0, 0.3, -1.0), Vec3::new(0.0, 0.3, -1.0), Vec3::new(0.0, 0.3, 1.0), Vec3::new(-1.0, 0.3, 1.0)];
        let uv = |point: Vec3| texturecraft_geom::glam::Vec2::new((point.x + 1.0) / 2.0, (point.z + 1.0) / 2.0);

        // The shelf maps to one corner point of the texture, so only the floor has texels
        let uvs = floor.iter().map(|p| uv(*p)).chain([texturecraft_geom::glam::Vec2::ONE; 4]).collect();

        // Wound to face up (+Y), toward the camera
        let quad_indices = [0u32, 2, 1, 0, 3, 2];
        let indices = quad_indices.iter().copied().chain(quad_indices.iter().map(|i| i + 4)).collect();
        let mesh = Mesh::from_parts(floor.into_iter().chain(shelf).collect(), None, uvs, indices, "floor and shelf").unwrap();

        for pitch in [60.0, 30.0] {
            let camera = looking_down(pitch);
            let open = Vec3::new(0.5, 0.0, -0.5);
            let open_coverage = painted(&mesh, &camera, open, 0.2, true, false);
            let visible_coverage = painted(&mesh, &camera, open, 0.2, true, true);

            assert!(open_coverage > 100, "the stamp covers the open half");
            assert_eq!(visible_coverage, open_coverage, "the open half takes the stamp at {pitch}°");

            let under = Vec3::new(-0.5, 0.0, -0.5);

            assert!(painted(&mesh, &camera, under, 0.2, true, false) > 100, "the stamp reaches under the shelf");
            assert_eq!(painted(&mesh, &camera, under, 0.2, true, true), 0, "the shelf hides the floor under it at {pitch}°");

            // The depth buffer cannot resolve the shelf edge; the exact ray decides
            let edge = Vec3::new(0.0, 0.0, -0.5);
            let all = painted_texels(&mesh, &camera, edge, 0.2, true, false);
            let seen = painted_texels(&mesh, &camera, edge, 0.2, true, true);
            let open: Vec<_> = all.iter().filter(|t| t.0 >= 129).copied().collect();

            assert!(open.len() > 100 && all.len() > open.len() + 100, "the stamp straddles the edge");
            assert!(open.iter().all(|t| seen.contains(t)), "every open texel is painted at {pitch}°");
            assert!(seen.iter().all(|t| t.0 >= 127), "nothing under the shelf is painted at {pitch}°");
        }
    }

    /// A stamp at the far edge of a grazing plane: the pixels beyond the edge are empty, so the
    /// texels at the edge lie farther than every finite neighbour. They are in plain view, so they
    /// must still be painted (the buffer can't prove them hidden, the exact test must decide).
    #[test]
    fn the_far_edge_of_a_grazing_surface_takes_paint() {
        let plane = primitives::plane(2.0, 8);

        for culling in [true, false] {
            for pitch in [10.0, 3.0, 1.0, -3.0] {
                if culling && pitch < 0.0 {
                    continue;
                }

                for edge in [Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 0.0, 1.0), Vec3::new(-1.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)] {
                    let all = painted_texels(&plane, &looking_down(pitch), edge, 0.3, culling, false);
                    let seen = painted_texels(&plane, &looking_down(pitch), edge, 0.3, culling, true);

                    assert!(all.len() > 200, "the stamp covers part of the plane: {}", all.len());
                    assert_eq!(seen.len(), all.len(), "edge {edge} at {pitch} degrees (culling {culling}): every texel is in view");
                }
            }
        }
    }

    /// With backface culling off, a single-sided surface seen from behind still takes paint: the
    /// exact test starts on the eye's side of the surface, so it doesn't hit the surface itself.
    #[test]
    fn a_back_face_with_culling_off_takes_paint() {
        let plane = primitives::plane(2.0, 8);

        for pitch in [-45.0, -3.0] {
            let all = painted(&plane, &looking_down(pitch), Vec3::ZERO, 0.3, false, false);

            assert!(all > 1000);
            assert_eq!(painted(&plane, &looking_down(pitch), Vec3::ZERO, 0.3, false, true), all, "from below at {pitch}°");
        }
    }

    /// Stamps straddling a sphere's perspective silhouette exercise visible and hidden texels.
    /// `cargo test --release -p texturecraft-paint --lib -- --ignored benchmark_silhouette --nocapture`
    #[test]
    #[ignore = "release performance measurement"]
    fn benchmark_silhouette_stamps() {
        let sphere = primitives::sphere(1.0, 256, 128);
        let mesh_bvh = Bvh::new(&sphere);
        let uv_buffer = UvGBuffer::new(&sphere, 0, 2048, 2048);
        let camera = looking_down(0.0);
        let depth = EyeDepth::render(&sphere, &camera, 960, 540);
        let context = RasterCtx {
            mesh: &sphere,
            bvh: &mesh_bvh,
            gbuf: &uv_buffer,
            material: 0,
            depth: Some(&depth),
            eye: camera.eye(),
            backface_culling: false,
            angle_fade: (89.0, 90.0),
            shape: Shape { alpha: crate::BrushAlpha::Round, image: None, library: None, params: Default::default(), level: 0 },
        };

        // A silhouette normal is perpendicular to the direction from the surface to the eye
        let silhouette_z = 1.0 / camera.eye().z;
        let silhouette_radius = (1.0 - silhouette_z * silhouette_z).sqrt();
        let stamps: Vec<Stamp> = (0..64)
            .map(|stamp_index| {
                let angle = stamp_index as f32 / 64.0 * std::f32::consts::TAU;
                let center = Vec3::new(silhouette_radius * angle.cos(), silhouette_radius * angle.sin(), silhouette_z);
                let tangent = (camera.eye() - center).normalize();
                Stamp {
                    center,
                    normal: center,
                    tangent,
                    bitangent: center.cross(tangent),
                    radius: 0.15,
                    flow: 1.0,
                    hardness: 0.9,
                    depth: 1.0,
                    seed: stamp_index,
                    source: None,
                }
            })
            .collect();

        let painted_count = |canvas: &StrokeCanvas| {
            canvas.alpha.allocated().filter_map(|(x, y)| canvas.alpha.tile(x, y)).map(|tile| tile.iter().filter(|&&alpha| alpha > 0).count()).sum::<usize>()
        };
        let mut visible = StrokeCanvas::new(2048, 2048);
        rasterize(&mut visible, &context, &stamps);
        let visible_texels = painted_count(&visible);
        drop(visible);
        let mut all = StrokeCanvas::new(2048, 2048);
        rasterize(&mut all, &RasterCtx { depth: None, ..context }, &stamps);
        let all_texels = painted_count(&all);
        drop(all);

        assert!(visible_texels > 0, "the benchmark must exercise visible paint");
        assert!(visible_texels < all_texels, "the benchmark must also reject hidden texels");
        eprintln!("silhouette coverage: {visible_texels} visible texels / {all_texels} without visibility");

        let mut elapsed_ms = Vec::new();
        for _ in 0..9 {
            let mut canvas = StrokeCanvas::new(2048, 2048);
            let start = std::time::Instant::now();
            rasterize(&mut canvas, &context, &stamps);
            elapsed_ms.push(start.elapsed().as_secs_f64() * 1000.0);
        }

        eprintln!("elapsed milliseconds: {elapsed_ms:?}");
        elapsed_ms.sort_by(f64::total_cmp);
        eprintln!("64 silhouette stamps at 2048²: median {:.2} ms, range {:.2}..{:.2} ms", elapsed_ms[4], elapsed_ms[0], elapsed_ms[8]);
    }

    #[test]
    fn one_stamp_on_a_plane_paints_a_disc() {
        let mesh = primitives::plane(2.0, 8);
        let bvh = Bvh::new(&mesh);
        let uv_buffer = UvGBuffer::new(&mesh, 0, 128, 128);
        let mut canvas = StrokeCanvas::new(128, 128);
        let context = RasterCtx {
            mesh: &mesh,
            bvh: &bvh,
            gbuf: &uv_buffer,
            material: 0,
            depth: None,
            eye: Vec3::new(0.0, 5.0, 0.0),
            backface_culling: true,
            angle_fade: (70.0, 85.0),
            shape: Shape { alpha: crate::BrushAlpha::Round, image: None, library: None, params: Default::default(), level: 0 },
        };
        let stamp = Stamp {
            center: Vec3::ZERO,
            normal: Vec3::Y,
            tangent: Vec3::X,
            bitangent: Vec3::Z,
            radius: 0.25,
            flow: 1.0,
            hardness: 0.9,
            depth: 1.0,
            seed: 0,
            source: None,
        };

        rasterize(&mut canvas, &context, &[stamp]);

        // Plane is 2 units over 128 texels: radius 0.25 = 16 texels around the center (64, 64)
        let at = |x: u32, y: u32| from_u16(canvas.alpha.get(x, y)[0]);
        assert!(at(64, 64) > 0.99);
        assert!(at(64 + 12, 64) > 0.9);
        assert!(at(64 + 20, 64) < 0.01);
        assert!(!canvas.dirty.is_empty());

        // Backface culling keeps the underside unpainted
        let mut underside = StrokeCanvas::new(128, 128);
        let below = RasterCtx { eye: Vec3::new(0.0, -5.0, 0.0), ..context };

        rasterize(&mut underside, &below, &[stamp]);

        assert!(underside.dirty.is_empty());
    }

    /// A mesh part mapped to the same UVs as another part (a mirrored/symmetric model): a
    /// stroke on either part must paint the shared texels, not only the part that owns them
    /// in the G-buffer.
    #[test]
    fn parts_sharing_uvs_are_both_paintable() {
        // Two copies of one subdivided quad, 10 units apart along Z, with identical UVs.
        let part = primitives::plane(2.0, 2);
        let n = part.positions.len() as u32;
        let positions: Vec<Vec3> = part.positions.iter().copied().chain(part.positions.iter().map(|p| *p + Vec3::new(0.0, 0.0, 10.0))).collect();
        let uvs: Vec<Vec2> = part.uvs.iter().chain(part.uvs.iter()).copied().collect();
        let indices: Vec<u32> = part.indices.iter().copied().chain(part.indices.iter().map(|i| i + n)).collect();
        let mesh = Mesh::from_parts(positions, None, uvs, indices, "two parts").unwrap();
        let bvh = Bvh::new(&mesh);
        let gbuf = UvGBuffer::new(&mesh, 0, 128, 128);
        assert!(gbuf.overlaps > 0, "both parts cover the same texels");

        // The same quad alone: the reference footprint of one stamp.
        let lone = primitives::plane(2.0, 2);
        let lone_bvh = Bvh::new(&lone);
        let lone_gbuf = UvGBuffer::new(&lone, 0, 128, 128);

        let stamp = |z: f32| Stamp {
            center: Vec3::new(0.0, 0.0, z),
            normal: Vec3::Y,
            tangent: Vec3::X,
            bitangent: Vec3::Z,
            radius: 0.25,
            flow: 1.0,
            hardness: 0.9,
            depth: 1.0,
            seed: 0,
            source: None,
        };
        fn context<'a>(mesh: &'a Mesh, bvh: &'a Bvh, gbuf: &'a UvGBuffer, z: f32) -> RasterCtx<'a> {
            RasterCtx {
                mesh,
                bvh,
                gbuf,
                material: 0,
                depth: None,
                eye: Vec3::new(0.0, 5.0, z),
                backface_culling: true,
                angle_fade: (70.0, 85.0),
                shape: Shape { alpha: crate::BrushAlpha::Round, image: None, library: None, params: Default::default(), level: 0 },
            }
        }
        let painted = |canvas: &StrokeCanvas| {
            (0..128).flat_map(|y| (0..128).map(move |x| (x, y))).filter(|&(x, y)| from_u16(canvas.alpha.get(x, y)[0]) > 0.01).collect::<Vec<_>>()
        };

        let mut reference = StrokeCanvas::new(128, 128);
        rasterize(&mut reference, &context(&lone, &lone_bvh, &lone_gbuf, 0.0), &[stamp(0.0)]);
        let reference_texels = painted(&reference);
        assert!(reference_texels.len() > 200, "the lone part takes the stamp: {}", reference_texels.len());

        for z in [0.0, 10.0] {
            let mut canvas = StrokeCanvas::new(128, 128);
            rasterize(&mut canvas, &context(&mesh, &bvh, &gbuf, z), &[stamp(z)]);
            assert_eq!(painted(&canvas), reference_texels, "a stroke on the part at z={z} paints the same texels as on a lone part");
            assert!(from_u16(canvas.alpha.get(64, 64)[0]) > 0.99, "the part at z={z} takes the stamp center");
            assert!(!canvas.dirty.is_empty(), "the stroke on the part at z={z} touches tiles");
        }
    }

    /// Scan every triangle of `mesh` with a stamp at its center; asserts that no triangle
    /// counts a texel as shared-UV (which would send the stamp through the sort/dedup path)
    /// and returns how many texels the stamp painted.
    fn scan_all_triangles(mesh: &Mesh, bvh: &Bvh, gbuf: &UvGBuffer, radius: f32) -> usize {
        let stamp = Stamp {
            center: Vec3::ZERO,
            normal: Vec3::Y,
            tangent: Vec3::X,
            bitangent: Vec3::Z,
            radius,
            flow: 1.0,
            hardness: 0.9,
            depth: 1.0,
            seed: 0,
            source: None,
        };
        let context = RasterCtx {
            mesh,
            bvh,
            gbuf,
            material: 0,
            depth: None,
            eye: Vec3::new(0.0, 5.0, 0.0),
            backface_culling: true,
            angle_fade: (70.0, 85.0),
            shape: Shape { alpha: crate::BrushAlpha::Round, image: None, library: None, params: Default::default(), level: 0 },
        };
        let (fade_hi, fade_lo) = (70.0f32.to_radians().cos(), 85.0f32.to_radians().cos());

        let mut texels = 0;
        for t in 0..mesh.triangle_count() as u32 {
            if let Some((t_texels, _, shared)) = scan_triangle(&context, &stamp, t, gbuf.width, gbuf.height, fade_lo, fade_hi, 1.0) {
                assert!(!shared, "triangle {t} counts a texel owned by a neighbour as shared-UV");
                texels += t_texels.len();
            }
        }
        texels
    }

    /// A mesh without overlapping UVs never takes the shared-UV path: with no overlaps in
    /// the G-buffer, stamps keep the single-owner scan, so painting is not slower than before.
    #[test]
    fn a_mesh_without_shared_uvs_never_takes_the_shared_path() {
        let mesh = primitives::plane(2.0, 8);
        let bvh = Bvh::new(&mesh);
        let gbuf = UvGBuffer::new(&mesh, 0, 128, 128);
        assert_eq!(gbuf.overlaps, 0, "a plain subdivided plane has no overlapping UVs");
        assert!(scan_all_triangles(&mesh, &bvh, &gbuf, 0.6) > 500, "the stamp covers a good part of the plane");
    }

    /// A mesh that has shared UVs somewhere (a far-away triangle with the first triangle's
    /// UVs) still keeps ordinary stamps off the shared path: a texel a triangle's edge runs
    /// through belongs to the neighbouring triangle but is the same surface point, painted
    /// once by its owner.
    #[test]
    fn regular_parts_of_a_mesh_with_shared_uvs_do_not_take_the_shared_path() {
        let plane = primitives::plane(2.0, 8);
        let [a, b, c] = plane.tri(0).unwrap();
        let n = plane.positions.len() as u32;
        let positions: Vec<Vec3> = plane.positions.iter().copied().chain([a, b, c].iter().map(|&i| plane.positions[i] + Vec3::new(0.0, 0.0, 10.0))).collect();
        let uvs: Vec<Vec2> = plane.uvs.iter().copied().chain([a, b, c].iter().map(|&i| plane.uvs[i])).collect();
        let indices: Vec<u32> = plane.indices.iter().copied().chain([n, n + 1, n + 2]).collect();
        let mesh = Mesh::from_parts(positions, None, uvs, indices, "plane plus a shared-UV triangle").unwrap();
        let bvh = Bvh::new(&mesh);
        let gbuf = UvGBuffer::new(&mesh, 0, 128, 128);
        assert!(gbuf.overlaps > 0, "the far-away triangle shares the first triangle's UVs");
        assert!(scan_all_triangles(&mesh, &bvh, &gbuf, 0.6) > 500, "the stamp covers a good part of the plane");
    }

    /// A double-sided card: a front quad and a coincident back quad facing the other way, with
    /// the same UVs. Whichever of them owns the texels in the G-buffer, a stamp on the front
    /// paints them (the back owner rejects them for its normal, so the front must not skip them).
    #[test]
    fn a_double_sided_card_is_paintable_whichever_side_owns_the_texels() {
        let front = primitives::plane(2.0, 2);
        let n = front.positions.len() as u32;
        let back_indices: Vec<u32> = front.indices.chunks(3).flat_map(|t| [t[0], t[2], t[1]]).collect();
        for back_first in [false, true] {
            let (first, second): (Vec<u32>, Vec<u32>) = if back_first {
                (back_indices.clone(), front.indices.iter().map(|i| i + n).collect())
            } else {
                (front.indices.clone(), back_indices.iter().map(|i| i + n).collect())
            };
            let (first_normal, second_normal) = if back_first { (Vec3::NEG_Y, Vec3::Y) } else { (Vec3::Y, Vec3::NEG_Y) };
            let positions: Vec<Vec3> = front.positions.iter().chain(front.positions.iter()).copied().collect();
            let normals: Vec<Vec3> = std::iter::repeat_n(first_normal, n as usize).chain(std::iter::repeat_n(second_normal, n as usize)).collect();
            let uvs: Vec<Vec2> = front.uvs.iter().chain(front.uvs.iter()).copied().collect();
            let indices: Vec<u32> = first.into_iter().chain(second).collect();
            let mesh = Mesh::from_parts(positions, Some(normals), uvs, indices, "double-sided card").unwrap();
            let bvh = Bvh::new(&mesh);
            let gbuf = UvGBuffer::new(&mesh, 0, 128, 128);
            assert!(gbuf.overlaps > 0, "both sides cover the same texels");

            let stamp = Stamp {
                center: Vec3::ZERO,
                normal: Vec3::Y,
                tangent: Vec3::X,
                bitangent: Vec3::Z,
                radius: 0.25,
                flow: 1.0,
                hardness: 0.9,
                depth: 1.0,
                seed: 0,
                source: None,
            };
            let context = RasterCtx {
                mesh: &mesh,
                bvh: &bvh,
                gbuf: &gbuf,
                material: 0,
                depth: None,
                eye: Vec3::new(0.0, 5.0, 0.0),
                backface_culling: true,
                angle_fade: (70.0, 85.0),
                shape: Shape { alpha: crate::BrushAlpha::Round, image: None, library: None, params: Default::default(), level: 0 },
            };
            let mut canvas = StrokeCanvas::new(128, 128);
            rasterize(&mut canvas, &context, &[stamp]);
            assert!(from_u16(canvas.alpha.get(64, 64)[0]) > 0.99, "the front takes the stamp center (back listed first: {back_first})");
        }
    }

    /// Two same-facing shells with identical UVs, closer together than the same-point tolerance
    /// (about 7e-4 here) but farther apart than a thin dab is deep (5e-4): whichever shell owns
    /// the texels, a dab on the front shell paints them.
    #[test]
    fn a_thin_dab_on_the_front_of_two_close_shells_paints_whichever_owns_the_texels() {
        let shell = primitives::plane(2.0, 2);
        let n = shell.positions.len() as u32;
        let gap = Vec3::new(0.0, -6e-4, 0.0);
        for rear_first in [false, true] {
            let rear: Vec<Vec3> = shell.positions.iter().map(|p| *p + gap).collect();
            let positions: Vec<Vec3> = if rear_first {
                rear.iter().chain(shell.positions.iter()).copied().collect()
            } else {
                shell.positions.iter().chain(rear.iter()).copied().collect()
            };
            let uvs: Vec<Vec2> = shell.uvs.iter().chain(shell.uvs.iter()).copied().collect();
            let indices: Vec<u32> = shell.indices.iter().copied().chain(shell.indices.iter().map(|i| i + n)).collect();
            let mesh = Mesh::from_parts(positions, None, uvs, indices, "close shells").unwrap();
            let bvh = Bvh::new(&mesh);
            let gbuf = UvGBuffer::new(&mesh, 0, 256, 256);
            assert!(gbuf.overlaps > 0, "both shells cover the same texels");

            let stamp = Stamp {
                center: Vec3::ZERO,
                normal: Vec3::Y,
                tangent: Vec3::X,
                bitangent: Vec3::Z,
                radius: 0.05,
                flow: 1.0,
                hardness: 0.9,
                depth: 0.01,
                seed: 0,
                source: None,
            };
            let context = RasterCtx {
                mesh: &mesh,
                bvh: &bvh,
                gbuf: &gbuf,
                material: 0,
                depth: None,
                eye: Vec3::new(0.0, 5.0, 0.0),
                backface_culling: true,
                angle_fade: (70.0, 85.0),
                shape: Shape { alpha: crate::BrushAlpha::Round, image: None, library: None, params: Default::default(), level: 0 },
            };
            let mut canvas = StrokeCanvas::new(256, 256);
            rasterize(&mut canvas, &context, &[stamp]);
            assert!(from_u16(canvas.alpha.get(128, 128)[0]) > 0.99, "the front shell takes the dab center (rear listed first: {rear_first})");
        }
    }

    /// Two copies of one subdivided quad, 10 units apart along Z, with identical UVs: two mesh
    /// parts sharing one UV island.
    fn two_parts_sharing_uvs() -> Mesh {
        let part = primitives::plane(2.0, 2);
        let n = part.positions.len() as u32;
        let positions: Vec<Vec3> = part.positions.iter().copied().chain(part.positions.iter().map(|p| *p + Vec3::new(0.0, 0.0, 10.0))).collect();
        let uvs: Vec<Vec2> = part.uvs.iter().chain(part.uvs.iter()).copied().collect();
        let indices: Vec<u32> = part.indices.iter().copied().chain(part.indices.iter().map(|i| i + n)).collect();
        Mesh::from_parts(positions, None, uvs, indices, "two parts").unwrap()
    }

    /// Texels of `canvas` with alpha above 1 %
    fn filled_texels(canvas: &StrokeCanvas) -> Vec<(u32, u32)> {
        (0..128).flat_map(|y| (0..128).map(move |x| (x, y))).filter(|&(x, y)| from_u16(canvas.alpha.get(x, y)[0]) > 0.01).collect()
    }

    /// A fill (lasso or polygon) must reach the parts that share UVs but do not own the texels:
    /// coverage coming from a non-owner part paints the shared texels, and a texel takes the
    /// strongest coverage of any part covering it.
    #[test]
    fn a_fill_reaches_parts_sharing_uvs_that_do_not_own_the_texels() {
        let mesh = two_parts_sharing_uvs();
        let gbuf = UvGBuffer::new(&mesh, 0, 128, 128);
        assert!(gbuf.overlaps > 0, "both parts cover the same texels");

        let half = mesh.triangle_count() / 2;
        let middle = 64 * gbuf.width as usize + 64;
        let owner_part = usize::from(gbuf.tri[middle] >= half as u32);
        let other_part = 1 - owner_part;
        let tris_of = |part: usize| -> BTreeSet<u32> {
            let (lo, hi) = if part == 0 { (0, half) } else { (half, mesh.triangle_count()) };
            (lo as u32..hi as u32).collect()
        };

        // A polygon fill selecting only the part that does NOT own the texels fills them
        let mut canvas = StrokeCanvas::new(128, 128);
        fill_triangles(&mut canvas, &mesh, 0, &gbuf, &tris_of(other_part));
        assert_eq!(from_u16(canvas.alpha.get(64, 64)[0]), 1.0, "the non-owning part's triangles fill the shared texels");
        assert!(!canvas.dirty.is_empty(), "the fill touches tiles");

        // The strongest coverage of any part covering a texel wins, whichever part owns it
        let owner_tris = tris_of(owner_part);
        for (owner_alpha, other_alpha, expected) in [(0.25, 0.75, 0.75), (0.9, 0.5, 0.9)] {
            let mut canvas = StrokeCanvas::new(128, 128);
            fill_coverage_surfaces(&mut canvas, &mesh, 0, &gbuf, |_, surface| if owner_tris.contains(&surface.tri) { owner_alpha } else { other_alpha });
            let alpha = from_u16(canvas.alpha.get(64, 64)[0]);
            assert!(
                (alpha - expected).abs() < 0.01,
                "the strongest coverage {expected} wins over the other part's (owner {owner_alpha}, other {other_alpha}): {alpha}"
            );
        }
    }

    /// Without overlapping UVs a fill stays on the single-owner path: no other part is ever
    /// considered, so filling costs and results are exactly the old ones.
    /// Two coincident, same-facing copies of one quad with the same UVs: a polygon fill that
    /// selects only one copy fills the texels whichever copy owns them (the owner, not selected,
    /// has no coverage there, so the selected copy must not be skipped as "same as the owner").
    #[test]
    fn a_fill_selecting_one_of_two_coincident_parts_fills_whichever_owns_the_texels() {
        let part = primitives::plane(2.0, 2);
        let n = part.positions.len() as u32;
        let positions: Vec<Vec3> = part.positions.iter().chain(part.positions.iter()).copied().collect();
        let uvs: Vec<Vec2> = part.uvs.iter().chain(part.uvs.iter()).copied().collect();
        let indices: Vec<u32> = part.indices.iter().copied().chain(part.indices.iter().map(|i| i + n)).collect();
        let mesh = Mesh::from_parts(positions, None, uvs, indices, "coincident parts").unwrap();
        let gbuf = UvGBuffer::new(&mesh, 0, 128, 128);
        assert!(gbuf.overlaps > 0, "both parts cover the same texels");

        let half = mesh.triangle_count() as u32 / 2;
        for selected in [(0..half).collect::<BTreeSet<u32>>(), (half..2 * half).collect()] {
            let mut canvas = StrokeCanvas::new(128, 128);
            fill_triangles(&mut canvas, &mesh, 0, &gbuf, &selected);
            assert!(from_u16(canvas.alpha.get(64, 64)[0]) > 0.99, "the selected copy fills the shared texel (first triangle {:?})", selected.first());
        }
    }

    #[test]
    fn a_fill_without_overlapping_uvs_keeps_the_single_owner_path() {
        let mesh = primitives::plane(2.0, 8);
        let gbuf = UvGBuffer::new(&mesh, 0, 128, 128);
        assert_eq!(gbuf.overlaps, 0, "a plain subdivided plane has no overlapping UVs");
        assert!(non_owner_covers(&mesh, 0, &gbuf).is_empty(), "no texel has a non-owner cover, so fills scan owners only");

        // A coverage that would paint every non-owner surface paints nothing: only owners count
        let mut canvas = StrokeCanvas::new(128, 128);
        fill_coverage_surfaces(&mut canvas, &mesh, 0, &gbuf, |texel, surface| if surface.tri != gbuf.tri[texel] { 1.0 } else { 0.0 });
        assert!(canvas.dirty.is_empty(), "without overlaps no fill ever looks past the owner");

        // A triangle fill paints exactly what the single-owner fill paints
        let tris: BTreeSet<u32> = [0, 1].into_iter().collect();
        let mut via_surfaces = StrokeCanvas::new(128, 128);
        fill_triangles(&mut via_surfaces, &mesh, 0, &gbuf, &tris);
        let mut single = StrokeCanvas::new(128, 128);
        fill_coverage(&mut single, &gbuf, |_, t| if tris.contains(&t) { 1.0 } else { 0.0 });
        assert_eq!(filled_texels(&via_surfaces), filled_texels(&single), "the same texels as the single-owner fill");
        assert!(!single.dirty.is_empty());
    }

    /// A mesh that has shared UVs somewhere (a far-away triangle with the first triangle's
    /// UVs) still leaves ordinary parts on the single-owner path: an edge two neighbours share
    /// is the owner's own surface, so it is no non-owner cover.
    #[test]
    fn regular_parts_of_a_mesh_with_shared_uvs_have_no_non_owner_covers() {
        let plane = primitives::plane(2.0, 8);
        let [a, b, c] = plane.tri(0).unwrap();
        let n = plane.positions.len() as u32;
        let positions: Vec<Vec3> = plane.positions.iter().copied().chain([a, b, c].iter().map(|&i| plane.positions[i] + Vec3::new(0.0, 0.0, 10.0))).collect();
        let uvs: Vec<Vec2> = plane.uvs.iter().copied().chain([a, b, c].iter().map(|&i| plane.uvs[i])).collect();
        let indices: Vec<u32> = plane.indices.iter().copied().chain([n, n + 1, n + 2]).collect();
        let mesh = Mesh::from_parts(positions, None, uvs, indices, "plane plus a shared-UV triangle").unwrap();
        let gbuf = UvGBuffer::new(&mesh, 0, 128, 128);
        assert!(gbuf.overlaps > 0, "the far-away triangle shares the first triangle's UVs");

        let plane_triangles = plane.triangle_count() as u32;
        let covers = non_owner_covers(&mesh, 0, &gbuf);
        assert!(!covers.is_empty(), "the UV-sharing triangles cover texels the other part owns");

        // Non-owner covers only where UVs really overlap (the far triangle copies triangle
        // 0's island, edges included): a plain edge between neighbours is the owner's own
        // surface and never a cover.
        let size = Vec2::new(gbuf.width as f32, gbuf.height as f32);
        let shared_uv = [plane.uvs[a] * size, plane.uvs[b] * size, plane.uvs[c] * size];
        let outside: Vec<usize> = covers
            .iter()
            .filter(|&&(texel, _, _)| {
                let x = (texel as u32) % gbuf.width;
                let y = (texel as u32) / gbuf.width;
                uv_bary(shared_uv, [x as f32 + 0.5, y as f32 + 0.5]).is_none()
            })
            .map(|&(texel, _, _)| texel)
            .collect();
        assert!(outside.is_empty(), "no cover outside the shared UV island (triangle {plane_triangles} is the far one): {outside:?}");
    }
}

/// A dab in texture space (2D view painting): center and radius in UV units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UvStamp {
    pub center: texturecraft_geom::glam::Vec2,
    pub radius: f32,
    pub angle: f32,
    pub flow: f32,
    pub hardness: f32,
    pub seed: u32,
    /// The symmetry copy this dab belongs to (None: the stroke itself), so a smudge's copies each
    /// drag their own trail as in the 3D view
    pub source: Option<StampSource>,
}

/// Accumulate UV-space stamps into `canvas` (only texels covered by the texture set).
pub fn rasterize_uv(canvas: &mut StrokeCanvas, gbuf: &UvGBuffer, shape: Shape, stamps: &[UvStamp]) {
    let (w, h) = (gbuf.width, gbuf.height);
    canvas.fit(gbuf);
    for s in stamps {
        if s.radius.is_nan() || s.radius <= 0.0 || !s.center.is_finite() {
            continue;
        }

        let (cx, cy, r) = (s.center.x * w as f32, s.center.y * h as f32, s.radius * w as f32);
        let x0 = (cx - r * 1.42).floor().max(0.0) as u32;
        let x1 = ((cx + r * 1.42).ceil().max(0.0) as u32).min(w);
        let y0 = (cy - r * 1.42).floor().max(0.0) as u32;
        let y1 = ((cy + r * 1.42).ceil().max(0.0) as u32).min(h);
        let (sn, cs) = s.angle.to_radians().sin_cos();
        let shape = shape.at_radius(r);
        for y in y0..y1 {
            for x in x0..x1 {
                if gbuf.tri.get((y * w + x) as usize).copied().unwrap_or(NO_TRI) == NO_TRI {
                    continue;
                }

                // Local frame with y up on screen (texel rows grow downward), as in the 3D view
                let (dx, dy) = ((x as f32 + 0.5 - cx) / r, (cy - y as f32 - 0.5) / r);
                let (lx, ly) = (dx * cs + dy * sn, -dx * sn + dy * cs);
                let a = shape.sample(lx, ly, s.hardness, s.seed) * s.flow;
                if a > 0.0 {
                    canvas.texels.push((x, y, a));
                }
            }
        }
        canvas.add_stamp([cx, cy], s.source);
    }
}
