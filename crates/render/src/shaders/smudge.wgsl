// Smudge on the GPU brush, one stamp at a time as texturecraft_paint::Pickup::stamp: every stamp
// reads what earlier stamps deposited at texels shifted by its movement.
// smudge_measure: the stamp's raw opacity per texel (before the quick mask) into the scratch
// (alpha_out), its texel bounding box and, in the 3D view, the nearest distance of a texel in its
// volume. smudge_center: the first texel at that distance. smudge_resolve: the shift from the
// stamp's lane's previous center and whether the stamp deposits. smudge_deposit: the stamp's
// alpha and carried values into the stroke (and the lane) through `deposit_out`.

// Per stamp: bounding box (min x, min y, max x, max y), nearest distance bits, nearest texel
// index, deposits, shift x and y (i32 bits), lane, 2D view center x and y (f32 bits)
@group(1) @binding(0) var<storage, read_write> stamp_state: array<atomic<u32>>;
// Per lane: has a previous center, previous center x and y (f32 bits), unused
@group(1) @binding(1) var<storage, read_write> lane_state: array<u32>;

struct Smudge {
    strength: f32,
    // 1 when every symmetry copy drags its own trail (lane textures bound)
    isolated: u32,
    // Carried channels with one component (R16Uint layers) and with three (Rgba16Uint layers)
    scalars: u32,
    colors: u32,
    // u32 words per tile in deposit_out
    tile_words: u32,
}
@group(1) @binding(2) var<uniform> smudge: Smudge;
@group(1) @binding(3) var lane_alpha: texture_2d<u32>;
// Four scalar channels per layer (RGBA16), as the compositor writes pickup sources
@group(1) @binding(4) var source_scalars: texture_2d_array<u32>;
@group(1) @binding(5) var source_colors: texture_2d_array<u32>;
@group(1) @binding(6) var carried_scalars: texture_2d_array<u32>;
@group(1) @binding(7) var carried_colors: texture_2d_array<u32>;
@group(1) @binding(8) var lane_scalars: texture_2d_array<u32>;
@group(1) @binding(9) var lane_colors: texture_2d_array<u32>;
// Per tile: stroke alpha, lane alpha (isolated), then per scalar channel the stroke's and the
// lane's values, then per color channel the stroke's and the lane's (rows of 256 bytes for
// R16, 512 for RGBA16)
@group(1) @binding(10) var<storage, read_write> deposit_out: array<u32>;

const STATE_MIN_X: u32 = 0u;
const STATE_MAX_X: u32 = 2u;
const STATE_DISTANCE: u32 = 4u;
const STATE_CENTER: u32 = 5u;
const STATE_ACTIVE: u32 = 6u;
const STATE_SHIFT: u32 = 7u;
const STATE_LANE: u32 = 9u;
const STATE_UV_CENTER: u32 = 10u;
const NO_DISTANCE: f32 = 3.402823466e38;
// Lower bound when normalizing a nearly transparent pickup (MIN_BLEND_WEIGHT)
const MIN_BLEND_WEIGHT: f32 = 1e-6;
// How close (in squared texels of the triangle) a texel comes to the nearest and still ties with
// it, the first row-major tied texel being the center (texturecraft_paint raster CENTER_TIE)
const CENTER_TIE: f32 = 0.0625;

// A triangle's tie allowance in squared world units: CENTER_TIE times its world area per texel
fn center_tie(triangle: u32) -> f32 {
    let v = triangle * 3u;
    let a = vertices[v];
    let b = vertices[v + 1u];
    let c = vertices[v + 2u];
    let size = vec2<f32>(textureDimensions(uv_surface));
    let uv_area = abs(edge(vec2(a.position.w, a.normal.w), vec2(b.position.w, b.normal.w), vec2(c.position.w, c.normal.w))) * size.x * size.y;
    if !(uv_area > 0.0) { return 0.0; }
    let world_area = length(cross(b.position.xyz - a.position.xyz, c.position.xyz - a.position.xyz)) * params.mesh.w * params.mesh.w;
    return CENTER_TIE * world_area / uv_area;
}

// The owner's surface point at the texel center from full-precision barycentrics, as the CPU's
// G-buffer has them (the packed ones are off by up to the triangle's texel extent / 65535)
fn owner_point(pixel: vec2<u32>, hit: vec2<u32>) -> vec3<f32> {
    let v = hit.x * 3u;
    let a = vertices[v];
    let b = vertices[v + 1u];
    let c = vertices[v + 2u];
    let size = vec2<f32>(textureDimensions(uv_surface));
    let uv_a = vec2(a.position.w, a.normal.w) * size;
    let uv_b = vec2(b.position.w, b.normal.w) * size;
    let uv_c = vec2(c.position.w, c.normal.w) * size;
    let area = edge(uv_a, uv_b, uv_c);
    let xy = unpack2x16unorm(hit.y);
    var weights = vec3(max(0.0, 1.0 - xy.x - xy.y), xy);
    if abs(area) >= 1e-12 {
        let center = vec2<f32>(pixel) + 0.5;
        let full = vec2(edge(uv_c, uv_a, center), edge(uv_a, uv_b, center)) * (1.0 / area);
        weights = vec3(1.0 - full.x - full.y, full);
    }
    return (a.position.xyz * weights.x + b.position.xyz * weights.y + c.position.xyz * weights.z) * params.mesh.w + params.mesh.xyz;
}

// The squared distance from the dab center of a surface point inside the dab's volume
fn volume_distance(dab: Dab, point: vec3<f32>) -> f32 {
    let offset = point - dab.center.xyz;
    let local = vec2(dot(offset, dab.tangent.xyz), dot(offset, dab.bitangent.xyz)) / dab.center.w;
    if dot(local, local) > 2.0 || abs(dot(offset, dab.normal.xyz)) > dab.center.w * dab.normal.w {
        return NO_DISTANCE;
    }

    return dot(offset, offset);
}

// The nearest in-volume squared distance over the texel's owner and the other surfaces sharing
// it, and the least of their distances less their triangle's tie allowance (NO_DISTANCE outside)
fn texel_distance(dab: Dab, pixel: vec2<u32>, hit: vec2<u32>) -> vec2<f32> {
    var nearest = volume_distance(dab, owner_point(pixel, hit));
    var reach = NO_DISTANCE;
    if nearest < NO_DISTANCE { reach = nearest - center_tie(hit.x); }
    if shared_surfaces {
        let first = textureLoad(cover_first, vec2<i32>(pixel), 0).x;
        if first != 0u {
            var entry = first - 1u;
            loop {
                let triangle = covers[entry * 3u];
                let second = bitcast<f32>(covers[entry * 3u + 1u]);
                let third = bitcast<f32>(covers[entry * 3u + 2u]);
                let surface = triangle & ~LAST_COVER;
                let distance = volume_distance(dab, texel_surface(surface, vec3(1.0 - second - third, second, third)).point);
                if distance < NO_DISTANCE {
                    nearest = min(nearest, distance);
                    reach = min(reach, distance - center_tie(surface));
                }
                if (triangle & LAST_COVER) != 0u { break; }
                entry++;
            }
        }
    }
    return vec2(nearest, reach);
}

// The stamp's opacity at `pixel` as the CPU raster gathers it (before the quick mask), and its
// nearest in-volume distance less the tie allowance (NO_DISTANCE outside) for the center
fn smudge_texel(pixel: vec2<u32>, first: u32) -> vec2<f32> {
    let hit = textureLoad(uv_surface, vec2<i32>(pixel), 0).xy;
    if hit.x == NONE { return vec2(0.0, NO_DISTANCE); }
    let dab = dabs[tiles[first]];
    var opacity = 0.0;
    var reach = NO_DISTANCE;
    if params.flags.x != 0u {
        opacity = uv_opacity(dab, pixel);
    } else {
        let distance = texel_distance(dab, pixel, hit);
        reach = distance.y;
        if distance.x < NO_DISTANCE {
            atomicMin(&stamp_state[STATE_DISTANCE], bitcast<u32>(distance.x));
        }
        let owner = owner_surface(pixel, hit);
        var tested = false;
        var hidden = false;
        opacity = world_opacity(dab, owner, 1.0, &tested, &hidden);
        if shared_surfaces {
            let first_cover = textureLoad(cover_first, vec2<i32>(pixel), 0).x;
            if first_cover != 0u {
                opacity = max(opacity, cover_opacity(dab, first_cover, 1.0));
            }
        }
    }
    if opacity > 0.0 {
        atomicMin(&stamp_state[STATE_MIN_X], pixel.x);
        atomicMin(&stamp_state[STATE_MIN_X + 1u], pixel.y);
        atomicMax(&stamp_state[STATE_MAX_X], pixel.x);
        atomicMax(&stamp_state[STATE_MAX_X + 1u], pixel.y);
    }
    return vec2(max(opacity, 0.0), reach);
}

// The scratch: per tile the opacity per texel, and from the tile header's last word the
// distance less the tie allowance per texel, which the center compares with the nearest
@compute @workgroup_size(8, 8)
fn smudge_measure(@builtin(global_invocation_id) id: vec3<u32>) {
    let header = id.z * 6u;
    let origin = vec2(tiles[header], tiles[header + 1u]) + vec2(id.x * 2u, id.y);
    let first = tiles[header + 2u];
    let local = id.y * 64u + id.x * 2u;
    let distances = tiles[header + 5u] + local;
    let a = smudge_texel(origin, first);
    let b = smudge_texel(origin + vec2(1u, 0u), first);
    alpha_out[id.z * 4096u + local] = bitcast<u32>(a.x);
    alpha_out[id.z * 4096u + local + 1u] = bitcast<u32>(b.x);
    alpha_out[distances] = bitcast<u32>(a.y);
    alpha_out[distances + 1u] = bitcast<u32>(b.y);
}

// The first texel (row-major) tied with the nearest distance, the CPU raster's stamp center
@compute @workgroup_size(8, 8)
fn smudge_center(@builtin(global_invocation_id) id: vec3<u32>) {
    let header = id.z * 6u;
    let nearest = atomicLoad(&stamp_state[STATE_DISTANCE]);
    let width = textureDimensions(uv_surface).x;
    let distances = tiles[header + 5u] + id.y * 64u + id.x * 2u;
    for (var k = 0u; k < 2u; k++) {
        let pixel = vec2(tiles[header], tiles[header + 1u]) + vec2(id.x * 2u + k, id.y);
        if nearest != bitcast<u32>(NO_DISTANCE) && bitcast<f32>(alpha_out[distances + k]) <= bitcast<f32>(nearest) {
            atomicMin(&stamp_state[STATE_CENTER], pixel.y * width + pixel.x);
        }
    }
}

// Rust's f32::round (half away from zero); the fraction is compared, as adding 0.5 rounds up a
// value just below a half
fn round_away(v: f32) -> f32 {
    let whole = floor(abs(v));
    return sign(v) * (whole + select(0.0, 1.0, abs(v) - whole >= 0.5));
}

@compute @workgroup_size(1)
fn smudge_resolve() {
    let low = vec2(atomicLoad(&stamp_state[STATE_MIN_X]), atomicLoad(&stamp_state[STATE_MIN_X + 1u]));
    let high = vec2(atomicLoad(&stamp_state[STATE_MAX_X]), atomicLoad(&stamp_state[STATE_MAX_X + 1u]));
    atomicStore(&stamp_state[STATE_ACTIVE], 0u);

    // A stamp with no texels changes nothing, not even the previous center
    if any(high < low) { return; }
    var center = vec2(bitcast<f32>(atomicLoad(&stamp_state[STATE_UV_CENTER])), bitcast<f32>(atomicLoad(&stamp_state[STATE_UV_CENTER + 1u])));
    if params.flags.x == 0u {
        let width = textureDimensions(uv_surface).x;
        let index = atomicLoad(&stamp_state[STATE_CENTER]);

        // Texels but no center cannot happen (opacity needs the volume); drag nothing, keep the trail
        if index == 0xffffffffu { return; }
        center = vec2(f32(index % width), f32(index / width)) + 0.5;
    }
    let lane = atomicLoad(&stamp_state[STATE_LANE]) * 4u;
    let had_previous = lane_state[lane] != 0u;
    let previous = vec2(bitcast<f32>(lane_state[lane + 1u]), bitcast<f32>(lane_state[lane + 2u]));
    lane_state[lane] = 1u;
    lane_state[lane + 1u] = bitcast<u32>(center.x);
    lane_state[lane + 2u] = bitcast<u32>(center.y);

    // The first stamp only picks up; a jump across a seam or a lifted cursor drags nothing
    if !had_previous { return; }
    let moved = center - previous;
    let extent = f32(max(high.x - low.x, high.y - low.y)) + 1.0;
    if length(moved) > extent { return; }
    atomicStore(&stamp_state[STATE_SHIFT], bitcast<u32>(i32(-round_away(moved.x))));
    atomicStore(&stamp_state[STATE_SHIFT + 1u], bitcast<u32>(i32(-round_away(moved.y))));
    atomicStore(&stamp_state[STATE_ACTIVE], 1u);
}

fn unit16(v: u32) -> f32 {
    return f32(v) / 65535.0;
}

fn quantize(v: f32) -> u32 {
    return u32(clamp(v, 0.0, 1.0) * 65535.0 + 0.5);
}

// StampBlending::weights: the previous coverage's and the stamp's share
fn blend_weights(previous: f32, stamp: f32) -> vec2<f32> {
    switch params.stamp_blending {
        case BLEND_LIGHTEN: {
            if stamp > previous { return vec2(0.0, stamp); }
            return vec2(previous, 0.0);
        }
        case BLEND_ADD: { return vec2(previous, stamp); }
        default: { return vec2(previous * (1.0 - stamp), stamp); }
    }
}

// What one texel deposits: the stroke's alpha and the lane's (isolated), and the weights
struct Deposit {
    deposits: bool,
    source: vec2<i32>,
    stroke: vec2<f32>,
    lane: vec2<f32>,
    seen: f32,
}

fn deposit_at(pixel: vec2<u32>, opacity: f32, mask: u32) -> Deposit {
    var result = Deposit(false, vec2(0), vec2(0.0), vec2(0.0), 0.0);
    if atomicLoad(&stamp_state[STATE_ACTIVE]) == 0u { return result; }
    let shift = vec2(bitcast<i32>(atomicLoad(&stamp_state[STATE_SHIFT])), bitcast<i32>(atomicLoad(&stamp_state[STATE_SHIFT + 1u])));
    let source = vec2<i32>(pixel) + shift;
    let a = opacity * quick_limit(pixel, mask);
    if !(a > 0.0) || any(source < vec2(0)) || any(source >= vec2<i32>(textureDimensions(uv_surface))) { return result; }
    if textureLoad(uv_surface, source, 0).x == NONE { return result; }
    let stamp = a * smudge.strength;
    if stamp <= 0.0 { return result; }
    result.deposits = true;
    result.source = source;
    result.stroke = blend_weights(unit16(textureLoad(alpha_in, vec2<i32>(pixel), 0).x), stamp);
    if smudge.isolated != 0u {
        result.lane = blend_weights(unit16(textureLoad(lane_alpha, vec2<i32>(pixel), 0).x), stamp);
        result.seen = unit16(textureLoad(lane_alpha, source, 0).x);
    } else {
        result.seen = unit16(textureLoad(alpha_in, source, 0).x);
    }
    return result;
}

// What a texel reads: the carried value over the source by the coverage seen there
fn picked(base: vec4<u32>, carried: vec4<u32>, seen: f32) -> vec4<f32> {
    let b = vec4<f32>(base) / 65535.0;
    if seen <= 0.0 { return b; }
    return vec4<f32>(carried) / 65535.0 * seen + b * (1.0 - seen);
}

fn blended(value: vec4<f32>, destination: vec4<u32>, weights: vec2<f32>) -> vec4<u32> {
    let total = max(weights.x + weights.y, MIN_BLEND_WEIGHT);
    let mixed = (value * weights.y + vec4<f32>(destination) / 65535.0 * weights.x) / total;
    return vec4(quantize(mixed.x), quantize(mixed.y), quantize(mixed.z), quantize(mixed.w));
}

fn put_scalar(base: u32, pixel: vec2<u32>, value: u32) {
    let local = pixel % 64u;
    let word = base + local.y * 64u + local.x / 2u;
    let shift = (local.x % 2u) * 16u;
    deposit_out[word] = (deposit_out[word] & ~(0xffffu << shift)) | (value << shift);
}

fn put_color(base: u32, pixel: vec2<u32>, value: vec4<u32>) {
    let local = pixel % 64u;
    let word = base + local.y * 128u + local.x * 2u;
    deposit_out[word] = value.x | (value.y << 16u);
    deposit_out[word + 1u] = value.z | (value.w << 16u);
}

fn deposit_texel(pixel: vec2<u32>, opacity: f32, mask: u32, tile: u32) {
    let at = vec2<i32>(pixel);
    let d = deposit_at(pixel, opacity, mask);
    var base = tile * smudge.tile_words;
    let old_alpha = textureLoad(alpha_in, at, 0).x;
    put_scalar(base, pixel, select(old_alpha, quantize(d.stroke.x + d.stroke.y), d.deposits));
    base += 4096u;
    if smudge.isolated != 0u {
        put_scalar(base, pixel, select(textureLoad(lane_alpha, at, 0).x, quantize(d.lane.x + d.lane.y), d.deposits));
        base += 4096u;
    }
    for (var c = 0u; c < smudge.scalars; c++) {
        let stroke_old = vec4(textureLoad(carried_scalars, at, c, 0).x, 0u, 0u, 0u);
        var stroke_new = stroke_old;
        var lane_old = vec4(0u);
        if smudge.isolated != 0u { lane_old = vec4(textureLoad(lane_scalars, at, c, 0).x, 0u, 0u, 0u); }
        var lane_new = lane_old;
        if d.deposits {
            let base_value = vec4(textureLoad(source_scalars, d.source, c / 4u, 0)[c % 4u], 0u, 0u, 0u);
            var seen_value = vec4(textureLoad(carried_scalars, d.source, c, 0).x, 0u, 0u, 0u);
            if smudge.isolated != 0u { seen_value = vec4(textureLoad(lane_scalars, d.source, c, 0).x, 0u, 0u, 0u); }
            let value = picked(base_value, seen_value, d.seen);
            stroke_new = blended(value, stroke_old, d.stroke);
            lane_new = blended(value, lane_old, d.lane);
        }
        put_scalar(base, pixel, stroke_new.x);
        base += 4096u;
        if smudge.isolated != 0u {
            put_scalar(base, pixel, lane_new.x);
            base += 4096u;
        }
    }
    for (var c = 0u; c < smudge.colors; c++) {
        let stroke_old = textureLoad(carried_colors, at, c, 0);
        var stroke_new = stroke_old;
        var lane_old = vec4(0u);
        if smudge.isolated != 0u { lane_old = textureLoad(lane_colors, at, c, 0); }
        var lane_new = lane_old;
        if d.deposits {
            var seen_value = textureLoad(carried_colors, d.source, c, 0);
            if smudge.isolated != 0u { seen_value = textureLoad(lane_colors, d.source, c, 0); }
            let value = picked(textureLoad(source_colors, d.source, c, 0), seen_value, d.seen);
            stroke_new = blended(value, stroke_old, d.stroke);
            lane_new = blended(value, lane_old, d.lane);
        }
        put_color(base, pixel, stroke_new);
        base += 8192u;
        if smudge.isolated != 0u {
            put_color(base, pixel, lane_new);
            base += 8192u;
        }
    }
}

@compute @workgroup_size(8, 8)
fn smudge_deposit(@builtin(global_invocation_id) id: vec3<u32>) {
    let header = id.z * 6u;
    let origin = vec2(tiles[header], tiles[header + 1u]) + vec2(id.x * 2u, id.y);
    let mask = tiles[header + 4u];
    let local = id.z * 4096u + id.y * 64u + id.x * 2u;
    deposit_texel(origin, bitcast<f32>(alpha_out[local]), mask, id.z);
    deposit_texel(origin + vec2(1u, 0u), bitcast<f32>(alpha_out[local + 1u]), mask, id.z);
}
