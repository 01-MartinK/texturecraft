// Padding across UV seams: each listed padding texel of a display map takes its source texel's value

struct Crossing {
    // Pairs listed, the map's width and height, and invocations per dispatch row
    count: u32,
    width: u32,
    height: u32,
    row: u32,
}

@group(0) @binding(0) var<uniform> crossing: Crossing;
@group(0) @binding(1) var source_map: texture_2d<f32>;

// Padding texel and source texel indices
@group(0) @binding(2) var<storage, read> pairs: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> values: array<vec4<f32>>;

// Read every source before any padding texel is written, as the CPU pads from the composite
@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.y * crossing.row + id.x;
    if index >= crossing.count {
        return;
    }

    let source = pairs[index].y;
    values[index] = textureLoad(source_map, vec2(source % crossing.width, source / crossing.width), 0);
}

struct Placed {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) value: vec4<f32>,
}

// One point on the padding texel's centre
@vertex
fn place(@location(0) texel: u32, @location(1) value: vec4<f32>) -> Placed {
    let size = vec2<f32>(vec2(crossing.width, crossing.height));
    let at = (vec2<f32>(vec2(texel % crossing.width, texel / crossing.width)) + 0.5) / size;
    return Placed(vec4(at.x * 2.0 - 1.0, 1.0 - at.y * 2.0, 0.0, 1.0), value);
}

@fragment
fn fill(placed: Placed) -> @location(0) vec4<f32> {
    return placed.value;
}
