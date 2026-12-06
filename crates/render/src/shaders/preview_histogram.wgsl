// The input preview is at most 128 texels on its longest side.
@group(0) @binding(0) var preview: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> bins: array<atomic<u32>>;

fn bucket(value: f32) -> u32 {
    return min(u32(clamp(value, 0.0, 1.0) * 64.0), 63u);
}

@compute @workgroup_size(8, 8)
fn count(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(preview)) { return; }
    let texel = textureLoad(preview, id.xy, 0);
    if texel.a == 0.0 { return; }
    atomicAdd(&bins[bucket(texel.r)], 1u);
    if arrayLength(&bins) > 64u {
        atomicAdd(&bins[64u + bucket(texel.g)], 1u);
        atomicAdd(&bins[128u + bucket(texel.b)], 1u);
        atomicAdd(&bins[192u + bucket(dot(texel.rgb, vec3(0.3, 0.59, 0.11)))], 1u);
    }
}
