// Log2-luminance histogram of the exposed frame, for auto exposure (`rendering::pass::exposure`).

// Mirrors `BINS`, `MIN_LOG2` and `LOG2_RANGE` in exposure.rs. Bin 0 holds black pixels; bins
// 1..BINS-1 split log2 luminance MIN_LOG2 .. MIN_LOG2 + LOG2_RANGE evenly.
const BINS: u32 = 64u;
const MIN_LOG2: f32 = -12.0;
const LOG2_RANGE: f32 = 18.0;
// One thread per this many pixels on each axis (`PIXEL_STEP` in exposure.rs): plenty for an
// average, and a quarter of the atomics.
const PIXEL_STEP: u32 = 2u;

@group(0) @binding(0) var t_color: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> histogram: array<atomic<u32>, 64>;

// The eye adapts to what it looks at: pixels at the centre count four times those at the edges.
fn weight(pixel: vec2<u32>, size: vec2<u32>) -> u32 {
    let from_centre = (vec2f(pixel) - 0.5 * vec2f(size)) / (0.5 * f32(size.y));
    return 1u + u32(round(3.0 * exp(-3.0 * dot(from_centre, from_centre))));
}

var<workgroup> local_bins: array<atomic<u32>, 64>;

@compute @workgroup_size(16, 16)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) local: u32) {
    if local < BINS {
        atomicStore(&local_bins[local], 0u);
    }
    workgroupBarrier();
    let size = textureDimensions(t_color);
    let pixel = gid.xy * PIXEL_STEP;
    if all(pixel < size) {
        let c = textureLoad(t_color, vec2<i32>(pixel), 0).rgb;
        let luminance = dot(c, vec3f(0.2126, 0.7152, 0.0722));
        var bin = 0u;
        if luminance > 1e-8 {
            bin = min(u32(saturate((log2(luminance) - MIN_LOG2) / LOG2_RANGE) * f32(BINS - 2u)) + 1u, BINS - 1u);
        }
        atomicAdd(&local_bins[bin], weight(pixel, size));
    }
    workgroupBarrier();
    if local < BINS {
        let count = atomicLoad(&local_bins[local]);
        if count > 0u {
            atomicAdd(&histogram[local], count);
        }
    }
}
