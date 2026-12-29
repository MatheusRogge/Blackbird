// Rain on surfaces: shared by gbuffer.wgsl and the sea (lighting.wgsl's water).

// Offset grids of ripple cells, each starting one ring per ring lifetime.
const RIPPLE_LAYERS: i32 = 4;
// Ring wavefront thickness, as a share of the ring's full radius.
const RIPPLE_WIDTH: f32 = 0.15;
// How far off the surface (m) its cover is looked up: walls are judged by the side they face,
// ceilings from below themselves, and slopes don't cover themselves within the filter.
const RAIN_COVER_OFFSET: f32 = 0.5;

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2f(123.34, 456.21));
    return fract(dot(q, q + 45.32) * (q.x + 45.32));
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    return vec2f(hash21(p), hash21(p + 17.17));
}

// The tilt (world XZ) raindrop rings give the normal at `p` (world XZ): `RIPPLE_LAYERS` offset
// grids, every cell starting one ring at a random point and phase each lifetime (the time a ring
// takes to reach its radius), sized so all layers together make `density` rings per m² per second.
// A ring is the slope of a Gaussian-windowed wave on its wavefront, fading as it spreads.
fn ripple_tilt(p: vec2<f32>, r: vec4<f32>, time: f32) -> vec2<f32> {
    let radius = r.z;
    let life = radius / r.y;
    let cell = sqrt(f32(RIPPLE_LAYERS) / (r.x * life));
    let margin = min(radius / cell, 0.5);
    var tilt = vec2f(0.0);
    for (var layer = 0; layer < RIPPLE_LAYERS; layer++) {
        let shift = vec2f(0.37, 0.61) * f32(layer) * cell;
        let id = floor((p + shift) / cell);
        let seed = id + f32(layer) * 31.7;
        let cycles = time / life + hash21(seed);
        let t = fract(cycles);
        let center = (id + mix(vec2f(margin), vec2f(1.0 - margin), hash22(seed + floor(cycles) * 7.13))) * cell - shift;
        let d = p - center;
        let dist = length(d);
        let x = (dist - t * radius) / (RIPPLE_WIDTH * radius);
        let slope = sin(x * 3.0) * exp(-x * x) * (1.0 - t);
        tilt += d / max(dist, 1e-4) * slope;
    }
    return tilt * r.w;
}

// The share of the weather that reaches the surface at `pos` (render-origin space) facing `n`: 0
// under a roof, 1 in the open and past the rain cover map (rendering::pass::shadow; `view_proj` is
// what it was drawn with). Four bilinear taps soften the cover's edge.
fn rain_exposure(cover: texture_depth_2d, s: sampler_comparison, view_proj: mat4x4<f32>, pos: vec3<f32>, n: vec3<f32>) -> f32 {
    let ndc = (view_proj * vec4f(pos + n * RAIN_COVER_OFFSET, 1.0)).xyz;
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) {
        return 1.0;
    }
    // Lower than every caster, over cleared texels, is still open.
    let depth = saturate(ndc.z);
    let texel = 1.0 / vec2f(textureDimensions(cover));
    var open = 0.0;
    for (var i = 0; i < 4; i++) {
        let tap = vec2f(f32(i & 1), f32(i >> 1u)) * 2.0 - 1.0;
        open += textureSampleCompareLevel(cover, s, uv + tap * texel, depth);
    }
    // The soft edge lies on the open side, half a texel out: a roof ending at a thin wall would
    // otherwise leak in along the wall.
    return saturate(open * 0.75 - 2.0);
}
