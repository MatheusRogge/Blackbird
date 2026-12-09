// Physically based bloom (Jimenez 2014, "Next Generation Post Processing in Call of Duty: Advanced
// Warfare"): the HDR frame is downsampled into a mip chain with a 13-tap filter, upsampled back
// with a 3×3 tent adding each level onto the next, and the result mixed into the frame by a small
// share. No threshold: every pixel scatters the same share of its light, the way a lens does.

@group(0) @binding(0) var t_source: texture_2d<f32>;
@group(0) @binding(1) var s_linear: sampler;
// The frame bloom is mixed into (`fs_composite`).
@group(0) @binding(2) var t_scene: texture_2d<f32>;
// x: share of the bloom in the final frame (`RenderDebugFlags::bloom_intensity`).
@group(0) @binding(3) var<uniform> params: vec4<f32>;
// Tent radius of each upsample, in source texels.
const RADIUS: f32 = 1.0;

struct VertexOutput {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return VertexOutput(vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0), vec2f(uv.x, 1.0 - uv.y));
}

fn tap(uv: vec2<f32>, offset: vec2<f32>, texel: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(t_source, s_linear, uv + offset * texel, 0.0).rgb;
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

// The 13 taps as five overlapping 2×2 boxes: the centre one (j k l m) and the four corner ones.
struct Boxes {
    center: vec3<f32>,
    corners: array<vec3<f32>, 4>,
}

fn boxes(uv: vec2<f32>) -> Boxes {
    let texel = 1.0 / vec2f(textureDimensions(t_source));
    let a = tap(uv, vec2f(-2.0, -2.0), texel);
    let b = tap(uv, vec2f(0.0, -2.0), texel);
    let c = tap(uv, vec2f(2.0, -2.0), texel);
    let d = tap(uv, vec2f(-2.0, 0.0), texel);
    let e = tap(uv, vec2f(0.0, 0.0), texel);
    let f = tap(uv, vec2f(2.0, 0.0), texel);
    let g = tap(uv, vec2f(-2.0, 2.0), texel);
    let h = tap(uv, vec2f(0.0, 2.0), texel);
    let i = tap(uv, vec2f(2.0, 2.0), texel);
    let j = tap(uv, vec2f(-1.0, -1.0), texel);
    let k = tap(uv, vec2f(1.0, -1.0), texel);
    let l = tap(uv, vec2f(-1.0, 1.0), texel);
    let m = tap(uv, vec2f(1.0, 1.0), texel);
    return Boxes((j + k + l + m) * 0.25, array((a + b + d + e) * 0.25, (b + c + e + f) * 0.25, (d + e + g + h) * 0.25, (e + f + h + i) * 0.25));
}

// Later levels: the boxes weighted 0.5 (centre) and 0.125 each (corners).
@fragment
fn fs_downsample(in: VertexOutput) -> @location(0) vec4<f32> {
    let s = boxes(in.uv);
    return vec4f(s.center * 0.5 + (s.corners[0] + s.corners[1] + s.corners[2] + s.corners[3]) * 0.125, 1.0);
}

// The first level: each box weighted by 1 / (1 + luma) (Karis average), so a lone bright pixel
// can't flicker into a big glow as it moves between texels.
@fragment
fn fs_downsample_first(in: VertexOutput) -> @location(0) vec4<f32> {
    let s = boxes(in.uv);
    var sum = s.center * 0.5 / (1.0 + luma(s.center));
    var weight = 0.5 / (1.0 + luma(s.center));
    for (var n = 0; n < 4; n++) {
        let w = 0.125 / (1.0 + luma(s.corners[n]));
        sum += s.corners[n] * w;
        weight += w;
    }
    return vec4f(sum / weight, 1.0);
}

fn tent(uv: vec2<f32>) -> vec3<f32> {
    let texel = RADIUS / vec2f(textureDimensions(t_source));
    return (tap(uv, vec2f(-1.0, -1.0), texel) + tap(uv, vec2f(1.0, -1.0), texel)
        + tap(uv, vec2f(-1.0, 1.0), texel) + tap(uv, vec2f(1.0, 1.0), texel)
        + 2.0 * (tap(uv, vec2f(0.0, -1.0), texel) + tap(uv, vec2f(-1.0, 0.0), texel)
            + tap(uv, vec2f(1.0, 0.0), texel) + tap(uv, vec2f(0.0, 1.0), texel))
        + 4.0 * tap(uv, vec2f(0.0), texel)) / 16.0;
}

// Added (blend one + one) onto the next larger level, which holds its own downsample.
@fragment
fn fs_upsample(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4f(tent(in.uv), 1.0);
}

// The first level now sums every level; divided by their count it is an average of blurs, so the
// mix moves light around without adding any.
@fragment
fn fs_composite(in: VertexOutput) -> @location(0) vec4<f32> {
    let scene = textureLoad(t_scene, vec2<i32>(in.pos.xy), 0).rgb;
    let bloom = tent(in.uv) / f32(textureNumLevels(t_source));
    return vec4f(mix(scene, bloom, params.x), 1.0);
}
