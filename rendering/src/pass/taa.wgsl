#import camera

// Temporal anti-aliasing: the jittered frame blended into a history reprojected through the
// G-buffer's velocity (camera and object motion; the sky by the camera's rotation through depth),
// clipped to the current 3×3 neighbourhood so uncovered surfaces don't ghost. With `UPSCALE` (the
// render scale below 100 %) it also upscales (TAAU): each output pixel reconstructs this frame
// from the input samples around where its point landed in the smaller jittered frame, and the
// history, at the output resolution, gathers the different sample positions over frames.

// The input is smaller than the output: reconstruct at the output resolution.
override UPSCALE: bool = false;
// Off: only the upscale, no history (TAA off with the render scale below 100 %).
override USE_HISTORY: bool = true;

@group(0) @binding(0) var t_color: texture_2d<f32>;
@group(0) @binding(1) var t_history: texture_2d<f32>;
@group(0) @binding(2) var t_depth: texture_depth_2d;
@group(0) @binding(3) var<uniform> camera: CameraUniform;
@group(0) @binding(4) var s_linear: sampler;
// Per pixel, the UV offset to where its surface was last frame (`gbuffer`).
@group(0) @binding(5) var t_velocity: texture_2d<f32>;

// Share of the current frame in the result; more where fast particles lowered its alpha
// (`fs_particle`).
const CURRENT_WEIGHT: f32 = 0.1;
// The same where the surface is still on screen, where a longer average costs no sharpness.
const STILL_WEIGHT: f32 = 0.05;
// A detail smaller than a pixel (a far window, a wire) is missed by whole frames of the jitter, whose
// neighbourhood then holds nothing like it and would clip it away: it blinked once a jitter cycle.
// The history's alpha counts down from 1 since one was last seen, and holds the clip off this long,
// a little over `JITTER_PERIOD`.
const LOCK_FRAMES: f32 = 10.0;
// Contrast (compressed luma) from which such a detail counts.
const LOCK_CONTRAST: vec2<f32> = vec2f(0.05, 0.15);
// Pixels a frame of motion apart from the camera's that rule it out.
const LOCK_MOTION: f32 = 0.25;
// Pixels a frame of any motion over which it fades out: moving fast, what comes into view would show
// the detail that was in front of it.
const LOCK_SPEED: vec2<f32> = vec2f(0.5, 1.5);
// This frame's share while lightning flashes: longer averages kept its light on wet roofs after it.
const FLASH_WEIGHT: f32 = 0.3;
// History is clipped to the neighbourhood's mean ± this many standard deviations.
const CLIP_SIGMAS: f32 = 1.0;
// The same where the surface is still on screen: glints and thin edges smaller than a pixel come and
// go with the jitter, and a tight clip throws their average away every frame.
const STILL_CLIP_SIGMAS: f32 = 2.0;

struct VertexOutput {
    @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return VertexOutput(vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0));
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

// Blending in c / (1 + luma) keeps one bright sample from dominating (Karis).
fn compress(c: vec3<f32>) -> vec3<f32> {
    return c / (1.0 + luma(c));
}

fn expand(c: vec3<f32>) -> vec3<f32> {
    return c / max(1.0 - luma(c), 1e-4);
}

// Catmull-Rom from 5 bilinear taps (the corners' weights are dropped): history resampled every
// frame through bilinear filtering alone blurs.
fn sample_history(uv: vec2<f32>, dims: vec2<f32>) -> vec3<f32> {
    let p = uv * dims;
    let tc1 = floor(p - 0.5) + 0.5;
    let f = p - tc1;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let tc0 = (tc1 - 1.0) / dims;
    let tc3 = (tc1 + 2.0) / dims;
    let tc12 = (tc1 + w2 / w12) / dims;
    let s = textureSampleLevel(t_history, s_linear, vec2f(tc12.x, tc0.y), 0.0).rgb * (w12.x * w0.y)
        + textureSampleLevel(t_history, s_linear, vec2f(tc0.x, tc12.y), 0.0).rgb * (w0.x * w12.y)
        + textureSampleLevel(t_history, s_linear, tc12, 0.0).rgb * (w12.x * w12.y)
        + textureSampleLevel(t_history, s_linear, vec2f(tc3.x, tc12.y), 0.0).rgb * (w3.x * w12.y)
        + textureSampleLevel(t_history, s_linear, vec2f(tc12.x, tc3.y), 0.0).rgb * (w12.x * w3.y);
    let total = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(s / total, vec3f(0.0));
}

// Moves `c` toward the box's centre until it is inside (Playdead's clip, gentler than a clamp).
fn clip_to_box(c: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> vec3<f32> {
    let center = 0.5 * (hi + lo);
    let extent = 0.5 * (hi - lo) + 1e-5;
    let v = c - center;
    let reach = abs(v / extent);
    let m = max(reach.x, max(reach.y, reach.z));
    return select(c, center + v / m, m > 1.0);
}

// Where last frame saw the point under output `uv` (unjittered), in history UV: through the
// velocity at input pixel `px`, or for the sky (depth 0) through the camera's rotation, with the
// input frame's jitter put back to find the point and last frame's taken out.
fn upscaled_history_uv(uv: vec2<f32>, px: vec2<i32>) -> vec2<f32> {
    if textureLoad(t_depth, px, 0) != 0.0 {
        return uv + textureLoad(t_velocity, px, 0).xy;
    }
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) + camera.jitter.xy;
    let prev = camera.prev_view_proj * (camera.inv_view_proj * vec4f(ndc, 0.0, 1.0));
    let history_ndc = prev.xy / prev.w - camera.jitter.zw;
    return select(vec2f(-1.0), vec2f(history_ndc.x * 0.5 + 0.5, 0.5 - history_ndc.y * 0.5), prev.w > 0.0);
}

// This frame's share (x) and the standard deviations to clip to (y) for history `moved` pixels away.
// While lightning changes the light, the history is let go sooner still.
fn blend_for(moved: vec2<f32>) -> vec2<f32> {
    if camera.origin.w > 0.0 {
        return vec2f(FLASH_WEIGHT, CLIP_SIGMAS);
    }
    return mix(vec2f(STILL_WEIGHT, STILL_CLIP_SIGMAS), vec2f(CURRENT_WEIGHT, CLIP_SIGMAS), saturate(length(moved)));
}

// How much of a sub-pixel detail a 3×3 neighbourhood of lumas (lowest, highest, mean) holds: a few of
// its samples stand out from the rest, where an edge splits it about evenly.
fn detail(low: f32, high: f32, mean: f32) -> f32 {
    let share = (mean - low) / max(high - low, 1e-4);
    return smoothstep(LOCK_CONTRAST.x, LOCK_CONTRAST.y, high - low) * smoothstep(0.18, 0.28, abs(share - 0.5));
}

// Whether the input pixels around `px` show one thing moving with the camera alone. A detail held
// by, or beside, something that moves would stay behind as a ghost, and one held through lightning
// would stay lit by it.
fn steady(px: vec2<i32>) -> bool {
    if camera.origin.w > 0.0 {
        return false;
    }
    let size = vec2<i32>(textureDimensions(t_velocity));
    let dims = vec2f(size);
    let velocity = textureLoad(t_velocity, px, 0).xy;
    for (var i = 0; i < 9; i++) {
        let q = clamp(px + vec2i(i % 3, i / 3) - 1, vec2i(0), size - 1);
        if textureLoad(t_depth, q, 0) != 0.0 && any(abs(textureLoad(t_velocity, q, 0).xy - velocity) * dims > vec2f(LOCK_MOTION)) {
            return false;
        }
    }
    let depth = textureLoad(t_depth, px, 0);
    if depth == 0.0 {
        return true;
    }
    let uv = (vec2f(px) + 0.5) / dims;
    let point = camera.inv_view_proj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let prev = camera.prev_view_proj * vec4f(point.xyz / point.w, 1.0);
    let ndc = prev.xy / prev.w - camera.jitter.zw + camera.jitter.xy;
    return all(abs(vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) - uv - velocity) * dims < vec2f(LOCK_MOTION));
}

// The history at `uv` clipped to `mean` ± `reach`, less so while locked, and its new lock (w).
fn resolve_history(uv: vec2<f32>, dims: vec2<f32>, mean: vec3<f32>, reach: vec3<f32>, seen: f32, hold: f32) -> vec4<f32> {
    let raw = compress(sample_history(uv, dims));
    let last = textureLoad(t_history, vec2<i32>(uv * dims), 0).a;
    let clipped = clip_to_box(raw, mean - reach, mean + reach);
    let lock = min(max(seen, last - 1.0 / LOCK_FRAMES), hold);
    if lock <= 0.0 {
        return vec4f(clipped, 0.0);
    }
    // Kept within the texels it lies between: unclipped, Catmull-Rom's overshoot would grow every
    // frame, into black dots beside a detail.
    let corner = vec2<i32>(floor(uv * dims - 0.5));
    var lo = vec3f(1.0);
    var hi = vec3f(0.0);
    for (var i = 0; i < 4; i++) {
        let c = compress(textureLoad(t_history, clamp(corner + vec2i(i & 1, i >> 1u), vec2i(0), vec2<i32>(dims) - 1), 0).rgb);
        lo = min(lo, c);
        hi = max(hi, c);
    }
    return vec4f(mix(clipped, clamp(raw, lo, hi), smoothstep(0.0, 0.2, lock)), lock);
}

fn upscale(pos: vec2<f32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(t_color));
    let out_dims = vec2f(textureDimensions(t_history));
    let uv = pos / out_dims;
    // The output pixel's point in input pixels: the input was rendered with this frame's jitter.
    let p = (uv + camera.jitter.xy * vec2f(0.5, -0.5)) * vec2f(size);
    let nearest = clamp(vec2<i32>(floor(p)), vec2<i32>(0), size - 1);

    // This frame at the point: its 3×3 input samples weighted by distance (Karis' Gaussian fit of
    // Blackman-Harris), and their spread for clipping the history.
    var sum = vec3f(0.0);
    var weight_sum = 0.0;
    var m1 = vec3f(0.0);
    var m2 = vec3f(0.0);
    var low = 1.0;
    var high = 0.0;
    var opaque = 1.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = clamp(nearest + vec2i(x, y), vec2i(0), size - 1);
            let texel = textureLoad(t_color, q, 0);
            let c = texel.rgb;
            let d = vec2f(q) + 0.5 - p;
            let w = exp(-2.29 * dot(d, d));
            sum += c * w;
            weight_sum += w;
            let k = compress(c);
            m1 += k;
            m2 += k * k;
            low = min(low, luma(k));
            high = max(high, luma(k));
            opaque = min(opaque, texel.a);
        }
    }
    let current = sum / weight_sum;
    if !USE_HISTORY {
        return vec4f(current, 0.0);
    }
    let mean = m1 / 9.0;
    let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3f(0.0)));
    let history_uv = upscaled_history_uv(uv, nearest);
    if any(history_uv < vec2f(0.0)) || any(history_uv > vec2f(1.0)) {
        return vec4f(current, 0.0);
    }
    let blend = blend_for((history_uv - uv) * out_dims);
    let weight = max(blend.x, 1.0 - textureLoad(t_color, nearest, 0).a);
    let reach = blend.y * sigma;
    // Not for fast particles (`fs_particle`), whose streaks would linger.
    let seen = select(0.0, detail(low, high, luma(mean)), opaque >= 1.0);
    let hold = select(0.0, 1.0 - smoothstep(LOCK_SPEED.x, LOCK_SPEED.y, length((history_uv - uv) * out_dims)), steady(nearest));
    let history = resolve_history(history_uv, out_dims, mean, reach, seen, hold);
    return vec4f(max(expand(mix(history.rgb, compress(current), weight)), vec3f(0.0)), history.w);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    if UPSCALE {
        return upscale(in.pos.xy);
    }
    let size = vec2<i32>(textureDimensions(t_color));
    let dims = vec2f(size);
    let px = vec2<i32>(in.pos.xy);

    var m1 = vec3f(0.0);
    var m2 = vec3f(0.0);
    var low = 1.0;
    var high = 0.0;
    var opaque = 1.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let texel = textureLoad(t_color, clamp(px + vec2i(x, y), vec2i(0), size - 1), 0);
            let c = compress(texel.rgb);
            m1 += c;
            m2 += c * c;
            low = min(low, luma(c));
            high = max(high, luma(c));
            opaque = min(opaque, texel.a);
        }
    }
    let sample = textureLoad(t_color, px, 0);
    let current = sample.rgb;
    let mean = m1 / 9.0;
    let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3f(0.0)));

    // The surface under this pixel where last frame saw it: the G-buffer's velocity where
    // something is drawn; the sky (depth 0, a point at infinity) through the camera alone,
    // homogeneous all the way so it reprojects by the camera's rotation.
    let uv = in.pos.xy / dims;
    let depth = textureLoad(t_depth, px, 0);
    var history_uv = uv + textureLoad(t_velocity, px, 0).xy;
    if depth == 0.0 {
        let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
        let prev = camera.prev_view_proj * (camera.inv_view_proj * vec4f(ndc, 0.0, 1.0));
        // Undo last frame's jitter, apply this frame's.
        let history_ndc = prev.xy / prev.w - camera.jitter.zw + camera.jitter.xy;
        history_uv = select(vec2f(-1.0), vec2f(history_ndc.x * 0.5 + 0.5, 0.5 - history_ndc.y * 0.5), prev.w > 0.0);
    }
    if any(history_uv < vec2f(0.0)) || any(history_uv > vec2f(1.0)) {
        return vec4f(current, 0.0);
    }

    let blend = blend_for((history_uv - uv) * dims);
    let weight = max(blend.x, 1.0 - sample.a);
    let reach = blend.y * sigma;
    // Not for fast particles (`fs_particle`), whose streaks would linger.
    let seen = select(0.0, detail(low, high, luma(mean)), opaque >= 1.0);
    let hold = select(0.0, 1.0 - smoothstep(LOCK_SPEED.x, LOCK_SPEED.y, length((history_uv - uv) * dims)), steady(px));
    let history = resolve_history(history_uv, dims, mean, reach, seen, hold);
    return vec4f(max(expand(mix(history.rgb, compress(current), weight)), vec3f(0.0)), history.w);
}
