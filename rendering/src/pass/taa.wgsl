// Temporal anti-aliasing: the jittered frame blended into a history reprojected through depth
// (camera motion only), clipped to the current 3×3 neighbourhood so moving or uncovered surfaces
// don't ghost. shortcut: no per-object motion vectors (moving meshes just trust history less);
// add a velocity target when motion blur needs one.

// A prefix of rendering::pass::camera::CameraUniform, plus `jitter`.
struct Camera {
    view_proj:      mat4x4<f32>,
    inv_view_proj:  mat4x4<f32>,
    inv_view:       mat4x4<f32>,
    depth_params:   vec4<f32>,
    prev_view_proj: mat4x4<f32>,
    // This frame's and last frame's subpixel offsets, in NDC.
    jitter:         vec4<f32>,
}

@group(0) @binding(0) var t_color: texture_2d<f32>;
@group(0) @binding(1) var t_history: texture_2d<f32>;
@group(0) @binding(2) var t_depth: texture_depth_2d;
@group(0) @binding(3) var<uniform> camera: Camera;
@group(0) @binding(4) var s_linear: sampler;
// The G-buffer material: a = 1 where a moving mesh (skinned, or transform changed) is drawn.
@group(0) @binding(5) var t_material: texture_2d<f32>;

// Share of the current frame in the result.
const CURRENT_WEIGHT: f32 = 0.1;
// On moving meshes, whose motion the camera-only reprojection misses: their history ghosted
// (Osaka's pedestrians half transparent), and clipping alone didn't remove it.
const MOVING_CURRENT_WEIGHT: f32 = 0.5;
// History is clipped to the neighbourhood's mean ± this many standard deviations.
const CLIP_SIGMAS: f32 = 1.0;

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

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(t_color));
    let dims = vec2f(size);
    let px = vec2<i32>(in.pos.xy);

    var m1 = vec3f(0.0);
    var m2 = vec3f(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let c = compress(textureLoad(t_color, clamp(px + vec2i(x, y), vec2i(0), size - 1), 0).rgb);
            m1 += c;
            m2 += c * c;
        }
    }
    let current = textureLoad(t_color, px, 0).rgb;
    let mean = m1 / 9.0;
    let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3f(0.0)));

    // The surface under this pixel where last frame saw it. Homogeneous all the way, so sky
    // (depth 0, a point at infinity) reprojects by the camera's rotation alone.
    let uv = in.pos.xy / dims;
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let prev = camera.prev_view_proj * (camera.inv_view_proj * vec4f(ndc, textureLoad(t_depth, px, 0), 1.0));
    // History holds unjittered frames: undo last frame's jitter, apply this frame's.
    let history_ndc = prev.xy / prev.w - camera.jitter.zw + camera.jitter.xy;
    let history_uv = vec2f(history_ndc.x * 0.5 + 0.5, 0.5 - history_ndc.y * 0.5);
    if prev.w <= 0.0 || any(history_uv < vec2f(0.0)) || any(history_uv > vec2f(1.0)) {
        return vec4f(current, 1.0);
    }

    let history = clip_to_box(compress(sample_history(history_uv, dims)), mean - CLIP_SIGMAS * sigma, mean + CLIP_SIGMAS * sigma);
    let weight = select(CURRENT_WEIGHT, MOVING_CURRENT_WEIGHT, textureLoad(t_material, px, 0).a > 0.5);
    return vec4f(max(expand(mix(history, compress(current), weight)), vec3f(0.0)), 1.0);
}
