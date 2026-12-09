#import camera
#import gbuffer

// Screen-space subsurface scattering (`rendering::pass::sss`), separable as in Jimenez et al. 2015:
// subsurface pixels' diffuse light (`lighting`'s `fs_subsurface`) is blurred along x, then y, by
// a Gaussian per channel `radius × color / 3` wide on the surface (projected through the camera at
// the pixel's depth), and replaces their diffuse in `lit` (the vertical pass adds blurred − diffuse
// onto it, blending). A sample off the material or a radius
// away in depth counts as the centre ("follow surface"), so light doesn't leak across silhouettes.

@group(0) @binding(1) var t_diffuse: texture_2d<f32>;
@group(0) @binding(2) var t_depth: texture_depth_2d;
@group(0) @binding(3) var t_material: texture_2d<f32>;
@group(0) @binding(4) var t_params: texture_2d<f32>;
@group(0) @binding(5) var<uniform> camera: CameraUniform;
// x: render pixels per metre at 1 m (half the render height / tan(fovy / 2)), yzw: unused.
@group(0) @binding(6) var<uniform> params: vec4<f32>;
// The horizontal pass's result, for the vertical one.
@group(0) @binding(7) var t_blur: texture_2d<f32>;

// Samples on each side of the centre.
const TAPS: i32 = 8;
// The blur never spans further, in render pixels.
const MAX_SPAN: f32 = 64.0;

struct VertexOutput {
    @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return VertexOutput(vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0));
}

fn linear_depth(px: vec2<i32>) -> f32 {
    let d = textureLoad(t_depth, px, 0);
    let n = camera.depth_params.x;
    let f = camera.depth_params.y;
    return select(1e9, n * f / (d * (f - n) + n), d != 0.0);
}

fn scatters(px: vec2<i32>) -> bool {
    return decode_shading(textureLoad(t_material, px, 0).a) == SHADING_SUBSURFACE;
}

fn blur(source: texture_2d<f32>, px: vec2<i32>, axis: vec2<i32>) -> vec3<f32> {
    let center = textureLoad(source, px, 0).rgb;
    if !scatters(px) {
        return center;
    }
    let p = textureLoad(t_params, px, 0);
    let radius = p.a * MAX_SUBSURFACE_RADIUS;
    let z = linear_depth(px);
    let px_per_m = params.x / z;
    let span = min(radius * px_per_m, MAX_SPAN);
    if span < 1.0 {
        return center;
    }
    let sigma = max(radius * p.rgb / 3.0, vec3f(1e-5));
    let size = vec2<i32>(textureDimensions(source));
    var sum = center;
    var total = vec3f(1.0);
    for (var i = -TAPS; i <= TAPS; i++) {
        if i == 0 {
            continue;
        }
        let offset = f32(i) * span / f32(TAPS);
        let q = clamp(px + axis * i32(round(offset)), vec2<i32>(0), size - 1);
        let x = offset / px_per_m;
        let w = exp(-x * x / (2.0 * sigma * sigma));
        let on_surface = scatters(q) && abs(linear_depth(q) - z) < radius;
        sum += w * select(center, textureLoad(source, q, 0).rgb, on_surface);
        total += w;
    }
    return sum / total;
}

@fragment
fn fs_horizontal(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4f(blur(t_diffuse, vec2<i32>(in.pos.xy), vec2<i32>(1, 0)), 1.0);
}

// Added onto `lit`: the scattered diffuse in place of the sharp one.
@fragment
fn fs_vertical(in: VertexOutput) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.pos.xy);
    if !scatters(px) {
        discard;
    }
    let blurred = blur(t_blur, px, vec2<i32>(0, 1));
    return vec4f(blurred - textureLoad(t_diffuse, px, 0).rgb, 0.0);
}
