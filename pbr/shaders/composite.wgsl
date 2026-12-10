#import camera
#import debug_flags
#import lights
#import math
#import sky

// Adds reflections to the lit image: SSR where it hit, blurred by roughness, else the probe
// fallback; then the air between the camera and each surface (aerial perspective), and the
// scene's height fog over it all, sky included.

@group(0) @binding(0) var t_lit:               texture_2d<f32>;
// rgb: reflection weight (0 = nothing to reflect), a: roughness. Written by lighting.wgsl.
@group(0) @binding(1) var t_specular_weight:   texture_2d<f32>;
// Probe-based reflection, already weighted and exposed. Written by lighting.wgsl.
@group(0) @binding(2) var t_specular_fallback: texture_2d<f32>;
// Premultiplied SSR color, a: confidence: `ssr_temporal`'s output, with `reflection_trace`'s
// traces filled in.
@group(0) @binding(3) var t_ssr:               texture_2d<f32>;
// G-buffer depth, reversed-Z.
@group(0) @binding(4) var t_depth:             texture_depth_2d;
// The `ssr` pass's own output (screen-space hits only), for the debug views.
@group(0) @binding(5) var t_ssr_raw:           texture_2d<f32>;
// The air before each pixel (rendering::pass::sky): rgb in-scattered radiance, a transmittance.
@group(0) @binding(6) var t_aerial:            texture_3d<f32>;

@group(0) @binding(7) var<uniform> debug: DebugFlags;
@group(0) @binding(8) var<uniform> camera: CameraUniform;
// For the exposure.
@group(0) @binding(9) var<uniform> cp: ClusterParams;
@group(0) @binding(10) var s_linear:           sampler;

// rendering::debug_flags::GBufferView.
const VIEW_SSR:                u32 = 9u;
const VIEW_REFLECTIONS:        u32 = 10u;
const VIEW_REFLECTION_SOURCES: u32 = 11u;

// Blur radius at roughness 1; SSR stops at 0.4, so the widest blur is 40% of this.
const BLUR_RADIUS_PX: f32 = 32.0;
const GOLDEN_ANGLE:   f32 = 2.39996323;
const BLUR_TAPS:      u32 = 8u;
// A tap off the centre pixel's plane by more than this fraction of its depth gets no weight.
const PLANE_TOLERANCE: f32 = 0.02;
// A tap whose roughness differs from the centre's by more than this fades out, gone at twice it.
const ROUGHNESS_TOLERANCE: f32 = 0.1;

struct VertexOutput {
    @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return VertexOutput(vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0));
}

fn load_depth(p: vec2<i32>) -> f32 {
    return textureLoad(t_depth, clamp(p, vec2<i32>(0), vec2<i32>(textureDimensions(t_depth)) - 1), 0);
}

// Screen-space depth gradient at `px`. Each axis takes the smaller one-sided difference, so a
// neighbour across an edge doesn't skew it.
fn depth_gradient(px: vec2<i32>, d: f32) -> vec2<f32> {
    let l = d - load_depth(px - vec2<i32>(1, 0));
    let r = load_depth(px + vec2<i32>(1, 0)) - d;
    let u = d - load_depth(px - vec2<i32>(0, 1));
    let b = load_depth(px + vec2<i32>(0, 1)) - d;
    return vec2f(select(r, l, abs(l) < abs(r)), select(b, u, abs(u) < abs(b)));
}

// How far (m) a sky pixel's ray is taken to go through the fog.
const FOG_SKY_DISTANCE: f32 = 1000.0;
// The haze around bright pixels: light the fog scatters toward the camera from what is near the
// pixel on screen, as a share of that neighbourhood's mean radiance, sampled over a disc this wide.
const FOG_HALO: f32 = 0.6;
const FOG_HALO_RADIUS: f32 = 0.03;
const FOG_HALO_TAPS: u32 = 8u;

// Share of the light from `dist` metres along `dir` (unit, world) from the camera that the
// fog scatters out on the way: 1 − e^−τ, τ the density integrated along the ray, falling off
// exponentially with height (closed form).
fn fog_amount(dir: vec3<f32>, dist: f32) -> f32 {
    let f = camera.fog;
    let start = f.x * exp(-f.y * (camera.inv_view[3].y - f.z));
    let k = max(f.y * dir.y * dist, -80.0);
    let shape = select((1.0 - exp(-k)) / k, 1.0, abs(k) < 1e-4);
    return 1.0 - exp(-start * dist * shape);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    var color = reflected(in);
    if debug.view != 0u {
        return color;
    }
    let px = vec2<i32>(in.pos.xy);
    let dims = vec2<f32>(textureDimensions(t_lit));
    let ndc = vec2f(in.pos.x / dims.x * 2.0 - 1.0, 1.0 - in.pos.y / dims.y * 2.0);
    let depth = load_depth(px);
    let far = camera.inv_view_proj * vec4f(ndc, select(depth, 1e-7, depth <= 0.0), 1.0);
    let to_point = far.xyz / far.w - camera.inv_view[3].xyz;
    // The sky's own radiance already holds its air.
    if depth > 0.0 {
        let coord = aerial_coord(in.pos.xy / dims, length(to_point));
        let air = textureSampleLevel(t_aerial, s_linear, coord.xyz, 0.0);
        color = vec4f(color.rgb * mix(1.0, air.a, coord.w) + air.rgb * coord.w * cp.exposure, color.a);
    }
    if camera.fog.x <= 0.0 {
        return color;
    }
    let dist = select(length(to_point), FOG_SKY_DISTANCE, depth <= 0.0);
    let amount = fog_amount(normalize(to_point), dist);
    if amount <= 0.0 {
        return color;
    }

    // The neighbourhood's mean radiance (exposed), one Vogel disc rotated per 4×4 block (TAA
    // smooths the rest).
    let radius = FOG_HALO_RADIUS * dims.y;
    let rotation = interleaved_gradient_noise(floor(in.pos.xy * 0.25)) * 6.28318531;
    var around = vec3f(0.0);
    for (var i = 0u; i < FOG_HALO_TAPS; i++) {
        let r = radius * sqrt((f32(i) + 0.5) / f32(FOG_HALO_TAPS));
        let angle = f32(i) * GOLDEN_ANGLE + rotation;
        around += textureSampleLevel(t_lit, s_linear, (in.pos.xy + vec2f(cos(angle), sin(angle)) * r) / dims, 0.0).rgb;
    }
    let inscatter = camera.fog_color.rgb * cp.exposure + FOG_HALO * around / f32(FOG_HALO_TAPS);
    return vec4f(mix(color.rgb, inscatter, amount), color.a);
}

// The lit image with its reflections.
fn reflected(in: VertexOutput) -> vec4<f32> {
    let px = vec2<i32>(in.pos.xy);
    let lit = textureLoad(t_lit, px, 0);
    let weight = textureLoad(t_specular_weight, px, 0);
    let reflection_view = debug.view >= VIEW_SSR && debug.view <= VIEW_REFLECTION_SOURCES;
    if all(weight.rgb == vec3f(0.0)) {
        // Nothing reflects here: the reflection views show it as a dim grey of the scene.
        return select(lit, vec4f(vec3f(dot(lit.rgb, vec3f(0.2126, 0.7152, 0.0722)) * 0.15), lit.a), reflection_view);
    }
    if debug.view == VIEW_SSR {
        return vec4f(textureLoad(t_ssr_raw, px, 0).rgb, lit.a);
    }
    if debug.view == VIEW_REFLECTION_SOURCES {
        let screen = saturate(textureLoad(t_ssr_raw, px, 0).a);
        let resolved = saturate(textureLoad(t_ssr, px, 0).a);
        let traced = max(resolved - screen, 0.0);
        return vec4f(1.0 - max(resolved, screen), screen, traced, lit.a);
    }

    // Vogel disc, rotated per pixel. Reversed-Z depth is affine in screen space across a plane, so
    // taps are kept only where the depth matches the centre's plane: reflections don't bleed across
    // object borders or creases, while grazing floors still blur.
    let dims = vec2<f32>(textureDimensions(t_ssr));
    let radius = weight.a * BLUR_RADIUS_PX;
    // One rotation per 4×4 block: neighbouring pixels then read neighbouring texels, where a
    // rotation per pixel scattered every tap over the disc and the blur cost 3× as much.
    let rotation = interleaved_gradient_noise(floor(in.pos.xy * 0.25)) * 6.28318531;
    let depth = load_depth(px);
    let gradient = depth_gradient(px, depth);
    var ssr = textureLoad(t_ssr, px, 0);
    var total = 1.0;
    for (var i = 0u; i < BLUR_TAPS; i++) {
        let r = radius * sqrt((f32(i) + 0.5) / f32(BLUR_TAPS));
        let angle = f32(i) * GOLDEN_ANGLE + rotation;
        let offset = vec2f(cos(angle), sin(angle)) * r;
        let tap_px = vec2<i32>(in.pos.xy + offset);
        let tap_depth = load_depth(tap_px);
        let error = abs(tap_depth - (depth + dot(gradient, offset))) / depth;
        // Coplanar but a different material (a door's smooth window panel beside its rough
        // wood): the rough side's wide disc caught the panel's sharp, bright reflections in a few
        // taps and showed them as a spray of dots.
        let tap_roughness = textureLoad(t_specular_weight, clamp(tap_px, vec2<i32>(0), vec2<i32>(dims) - 1), 0).a;
        let material = 1.0 - smoothstep(ROUGHNESS_TOLERANCE, 2.0 * ROUGHNESS_TOLERANCE, abs(tap_roughness - weight.a));
        let w = (1.0 - smoothstep(0.5 * PLANE_TOLERANCE, PLANE_TOLERANCE, error)) * material;
        ssr += w * textureSampleLevel(t_ssr, s_linear, (in.pos.xy + offset) / dims, 0.0);
        total += w;
    }
    ssr /= total;

    let confidence = ssr.a;
    let reflection = ssr.rgb / max(confidence, 1e-4) * weight.rgb;
    let fallback = textureLoad(t_specular_fallback, px, 0).rgb;
    let reflected = mix(fallback, reflection, confidence);
    if debug.view == VIEW_REFLECTIONS {
        return vec4f(reflected, lit.a);
    }
    return vec4f(lit.rgb + reflected, lit.a);
}
