#import camera
#import debug_flags
#import lights
#import math
#import sky

// Adds reflections to the lit image: SSR where it hit, blurred by roughness, else the probe
// fallback; then the air between the camera and each surface (aerial perspective), the clouds in
// front of the sky or a surface, and the scene's height fog over it all, sky included
// (rendering::pass::fog_volume), lit by the sun and sky past the froxel volume (`far_fog_light`).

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
// The lit height fog (rendering::pass::fog_volume): rgb in-scattered radiance, a transmittance.
@group(0) @binding(7) var t_fog:               texture_3d<f32>;
// The clouds (rendering::pass::clouds): rgb exposed radiance, a transmittance.
@group(0) @binding(8) var t_clouds:            texture_2d<f32>;

// The sun's transmittance through the clouds (rendering::pass::clouds), where `cloud_shadow` says.
@group(0) @binding(9) var t_cloud_shadow:      texture_2d<f32>;
// Spot lights' shafts in the fog past the froxel volume (rendering::pass::far_beams), unexposed.
@group(0) @binding(10) var t_far_beams:       texture_2d<f32>;
// The sky's radiance by direction, clouds and ground included (rendering::pass::clouds).
@group(0) @binding(11) var t_sky:             texture_2d<f32>;
// The first sky light's shadow cascades (rendering::pass::shadow).
@group(0) @binding(12) var t_shadow:          texture_depth_2d_array;

@group(0) @binding(13) var<uniform> debug: DebugFlags;
@group(0) @binding(14) var<uniform> camera: CameraUniform;
// For the exposure.
@group(0) @binding(15) var<uniform> cp: ClusterParams;
@group(0) @binding(16) var<uniform> cloud_shadow: CloudShadow;
@group(0) @binding(17) var<uniform> sp: ShadowParams;
@group(0) @binding(18) var s_linear:           sampler;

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
    // The sky's light from above (irradiance / π): what the far fog scatters of it.
    @location(0) @interpolate(flat) skylight: vec3<f32>,
}

const SKYLIGHT_SAMPLES: u32 = 64u;

// Cosine-weighted: the light that enters a fog layer comes down into it. A plain mean over the
// sphere took in a sunrise's whole glowing horizon, which hills hide from a valley, and tinted it pink.
fn sky_from_above() -> vec3<f32> {
    var sum = vec4f(0.0);
    for (var i = 0u; i < SKYLIGHT_SAMPLES; i++) {
        let r2 = (f32(i) + 0.5) / f32(SKYLIGHT_SAMPLES);
        let y = sqrt(1.0 - r2);
        let r = sqrt(r2);
        let phi = f32(i) * GOLDEN_ANGLE;
        sum += textureSampleLevel(t_sky, s_linear, panorama_uv(vec3f(r * cos(phi), y, r * sin(phi))), 0.0);
    }
    return (sum.rgb + FLASH_COLOR * sum.a) / f32(SKYLIGHT_SAMPLES);
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    let lit = camera.fog.x > 0.0 && debug.disable_indirect == 0u;
    return VertexOutput(vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0), select(vec3f(0.0), sky_from_above(), lit));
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

// How far (m) a sky pixel's ray is taken to go through the fog, above the horizon and below it, where
// it must carry on the fog over whatever ends before the horizon (a sea's edge drew a hard line).
const FOG_SKY_DISTANCE: f32 = 1000.0;
const FOG_GROUND_DISTANCE: f32 = 32000.0;
// lighting.wgsl's PARTICLE_PHASE_G, which lights the froxel fog nearer than FOG_VOLUME_DISTANCE.
const FOG_PHASE_G: f32 = 0.4;

// Whether the first sky light reaches `pos` past the scene: one texel of the far cascade, or of the
// last where the scene ends within the shadow distance. A point deeper than every caster is still
// behind those its texel holds, so hills shade a valley however far a low sun's shadows run. Past the
// far cascade's sides the horizon cascade takes over: lit there, a shaded valley's far end glowed.
fn far_sun(pos: vec3<f32>) -> f32 {
    if debug.disable_shadows != 0u { return 1.0; }
    let d = pos - camera.inv_view[3].xyz;
    let pos_vs = vec3f(dot(d, camera.inv_view[0].xyz), dot(d, camera.inv_view[1].xyz), dot(d, camera.inv_view[2].xyz));
    var cascade = 0u;
    while cascade < 3u && -pos_vs.z >= sp.cascade_splits[cascade] { cascade++; }
    var ndc = (sp.view_to_shadow[cascade] * vec4f(pos_vs, 1.0)).xyz;
    if any(abs(ndc.xy) >= vec2f(1.0)) && sp.view_to_shadow[4][3].w > 0.0 {
        cascade = 4u;
        ndc = (sp.view_to_shadow[4] * vec4f(pos_vs, 1.0)).xyz;
    }
    let uv = ndc.xy * vec2f(0.5, -0.5) + 0.5;
    if any(uv < vec2f(0.0)) || any(uv >= vec2f(1.0)) { return 1.0; }
    let texel = vec2<i32>(uv * vec2f(textureDimensions(t_shadow)));
    return select(0.0, 1.0, textureLoad(t_shadow, texel, i32(cascade), 0) >= min(ndc.z - sp.bias, 1.0));
}

// The mean radiance the height fog scatters toward the camera between the froxel volume's end and
// `dist` along `dir` from `eye`: `ambient` (its colour and the sky's light, which alone reaches down
// into thick fog) plus the first sky light, phase-weighted as the froxels are and shadowed by the
// scene, the clouds and the fog on its way. Sampled at `far_fog_steps` points spaced
// so each stands for as much of the fog's scattering (`noise` jitters them), so their plain mean
// is the answer.
fn far_fog_light(ambient: vec3<f32>, eye: vec3<f32>, dir: vec3<f32>, dist: f32, noise: f32) -> vec3<f32> {
    let fog = camera.fog;
    let L = cloud_shadow.sun.xyz;
    let steps = debug.far_fog_steps;
    if steps == 0u || dist <= FOG_VOLUME_DISTANCE || L.y <= 0.0 || debug.disable_direct != 0u {
        return ambient;
    }
    let near = height_fog_depth(fog, eye.y, dir, FOG_VOLUME_DISTANCE);
    let scattered = 1.0 - exp(near - height_fog_depth(fog, eye.y, dir, dist));
    var lit = 0.0;
    for (var i = 0u; i < steps; i++) {
        let depth = near - log(1.0 - scattered * (f32(i) + noise) / f32(steps));
        let pos = eye + dir * clamp(height_fog_distance(fog, eye.y, dir, depth), FOG_VOLUME_DISTANCE, dist);
        var vis = far_sun(pos) * exp(-height_fog_depth(fog, pos.y, L, 1e4));
        let c = cloud_shadow_coord(cloud_shadow, pos);
        if c.z > 0.0 {
            vis *= mix(1.0, textureSampleLevel(t_cloud_shadow, s_linear, c.xy, 0.0).r, c.z);
        }
        lit += vis;
    }
    let g = FOG_PHASE_G;
    let denom = 1.0 + g * g - 2.0 * g * dot(L, dir);
    let phase = (1.0 - g * g) / (denom * sqrt(denom) * 4.0 * PI);
    return ambient + cloud_shadow.light.rgb * (phase * lit / f32(steps));
}

// `light`, the far fog's radiance, seen through the air before the distance that halves what the fog
// scatters: a sea of fog fades toward the horizon like the land around it.
fn fog_through_air(light: vec3<f32>, uv: vec2<f32>, eye_y: f32, dir: vec3<f32>, dist: f32) -> vec3<f32> {
    if dist <= FOG_VOLUME_DISTANCE { return light; }
    let near = height_fog_depth(camera.fog, eye_y, dir, FOG_VOLUME_DISTANCE);
    let scattered = 1.0 - exp(near - height_fog_depth(camera.fog, eye_y, dir, dist));
    let middle = height_fog_distance(camera.fog, eye_y, dir, near - log(1.0 - 0.5 * scattered));
    let coord = aerial_coord(uv, clamp(middle, FOG_VOLUME_DISTANCE, dist));
    let air = textureSampleLevel(t_aerial, s_linear, coord.xyz, 0.0);
    return light * mix(1.0, air.a, coord.w) + air.rgb * coord.w;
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
    let clouds = textureLoad(t_clouds, px, 0);
    color = vec4f(color.rgb * clouds.a + clouds.rgb, color.a);
    if camera.fog.x <= 0.0 {
        return color;
    }
    let dir = normalize(to_point);
    let sky_dist = mix(FOG_GROUND_DISTANCE, FOG_SKY_DISTANCE, smoothstep(-0.01, 0.0, dir.y));
    let dist = select(length(to_point), sky_dist, depth <= 0.0);
    let noise = fract(interleaved_gradient_noise(in.pos.xy) + camera.depth_params.z * 0.618034);
    let light = far_fog_light(camera.fog_color.rgb + in.skylight, camera.inv_view[3].xyz, dir, dist, noise);
    let seen = fog_through_air(light, in.pos.xy / dims, camera.inv_view[3].y, dir, dist);
    let fog = height_fog(t_fog, s_linear, camera.fog, seen, camera.inv_view[3].y, in.pos.xy / dims, dir, dist);
    return vec4f(color.rgb * fog.a + (fog.rgb + textureLoad(t_far_beams, px, 0).rgb) * cp.exposure, color.a);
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
