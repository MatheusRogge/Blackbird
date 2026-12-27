enable wgpu_binding_array;

#import camera
#import gbuffer
#import model

@group(0) @binding(0)
var<uniform> camera: CameraUniform;
// The rain cover map (rendering::pass::shadow): depth from straight above, and the start of the
// ShadowView it was drawn with.
@group(0) @binding(1)
var<uniform> rain_view_proj: mat4x4<f32>;
@group(0) @binding(2)
var rain_cover: texture_depth_2d;
@group(0) @binding(3)
var rain_cover_sampler: sampler_comparison;

// Every material texture (rendering::pass::material::BindlessTextures), indexed by
// `material_slots`. The size mirrors `MAX_BINDLESS_TEXTURES`.
@group(1) @binding(0)
var textures: binding_array<texture_2d<f32>, 4096>;
@group(1) @binding(1)
var tex_sampler: sampler;

@group(2) @binding(0)
var<storage, read> models: array<Model>;
// The instance slot of each instance of the current draw (`InstanceList`).
@group(2) @binding(1)
var<storage, read> instance_ids: array<u32>;
// The geometry arena's vertices as floats (`rendering::mesh::Vertex`, position first), for skinned
// meshes' previous pose (`Model::motion`).
@group(2) @binding(2)
var<storage, read> vertex_floats: array<f32>;
const VERTEX_FLOATS: i32 = 15;
// Per instance slot (rendering::pass::material::MATERIAL_RECORD), its textures' slots in
// `textures`: albedo, normal, metallic-roughness (glTF layout: G = roughness, B = metallic),
// emissive, diffuse transmission factor (in A, linear) and color (RGB, sRGB); then a terrain tile's
// layer count (0 otherwise), splat map, its layers' albedo, normal and metallic-roughness (4 each)
// and their tilings (f32 bits).
@group(2) @binding(3)
var<storage, read> material_slots: array<array<u32, 24>>;
const TERRAIN_LAYER_COUNT: u32 = 6u;
const TERRAIN_SPLAT: u32 = 7u;
const TERRAIN_ALBEDO: u32 = 8u;
const TERRAIN_NORMAL: u32 = 12u;
const TERRAIN_METALLIC_ROUGHNESS: u32 = 16u;
const TERRAIN_TILING: u32 = 20u;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) tangent: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) color: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) world_tangent: vec4<f32>,
    @location(4) @interpolate(flat) material: vec4<f32>,
    @location(5) @interpolate(flat) base_color: vec4<f32>,
    @location(6) @interpolate(flat) emissive: vec4<f32>,
    @location(7) @interpolate(flat) diffuse_transmission: vec4<f32>,
    // Origin-relative world position; w: `Model::attenuation`'s relief depth.
    @location(8) world: vec4<f32>,
    // Last frame's clip position, for the velocity target.
    @location(9) previous_clip: vec4<f32>,
    @location(10) @interpolate(flat) wet: vec4<f32>,
    @location(11) @interpolate(flat) ripples: vec4<f32>,
    @location(12) @interpolate(flat) layers: vec4<f32>,
    @location(13) @interpolate(flat) sheen: vec4<f32>,
    @location(14) @interpolate(flat) subsurface: vec4<f32>,
    @location(15) @interpolate(flat) hair: vec4<f32>,
    // The instance slot, for `material_slots`.
    @location(16) @interpolate(flat) slot: u32,
};

struct GBufferOutput {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
    // r: roughness, g: metallic, b: occlusion (`ao` multiplies its own in), a: shading model.
    @location(2) material: vec4<f32>,
    @location(3) emissive: vec4<f32>,
    // The shading model's parameters (`#import gbuffer`).
    @location(4) params: vec4<f32>,
    // Offset in UV from this pixel to where its surface was last frame, in the history's
    // (jittered as this frame) coordinates: `taa` reprojects with it.
    @location(5) velocity: vec2<f32>,
};

@vertex
fn vs_main(in: VertexInput, @builtin(instance_index) instance: u32, @builtin(vertex_index) vertex: u32) -> VertexOutput {
    var out: VertexOutput;
    out.slot = instance_ids[instance];
    let m = models[out.slot];

    var world = (m.model * vec4<f32>(in.position, 1.0)).xyz;
    let height = plant_height(in.tangent.w);
    world += wind_offset(m, height, world, camera.time.x, camera.origin.xyz, camera.time.zw);
    out.clip_position = camera.view_proj * vec4<f32>(world, 1.0);
    var previous = in.position;
    if m.motion.x != 0 {
        let base = (i32(vertex) + m.motion.x) * VERTEX_FLOATS;
        previous = vec3f(vertex_floats[base], vertex_floats[base + 1], vertex_floats[base + 2]);
    }
    out.world = vec4f(world, m.attenuation.w);
    var previous_world = (m.prev_model * vec4<f32>(previous, 1.0)).xyz;
    previous_world += wind_offset(m, height, previous_world, camera.time.y, camera.origin.xyz, camera.time.zw);
    out.previous_clip = camera.prev_view_proj * vec4<f32>(previous_world, 1.0);
    out.world_normal = normalize((m.normal * vec4<f32>(in.normal, 0.0)).xyz);
    out.color = in.color;
    out.uv = in.uv;
    if m.hair.w > 0.0 {
        out.world_tangent = vec4f(in.tangent.xyz, 1.0);
    } else {
        out.world_tangent = vec4<f32>(normalize((m.model * vec4<f32>(in.tangent.xyz, 0.0)).xyz), tangent_sign(in.tangent.w));
    }
    out.material = m.material;
    out.base_color = m.base_color;
    out.emissive = m.emissive;
    out.diffuse_transmission = m.diffuse_transmission;
    out.wet = m.wet;
    out.ripples = m.ripples;
    out.layers = m.layers;
    out.sheen = m.sheen;
    out.subsurface = m.subsurface;
    out.hair = m.hair;

    return out;
}

// ── Rain ──────────────────────────────────────────────────────────────────────

// A water film: wet dielectrics darken (light scatters longer inside the wet pores) and go glossy.
const WET_DARKENING: f32 = 0.6;
const WET_ROUGHNESS: f32 = 0.1;
// Snow and frost: bright, matte.
const SNOW_ALBEDO: f32 = 0.9;
const SNOW_ROUGHNESS: f32 = 0.6;
// How much of the surface a full frost whitens.
const FROST_OPACITY: f32 = 0.5;
// Streaks: noise cells across the wall (m) and down it, and how fast they run down (m/s).
const STREAK_WIDTH: f32 = 0.12;
const STREAK_LENGTH: f32 = 2.5;
const STREAK_SPEED: f32 = 0.05;
// Offset grids of ripple cells, each starting one ring per ring lifetime.
const RIPPLE_LAYERS: i32 = 4;
// The weather's puddle rings at full rain (density per m² per second, speed, radius, strength),
// for materials without their own: Osaka's.
const RAIN_RIPPLES: vec4<f32> = vec4f(14.0, 0.9, 0.12, 0.35);
// Ring wavefront thickness, as a share of the ring's full radius.
const RIPPLE_WIDTH: f32 = 0.15;
// How far off the surface (m) its cover is looked up: walls are judged by the side they face,
// ceilings from below themselves, and slopes don't cover themselves within the filter.
const RAIN_COVER_OFFSET: f32 = 0.5;

// The share of the weather that reaches the surface at `pos` (render-origin space) facing `n`: 0
// under a roof, 1 in the open and past the map. Four bilinear taps soften the cover's edge.
fn weather_exposure(pos: vec3<f32>, n: vec3<f32>) -> f32 {
    if camera.fog.w + camera.fog_color.w + camera.weather.x + camera.weather.y <= 0.0 {
        return 0.0;
    }
    let ndc = (rain_view_proj * vec4f(pos + n * RAIN_COVER_OFFSET, 1.0)).xyz;
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) {
        return 1.0;
    }
    // Lower than every caster, over cleared texels, is still open.
    let depth = saturate(ndc.z);
    let texel = 1.0 / vec2f(textureDimensions(rain_cover));
    var open = 0.0;
    for (var i = 0; i < 4; i++) {
        let tap = vec2f(f32(i & 1), f32(i >> 1u)) * 2.0 - 1.0;
        open += textureSampleCompareLevel(rain_cover, rain_cover_sampler, uv + tap * texel, depth);
    }
    // The soft edge lies on the open side, half a texel out: a roof ending at a thin wall would
    // otherwise leak in along the wall.
    return saturate(open * 0.75 - 2.0);
}

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2f(123.34, 456.21));
    return fract(dot(q, q + 45.32) * (q.x + 45.32));
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    return vec2f(hash21(p), hash21(p + 17.17));
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash21(i), hash21(i + vec2f(1.0, 0.0)), u.x), mix(hash21(i + vec2f(0.0, 1.0)), hash21(i + 1.0), u.x), u.y);
}

// How wet the surface is at `pos`: `wet.x`, in vertical streaks running slowly down with `wet.y`.
fn wetness(pos: vec3<f32>, wet: vec4<f32>, time: f32) -> f32 {
    if wet.y < 0.5 {
        return wet.x;
    }
    let across = (pos.x + pos.z) / STREAK_WIDTH;
    let down = (pos.y + time * STREAK_SPEED) / STREAK_LENGTH;
    let n = value_noise(vec2f(across, down)) * 0.7 + value_noise(vec2f(across * 2.3, down * 1.7)) * 0.3;
    return wet.x * mix(0.35, 1.0, smoothstep(0.35, 0.7, n));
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

// ── Terrain ───────────────────────────────────────────────────────────────────

// How far below the highest layer (splat weight + albedo alpha as height) another still shows.
const TERRAIN_BLEND_DEPTH: f32 = 0.2;

struct TerrainSample {
    albedo: vec3<f32>,
    // Tangent space, encoded like a normal map texel.
    normal: vec3<f32>,
    roughness: f32,
}

// A terrain tile's layers blended by the splat map at `uv` (0–1 over the terrain), height-blended:
// where weights meet, the layer whose albedo alpha is higher shows through. Sampled with explicit
// gradients: layers are skipped where they weigh nothing, which isn't uniform control flow.
fn terrain_material(instance: u32, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> TerrainSample {
    let slots = &material_slots[instance];
    let count = min((*slots)[TERRAIN_LAYER_COUNT], 4u);
    var weights = textureSampleGrad(textures[(*slots)[TERRAIN_SPLAT]], tex_sampler, uv, dx, dy);
    weights *= vec4f(vec4<bool>(count > 0u, count > 1u, count > 2u, count > 3u));
    if dot(weights, vec4f(1.0)) <= 0.0 {
        weights = vec4f(1.0, 0.0, 0.0, 0.0);
    }
    var colors: array<vec4<f32>, 4>;
    var top = 0.0;
    for (var i = 0u; i < count; i++) {
        if weights[i] > 0.0 {
            let tiling = bitcast<f32>((*slots)[TERRAIN_TILING + i]);
            colors[i] = textureSampleGrad(textures[(*slots)[TERRAIN_ALBEDO + i]], tex_sampler, uv * tiling, dx * tiling, dy * tiling);
            top = max(top, weights[i] + colors[i].a);
        }
    }
    var out = TerrainSample(vec3f(0.0), vec3f(0.0), 0.0);
    var total = 0.0;
    for (var i = 0u; i < count; i++) {
        let w = select(0.0, max(weights[i] + colors[i].a - top + TERRAIN_BLEND_DEPTH, 0.0), weights[i] > 0.0);
        if w > 0.0 {
            let tiling = bitcast<f32>((*slots)[TERRAIN_TILING + i]);
            let layer_uv = uv * tiling;
            let normal = textureSampleGrad(textures[(*slots)[TERRAIN_NORMAL + i]], tex_sampler, layer_uv, dx * tiling, dy * tiling).rgb;
            let roughness = textureSampleGrad(textures[(*slots)[TERRAIN_METALLIC_ROUGHNESS + i]], tex_sampler, layer_uv, dx * tiling, dy * tiling).g;
            out.albedo += colors[i].rgb * w;
            out.normal += (normal * 2.0 - 1.0) * w;
            out.roughness += roughness * w;
            total += w;
        }
    }
    out.albedo /= total;
    out.roughness /= total;
    out.normal = normalize(out.normal) * 0.5 + 0.5;
    return out;
}

// Jimenez 2014's noise, offset per frame (`frame` mod 1024): a threshold in [0, 1) per pixel.
fn interleaved_gradient_noise(pixel: vec2<f32>, frame: f32) -> f32 {
    let p = floor(pixel) + 5.588238 * (frame % 64.0);
    return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715))));
}

// Geometric specular antialiasing (Tokuyoshi & Kaplanyan 2019): where the shading normal changes
// within a pixel (tile seams, normal-map detail in the distance), a highlight or a mirror
// reflection would land on a few pixels and sparkle as the camera moves; the pixel's roughness is
// widened by the normal's screen-space variance instead, so specular, SSR and traced reflections
// all see the filtered lobe.
const SPECULAR_AA_VARIANCE: f32 = 0.25;
const SPECULAR_AA_MAX_KERNEL: f32 = 0.18;

fn specular_aa_variance(n: vec3<f32>) -> f32 {
    let dx = dpdx(n);
    let dy = dpdy(n);
    return min(2.0 * SPECULAR_AA_VARIANCE * (dot(dx, dx) + dot(dy, dy)), SPECULAR_AA_MAX_KERNEL);
}

// Perceptual roughness with GGX alpha² widened by `kernel`.
fn specular_aa_roughness(roughness: f32, kernel: f32) -> f32 {
    let a2 = roughness * roughness * roughness * roughness;
    return sqrt(sqrt(saturate(a2 + kernel)));
}

@fragment
fn fs_main(in: VertexOutput, @builtin(front_facing) front_facing: bool) -> GBufferOutput {
    // Sample before discarding: implicit-derivative sampling must stay in uniform control flow.
    // Biased sharper while TAA upscales (`depth_params.w`).
    let bias = camera.depth_params.w;
    let slots = material_slots[in.slot];
    let albedo = textureSampleBias(textures[slots[0]], tex_sampler, in.uv, bias) * in.base_color * vec4<f32>(in.color, 1.0);
    let normal_sample = textureSampleBias(textures[slots[1]], tex_sampler, in.uv, bias).rgb;
    let metallic_roughness = textureSampleBias(textures[slots[2]], tex_sampler, in.uv, bias);
    var emissive = textureSampleBias(textures[slots[3]], tex_sampler, in.uv, bias).rgb * in.emissive.rgb;
    var surface = in;
    if in.hair.w > 0.0 {
        emissive = in.world_tangent.xyz;
        surface.world_tangent = vec4f(1.0, 0.0, 0.0, 1.0);
    }
    let diffuse_transmission = in.diffuse_transmission * vec4f(
        textureSampleBias(textures[slots[5]], tex_sampler, in.uv, bias).rgb,
        textureSampleBias(textures[slots[4]], tex_sampler, in.uv, bias).a,
    );
    return write_gbuffer(surface, front_facing, albedo, normal_sample, metallic_roughness, emissive, diffuse_transmission);
}

struct ReliefOutput {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) material: vec4<f32>,
    @location(3) emissive: vec4<f32>,
    @location(4) params: vec4<f32>,
    @location(5) velocity: vec2<f32>,
    @builtin(frag_depth) depth: f32,
}

// Most steps of a view ray through the relief, grazing and head-on, and of a sun ray out. Rays take
// one per pixel the relief shifts them by, if that's fewer, but at least RELIEF_MIN_STEPS.
const RELIEF_STEPS: vec2<f32> = vec2f(48.0, 12.0);
const RELIEF_SHADOW_STEPS: f32 = 12.0;
const RELIEF_MIN_STEPS: f32 = 4.0;
const RELIEF_REFINEMENTS: u32 = 5u;
// Pixels of shift, and share of the relief's depth, the hit is refined to: head-on it shifts by
// nothing, but a rough depth shadows itself.
const RELIEF_PRECISION: vec2<f32> = vec2f(0.15, 0.02);
// Rays closer to the surface than this (cosine) are taken as this steep, or they'd smear along it.
const RELIEF_MIN_COS: f32 = 0.1;
// Pixels the relief must be deep to show at all, and to show fully.
const RELIEF_FADE: vec2<f32> = vec2f(0.75, 2.5);
// The surroundings a point's depth is judged against, in relief depths across, and how fast being
// below their mean height closes it off.
const RELIEF_CAVITY_SIZE: f32 = 4.0;
const RELIEF_CAVITY: f32 = 4.0;
// How much higher than a sun ray (share of the relief's depth) the surface must be to block it all.
const RELIEF_PENUMBRA: f32 = 0.12;

// Surfaces with a height map (`Mesh::displacement_texture`): parallax occlusion mapping whose
// pixels are where the relief is. Their depth, position and motion are the relief's, so objects,
// AO, contact shadows, reflections, fog and TAA meet it rather than the flat mesh, and it shadows
// itself from the sun, and from everything else by how deep it lies among its surroundings (the
// material target's occlusion). What only knows the flat mesh (shadow maps, traced rays) is looked up from
// there: `lighting` gets the way back in the normal target's alpha (`relief_*` in wgsl/gbuffer.wgsl).
// The mesh is the relief's highest point, so depth only grows: early-Z still works.
@fragment
@early_depth_test(less_equal)
fn fs_relief(in: VertexOutput, @builtin(front_facing) front_facing: bool) -> ReliefOutput {
    let bias = exp2(camera.depth_params.w);
    let uv_x = dpdx(in.uv);
    let uv_y = dpdy(in.uv);
    let world_x = dpdx(in.world.xyz);
    let world_y = dpdy(in.world.xyz);
    let slots = material_slots[in.slot];
    let V = normalize(camera.inv_view[3].xyz - in.world.xyz);
    var N = normalize(in.world_normal);
    N = select(-N, N, dot(N, V) >= 0.0);

    // UV per metre along a world direction, from this pixel's derivatives (Schüler's cotangent
    // frame): right for any mapping, mirrored and stretched ones included.
    let across_x = cross(world_y, N);
    let across_y = cross(N, world_x);
    let det = dot(world_x, across_x);
    let uv_per_m = mat3x2<f32>(
        uv_x * across_x.x + uv_y * across_y.x,
        uv_x * across_x.y + uv_y * across_y.y,
        uv_x * across_x.z + uv_y * across_y.z,
    ) * (1.0 / select(det, 1e-12, abs(det) < 1e-12));

    let pixel = max(min(length(world_x), length(world_y)), 1e-6);
    let scale = in.world.w * smoothstep(RELIEF_FADE.x, RELIEF_FADE.y, in.world.w / pixel);
    let noise = interleaved_gradient_noise(in.clip_position.xy, camera.depth_params.z);
    var surface = in;
    var offset = 0.0;
    var shade = 0.0;
    var open = 1.0;
    if scale > 0.0 {
        let cos_v = max(dot(N, V), RELIEF_MIN_COS);
        // The way down to the relief's lowest point.
        let path = scale / cos_v;
        let uv_path = uv_per_m * (-V * path);
        let shift = scale * sqrt(1.0 - cos_v * cos_v) / pixel;
        let steps = ceil(clamp(shift, RELIEF_MIN_STEPS, mix(RELIEF_STEPS.x, RELIEF_STEPS.y, cos_v)));
        // One mip for the whole march, between the footprint's axes: anisotropic filtering read up
        // to 16 times per step.
        let size = vec2f(textureDimensions(textures[slots[7]]));
        let lod = 0.5 * log2(max(length(uv_x * size) * length(uv_y * size), 1e-12)) + camera.depth_params.w;
        var above = 0.0;
        var below = 1.0;
        for (var i = 0.0; i < steps; i += 1.0) {
            let s = (i + noise) / steps;
            if relief_height(slots[7], in.uv + uv_path * s, lod) >= 1.0 - s {
                below = s;
                break;
            }
            above = s;
        }
        let close_enough = min(RELIEF_PRECISION.x / max(shift, 1e-6), RELIEF_PRECISION.y);
        for (var i = 0u; i < RELIEF_REFINEMENTS && below - above > close_enough; i++) {
            let s = (above + below) * 0.5;
            if relief_height(slots[7], in.uv + uv_path * s, lod) >= 1.0 - s {
                below = s;
            } else {
                above = s;
            }
        }
        offset = below * path;
        surface.uv = in.uv + uv_path * below;
        surface.world = vec4f(in.world.xyz - V * offset, in.world.w);
        surface.previous_clip = in.previous_clip - camera.prev_view_proj * vec4f(V * offset, 0.0);

        // A coarse mip is the mean height around the point.
        let around = lod + log2(max(RELIEF_CAVITY_SIZE * scale / sqrt(length(world_x) * length(world_y)), 1.0));
        let sunk = RELIEF_CAVITY * max(relief_height(slots[7], surface.uv, around) - (1.0 - below), 0.0);
        open = 1.0 / (1.0 + sunk * sunk);

        let sun = vec3f(camera.weather.z, sqrt(max(1.0 - dot(camera.weather.zw, camera.weather.zw), 0.0)), camera.weather.w);
        let cos_l = dot(N, sun);
        if cos_l > 0.0 && below > 0.0 {
            let way = below * scale / max(cos_l, RELIEF_MIN_COS);
            let uv_out = uv_per_m * (sun * way);
            let shadow_steps = ceil(clamp(way / pixel, RELIEF_MIN_STEPS, RELIEF_SHADOW_STEPS));
            for (var i = 0.0; i < shadow_steps && shade < 1.0; i += 1.0) {
                let s = (i + noise) / shadow_steps;
                let height = relief_height(slots[7], surface.uv + uv_out * s, lod);
                shade = max(shade, (height - (1.0 - below * (1.0 - s))) / RELIEF_PENUMBRA);
            }
        }
    }

    let albedo = textureSampleGrad(textures[slots[0]], tex_sampler, surface.uv, uv_x * bias, uv_y * bias) * in.base_color * vec4<f32>(in.color, 1.0);
    let normal_sample = textureSampleGrad(textures[slots[1]], tex_sampler, surface.uv, uv_x * bias, uv_y * bias).rgb;
    let metallic_roughness = textureSampleGrad(textures[slots[2]], tex_sampler, surface.uv, uv_x * bias, uv_y * bias);
    let emissive = textureSampleGrad(textures[slots[3]], tex_sampler, surface.uv, uv_x * bias, uv_y * bias).rgb * in.emissive.rgb;
    let diffuse_transmission = in.diffuse_transmission * vec4f(
        textureSampleGrad(textures[slots[5]], tex_sampler, surface.uv, uv_x * bias, uv_y * bias).rgb,
        textureSampleGrad(textures[slots[4]], tex_sampler, surface.uv, uv_x * bias, uv_y * bias).a,
    );
    let g = write_gbuffer(surface, front_facing, albedo, normal_sample, metallic_roughness, emissive, diffuse_transmission);
    let clip = camera.view_proj * vec4f(surface.world.xyz, 1.0);
    let normal = vec4f(g.normal.xyz, encode_relief(offset, saturate(shade), noise));
    let material = vec4f(g.material.rg, g.material.b * open, g.material.a);
    // Apart from the occlusion, which `ao` multiplies: lamps shouldn't see the corners of the room.
    let params = select(g.params, vec4f(0.0, 0.0, 0.0, 1.0 - open), decode_shading(g.material.a) == SHADING_STANDARD);
    return ReliefOutput(g.albedo, normal, material, g.emissive, params, g.velocity, min(clip.z / clip.w, in.clip_position.z));
}

fn relief_height(slot: u32, uv: vec2<f32>, lod: f32) -> f32 {
    return textureSampleLevel(textures[slot], tex_sampler, uv, lod).r;
}

// Terrain tiles (`Mesh::terrain`), a pipeline of their own so `fs_main` doesn't carry the blend.
// The tile's base color is its layers' average, for passes that don't blend them, so it's unused.
@fragment
fn fs_terrain(in: VertexOutput, @builtin(front_facing) front_facing: bool) -> GBufferOutput {
    let grad_scale = exp2(camera.depth_params.w);
    let terrain = terrain_material(in.slot, in.uv, dpdx(in.uv) * grad_scale, dpdy(in.uv) * grad_scale);
    let metallic_roughness = vec4f(0.0, terrain.roughness, 0.0, 1.0);
    return write_gbuffer(in, front_facing, vec4f(terrain.albedo * in.color, 1.0), terrain.normal, metallic_roughness, vec3f(0.0), vec4f(0.0));
}

// The G-buffer from a surface's sampled material: normal mapping, rain, specular AA, the alpha
// test and the shading model.
fn write_gbuffer(
    in: VertexOutput,
    front_facing: bool,
    albedo: vec4<f32>,
    normal_sample: vec3<f32>,
    metallic_roughness: vec4<f32>,
    emissive: vec3<f32>,
    diffuse_transmission: vec4<f32>,
) -> GBufferOutput {
    var out: GBufferOutput;

    var N = normalize(in.world_normal);
    if !front_facing && in.material.y > 0.5 {
        N = -N;
    }
    let T = normalize(in.world_tangent.xyz);
    let B = cross(N, T) * in.world_tangent.w;

    let tangent_normal = normalize(normal_sample * 2.0 - 1.0);
    var world_normal = normalize(T * tangent_normal.x + B * tangent_normal.y + N * tangent_normal.z);

    // The streaks and rings are laid out in absolute world space, so they hold still when the
    // render origin moves.
    let world_pos = in.world.xyz + camera.origin.xyz;
    let time = camera.time.x;
    let metallic = metallic_roughness.b * in.material.z;
    // Snow settles on what faces up (by the mesh's own normal, not its bumps) and frost rimes the
    // rest, both over any water film.
    let exposure = weather_exposure(in.world.xyz, N);
    let snow = camera.weather.x * exposure * smoothstep(0.55, 0.85, N.y);
    let frost = camera.weather.y * exposure * (1.0 - snow) * FROST_OPACITY;
    // The weather wets everything it reaches at least as much as it says, and rings every puddle
    // there while it rains.
    let film = vec4f(max(in.wet.x, camera.fog.w * exposure), in.wet.yzw);
    let wet = wetness(world_pos, film, time) * (1.0 - metallic) * (1.0 - snow);
    let rain = vec4f(RAIN_RIPPLES.x * camera.fog_color.w, RAIN_RIPPLES.yz, RAIN_RIPPLES.w * exposure);
    let ripples = select(in.ripples, rain, in.ripples.w <= 0.0 && camera.fog_color.w > 0.0);
    var roughness = mix(mix(metallic_roughness.g * in.material.w, WET_ROUGHNESS, wet), SNOW_ROUGHNESS, snow + frost);
    // Rings on standing water: upward-facing and smooth (wet or not), where reflections show them.
    if ripples.w > 0.0 {
        let tilt = ripple_tilt(world_pos.xz, ripples, time);
        let fade = smoothstep(0.5, 0.9, world_normal.y) * (1.0 - smoothstep(0.3, 0.7, roughness));
        world_normal = normalize(world_normal + vec3f(tilt.x, 0.0, tilt.y) * fade);
    }
    // Derivatives also need uniform control flow, so before the discard.
    let normal_variance = specular_aa_variance(world_normal);
    // Hair cards: alpha sharpened to the coverage of the cutoff's edge within the pixel (Golus's
    // anti-aliased alpha test), then dithered per pixel and frame so TAA averages strand edges into
    // partial coverage (alpha to coverage without MSAA).
    let hair = in.hair.x > 0.0;
    let coverage = saturate((albedo.a - in.material.x) / max(fwidth(albedo.a), 1e-4) + 0.5);
    let dithered = hair && in.material.x > 0.0;
    let noise = interleaved_gradient_noise(in.clip_position.xy, camera.depth_params.z);
    // `Mesh::fade`: fading in keeps the pixels below its share, fading out (negative) those above.
    let faded = select(noise >= in.wet.w, noise < 1.0 + in.wet.w, in.wet.w < 0.0);
    if faded || select(albedo.a < in.material.x, coverage <= noise, dithered) {
        discard;
    }

    out.albedo = vec4f(mix(albedo.rgb * mix(1.0, WET_DARKENING, wet), vec3f(SNOW_ALBEDO), snow + frost), albedo.a);
    out.normal = vec4<f32>(world_normal * 0.5 + 0.5, 0.0);
    roughness = specular_aa_roughness(roughness, normal_variance);
    // One model per pixel; a material with several layers keeps the first of these.
    var shading = SHADING_STANDARD;
    var params = vec4f(0.0);
    if hair {
        shading = SHADING_HAIR;
        let direction = T * cos(in.hair.y) + B * sin(in.hair.y);
        let along = normalize(direction - world_normal * dot(direction, world_normal));
        params = vec4f(encode_tangent(world_normal, along), in.hair.z / MAX_HAIR_SHIFT, 0.0, 0.0);
    } else if in.layers.x > 0.0 {
        shading = SHADING_CLEARCOAT;
        params = vec4f(in.layers.x, in.layers.y, 0.0, 0.0);
    } else if in.layers.z > 0.0 {
        shading = SHADING_ANISOTROPIC;
        // glTF: the direction `rotation` from the tangent toward the bitangent, kept ⟂ the normal.
        let direction = T * cos(in.layers.w) + B * sin(in.layers.w);
        let along = normalize(direction - world_normal * dot(direction, world_normal));
        params = vec4f(in.layers.z, encode_tangent(world_normal, along), 0.0, 0.0);
    } else if any(in.sheen.rgb > vec3f(0.0)) {
        shading = SHADING_SHEEN;
        params = in.sheen;
    } else if in.subsurface.w > 0.0 {
        shading = SHADING_SUBSURFACE;
        params = vec4f(in.subsurface.rgb, saturate(in.subsurface.w / MAX_SUBSURFACE_RADIUS));
    } else if diffuse_transmission.a > 0.0 {
        shading = SHADING_TRANSMISSIVE;
        params = diffuse_transmission;
    }
    out.material = vec4<f32>(roughness, metallic * (1.0 - snow - frost), 1.0, encode_shading(shading));
    // Alpha: a subsurface material's thickness (m), where its params have no room.
    out.emissive = vec4<f32>(emissive, select(0.0, in.emissive.w, shading == SHADING_SUBSURFACE));
    out.params = params;
    // Last frame's position, with last frame's jitter undone and this frame's applied, as `taa`'s
    // history needs. Behind last frame's camera: far off-screen, so the history is dropped.
    let current_clip = camera.view_proj * vec4f(in.world.xyz, 1.0);
    let current = current_clip.xy / current_clip.w;
    let previous = in.previous_clip.xy / in.previous_clip.w - camera.jitter.zw + camera.jitter.xy;
    out.velocity = select(vec2f(2.0), (previous - current) * vec2f(0.5, -0.5), in.previous_clip.w > 0.0);

    return out;
}
