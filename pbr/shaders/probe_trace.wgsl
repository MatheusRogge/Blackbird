#import lights
#import bvh
#import probes
#import sky
#import math

const GOLDEN_RATIO: f32 = 1.6180339887498948;

// ── BVH structures ─────────────────────────────────────────────────────────────

// ── Other structures ──────────────────────────────────────────────────────────

struct TraceResult {
    hit:    bool,
    pos:    vec3<f32>,
    normal: vec3<f32>,
    dist:   f32,
    tri:    u32,
    // Hit the back of a single-sided triangle.
    backface: bool,
}

// ── Bindings ──────────────────────────────────────────────────────────────────

@group(0) @binding(0) var<storage, read> bvh_nodes:    array<BvhNode>;
@group(0) @binding(1) var<storage, read> bvh_tris:     array<BvhTriangle>;
@group(0) @binding(2) var<uniform>       bvh_info:     BvhInfo;
@group(0) @binding(3) var<uniform>       probe_params: ProbeGridParams;
@group(0) @binding(4) var<storage, read> sky_lights:   array<GpuSkyLight>;
@group(0) @binding(5) var<uniform>       light_counts: LightCounts;
@group(0) @binding(6) var<uniform>       frame:        ProbeTraceFrame;
@group(0) @binding(7) var<storage, read_write> ray_radiance:  array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> ray_direction: array<vec4<f32>>;
@group(0) @binding(9)  var<storage, read> point_lights: array<GpuPointLight>;
@group(0) @binding(10) var<storage, read> spot_lights:  array<GpuSpotLight>;
@group(0) @binding(11) var<storage, read> area_lights:  array<GpuAreaLight>;
// The atlases `probe_update` wrote last, for the bounces after the first.
@group(0) @binding(12) var irradiance_atlas: texture_2d<f32>;
@group(0) @binding(13) var visibility_atlas: texture_2d<f32>;
@group(0) @binding(14) var probe_sampler: sampler;
@group(0) @binding(15) var<storage, read> bvh_instances: array<BvhInstance>;
// The sky's radiance by direction (rendering::pass::sky).
@group(0) @binding(16) var t_sky: texture_2d<f32>;
// The sun's transmittance through the clouds (rendering::pass::clouds) and where it lies.
@group(0) @binding(17) var t_cloud_shadow: texture_2d<f32>;
@group(0) @binding(18) var<uniform> cloud_shadow: CloudShadow;

// Shadow rays start this far off the surface, as a fraction of the probe spacing.
const SHADOW_BIAS: f32 = 0.002;
// Shadow rays toward directional lights stop here.
const SKY_SHADOW_DISTANCE: f32 = 1.0e4;

// ── Ray–AABB intersection (slab method) ───────────────────────────────────────

fn ray_aabb_hit(ro: vec3<f32>, inv_rd: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>, t_max: f32) -> f32 {
    let t1 = (lo - ro) * inv_rd;
    let t2 = (hi - ro) * inv_rd;
    let t_near = max(max(min(t1.x, t2.x), min(t1.y, t2.y)), min(t1.z, t2.z));
    let t_far  = min(min(max(t1.x, t2.x), max(t1.y, t2.y)), max(t1.z, t2.z));
    if t_near > t_far || t_far < 0.0 || t_near > t_max { return -1.0; }
    // A ray starting inside the box (always the case for the root) has a negative t_near.
    return max(t_near, 0.0);
}

// ── Möller–Trumbore ray–triangle intersection ─────────────────────────────────

fn ray_tri_hit(ro: vec3<f32>, rd: vec3<f32>, v0: vec3<f32>, v1: vec3<f32>, v2: vec3<f32>) -> f32 {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h  = cross(rd, e2);
    let a  = dot(e1, h);
    if abs(a) < 1e-7 { return -1.0; }
    let f  = 1.0 / a;
    let s  = ro - v0;
    let u  = f * dot(s, h);
    if u < 0.0 || u > 1.0 { return -1.0; }
    let q  = cross(s, e1);
    let v  = f * dot(rd, q);
    if v < 0.0 || u + v > 1.0 { return -1.0; }
    let t  = f * dot(e2, q);
    if t < 1e-4 { return -1.0; }
    return t;
}

// ── Iterative BVH traversal ───────────────────────────────────────────────────

// Seeded per ray in `main`, advanced by the light sampling.
var<private> rng_state: u32;
// The ray's seed, for draws that must not depend on the order triangles are tested in.
var<private> ray_seed: u32;

fn next_random() -> f32 {
    rng_state = rng_state * 747796405u + 2891336453u;
    var word = ((rng_state >> ((rng_state >> 28u) + 4u)) ^ rng_state) * 277803737u;
    word = (word >> 22u) ^ word;
    return f32(word >> 8u) / 16777216.0;
}

fn hash_u32(x: u32) -> u32 {
    let state = x * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Alpha-tested (cut-out) triangles store the fraction of their area that is solid. A ray passes
// through the rest with that probability; the probes' temporal blend averages it into partial
// occlusion. The draw hashes the ray's seed with the triangle's first vertex (local, so with its
// instance too, or copies of a mesh would let the same rays through), so it doesn't depend on the
// traversal order: drawn from a stream advanced per test, it changed with the BVH's layout, and
// so did every later draw of the ray (the light sampling), shifting the GI.
fn passes_cutout(tri: BvhTriangle, instance: u32) -> bool {
    let coverage = unpack4x8unorm(tri.roughness_coverage).y;
    if coverage >= 1.0 {
        return false;
    }
    let v = bitcast<vec3<u32>>(tri.v0);
    let h = hash_u32(ray_seed ^ hash_u32(instance ^ hash_u32(v.x ^ hash_u32(v.y ^ hash_u32(v.z)))));
    return f32(h >> 8u) / 16777216.0 >= coverage;
}

// With `any_hit`, returns at the first hit closer than `max_dist` (for shadow rays), without the
// closest-hit position, normal or triangle. Walks the TLAS in world space; at a leaf, the ray moves
// into that instance's space for its BLAS (a ray parameter is the same distance in both spaces)
// and back once the stack drops to where the BLAS began.
fn bvh_trace(ro_ws: vec3<f32>, rd_ws: vec3<f32>, max_dist: f32, any_hit: bool) -> TraceResult {
    var result: TraceResult;
    result.hit  = false;
    result.dist = max_dist;

    var ro = ro_ws;
    var rd = rd_ws;
    var inv_rd = 1.0 / rd;
    var stack: array<u32, 64>;
    var sp: i32 = 1;
    stack[0] = 0u;
    // Stack entries from here up are BLAS nodes; -1 while in the TLAS.
    var blas_base: i32 = -1;
    var instance = 0u;

    while sp > 0 {
        if sp == blas_base {
            ro = ro_ws;
            rd = rd_ws;
            inv_rd = 1.0 / rd;
            blas_base = -1;
        }
        sp -= 1;
        let node = bvh_nodes[stack[sp]];

        if ray_aabb_hit(ro, inv_rd, node.aabb_min, node.aabb_max, result.dist) < 0.0 { continue; }

        if (node.right_or_prim_count & 0x80000000u) != 0u {
            let first = node.left_or_first_prim;
            if blas_base < 0 {
                // TLAS leaf: one instance.
                instance = first;
                let inst = bvh_instances[first];
                ro = instance_point(inst, ro_ws);
                rd = instance_dir(inst, rd_ws);
                inv_rd = 1.0 / rd;
                blas_base = sp;
                stack[sp] = inst.blas_root;
                sp += 1;
                continue;
            }
            let count = node.right_or_prim_count & 0x7FFFFFFFu;
            for (var i = 0u; i < count; i++) {
                let tri = bvh_tris[first + i];
                let t = ray_tri_hit(ro, rd, tri.v0, tri.v1, tri.v2);
                if t > 0.0 && t < result.dist && !passes_cutout(tri, instance) {
                    result.hit    = true;
                    result.dist   = t;
                    if any_hit { return result; }
                    result.pos    = ro_ws + rd_ws * t;
                    let n_local = cross(tri.v1 - tri.v0, tri.v2 - tri.v0);
                    // The same sign as in world space: dot(M⁻ᵀn, d) = dot(n, M⁻¹d).
                    let behind = dot(n_local, rd) > 0.0;
                    let n = normalize(instance_normal(bvh_instances[instance], n_local));
                    result.normal = select(n, -n, behind);
                    result.tri    = first + i;
                    result.backface = behind && unpack4x8unorm(tri.roughness_coverage).z < 0.5;
                }
            }
        } else {
            // Internal — push both children.
            if sp < 62 {
                stack[sp]     = node.left_or_first_prim;
                stack[sp + 1] = node.right_or_prim_count;
                sp += 2;
            }
        }
    }

    return result;
}

// ── Ray generation ────────────────────────────────────────────────────────────

fn spherical_fibonacci(idx: u32, total: u32) -> vec3<f32> {
    let i       = f32(idx);
    let n       = f32(total);
    let theta   = 2.0 * PI * i / GOLDEN_RATIO;
    let cos_phi = 1.0 - (2.0 * i + 1.0) / n;
    let sin_phi = sqrt(max(0.0, 1.0 - cos_phi * cos_phi));
    return frame.frame_rotation * vec3<f32>(cos(theta) * sin_phi, sin(theta) * sin_phi, cos_phi);
}

// The cascade of the probe being traced (`main`).
var<private> cascade: u32;

fn probe_world_position(probe_index: u32) -> vec3<f32> {
    let dim = probe_params.grid_dim;
    let local = probe_index % probe_params.probe_count;
    let ci  = vec3<i32>(vec3<u32>(local % dim.x, (local / dim.x) % dim.y, local / (dim.x * dim.y)));
    let grid = probe_params.cascades[cascade];
    return grid.grid_origin + vec3<f32>(ci) * grid.probe_spacing + probe_offset(probe_slot(ci));
}

// ── Shading helpers ───────────────────────────────────────────────────────────

// Mirrors rendering::bvh::EMISSIVE_AREA_LIGHT.
const EMISSIVE_AREA_LIGHT: u32 = 0x80000000u;

// rendering::bvh::pack_emissive: unorm8 rgb × 2^(bits 24–30 − 64).
fn unpack_emissive(e: u32) -> vec3<f32> {
    return vec3f(f32(e & 0xffu), f32((e >> 8u) & 0xffu), f32((e >> 16u) & 0xffu)) / 255.0
        * exp2(f32((e >> 24u) & 0x7fu) - 64.0);
}

fn view_to_world(p: vec3<f32>) -> vec3<f32> {
    return (frame.inv_view * vec4<f32>(p, 1.0)).xyz;
}

// Fades a light out over the last quarter of its cull range, as in lighting.wgsl.
fn range_fade(dist: f32, range: f32) -> f32 {
    let w = saturate((range - dist) / (0.25 * range));
    return w * w;
}

// ── Probe lookup (mirrors lighting.wgsl's `sample_probe_irradiance`) ───────────

fn atlas_uv(probe_index: u32, oct_uv: vec2<f32>, texel_size: u32) -> vec2<f32> {
    let ts   = f32(texel_size);
    let tile = ts + 2.0;
    let col  = f32(probe_index % PROBES_PER_ROW);
    let row  = f32(probe_index / PROBES_PER_ROW);
    let px   = oct_uv * ts + 1.0;
    return vec2f((col * tile + px.x) / (f32(PROBES_PER_ROW) * tile), (row * tile + px.y) / (f32(PROBES_PER_COL) * tile));
}

// Atlas slot of the probe at `ci` in `cascade`'s grid.
fn probe_slot(ci: vec3<i32>) -> u32 {
    let dim = vec3<i32>(probe_params.grid_dim);
    let s = ((probe_params.cascades[cascade].cell_origin + ci) % dim + dim) % dim;
    return cascade * probe_params.probe_count + u32(s.x + dim.x * (s.y + dim.y * s.z));
}

// How far `probe_update` moved the probe in `slot` off its grid point, kept in the alpha of its
// first three visibility texels. Mirrors lighting.wgsl.
fn probe_offset(slot: u32) -> vec3<f32> {
    let tile = probe_params.visibility_texel_size + 2u;
    let o = vec2<i32>(i32((slot % PROBES_PER_ROW) * tile + 1u), i32((slot / PROBES_PER_ROW) * tile + 1u));
    return vec3f(
        textureLoad(visibility_atlas, o, 0).a,
        textureLoad(visibility_atlas, o + vec2<i32>(1, 0), 0).a,
        textureLoad(visibility_atlas, o + vec2<i32>(2, 0), 0).a,
    );
}

// Irradiance (/ π, as the atlas stores it) the probes of the tracing probe's cascade saw last
// update around the hit, biased toward the probe that traced it as lighting.wgsl biases toward the
// camera (by as much more as the cascade is coarser).
fn probe_irradiance(pos: vec3<f32>, normal: vec3<f32>, to_probe: vec3<f32>) -> vec3<f32> {
    let grid = probe_params.cascades[cascade];
    let scale = grid.probe_spacing / probe_params.cascades[0].probe_spacing;
    let biased_pos = pos + (normal * probe_params.normal_bias + to_probe * probe_params.view_bias) * scale;
    let grid_pos = (biased_pos - grid.grid_origin) / grid.probe_spacing;
    let base_f   = floor(grid_pos);
    let base_i   = vec3<i32>(base_f);
    let frac     = grid_pos - base_f;
    let dim      = vec3<i32>(probe_params.grid_dim);
    let oct_uv   = octahedral_encode(normal);
    // `probe_slot` of the base corner, stepped per neighbour (as in lighting.wgsl).
    let base_s   = ((grid.cell_origin + base_i) % dim + dim) % dim;
    let first    = cascade * probe_params.probe_count;

    var irradiance   = vec3f(0.0);
    var weight_total = 0.0;
    for (var i = 0; i < 8; i++) {
        let offset = vec3<i32>(i & 1, (i >> 1) & 1, (i >> 2) & 1);
        let ci = base_i + offset;
        if any(ci < vec3<i32>(0)) || any(ci >= dim) { continue; }
        var s = base_s + offset;
        s = select(s, vec3<i32>(0), s >= dim);
        let slot = first + u32(s.x + dim.x * (s.y + dim.y * s.z));
        let w3 = select(1.0 - frac, frac, offset == vec3<i32>(1));
        let probe_ws = grid.grid_origin + vec3f(ci) * grid.probe_spacing + probe_offset(slot);
        let from_probe = biased_pos - probe_ws;
        let probe_dist = length(from_probe);
        let vis_uv = octahedral_encode(from_probe / max(probe_dist, 1e-4));
        let vis = textureSampleLevel(visibility_atlas, probe_sampler, atlas_uv(slot, vis_uv, probe_params.visibility_texel_size), 0.0).rg;
        let w = probe_weight(pos, normal, probe_ws, vis, probe_dist) * w3.x * w3.y * w3.z;
        irradiance += textureSampleLevel(irradiance_atlas, probe_sampler, atlas_uv(slot, oct_uv, probe_params.irradiance_texel_size), 0.0).rgb * w;
        weight_total += w;
    }
    return irradiance / max(weight_total, 1e-5);
}

const PROBE_LIGHT_SAMPLES: u32 = 2u;

struct LocalLight {
    // Unshadowed light at the hit (× brdf = the radiance it adds); zero when it can't reach it.
    radiance: vec3<f32>,
    L: vec3<f32>,
    dist: f32,
}

// Local light `j`, counting the point lights, then the spots, then the area lights. A surface that
// `transmits` (diffuse transmission) also takes lights behind it, by |N·L|.
fn local_light(j: u32, pos: vec3<f32>, normal: vec3<f32>, transmits: bool) -> LocalLight {
    var out: LocalLight;
    out.radiance = vec3f(0.0);
    out.L = normal;
    out.dist = 1.0;
    if j < light_counts.num_point {
        let light    = point_lights[j];
        let to_light = view_to_world(light.position_vs) - pos;
        let dist     = length(to_light);
        if dist >= light.cull_range { return out; }
        let L        = to_light / dist;
        let n_dot_l  = facing_cosine(dot(normal, L), transmits);
        if n_dot_l <= 0.0 { return out; }
        out.L = L;
        out.dist = dist;
        out.radiance = light.color * (light.intensity * n_dot_l * range_attenuation(dist, light.radius)
            * range_fade(dist, light.cull_range));
        return out;
    }
    if j < light_counts.num_point + light_counts.num_spot {
        let light    = spot_lights[j - light_counts.num_point];
        let to_light = view_to_world(light.position_vs) - pos;
        let dist     = length(to_light);
        if dist >= light.cull_range { return out; }
        let L        = to_light / dist;
        let dir_ws   = normalize((frame.inv_view * vec4<f32>(light.direction_vs, 0.0)).xyz);
        let t        = clamp((dot(-L, dir_ws) - light.outer_cos) / max(light.inner_cos - light.outer_cos, 1e-4), 0.0, 1.0);
        let n_dot_l  = facing_cosine(dot(normal, L), transmits);
        if t <= 0.0 || n_dot_l <= 0.0 { return out; }
        out.L = L;
        out.dist = dist;
        out.radiance = light.color * (light.intensity * n_dot_l * t * t * range_attenuation(dist, light.radius)
            * range_fade(dist, light.cull_range));
        return out;
    }
    // Representative point, as in lighting.wgsl: the closest point on the rectangle, scaled by its area.
    let light  = area_lights[j - light_counts.num_point - light_counts.num_spot];
    let half_r = length(light.right_vs);
    let half_u = length(light.up_vs);
    if half_r <= 0.0 || half_u <= 0.0 { return out; }
    let center = view_to_world(light.position_vs);
    let r_dir  = (frame.inv_view * vec4<f32>(light.right_vs / half_r, 0.0)).xyz;
    let u_dir  = (frame.inv_view * vec4<f32>(light.up_vs / half_u, 0.0)).xyz;
    let rel     = pos - center;
    let closest = center
        + r_dir * clamp(dot(rel, r_dir), -half_r, half_r)
        + u_dir * clamp(dot(rel, u_dir), -half_u, half_u);
    let to_light = closest - pos;
    let dist     = max(length(to_light), 1e-2);
    if dist >= light.range { return out; }
    let L        = to_light / dist;
    let n_dot_l  = facing_cosine(dot(normal, L), transmits);
    if n_dot_l <= 0.0 { return out; }
    let area   = 4.0 * half_r * half_u;
    let c      = dot(-L, cross(r_dir, u_dir));
    let facing = select(max(c, 0.0), abs(c), (light.flags & 1u) != 0u);
    out.L = L;
    out.dist = dist;
    out.radiance = light.color * (light.intensity * n_dot_l * facing * area / (dist * dist + area)
        * range_fade(dist, light.range));
    return out;
}

fn facing_cosine(n_dot_l: f32, transmits: bool) -> f32 {
    return select(n_dot_l, abs(n_dot_l), transmits);
}

// Radiance leaving the hit toward the probe. The specular part uses the reflectance seen from
// the probe but is spread like diffuse: tracing the real lobe would make glossy floors flicker
// through the probes, and the probes only store irradiance anyway.
fn shade_hit(pos: vec3<f32>, normal: vec3<f32>, to_probe: vec3<f32>, tri: BvhTriangle) -> vec3<f32> {
    let material  = unpack4x8unorm(tri.albedo_metallic);
    let metallic  = material.a;
    let f0        = mix(vec3f(0.04), material.rgb, metallic);
    let roughness = unpack4x8unorm(tri.roughness_coverage).x;
    let specular  = env_brdf_approx(f0, roughness, max(dot(normal, to_probe), 1e-4));
    let albedo    = material.rgb * (1.0 - metallic) * (1.0 - specular) + specular;
    let brdf      = albedo / PI;
    // Diffuse transmission (thin foliage): Lambertian light from behind, grey (`GpuTriangle`).
    let through   = unpack4x8unorm(tri.roughness_coverage).w * (1.0 - metallic);
    let transmits = through > 0.0;
    // Local-light shadow rays also stop `bias` short, so a light touching its fixture or emitter
    // mesh doesn't shadow itself.
    let bias      = SHADOW_BIAS * probe_params.cascades[cascade].probe_spacing;
    let origin    = pos + normal * bias;
    let back      = pos - normal * bias;

    // Meshes lit as area lights (EMISSIVE_AREA_LIGHT) already reach the hit as lights; rays that
    // happen to see the small, bright emitter made the probes flicker.
    var radiance = select(unpack_emissive(tri.emissive), vec3f(0.0), (tri.emissive & EMISSIVE_AREA_LIGHT) != 0u);
    for (var i = 0u; i < light_counts.num_sky; i++) {
        let L = -(frame.inv_view * vec4<f32>(sky_lights[i].direction_vs, 0.0)).xyz;
        if L.y < 0.0 { continue; }
        let n_dot_l = dot(normal, L);
        let behind = n_dot_l < 0.0;
        if facing_cosine(n_dot_l, transmits) <= 0.0 || bvh_trace(select(origin, back, behind), L, SKY_SHADOW_DISTANCE, true).hit { continue; }
        var clouds = 1.0;
        let c = cloud_shadow_coord(cloud_shadow, pos);
        if i == 0u && c.z > 0.0 {
            clouds = mix(1.0, textureSampleLevel(t_cloud_shadow, probe_sampler, c.xy, 0.0).r, c.z);
        }
        radiance += select(brdf, vec3f(through / PI), behind) * sky_lights[i].color * sky_lights[i].intensity * abs(n_dot_l) * clouds;
    }

    let num_local = light_counts.num_point + light_counts.num_spot + light_counts.num_area;
    var total = 0.0;
    var contributing = 0u;
    for (var j = 0u; j < num_local; j++) {
        let w = luminance(local_light(j, pos, normal, transmits).radiance);
        total += w;
        contributing += select(0u, 1u, w > 0.0);
    }
    if contributing <= PROBE_LIGHT_SAMPLES {
        for (var j = 0u; j < num_local; j++) {
            let l = local_light(j, pos, normal, transmits);
            let behind = dot(normal, l.L) < 0.0;
            if luminance(l.radiance) > 0.0 && !bvh_trace(select(origin, back, behind), l.L, l.dist - bias, true).hit {
                radiance += select(brdf, vec3f(through / PI), behind) * l.radiance;
            }
        }
    } else {
        // Systematic sampling over the lights' unshadowed contributions: PROBE_LIGHT_SAMPLES evenly
        // spaced thresholds on their running sum, so a light holding 1/PROBE_LIGHT_SAMPLES of the
        // total is always picked and only the picked ones trace a shadow ray. Each pick is weighted
        // by 1 / its expected pick count; the probes' temporal blend averages the rest.
        let step = total / f32(PROBE_LIGHT_SAMPLES);
        var next = next_random() * step;
        var running = 0.0;
        for (var j = 0u; j < num_local && next < total; j++) {
            let l = local_light(j, pos, normal, transmits);
            let w = luminance(l.radiance);
            if w <= 0.0 { continue; }
            running += w;
            var picks = 0u;
            while next < running && picks < PROBE_LIGHT_SAMPLES {
                picks++;
                next += step;
            }
            let behind = dot(normal, l.L) < 0.0;
            if picks > 0u && !bvh_trace(select(origin, back, behind), l.L, l.dist - bias, true).hit {
                radiance += select(brdf, vec3f(through / PI), behind) * l.radiance * (f32(picks) * step / w);
            }
        }
    }

    // Further bounces: the hit reflects what the probes gathered around it last update, so light
    // keeps spreading into areas no light reaches directly, one bounce per update.
    if probe_params.bounce > 0.0 {
        radiance += albedo * probe_params.bounce * probe_irradiance(pos, normal, to_probe);
        if transmits {
            radiance += through * probe_params.bounce * probe_irradiance(pos, -normal, to_probe);
        }
    }
    return radiance;
}

// Without lightning: probes average over seconds and take turns, so some kept a flash's glow long
// after it while others missed it (lighting.wgsl adds it itself, `flash_light`).
fn sample_sky(ray_dir: vec3<f32>) -> vec3<f32> {
    if light_counts.num_sky == 0u {
        return vec3f(0.0);
    }
    return textureSampleLevel(t_sky, probe_sampler, panorama_uv(ray_dir), 0.0).rgb;
}

// ── Main compute entry ────────────────────────────────────────────────────────

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ray_index   = gid.x;
    let probe_index = slice_probe(gid.y, probe_params.probe_count, probe_params.cascade_count, frame.interval, frame.phase);

    if ray_index   >= probe_params.rays_per_probe { return; }
    if probe_index == NO_PROBE                    { return; }
    cascade = probe_index / probe_params.probe_count;
    let max_ray_distance = probe_params.cascades[cascade].max_ray_distance;

    let out_idx = probe_index * probe_params.rays_per_probe + ray_index;
    rng_state = out_idx * 1973u + frame.frame_index * 9277u + 26699u;
    next_random();
    ray_seed = rng_state;

    if bvh_info.enabled == 0u {
        ray_radiance[out_idx]  = vec4f(0.0, 0.0, 0.0, max_ray_distance);
        ray_direction[out_idx] = vec4f(0.0, 1.0, 0.0, 0.0);
        return;
    }

    let probe_pos = probe_world_position(probe_index);
    let ray_dir   = spherical_fibonacci(ray_index, probe_params.rays_per_probe);
    // Starts a millimetre behind the probe, so a probe lying exactly in a wall still hits it and
    // `probe_update` moves it out.
    let result    = bvh_trace(probe_pos - ray_dir * 1e-3, ray_dir, max_ray_distance, false);

    var radiance: vec3<f32>;
    var hit_dist: f32;

    if result.hit {
        // Negative marks a back face, for probe relocation.
        hit_dist = select(result.dist, -result.dist, result.backface);
        radiance = shade_hit(result.pos, result.normal, -ray_dir, bvh_tris[result.tri]);
    } else {
        hit_dist = max_ray_distance;
        radiance = sample_sky(ray_dir);
    }

    ray_radiance[out_idx]  = vec4f(radiance, hit_dist);
    ray_direction[out_idx] = vec4f(ray_dir, 0.0);
}
