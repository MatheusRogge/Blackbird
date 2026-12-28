// Scalar padding: a trailing vec3 would be 16-aligned and break the 48-byte Rust layout.
struct GpuPointLight {
    position_vs:   vec3<f32>,
    radius:        f32,
    color:         vec3<f32>,
    intensity:     f32,
    source_radius: f32,
    shadow_slot:   u32,
    cull_range:    f32,
    _pad:          f32,
}

// Scalar padding: a trailing vec3 would be 16-aligned and break the 64-byte Rust layout.
struct GpuSpotLight {
    position_vs:  vec3<f32>,
    radius:       f32,
    direction_vs: vec3<f32>,
    inner_cos:    f32,
    color:        vec3<f32>,
    outer_cos:    f32,
    intensity:     f32,
    source_radius: f32,
    shadow_slot:   u32,
    cull_range:    f32,
}

const AREA_TWO_SIDED: u32 = 1u;
// An emissive mesh's light, shaded only within its range.
const AREA_EMISSIVE: u32 = 2u;

// right_vs / up_vs are half-extent vectors of the rectangle. One-sided lights emit toward right × up.
struct GpuAreaLight {
    position_vs: vec3<f32>,
    intensity: f32,
    right_vs: vec3<f32>,
    // AREA_TWO_SIDED | AREA_EMISSIVE.
    flags: u32,
    up_vs: vec3<f32>,
    // Index into `shadowed`, or SHADOW_SLOT_NONE.
    shadow_slot: u32,
    color: vec3<f32>,
    // Ignored beyond this distance from the rectangle (rendering::light::GpuAreaLight::range).
    range: f32,
}

struct GpuSkyLight {
    direction_vs: vec3<f32>,
    intensity: f32,
    color: vec3<f32>,
    _pad: f32,
}

struct LightCounts {
    num_point: u32,
    num_spot: u32,
    num_area: u32,
    num_sky: u32,
}

struct ClusterParams {
    tile_w: f32,
    tile_h: f32,
    z_near: f32,
    z_far: f32,
    log_ratio_recip: f32,
    num_point_lights: u32,
    inv_proj_00: f32,
    inv_proj_11: f32,
    screen_w: f32,
    screen_h: f32,
    debug_mode: u32,
    num_sky_lights: u32,
    inv_view: mat4x4<f32>,
    // Pre-exposure: scales the physical radiance written to `lit`.
    exposure: f32,
}

const CLUSTER_X: u32 = 16u;
const CLUSTER_Y: u32 = 9u;
const CLUSTER_Z: u32 = 24u;
const MAX_LIGHTS_PER_CLUSTER: u32 = 128u;

// KHR_lights_punctual recommended falloff: inverse-square, smoothly windowed to zero at `range`.
fn range_attenuation(dist: f32, range: f32) -> f32 {
    let r = dist / range;
    let window = clamp(1.0 - r * r * r * r, 0.0, 1.0);
    return window * window / max(dist * dist, 1e-4);
}

// The sky light's shadow cascades (rendering::pass::shadow), from view space.
struct ShadowParams {
    // By `cascade_splits`, then the horizon cascade (all 0 in a scene within the shadow distance).
    view_to_shadow: array<mat4x4<f32>, 5>,
    cascade_splits: vec4<f32>,
    inv_shadow_map_size: f32,
}

// A texel of a sun cascade's map in metres (x), and the depth in the map of going that far toward
// the sun (y): the shadow bias, so it follows the map's resolution and not how much depth it spans.
fn cascade_texel(view_to_shadow: mat4x4<f32>, inv_size: f32) -> vec2<f32> {
    let rows = transpose(view_to_shadow);
    let texel = 2.0 * inv_size / length(rows[0].xyz);
    return vec2f(texel, texel * length(rows[2].xyz));
}
