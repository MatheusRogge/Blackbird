// The sea (rendering::ocean): shared by its simulation (ocean_sim.wgsl) and its drawing
// (lighting.wgsl's vs_water / fs_water).

const MAX_CALM_AREAS: u32 = 8u;
// Mirrors rendering::ocean::TILE_QUADS and TILE_RANGE.
const OCEAN_TILE_QUADS: u32 = 32u;
const OCEAN_TILE_RANGE: f32 = 4.0;
// Between these shares of its range a tile's vertices slide onto the next level's: after the last
// point where a finer tile can meet it, (range / 2 + √2) sides, and done before a coarser one does.
const OCEAN_MORPH_START: f32 = 0.86;
const OCEAN_MORPH_LENGTH: f32 = 0.13;
// Metres of the Earth's radius, as rendering::ocean::EARTH_RADIUS: the sea sinks away with it, or
// from a height it would reach past the sky's own horizon.
const OCEAN_EARTH_RADIUS: f32 = 6.36e6;
// Mirror rendering::ocean::FOAM_CELL and FOAM_PERIOD: metres of a cell of the foam's pattern along
// and across the wind, and cells after which it repeats.
const OCEAN_FOAM_CELL: vec2<f32> = vec2f(1.0, 0.5);
const OCEAN_FOAM_PERIOD: i32 = 32;
// Mirrors rendering::ocean::SHORE_DEPTH: metres of water at the shore map's 1, its square root.
const OCEAN_SHORE_DEPTH: f32 = 25.0;

// Share of the terrain's size over which the open sea's swell gives way to surf.wgsl's.
const OCEAN_SURF_EDGE: f32 = 0.045;

// Mirrors rendering::pass::ocean_sim::OceanParams.
struct OceanParams {
    // Metres each cascade's patch spans.
    lengths:    vec4<f32>,
    // The wavenumbers (rad/m) each cascade holds: from band_low up to band_high.
    band_low:   vec4<f32>,
    band_high:  vec4<f32>,
    // xy: where each patch starts under the render origin, in patches.
    origin_uv:  array<vec4<f32>, 4>,
    // xy: toward which the wind blows (world x, z); z: the peak's angular frequency; w: Phillips' constant.
    wind:       vec4<f32>,
    swell:      f32,
    choppiness: f32,
    sea_level:  f32,
    // Mean squared slope of the ripples too fine for the cascades.
    unresolved: f32,
    // World seconds, wrapping hourly as CameraUniform::time does.
    time:       f32,
    size:       u32,
    cascades:   u32,
    calm_count: u32,
    // xy: where the foam's pattern starts under the render origin, in its cells along and across the
    // wind; z: the share of the foam a frame leaves; w: how far squeezed the surface
    // starts to foam.
    foam:       vec4<f32>,
    // From origin-relative x, z to the shore map's uv: scale, then offset; no scale without a terrain.
    shore:      vec4<f32>,
    // Per cascade: the share of its waves each metre of water carries.
    carried:    vec4<f32>,
    // Per metre of water: xyz: the share of the light it absorbs, w: scatters.
    extinction: vec4<f32>,
    // The swell from afar: xy: toward which it runs (world x, z), z: its height (m), w: its angular
    // frequency.
    far:        vec4<f32>,
    // The waves off a terrain's shores (surf.wgsl): xy: as `far`, z: their height, 0 without any,
    // w: seconds between them.
    surf:       vec4<f32>,
    // x: `time` a frame ago.
    before:     vec4<f32>,
    // xy: centre (origin-relative x, z), z: radius, w: share of the waves left.
    calm:       array<vec4<f32>, MAX_CALM_AREAS>,
}

// 0 at the terrain's edge, 1 from `width` of its size inside it, for a shore map's `uv`.
fn ocean_inland(uv: vec2<f32>, width: f32) -> f32 {
    let inside = smoothstep(vec2f(0.0), vec2f(width), min(uv, 1.0 - uv));
    return inside.x * inside.y;
}

// The share of the waves that calm areas leave at `x` (origin-relative x, z).
fn ocean_calm(ocean: OceanParams, x: vec2<f32>) -> f32 {
    var share = 1.0;
    for (var i = 0u; i < ocean.calm_count; i++) {
        let area = ocean.calm[i];
        share = min(share, mix(area.w, 1.0, smoothstep(0.67, 1.0, distance(x, area.xy) / area.z)));
    }
    return share;
}

// The share of the open sea's waves at `x` (origin-relative x, z), per cascade: fewer in calm areas,
// and none higher than the water under them carries, so that they end where `shore`'s land starts.
fn ocean_shelter(ocean: OceanParams, shore: texture_2d<f32>, s: sampler, x: vec2<f32>) -> vec4<f32> {
    let share = ocean_calm(ocean, x);
    let uv = x * ocean.shore.xy + ocean.shore.zw;
    if all(ocean.shore.xy == vec2f(0.0)) || any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0)) {
        return vec4f(share);
    }
    let root = textureSampleLevel(shore, s, uv, 0.0).x;
    // The terrain's last stretch gives way to the open sea around it.
    var carried = saturate(root * root * OCEAN_SHORE_DEPTH * ocean.carried);
    // The longest waves are surf_shape's here.
    if ocean.surf.z > 0.0 { carried.x *= 1.0 - 0.85 * ocean_inland(uv, OCEAN_SURF_EDGE); }
    return share * mix(vec4f(1.0), carried, ocean_inland(uv, 0.03));
}
