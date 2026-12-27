#import camera
#import lights
#import math
#import sky

// Volumetric clouds (rendering::pass::clouds): a layer CLOUD_BOTTOM to CLOUD_TOP above the ground
// on the sky pass's planet, ray-marched at half width and half height. Each frame marches one
// pixel in every params.march.y-sided block and reprojects the rest from last frame by their cloud
// distance; the result is upsampled for composite, which lays it over the scene. Each march stops at
// the farthest geometry in its half-resolution pixel's 2 × 2 block, and pixels whose block lies
// wholly before the layer skip all of it and store COVERED. `cs_panorama` lays the clouds over the
// sky view in a world-direction panorama, an eighth of its rows a frame, for what reflects the sky;
// `cs_shadow` renders the sun's transmittance through the layer from the cloud base (CloudShadow).

// Mirrors rendering::pass::clouds::CloudParams.
struct CloudParams {
    // xyz: toward the first sky light (world, unit); w: 1 with clouds to draw, 0 without.
    sun: vec4<f32>,
    // rgb: its illuminance at the clouds (lux).
    sun_illuminance: vec4<f32>,
    // xy: how far (m) the wind has carried the clouds, wrapped to WEATHER_SIZE; z: coverage
    // (0 … 1); w: 1 to march every pixel (no history).
    wind: vec4<f32>,
    // x: most steps through the layer; y: side of the blocks one pixel of is marched per frame;
    // z: storms in `volumes`; w: the weather's rain (0 … 1).
    march: vec4<f32>,
    // A lightning flash: centre x, z (world), radius (m), radiance (nits); w 0 for none.
    flash: vec4<f32>,
    // Per storm (rendering::clouds::CloudVolume): centre x, z (world), radius, coverage; then
    // precipitation.
    volumes: array<vec4<f32>, 16>,
}

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(0) @binding(1) var<uniform> cp: ClusterParams;
@group(0) @binding(2) var<uniform> params: CloudParams;
@group(0) @binding(3) var t_shape: texture_3d<f32>;
@group(0) @binding(4) var t_detail: texture_3d<f32>;
@group(0) @binding(5) var t_weather: texture_2d<f32>;
@group(0) @binding(6) var s_repeat: sampler;
@group(0) @binding(7) var t_sky_view: texture_2d<f32>;
@group(0) @binding(8) var s_clamp: sampler;
// Last frame's clouds: rgb exposed radiance, a transmittance; and their distance (km) in r.
@group(0) @binding(9) var t_history: texture_2d<f32>;
@group(0) @binding(13) var t_history_distance: texture_2d<f32>;
@group(0) @binding(10) var out_shape: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(11) var out_detail: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(12) var out_weather: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(14) var out_color: texture_storage_2d<rgba16float, write>;
@group(0) @binding(15) var out_distance: texture_storage_2d<rgba16float, write>;
@group(0) @binding(16) var t_clouds: texture_2d<f32>;
@group(0) @binding(17) var out_full: texture_storage_2d<rgba16float, write>;
// G-buffer depth (reversed-Z, 0 = sky).
@group(0) @binding(18) var t_depth: texture_depth_2d;
// The air before each pixel (rendering::pass::sky): rgb in-scattered radiance, a transmittance.
@group(0) @binding(19) var t_aerial: texture_3d<f32>;
// This frame's cloud distance (km) in r, for the upsample.
@group(0) @binding(20) var t_cloud_distance: texture_2d<f32>;
// The sky with its clouds by world direction (`panorama_uv`), unexposed.
@group(0) @binding(21) var out_panorama: texture_storage_2d<rgba16float, write>;
@group(0) @binding(23) var<uniform> shadow: CloudShadow;
// r: the share of sunlight the layer lets through, from each point of the cloud base.
@group(0) @binding(24) var out_shadow: texture_storage_2d<rgba16float, write>;

// Mirror rendering::atmosphere's BOTTOM_RADIUS, in metres.
const PLANET_RADIUS: f32 = 6360000.0;
const CLOUD_BOTTOM: f32 = 1500.0;
const CLOUD_TOP: f32 = 5000.0;
// Metres the weather map, shape noise and detail noise each tile over; each divides the next.
const WEATHER_SIZE: f32 = 32000.0;
const SHAPE_SIZE: f32 = 8000.0;
const DETAIL_SIZE: f32 = 500.0;
// Extinction (per m) at density 1.
const EXTINCTION: f32 = 0.04;
// Metres of the longest stretch of the layer a ray marches, and where clouds fade out before the
// march's horizon (aerial perspective has made them haze by then).
const MAX_MARCH: f32 = 20000.0;
const FADE_START: f32 = 15000.0;
const FADE_END: f32 = 30000.0;
// Light samples toward the sun: the first spaced by SUN_STEP, growing, then one long one.
const SUN_SAMPLES: u32 = 6u;
const SUN_STEP: f32 = 40.0;
const SUN_LONG: f32 = 3000.0;
// Steps through the layer toward the sun for the shadow map, over at most SHADOW_MARCH m.
const SHADOW_STEPS: u32 = 32u;
const SHADOW_MARCH: f32 = 10000.0;
// Sky light scattered in, as a share of the sky's radiance (the rest is shadowed by cloud above).
const AMBIENT: f32 = 0.6;
// Under cover, the share of the sky's light that comes down through thin cloud, and the optical depth
// above that halves it (two-stream: 1 / (1 + depth / this)): thick parts of the deck are dark bellies
// and thin ones bright breaks. Heights (m) the cloud above is sampled at, and the stretch each stands for.
const OVERCAST_BASE: f32 = 1.0;
const OVERCAST_DEPTH: f32 = 20.0;
// Distance (m) of the sky behind everything.
const SKY_LIMIT: f32 = 1e30;
// Coverage from which the deck goes on past FADE_END to the horizon, fully closed at 1.
const CLOSED: f32 = 0.7;
// How far (share of the layer) the undersides of raining clouds hang down in lumps.
const RAIN_LUMPS: f32 = 0.25;
const ABOVE: array<vec2<f32>, 3> = array(vec2f(150.0, 350.0), vec2f(600.0, 700.0), vec2f(1600.0, 1500.0));
// Stored where geometry hides every full-resolution pixel: never reprojected or upsampled.
const COVERED: vec4<f32> = vec4f(0.0, 0.0, 0.0, -1.0);

// ── Noise (built once) ──────────────────────────────────────────────────────

fn hash3(p: vec3<u32>) -> vec3<f32> {
    // pcg3d (Jarzynski & Olano 2020).
    var v = p * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> vec3<u32>(16u);
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return vec3<f32>(v) / 4294967295.0;
}

fn wrap(c: vec3<f32>, period: f32) -> vec3<u32> {
    return vec3<u32>((c % period + period) % period);
}

// 1 at a feature point, falling to 0 a cell away; tiles every `period` cells.
fn worley(p: vec3<f32>, period: f32) -> f32 {
    let cell = floor(p);
    let f = p - cell;
    var nearest = 1.0;
    for (var i = 0; i < 27; i++) {
        let o = vec3<f32>(f32(i % 3 - 1), f32(i / 3 % 3 - 1), f32(i / 9 - 1));
        let d = o + hash3(wrap(cell + o, period)) - f;
        nearest = min(nearest, dot(d, d));
    }
    return 1.0 - sqrt(nearest);
}

fn worley_fbm(p: vec3<f32>, period: f32) -> f32 {
    return worley(p, period) * 0.625 + worley(p * 2.0, period * 2.0) * 0.25 + worley(p * 4.0, period * 4.0) * 0.125;
}

// Gradient noise in [-1, 1], tiling every `period` cells.
fn perlin(p: vec3<f32>, period: f32) -> f32 {
    let cell = floor(p);
    let f = p - cell;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    var corners: array<f32, 8>;
    for (var i = 0; i < 8; i++) {
        let o = vec3<f32>(f32(i & 1), f32((i >> 1) & 1), f32(i >> 2));
        let g = normalize(hash3(wrap(cell + o, period)) * 2.0 - 1.0);
        corners[i] = dot(g, f - o);
    }
    let x0 = mix(mix(corners[0], corners[1], u.x), mix(corners[2], corners[3], u.x), u.y);
    let x1 = mix(mix(corners[4], corners[5], u.x), mix(corners[6], corners[7], u.x), u.y);
    return mix(x0, x1, u.z);
}

fn perlin_fbm(p: vec3<f32>, period: f32, octaves: u32) -> f32 {
    var sum = 0.0;
    var amplitude = 0.5;
    var frequency = 1.0;
    for (var i = 0u; i < octaves; i++) {
        sum += perlin(p * frequency, period * frequency) * amplitude;
        amplitude *= 0.5;
        frequency *= 2.0;
    }
    return sum;
}

fn remap(v: f32, lo: f32, hi: f32, new_lo: f32, new_hi: f32) -> f32 {
    return new_lo + (v - lo) / (hi - lo) * (new_hi - new_lo);
}

// r: Perlin-Worley (billowy base shape); gba: Worley fBm at rising frequencies (erodes it).
@compute @workgroup_size(4, 4, 4)
fn cs_shape_noise(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out_shape);
    if any(id >= size) { return; }
    let p = (vec3<f32>(id) + 0.5) / vec3<f32>(size);
    let perlin = saturate(perlin_fbm(p * 4.0, 4.0, 5u) * 0.5 + 0.5);
    let worley4 = worley_fbm(p * 4.0, 4.0);
    let perlin_worley = saturate(remap(perlin, 0.0, 1.0, worley4, 1.0));
    textureStore(out_shape, id, vec4f(perlin_worley, worley4, worley_fbm(p * 8.0, 8.0), worley_fbm(p * 16.0, 16.0)));
}

// rgb: Worley fBm at rising frequencies, for the edges' fine detail.
@compute @workgroup_size(4, 4, 4)
fn cs_detail_noise(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out_detail);
    if any(id >= size) { return; }
    let p = (vec3<f32>(id) + 0.5) / vec3<f32>(size);
    textureStore(out_detail, id, vec4f(worley_fbm(p * 2.0, 2.0), worley_fbm(p * 4.0, 4.0), worley_fbm(p * 8.0, 8.0), 1.0));
}

// r: coverage, g: precipitation, b: cloud type (0 stratus … 1 cumulonimbus), over WEATHER_SIZE.
@compute @workgroup_size(8, 8)
fn cs_weather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.xy;
    let size = textureDimensions(out_weather);
    if any(id >= size) { return; }
    let p = vec3f((vec2<f32>(id) + 0.5) / vec2<f32>(size), 0.5);
    let coverage = saturate(remap(perlin_fbm(p * 8.0, 8.0, 4u) * 0.5 + 0.5, 0.0, 1.0, worley_fbm(p * 8.0, 8.0) * 0.5, 1.0));
    let precipitation = saturate(perlin_fbm(p * 4.0 + 17.0, 4.0, 3u) + 0.3);
    let kind = saturate(perlin_fbm(p * 2.0 + 41.0, 2.0, 2u) + 0.5);
    textureStore(out_weather, id, vec4f(coverage, precipitation, kind, 1.0));
}

// ── March ───────────────────────────────────────────────────────────────────

// Density (0 = clear) at `pos` (world metres, absolute), `height` 0 … 1 through the layer; `cheap`
// skips the detail erosion.
fn density(pos: vec3<f32>, height: f32, cheap: bool) -> f32 {
    let drift = vec3f(params.wind.x, 0.0, params.wind.y);
    var weather = textureSampleLevel(t_weather, s_repeat, (pos.xz + params.wind.xy) / WEATHER_SIZE, 0.0);
    // Storms raise the coverage and grow wet, tall cumulonimbus.
    var sky_coverage = params.wind.z;
    // The weather picks the cloud types: a covered dry sky flattens into stratus, rain darkens the
    // bases (precipitation) and a downpour grows cumulonimbus.
    let rain = params.march.w;
    var wetness = rain;
    let kind = mix(weather.b, 0.0, 0.7 * sky_coverage * (1.0 - rain));
    weather = vec4f(weather.r, max(weather.g, rain), max(kind, rain * rain), weather.a);
    for (var i = 0u; i < u32(params.march.z); i++) {
        let v = params.volumes[2u * i];
        // Full over the inner half, then a ragged edge where the weather map's own coverage holds out.
        let f = smoothstep(0.0, 1.0, (1.0 - distance(pos.xz, v.xy) / v.z) * 2.0 - 0.6 + weather.r * 0.6);
        let wet = f * params.volumes[2u * i + 1u].x;
        wetness = max(wetness, wet);
        sky_coverage = max(sky_coverage, f * v.w);
        weather = vec4f(weather.r, max(weather.gb, vec2f(wet)), weather.a);
    }
    let coverage = saturate(remap(weather.r, 1.0 - sky_coverage, 1.0, 0.0, 1.0));
    if coverage <= 0.0 { return 0.0; }
    // Stratus stays low and flat, cumulonimbus fills the layer; bases round off.
    let top = mix(0.25, 1.0, weather.b);
    let shape = textureSampleLevel(t_shape, s_repeat, (pos + drift) / SHAPE_SIZE, 0.0);
    let fbm = shape.g * 0.625 + shape.b * 0.25 + shape.a * 0.125;
    let bottom = RAIN_LUMPS * wetness * (1.0 - fbm);
    let profile = smoothstep(bottom, bottom + 0.08, height) * (1.0 - smoothstep(top * 0.6, top, height));
    let base = saturate(remap(shape.r, fbm - 1.0, 1.0, 0.0, 1.0)) * profile;
    var cloud = saturate(remap(base, 1.0 - coverage, 1.0, 0.0, 1.0)) * coverage;
    if cloud <= 0.0 || cheap { return cloud * mix(1.0, 1.6, weather.g); }
    let detail = textureSampleLevel(t_detail, s_repeat, (pos + drift * 1.5) / DETAIL_SIZE, 0.0);
    let detail_fbm = detail.r * 0.625 + detail.g * 0.25 + detail.b * 0.125;
    // Wispy at the base, billowy above.
    let erosion = mix(detail_fbm, 1.0 - detail_fbm, saturate(height * 4.0));
    cloud = saturate(remap(cloud, erosion * 0.35, 1.0, 0.0, 1.0));
    return cloud * mix(1.0, 1.6, weather.g);
}

// Share of the sky's light left at `pos` after the cloud above it (`OVERCAST_BASE`).
fn overcast_light(pos: vec3<f32>, height: f32) -> f32 {
    var depth = 0.0;
    for (var i = 0; i < 3; i++) {
        let up = ABOVE[i];
        let h = height + up.x / (CLOUD_TOP - CLOUD_BOTTOM);
        if h >= 1.0 { break; }
        depth += density(pos + vec3f(0.0, up.x, 0.0), h, true) * up.y;
    }
    return OVERCAST_BASE / (1.0 + depth * EXTINCTION / OVERCAST_DEPTH);
}

fn henyey_greenstein(c: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(1.0 + g2 - 2.0 * g * c, 1.5));
}

// A bright forward lobe for the silver lining and a weak backward one.
fn phase(c: f32, scale: f32) -> f32 {
    return mix(henyey_greenstein(c, 0.8 * scale), henyey_greenstein(c, -0.3 * scale), 0.3);
}

// Sun light reaching `pos` per lux, scattered toward the camera (`phases`: `phase` of the view ray's
// angle to the sun at each octave's scale), multiple scattering as three octaves of weaker extinction and flatter phase
// (Wrenninge 2013), with a powder term darkening the sunlit edges of thick cloud.
fn sun_scattering(pos: vec3<f32>, planet_pos: vec3<f32>, phases: vec3<f32>, local_density: f32) -> f32 {
    let sun = params.sun.xyz;
    var depth = 0.0;
    var t = 0.0;
    for (var i = 0u; i < SUN_SAMPLES; i++) {
        let step = SUN_STEP * f32(1u << i);
        let s = t + 0.5 * step;
        let h = (length(planet_pos + sun * s) - PLANET_RADIUS - CLOUD_BOTTOM) / (CLOUD_TOP - CLOUD_BOTTOM);
        if h > 1.0 { break; }
        depth += density(pos + sun * s, h, i > 2u) * step;
        t += step;
    }
    let h_long = (length(planet_pos + sun * SUN_LONG) - PLANET_RADIUS - CLOUD_BOTTOM) / (CLOUD_TOP - CLOUD_BOTTOM);
    if h_long <= 1.0 {
        depth += density(pos + sun * SUN_LONG, h_long, true) * SUN_LONG * 0.5;
    }
    depth *= EXTINCTION;
    var light = 0.0;
    var scale = 1.0;
    for (var o = 0; o < 3; o++) {
        light += scale * phases[o] * exp(-depth * scale);
        scale *= 0.5;
    }
    let powder = 1.0 - exp(-local_density * EXTINCTION * 200.0);
    return light * mix(1.0, powder, 0.5);
}

// Distances along `dir` from `p` to the sphere of `radius` round the origin (near, far); far < 0
// for none ahead.
fn ray_sphere(p: vec3<f32>, dir: vec3<f32>, radius: f32) -> vec2<f32> {
    let b = dot(p, dir);
    let disc = b * b - dot(p, p) + radius * radius;
    if disc < 0.0 { return vec2f(-1.0); }
    let s = sqrt(disc);
    return vec2f(-b - s, -b + s);
}

// Where the ray from `origin` (planet-centred) along `dir` is inside the layer: (enter, leave),
// or leave <= enter for never.
fn layer_span(origin: vec3<f32>, dir: vec3<f32>) -> vec2<f32> {
    let r = length(origin);
    let inner = ray_sphere(origin, dir, PLANET_RADIUS + CLOUD_BOTTOM);
    let outer = ray_sphere(origin, dir, PLANET_RADIUS + CLOUD_TOP);
    let ground = ray_sphere(origin, dir, PLANET_RADIUS);
    if r < PLANET_RADIUS + CLOUD_BOTTOM {
        if ground.x > 0.0 { return vec2f(0.0); }
        return vec2f(inner.y, outer.y);
    }
    let leave = select(outer.y, inner.x, inner.x > 0.0);
    if r > PLANET_RADIUS + CLOUD_TOP {
        if outer.x < 0.0 { return vec2f(0.0); }
        return vec2f(outer.x, leave);
    }
    return vec2f(0.0, leave);
}

struct Clouds {
    // Radiance (unexposed) and transmittance.
    color: vec4<f32>,
    // Transmittance-weighted distance (m) to the cloud.
    distance: f32,
    // Lightning's share of the radiance, times FLASH_COLOR.
    flash: f32,
}

// A closed deck where the march gives up, a plain grey (premultiplied, a: its cover); broken clouds
// fade out there.
fn far_deck(horizon: vec3<f32>) -> vec4<f32> {
    let closed = smoothstep(CLOSED, 1.0, params.wind.z);
    return vec4f(vec3f(dot(horizon, vec3f(0.2126, 0.7152, 0.0722)) * AMBIENT * mix(0.5, 0.2, params.march.w)), 1.0) * closed;
}

// The clouds along `dir` up to `limit` m.
fn march(dir: vec3<f32>, limit: f32, jitter: f32) -> Clouds {
    var out = Clouds(vec4f(0.0, 0.0, 0.0, 1.0), FADE_END, 0.0);
    if params.sun.w <= 0.0 { return out; }
    let eye = camera.inv_view[3].xyz + camera.origin.xyz;
    let origin = vec3f(0.0, PLANET_RADIUS + eye.y, 0.0);
    let span = layer_span(origin, dir);
    let sinks = span.y <= span.x && dir.y < 0.0 && limit >= SKY_LIMIT;
    if (span.y <= span.x && !sinks) || span.x >= limit { return out; }
    let start = span.x;
    let zenith = textureSampleLevel(t_sky_view, s_clamp, vec2f(0.5, 1.0), 0.0).rgb;
    let horizon = textureSampleLevel(t_sky_view, s_clamp, vec2f(0.5, 0.0), 0.0).rgb;
    // Under the horizon only until the background turns to the panorama, whose `with_ground` holds it.
    let far = far_deck(horizon) * (1.0 - smoothstep(0.05, 0.1, -dir.y));
    if sinks || start > FADE_END {
        out.color = vec4f(far.rgb, 1.0 - far.a);
        return out;
    }
    let end = min(min(span.y, start + MAX_MARCH), limit);
    let steps = u32(params.march.x);
    let dt = (end - start) / f32(steps);
    let c = dot(dir, params.sun.xyz);
    let phases = vec3f(phase(c, 1.0), phase(c, 0.5), phase(c, 0.25));
    let sun = params.sun_illuminance.rgb;

    var radiance = vec3f(0.0);
    var flash = 0.0;
    var transmittance = 1.0;
    var weighted = 0.0;
    var weight = 0.0;
    var inside = 0u;
    var overhead = 0.0;
    for (var i = 0u; i < steps; i++) {
        let t = start + (f32(i) + jitter) * dt;
        let planet_pos = origin + dir * t;
        let h = (length(planet_pos) - PLANET_RADIUS - CLOUD_BOTTOM) / (CLOUD_TOP - CLOUD_BOTTOM);
        let pos = eye + dir * t;
        let d = density(pos, h, false);
        if d <= 0.0 { continue; }
        let extinction = d * EXTINCTION;
        let step_transmittance = exp(-extinction * dt);
        // Low in a covered sky the light comes from the cloud overhead, not the blue sky: grey and
        // dimmer, the more so the fuller the cover.
        let sky = mix(horizon, zenith, saturate(h));
        let covered = params.wind.z * (1.0 - saturate(h));
        // It changes slowly along the ray: every fourth step in cloud will do.
        if inside % 4u == 0u { overhead = overcast_light(pos, h); }
        inside++;
        let grey = vec3f(dot(sky, vec3f(0.2126, 0.7152, 0.0722)) * overhead);
        var ambient = mix(sky, grey, covered) * AMBIENT;
        var glow = 0.0;
        if params.flash.w > 0.0 {
            // Lightning lights the cloud from inside, fading over its radius.
            let r = distance(pos.xz, params.flash.xy) / params.flash.z;
            glow = params.flash.w * exp(-r * r);
            ambient += FLASH_COLOR * glow;
        }
        let source = sun * sun_scattering(pos, planet_pos, phases, d) + ambient;
        // Scattering = extinction (albedo 1): the step's in-scattering, integrated exactly.
        let absorbed = transmittance * (1.0 - step_transmittance);
        radiance += source * absorbed;
        flash += glow * absorbed;
        weighted += t * absorbed;
        weight += absorbed;
        transmittance *= step_transmittance;
        if transmittance < 0.01 { break; }
    }
    let fade = 1.0 - smoothstep(FADE_START, FADE_END, start);
    out.color = mix(vec4f(far.rgb, 1.0 - far.a), vec4f(radiance, transmittance), fade);
    out.distance = select(FADE_END, weighted / weight, weight > 0.0);
    out.flash = flash * fade;
    return out;
}

// The world direction (unit) through `uv` on screen.
fn view_dir(uv: vec2<f32>) -> vec3<f32> {
    let far = camera.inv_view_proj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1e-7, 1.0);
    return normalize(far.xyz / far.w - camera.inv_view[3].xyz);
}

// Distance (m) from the camera to the surface at reversed-Z `depth` through `uv`; the sky's is
// unbounded.
fn surface_distance(uv: vec2<f32>, depth: f32) -> f32 {
    if depth <= 0.0 { return SKY_LIMIT; }
    let p = camera.inv_view_proj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    return length(p.xyz / p.w - camera.inv_view[3].xyz);
}

// Distance (m) to the farthest surface in half-resolution pixel `id`'s 2 × 2 block at `uv`.
fn block_limit(id: vec2<u32>, uv: vec2<f32>) -> f32 {
    let last = textureDimensions(t_depth) - 1u;
    var farthest = 1.0;
    for (var i = 0u; i < 4u; i++) {
        farthest = min(farthest, textureLoad(t_depth, min(id * 2u + vec2u(i & 1u, i >> 1u), last), 0));
    }
    return surface_distance(uv, farthest);
}

// Whether the cloud layer begins past `limit` m along `dir`.
fn before_layer(dir: vec3<f32>, limit: f32) -> bool {
    let eye_y = camera.inv_view[3].y + camera.origin.y;
    let span = layer_span(vec3f(0.0, PLANET_RADIUS + eye_y, 0.0), dir);
    return select(span.x >= limit, limit < SKY_LIMIT, span.y <= span.x);
}

@compute @workgroup_size(8, 8)
fn cs_march(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out_color);
    if any(id.xy >= size) { return; }
    let dims = vec2<f32>(size);
    let uv = (vec2<f32>(id.xy) + 0.5) / dims;
    let dir = view_dir(uv);
    let limit = block_limit(id.xy, uv);
    if params.sun.w <= 0.0 || before_layer(dir, limit) {
        textureStore(out_color, id.xy, COVERED);
        textureStore(out_distance, id.xy, vec4f(0.0));
        return;
    }
    let frame = u32(camera.depth_params.z);
    let checker = u32(params.march.y);
    let turn = frame % (checker * checker);
    let marched = (id.x % checker) + (id.y % checker) * checker == turn;

    if !marched && params.wind.w <= 0.0 {
        // Last frame's clouds where this pixel's lay, at their distance.
        let distance = textureLoad(t_history_distance, id.xy, 0).r * 1000.0;
        let point = camera.inv_view[3].xyz + dir * distance;
        let prev = camera.prev_view_proj * vec4f(point, 1.0);
        if prev.w > 0.0 {
            let prev_uv = vec2f(prev.x / prev.w * 0.5 + 0.5, 0.5 - prev.y / prev.w * 0.5);
            // Sky uncovered since last frame has no history: march it.
            let uncovered = any(textureGather(3, t_history, s_clamp, prev_uv) < vec4f(0.0));
            if all(prev_uv >= vec2f(0.0)) && all(prev_uv <= vec2f(1.0)) && !uncovered {
                textureStore(out_color, id.xy, textureSampleLevel(t_history, s_clamp, prev_uv, 0.0));
                textureStore(out_distance, id.xy, textureSampleLevel(t_history_distance, s_clamp, prev_uv, 0.0));
                return;
            }
        }
    }
    let jitter = interleaved_gradient_noise(vec2<f32>(id.xy) + f32(frame % 64u) * 5.588238);
    let clouds = march(dir, limit, jitter);
    // The air between the camera and the cloud dims it and scatters in where it covers the sky
    // behind, whose own radiance already holds that air.
    let air = textureSampleLevel(t_aerial, s_clamp, aerial_coord(uv, clouds.distance).xyz, 0.0);
    let radiance = clouds.color.rgb * air.a + air.rgb * (1.0 - clouds.color.a);
    textureStore(out_color, id.xy, vec4f(radiance * cp.exposure, clouds.color.a));
    textureStore(out_distance, id.xy, vec4f(clouds.distance * 0.001, 0.0, 0.0, 1.0));
}

// Reflectance of the bare ground that stands in for a scene's missing land, and the share of the
// sun's light it gets under full cloud.
const GROUND_ALBEDO: vec3<f32> = vec3f(0.2, 0.193, 0.18);
const OVERCAST_SUN: f32 = 0.2;

// `sky` below the horizon: the horizon's haze only just under it, then ground lit by the sun and
// the zenith. The haze alone, all the way down, wraps a scene without land in a bright fog that
// also lights it from below.
fn with_ground(sky: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    let share = smoothstep(0.02, 0.35, -dir.y);
    if share <= 0.0 { return sky; }
    let zenith = textureSampleLevel(t_sky_view, s_clamp, sky_view_uv(vec3f(0.0, 1.0, 0.0), params.sun.xyz), 0.0).rgb;
    let sun = shadow.light.rgb * max(shadow.sun.y, 0.0) * mix(1.0, OVERCAST_SUN, params.wind.z);
    let deck = far_deck(textureSampleLevel(t_sky_view, s_clamp, vec2f(0.5, 0.0), 0.0).rgb);
    return mix(sky * (1.0 - deck.a) + deck.rgb, GROUND_ALBEDO * (sun / PI + zenith), share);
}

// Rows of the sky panorama: an eighth of them a frame, cycling, or all of them after a resize.
// shortcut: no aerial perspective (its volume follows the screen), so reflected far clouds are
// greyer than on screen; march the air here too if that shows.
@compute @workgroup_size(8, 8)
fn cs_panorama(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(out_panorama);
    let rows = size.y / 8u;
    let id = vec2u(gid.x, gid.y + select((u32(camera.depth_params.z) % 8u) * rows, 0u, params.wind.w > 0.0));
    if any(id >= size) { return; }
    let dir = panorama_dir((vec2<f32>(id) + 0.5) / vec2<f32>(size));
    let sky = textureSampleLevel(t_sky_view, s_clamp, sky_view_uv(dir, params.sun.xyz), 0.0).rgb;
    let clouds = march(dir, SKY_LIMIT, interleaved_gradient_noise(vec2<f32>(id)));
    textureStore(out_panorama, id, vec4f(with_ground(sky, dir) * clouds.color.a + clouds.color.rgb - FLASH_COLOR * clouds.flash, clouds.flash));
}

// The cloud shadow map: from each texel's point on the cloud base (flat over the map's 16 km),
// the sunlight left after crossing the layer, without detail erosion (finer than a texel).
@compute @workgroup_size(8, 8)
fn cs_shadow(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(out_shadow);
    if any(gid.xy >= size) { return; }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(size);
    let q = shadow.center.xy + camera.origin.xz + (uv * 2.0 - 1.0) * shadow.center.z;
    let sun = shadow.sun.xyz;
    let dt = min((CLOUD_TOP - CLOUD_BOTTOM) / sun.y, SHADOW_MARCH) / f32(SHADOW_STEPS);
    var depth = 0.0;
    for (var i = 0u; i < SHADOW_STEPS; i++) {
        let p = vec3f(q.x, CLOUD_BOTTOM, q.y) + sun * ((f32(i) + 0.5) * dt);
        depth += density(p, (p.y - CLOUD_BOTTOM) / (CLOUD_TOP - CLOUD_BOTTOM), true) * dt;
    }
    textureStore(out_shadow, gid.xy, vec4f(exp(-depth * EXTINCTION), 0.0, 0.0, 1.0));
}

// The clouds at full resolution, for composite: bilinear over the half-resolution pixels that
// aren't COVERED and whose cloud lies before this pixel's surface, so neither the clear they hold
// thins clouds along silhouettes nor clouds behind a surface spill over it.
@compute @workgroup_size(8, 8)
fn cs_upsample(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out_full);
    if any(id.xy >= size) { return; }
    let half_size = textureDimensions(t_clouds);
    let f = (vec2<f32>(id.xy) + 0.5) * vec2<f32>(half_size) / vec2<f32>(size) - 0.5;
    let base = vec2<i32>(floor(f));
    let w = fract(f);
    let surface = surface_distance((vec2<f32>(id.xy) + 0.5) / vec2<f32>(size), textureLoad(t_depth, id.xy, 0)) * 0.001;
    var sum = vec4f(0.0);
    var total = 0.0;
    for (var i = 0; i < 4; i++) {
        let o = vec2<i32>(i & 1, i >> 1);
        let p = clamp(base + o, vec2<i32>(0), vec2<i32>(half_size) - 1);
        let c = textureLoad(t_clouds, p, 0);
        let bw = mix(1.0 - w, w, vec2<f32>(o));
        let weight = select(0.0, bw.x * bw.y, c.a >= 0.0 && textureLoad(t_cloud_distance, p, 0).r < surface);
        sum += c * weight;
        total += weight;
    }
    textureStore(out_full, id.xy, select(vec4f(0.0, 0.0, 0.0, 1.0), sum / total, total > 0.0));
}
