#import camera
#import lights
#import math
#import sky
#import sun_shadow

// Hillaire 2020, "A Scalable and Production Ready Sky and Atmosphere Rendering Technique":
// transmittance and multiple-scattering tables built once, then each frame the sky's radiance by
// direction and the air before each pixel (rendering::pass::sky). Lengths in km, the planet's
// centre at the origin and the ground at world y = 0 under the camera.

// Mirror rendering::atmosphere.
const BOTTOM_RADIUS: f32 = 6360.0;
const TOP_RADIUS: f32 = 6460.0;
const RAYLEIGH_SCATTERING: vec3<f32> = vec3f(5.802e-3, 13.558e-3, 33.1e-3);
const RAYLEIGH_HEIGHT: f32 = 8.0;
const MIE_SCATTERING: f32 = 3.996e-3;
const MIE_EXTINCTION: f32 = 4.40e-3;
const MIE_HEIGHT: f32 = 1.2;
const MIE_G: f32 = 0.8;
// Extinction of aerosols beyond clean air's, relative to green: finer than the base haze, they
// take more blue (Ångström exponent about 1.3).
const AEROSOL_SPECTRUM: vec3<f32> = vec3f(0.86, 1.0, 1.24);
const OZONE_ABSORPTION: vec3<f32> = vec3f(0.650e-3, 1.881e-3, 0.085e-3);
const OZONE_CENTER: f32 = 25.0;
const OZONE_HALF_WIDTH: f32 = 15.0;
const GROUND_ALBEDO: f32 = 0.3;
// The air's light under a full overcast, as a share of the clear sky's luminance.
const OVERCAST_AIR: f32 = 0.25;

const TRANSMITTANCE_STEPS: u32 = 40u;
const MULTISCATTER_STEPS: u32 = 20u;
// Directions per multiple-scattering texel: an 8 × 8 grid over the sphere.
const MULTISCATTER_DIRS: u32 = 8u;
const SKY_VIEW_STEPS: u32 = 30u;
// Per slice.
const AERIAL_STEPS: u32 = 4u;

// Mirrors rendering::pass::sky::SkyParams.
// The airglow's colour at luminance 1: green-tinted (the 558 nm oxygen line) but seen as blue-grey
// at night, like the moonlight (environment::MOON_COLOR).
const AIRGLOW_COLOR = vec3f(0.855, 1.015, 1.282);

struct SkyParams {
    // xyz: toward the first sky light (world, unit).
    sun: vec4<f32>,
    // rgb: its illuminance above the atmosphere (lux); zero without one. w: the night sky's
    // airglow (nits), added evenly to the sky view.
    illuminance: vec4<f32>,
    // x: the aerosols' share of clean air's (rendering::environment::aerosols); y: the share of the
    // sky the clouds leave open, so sunlight reaches the air below them; z: 1 where the scene
    // shades the air, else 0.
    aerosols: vec4<f32>,
}

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(0) @binding(1) var<uniform> params: SkyParams;
@group(0) @binding(2) var t_transmittance: texture_2d<f32>;
@group(0) @binding(3) var t_multiscatter: texture_2d<f32>;
@group(0) @binding(4) var s_lut: sampler;
@group(0) @binding(5) var out_2d: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var out_3d: texture_storage_3d<rgba16float, write>;
@group(0) @binding(7) var t_shadow: texture_depth_2d_array;
@group(0) @binding(8) var<uniform> sp: ShadowParams;

struct Medium {
    rayleigh: vec3<f32>,
    mie: vec3<f32>,
    extinction: vec3<f32>,
}

fn medium(height: f32) -> Medium {
    let rayleigh = RAYLEIGH_SCATTERING * exp(-height / RAYLEIGH_HEIGHT);
    let mie = exp(-height / MIE_HEIGHT) * (vec3f(1.0) + (params.aerosols.x - 1.0) * AEROSOL_SPECTRUM);
    let ozone = max(1.0 - abs(height - OZONE_CENTER) / OZONE_HALF_WIDTH, 0.0);
    return Medium(rayleigh, MIE_SCATTERING * mie, rayleigh + MIE_EXTINCTION * mie + OZONE_ABSORPTION * ozone);
}

// Distance along `dir` (unit) from `p` to the sphere of `radius` round the origin: the nearer
// crossing ahead, or -1.
fn ray_sphere(p: vec3<f32>, dir: vec3<f32>, radius: f32) -> f32 {
    let b = dot(p, dir);
    let disc = b * b - dot(p, p) + radius * radius;
    if disc < 0.0 { return -1.0; }
    let s = sqrt(disc);
    if -b - s > 0.0 { return -b - s; }
    if -b + s > 0.0 { return -b + s; }
    return -1.0;
}

fn rayleigh_phase(c: f32) -> f32 {
    return 3.0 / (16.0 * PI) * (1.0 + c * c);
}

fn mie_phase(c: f32) -> f32 {
    let g2 = MIE_G * MIE_G;
    return (1.0 - g2) / (4.0 * PI * pow(1.0 + g2 - 2.0 * MIE_G * c, 1.5));
}

// Bruneton's transmittance table layout: v the radius, u the distance to the top of the
// atmosphere between its shortest (straight up) and the horizon's.
fn transmittance_uv(r: f32, mu: f32) -> vec2<f32> {
    let h = sqrt(TOP_RADIUS * TOP_RADIUS - BOTTOM_RADIUS * BOTTOM_RADIUS);
    let rho = sqrt(max(r * r - BOTTOM_RADIUS * BOTTOM_RADIUS, 0.0));
    let d = max(-r * mu + sqrt(max(r * r * (mu * mu - 1.0) + TOP_RADIUS * TOP_RADIUS, 0.0)), 0.0);
    let d_min = TOP_RADIUS - r;
    return vec2f((d - d_min) / (rho + h - d_min), rho / h);
}

// Transmittance from `p` to space toward `sun`; none if the planet is in the way.
fn sun_transmittance(p: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    if ray_sphere(p, sun, BOTTOM_RADIUS) > 0.0 { return vec3f(0.0); }
    let r = length(p);
    return textureSampleLevel(t_transmittance, s_lut, transmittance_uv(r, dot(p, sun) / r), 0.0).rgb;
}

fn multiscatter(p: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let r = length(p);
    let uv = vec2f(dot(p, sun) / r * 0.5 + 0.5, (r - BOTTOM_RADIUS) / (TOP_RADIUS - BOTTOM_RADIUS));
    return textureSampleLevel(t_multiscatter, s_lut, uv, 0.0).rgb;
}

// The camera's position round the planet, just above the ground at worst.
fn viewer() -> vec3<f32> {
    return vec3f(0.0, BOTTOM_RADIUS + max(camera.inv_view[3].y * 0.001, 0.001), 0.0);
}

// In-scattering along `dir` from `origin` up to the ground or the top of the atmosphere, for unit
// illuminance above it: single scattering plus the multiple-scattering table.
fn march(origin: vec3<f32>, dir: vec3<f32>, sun: vec3<f32>, steps: u32) -> vec3<f32> {
    let to_ground = ray_sphere(origin, dir, BOTTOM_RADIUS);
    let to_top = ray_sphere(origin, dir, TOP_RADIUS);
    let t_max = select(to_top, to_ground, to_ground > 0.0);
    let c = dot(dir, sun);
    let phase_r = rayleigh_phase(c);
    let phase_m = mie_phase(c);

    var radiance = vec3f(0.0);
    var transmittance = vec3f(1.0);
    var t = 0.0;
    for (var i = 0u; i < steps; i++) {
        // Quadratic spacing: finer near the start, where the air is densest along most rays.
        let f = (f32(i) + 1.0) / f32(steps);
        let t_next = t_max * f * f;
        let dt = t_next - t;
        let p = origin + dir * (t + 0.5 * dt);
        t = t_next;
        let m = medium(length(p) - BOTTOM_RADIUS);
        let source = (m.rayleigh * phase_r + m.mie * phase_m) * sun_transmittance(p, sun)
            + (m.rayleigh + m.mie) * multiscatter(p, sun);
        let step_transmittance = exp(-m.extinction * dt);
        radiance += transmittance * (source - source * step_transmittance) / max(m.extinction, vec3f(1e-7));
        transmittance *= step_transmittance;
    }
    return radiance;
}

@compute @workgroup_size(8, 8)
fn cs_transmittance(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out_2d);
    if any(id.xy >= size) { return; }
    let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
    let h = sqrt(TOP_RADIUS * TOP_RADIUS - BOTTOM_RADIUS * BOTTOM_RADIUS);
    let rho = h * uv.y;
    let r = sqrt(rho * rho + BOTTOM_RADIUS * BOTTOM_RADIUS);
    let d_min = TOP_RADIUS - r;
    let d = d_min + uv.x * (rho + h - d_min);
    let mu = select(clamp((h * h - rho * rho - d * d) / (2.0 * r * d), -1.0, 1.0), 1.0, d == 0.0);

    let p = vec3f(0.0, r, 0.0);
    let dir = vec3f(sqrt(1.0 - mu * mu), mu, 0.0);
    let dt = ray_sphere(p, dir, TOP_RADIUS) / f32(TRANSMITTANCE_STEPS);
    var depth = vec3f(0.0);
    for (var i = 0u; i < TRANSMITTANCE_STEPS; i++) {
        depth += medium(length(p + dir * ((f32(i) + 0.5) * dt)) - BOTTOM_RADIUS).extinction * dt;
    }
    textureStore(out_2d, id.xy, vec4f(exp(-depth), 1.0));
}

// Light scattered twice or more, as a geometric series of the second order's isotropic
// scattering (Hillaire's ψ_ms): u the sun's cosine to the zenith, v the height.
@compute @workgroup_size(8, 8)
fn cs_multiscatter(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out_2d);
    if any(id.xy >= size) { return; }
    let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
    let mu_sun = uv.x * 2.0 - 1.0;
    let origin = vec3f(0.0, BOTTOM_RADIUS + 0.01 + uv.y * (TOP_RADIUS - BOTTOM_RADIUS - 0.02), 0.0);
    let sun = vec3f(sqrt(1.0 - mu_sun * mu_sun), mu_sun, 0.0);
    let isotropic = 1.0 / (4.0 * PI);

    var second = vec3f(0.0);
    var transfer = vec3f(0.0);
    for (var k = 0u; k < MULTISCATTER_DIRS * MULTISCATTER_DIRS; k++) {
        let cos_theta = 1.0 - 2.0 * (f32(k / MULTISCATTER_DIRS) + 0.5) / f32(MULTISCATTER_DIRS);
        let phi = 2.0 * PI * (f32(k % MULTISCATTER_DIRS) + 0.5) / f32(MULTISCATTER_DIRS);
        let sin_theta = sqrt(1.0 - cos_theta * cos_theta);
        let dir = vec3f(sin_theta * cos(phi), cos_theta, sin_theta * sin(phi));

        let to_ground = ray_sphere(origin, dir, BOTTOM_RADIUS);
        let t_max = select(ray_sphere(origin, dir, TOP_RADIUS), to_ground, to_ground > 0.0);
        let dt = t_max / f32(MULTISCATTER_STEPS);
        var transmittance = vec3f(1.0);
        for (var i = 0u; i < MULTISCATTER_STEPS; i++) {
            let p = origin + dir * ((f32(i) + 0.5) * dt);
            let m = medium(length(p) - BOTTOM_RADIUS);
            let scattering = m.rayleigh + m.mie;
            let step_transmittance = exp(-m.extinction * dt);
            let integral = (1.0 - step_transmittance) / max(m.extinction, vec3f(1e-7));
            second += transmittance * scattering * isotropic * sun_transmittance(p, sun) * integral;
            transfer += transmittance * scattering * integral;
            transmittance *= step_transmittance;
        }
        if to_ground > 0.0 {
            let n = normalize(origin + dir * to_ground);
            second += transmittance * sun_transmittance(n * (BOTTOM_RADIUS + 0.001), sun) * saturate(dot(n, sun)) * GROUND_ALBEDO / PI;
        }
    }
    let count = f32(MULTISCATTER_DIRS * MULTISCATTER_DIRS);
    // `transfer` is integrated against the isotropic phase over the sphere: its mean.
    let f_ms = transfer / count;
    textureStore(out_2d, id.xy, vec4f(second / count / (1.0 - f_ms), 1.0));
}

// The sky's radiance (lux-scaled) from the camera by direction above the horizon, laid out by
// `sky_view_uv`.
@compute @workgroup_size(8, 8)
fn cs_sky_view(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out_2d);
    if any(id.xy >= size) { return; }
    let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
    let elevation = uv.y * uv.y * 0.5 * PI;
    let azimuth = uv.x * PI;
    let dir = vec3f(cos(elevation) * cos(azimuth), sin(elevation), cos(elevation) * sin(azimuth));
    // The sun turned about the vertical onto azimuth 0.
    let sun = vec3f(length(params.sun.xz), params.sun.y, 0.0);
    let radiance = march(viewer(), dir, sun, SKY_VIEW_STEPS);
    textureStore(out_2d, id.xy, vec4f(radiance * params.illuminance.rgb + params.illuminance.w * AIRGLOW_COLOR, 1.0));
}

// Per screen cell and distance slice: rgb the light the air scatters toward the camera (lux-scaled),
// a the mean transmittance. One march per cell fills all its slices. The scene shades the air from
// the sun: its glow (`mie_phase`) otherwise shone through the mountain it rises behind.
@compute @workgroup_size(8, 8)
fn cs_aerial_perspective(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out_3d);
    if any(id.xy >= size.xy) { return; }
    let uv = (vec2f(id.xy) + 0.5) / vec2f(size.xy);
    let far = camera.inv_view_proj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1e-7, 1.0);
    let eye = camera.inv_view[3].xyz;
    let dir = normalize(far.xyz / far.w - eye);
    let sun = params.sun.xyz;
    let origin = viewer();
    let to_ground = ray_sphere(origin, dir, BOTTOM_RADIUS);
    let t_max = select(ray_sphere(origin, dir, TOP_RADIUS), to_ground, to_ground > 0.0);
    let c = dot(dir, sun);
    let phase_r = rayleigh_phase(c);
    let phase_m = mie_phase(c);

    // Shaded by the scene, and not (for an overcast sky's light, which comes from all over).
    var shaded = vec3f(0.0);
    var open = vec3f(0.0);
    var transmittance = vec3f(1.0);
    var t = 0.0;
    for (var slice = 0u; slice < size.z; slice++) {
        let f = (f32(slice) + 1.0) / f32(size.z);
        let dt = max(min(AERIAL_DISTANCE * f * f, t_max) - t, 0.0) / f32(AERIAL_STEPS);
        for (var i = 0u; i < AERIAL_STEPS; i++) {
            let middle = t + 0.5 * dt;
            let p = origin + dir * middle;
            t += dt;
            let m = medium(length(p) - BOTTOM_RADIUS);
            let step_transmittance = exp(-m.extinction * dt);
            let weight = transmittance * (1.0 - step_transmittance) / max(m.extinction, vec3f(1e-7));
            let direct = weight * (m.rayleigh * phase_r + m.mie * phase_m) * sun_transmittance(p, sun);
            let indirect = weight * (m.rayleigh + m.mie) * multiscatter(p, sun);
            open += direct + indirect;
            shaded += direct * select(1.0, far_sun(eye + dir * (middle * 1000.0)), params.aerosols.z != 0.0) + indirect;
            transmittance *= step_transmittance;
        }
        // Under cloud the air near the ground is lit by the deck's diffuse grey light, not the sun and
        // the blue sky: without this a covered scene's distance turns into a bright blue veil.
        let overcast = vec3f(dot(open * params.illuminance.rgb, vec3f(0.2126, 0.7152, 0.0722)) * OVERCAST_AIR);
        let lit = mix(overcast, shaded * params.illuminance.rgb, params.aerosols.y);
        textureStore(out_3d, vec3u(id.xy, slice), vec4f(lit, dot(transmittance, vec3f(1.0 / 3.0))));
    }
}
