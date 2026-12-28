// Layout of the sky pass's lookup tables (rendering::pass::sky, pbr/shaders/sky.wgsl) and of the
// volumetric fog's froxel volume (rendering::pass::fog_volume).

// The aerial perspective volume spans this far (km); slice i holds the air up to
// AERIAL_DISTANCE × ((i + 1) / AERIAL_SLICES)², so near slices are finer.
const AERIAL_DISTANCE: f32 = 32.0;
const AERIAL_SLICES: f32 = 32.0;

// Sky-view texture coordinates of the world direction `dir` with the sun toward `sun` (both unit):
// u the azimuth from the sun's over [0, π] (the sky is symmetric about the sun's plane), v the
// elevation, squeezed toward the horizon where the sky changes fastest. Directions below the
// horizon take the horizon's colour, so the sky covers the whole sphere.
fn sky_view_uv(dir: vec3<f32>, sun: vec3<f32>) -> vec2<f32> {
    let elevation = asin(clamp(dir.y, 0.0, 1.0));
    let v = sqrt(elevation / (0.5 * 3.14159265));
    let lengths = sqrt(dot(dir.xz, dir.xz) * dot(sun.xz, sun.xz));
    let cos_azimuth = select(0.0, dot(dir.xz, sun.xz) / lengths, lengths > 1e-8);
    return vec2f(acos(clamp(cos_azimuth, -1.0, 1.0)) / 3.14159265, v);
}

// A lightning flash's tint: bluish white.
const FLASH_COLOR: vec3<f32> = vec3f(0.8, 0.87, 1.0);

// Sky panorama (rendering::pass::clouds; a: what lightning adds to it, times
// FLASH_COLOR: apart, as beside it the night's own would be lost to rounding) texture coordinates of the world direction `dir` (unit):
// u the azimuth round +y, v from straight up (0) to straight down (1).
fn panorama_uv(dir: vec3<f32>) -> vec2<f32> {
    return vec2f(atan2(dir.z, dir.x) / 6.28318531 + 0.5, acos(clamp(dir.y, -1.0, 1.0)) / 3.14159265);
}

// The world direction (unit) at sky panorama coordinates `uv`; inverts `panorama_uv`.
fn panorama_dir(uv: vec2<f32>) -> vec3<f32> {
    let azimuth = (uv.x - 0.5) * 6.28318531;
    let polar = uv.y * 3.14159265;
    return vec3f(sin(polar) * cos(azimuth), cos(polar), sin(polar) * sin(azimuth));
}

// Where the cloud shadow map (rendering::pass::clouds) lies. Mirrors CloudShadowParams.
struct CloudShadow {
    // xy: its centre on the cloud base (world xz, origin-relative); z: half its width (m), 0 for
    // no map; w: the clouds' top (m).
    center: vec4<f32>,
    // xyz: toward the first sky light (world, unit; 0 with none); w: the clouds' base (m).
    sun: vec4<f32>,
    // rgb: the first sky light's illuminance at the ground, clouds or not; w: the brightest stars'
    // radiance (rendering::environment::stars).
    light: vec4<f32>,
}

// The cloud shadow map's coordinate above `pos` (world, origin-relative), where the sun's path to
// it crosses the cloud base, and how much of the map's transmittance applies there (z): fading out
// up through the layer, 0 without a map. Past the map its edge carries on: clear there, the fog on
// an overcast horizon glowed.
// shortcut: a point inside the layer takes the whole layer's shadow, scaled by its depth in it;
// march from the point itself if mountain tops in cloud look wrong.
fn cloud_shadow_coord(s: CloudShadow, pos: vec3<f32>) -> vec3<f32> {
    if s.center.z <= 0.0 { return vec3f(0.0); }
    let q = pos.xz + s.sun.xz * ((s.sun.w - pos.y) / s.sun.y);
    let uv = saturate((q - s.center.xy) / (2.0 * s.center.z) + 0.5);
    return vec3f(uv, saturate((s.center.w - pos.y) / (s.center.w - s.sun.w)));
}

// The fog volume spans this far (m), its slices spaced like the aerial perspective's.
const FOG_VOLUME_DISTANCE: f32 = 128.0;

// Coordinate at `uv` on screen and `dist` along the ray in a volume whose slice i holds what lies
// up to `far` × ((i + 1) / slices)², and the share (0..1] of its first slice's content when
// nearer than that slice ends.
fn volume_coord(uv: vec2<f32>, dist: f32, far: f32, slices: f32) -> vec4<f32> {
    let w = sqrt(dist / far) * slices;
    let near = min(w, 1.0);
    return vec4f(uv, (max(w, 1.0) - 0.5) / slices, near * near);
}

// Optical depth of the height fog `fog` (CameraUniform::fog) over the first `dist` m along `dir`
// (unit, world) from a camera at height `eye_y`: the density, falling off exponentially with
// height, integrated in closed form. Capped so dense fog below its base height stays finite.
fn height_fog_depth(fog: vec4<f32>, eye_y: f32, dir: vec3<f32>, dist: f32) -> f32 {
    let start = fog.x * exp(min(-fog.y * (eye_y - fog.z), 80.0));
    let k = max(fog.y * dir.y * dist, -80.0);
    let shape = select((1.0 - exp(-k)) / k, 1.0, abs(k) < 1e-4);
    return min(start * dist * shape, 1e30);
}

// `height_fog_depth` inverted: the distance at which the optical depth reaches `depth`.
fn height_fog_distance(fog: vec4<f32>, eye_y: f32, dir: vec3<f32>, depth: f32) -> f32 {
    let start = fog.x * exp(min(-fog.y * (eye_y - fog.z), 80.0));
    let a = fog.y * dir.y;
    return select(-log(max(1.0 - depth * a / start, 1e-30)) / a, depth / start, abs(a) < 1e-7);
}

// The height fog between the camera and what lies `dist` m along `dir`, seen at screen `uv`: rgb
// the radiance it scatters in (unexposed), a the share of the light behind it lets through. The
// froxel volume `t_fog` covers the first FOG_VOLUME_DISTANCE; past it, the analytic fog lit by
// `fog_color` alone.
fn height_fog(t_fog: texture_3d<f32>, s: sampler, fog: vec4<f32>, fog_color: vec3<f32>, eye_y: f32, uv: vec2<f32>, dir: vec3<f32>, dist: f32) -> vec4<f32> {
    var beyond = 1.0;
    if dist > FOG_VOLUME_DISTANCE {
        // The light left at `dist` over that left at the volume's end; a ratio of the two
        // transmittances would be 0 / 0 in dense fog.
        beyond = exp(height_fog_depth(fog, eye_y, dir, FOG_VOLUME_DISTANCE) - height_fog_depth(fog, eye_y, dir, dist));
    }
    let coord = volume_coord(uv, min(dist, FOG_VOLUME_DISTANCE), FOG_VOLUME_DISTANCE, f32(textureDimensions(t_fog).z));
    let near = textureSampleLevel(t_fog, s, coord.xyz, 0.0);
    let through = mix(1.0, near.a, coord.w);
    return vec4f(fog_color * (1.0 - beyond) * through + near.rgb * coord.w, beyond * through);
}

// `volume_coord` in the aerial perspective volume, `dist` in metres.
fn aerial_coord(uv: vec2<f32>, dist: f32) -> vec4<f32> {
    return volume_coord(uv, dist * 0.001, AERIAL_DISTANCE, AERIAL_SLICES);
}
