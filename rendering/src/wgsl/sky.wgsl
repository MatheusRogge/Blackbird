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

// `volume_coord` in the aerial perspective volume, `dist` in metres.
fn aerial_coord(uv: vec2<f32>, dist: f32) -> vec4<f32> {
    return volume_coord(uv, dist * 0.001, AERIAL_DISTANCE, AERIAL_SLICES);
}
