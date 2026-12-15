// Mirrors rendering::arena::GpuModel.
struct Model {
    model: mat4x4<f32>,
    normal: mat4x4<f32>,
    // x: alpha cutoff (0 = never discard), y: 1 if double-sided, z: metallic, w: roughness.
    material: vec4<f32>,
    base_color: vec4<f32>,
    // rgb: emissive factor × strength, w: subsurface thickness (m).
    emissive: vec4<f32>,
    // x: transmission, y: IOR, z: volume thickness (mesh-local), w: attenuation distance (0 = none).
    transmission: vec4<f32>,
    // rgb: volume attenuation color.
    attenuation: vec4<f32>,
    // rgb: diffuse transmission color, a: diffuse transmission factor.
    diffuse_transmission: vec4<f32>,
    // `model` last frame, for motion vectors.
    prev_model: mat4x4<f32>,
    // x: offset from a vertex to its position last frame in the vertex buffer (skinned meshes), 0 for itself.
    motion: vec4<i32>,
    // x: wetness, y: 1 for streaks, z: wind sway (rendering::mesh::MaterialFactors::wind), w: Mesh::fade.
    wet: vec4<f32>,
    // Rain ripples: density (rings / m² / s), speed (m/s), radius (m), strength (0 = none).
    ripples: vec4<f32>,
    // Clear coat factor and roughness, anisotropy strength and rotation (radians).
    layers: vec4<f32>,
    // rgb: sheen color, w: sheen roughness.
    sheen: vec4<f32>,
    // rgb: subsurface scatter color, w: subsurface radius (m, 0 = none).
    subsurface: vec4<f32>,
    // x: 1 for hair, y: strand direction (radians from the tangent toward the bitangent), z: highlight shift (radians).
    hair: vec4<f32>,
};

// Downwind, in world XZ. shortcut: one fixed direction for every scene; make it a scene setting
// (an entity the camera uniform carries) when a scene needs another.
const WIND_DIRECTION: vec2<f32> = vec2<f32>(0.8, 0.6);

// A vertex tangent's w holds the bitangent's sign times 1 + its height above its plant's foot
// (rendering::mesh::Vertex::tangent); these split it.
fn tangent_sign(w: f32) -> f32 {
    return select(-1.0, 1.0, w >= 0.0);
}

fn plant_height(w: f32) -> f32 {
    return max(abs(w) - 1.0, 0.0);
}

// How far the wind moves a vertex of `m` at `world` (origin-relative), `height` m above its
// plant's foot, at `time` s: downwind by `m`'s sway × height², in gusts rolling across the world
// downwind. `origin` is the render origin, so the phase doesn't jump when it moves.
fn wind_offset(m: Model, height: f32, world: vec3<f32>, time: f32, origin: vec3<f32>) -> vec3<f32> {
    let ground = world.xz + origin.xz;
    let gust = 0.5 + 0.5 * sin(time * 1.3 - dot(ground, WIND_DIRECTION) * 0.2);
    let flutter = 0.15 * sin(time * 3.7 + dot(ground, vec2f(0.23, 0.31)));
    let bend = m.wet.z * height * height * (0.35 + 0.65 * gust + flutter);
    return vec3f(WIND_DIRECTION.x * bend, 0.0, WIND_DIRECTION.y * bend);
}
