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
    // x: wetness, y: 1 for streaks, zw: unused.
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
