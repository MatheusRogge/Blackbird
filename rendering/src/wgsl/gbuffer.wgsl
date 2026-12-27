// The shading model each G-buffer pixel uses: an ID in the material target's alpha, written by
// `gbuffer.wgsl` and branched on by `lighting`. The params target (the second material channel)
// holds what that model needs, and is zero for the standard one.

// Metal / rough Cook-Torrance.
const SHADING_STANDARD: u32 = 0u;
// Thin foliage (KHR_materials_diffuse_transmission): params rgb = transmission color, a = factor.
const SHADING_TRANSMISSIVE: u32 = 1u;
// KHR_materials_clearcoat: params r = coat factor, g = coat perceptual roughness.
const SHADING_CLEARCOAT: u32 = 2u;
// KHR_materials_anisotropy: params r = strength, g = the tangent's angle around the normal / π
// (`encode_tangent`; a stretched lobe looks the same either way along it).
const SHADING_ANISOTROPIC: u32 = 3u;
// KHR_materials_sheen: params rgb = sheen color, a = sheen perceptual roughness.
const SHADING_SHEEN: u32 = 4u;
// Skin and wax (`blackbird_subsurface`): lit as standard, then `sss` blurs its diffuse light.
// params rgb = how far each channel scatters relative to the radius, a = radius / MAX_SUBSURFACE_RADIUS;
// the emissive target's alpha = the thickness (m) light passes through from behind (0 = none).
const SHADING_SUBSURFACE: u32 = 5u;
// Scatter radius (m) that params.a = 1 stands for. Mirrors `pass::sss::MAX_RADIUS`.
const MAX_SUBSURFACE_RADIUS: f32 = 0.05;
// Hair cards (`blackbird_hair`): Marschner's lobes around the strands. params r = the strand
// direction (`encode_tangent`), g = the highlight shift / MAX_HAIR_SHIFT.
const SHADING_HAIR: u32 = 6u;
// Cuticle tilt (radians) that params.g = 1 stands for. Mirrors `gltf::hair::MAX_SHIFT`.
const MAX_HAIR_SHIFT: f32 = 0.2;

// The normal target's alpha, for pixels a height map moved off their mesh (`fs_relief`): how far (m,
// under 1) back toward the camera the mesh is, plus how much of the sun the relief blocks there in
// thirds, dithered by `noise`. 0 for every other pixel.
const RELIEF_SHADES: f32 = 3.0;

fn encode_relief(offset: f32, shade: f32, noise: f32) -> f32 {
    return floor(shade * RELIEF_SHADES + noise * 0.999) + min(offset, 0.99);
}

fn relief_offset(alpha: f32) -> f32 {
    return fract(alpha);
}

fn relief_sunlight(alpha: f32) -> f32 {
    return 1.0 - floor(alpha) / RELIEF_SHADES;
}

fn encode_shading(id: u32) -> f32 {
    return f32(id) / 255.0;
}

fn decode_shading(a: f32) -> u32 {
    return u32(round(a * 255.0));
}

// π, without importing `math` (both shaders using this module may or may not).
const HALF_TURN: f32 = 3.14159265358979;

// An orthonormal basis around unit `n` (Duff et al. 2017), the frame tangent angles are measured in.
fn tangent_frame(n: vec3<f32>) -> mat2x3<f32> {
    let sign = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    return mat2x3<f32>(vec3f(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x), vec3f(b, sign + n.y * n.y * a, -n.y));
}

// `t`'s direction around `n` (t ⟂ n), as 0 … 1 over half a turn.
fn encode_tangent(n: vec3<f32>, t: vec3<f32>) -> f32 {
    let frame = tangent_frame(n);
    let angle = atan2(dot(t, frame[1]), dot(t, frame[0]));
    return fract(angle / HALF_TURN + 1.0);
}

fn decode_tangent(n: vec3<f32>, encoded: f32) -> vec3<f32> {
    let frame = tangent_frame(n);
    let angle = encoded * HALF_TURN;
    return frame[0] * cos(angle) + frame[1] * sin(angle);
}
