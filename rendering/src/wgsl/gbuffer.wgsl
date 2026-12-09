// The shading model each G-buffer pixel uses: an ID in the material target's alpha, written by
// `gbuffer.wgsl` and branched on by `lighting`. The params target (the second material channel)
// holds what that model needs, and is zero for the standard one.

// Metal / rough Cook-Torrance.
const SHADING_STANDARD: u32 = 0u;
// Thin foliage (KHR_materials_diffuse_transmission): params rgb = transmission color, a = factor.
const SHADING_TRANSMISSIVE: u32 = 1u;

fn encode_shading(id: u32) -> f32 {
    return f32(id) / 255.0;
}

fn decode_shading(a: f32) -> u32 {
    return u32(round(a * 255.0));
}
