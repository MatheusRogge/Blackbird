// Copies a page of the static-only local shadow atlas into the live one before the moving casters
// are drawn on top (`shadow`). Depth textures can't be copied in part, so this writes frag_depth
// from the texel at the same position: both atlases share the page layout.

@group(0) @binding(0) var t_static: texture_depth_2d;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
    return textureLoad(t_static, vec2<i32>(pos.xy), 0);
}
