// Mirrors rendering::pass::shadow::LocalShadowFace. info.x: 1 if the face has pages. light:
// shadow origin (xyz), half size (w). shape: face count (6 cube, 1 spot; 0 = no light), tan of
// half the field of view, near, far.
struct LocalShadowFace {
    view_proj: mat4x4<f32>,
    info:      vec4<u32>,
    light:     vec4<f32>,
    shape:     vec4<f32>,
}

// Mirrors rendering::pass::shadow::LocalShadowParams: six faces per slot (+X −X +Y −Y +Z −Z; a
// spot light uses the first).
struct LocalShadowParams {
    // x: world size of a screen pixel per metre of view depth.
    lod:   vec4<f32>,
    faces: array<LocalShadowFace, 192>,
}
