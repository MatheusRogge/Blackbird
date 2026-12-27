// Mirrors rendering::pass::camera::CameraUniform. Every matrix includes this frame's TAA jitter.
// World positions are relative to the render origin (rendering::origin), `origin` below.
struct CameraUniform {
    view_proj:      mat4x4<f32>,
    inv_view_proj:  mat4x4<f32>,
    inv_view:       mat4x4<f32>,
    // near, far, frame index (mod 1024), texture mip bias (negative while TAA upscales)
    depth_params:   vec4<f32>,
    // Last frame's view_proj, for reprojecting history.
    prev_view_proj: mat4x4<f32>,
    // Subpixel jitter in NDC: this frame's in xy, last frame's in zw.
    jitter:         vec4<f32>,
    // x: world seconds (wrapping hourly), for animated surfaces; y: last frame's x.
    time:           vec4<f32>,
    // rendering::fog::HeightFog as the weather makes it: density (0 = none), height falloff,
    // height; w: the weather's wetness (rendering::environment::wetness).
    fog:            vec4<f32>,
    // rgb: the fog's radiance (nits); w: the weather's rain.
    fog_color:      vec4<f32>,
    // xyz: the render origin, which world positions here are relative to (y = 0); w: 1 while
    // lightning flashes and the frame after.
    origin:         vec4<f32>,
    // x: the weather's snow cover, y: its frost (rendering::environment::snow_cover); zw: x and z of
    // the unit vector toward the sun or moon (y > 0).
    weather:        vec4<f32>,
}

fn clip_to_pixel(h: vec4<f32>, dims: vec2<f32>) -> vec2<f32> {
    let ndc = h.xy / h.w;
    return vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * dims;
}
