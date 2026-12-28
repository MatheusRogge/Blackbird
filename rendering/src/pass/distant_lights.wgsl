#import camera
#import sky

// Far lights as small additive discs, depth-tested against the scene.

@group(0) @binding(0) var<uniform> camera: CameraUniform;
// xy: the disc's radius in NDC.
@group(0) @binding(1) var<uniform> radius_ndc: vec4<f32>;

struct Sprite {
    @location(0) position: vec3<f32>,
    // Exposed radiance at the disc's centre.
    @location(1) radiance: vec3<f32>,
}

struct VertexOutput {
    @builtin(position) pos: vec4<f32>,
    @location(0) corner: vec2<f32>,
    @location(1) radiance: vec3<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, sprite: Sprite) -> VertexOutput {
    var out: VertexOutput;
    out.pos = vec4f(2.0, 2.0, 2.0, 1.0);
    let clip = camera.view_proj * vec4f(sprite.position, 1.0);
    if clip.w <= camera.depth_params.x { return out; }
    var corners = array<vec2<f32>, 6>(
        vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
        vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0),
    );
    let corner = corners[vi];
    out.pos = clip + vec4f(corner * radius_ndc.xy * clip.w, 0.0, 0.0);
    out.corner = corner;
    out.radiance = sprite.radiance;
    if camera.fog.x > 0.0 {
        let eye = camera.inv_view[3].xyz;
        let to_light = sprite.position - eye;
        let dist = length(to_light);
        out.radiance *= exp(-height_fog_depth(camera.fog, eye.y, to_light / dist, dist));
    }
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let falloff = max(1.0 - dot(in.corner, in.corner), 0.0);
    return vec4f(in.radiance * falloff * falloff, 0.0);
}
