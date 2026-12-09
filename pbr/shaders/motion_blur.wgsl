#import camera

// Per-object motion blur (McGuire et al. 2012, "A Reconstruction Filter for Plausible Motion
// Blur"; `rendering::pass::motion_blur`). `fs_velocity` turns the G-buffer's motion vectors into each
// pixel's half blur extent over the open shutter (moving objects only, unless camera motion blurs
// too); `fs_tile_max` and `fs_neighbor_max` find the longest one around each tile, so blur can spill
// past an object's edge; `fs_gather` samples along it, weighting each sample by whether it is in
// front and whether its blur reaches the pixel.

@group(0) @binding(0) var t_color: texture_2d<f32>;
@group(0) @binding(1) var t_depth: texture_depth_2d;
@group(0) @binding(2) var t_velocity: texture_2d<f32>;
@group(0) @binding(3) var<uniform> camera: CameraUniform;
@group(0) @binding(4) var s_linear: sampler;
// x: share of a frame the shutter is open, y: 1 if camera motion blurs too, zw: unused.
@group(0) @binding(5) var<uniform> params: vec4<f32>;
// Render resolution: each pixel's half blur extent in render pixels (`fs_velocity`).
@group(0) @binding(6) var t_blur_velocity: texture_2d<f32>;
// Tile resolution: the longest half extent per tile (`fs_tile_max`) or around it (`fs_neighbor_max`).
@group(0) @binding(7) var t_tiles: texture_2d<f32>;

// Tile side in render pixels, which is also the longest half extent (McGuire's K). Mirrors `TILE`
// in motion_blur.rs.
const TILE: i32 = 20;
const SAMPLES: i32 = 12;
// Depths within this share of each other blend as one surface.
const SOFT_DEPTH: f32 = 0.02;

struct VertexOutput {
    @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return VertexOutput(vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0));
}

fn linear_depth(px: vec2<i32>) -> f32 {
    let size = vec2<i32>(textureDimensions(t_depth));
    let d = textureLoad(t_depth, clamp(px, vec2<i32>(0), size - 1), 0);
    if d == 0.0 {
        return 1e9;
    }
    let n = camera.depth_params.x;
    let f = camera.depth_params.y;
    return n * f / (d * (f - n) + n);
}

// Render resolution.
@fragment
fn fs_velocity(in: VertexOutput) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.pos.xy);
    let dims = vec2f(textureDimensions(t_velocity));
    var v = textureLoad(t_velocity, px, 0).xy;
    // Off-screen last frame (the G-buffer writes 2): no usable motion.
    if any(abs(v) > vec2f(1.0)) {
        v = vec2f(0.0);
    }
    if params.y < 0.5 {
        // Take out what the camera's own movement would have done to a still surface there.
        let ndc = vec2f(in.pos.x / dims.x * 2.0 - 1.0, 1.0 - in.pos.y / dims.y * 2.0);
        let d = textureLoad(t_depth, px, 0);
        let prev = camera.prev_view_proj * (camera.inv_view_proj * vec4f(ndc, d, 1.0));
        if prev.w > 0.0 {
            let moved = (prev.xy / prev.w - camera.jitter.zw) - (ndc - camera.jitter.xy);
            v -= moved * vec2f(0.5, -0.5);
        }
    }
    var extent = v * dims * params.x * 0.5;
    let len = length(extent);
    if len > f32(TILE) {
        extent *= f32(TILE) / len;
    }
    return vec4f(extent, 0.0, 0.0);
}

// Tile resolution: the longest half extent among the tile's pixels.
@fragment
fn fs_tile_max(in: VertexOutput) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(t_blur_velocity));
    let origin = vec2<i32>(in.pos.xy) * TILE;
    var longest = vec2f(0.0);
    for (var y = 0; y < TILE; y++) {
        for (var x = 0; x < TILE; x++) {
            let v = textureLoad(t_blur_velocity, min(origin + vec2<i32>(x, y), size - 1), 0).xy;
            if dot(v, v) > dot(longest, longest) {
                longest = v;
            }
        }
    }
    return vec4f(longest, 0.0, 0.0);
}

// Tile resolution: the longest among the 3×3 tiles around.
@fragment
fn fs_neighbor_max(in: VertexOutput) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(t_tiles));
    var longest = vec2f(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let v = textureLoad(t_tiles, clamp(vec2<i32>(in.pos.xy) + vec2<i32>(x, y), vec2<i32>(0), size - 1), 0).xy;
            if dot(v, v) > dot(longest, longest) {
                longest = v;
            }
        }
    }
    return vec4f(longest, 0.0, 0.0);
}

fn cone(distance: f32, extent: f32) -> f32 {
    return saturate(1.0 - distance / max(extent, 1e-4));
}

fn cylinder(distance: f32, extent: f32) -> f32 {
    return 1.0 - smoothstep(0.95 * extent, 1.05 * extent, distance);
}

// 1 when depth `a` is in front of `b`, fading over SOFT_DEPTH.
fn in_front(a: f32, b: f32) -> f32 {
    return saturate(1.0 - (a - b) / (SOFT_DEPTH * min(a, b)));
}

// Output resolution: samples along the longest motion around, each weighted as McGuire's three
// cases: a blurry sample in front reaching this pixel, this blurry pixel over a sample behind it,
// and both blurry (cylinders).
@fragment
fn fs_gather(in: VertexOutput) -> @location(0) vec4<f32> {
    let color = textureLoad(t_color, vec2<i32>(in.pos.xy), 0).rgb;
    let render_dims = vec2f(textureDimensions(t_blur_velocity));
    let x = in.pos.xy / vec2f(textureDimensions(t_color)) * render_dims;
    let tiles = vec2<i32>(textureDimensions(t_tiles));
    let along = textureLoad(t_tiles, min(vec2<i32>(x) / TILE, tiles - 1), 0).xy;
    let reach = length(along);
    if reach < 0.5 {
        return vec4f(color, 1.0);
    }
    let x_px = vec2<i32>(x);
    let vx = length(textureLoad(t_blur_velocity, x_px, 0).xy);
    let zx = linear_depth(x_px);
    var weight = 1.0 / max(vx, 1.0);
    var sum = color * weight;
    let jitter = fract(52.9829189 * fract(dot(in.pos.xy, vec2f(0.06711056, 0.00583715)))) - 0.5;
    for (var i = 0; i < SAMPLES; i++) {
        let t = mix(-1.0, 1.0, (f32(i) + jitter + 1.0) / f32(SAMPLES + 1));
        let y = x + along * t;
        let y_px = vec2<i32>(y);
        let vy = length(textureLoad(t_blur_velocity, clamp(y_px, vec2<i32>(0), vec2<i32>(render_dims) - 1), 0).xy);
        let zy = linear_depth(y_px);
        let distance = reach * abs(t);
        let alpha = in_front(zy, zx) * cone(distance, vy) + in_front(zx, zy) * cone(distance, vx)
            + cylinder(distance, vy) * cylinder(distance, vx) * 2.0;
        sum += textureSampleLevel(t_color, s_linear, y / render_dims, 0.0).rgb * alpha;
        weight += alpha;
    }
    return vec4f(sum / weight, 1.0);
}
