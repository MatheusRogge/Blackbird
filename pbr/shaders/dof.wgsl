#import camera

// Depth of field from a thin lens (`rendering::pass::dof`): each pixel's circle of confusion (CoC)
// from its depth, sharp within the in-focus range and growing from its edges, the frame
// downsampled to half resolution with it, blurred there by gathering a golden-angle spiral where
// each sample counts as far as its own CoC reaches (Dennis Gustafsson, "Bokeh depth of field in a
// single pass"), and blended back over the sharp frame by CoC. `cs_focus` moves the focus toward
// the nearest surface at the screen's centre for autofocus.

@group(0) @binding(0) var t_color: texture_2d<f32>;
@group(0) @binding(1) var t_depth: texture_depth_2d;
@group(0) @binding(2) var<uniform> camera: CameraUniform;
@group(0) @binding(3) var s_linear: sampler;
struct Lens {
    // x: aperture × focal length in output pixels, y: focal length (m), z: in-focus range (m),
    // w: widest CoC in output pixels.
    optics: vec4<f32>,
    // x: near blur, y: far blur, zw: unused.
    blur: vec4<f32>,
}
@group(0) @binding(4) var<uniform> lens: Lens;
// Half resolution: rgb colour, a signed CoC in half-resolution pixels (+ behind the focus).
@group(0) @binding(5) var t_half: texture_2d<f32>;
// Half resolution: rgb blurred, a the widest near (foreground) CoC that reached the pixel.
@group(0) @binding(6) var t_blur: texture_2d<f32>;
// The focus distance (m): the camera's, or autofocus's (`cs_focus`).
@group(0) @binding(7) var<storage, read> focus: f32;

// The gather never reaches past this, in half-resolution pixels (twice that on screen).
const MAX_RADIUS: f32 = 32.0;
// Spacing of the spiral's rings: smaller is smoother and costs more taps.
const RING_STEP: f32 = 1.0;
const GOLDEN_ANGLE: f32 = 2.39996323;

struct VertexOutput {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return VertexOutput(vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0), vec2f(uv.x, 1.0 - uv.y));
}

fn linear_depth(d: f32) -> f32 {
    let n = camera.depth_params.x;
    let f = camera.depth_params.y;
    return n * f / (d * (f - n) + n);
}

// The widest CoC, in half-resolution pixels.
fn max_radius() -> f32 {
    return min(lens.optics.w * 0.5, MAX_RADIUS);
}

// Signed CoC in output pixels at `uv` (the depth buffer is at the render resolution): 0 within the
// in-focus range around the focus, else the thin lens's from the range's nearer edge, scaled by the
// near or far blur and capped.
fn coc(uv: vec2<f32>) -> f32 {
    let size = vec2<i32>(textureDimensions(t_depth));
    let d = textureLoad(t_depth, clamp(vec2<i32>(uv * vec2f(size)), vec2<i32>(0), size - 1), 0);
    let depth = select(1e9, linear_depth(d), d != 0.0);
    let focal = lens.optics.y;
    let scale = lens.optics.x / max(focus - focal, 1e-4);
    let near_edge = max(focus - 0.5 * lens.optics.z, focal * 1.01);
    let far_edge = focus + 0.5 * lens.optics.z;
    var c = 0.0;
    if depth > far_edge {
        c = scale * (1.0 - far_edge / depth) * lens.blur.y;
    } else if depth < near_edge {
        c = scale * (1.0 - near_edge / depth) * lens.blur.x;
    }
    return clamp(c, -lens.optics.w, lens.optics.w);
}

@fragment
fn fs_downsample(in: VertexOutput) -> @location(0) vec4<f32> {
    let color = textureSampleLevel(t_color, s_linear, in.uv, 0.0).rgb;
    return vec4f(color, coc(in.uv) * 0.5);
}

@fragment
fn fs_blur(in: VertexOutput) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2f(textureDimensions(t_half));
    let center = textureLoad(t_half, vec2<i32>(in.pos.xy), 0);
    let center_size = abs(center.a);
    var color = center.rgb;
    var total = 1.0;
    var near = max(-center.a, 0.0);
    var radius = RING_STEP;
    var angle = 0.0;
    let reach = max_radius();
    loop {
        if radius >= reach {
            break;
        }
        let s = textureSampleLevel(t_half, s_linear, in.uv + vec2f(cos(angle), sin(angle)) * radius * texel, 0.0);
        // Behind the centre: it can't blur over a sharper foreground pixel by more than that
        // pixel's own blur would let it.
        let size = select(abs(s.a), min(abs(s.a), center_size * 2.0), s.a > center.a);
        let reaches = smoothstep(radius - 0.5, radius + 0.5, size);
        color += mix(color / total, s.rgb, reaches);
        total += 1.0;
        // A blurred foreground spreads over what lies behind it.
        if s.a < 0.0 {
            near = max(near, -s.a * reaches);
        }
        radius += RING_STEP / radius;
        angle += GOLDEN_ANGLE;
    }
    return vec4f(color / total, near);
}

@fragment
fn fs_composite(in: VertexOutput) -> @location(0) vec4<f32> {
    let sharp = textureLoad(t_color, vec2<i32>(in.pos.xy), 0).rgb;
    let blurred = textureSampleLevel(t_blur, s_linear, in.uv, 0.0);
    // Sharp below a pixel of blur, blurred from three; a near CoC covering the pixel counts too.
    let size = max(abs(coc(in.uv)), blurred.a * 2.0);
    return vec4f(mix(sharp, blurred.rgb, smoothstep(1.0, 3.0, size)), 1.0);
}

// ── Autofocus ─────────────────────────────────────────────────────────────────

@group(1) @binding(0) var t_focus_depth: texture_depth_2d;
@group(1) @binding(1) var<uniform> focus_camera: CameraUniform;
@group(1) @binding(2) var<storage, read_write> focus_rw: f32;

// Share of the way to the new focus covered per frame (a lens racking smoothly).
const AUTOFOCUS_SPEED: f32 = 0.1;

// The nearest surface among a 5×5 grid over the middle tenth of the screen, eased toward; the
// first frame (focus 0) snaps. Nothing there (sky) keeps the focus.
@compute @workgroup_size(1)
fn cs_focus() {
    let size = vec2f(textureDimensions(t_focus_depth));
    var nearest = 1e9;
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            let p = vec2<i32>(size * (0.5 + vec2f(f32(x), f32(y)) * 0.025));
            let d = textureLoad(t_focus_depth, p, 0);
            if d != 0.0 {
                let n = focus_camera.depth_params.x;
                let f = focus_camera.depth_params.y;
                nearest = min(nearest, n * f / (d * (f - n) + n));
            }
        }
    }
    if nearest < 1e9 {
        focus_rw = select(mix(focus_rw, nearest, AUTOFOCUS_SPEED), nearest, focus_rw <= 0.0);
    }
}
