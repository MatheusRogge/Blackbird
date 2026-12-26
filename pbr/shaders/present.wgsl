// Image formation: the exposed HDR frame through a 3D LUT (white balance, AgX, the grading look),
// dithered before the 8-bit sRGB surface, with the debug overlay over it. `cs_lut` bakes the LUT
// whenever the grading changes (`rendering::pass::present`).

@group(0) @binding(0)
var t_lit: texture_2d<f32>;

@group(0) @binding(1)
var s_color: sampler;

@group(0) @binding(2)
var t_debug: texture_2d<f32>;

@group(0) @binding(3)
var t_lut: texture_3d<f32>;

// Mirrors `NightVision` in rendering's pass/exposure.rs: how the eye sees what is too dark for its
// cones. All zero with a fixed exposure, a camera rather than an eye.
struct NightVision {
    // Exposed luminance to luminance relative to mid-grey at noon; 0 turns it off.
    to_noon: f32,
    // log2 of that where rods start to take over from the cones, and where they have.
    rods_start: f32,
    rods_full: f32,
    // Blur radius as a share of the image's height.
    blur: f32,
}

@group(0) @binding(4)
var<uniform> night: NightVision;

// Rods' response to linear sRGB: blind to red (the Purkinje shift).
const ROD_RESPONSE: vec3<f32> = vec3f(0.0, 0.6, 0.4);
// The blue cast rod vision is perceived with, at luminance 1.
const ROD_TINT: vec3<f32> = vec3f(0.75, 1.0, 1.73);
// Moonlight still stirs the cones a little.
const ROD_MAX: f32 = 0.7;

// The LUT's axes: each channel's log2 over these stops of exposed radiance (mid-grey is about
// log2 0.18 = −2.5). Mirrors `LUT_SIZE` in present.rs.
const LUT_SIZE: f32 = 48.0;
const LUT_MIN_LOG2: f32 = -10.0;
const LUT_MAX_LOG2: f32 = 6.5;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    // Fullscreen triangle: vertices 0, 1, 2 cover [-1,1] in clip space.
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));

    var out: VertexOutput;
    out.position = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2<f32>(uv.x, 1.0 - uv.y);

    return out;
}

fn tonemap(hdr: vec3<f32>) -> vec3<f32> {
    let shaped = saturate((log2(max(hdr, vec3f(1e-10))) - LUT_MIN_LOG2) / (LUT_MAX_LOG2 - LUT_MIN_LOG2));
    // Texel centres span the axis, so the ends are exact entries.
    let uvw = shaped * ((LUT_SIZE - 1.0) / LUT_SIZE) + 0.5 / LUT_SIZE;
    return textureSampleLevel(t_lut, s_color, uvw, 0.0).rgb;
}

// `hdr` as adapted eyes see it: below the cones' range colour fades to the rods' bluish grey, with
// reds darkest, and detail softens. Lamps and what they light stay the cones'.
fn see(hdr: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    if night.to_noon <= 0.0 {
        return hdr;
    }
    let luminance = max(dot(hdr, vec3f(0.2126, 0.7152, 0.0722)), 1e-10);
    let rods = ROD_MAX * (1.0 - smoothstep(night.rods_full, night.rods_start, log2(luminance * night.to_noon)));
    if rods <= 0.0 {
        return hdr;
    }
    let size = vec2f(textureDimensions(t_lit));
    let r = night.blur * vec2f(size.y / size.x, 1.0);
    // A bright neighbour (a star, a lamp's edge) must not smear into the dark.
    let limit = vec3f(4.0 * luminance);
    var soft = hdr;
    for (var i = 0u; i < 4u; i++) {
        let corner = vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
        soft += min(textureSampleLevel(t_lit, s_color, uv + corner * r, 0.0).rgb, limit);
    }
    soft /= 5.0;
    return mix(hdr, dot(soft, ROD_RESPONSE) * ROD_TINT, rods);
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308));
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}

// Half an 8-bit step of noise in the encoding the surface stores, so smooth gradients (fog, the
// night sky) don't band. Interleaved gradient noise: blue-noise-like without a noise texture.
fn dither(linear: vec3<f32>, pixel: vec2<f32>) -> vec3<f32> {
    let n = fract(52.9829189 * fract(dot(pixel, vec2f(0.06711056, 0.00583715))));
    return srgb_to_linear(saturate(linear_to_srgb(saturate(linear)) + (n - 0.5) / 255.0));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let hdr = textureSample(t_lit, s_color, in.uv).rgb;
    let mapped = dither(tonemap(see(hdr, in.uv)), in.position.xy);
    let debug = textureSample(t_debug, s_color, in.uv);
    return vec4<f32>(mix(mapped, debug.rgb, debug.a), 1.0);
}

// ── LUT baking ────────────────────────────────────────────────────────────────

// Mirrors `Grading` in present.rs.
struct Grading {
    // Linear sRGB white balance (von Kries in LMS), columns.
    white_balance: mat3x3<f32>,
    // x: saturation, y: contrast (a power on the AgX-encoded image, times `gamma`), zw: unused.
    look: vec4<f32>,
    // The look's ASC CDL on the AgX-encoded image: (c × gain + lift)^(gamma × contrast), rgb.
    gain: vec4<f32>,
    lift: vec4<f32>,
    gamma: vec4<f32>,
}

@group(1) @binding(0) var lut_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(1) var<uniform> grading: Grading;

// AgX (Troy Sobotka), as approximated by Benjamin Wrensch: an inset into a slightly desaturated
// working space, a log2 encoding over −12.47 … +4.03 stops around mid-grey, a sigmoid fitted by a
// polynomial, and an outset back. Highlights roll off toward white without the hue skews of a
// per-channel curve (saturated neon stays its colour as it gets brighter).
const AGX_MIN_EV: f32 = -12.47393;
const AGX_MAX_EV: f32 = 4.026069;

fn agx_contrast(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn agx(linear: vec3<f32>, g: Grading) -> vec3<f32> {
    let inset = mat3x3<f32>(
        vec3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3f(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3f(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let outset = mat3x3<f32>(
        vec3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3f(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3f(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    var c = inset * linear;
    c = (clamp(log2(max(c, vec3f(1e-10))), vec3f(AGX_MIN_EV), vec3f(AGX_MAX_EV)) - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV);
    c = agx_contrast(c);
    // The look: gain, lift and gamma (with contrast) per channel, then saturation around luma.
    c = pow(max(c * g.gain.rgb + g.lift.rgb, vec3f(0.0)), g.gamma.rgb * g.look.y);
    let luma = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    c = luma + g.look.x * (c - luma);
    // AgX's output is display-encoded (2.2); the sRGB surface encodes linear values itself.
    return pow(max(outset * c, vec3f(0.0)), vec3f(2.2));
}

@compute @workgroup_size(4, 4, 4)
fn cs_lut(@builtin(global_invocation_id) gid: vec3<u32>) {
    if any(gid >= vec3<u32>(u32(LUT_SIZE))) {
        return;
    }
    let shaped = vec3f(gid) / (LUT_SIZE - 1.0);
    let linear = exp2(shaped * (LUT_MAX_LOG2 - LUT_MIN_LOG2) + LUT_MIN_LOG2);
    textureStore(lut_out, gid, vec4f(agx(grading.white_balance * linear, grading), 1.0));
}
