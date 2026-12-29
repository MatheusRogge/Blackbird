#import ocean
#import math

// The sea's waves (rendering::pass::ocean_sim; Tessendorf 2001): a wind-driven spectrum, built when
// it changes, is moved to this frame's time and turned into displacement and slope textures by an
// inverse FFT per cascade.

@group(0) @binding(0) var<uniform> ocean: OceanParams;
// Per wave vector k: h0(k) in xy, the conjugate of h0(−k) in zw.
@group(0) @binding(1) var<storage, read_write> spectrum: array<vec4<f32>>;
// Eight real signals as four complex ones, in place: wave vectors going in, metres coming out.
@group(0) @binding(2) var<storage, read_write> signals: array<array<vec4<f32>, 2>>;
// xyz: metres the surface at a point moves by.
@group(0) @binding(3) var displacement_out: texture_storage_2d_array<rgba16float, write>;
// xy: the surface's slope along x and z; zw: their squares, which the mips average apart from the
// slopes so that what a pixel can't resolve is known (their variance).
@group(0) @binding(4) var slope_out: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(5) var displacement_in: texture_2d_array<f32>;
@group(0) @binding(6) var slope_in: texture_2d_array<f32>;
// x: how far the surface is folded here, or lately was (`folded`); y: its square, for the mips.
@group(0) @binding(7) var foam_out: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(8) var foam_in: texture_2d_array<f32>;
// Per texel, 0 (level or stretched) and up: 1 is a surface squeezed to nothing. Kept across frames.
@group(0) @binding(9) var<storage, read_write> folded: array<f32>;

const GRAVITY: f32 = 9.81;
// Water's surface tension over its density: what drives the finest ripples.
const TENSION: f32 = 7.4e-5;
// Seconds after which the waves repeat, as the clock wraps.
const REPEAT: f32 = 3600.0;
const PEAK_ENHANCEMENT: f32 = 3.3;

fn signal_index(cell: vec2<u32>, cascade: u32) -> u32 {
    return (cascade * ocean.size + cell.y) * ocean.size + cell.x;
}

// The signed wave numbers of an FFT cell: its upper half stands for the negative ones.
fn wave_cell(cell: vec2<u32>) -> vec2<i32> {
    let n = vec2<i32>(cell);
    let size = i32(ocean.size);
    return select(n, n - size, n >= vec2<i32>(size / 2));
}

fn wave_vector(n: vec2<i32>, cascade: u32) -> vec2<f32> {
    return vec2f(n) * (2.0 * PI / ocean.lengths[cascade]);
}

fn angular_frequency(k: f32) -> f32 {
    return sqrt(GRAVITY * k + TENSION * k * k * k);
}

// Two independent normal deviates.
fn gaussian(n: vec2<i32>, cascade: u32) -> vec2<f32> {
    let u = vec2f(pcg3d(vec3u(vec2<u32>(n + 4096), cascade)).xy >> vec2u(8u)) / 16777216.0;
    let angle = 2.0 * PI * u.y;
    return sqrt(-2.0 * log(max(u.x, 1e-7))) * vec2f(cos(angle), sin(angle));
}

// JONSWAP: the energy at angular frequency `w` in a sea the wind has blown over for a given fetch.
fn jonswap(w: f32) -> f32 {
    let peak = ocean.wind.z;
    let width = select(0.07, 0.09, w > peak);
    let d = (w - peak) / (width * peak);
    let fall = peak / w;
    let energy = ocean.wind.w * GRAVITY * GRAVITY / (w * w * w * w * w) * exp(-1.25 * fall * fall * fall * fall);
    return energy * pow(PEAK_ENHANCEMENT, exp(-0.5 * d * d));
}

// The energy of the swell from afar: near one frequency, `angle` off its way.
fn far_swell(w: f32, angle: f32) -> f32 {
    let width = 0.17 * ocean.far.w;
    let d = (w - ocean.far.w) / width;
    let a = angle / 0.22;
    return ocean.far.z * ocean.far.z / 16.0 * exp(-0.5 * (d * d + a * a)) / (2.0 * PI * width * 0.22);
}

// The share of the energy at `w` going `angle` off the wind (Donelan-Banner 1985): waves near the
// peak keep to the wind, shorter ones spread. Swell narrows the long ones further.
fn spread(w: f32, angle: f32) -> f32 {
    let r = w / ocean.wind.z;
    var narrow = 2.28 * pow(max(r, 0.95), -1.3);
    if r < 0.95 {
        narrow = 2.61 * pow(max(r, 0.56), 1.3);
    } else if r > 1.6 {
        narrow = pow(10.0, -0.4 + 0.8393 * exp(-1.134 * log(r)));
    }
    narrow *= 1.0 + 3.0 * ocean.swell / max(r * r, 1.0);
    let c = cosh(min(narrow * angle, 40.0));
    return narrow / (2.0 * tanh(narrow * PI)) / (c * c);
}

fn amplitude(n: vec2<i32>, cascade: u32) -> vec2<f32> {
    let k = wave_vector(n, cascade);
    let len = length(k);
    if len <= 0.0 || len < ocean.band_low[cascade] || len >= ocean.band_high[cascade] {
        return vec2f(0.0);
    }
    let w = angular_frequency(len);
    let dw_dk = (GRAVITY + 3.0 * TENSION * len * len) / (2.0 * w);
    // On a coast the longer waves of the wind's own sea have turned toward it with the swell.
    let turned = ocean.far.xy + (ocean.wind.xy - ocean.far.xy) * smoothstep(1.3, 2.8, w / ocean.wind.z);
    let angle = acos(clamp(dot(k / len, turned / max(length(turned), 1e-3)), -1.0, 1.0));
    let off = acos(clamp(dot(k / len, ocean.far.xy), -1.0, 1.0));
    let step = 2.0 * PI / ocean.lengths[cascade];
    return gaussian(n, cascade) * (0.5 * step * sqrt((jonswap(w) * spread(w, angle) + far_swell(w, off)) * dw_dk / len));
}

@compute @workgroup_size(8, 8, 1)
fn cs_spectrum(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = wave_cell(id.xy);
    let back = amplitude(-n, id.z);
    spectrum[signal_index(id.xy, id.z)] = vec4f(amplitude(n, id.z), back.x, -back.y);
}

fn times_i(z: vec2<f32>) -> vec2<f32> {
    return vec2f(-z.y, z.x);
}

@compute @workgroup_size(8, 8, 1)
fn cs_animate(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = signal_index(id.xy, id.z);
    let h0 = spectrum[index];
    let k = wave_vector(wave_cell(id.xy), id.z);
    let len = length(k);
    if len <= 0.0 {
        signals[index] = array<vec4<f32>, 2>(vec4f(0.0), vec4f(0.0));
        return;
    }
    // Whole turns in REPEAT, so the waves are where they started as the clock wraps.
    let turns = round(angular_frequency(len) * REPEAT / (2.0 * PI));
    let phase = 2.0 * PI * fract(turns * (ocean.time / REPEAT));
    let e = vec2f(cos(phase), sin(phase));
    let h = vec2f(h0.x * e.x + h0.y * e.y, h0.y * e.x - h0.x * e.y) + vec2f(h0.z * e.x - h0.w * e.y, h0.w * e.x + h0.z * e.y);

    // Real signals a and b travel as a + i b.
    let d = k / len;
    let ih = times_i(h);
    let move_x = ih * d.x;
    let move_z = ih * d.y;
    signals[index] = array<vec4<f32>, 2>(
        vec4f(move_x + ih, move_z + times_i(-h * (k.x * d.y))),
        vec4f(ih * k.x + times_i(ih * k.y), -h * (k.x * d.x) + times_i(-h * (k.y * d.y))),
    );
}

// 0: along x, 1: along z.
override AXIS: u32 = 0u;

const LINE: u32 = 256u;
// A line, twice: each stage reads one half and writes the other.
var<workgroup> line: array<array<vec4<f32>, 2>, 512>;

fn rotate(z: vec4<f32>, w: vec2<f32>) -> vec4<f32> {
    return vec4f(z.x * w.x - z.y * w.y, z.x * w.y + z.y * w.x, z.z * w.x - z.w * w.y, z.z * w.y + z.w * w.x);
}

// Inverse FFT of 256 / size lines per group, each invocation making one output per stage.
@compute @workgroup_size(256)
fn cs_fft(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) local: u32) {
    let size = ocean.size;
    let stages = firstTrailingBit(size);
    let i = local % size;
    let base = local - i;
    let row = group.x * (LINE / size) + local / size;
    let cascade = row / size;
    let cell = select(vec2u(i, row % size), vec2u(row % size, i), AXIS == 1u);
    let index = signal_index(cell, cascade);

    line[base + (reverseBits(i) >> (32u - stages))] = signals[index];
    var src = 0u;
    for (var s = 0u; s < stages; s++) {
        workgroupBarrier();
        let half = 1u << s;
        let low = line[src + base + (i & ~half)];
        let high = line[src + base + (i | half)];
        let angle = PI * f32(i & (half - 1u)) / f32(half);
        let w = vec2f(cos(angle), sin(angle)) * select(1.0, -1.0, (i & half) != 0u);
        src = LINE - src;
        line[src + local] = array<vec4<f32>, 2>(low[0] + rotate(high[0], w), low[1] + rotate(high[1], w));
    }
    workgroupBarrier();
    signals[index] = line[src + local];
}

@compute @workgroup_size(8, 8, 1)
fn cs_assemble(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = signal_index(id.xy, id.z);
    let s = signals[index];
    let chop = ocean.choppiness;
    textureStore(displacement_out, id.xy, id.z, vec4f(chop * s[0].x, s[0].y, chop * s[0].z, 0.0));
    // The surface is stretched or squeezed where its points move apart or together.
    let slope = s[1].xy / max(1.0 + chop * s[1].zw, vec2f(0.3));
    textureStore(slope_out, id.xy, id.z, vec4f(slope, slope * slope));

    let area = (1.0 + chop * s[1].z) * (1.0 + chop * s[1].w) - chop * chop * s[0].w * s[0].w;
    let fold = max(folded[index] * ocean.foam.z, 1.0 - area);
    folded[index] = fold;
    textureStore(foam_out, id.xy, id.z, vec4f(fold, fold * fold, 0.0, 0.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_downsample(@builtin(global_invocation_id) id: vec3<u32>) {
    var displacement = vec4f(0.0);
    var slope = vec4f(0.0);
    var foam = vec4f(0.0);
    for (var i = 0u; i < 4u; i++) {
        let texel = id.xy * 2u + vec2u(i & 1u, i >> 1u);
        displacement += textureLoad(displacement_in, texel, id.z, 0);
        slope += textureLoad(slope_in, texel, id.z, 0);
        foam += textureLoad(foam_in, texel, id.z, 0);
    }
    textureStore(displacement_out, id.xy, id.z, displacement * 0.25);
    textureStore(slope_out, id.xy, id.z, slope * 0.25);
    textureStore(foam_out, id.xy, id.z, foam * 0.25);
}

// How far `p` is from the walls between the bubbles of a pattern of one per cell: 0 on them.
fn foam_bubbles(p: vec2<f32>, period: i32) -> f32 {
    let cell = floor(p);
    var near = vec2f(8.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let o = vec2<i32>(x, y);
            let id = (vec2<i32>(cell) + o + period) % period;
            let at = cell + vec2f(o) + vec2f(pcg3d(vec3u(vec2<u32>(id), u32(period))).xy >> vec2u(8u)) / 16777216.0;
            let d = distance(p, at);
            near = select(vec2f(near.x, min(near.y, d)), vec2f(d, near.x), d < near.x);
        }
    }
    return near.y - near.x;
}

// The foam's pattern, OCEAN_FOAM_PERIOD cells across: how far each point is from the walls between
// its bubbles, large and small ones together. Every mip is averaged from the pattern itself.
@compute @workgroup_size(8, 8, 1)
fn cs_foam_pattern(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(foam_out);
    if any(id.xy >= size) { return; }
    var walls = 0.0;
    for (var i = 0u; i < 16u; i++) {
        var p = (vec2f(id.xy) + (vec2f(f32(i % 4u), f32(i / 4u)) + 0.5) * 0.25) / vec2f(size) * f32(OCEAN_FOAM_PERIOD);
        // Bent out of its rows and rounded cells.
        p += 0.35 * sin(p.yx * vec2f(6.0, 3.0) * (2.0 * PI / f32(OCEAN_FOAM_PERIOD)));
        walls += 0.6 * foam_bubbles(p, OCEAN_FOAM_PERIOD) + 0.4 * foam_bubbles(p * 4.0, OCEAN_FOAM_PERIOD * 4);
    }
    textureStore(foam_out, id.xy, 0, vec4f(walls / 16.0, 0.0, 0.0, 0.0));
}
