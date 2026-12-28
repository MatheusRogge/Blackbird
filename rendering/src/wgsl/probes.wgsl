// One grid of probes; the cascades share `grid_dim` and nest, each `CASCADE_RATIO` times as
// spread out as the one before (rendering::pass::probe_atlas).
struct ProbeCascade {
    grid_origin:      vec3<f32>,
    probe_spacing:    f32,
    cell_origin:      vec3<i32>,
    max_ray_distance: f32,
    // The box, in cells from `grid_origin`, that the grid lights (rendering::pass::probe_atlas's
    // `Placement::lit`).
    lit_min:          vec3<f32>,
    _pad0:            f32,
    lit_max:          vec3<f32>,
    _pad1:            f32,
}

struct ProbeGridParams {
    grid_dim:               vec3<u32>,
    // Per cascade; cascade c's probes are atlas slots c·probe_count onwards.
    probe_count:            u32,
    rays_per_probe:         u32,
    irradiance_texel_size:  u32,
    visibility_texel_size:  u32,
    hysteresis:             f32,
    normal_bias:            f32,
    view_bias:              f32,
    indirect_intensity:     f32,
    bounce:                 f32,
    // Cascades in use: the ones past a cascade that covers the whole scene are left out.
    cascade_count:          u32,
    _pad0:                  u32,
    _pad1:                  u32,
    _pad2:                  u32,
    cascades:               array<ProbeCascade, 4>,
}

struct ProbeTraceFrame {
    frame_rotation: mat3x3<f32>,
    inv_view:       mat4x4<f32>,
    frame_index:    u32,
    // Cascade c traces the probes whose index ≡ phase (mod interval · 4^c).
    phase:          u32,
    interval:       u32,
}

const PROBE_CASCADES: u32 = 4u;
const PROBES_PER_ROW: u32 = 30u;
const PROBES_PER_COL: u32 = 116u;
const NO_PROBE: u32 = 0xffffffffu;

// How often cascade c updates, in frames: each coarser cascade 4× less often than the one before.
fn cascade_interval(interval: u32, c: u32) -> u32 {
    return interval << (2u * c);
}

// The probe (cascade · probe_count + index in its grid) that dispatch row `y` traces or updates
// this frame, or NO_PROBE. Rows run through the active cascades in turn (ProbeSlice::rows).
fn slice_probe(y: u32, probe_count: u32, cascade_count: u32, interval: u32, phase: u32) -> u32 {
    var row = y;
    for (var c = 0u; c < cascade_count; c++) {
        let every = cascade_interval(interval, c);
        let rows = (probe_count + every - 1u) / every;
        if row < rows {
            let local = row * every + phase % every;
            return select(NO_PROBE, c * probe_count + local, local < probe_count);
        }
        row -= rows;
    }
    return NO_PROBE;
}

fn chebyshev_weight(mean_d: f32, mean_d2: f32, dist: f32) -> f32 {
    if dist <= mean_d { return 1.0; }
    let variance = max(mean_d2 - mean_d * mean_d, 1e-6);
    let d = dist - mean_d;
    return variance / (variance + d * d);
}

// A probe's weight before trilinear, as in RTXGI. `vis` is the probe's distance moments toward
// the biased point, `probe_dist` the distance to it.
fn probe_weight(pos_ws: vec3<f32>, N_ws: vec3<f32>, probe_ws: vec3<f32>, vis: vec2<f32>, probe_dist: f32) -> f32 {
    let to_probe = probe_ws - pos_ws;
    // Wrap shading: probes behind the surface fade out without a hard cut-off.
    let wrap = (dot(to_probe / max(length(to_probe), 1e-4), N_ws) + 1.0) * 0.5;
    var w = (wrap * wrap + 0.2) * max(chebyshev_weight(vis.r, vis.g, probe_dist), 0.05);
    w = max(w, 1e-6);
    // Crush small weights, so light leaking from probes behind walls fades out.
    if w < 0.2 { w *= w * w / 0.04; }
    return w;
}

// How far `p` (in cells of `grid`) is inside the box it lights, in cells: negative outside.
fn grid_inset(p: vec3<f32>, grid: ProbeCascade) -> f32 {
    let inside = min(p - grid.lit_min, grid.lit_max - p);
    return min(min(inside.x, inside.y), inside.z);
}

fn octahedral_encode(n: vec3<f32>) -> vec2<f32> {
    let l1 = abs(n.x) + abs(n.y) + abs(n.z);
    var p = n.xy / l1;
    if n.z < 0.0 {
        let sp = 1.0 - abs(p.yx);
        p = vec2f(
            select(-sp.x, sp.x, p.x >= 0.0),
            select(-sp.y, sp.y, p.y >= 0.0),
        );
    }
    return p * 0.5 + 0.5;
}
