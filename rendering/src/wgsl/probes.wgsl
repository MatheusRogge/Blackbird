struct ProbeGridParams {
    grid_dim:               vec3<u32>,
    probe_count:            u32,
    grid_origin:            vec3<f32>,
    max_ray_distance:       f32,
    probe_spacing:          f32,
    rays_per_probe:         u32,
    irradiance_texel_size:  u32,
    visibility_texel_size:  u32,
    hysteresis:             f32,
    normal_bias:            f32,
    view_bias:              f32,
    indirect_intensity:     f32,
    cell_origin:            vec3<i32>,
    bounce:                 f32,
}

struct ProbeTraceFrame {
    frame_rotation: mat3x3<f32>,
    inv_view:       mat4x4<f32>,
    frame_index:    u32,
    // This frame traces the probes whose index ≡ phase (mod interval).
    phase:          u32,
    interval:       u32,
}

const PROBES_PER_ROW: u32 = 30u;
const PROBES_PER_COL: u32 = 29u;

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
