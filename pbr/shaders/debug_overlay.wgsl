#import bvh
#import probes
#import camera

struct OverlayParams {
    bvh_leaves_only: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> bvh_nodes:    array<BvhNode>;
@group(0) @binding(1) var<uniform>       bvh_info:     BvhInfo;
@group(0) @binding(2) var<uniform>       camera:       CameraUniform;
@group(0) @binding(3) var<uniform>       probe_params: ProbeGridParams;
@group(0) @binding(4) var<uniform>       overlay:      OverlayParams;

// Everything here is drawn after `taa`, so the frame's jitter must come out or it shakes.
fn to_clip(world: vec3<f32>) -> vec4<f32> {
    let clip = camera.view_proj * vec4f(world, 1.0);
    return vec4f(clip.xy - camera.jitter.xy * clip.w, clip.zw);
}

// 12 box edges as pairs of corner indices.
// Corner bit encoding: bit0=X, bit1=Y, bit2=Z (0=min, 1=max).
const EDGE_CORNERS = array<u32, 24>(
    0u, 1u,   2u, 3u,   4u, 5u,   6u, 7u,   // 4 X-axis edges
    0u, 2u,   1u, 3u,   4u, 6u,   5u, 7u,   // 4 Y-axis edges
    0u, 4u,   1u, 5u,   2u, 6u,   3u, 7u,   // 4 Z-axis edges
);

// ── Editor grid ───────────────────────────────────────────────────────────────

fn grid_line(xz: vec2<f32>, cell_size: f32) -> f32 {
    let coord = xz / cell_size;
    let d = max(fwidth(coord), vec2<f32>(0.0001));
    // Lines closer than a few pixels fade out before they turn into moire.
    let line = (1.0 - min(abs(fract(coord - 0.5) - 0.5) / d, vec2f(1.0))) * (1.0 - smoothstep(vec2f(0.1), vec2f(0.4), d));
    return max(line.x, line.y);
}

struct GridVertOut {
    @builtin(position) pos: vec4<f32>,
    @location(0)       ndc: vec2<f32>,
}

@vertex
fn vs_grid(@builtin(vertex_index) vi: u32) -> GridVertOut {
    let uv  = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    let ndc = uv * 2.0 - 1.0;
    var out: GridVertOut;
    out.pos = vec4<f32>(ndc, 0.0, 1.0);
    out.ndc = ndc;
    return out;
}

@fragment
fn fs_grid(in: GridVertOut) -> @location(0) vec4<f32> {
    let cam_pos = camera.inv_view[3].xyz;
    let p_far_h = camera.inv_view_proj * vec4<f32>(in.ndc + camera.jitter.xy, 0.0, 1.0);
    let p_far   = p_far_h.xyz / p_far_h.w;
    let ray_dir = normalize(p_far - cam_pos);

    if abs(ray_dir.y) < 1e-5 { discard; }
    let t = -cam_pos.y / ray_dir.y;
    if t < 0.0 { discard; }

    let world = cam_pos + t * ray_dir;
    let dist  = t;

    // The render origin isn't on the 10 m lines.
    let xz   = world.xz + camera.origin.xz % 10.0;
    let a1   = grid_line(xz, 1.0);
    let a10  = grid_line(xz, 10.0);
    let fade = 1.0 - smoothstep(40.0, 100.0, dist);
    let alpha = max(a1 * 0.35, a10 * 0.75) * fade;

    if alpha < 0.01 { discard; }

    return vec4<f32>(0.55, 0.55, 0.55, alpha);
}

// ── BVH AABB lines ────────────────────────────────────────────────────────────

@vertex
fn vs_bvh(
    @builtin(vertex_index)   vi: u32,
    @builtin(instance_index) ii: u32,
) -> @builtin(position) vec4<f32> {
    // Emit degenerate geometry (behind near plane → clipped) for skipped nodes.
    let behind = vec4<f32>(0.0, 0.0, -1.0, 1.0);

    if bvh_info.enabled == 0u {
        return behind;
    }

    // The TLAS: a box per cell's static BLAS and per moving mesh.
    let node = bvh_nodes[ii];
    let is_leaf = (node.right_or_prim_count & 0x80000000u) != 0u;

    if overlay.bvh_leaves_only == 1u && !is_leaf {
        return behind;
    }

    let c = EDGE_CORNERS[vi];
    let corner = vec3<f32>(
        select(node.aabb_min.x, node.aabb_max.x, (c & 1u) != 0u),
        select(node.aabb_min.y, node.aabb_max.y, (c & 2u) != 0u),
        select(node.aabb_min.z, node.aabb_max.z, (c & 4u) != 0u),
    );
    return to_clip(corner);
}

@fragment
fn fs_bvh() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.5, 0.0, 1.0); // orange
}

// ── DDGI probe billboards ─────────────────────────────────────────────────────

const QUAD_OFFSETS = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
);

struct ProbeVertOut {
    @builtin(position) pos: vec4<f32>,
    @location(0)       uv:  vec2<f32>,
}

@vertex
fn vs_probe(
    @builtin(vertex_index)   vi: u32,
    @builtin(instance_index) ii: u32,
) -> ProbeVertOut {
    let dim = probe_params.grid_dim;
    let c = ii / probe_params.probe_count;
    let i = ii % probe_params.probe_count;
    let ix = i % dim.x;
    let iy = (i / dim.x) % dim.y;
    let iz = i / (dim.x * dim.y);
    let grid = probe_params.cascades[min(c, PROBE_CASCADES - 1u)];
    let probe_pos = grid.grid_origin
        + vec3<f32>(f32(ix), f32(iy), f32(iz)) * grid.probe_spacing;

    // Camera right and up from the inverse-view matrix columns.
    let right = camera.inv_view[0].xyz;
    let up    = camera.inv_view[1].xyz;

    // World-space radius, larger for coarser cascades.
    let size   = 0.15 * grid.probe_spacing / probe_params.cascades[0].probe_spacing;
    let offset = QUAD_OFFSETS[vi];
    let world_pos = probe_pos + right * offset.x * size + up * offset.y * size;

    var out: ProbeVertOut;
    out.pos = to_clip(world_pos);
    // Cascades not in use: outside the clip volume.
    out.pos = select(out.pos, vec4f(0.0, 0.0, -1.0, 1.0), c >= probe_params.cascade_count);
    out.uv  = offset;
    return out;
}

@fragment
fn fs_probe(in: ProbeVertOut) -> @location(0) vec4<f32> {
    let d = length(in.uv);
    if d > 1.0 { discard; }
    let shade = 1.0 - d * 0.4;
    return vec4<f32>(0.0, shade * 0.9, shade, 1.0); // cyan-green
}
