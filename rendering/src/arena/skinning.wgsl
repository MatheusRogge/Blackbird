// Linear blend skinning into the geometry arena's vertex buffer: one thread per vertex, one
// workgroup row per skinned mesh (`jobs[gid.y]`).

// Mirrors `SkinJob` in geometry.rs.
struct Job {
    // First vertex of the bind pose and of the mesh's own output range.
    src: u32,
    dst: u32,
    count: u32,
    // First `SkinWeights` and first joint matrix.
    weights: u32,
    matrices: u32,
    // First vertex of last frame's positions, for motion vectors; `fresh` (the first skinning)
    // makes the pose its own previous one.
    prev: u32,
    fresh: u32,
    _pad: u32,
}

// rendering::mesh::Vertex as floats: position 0–2, normal 3–5, color 6–8, uv 9–10, tangent 11–14.
const VERTEX_FLOATS: u32 = 15u;

@group(0) @binding(0) var<storage, read_write> vertices: array<f32>;
// rendering::mesh::SkinWeights as pairs: joints, then the weights' bits.
@group(0) @binding(1) var<storage, read> weights: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> matrices: array<mat4x4<f32>>;
@group(0) @binding(3) var<storage, read> jobs: array<Job>;

fn load3(base: u32) -> vec3<f32> {
    return vec3f(vertices[base], vertices[base + 1u], vertices[base + 2u]);
}

fn store3(base: u32, v: vec3<f32>) {
    vertices[base] = v.x;
    vertices[base + 1u] = v.y;
    vertices[base + 2u] = v.z;
}

// Missing normals are zero and stay so.
fn safe_normalize(v: vec3<f32>) -> vec3<f32> {
    let len = length(v);
    return select(vec3f(0.0), v / len, len > 1e-12);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let job = jobs[gid.y];
    let i = gid.x;
    if i >= job.count {
        return;
    }
    let joints = weights[(job.weights + i) * 2u];
    let w = bitcast<vec4<f32>>(weights[(job.weights + i) * 2u + 1u]);
    let m = matrices[job.matrices + joints.x] * w.x
        + matrices[job.matrices + joints.y] * w.y
        + matrices[job.matrices + joints.z] * w.z
        + matrices[job.matrices + joints.w] * w.w;

    let src = (job.src + i) * VERTEX_FLOATS;
    let dst = (job.dst + i) * VERTEX_FLOATS;
    let posed = (m * vec4f(load3(src), 1.0)).xyz;
    // Each thread owns its vertex, so last frame's position is read before it is overwritten.
    store3((job.prev + i) * VERTEX_FLOATS, select(load3(dst), posed, job.fresh != 0u));
    store3(dst, posed);
    // The blended matrix, not its inverse transpose: joints rarely scale non-uniformly.
    store3(dst + 3u, safe_normalize((m * vec4f(load3(src + 3u), 0.0)).xyz));
    for (var k = 6u; k < 11u; k++) {
        vertices[dst + k] = vertices[src + k];
    }
    store3(dst + 11u, safe_normalize((m * vec4f(load3(src + 11u), 0.0)).xyz));
    vertices[dst + 14u] = vertices[src + 14u];
}
