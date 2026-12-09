// Mirrors rendering::bvh::BvhNode / GpuTriangle / BvhInfo.
struct BvhNode {
    aabb_min:            vec3<f32>,
    left_or_first_prim:  u32,
    aabb_max:            vec3<f32>,
    right_or_prim_count: u32,
}

struct BvhInfo {
    node_count: u32,
    tri_count:  u32,
    enabled:    u32,
    static_root: u32,
}

struct BvhTriangle {
    v0: vec3<f32>, albedo_metallic: u32,
    v1: vec3<f32>, roughness_coverage: u32,
    v2: vec3<f32>, emissive: u32,
}

// Mirrors rendering::bvh::BvhInstance.
struct BvhInstance {
    world_to_local: array<vec4<f32>, 3>,
    blas_root:      u32,
    _pad0: u32, _pad1: u32, _pad2: u32,
}

// A world-space point or direction in an instance's space.
fn instance_point(inst: BvhInstance, p: vec3<f32>) -> vec3<f32> {
    let q = vec4f(p, 1.0);
    return vec3f(dot(inst.world_to_local[0], q), dot(inst.world_to_local[1], q), dot(inst.world_to_local[2], q));
}

fn instance_dir(inst: BvhInstance, d: vec3<f32>) -> vec3<f32> {
    return vec3f(dot(inst.world_to_local[0].xyz, d), dot(inst.world_to_local[1].xyz, d), dot(inst.world_to_local[2].xyz, d));
}

// A local normal in world space: the transpose of world_to_local (the inverse transpose of the
// mesh transform), which keeps front faces facing out under mirroring.
fn instance_normal(inst: BvhInstance, n: vec3<f32>) -> vec3<f32> {
    return inst.world_to_local[0].xyz * n.x + inst.world_to_local[1].xyz * n.y + inst.world_to_local[2].xyz * n.z;
}
