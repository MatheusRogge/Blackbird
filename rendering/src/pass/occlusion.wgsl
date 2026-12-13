// Two-pass Hi-Z occlusion culling of the G-buffer's meshes (rendering::pass::occlusion). The first
// pass draws the meshes visible last frame; the second tests every mesh against a pyramid of the
// depth they left and draws the ones that turned visible, keeping `visible` for the next frame.

#import camera

// Mirrors rendering::pass::occlusion::GpuMesh. Bounds are origin-relative world space.
struct Mesh {
    min: vec3f,
    instance: u32,
    max: vec3f,
    group: u32,
}

// Mirrors rendering::pass::occlusion::GpuGroup: meshes sharing a bucket (pipeline and material)
// and geometry, drawn instanced. Its draw command is the one at its index.
struct Group {
    index_count: u32,
    first_index: u32,
    base_vertex: i32,
    // Where the group's instance ids start.
    offset: u32,
}

// Mirrors rendering::pass::occlusion::Params.
struct Params {
    meshes: u32,
    groups: u32,
    hiz_levels: u32,
    _pad: u32,
    // The depth's size, in pixels.
    depth_size: vec2u,
    _pad2: vec2u,
}

// wgpu::util::DrawIndexedIndirectArgs.
struct DrawArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

// 0: draw what was visible last frame. 1: test everything against the Hi-Z, draw what wasn't drawn.
override PHASE: u32 = 0u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<uniform> camera: CameraUniform;
@group(0) @binding(2) var<storage, read> meshes: array<Mesh>;
@group(0) @binding(3) var<storage, read> groups: array<Group>;
// Meshes drawn per group; cleared before each phase.
@group(0) @binding(4) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> instance_ids: array<u32>;
@group(0) @binding(6) var<storage, read_write> draws: array<DrawArgs>;
// Per instance slot: 1 if the mesh passed the last second phase.
@group(0) @binding(7) var<storage, read_write> visible: array<u32>;
// Reversed-Z, each texel the farthest (minimum) depth of the pixels it covers; level 0 is half the
// depth's size.
@group(0) @binding(8) var hiz: texture_2d<f32>;

// Whether the box is behind the depth in the Hi-Z everywhere it covers on screen.
fn occluded(lo_ws: vec3f, hi_ws: vec3f) -> bool {
    var lo = vec2f(1.0);
    var hi = vec2f(-1.0);
    var nearest = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let corner = select(lo_ws, hi_ws, vec3<bool>((i & 1u) != 0u, (i & 2u) != 0u, (i & 4u) != 0u));
        let clip = camera.view_proj * vec4f(corner, 1.0);
        // Reaching behind the camera: the screen rect is unbounded.
        if clip.w <= 1e-4 {
            return false;
        }
        let ndc = clip.xyz / clip.w;
        lo = min(lo, ndc.xy);
        hi = max(hi, ndc.xy);
        nearest = max(nearest, ndc.z);
    }
    let dims = vec2f(params.depth_size);
    // NDC y is up, texels run down.
    let uv_lo = clamp(vec2f(lo.x, -hi.y) * 0.5 + 0.5, vec2f(0.0), vec2f(1.0));
    let uv_hi = clamp(vec2f(hi.x, -lo.y) * 0.5 + 0.5, vec2f(0.0), vec2f(1.0));
    let p0 = vec2u(min(uv_lo * dims, dims - 1.0));
    let p1 = vec2u(min(uv_hi * dims, dims - 1.0));
    // The level where the rect spans at most two texels a side. Texel i of level l covers pixels
    // i·2^(l+1) onwards (the last one also the leftovers of odd sizes), so pixel p is in texel
    // p >> (l + 1), and a span of up to 2^(l+1) pixels reaches two texels at most.
    let span = max(p1.x - p0.x, p1.y - p0.y);
    let level = min(select(firstLeadingBit(span - 1u), 0u, span <= 2u), params.hiz_levels - 1u);
    let last = textureDimensions(hiz, level) - 1u;
    let a = min(p0 >> vec2u(level + 1u), last);
    let b = min(p1 >> vec2u(level + 1u), last);
    let farthest = min(
        min(textureLoad(hiz, a, level).r, textureLoad(hiz, vec2u(b.x, a.y), level).r),
        min(textureLoad(hiz, vec2u(a.x, b.y), level).r, textureLoad(hiz, b, level).r),
    );
    return nearest < farthest;
}

@compute @workgroup_size(64)
fn cs_cull(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= params.meshes {
        return;
    }
    let mesh = meshes[id.x];
    let was_visible = visible[mesh.instance] != 0u;
    if PHASE == 0u {
        if !was_visible {
            return;
        }
    } else {
        let now_visible = !occluded(mesh.min, mesh.max);
        visible[mesh.instance] = u32(now_visible);
        if !now_visible || was_visible {
            return;
        }
    }
    let n = atomicAdd(&counts[mesh.group], 1u);
    instance_ids[groups[mesh.group].offset + n] = mesh.instance;
}

// Every group keeps its own slot (an empty one draws no instances), so draws run in the CPU's
// order: compacting them with an atomic shuffled them every frame, and the overdraw with them.
@compute @workgroup_size(64)
fn cs_commands(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= params.groups {
        return;
    }
    let group = groups[id.x];
    draws[id.x] = DrawArgs(group.index_count, atomicLoad(&counts[id.x]), group.first_index, group.base_vertex, group.offset);
}

// The Hi-Z pyramid, a fullscreen triangle per level.

// Each pipeline's layout is derived from what its entry points use: fs_first binds t_depth only.
@group(0) @binding(0) var t_source: texture_2d<f32>;
@group(0) @binding(1) var t_depth: texture_depth_2d;

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

// How many texels the 2×2 footprint of `pos` takes from a level `src` texels big, less one: at an
// odd size the last row / column also takes the extra texel, so every texel is covered.
fn footprint(pos: vec2<f32>, src: vec2<i32>) -> vec2<i32> {
    let dst = max(src / 2, vec2<i32>(1));
    return vec2<i32>(
        select(1, 2, (src.x & 1) == 1 && i32(pos.x) == dst.x - 1),
        select(1, 2, (src.y & 1) == 1 && i32(pos.y) == dst.y - 1),
    );
}

// Level 0: the min of the depth's texels under each.
@fragment
fn fs_first(@builtin(position) pos: vec4<f32>) -> @location(0) f32 {
    let last = vec2<i32>(textureDimensions(t_depth)) - 1;
    let extra = footprint(pos.xy, last + 1);
    var d = 1.0;
    for (var y = 0; y <= extra.y; y++) {
        for (var x = 0; x <= extra.x; x++) {
            d = min(d, textureLoad(t_depth, min(vec2<i32>(pos.xy) * 2 + vec2<i32>(x, y), last), 0));
        }
    }
    return d;
}

@fragment
fn fs_reduce(@builtin(position) pos: vec4<f32>) -> @location(0) f32 {
    let last = vec2<i32>(textureDimensions(t_source)) - 1;
    let extra = footprint(pos.xy, last + 1);
    var d = 1.0;
    for (var y = 0; y <= extra.y; y++) {
        for (var x = 0; x <= extra.x; x++) {
            d = min(d, textureLoad(t_source, min(vec2<i32>(pos.xy) * 2 + vec2<i32>(x, y), last), 0).r);
        }
    }
    return d;
}
