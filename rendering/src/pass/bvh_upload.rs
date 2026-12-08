use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Instant;

use bytemuck::bytes_of;
use engine_core::world::World;
use ultraviolet::{Mat4, Vec3};

use engine_core::entity::EntityKey;

use crate::{
    arena::BufferRange,
    bounds::Aabb,
    bvh::{self, BvhInfo, BvhInstance, BvhNode, GpuTriangle, LEAF_FLAG, MAX_BVH_INSTANCES, MAX_BVH_NODES, MAX_BVH_TRIS, TLAS_NODES, pack_emissive},
    graph::{NodeId, RenderGraph},
    light::emissive::SharedEmissiveLights,
    mesh::{Mesh, Vertex},
    pass::{Pass, PassContext, PassDesc},
    resource::{ResourceDescriptor, ResourceId},
    texture::TextureAsset,
};

/// Frames a mesh that moved must stay still before it goes back into the static BLAS.
const SETTLE_FRAMES: u32 = 120;

const NODE_SIZE: u64 = std::mem::size_of::<BvhNode>() as u64;
const TRI_SIZE: u64 = std::mem::size_of::<GpuTriangle>() as u64;

type Geometry = (Arc<[Vertex]>, Arc<[u32]>);
type TextureMeans = HashMap<(u64, bool), [f32; 4]>;

/// Arcs are held, not just compared by address, so a freed address can't be reused by other geometry.
fn geometry_of(mesh: &Mesh) -> Geometry {
    (Arc::clone(&mesh.vertices), Arc::clone(&mesh.indices))
}

fn same_geometry(geometry: &Geometry, mesh: &Mesh) -> bool {
    Arc::ptr_eq(&geometry.0, &mesh.vertices) && Arc::ptr_eq(&geometry.1, &mesh.indices)
}

/// A BLAS, kept on the CPU for re-uploads when the buffers are compacted.
struct Blas {
    nodes: Vec<BvhNode>,
    triangles: Vec<GpuTriangle>,
    bounds: Aabb,
    /// First node (after `TLAS_NODES`) and triangle in the buffers; `None` until placed.
    placed: Option<(u32, u32)>,
}

impl Blas {
    fn new(built: bvh::BvhBuild) -> Self {
        let bounds = built.nodes.first().map_or(Aabb::empty(), |root| Aabb { min: Vec3::from(root.aabb_min), max: Vec3::from(root.aabb_max) });
        Self { nodes: built.nodes, triangles: built.triangles, bounds, placed: None }
    }

    fn root(&self) -> Option<u32> {
        self.placed.filter(|_| !self.triangles.is_empty()).map(|(first_node, _)| TLAS_NODES as u32 + first_node)
    }
}

/// A mesh that moved, traced through its own BLAS (local space) while the static one doesn't
/// hold it where it is.
struct Own {
    geometry: Geometry,
    emissive: u32,
    blas: Blas,
}

struct Tracked {
    transform: Mat4,
    geometry: Geometry,
    still_frames: u32,
    emissive: u32,
    /// The frame it was last seen in, to drop meshes that went.
    seen: u64,
    own: Option<Own>,
}

/// A mesh in the static BLAS, as it was built.
struct StaticMember {
    transform: Mat4,
    geometry: Geometry,
    emissive: u32,
    /// Its triangles' indices in the static BLAS.
    triangles: Vec<u32>,
}

/// Every still mesh, merged in world space: tracing it costs what a flat BVH does, which a TLAS
/// over overlapping per-mesh BLASes didn't (the corridor's `reflection_trace` 4.4 → 7.0 ms).
struct StaticBlas {
    blas: Blas,
    members: HashMap<EntityKey, StaticMember>,
}

/// A TLAS entry: a placed BLAS, its local bounds and its local-to-world transform.
#[derive(Clone, Copy, PartialEq)]
struct Instance {
    root: u32,
    bounds: Aabb,
    transform: Mat4,
}

/// Snapshots of the still meshes (with their packed emissive) for the `bvh_build` thread.
struct StaticRequest(Vec<(EntityKey, Mesh, u32)>);

pub struct BvhOutputs {
    pub nodes_id: ResourceId,
    pub tris_id: ResourceId,
    pub info_id: ResourceId,
    pub instances_id: ResourceId,
    /// Nodes of the static BLAS, which the debug overlay draws from `BvhInfo::static_root`.
    pub node_count: Arc<AtomicU32>,
    /// Whether the TLAS has any instance to trace.
    pub ready: Arc<AtomicBool>,
}

pub struct BvhUploadPass {
    node_id: Option<NodeId>,
    nodes_id: ResourceId,
    tris_id: ResourceId,
    info_id: ResourceId,
    instances_id: ResourceId,
    tracked: HashMap<EntityKey, Tracked>,
    frame: u64,
    static_blas: Option<StaticBlas>,
    /// Whether the set of still meshes changed since the last request to the builder.
    still_changed: bool,
    /// A static build was requested and hasn't arrived.
    awaiting_build: bool,
    requests: Sender<StaticRequest>,
    /// In a mutex only because passes must be `Sync`: the render thread alone takes from it.
    builds: Mutex<Receiver<StaticBlas>>,
    /// Next free BLAS node (relative to `TLAS_NODES`) and triangle in the buffers.
    cursor: (u32, u32),
    /// The uploaded TLAS and its instances.
    tlas: Option<(bvh::Tree, Vec<Instance>)>,
    node_count: Arc<AtomicU32>,
    ready: Arc<AtomicBool>,
    /// `TextureAsset::mean` per (`TextureAsset::id`, sRGB) for emissives and own BLASes.
    texture_means: TextureMeans,
    emissive_lights: SharedEmissiveLights,
}

fn pack_unorm4x8(v: [f32; 4]) -> u32 {
    v.iter()
        .enumerate()
        .map(|(i, c)| ((c.clamp(0.0, 1.0) * 255.0).round() as u32) << (8 * i))
        .sum()
}

impl BvhUploadPass {
    pub fn new(graph: &mut RenderGraph, emissive_lights: SharedEmissiveLights) -> (Self, BvhOutputs) {
        let nodes_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: (TLAS_NODES + MAX_BVH_NODES) * NODE_SIZE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let tris_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: MAX_BVH_TRIS * TRI_SIZE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let info_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: std::mem::size_of::<BvhInfo>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let instances_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: MAX_BVH_INSTANCES * std::mem::size_of::<BvhInstance>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let (requests, builds) = spawn_builder();
        let node_count = Arc::new(AtomicU32::new(0));
        let ready = Arc::new(AtomicBool::new(false));
        let outputs = BvhOutputs { nodes_id, tris_id, info_id, instances_id, node_count: Arc::clone(&node_count), ready: Arc::clone(&ready) };
        (
            Self {
                node_id: None,
                nodes_id,
                tris_id,
                info_id,
                instances_id,
                tracked: HashMap::new(),
                frame: 0,
                static_blas: None,
                still_changed: false,
                awaiting_build: false,
                requests,
                builds: Mutex::new(builds),
                cursor: (0, 0),
                tlas: None,
                node_count,
                ready,
                texture_means: HashMap::new(),
                emissive_lights,
            },
            outputs,
        )
    }
}

impl PassDesc for BvhUploadPass {
    fn name(&self) -> &'static str {
        "bvh_upload"
    }

    fn reads(&self) -> Vec<ResourceId> {
        vec![]
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![self.nodes_id, self.tris_id, self.info_id, self.instances_id]
    }
}

impl Pass for BvhUploadPass {
    fn bind_node_id(&mut self, node_id: NodeId) {
        self.node_id = Some(node_id);
    }

    fn execute(
        &mut self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _encoder: &mut wgpu::CommandEncoder,
        ctx: &PassContext<'_>,
        world: &World,
    ) {
        let Some(&nodes_buf) = ctx.buffers.get(&self.nodes_id) else { return };
        let Some(&tris_buf) = ctx.buffers.get(&self.tris_id) else { return };
        let Some(&info_buf) = ctx.buffers.get(&self.info_id) else { return };
        let Some(&instances_buf) = ctx.buffers.get(&self.instances_id) else { return };

        self.frame += 1;
        let frame = self.frame;
        let emitters = self.emissive_lights.read().expect("emissive lights poisoned").clone();
        // Blended surfaces would block GI rays as if they were solid. Skinned meshes would be
        // traced in their bind pose: they wait for BLAS refits.
        let handles: Vec<_> =
            world.get_entity_handles::<Mesh>().into_iter().filter(|h| !h.entity.is_blended() && h.entity.skin.is_none()).collect();

        // New meshes count as still: they wait for the static build, as the flat BVH's did.
        let mut emissive_changed = Vec::new();
        for handle in &handles {
            let mesh = handle.entity;
            let emissive = emissive_of(handle.id, mesh, &emitters, &mut self.texture_means);
            let tracked = self.tracked.entry(handle.id).or_insert_with(|| {
                self.still_changed = true;
                Tracked {
                    transform: mesh.transform,
                    geometry: geometry_of(mesh),
                    still_frames: SETTLE_FRAMES,
                    emissive,
                    seen: frame,
                    own: None,
                }
            });
            tracked.seen = frame;
            let was_still = tracked.still_frames >= SETTLE_FRAMES;
            if tracked.transform == mesh.transform {
                tracked.still_frames = tracked.still_frames.saturating_add(1);
            } else {
                tracked.transform = mesh.transform;
                tracked.still_frames = 0;
            }
            let still = tracked.still_frames >= SETTLE_FRAMES;
            if !same_geometry(&tracked.geometry, mesh) {
                tracked.geometry = geometry_of(mesh);
                self.still_changed |= still;
            }
            self.still_changed |= still != was_still;
            if tracked.emissive != emissive {
                tracked.emissive = emissive;
                emissive_changed.push(handle.id);
            }
        }
        if self.tracked.len() > handles.len() {
            self.tracked.retain(|_, t| t.seen == frame);
            self.still_changed = true;
            let textures: HashSet<u64> = handles
                .iter()
                .flat_map(|h| [&h.entity.albedo_texture, &h.entity.metallic_roughness_texture, &h.entity.emissive_texture])
                .filter_map(|t| t.as_ref().map(|t| t.id()))
                .collect();
            self.texture_means.retain(|(id, _), _| textures.contains(id));
        }

        if std::mem::take(&mut self.still_changed) {
            let snapshot = handles
                .iter()
                .filter_map(|h| {
                    let tracked = &self.tracked[&h.id];
                    (tracked.still_frames >= SETTLE_FRAMES).then(|| (h.id, h.entity.clone(), tracked.emissive))
                })
                .collect();
            if self.requests.send(StaticRequest(snapshot)).is_err() {
                log::error!("bvh_upload: the bvh_build thread is gone");
            } else {
                self.awaiting_build = true;
            }
        }
        // The first build is waited for: DDGI started on an empty BVH and settled elsewhere
        // (Sponza's indirect light darker for good). Later ones replace it when they're done.
        let builds = self.builds.lock().expect("bvh builds poisoned");
        let built = if self.static_blas.is_none() && self.awaiting_build { builds.recv().ok() } else { builds.try_iter().last() };
        drop(builds);
        if built.is_some() {
            self.awaiting_build = false;
        }
        let new_static = built.is_some();
        if let Some(built) = built {
            self.static_blas = Some(built);
        }

        for handle in &handles {
            let mesh = handle.entity;
            let tracked = self.tracked.get_mut(&handle.id).expect("tracked above");
            let moving = tracked.still_frames < SETTLE_FRAMES;
            // A still mesh without its own BLAS is in the static one, or waiting for it.
            if !moving && tracked.own.is_none() {
                continue;
            }
            let in_static = self
                .static_blas
                .as_ref()
                .and_then(|s| s.members.get(&handle.id))
                .is_some_and(|m| m.transform == mesh.transform && same_geometry(&m.geometry, mesh));
            if in_static {
                tracked.own = None;
            } else if !tracked.own.as_ref().is_some_and(|o| same_geometry(&o.geometry, mesh)) {
                let blas = Blas::new(bvh::build(mesh_triangles(mesh, &mut self.texture_means, tracked.emissive, false)));
                tracked.own = Some(Own { geometry: geometry_of(mesh), emissive: tracked.emissive, blas });
            }
        }

        self.place(queue, nodes_buf, tris_buf);
        // A new static BLAS carries the emissives of when it was requested.
        let refresh = if new_static { self.static_blas.iter().flat_map(|s| s.members.keys().copied()).collect() } else { emissive_changed };
        self.refresh_emissive(queue, tris_buf, &refresh);

        let instance = |blas: &Blas, transform: Mat4| blas.root().map(|root| Instance { root, bounds: blas.bounds, transform });
        let mut instances: Vec<Instance> = self
            .static_blas
            .iter()
            .filter_map(|s| instance(&s.blas, Mat4::identity()))
            .chain(self.tracked.values().filter_map(|t| t.own.as_ref().and_then(|o| instance(&o.blas, t.transform))))
            .collect();
        if instances.len() as u64 > MAX_BVH_INSTANCES {
            log::warn!("bvh_upload: {} instances exceed the TLAS limit ({MAX_BVH_INSTANCES}); the rest are left out of traces", instances.len());
            instances.truncate(MAX_BVH_INSTANCES as usize);
        }
        if self.tlas.as_ref().is_none_or(|(_, uploaded)| *uploaded != instances) {
            self.upload_tlas(queue, nodes_buf, instances_buf, info_buf, instances);
        }
    }
}

impl BvhUploadPass {
    fn blases(&mut self) -> impl Iterator<Item = &mut Blas> {
        self.static_blas.iter_mut().map(|s| &mut s.blas).chain(self.tracked.values_mut().filter_map(|t| t.own.as_mut().map(|o| &mut o.blas)))
    }

    /// Uploads each unplaced BLAS after the last placed one, compacting every BLAS from the start
    /// when they don't fit. A BLAS that can't fit at all stays unplaced, out of the TLAS.
    fn place(&mut self, queue: &wgpu::Queue, nodes: BufferRange<'_>, tris: BufferRange<'_>) {
        let used = |b: &Blas| (b.nodes.len() as u32, b.triangles.len() as u32);
        let pending = self.blases().filter(|b| b.placed.is_none()).map(|b| used(b)).fold((0u64, 0u64), |a, b| (a.0 + u64::from(b.0), a.1 + u64::from(b.1)));
        if pending == (0, 0) {
            return;
        }
        let mut cursor = self.cursor;
        if u64::from(cursor.0) + pending.0 > MAX_BVH_NODES || u64::from(cursor.1) + pending.1 > MAX_BVH_TRIS {
            cursor = (0, 0);
            for blas in self.blases() {
                blas.placed = None;
            }
        }
        for blas in self.blases().filter(|b| b.placed.is_none()) {
            let (node_count, tri_count) = used(blas);
            if u64::from(cursor.0 + node_count) > MAX_BVH_NODES || u64::from(cursor.1 + tri_count) > MAX_BVH_TRIS {
                log::warn!("bvh_upload: BVH buffers full, {tri_count} triangles are left out of traces");
                continue;
            }
            let (first_node, first_tri) = cursor;
            let node_base = TLAS_NODES as u32 + first_node;
            let moved: Vec<BvhNode> = blas
                .nodes
                .iter()
                .map(|n| match n.right_or_prim_count & LEAF_FLAG {
                    0 => BvhNode { left_or_first_prim: n.left_or_first_prim + node_base, right_or_prim_count: n.right_or_prim_count + node_base, ..*n },
                    _ => BvhNode { left_or_first_prim: n.left_or_first_prim + first_tri, ..*n },
                })
                .collect();
            nodes.write_at(queue, u64::from(node_base) * NODE_SIZE, bytemuck::cast_slice(&moved));
            tris.write_at(queue, u64::from(first_tri) * TRI_SIZE, bytemuck::cast_slice(&blas.triangles));
            blas.placed = Some((first_node, first_tri));
            cursor = (first_node + node_count, first_tri + tri_count);
        }
        self.cursor = cursor;
    }

    /// Rewrites the emissive word of the triangles of `keys`' meshes where it differs from their
    /// current one (e.g. an animated material).
    fn refresh_emissive(&mut self, queue: &wgpu::Queue, tris: BufferRange<'_>, keys: &[EntityKey]) {
        let write = |index: u32, emissive: u32| {
            const EMISSIVE_OFFSET: u64 = std::mem::offset_of!(GpuTriangle, emissive) as u64;
            tris.write_at(queue, u64::from(index) * TRI_SIZE + EMISSIVE_OFFSET, bytes_of(&emissive));
        };
        for key in keys {
            let Some(tracked) = self.tracked.get_mut(key) else { continue };
            let emissive = tracked.emissive;
            if let Some(s) = &mut self.static_blas
                && let Some(member) = s.members.get_mut(key)
                && member.emissive != emissive
            {
                member.emissive = emissive;
                for &index in &member.triangles {
                    s.blas.triangles[index as usize].emissive = emissive;
                    if let Some((_, first_tri)) = s.blas.placed {
                        write(first_tri + index, emissive);
                    }
                }
            }
            if let Some(own) = &mut tracked.own
                && own.emissive != emissive
            {
                own.emissive = emissive;
                for (index, triangle) in own.blas.triangles.iter_mut().enumerate() {
                    triangle.emissive = emissive;
                    if let Some((_, first_tri)) = own.blas.placed {
                        write(first_tri + index as u32, emissive);
                    }
                }
            }
        }
    }

    /// Refits the TLAS when only transforms changed (animated meshes every frame: a rebuild over
    /// Osaka's 414 was 5–6 ms of CPU in debug), else rebuilds it.
    fn upload_tlas(&mut self, queue: &wgpu::Queue, nodes: BufferRange<'_>, instances: BufferRange<'_>, info: BufferRange<'_>, state: Vec<Instance>) {
        let boxes: Vec<_> = state
            .iter()
            .map(|i| {
                let b = i.bounds.transformed(i.transform);
                (b.min.into(), b.max.into())
            })
            .collect();
        let tree = match self.tlas.take() {
            Some((mut tree, uploaded)) if uploaded.iter().map(|i| i.root).eq(state.iter().map(|i| i.root)) => {
                bvh::refit(&mut tree, &boxes);
                tree
            }
            _ => bvh::build_tlas(&boxes),
        };
        let ordered: Vec<BvhInstance> = tree
            .order
            .iter()
            .map(|&i| {
                let Instance { root, transform, .. } = state[i as usize];
                let c = transform.inversed().cols;
                BvhInstance { world_to_local: std::array::from_fn(|r| [c[0][r], c[1][r], c[2][r], c[3][r]]), blas_root: root, _pad: [0; 3] }
            })
            .collect();
        nodes.write(queue, bytemuck::cast_slice(&tree.nodes));
        instances.write(queue, bytemuck::cast_slice(&ordered));
        let static_blas = self.static_blas.as_ref().map(|s| &s.blas);
        let tri_count = self
            .static_blas
            .iter()
            .map(|s| &s.blas)
            .chain(self.tracked.values().filter_map(|t| t.own.as_ref().map(|o| &o.blas)))
            .filter(|b| b.root().is_some())
            .map(|b| b.triangles.len() as u32)
            .sum();
        info.write(
            queue,
            bytes_of(&BvhInfo {
                node_count: tree.nodes.len() as u32,
                tri_count,
                enabled: u32::from(!ordered.is_empty()),
                static_root: static_blas.and_then(Blas::root).unwrap_or(0),
            }),
        );
        self.node_count.store(static_blas.filter(|b| b.root().is_some()).map_or(0, |b| b.nodes.len() as u32), Ordering::Relaxed);
        self.ready.store(!ordered.is_empty(), Ordering::Relaxed);
        self.tlas = Some((tree, state));
    }
}

/// The `bvh_build` thread: builds the static BLAS of the latest request, skipping older ones.
fn spawn_builder() -> (Sender<StaticRequest>, Receiver<StaticBlas>) {
    let (request_tx, request_rx) = mpsc::channel::<StaticRequest>();
    let (build_tx, build_rx) = mpsc::channel();
    std::thread::Builder::new()
        .name("bvh_build".into())
        .spawn(move || {
            let mut means = TextureMeans::new();
            while let Ok(mut request) = request_rx.recv() {
                while let Ok(newer) = request_rx.try_recv() {
                    request = newer;
                }
                if build_tx.send(build_static(request, &mut means)).is_err() {
                    break;
                }
            }
        })
        .expect("failed to spawn the bvh_build thread");
    (request_tx, build_rx)
}

fn build_static(StaticRequest(meshes): StaticRequest, means: &mut TextureMeans) -> StaticBlas {
    let start = Instant::now();
    let textures: HashSet<u64> = meshes
        .iter()
        .flat_map(|(_, m, _)| [&m.albedo_texture, &m.metallic_roughness_texture])
        .filter_map(|t| t.as_ref().map(|t| t.id()))
        .collect();
    means.retain(|(id, _), _| textures.contains(id));

    let mut triangles = Vec::new();
    // The member each triangle belongs to.
    let mut owner = Vec::new();
    let mut members = Vec::with_capacity(meshes.len());
    for (key, mesh, emissive) in meshes {
        let first = triangles.len();
        triangles.extend(mesh_triangles(&mesh, means, emissive, true));
        owner.resize(triangles.len(), members.len());
        members.push((key, StaticMember { transform: mesh.transform, geometry: geometry_of(&mesh), emissive, triangles: Vec::with_capacity(triangles.len() - first) }));
    }
    if triangles.len() as u64 > MAX_BVH_TRIS {
        log::warn!("bvh_build: {} static triangles exceed the limit ({MAX_BVH_TRIS}), skipping", triangles.len());
        return StaticBlas { blas: Blas::new(bvh::build(Vec::new())), members: HashMap::new() };
    }
    let count = triangles.len();
    let built = bvh::build(triangles);
    for (index, &source) in built.order.iter().enumerate() {
        members[owner[source as usize]].1.triangles.push(index as u32);
    }
    log::info!("bvh_build: static BVH of {count} triangles, {} nodes, in {:.0} ms", built.nodes.len(), start.elapsed().as_secs_f64() * 1000.0);
    StaticBlas { blas: Blas::new(built), members: members.into_iter().collect() }
}

fn texture_mean(texture: &Option<Arc<TextureAsset>>, srgb: bool, means: &mut TextureMeans) -> [f32; 4] {
    texture.as_ref().map_or([1.0; 4], |t| *means.entry((t.id(), srgb)).or_insert_with(|| t.mean(srgb)))
}

/// The mesh's triangles, in world space or its own. Probe rays can't sample textures, so each
/// carries its material factors times the average of its textures. Front faces wind
/// counter-clockwise: world-space triangles of mirrored meshes swap two vertices, local ones keep
/// the authored winding (the traversal's inverse-transpose normal keeps them facing out).
fn mesh_triangles(mesh: &Mesh, means: &mut TextureMeans, emissive: u32, world_space: bool) -> Vec<GpuTriangle> {
    let albedo_mean = texture_mean(&mesh.albedo_texture, true, means);
    let mr_mean = texture_mean(&mesh.metallic_roughness_texture, false, means);
    let factors = &mesh.material;
    let albedo: [f32; 3] = std::array::from_fn(|c| factors.base_color[c] * albedo_mean[c]);
    let metallic = factors.metallic * mr_mean[2];
    let roughness = factors.roughness * mr_mean[1];
    // Cut-out texels pass `alpha × base color alpha >= cutoff`.
    let cutout = mesh.alpha_cutoff().map(|cutoff| (cutoff, factors.base_color[3]));
    let double_sided = if mesh.double_sided { 1.0 } else { 0.0 };
    let mirrored = world_space && mesh.transform.determinant() < 0.0;
    let position = |v: &Vertex| -> [f32; 3] {
        if world_space { mesh.transform.transform_point3(Vec3::from(v.position)).into() } else { v.position }
    };
    let verts = &mesh.vertices;
    let mut triangles = Vec::with_capacity(mesh.indices.len() / 3);
    for &[i0, i1, i2] in mesh.indices.as_chunks::<3>().0 {
        let (i0, i1, i2) = (i0 as usize, i1 as usize, i2 as usize);
        let (i1, i2) = if mirrored { (i2, i1) } else { (i1, i2) };
        if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
            continue;
        }
        let coverage = match cutout {
            None => 1.0,
            Some((_, base_alpha)) if base_alpha <= 0.0 => 0.0,
            Some((cutoff, base_alpha)) => mesh.albedo_texture.as_ref().map_or(
                if base_alpha >= cutoff { 1.0 } else { 0.0 },
                |texture| texture.coverage([i0, i1, i2].map(|i| verts[i].uv), cutoff / base_alpha),
            ),
        };
        if coverage <= 0.0 {
            continue;
        }
        let color = |c: usize| (verts[i0].color[c] + verts[i1].color[c] + verts[i2].color[c]) / 3.0;
        triangles.push(GpuTriangle {
            v0: position(&verts[i0]),
            albedo_metallic: pack_unorm4x8([albedo[0] * color(0), albedo[1] * color(1), albedo[2] * color(2), metallic]),
            v1: position(&verts[i1]),
            roughness_coverage: pack_unorm4x8([roughness, coverage, double_sided, 0.0]),
            v2: position(&verts[i2]),
            emissive,
        });
    }
    triangles
}

/// The mesh's packed emitted radiance: factor × strength × its emissive texture's mean, flagged
/// `EMISSIVE_AREA_LIGHT` if it is one of the `emitters` lit as area lights.
fn emissive_of(key: EntityKey, mesh: &Mesh, emitters: &HashSet<EntityKey>, texture_means: &mut TextureMeans) -> u32 {
    let mean = texture_mean(&mesh.emissive_texture, true, texture_means);
    let factors = &mesh.material;
    pack_emissive(std::array::from_fn(|c| factors.emissive[c] * factors.emissive_strength * mean[c]), emitters.contains(&key))
}
