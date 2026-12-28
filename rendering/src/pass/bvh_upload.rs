use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, RwLock};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Instant;

use bytemuck::bytes_of;
use engine_core::world::World;
use meshopt::{SimplifyOptions, VertexDataAdapter, VertexStream};
use ultraviolet::{DMat4, DVec3, DVec4, Mat4, Vec3};

use engine_core::entity::EntityKey;

use crate::{
    arena::BufferRange,
    bounds::Aabb,
    debug_flags::RenderDebugFlags,
    bvh::{self, BvhInfo, BvhInstance, BvhNode, GpuTriangle, LEAF_FLAG, MAX_BVH_INSTANCES, MAX_BVH_NODES, MAX_BVH_TRIS, TLAS_NODES, pack_emissive},
    graph::{NodeId, RenderGraph},
    light::emissive::SharedEmissiveLights,
    mesh::{Mesh, SkinWeights, Vertex},
    origin::{CELL_SIZE, Cell, cell_of, cell_origin},
    pass::{Pass, PassContext, PassDesc},
    resource::{ResourceDescriptor, ResourceId},
    texture::TextureAsset,
};

/// Frames a mesh that moved must stay still before it goes back into the static BLAS.
const SETTLE_FRAMES: u32 = 120;
/// Still meshes are merged into one static BLAS per streaming cell (`origin::CELL_SIZE`), by the
/// centre of their bounds, so a change rebuilds its cell alone. Each is built relative to its
/// cell's corner, so f32 keeps its precision however far the cell is from the world's origin.
fn mesh_cell(transform: DMat4, center: Vec3) -> Cell {
    cell_of(transform.transform_point3(crate::origin::dvec3(center)))
}

/// Which BLASes, given as (nodes, triangles) most important first, the buffers have room for.
fn fitting(sizes: &[(u32, u32)]) -> Vec<bool> {
    let (mut nodes, mut tris) = (0, 0);
    sizes
        .iter()
        .map(|&(n, t)| {
            let (n, t) = (nodes + u64::from(n), tris + u64::from(t));
            let fits = n <= MAX_BVH_NODES && t <= MAX_BVH_TRIS;
            if fits {
                (nodes, tris) = (n, t);
            }
            fits
        })
        .collect()
}

/// How far (m) still meshes are, and the most a traced triangle there may stray from the surface.
/// Less than the 5 mm + 2 mm/m by which `trace_mirror` (lighting.wgsl) starts its rays off the
/// drawn surface: at 2 cm up close they began under the traced one, and wet cobbles turned dark.
const TRACE_ERRORS: [(f32, f32); 4] = [(0.0, 0.004), (128.0, 0.1), (384.0, 0.3), (1024.0, 1.0)];

/// The error allowed at `distance`, at `percent` (`RenderDebugFlags::trace_simplification`) of
/// `TRACE_ERRORS`. Never past the nearest level's up close, which has no room to grow; the others
/// reach their rays' offset past 200 %.
fn trace_error(distance: f32, percent: u32) -> f32 {
    let scale = percent.min(200) as f32 / 100.0;
    let level = TRACE_ERRORS.iter().rposition(|(from, _)| *from <= distance).unwrap_or(0);
    TRACE_ERRORS[level].1 * if level == 0 { scale.min(1.0) } else { scale }
}

/// The gap (m) between two cells' squares, taken along the axis they lie farther apart on.
fn cell_gap(a: Cell, b: Cell) -> f32 {
    let cells = (a.0 - b.0).abs().max((a.1 - b.1).abs());
    (cells - 1).max(0) as f32 * CELL_SIZE as f32
}

/// Whether a cell built with `error` should be rebuilt at `gap` from the camera's: as soon as it is
/// due finer, but only a whole cell after it is due coarser, so a camera pacing over a cell's edge
/// doesn't rebuild the far ones each time.
fn outdated(error: f32, gap: f32, percent: u32) -> bool {
    trace_error(gap, percent) < error || trace_error(gap - CELL_SIZE as f32, percent) > error
}

/// The horizontal distance squared from `point` to `bounds`.
fn distance_sq(bounds: &Aabb, point: Vec3) -> f32 {
    let gap = |min: f32, max: f32, p: f32| (min - p).max(p - max).max(0.0);
    gap(bounds.min.x, bounds.max.x, point.x).powi(2) + gap(bounds.min.z, bounds.max.z, point.z).powi(2)
}

/// The centre of the mesh's local bounds.
fn local_center(mesh: &Mesh) -> Vec3 {
    let bounds = Aabb::from_points(mesh.vertices.iter().map(|v| Vec3::from(v.position)));
    (bounds.min + bounds.max) * 0.5
}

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
        let bounds = root_bounds(&built.nodes);
        Self { nodes: built.nodes, triangles: built.triangles, bounds, placed: None }
    }

    /// Writes it at its place in the buffers, its child and triangle indices moved there.
    fn write(&self, queue: &wgpu::Queue, nodes: BufferRange<'_>, tris: BufferRange<'_>) {
        let Some((first_node, first_tri)) = self.placed else { return };
        let node_base = TLAS_NODES as u32 + first_node;
        let moved: Vec<BvhNode> = self
            .nodes
            .iter()
            .map(|n| match n.right_or_prim_count & LEAF_FLAG {
                0 => BvhNode { left_or_first_prim: n.left_or_first_prim + node_base, right_or_prim_count: n.right_or_prim_count + node_base, ..*n },
                _ => BvhNode { left_or_first_prim: n.left_or_first_prim + first_tri, ..*n },
            })
            .collect();
        nodes.write_at(queue, u64::from(node_base) * NODE_SIZE, bytemuck::cast_slice(&moved));
        tris.write_at(queue, u64::from(first_tri) * TRI_SIZE, bytemuck::cast_slice(&self.triangles));
    }

    fn root(&self) -> Option<u32> {
        self.placed.filter(|_| !self.triangles.is_empty()).map(|(first_node, _)| TLAS_NODES as u32 + first_node)
    }
}

/// A mesh that moved, traced through its own BLAS (local space) while the static one doesn't
/// hold it where it is. Skinned meshes always are, refit to each new pose.
struct Own {
    geometry: Geometry,
    emissive: u32,
    blas: Blas,
    pose: Option<Pose>,
}

/// The pose a skinned mesh's BLAS was last refit to.
struct Pose {
    /// The BLAS's id on the `bvh_skin` thread, new for every build.
    id: u64,
    joints: Vec<DMat4>,
    refit_frame: u64,
    /// A refit was sent to the `bvh_skin` thread and hasn't come back.
    in_flight: bool,
}

/// Work for the `bvh_skin` thread, which skins and refits skinned meshes' BLASes off the render
/// thread (by `Pose::id`).
enum SkinJob {
    /// A new BLAS: its tree and each triangle's vertex indices, in BLAS order.
    Register { id: u64, corners: Vec<[u32; 3]>, nodes: Vec<BvhNode> },
    Forget(u64),
    Pose { id: u64, key: EntityKey, vertices: Arc<[Vertex]>, weights: Arc<[SkinWeights]>, joints: Vec<DMat4> },
}

/// A BLAS refit to `joints`: each triangle's corners in BLAS order, and its nodes.
struct SkinResult {
    id: u64,
    key: EntityKey,
    corners: Vec<[[f32; 3]; 3]>,
    nodes: Vec<BvhNode>,
    joints: Vec<DMat4>,
}

struct Tracked {
    transform: DMat4,
    geometry: Geometry,
    center: Vec3,
    /// The cell whose static BLAS should hold it: set while it is still.
    cell: Option<Cell>,
    still_frames: u32,
    emissive: u32,
    /// The frame it was last seen in, to drop meshes that went.
    seen: u64,
    own: Option<Own>,
}

/// A mesh in the static BLAS, as it was built.
struct StaticMember {
    transform: DMat4,
    geometry: Geometry,
    emissive: u32,
    /// Its triangles' indices in the static BLAS.
    triangles: Vec<u32>,
}

/// A cell's still meshes, merged relative to its corner: tracing it costs what a flat BVH does,
/// which a TLAS over overlapping per-mesh BLASes didn't (the corridor's `reflection_trace`
/// 4.4 → 7.0 ms).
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

/// Snapshots of a cell's still meshes (with their packed emissive) for the `bvh_build` thread,
/// numbered to match the build that answers it, simplified for a camera in the cell `eye`
/// (`trace_error`'s `percent`).
struct StaticRequest {
    cell: Cell,
    eye: Cell,
    percent: u32,
    serial: u64,
    meshes: Vec<(EntityKey, Mesh, u32)>,
}

struct StaticBuild {
    cell: Cell,
    serial: u64,
    blas: StaticBlas,
}

pub struct BvhOutputs {
    pub nodes_id: ResourceId,
    pub tris_id: ResourceId,
    pub info_id: ResourceId,
    pub instances_id: ResourceId,
    /// Nodes of the TLAS, which the debug overlay draws.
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
    /// Static BLASes by cell; a cell without still meshes has none.
    static_blases: HashMap<Cell, StaticBlas>,
    /// The camera's cell and the `trace_simplification` last requested for, and the error each cell
    /// was asked for with.
    eye: Option<(Cell, u32)>,
    errors: HashMap<Cell, f32>,
    /// Cells whose still meshes changed since the last requests to the builder.
    dirty: HashSet<Cell>,
    /// The latest request per cell whose build hasn't arrived.
    awaiting: HashMap<Cell, u64>,
    next_serial: u64,
    /// A static build arrived.
    built_once: bool,
    requests: Sender<StaticRequest>,
    /// In a mutex only because passes must be `Sync`: the render thread alone takes from it.
    builds: Mutex<Receiver<StaticBuild>>,
    /// Next free BLAS node (relative to `TLAS_NODES`) and triangle in the buffers.
    cursor: (u32, u32),
    /// Triangles of BLASes that didn't fit in the buffers, as last reported.
    left_out: u64,
    /// The uploaded TLAS and its instances.
    tlas: Option<(bvh::Tree, Vec<Instance>)>,
    node_count: Arc<AtomicU32>,
    ready: Arc<AtomicBool>,
    /// `TextureAsset::mean` per (`TextureAsset::id`, sRGB) for emissives and own BLASes.
    texture_means: TextureMeans,
    emissive_lights: SharedEmissiveLights,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,
    skin_jobs: Sender<SkinJob>,
    /// In a mutex only because passes must be `Sync`, like `builds`.
    skin_results: Mutex<Receiver<SkinResult>>,
    next_skin_id: u64,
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
        let (skin_jobs, skin_results) = spawn_skinner();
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
                static_blases: HashMap::new(),
                eye: None,
                errors: HashMap::new(),
                dirty: HashSet::new(),
                awaiting: HashMap::new(),
                next_serial: 0,
                built_once: false,
                requests,
                builds: Mutex::new(builds),
                cursor: (0, 0),
                left_out: 0,
                tlas: None,
                node_count,
                ready,
                texture_means: HashMap::new(),
                emissive_lights,
                debug_flags: graph.debug_flags_arc(),
                skin_jobs,
                skin_results: Mutex::new(skin_results),
                next_skin_id: 0,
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
        // Blended surfaces would block GI rays as if they were solid. Plant chunks (`wind`) are left
        // out: their blades are open borders no LOD simplifies, and a terrain's grass alone
        // overflows the triangle buffer.
        let track = engine_core::profiling::scope("track");
        let handles: Vec<_> =
            world.get_entity_handles::<Mesh>().into_iter().filter(|h| !h.entity.is_blended() && h.entity.material.wind == 0.0).collect();

        // New meshes count as still: they wait for the static build, as the flat BVH's did.
        let mut emissive_changed = Vec::new();
        for handle in &handles {
            let mesh = handle.entity;
            let emissive = emissive_of(handle.id, mesh, &emitters, &mut self.texture_means);
            let tracked = self.tracked.entry(handle.id).or_insert_with(|| Tracked {
                transform: mesh.transform,
                geometry: geometry_of(mesh),
                center: local_center(mesh),
                cell: None,
                // Skinned meshes never go into the static BLAS: their pose changes it.
                still_frames: if mesh.skin.is_some() { 0 } else { SETTLE_FRAMES },
                emissive,
                seen: frame,
                own: None,
            });
            tracked.seen = frame;
            if tracked.transform == mesh.transform && mesh.skin.is_none() {
                tracked.still_frames = tracked.still_frames.saturating_add(1);
            } else {
                tracked.transform = mesh.transform;
                tracked.still_frames = 0;
            }
            if !same_geometry(&tracked.geometry, mesh) {
                tracked.geometry = geometry_of(mesh);
                tracked.center = local_center(mesh);
                self.dirty.extend(tracked.cell);
            }
            let cell = (tracked.still_frames >= SETTLE_FRAMES).then(|| mesh_cell(mesh.transform, tracked.center));
            if cell != tracked.cell {
                self.dirty.extend(tracked.cell);
                self.dirty.extend(cell);
                tracked.cell = cell;
            }
            if tracked.emissive != emissive {
                tracked.emissive = emissive;
                emissive_changed.push(handle.id);
            }
        }
        if self.tracked.len() > handles.len() {
            for tracked in self.tracked.values().filter(|t| t.seen != frame) {
                if let Some(pose) = tracked.own.as_ref().and_then(|o| o.pose.as_ref()) {
                    let _ = self.skin_jobs.send(SkinJob::Forget(pose.id));
                }
            }
            self.dirty.extend(self.tracked.values().filter(|t| t.seen != frame).filter_map(|t| t.cell));
            self.tracked.retain(|_, t| t.seen == frame);
            let textures: HashSet<u64> = handles
                .iter()
                .flat_map(|h| [&h.entity.albedo_texture, &h.entity.metallic_roughness_texture, &h.entity.emissive_texture])
                .filter_map(|t| t.as_ref().map(|t| t.id()))
                .collect();
            self.texture_means.retain(|(id, _), _| textures.contains(id));
        }

        let eye = cell_of(crate::camera::active(world).map_or(DVec3::zero(), |c| c.eye));
        let percent = self.debug_flags.read().expect("debug_flags poisoned").trace_simplification;
        if self.eye != Some((eye, percent)) {
            let retuned = self.eye.is_some_and(|(_, last)| last != percent);
            self.eye = Some((eye, percent));
            self.dirty.extend(self.errors.iter().filter(|&(&cell, &error)| retuned || outdated(error, cell_gap(cell, eye), percent)).map(|(&cell, _)| cell));
        }
        if !self.dirty.is_empty() {
            let mut snapshots: HashMap<Cell, Vec<(EntityKey, Mesh, u32)>> = self.dirty.drain().map(|c| (c, Vec::new())).collect();
            for h in &handles {
                let tracked = &self.tracked[&h.id];
                if let Some(meshes) = tracked.cell.and_then(|c| snapshots.get_mut(&c)) {
                    meshes.push((h.id, h.entity.clone(), tracked.emissive));
                }
            }
            for (cell, meshes) in snapshots {
                if meshes.is_empty() {
                    self.errors.remove(&cell);
                } else {
                    self.errors.insert(cell, trace_error(cell_gap(cell, eye), percent));
                }
                self.next_serial += 1;
                if self.requests.send(StaticRequest { cell, eye, percent, serial: self.next_serial, meshes }).is_err() {
                    log::error!("bvh_upload: the bvh_build thread is gone");
                    break;
                }
                self.awaiting.insert(cell, self.next_serial);
            }
        }
        // The first builds are waited for: DDGI started on an empty BVH and settled elsewhere
        // (Sponza's indirect light darker for good). Later ones replace theirs when they're done.
        drop(track);
        let wait = engine_core::profiling::scope("builds");
        let builds = self.builds.lock().expect("bvh builds poisoned");
        let mut built: Vec<StaticBuild> = builds.try_iter().collect();
        let answered = |built: &[StaticBuild], (cell, serial): (&Cell, &u64)| built.iter().any(|b| b.cell == *cell && b.serial == *serial);
        while !self.built_once && !self.awaiting.iter().all(|a| answered(&built, a)) {
            let Ok(build) = builds.recv() else { break };
            built.push(build);
        }
        drop(builds);
        let mut refresh = emissive_changed;
        for StaticBuild { cell, serial, blas } in built {
            self.built_once = true;
            if self.awaiting.get(&cell) == Some(&serial) {
                self.awaiting.remove(&cell);
            }
            // A new static BLAS carries the emissives of when it was requested.
            refresh.extend(blas.members.keys().copied());
            if blas.members.is_empty() {
                self.static_blases.remove(&cell);
            } else {
                self.static_blases.insert(cell, blas);
            }
        }
        drop(wait);

        let _upload = engine_core::profiling::scope("upload");
        for handle in &handles {
            let mesh = handle.entity;
            let tracked = self.tracked.get_mut(&handle.id).expect("tracked above");
            let moving = tracked.still_frames < SETTLE_FRAMES;
            // A still mesh without its own BLAS is in the static one, or waiting for it.
            if !moving && tracked.own.is_none() {
                continue;
            }
            let in_static = tracked
                .cell
                .and_then(|c| self.static_blases.get(&c))
                .and_then(|s| s.members.get(&handle.id))
                .is_some_and(|m| m.transform == mesh.transform && same_geometry(&m.geometry, mesh));
            if in_static {
                tracked.own = None;
            } else if !tracked.own.as_ref().is_some_and(|o| same_geometry(&o.geometry, mesh)) {
                if let Some(pose) = tracked.own.as_ref().and_then(|o| o.pose.as_ref()) {
                    let _ = self.skin_jobs.send(SkinJob::Forget(pose.id));
                }
                let (blas, pose) = match &mesh.skin {
                    Some(skin) => {
                        let positions = skinned_positions(&mesh.vertices, Some((&skin.weights, &skin.joint_matrices)));
                        let (triangles, corners) = mesh_triangles(mesh, &mesh.indices, &mut self.texture_means, tracked.emissive, Space::Posed(&positions));
                        let built = bvh::build(triangles);
                        let corners = built.order.iter().map(|&i| corners[i as usize]).collect();
                        let id = self.next_skin_id;
                        self.next_skin_id += 1;
                        if self.skin_jobs.send(SkinJob::Register { id, corners, nodes: built.nodes.clone() }).is_err() {
                            log::error!("bvh_upload: the bvh_skin thread is gone");
                        }
                        (Blas::new(built), Some(Pose { id, joints: skin.joint_matrices.clone(), refit_frame: frame, in_flight: false }))
                    }
                    None => (Blas::new(bvh::build(mesh_triangles(mesh, &mesh.indices, &mut self.texture_means, tracked.emissive, Space::Local).0)), None),
                };
                tracked.own = Some(Own { geometry: geometry_of(mesh), emissive: tracked.emissive, blas, pose });
            }
        }
        self.refit_skins(queue, nodes_buf, tris_buf, &handles);

        self.place(queue, nodes_buf, tris_buf, eye);
        self.refresh_emissive(queue, tris_buf, &refresh);

        // Origin-relative, like the rest of the GPU's world: each static BLAS (built relative to its
        // cell) moves with the origin through its instance, so it isn't rebuilt when the origin moves.
        let instance =
            |blas: &Blas, transform: DMat4| blas.root().map(|root| Instance { root, bounds: blas.bounds, transform: ctx.origin.matrix(transform) });
        let mut instances: Vec<Instance> = self
            .static_blases
            .iter()
            .filter_map(|(&cell, s)| instance(&s.blas, DMat4::from_translation(cell_origin(cell))))
            .chain(self.tracked.values().filter_map(|t| t.own.as_ref().and_then(|o| instance(&o.blas, t.transform))))
            .collect();
        // In the order they were placed, not the maps': the same tree in every run.
        instances.sort_unstable_by_key(|i| i.root);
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
    fn blases(&self) -> impl Iterator<Item = &Blas> {
        self.static_blases.values().map(|s| &s.blas).chain(self.tracked.values().filter_map(|t| t.own.as_ref().map(|o| &o.blas)))
    }

    /// Every BLAS: the moving meshes' own (small, and ranking them by distance would re-place
    /// everything as they move), then the static ones nearest first from the middle of the camera's
    /// `cell`. The same order in every run and however the camera got there.
    fn blases_from(&mut self, cell: Cell) -> Vec<&mut Blas> {
        let middle = cell_origin(cell) + DVec3::new(0.5, 0.0, 0.5) * crate::origin::CELL_SIZE;
        let fixed = self.static_blases.iter_mut().map(|(&cell, s)| {
            let distance = distance_sq(&s.blas.bounds, crate::origin::vec3(middle - cell_origin(cell)));
            ((distance, None, cell), &mut s.blas)
        });
        let own = self.tracked.iter_mut().filter_map(|(&key, t)| {
            Some(((-1.0, Some(key), cell), &mut t.own.as_mut()?.blas))
        });
        let mut blases: Vec<_> = fixed.chain(own).collect();
        blases.sort_unstable_by(|(a, _), (b, _)| a.0.total_cmp(&b.0).then_with(|| (a.1, a.2).cmp(&(b.1, b.2))));
        blases.into_iter().map(|(_, blas)| blas).collect()
    }

    /// Applies the refits the `bvh_skin` thread finished, writing each BLAS in place if it is placed,
    /// then sends it the skinned meshes whose joints moved, least recently refit first, up to
    /// `RenderDebugFlags::skin_refit_triangles` (at least one mesh unless it is 0), one refit in
    /// flight per mesh. The thread skins them as `skinning.wgsl` does and refits their BLAS, so a
    /// pose reaches traces a frame later; GI and traced reflections tolerate that. Osaka's 248
    /// skinned meshes at 50 000 triangles a frame (release): skinning and refit (~1.8 ms) run on
    /// the thread; the render thread keeps applying results to the CPU copies (0.5 ms) and the
    /// upload (1.3 ms, ~3.7 MB through `write_buffer`), which only the budget reduces.
    fn refit_skins(&mut self, queue: &wgpu::Queue, nodes: BufferRange<'_>, tris: BufferRange<'_>, handles: &[engine_core::world::EntityHandle<'_, Mesh>]) {
        let results: Vec<SkinResult> = self.skin_results.lock().expect("bvh skin results poisoned").try_iter().collect();
        for result in results {
            let Some(own) = self.tracked.get_mut(&result.key).and_then(|t| t.own.as_mut()) else { continue };
            let Some(pose) = own.pose.as_mut().filter(|p| p.id == result.id) else { continue };
            for (triangle, corners) in own.blas.triangles.iter_mut().zip(&result.corners) {
                [triangle.v0, triangle.v1, triangle.v2] = *corners;
            }
            own.blas.nodes = result.nodes;
            own.blas.bounds = root_bounds(&own.blas.nodes);
            pose.joints = result.joints;
            pose.refit_frame = self.frame;
            pose.in_flight = false;
            own.blas.write(queue, nodes, tris);
        }

        let mut posed: Vec<(u64, usize)> = handles
            .iter()
            .enumerate()
            .filter_map(|(index, h)| {
                let skin = h.entity.skin.as_ref()?;
                let pose = self.tracked.get(&h.id)?.own.as_ref()?.pose.as_ref()?;
                (!pose.in_flight && pose.joints != skin.joint_matrices).then_some((pose.refit_frame, index))
            })
            .collect();
        posed.sort_unstable_by_key(|&(refit_frame, _)| refit_frame);
        let limit = self.debug_flags.read().expect("debug_flags poisoned").skin_refit_triangles;
        let mut budget = limit;
        for (_, index) in posed {
            let handle = &handles[index];
            let (Some(skin), Some(own)) = (&handle.entity.skin, self.tracked.get_mut(&handle.id).and_then(|t| t.own.as_mut())) else {
                continue;
            };
            let Some(pose) = own.pose.as_mut() else { continue };
            if own.blas.triangles.len() > budget && (budget < limit || limit == 0) {
                break;
            }
            budget = budget.saturating_sub(own.blas.triangles.len());
            let job = SkinJob::Pose {
                id: pose.id,
                key: handle.id,
                vertices: Arc::clone(&handle.entity.vertices),
                weights: Arc::clone(&skin.weights),
                joints: skin.joint_matrices.clone(),
            };
            pose.in_flight = self.skin_jobs.send(job).is_ok();
        }
    }

    /// Uploads each unplaced BLAS after the last placed one. When they don't fit, the buffers hold
    /// the BLASes nearest the camera's `cell` instead, all re-placed from the start whenever that
    /// set changes; the rest stay unplaced, out of the TLAS.
    fn place(&mut self, queue: &wgpu::Queue, nodes: BufferRange<'_>, tris: BufferRange<'_>, cell: Cell) {
        if self.blases().all(|b| b.placed.is_some()) {
            self.left_out = 0;
            return;
        }
        let mut cursor = self.cursor;
        let mut blases = self.blases_from(cell);
        let sizes: Vec<(u32, u32)> = blases.iter().map(|b| (b.nodes.len() as u32, b.triangles.len() as u32)).collect();
        let pending = blases.iter().zip(&sizes).filter(|(b, _)| b.placed.is_none());
        let end = pending.fold((u64::from(cursor.0), u64::from(cursor.1)), |end, (_, s)| (end.0 + u64::from(s.0), end.1 + u64::from(s.1)));
        let fits = if end.0 <= MAX_BVH_NODES && end.1 <= MAX_BVH_TRIS {
            vec![true; blases.len()]
        } else {
            let fits = fitting(&sizes);
            if blases.iter().zip(&fits).any(|(b, &fits)| b.placed.is_some() != fits) {
                cursor = (0, 0);
                for blas in &mut blases {
                    blas.placed = None;
                }
            }
            fits
        };
        let mut left_out = 0;
        for ((blas, size), fits) in blases.into_iter().zip(sizes).zip(fits) {
            if !fits {
                left_out += u64::from(size.1);
            } else if blas.placed.is_none() {
                blas.placed = Some(cursor);
                blas.write(queue, nodes, tris);
                cursor = (cursor.0 + size.0, cursor.1 + size.1);
            }
        }
        self.cursor = cursor;
        if left_out != self.left_out {
            // The camera moving changes the amount: only filling up is news.
            if self.left_out == 0 {
                log::warn!("bvh_upload: BVH buffers full, the farthest {left_out} triangles are left out of traces");
            }
            self.left_out = left_out;
        }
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
            if let Some(s) = tracked.cell.and_then(|c| self.static_blases.get_mut(&c))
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
        let tri_count = self
            .blases()
            .filter(|b| b.root().is_some())
            .map(|b| b.triangles.len() as u32)
            .sum();
        info.write(
            queue,
            bytes_of(&BvhInfo {
                node_count: tree.nodes.len() as u32,
                tri_count,
                enabled: u32::from(!ordered.is_empty()),
                _pad: 0,
            }),
        );
        self.node_count.store(tree.nodes.len() as u32, Ordering::Relaxed);
        self.ready.store(!ordered.is_empty(), Ordering::Relaxed);
        self.tlas = Some((tree, state));
    }
}

/// The `bvh_skin` thread: keeps each skinned BLAS's tree and triangle corners, and refits it to the
/// poses it is sent.
fn spawn_skinner() -> (Sender<SkinJob>, Receiver<SkinResult>) {
    let (job_tx, job_rx) = mpsc::channel::<SkinJob>();
    let (result_tx, result_rx) = mpsc::channel();
    std::thread::Builder::new()
        .name("bvh_skin".into())
        .spawn(move || {
            let mut blases: HashMap<u64, (Vec<[u32; 3]>, Vec<BvhNode>)> = HashMap::new();
            while let Ok(job) = job_rx.recv() {
                match job {
                    SkinJob::Register { id, corners, nodes } => {
                        blases.insert(id, (corners, nodes));
                    }
                    SkinJob::Forget(id) => {
                        blases.remove(&id);
                    }
                    SkinJob::Pose { id, key, vertices, weights, joints } => {
                        let Some((corner_indices, nodes)) = blases.get_mut(&id) else { continue };
                        let positions = skinned_positions(&vertices, Some((&weights, &joints)));
                        let corners: Vec<[[f32; 3]; 3]> = corner_indices.iter().map(|c| c.map(|i| positions[i as usize])).collect();
                        bvh::refit_blas(nodes, &corners);
                        if result_tx.send(SkinResult { id, key, corners, nodes: nodes.clone(), joints }).is_err() {
                            break;
                        }
                    }
                }
            }
        })
        .expect("failed to spawn the bvh_skin thread");
    (job_tx, result_rx)
}

/// The `bvh_build` thread: builds each cell's static BLAS from its latest request, skipping older
/// ones.
fn spawn_builder() -> (Sender<StaticRequest>, Receiver<StaticBuild>) {
    let (request_tx, request_rx) = mpsc::channel::<StaticRequest>();
    let (build_tx, build_rx) = mpsc::channel();
    std::thread::Builder::new()
        .name("bvh_build".into())
        .spawn(move || {
            let mut means = TextureMeans::new();
            while let Ok(first) = request_rx.recv() {
                let mut latest: HashMap<Cell, StaticRequest> = HashMap::new();
                for request in std::iter::once(first).chain(request_rx.try_iter()) {
                    latest.insert(request.cell, request);
                }
                for request in latest.into_values() {
                    if build_tx.send(build_static(request, &mut means)).is_err() {
                        return;
                    }
                }
            }
        })
        .expect("failed to spawn the bvh_build thread");
    (request_tx, build_rx)
}

fn build_static(StaticRequest { cell, eye, percent, serial, meshes }: StaticRequest, means: &mut TextureMeans) -> StaticBuild {
    let start = Instant::now();
    let origin = cell_origin(cell);
    // The camera's cell, relative to this one.
    let near = crate::origin::vec3(cell_origin(eye) - origin);
    let near = Aabb { min: near, max: near + Vec3::new(1.0, 0.0, 1.0) * CELL_SIZE as f32 };

    let mut triangles = Vec::new();
    // The member each triangle belongs to.
    let mut owner = Vec::new();
    let mut members = Vec::with_capacity(meshes.len());
    for (key, mesh, emissive) in meshes {
        let first = triangles.len();
        let indices = traced_indices(&mesh, emissive, origin, &near, percent);
        triangles.extend(mesh_triangles(&mesh, &indices, means, emissive, Space::World(origin)).0);
        owner.resize(triangles.len(), members.len());
        members.push((key, StaticMember { transform: mesh.transform, geometry: geometry_of(&mesh), emissive, triangles: Vec::with_capacity(triangles.len() - first) }));
    }
    if triangles.len() as u64 > MAX_BVH_TRIS {
        log::warn!("bvh_build: {} static triangles in cell {cell:?} exceed the limit ({MAX_BVH_TRIS}), skipping", triangles.len());
        return StaticBuild { cell, serial, blas: StaticBlas { blas: Blas::new(bvh::build(Vec::new())), members: HashMap::new() } };
    }
    let count = triangles.len();
    let built = bvh::build(triangles);
    for (index, &source) in built.order.iter().enumerate() {
        members[owner[source as usize]].1.triangles.push(index as u32);
    }
    log::debug!("bvh_build: cell {cell:?} of {count} triangles, {} nodes, in {:.0} ms", built.nodes.len(), start.elapsed().as_secs_f64() * 1000.0);
    StaticBuild { cell, serial, blas: StaticBlas { blas: Blas::new(built), members: members.into_iter().collect() } }
}

fn texture_mean(texture: &Option<Arc<TextureAsset>>, srgb: bool, means: &mut TextureMeans) -> [f32; 4] {
    texture.as_ref().map_or([1.0; 4], |t| *means.entry((t.id(), srgb)).or_insert_with(|| t.mean(srgb)))
}

/// Where `mesh_triangles` puts the vertices.
enum Space<'a> {
    /// World space less this point.
    World(DVec3),
    Local,
    /// These positions, one per vertex (a skinned pose).
    Posed(&'a [[f32; 3]]),
}

/// The indices a still mesh of the cell at `origin` is traced with: simplified as far as its distance
/// from the camera's cell, `near` (relative to `origin`), allows. The levels it is drawn with hardly
/// shrink what is merged from many small pieces: they keep every open edge, normal and UV, which
/// rays don't see. Corners are welded where position and colour agree, and pieces smaller than the
/// error go. Lights keep their shape, cut-outs their UVs, and terrain tiles their matching borders.
fn traced_indices<'a>(mesh: &'a Mesh, emissive: u32, origin: DVec3, near: &Aabb, percent: u32) -> Cow<'a, [u32]> {
    if percent == 0 || mesh.alpha_cutoff().is_some() || emissive != 0 || mesh.material.vertex_emission || mesh.vertices.is_empty() {
        return mesh.indices[..].into();
    }
    let bounds = Aabb::from_points(
        mesh.vertices.iter().map(|v| crate::origin::vec3(mesh.transform.transform_point3(crate::origin::dvec3(v.position.into())) - origin)),
    );
    let gap = |min: f32, max: f32, near_min: f32, near_max: f32| (near_min - max).max(min - near_max).max(0.0);
    let distance = gap(bounds.min.x, bounds.max.x, near.min.x, near.max.x).max(gap(bounds.min.z, bounds.max.z, near.min.z, near.max.z));
    let scale = mesh.transform.cols[..3].iter().map(|c| c.xyz().mag()).fold(0.0, f64::max) as f32;
    let error = trace_error(distance, percent) / scale.max(1e-9);

    let vertices: &[Vertex] = &mesh.vertices;
    let adapter = VertexDataAdapter::new(bytemuck::cast_slice(vertices), size_of::<Vertex>(), std::mem::offset_of!(Vertex, position))
        .expect("Vertex holds its position");
    let keys: Vec<[f32; 6]> = vertices.iter().map(|v| std::array::from_fn(|i| if i < 3 { v.position[i] } else { v.color[i - 3] })).collect();
    let welded = meshopt::generate_shadow_indices_multi(&mesh.indices, keys.len(), &[VertexStream::new(keys.as_ptr())]);
    // Sparse: it would take the welded-away duplicates for seams and keep them.
    let options = SimplifyOptions::ErrorAbsolute
        | SimplifyOptions::Sparse
        | if mesh.terrain.is_some() { SimplifyOptions::LockBorder } else { SimplifyOptions::Prune };
    meshopt::simplify(&welded, &adapter, 0, error, options, None).into()
}

/// The triangles of `indices` in the mesh, in `space`, and each one's vertex indices. Probe rays can't sample
/// textures, so each carries its material factors times the average of its textures. Front faces
/// wind counter-clockwise: world-space triangles of mirrored meshes swap two vertices, others keep
/// the authored winding (the traversal's inverse-transpose normal keeps them facing out).
fn mesh_triangles(mesh: &Mesh, indices: &[u32], means: &mut TextureMeans, emissive: u32, space: Space<'_>) -> (Vec<GpuTriangle>, Vec<[u32; 3]>) {
    let albedo_mean = texture_mean(&mesh.albedo_texture, true, means);
    let mr_mean = texture_mean(&mesh.metallic_roughness_texture, false, means);
    let factors = &mesh.material;
    // Diffuse transmission: the diffuse albedo keeps 1 − factor, as in `lighting`; one byte holds
    // what passes through (factor × the color's mean: no room for a tint).
    let transmission_mean = texture_mean(&mesh.diffuse_transmission_texture, false, means);
    let transmission_color_mean = texture_mean(&mesh.diffuse_transmission_color_texture, true, means);
    let transmitted = factors.diffuse_transmission * transmission_mean[3];
    let transmission_color = (0..3).map(|c| factors.diffuse_transmission_color[c] * transmission_color_mean[c]).sum::<f32>() / 3.0;
    let albedo: [f32; 3] = std::array::from_fn(|c| factors.base_color[c] * albedo_mean[c] * (1.0 - transmitted));
    let metallic = factors.metallic * mr_mean[2];
    let roughness = factors.roughness * mr_mean[1];
    // Cut-out texels pass `alpha × base color alpha >= cutoff`.
    let cutout = mesh.alpha_cutoff().map(|cutoff| (cutoff, factors.base_color[3]));
    let double_sided = if mesh.double_sided { 1.0 } else { 0.0 };
    let mirrored = matches!(space, Space::World(_)) && mesh.transform.determinant() < 0.0;
    let verts = &mesh.vertices;
    let position = |i: usize| -> [f32; 3] {
        match space {
            Space::World(origin) => crate::origin::vec3(mesh.transform.transform_point3(crate::origin::dvec3(Vec3::from(verts[i].position))) - origin).into(),
            Space::Local => verts[i].position,
            Space::Posed(positions) => positions[i],
        }
    };
    let mut triangles = Vec::with_capacity(indices.len() / 3);
    let mut corners = Vec::with_capacity(indices.len() / 3);
    for &[i0, i1, i2] in indices.as_chunks::<3>().0 {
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
            v0: position(i0),
            albedo_metallic: pack_unorm4x8([albedo[0] * color(0), albedo[1] * color(1), albedo[2] * color(2), metallic]),
            v1: position(i1),
            roughness_coverage: pack_unorm4x8([roughness, coverage, double_sided, transmitted * transmission_color]),
            v2: position(i2),
            emissive: if factors.vertex_emission {
                pack_emissive(std::array::from_fn(|c| (verts[i0].tangent[c] + verts[i1].tangent[c] + verts[i2].tangent[c]) / 3.0), false)
            } else {
                emissive
            },
        });
        corners.push([i0, i1, i2].map(|i| i as u32));
    }
    (triangles, corners)
}

/// `vertices` as `skinning.wgsl` poses them with `skin` (weights, joint matrices): each blended
/// from its joints' matrices by its weights (a joint the skin doesn't supply stays at its bind
/// pose). A skin without a weight per vertex isn't applied, as in the geometry arena.
fn skinned_positions(vertices: &[Vertex], skin: Option<(&[SkinWeights], &[DMat4])>) -> Vec<[f32; 3]> {
    let Some((weights, joints)) = skin.filter(|(w, _)| w.len() == vertices.len()) else {
        return vertices.iter().map(|v| v.position).collect();
    };
    let joint = |j: u32| joints.get(j as usize).copied().unwrap_or_else(DMat4::identity);
    vertices
        .iter()
        .zip(weights.iter())
        .map(|(v, w)| {
            let p = DVec4::new(v.position[0] as f64, v.position[1] as f64, v.position[2] as f64, 1.0);
            let blended = (0..4).filter(|&k| w.weights[k] != 0.0).fold(DVec4::zero(), |sum, k| sum + joint(w.joints[k]) * p * w.weights[k] as f64);
            crate::origin::vec3(blended.truncated()).into()
        })
        .collect()
}

/// The box of a BLAS's root, empty for an empty BLAS.
fn root_bounds(nodes: &[BvhNode]) -> Aabb {
    nodes.first().map_or(Aabb::empty(), |root| Aabb { min: Vec3::from(root.aabb_min), max: Vec3::from(root.aabb_max) })
}

/// The mesh's packed emitted radiance: factor × strength × its emissive texture's mean, flagged
/// `EMISSIVE_AREA_LIGHT` if it is one of the `emitters` lit as area lights.
fn emissive_of(key: EntityKey, mesh: &Mesh, emitters: &HashSet<EntityKey>, texture_means: &mut TextureMeans) -> u32 {
    let mean = texture_mean(&mesh.emissive_texture, true, texture_means);
    let factors = &mesh.material;
    pack_emissive(std::array::from_fn(|c| factors.emissive[c] * factors.emissive_strength * mean[c]), emitters.contains(&key))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Skin;

    #[test]
    fn full_buffers_keep_the_first_that_fit() {
        let half = (10, MAX_BVH_TRIS as u32 / 2);
        assert_eq!(fitting(&[half, half]), [true, true]);
        // One too large is skipped, and smaller ones after it still go in.
        assert_eq!(fitting(&[half, (10, MAX_BVH_TRIS as u32), half, (10, 1)]), [true, false, true, false]);
        assert_eq!(fitting(&[(MAX_BVH_NODES as u32, 1), (1, 1)]), [true, false]);
    }

    #[test]
    fn cells_are_refined_at_once_and_coarsened_a_cell_later() {
        let gap = |cells| cell_gap((0, 0), (cells, -1));
        assert_eq!((gap(0), gap(1), gap(2)), (0.0, 0.0, 128.0));
        let near = trace_error(gap(1), 100);
        let far = trace_error(gap(2), 100);
        let outdated = |error, gap| outdated(error, gap, 100);
        assert!(near < far);
        assert!(outdated(far, gap(1)), "approaching refines");
        assert!(!outdated(near, gap(2)) && outdated(near, gap(3)), "leaving waits a cell");
        assert!(!outdated(far, gap(2)));
    }

    #[test]
    fn far_meshes_are_traced_simpler_and_lights_whole() {
        // 32 × 32 quads of one flat square metre, each with corners of its own.
        let quad = |i: u32| {
            let (x, z) = ((i % 32) as f32 / 32.0, (i / 32) as f32 / 32.0);
            [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)].map(|(a, b)| Vertex {
                position: [x + a / 32.0, 0.01 * ((x + a / 32.0) * 9.0).sin(), z + b / 32.0],
                normal: [0.0, 1.0, 0.0],
                color: [1.0; 3],
                uv: [a, b],
                tangent: [1.0, 0.0, 0.0, 1.0],
            })
        };
        let vertices: Vec<Vertex> = (0..1024).flat_map(quad).collect();
        let indices: Vec<u32> = (0..1024).flat_map(|i| [0, 1, 2, 0, 2, 3].map(|c| 4 * i + c)).collect();
        let mesh = Mesh::new(vertices, indices, None, None);
        let count_at = |percent, emissive, x: f32| {
            let near = Aabb { min: Vec3::new(x, 0.0, 0.0), max: Vec3::new(x + 128.0, 0.0, 128.0) };
            traced_indices(&mesh, emissive, DVec3::zero(), &near, percent).len()
        };
        let count = |emissive, x| count_at(100, emissive, x);
        assert!(count(0, 0.0) < mesh.indices.len() / 2);
        assert!(count(0, 200.0) < count(0, 0.0));
        assert_eq!(count(0, 5000.0), 0, "smaller than the error");
        assert_eq!(count(1, 5000.0), mesh.indices.len());
        assert_eq!(count_at(0, 0, 5000.0), mesh.indices.len(), "off");
        assert!(count_at(25, 0, 0.0) > count(0, 0.0));
    }

    #[test]
    fn traced_meshes_stay_within_their_rays_offset() {
        for percent in [25, 100, 200, 1000] {
            for (distance, _) in TRACE_ERRORS {
                assert!(trace_error(distance, percent) < 0.005 + 0.002 * distance);
            }
        }
    }

    #[test]
    fn distance_is_horizontal_and_zero_inside() {
        let b = Aabb { min: Vec3::new(0.0, 0.0, 0.0), max: Vec3::new(10.0, 5.0, 10.0) };
        assert_eq!(distance_sq(&b, Vec3::new(5.0, 900.0, 5.0)), 0.0);
        assert_eq!(distance_sq(&b, Vec3::new(-3.0, 0.0, 14.0)), 25.0);
    }

    #[test]
    fn far_cells_build_near_their_corner() {
        let at = |x, z| DMat4::from_translation(DVec3::new(x, 1.0, z));
        assert_eq!(mesh_cell(at(-0.5, 127.9), Vec3::zero()), (-1, 0));
        let vertex = |x: f32| Vertex { position: [x, 0.0, 0.0], normal: [0.0; 3], color: [1.0; 3], uv: [0.0; 2], tangent: [0.0; 4] };
        let mesh = Mesh {
            vertices: Arc::new([vertex(0.0), vertex(0.001), vertex(0.002)]),
            indices: Arc::new([0, 1, 2]),
            transform: at(100_000.3, -100_000.3),
            ..Mesh::default()
        };
        let cell = mesh_cell(mesh.transform, local_center(&mesh));
        let (triangles, _) = mesh_triangles(&mesh, &mesh.indices, &mut TextureMeans::new(), 0, Space::World(cell_origin(cell)));
        // 1 mm apart, which world-space f32 at 100 km (8 mm steps) would merge.
        assert!((triangles[0].v1[0] - triangles[0].v0[0] - 0.001).abs() < 1e-5);
        assert!(triangles[0].v0[0] >= 0.0 && triangles[0].v0[0] < crate::origin::CELL_SIZE as f32);
    }

    #[test]
    fn skinned_positions_blend_joints_like_the_shader() {
        let vertex = |x: f32| Vertex { position: [x, 0.0, 0.0], normal: [0.0; 3], color: [1.0; 3], uv: [0.0; 2], tangent: [0.0; 4] };
        let weights = [
            SkinWeights { joints: [0, 1, 0, 0], weights: [0.5, 0.5, 0.0, 0.0] },
            // Joint 7 isn't supplied: it stays at its bind pose.
            SkinWeights { joints: [7, 0, 0, 0], weights: [1.0, 0.0, 0.0, 0.0] },
        ];
        let mesh = Mesh {
            vertices: Arc::new([vertex(1.0), vertex(2.0)]),
            skin: Some(Skin {
                weights: Arc::new(weights),
                joint_matrices: vec![DMat4::from_translation(ultraviolet::DVec3::new(0.0, 2.0, 0.0)), DMat4::from_translation(ultraviolet::DVec3::new(0.0, 0.0, 4.0))],
            }),
            ..Mesh::default()
        };
        let skin = mesh.skin.as_ref().unwrap();
        assert_eq!(skinned_positions(&mesh.vertices, Some((&skin.weights, &skin.joint_matrices))), [[1.0, 1.0, 2.0], [2.0, 0.0, 0.0]]);
    }
}
