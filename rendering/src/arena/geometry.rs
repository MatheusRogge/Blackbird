use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use engine_core::{
    entity::EntityKey,
    world::{EntityHandle, World},
};
use bytemuck::Zeroable;
use offset_allocator::{Allocation, Allocator};
use ultraviolet::DMat4;

use crate::{
    arena::GrowableBuffer,
    bounds::Aabb,
    mesh::{Mesh, SkinWeights, Vertex},
    origin::RenderOrigin,
};

const INITIAL_VERTICES: u32 = 256 * 1024;
const INITIAL_INDICES: u32 = 1024 * 1024;
const INITIAL_INSTANCES: u32 = 1024;
const INITIAL_WEIGHTS: u32 = 64 * 1024;
/// New geometry uploaded per `sync` (bytes); meshes past it wait for the next frame, so a burst of
/// loading doesn't stall one. A single larger mesh still goes up alone.
const UPLOAD_BUDGET: u64 = 16 << 20;

/// Screen pixels a mesh's coarser `Lod` may stray from the full mesh and still be drawn.
const LOD_ERROR_PX: f64 = 1.0;

const SKINNING_SHADER: &str = include_str!("skinning.wgsl");
const SKINNING_WORKGROUP: u32 = 64;

/// Per-mesh entry of the instance buffer. Mirrors `Model` in `gbuffer.wgsl`,
/// `shadow.wgsl` and `lighting.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuModel {
    pub model: [[f32; 4]; 4],
    /// Inverse-transpose of `model`, for normals.
    pub normal: [[f32; 4]; 4],
    /// x: alpha cutoff (0 = never discard), y: 1 if double-sided, z: metallic, w: roughness.
    pub material: [f32; 4],
    pub base_color: [f32; 4],
    /// rgb: emissive factor × strength, w: subsurface thickness (m).
    pub emissive: [f32; 4],
    /// x: transmission factor, y: index of refraction, z: volume thickness (mesh-local),
    /// w: attenuation distance (0 = no absorption).
    pub transmission: [f32; 4],
    /// rgb: volume attenuation color, w: depth (m) of the relief to trace (`Mesh::displacement_texture`).
    pub attenuation: [f32; 4],
    /// rgb: diffuse transmission color, w: diffuse transmission factor.
    pub diffuse_transmission: [f32; 4],
    /// `model` last frame, for motion vectors (`gbuffer`'s velocity target).
    pub prev_model: [[f32; 4]; 4],
    /// x: offset in the vertex buffer from a vertex to its position last frame (a skinned mesh's
    /// previous pose, which `skinning.wgsl` keeps), 0 for the vertex itself; yzw: unused.
    pub motion: [i32; 4],
    /// x: wetness, y: 1 for streaks (`mesh::Wet`), z: wind sway (`MaterialFactors::wind`), w: `Mesh::fade`.
    pub wet: [f32; 4],
    /// Rain ripples: density, speed, radius, strength (0 = none).
    pub ripples: [f32; 4],
    /// Clear coat factor and roughness, anisotropy strength and rotation.
    pub layers: [f32; 4],
    /// rgb: sheen color, w: sheen roughness.
    pub sheen: [f32; 4],
    /// rgb: subsurface scatter color, w: subsurface radius (m, 0 = none).
    pub subsurface: [f32; 4],
    /// x: 1 for hair, y: strand direction, z: highlight shift (`MaterialFactors::hair`), w: 1 for
    /// `MaterialFactors::vertex_emission`.
    pub hair: [f32; 4],
}

/// Where a mesh lives inside the shared geometry buffers. `instance` indexes
/// the instance buffer and is passed as the draw's first instance.
#[derive(Clone, Debug)]
pub struct MeshDraw {
    pub base_vertex: i32,
    pub indices: Range<u32>,
    pub instance: u32,
    /// Local-space bounds of the vertices.
    pub bounds: Aabb,
    /// Equal for meshes sharing vertex and index data, so draws can be
    /// grouped into one instanced call.
    pub geometry: u32,
}

impl MeshDraw {
    pub fn instances(&self) -> Range<u32> {
        self.instance..self.instance + 1
    }
}

/// A mesh's shared data, by the addresses of its `Arc`s. The arena holds a clone of both, so
/// neither can be freed (and its address reused) while the entry exists.
type GeometryKey = (usize, usize);

fn geometry_key(mesh: &Mesh) -> GeometryKey {
    (Arc::as_ptr(&mesh.vertices) as *const () as usize, Arc::as_ptr(&mesh.indices) as *const () as usize)
}

/// The address of a skin's weights, if it has one for every vertex (a mismatched skin is drawn
/// unskinned).
fn skin_key(mesh: &Mesh) -> Option<usize> {
    mesh.skin.as_ref().filter(|s| s.weights.len() == mesh.vertices.len()).map(|s| Arc::as_ptr(&s.weights) as *const () as usize)
}

struct Geometry {
    vertex: Slot,
    index: Slot,
    id: u32,
    base_vertex: i32,
    indices: Range<u32>,
    /// Each coarser level's index range and error (mesh-local units), finest first.
    lods: Vec<(Range<u32>, f32)>,
    bounds: Aabb,
    /// `uv_density` of its triangles.
    uv_density: f32,
    /// Live meshes using it; freed at 0.
    users: u32,
    _data: (Arc<[Vertex]>, Arc<[u32]>),
}

/// A skin's per-vertex weights, by the address of their `Arc`, shared like `Geometry`.
struct Weights {
    allocation: Slot,
    /// Joints the weights reference: the matrices a skin must supply.
    joint_count: u32,
    users: u32,
    _data: Arc<[SkinWeights]>,
}

/// A skinned mesh's own vertex range, which `skin` writes from its bind pose every frame, and a
/// second one holding last frame's positions there.
struct Skinned {
    output: Slot,
    previous: Slot,
    /// `output` holds a pose (the first skinning has nothing to move to `previous`).
    posed: bool,
    weights: usize,
    source: u32,
    count: u32,
    bind_bounds: Aabb,
}

struct MeshSlot {
    geometry: GeometryKey,
    skin: Option<Skinned>,
    draw: MeshDraw,
    /// Its transform last frame.
    transform: DMat4,
    /// UV units per pixel at its nearest on screen, or 0 (full texture detail) before a camera
    /// sees it.
    uv_per_pixel: f32,
}

/// Mirrors `Job` in skinning.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SkinJob {
    src: u32,
    dst: u32,
    count: u32,
    weights: u32,
    matrices: u32,
    prev: u32,
    /// 1 on the first skinning, whose previous pose is itself.
    fresh: u32,
    _pad: u32,
}

struct Skinning {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    matrices: GrowableBuffer,
    jobs: GrowableBuffer,
}

impl Skinning {
    fn new(device: &wgpu::Device) -> Self {
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("skinning_bgl"),
            entries: &[storage(0, false), storage(1, true), storage(2, true), storage(3, true)],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("skinning"),
            source: wgpu::ShaderSource::Wgsl(SKINNING_SHADER.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("skinning"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("skinning_layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            })),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        Self { pipeline, layout, matrices: GrowableBuffer::new("skin_matrices", usage), jobs: GrowableBuffer::new("skin_jobs", usage) }
    }
}

/// An element range in a `Pool`.
#[derive(Clone, Copy)]
struct Slot {
    offset: u32,
    region: usize,
    allocation: Allocation,
}

/// A buffer sub-allocated in regions: growing copies the buffer into a bigger one on the GPU and
/// adds a region for the new space, so live data keeps its offsets.
struct Pool {
    label: &'static str,
    usage: wgpu::BufferUsages,
    buffer: wgpu::Buffer,
    /// Each region's first element and its allocator.
    regions: Vec<(u32, Allocator)>,
    capacity: u32,
    used: u32,
    stride: u64,
    /// Times the buffer was replaced.
    grows: u64,
}

impl Pool {
    fn new(device: &wgpu::Device, label: &'static str, usage: wgpu::BufferUsages, stride: u64, capacity: u32) -> Self {
        let usage = usage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        Self {
            buffer: Self::create(device, label, usage, stride, capacity),
            label,
            usage,
            regions: vec![(0, Allocator::new(capacity))],
            capacity,
            used: 0,
            stride,
            grows: 0,
        }
    }

    fn create(device: &wgpu::Device, label: &str, usage: wgpu::BufferUsages, stride: u64, capacity: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: capacity as u64 * stride, usage, mapped_at_creation: false })
    }

    fn alloc(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &[u8]) -> Option<Slot> {
        let slot = self.reserve(device, queue, (data.len() as u64 / self.stride) as u32)?;
        queue.write_buffer(&self.buffer, slot.offset as u64 * self.stride, data);
        Some(slot)
    }

    /// Room for `count` elements, left as it is; grows the pool if none is free.
    fn reserve(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, count: u32) -> Option<Slot> {
        loop {
            for (region, (base, allocator)) in self.regions.iter_mut().enumerate() {
                if let Some(allocation) = allocator.allocate(count) {
                    self.used += allocator.allocation_size(allocation);
                    return Some(Slot { offset: *base + allocation.offset, region, allocation });
                }
            }
            if !self.grow(device, queue, count) {
                log::error!("{} cannot fit {count} more elements", self.label);
                return None;
            }
        }
    }

    /// Adds room for at least `count` elements (and at least doubles), copying the old buffer
    /// over in a submission of its own, so the frame's earlier writes to it land first.
    fn grow(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, count: u32) -> bool {
        // The allocator rounds sizes up to its bins, by up to an eighth.
        let added = self.capacity.max(count.saturating_add(count / 8 + 64));
        let capacity = self.capacity.saturating_add(added);
        if capacity == self.capacity {
            return false;
        }
        let buffer = Self::create(device, self.label, self.usage, self.stride, capacity);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(self.label) });
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &buffer, 0, self.capacity as u64 * self.stride);
        queue.submit([encoder.finish()]);
        self.regions.push((self.capacity, Allocator::new(capacity - self.capacity)));
        self.buffer = buffer;
        self.capacity = capacity;
        self.grows += 1;
        true
    }

    fn free(&mut self, slot: Slot) {
        let allocator = &mut self.regions[slot.region].1;
        self.used -= allocator.allocation_size(slot.allocation);
        allocator.free(slot.allocation);
    }
}

/// Vertex and index data for every `Mesh` in the world, sub-allocated from one vertex buffer and
/// one index buffer that grow on demand (`Pool`), plus a storage buffer of per-mesh models
/// rewritten every frame. Meshes sharing their `vertices` and `indices` `Arc`s share one upload,
/// and each `sync` uploads at most `UPLOAD_BUDGET` of new geometry. Draw with
/// `draw_indexed(draw.indices, draw.base_vertex, draw.instances())` after binding both buffers and
/// the instance buffer.
pub struct GeometryArena {
    vertices: Pool,
    indices: Pool,
    weights: Pool,
    skin_weights: HashMap<usize, Weights>,
    skinning: Skinning,
    instances: wgpu::Buffer,
    instance_capacity: u32,
    free_instances: Vec<u32>,
    next_instance: u32,
    geometries: HashMap<GeometryKey, Geometry>,
    next_geometry: u32,
    meshes: HashMap<EntityKey, MeshSlot>,
    generation: u64,
    origin: RenderOrigin,
}

impl GeometryArena {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_capacity(device, INITIAL_VERTICES, INITIAL_INDICES, INITIAL_WEIGHTS, INITIAL_INSTANCES)
    }

    pub fn instance_layout_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(size_of::<GpuModel>() as u64),
            },
            count: None,
        }
    }

    fn create_instances(device: &wgpu::Device, capacity: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("geometry_instances"),
            size: capacity as u64 * size_of::<GpuModel>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn with_capacity(device: &wgpu::Device, vertices: u32, indices: u32, weights: u32, instances: u32) -> Self {
        Self {
            vertices: Pool::new(
                device,
                "geometry_vertices",
                // Storage for `skin` to write skinned vertices.
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
                size_of::<Vertex>() as u64,
                vertices,
            ),
            weights: Pool::new(device, "geometry_skin_weights", wgpu::BufferUsages::STORAGE, size_of::<SkinWeights>() as u64, weights),
            skin_weights: HashMap::new(),
            skinning: Skinning::new(device),
            indices: Pool::new(
                device,
                "geometry_indices",
                wgpu::BufferUsages::INDEX,
                size_of::<u32>() as u64,
                indices,
            ),
            instances: Self::create_instances(device, instances),
            instance_capacity: instances,
            free_instances: Vec::new(),
            next_instance: 0,
            geometries: HashMap::new(),
            next_geometry: 0,
            meshes: HashMap::new(),
            generation: 0,
            origin: RenderOrigin::default(),
        }
    }

    /// Uploads geometry that is new since the last call, frees what no mesh uses any more and
    /// rewrites every mesh's model. A mesh whose `vertices` / `indices` were replaced by new
    /// `Arc`s moves to the new data; vertices edited in place keep their old GPU data. Models and
    /// skinned vertices are relative to `origin`.
    pub fn sync(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &World, origin: RenderOrigin, view_height: u32) {
        if std::mem::replace(&mut self.origin, origin).generation != origin.generation {
            // Last frame's skinned vertices are relative to the old origin: no motion this frame.
            for skinned in self.meshes.values_mut().filter_map(|slot| slot.skin.as_mut()) {
                skinned.posed = false;
            }
        }
        let meshes = world.get_entity_handles::<Mesh>();
        let live: HashMap<EntityKey, (GeometryKey, Option<usize>)> =
            meshes.iter().map(|h| (h.id, (geometry_key(h.entity), skin_key(h.entity)))).collect();

        let (geometries, free_instances) = (&mut self.geometries, &mut self.free_instances);
        let (vertices, skin_weights) = (&mut self.vertices, &mut self.skin_weights);
        self.meshes.retain(|key, slot| {
            let keep = live.get(key) == Some(&(slot.geometry, slot.skin.as_ref().map(|s| s.weights)));
            if !keep {
                if let Some(geometry) = geometries.get_mut(&slot.geometry) {
                    geometry.users -= 1;
                }
                if let Some(skinned) = &slot.skin {
                    vertices.free(skinned.output);
                    vertices.free(skinned.previous);
                    if let Some(weights) = skin_weights.get_mut(&skinned.weights) {
                        weights.users -= 1;
                    }
                }
                free_instances.push(slot.draw.instance);
            }
            keep
        });

        let mut uploaded = 0;
        for handle in &meshes {
            if uploaded >= UPLOAD_BUDGET {
                break;
            }
            if self.meshes.contains_key(&handle.id) || handle.entity.indices.is_empty() {
                continue;
            }
            uploaded += self.insert(device, queue, handle.id, handle.entity).unwrap_or(0);
        }

        let (vertices, indices) = (&mut self.vertices, &mut self.indices);
        self.geometries.retain(|_, geometry| {
            let keep = geometry.users > 0;
            if !keep {
                vertices.free(geometry.vertex);
                indices.free(geometry.index);
            }
            keep
        });
        let weights = &mut self.weights;
        self.skin_weights.retain(|_, w| {
            let keep = w.users > 0;
            if !keep {
                weights.free(w.allocation);
            }
            keep
        });

        self.skin(device, queue, &meshes);
        if let Some(camera) = crate::camera::active(world) {
            self.select_lods(&meshes, camera, view_height);
        }
        self.write_instances(device, queue, &meshes);
    }

    /// Points each unskinned mesh's draw at its coarsest level whose error, seen from `camera`
    /// at the nearest point of its bounds, stays under `LOD_ERROR_PX`, and sets every mesh's
    /// `uv_per_pixel` there.
    fn select_lods(&mut self, meshes: &[EntityHandle<'_, Mesh>], camera: &crate::camera::Camera, view_height: u32) {
        let px_per_unit = f64::from(view_height) / (2.0 * f64::from(camera.fovy * 0.5).tan());
        for handle in meshes {
            let Some(slot) = self.meshes.get_mut(&handle.id) else { continue };
            let geometry = &self.geometries[&slot.geometry];
            let distance = lod_distance(handle.entity.transform, &geometry.bounds, camera.eye);
            // Pixels per mesh-local unit.
            let pixels = px_per_unit * scale_of(handle.entity.transform) / distance;
            slot.uv_per_pixel = (f64::from(geometry.uv_density) / pixels) as f32;
            if slot.skin.is_some() || geometry.lods.is_empty() {
                continue;
            }
            slot.draw.indices = geometry
                .lods
                .iter()
                .take_while(|(_, error)| f64::from(*error) * pixels <= LOD_ERROR_PX)
                .last()
                .map_or_else(|| geometry.indices.clone(), |(range, _)| range.clone());
        }
    }

    /// Writes every skinned mesh's vertices for this frame's joint matrices into its own range,
    /// in a submission of its own (before the frame's, so every pass draws them), and moves its
    /// bounds to enclose them: the union of its bind-pose bounds under each joint matrix, which
    /// holds every blend of them.
    fn skin(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, meshes: &[EntityHandle<'_, Mesh>]) {
        let mut jobs = Vec::new();
        let mut matrices: Vec<[[f32; 4]; 4]> = Vec::new();
        let mut widest = 0;
        for handle in meshes {
            let (Some(slot), Some(skin)) = (self.meshes.get_mut(&handle.id), &handle.entity.skin) else { continue };
            let Some(skinned) = slot.skin.as_mut() else { continue };
            let weights = &self.skin_weights[&skinned.weights];
            let first = matrices.len() as u32;
            // Joints a skin doesn't supply stay at their bind pose.
            let joints = (0..weights.joint_count as usize).map(|j| skin.joint_matrices.get(j).copied().unwrap_or_else(DMat4::identity));
            let mut bounds = Aabb::empty();
            for m in joints {
                bounds = bounds.union(&skinned.bind_bounds.transformed(crate::origin::mat4(m)));
                matrices.push(self.origin.matrix(m).into());
            }
            slot.draw.bounds = bounds;
            widest = widest.max(skinned.count);
            jobs.push(SkinJob {
                src: skinned.source,
                dst: skinned.output.offset,
                count: skinned.count,
                weights: weights.allocation.offset,
                matrices: first,
                prev: skinned.previous.offset,
                fresh: u32::from(!skinned.posed),
                _pad: 0,
            });
            skinned.posed = true;
        }
        if jobs.is_empty() {
            return;
        }
        let skinning = &mut self.skinning;
        queue.write_buffer(skinning.matrices.fit(device, size_of_val(matrices.as_slice()) as u64), 0, bytemuck::cast_slice(&matrices));
        queue.write_buffer(skinning.jobs.fit(device, size_of_val(jobs.as_slice()) as u64), 0, bytemuck::cast_slice(&jobs));
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("skinning_bg"),
            layout: &skinning.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.vertices.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.weights.buffer.as_entire_binding() },
                skinning.matrices.entry(2),
                skinning.jobs.entry(3),
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("skinning") });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("skinning"), timestamp_writes: None });
            pass.set_pipeline(&skinning.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(widest.div_ceil(SKINNING_WORKGROUP), jobs.len() as u32, 1);
        }
        queue.submit([encoder.finish()]);
    }

    fn write_instances(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, meshes: &[EntityHandle<'_, Mesh>]) {
        if self.next_instance > self.instance_capacity {
            self.instance_capacity = self.next_instance.next_power_of_two();
            self.instances = Self::create_instances(device, self.instance_capacity);
            self.generation += 1;
        }

        let mut models = vec![GpuModel::zeroed(); self.next_instance as usize];
        for handle in meshes {
            if let Some(slot) = self.meshes.get_mut(&handle.id) {
                let mut model = gpu_model(handle.entity, self.origin);
                model.prev_model = self.origin.matrix(slot.transform).into();
                model.motion[0] = slot.skin.as_ref().map_or(0, |s| s.previous.offset as i32 - s.output.offset as i32);
                slot.transform = handle.entity.transform;
                models[slot.draw.instance as usize] = model;
            }
        }

        if !models.is_empty() {
            queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(&models));
        }
    }

    /// Gives `key` an instance slot on `mesh`'s geometry, uploading it if it's new. The bytes
    /// uploaded, or `None` if it doesn't fit.
    fn insert(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, key: EntityKey, mesh: &Mesh) -> Option<u64> {
        let geometry_key = geometry_key(mesh);
        let mut uploaded = 0;
        if !self.geometries.contains_key(&geometry_key) {
            let vertices = mesh.get_vertex_buffer_content();
            let all_indices: Vec<u32> = mesh.indices.iter().chain(mesh.lod_indices.iter()).copied().collect();
            let indices: &[u8] = bytemuck::cast_slice(&all_indices);
            let vertex = self.vertices.alloc(device, queue, vertices)?;
            let Some(index) = self.indices.alloc(device, queue, indices) else {
                self.vertices.free(vertex);
                return None;
            };
            uploaded += (vertices.len() + indices.len()) as u64;
            self.next_geometry += 1;
            self.geometries.insert(
                geometry_key,
                Geometry {
                    vertex,
                    index,
                    id: self.next_geometry,
                    base_vertex: vertex.offset as i32,
                    indices: index.offset..index.offset + mesh.indices.len() as u32,
                    lods: mesh
                        .lods
                        .iter()
                        .map(|lod| {
                            let start = index.offset + mesh.indices.len() as u32 + lod.start;
                            (start..start + lod.count, lod.error)
                        })
                        .collect(),
                    bounds: Aabb::from_points(mesh.vertices.iter().map(|v| v.position.into())),
                    uv_density: uv_density(&mesh.vertices, &mesh.indices),
                    users: 0,
                    _data: (Arc::clone(&mesh.vertices), Arc::clone(&mesh.indices)),
                },
            );
        }
        let skin = match (&mesh.skin, skin_key(mesh)) {
            (Some(skin), Some(weights_key)) => {
                if !self.skin_weights.contains_key(&weights_key) {
                    let data = bytemuck::cast_slice(&skin.weights);
                    let allocation = self.weights.alloc(device, queue, data)?;
                    uploaded += data.len() as u64;
                    let joint_count = skin.weights.iter().flat_map(|w| w.joints).max().map_or(0, |j| j + 1);
                    self.skin_weights.insert(weights_key, Weights { allocation, joint_count, users: 0, _data: Arc::clone(&skin.weights) });
                }
                let output = self.vertices.reserve(device, queue, mesh.vertices.len() as u32)?;
                let Some(previous) = self.vertices.reserve(device, queue, mesh.vertices.len() as u32) else {
                    self.vertices.free(output);
                    return None;
                };
                self.skin_weights.get_mut(&weights_key).expect("inserted above").users += 1;
                self.next_geometry += 1;
                Some(Skinned {
                    output,
                    previous,
                    posed: false,
                    weights: weights_key,
                    source: 0,
                    count: mesh.vertices.len() as u32,
                    bind_bounds: Aabb::empty(),
                })
            }
            _ => None,
        };
        let geometry = self.geometries.get_mut(&geometry_key).expect("inserted above");
        geometry.users += 1;

        let instance = self.free_instances.pop().unwrap_or_else(|| {
            self.next_instance += 1;
            self.next_instance - 1
        });
        // A skinned mesh draws its own vertices, so it is never instanced with another.
        let (draw, skin) = match skin {
            Some(skinned) => (
                MeshDraw { base_vertex: skinned.output.offset as i32, indices: geometry.indices.clone(), instance, bounds: geometry.bounds, geometry: self.next_geometry },
                Some(Skinned { source: geometry.base_vertex as u32, bind_bounds: geometry.bounds, ..skinned }),
            ),
            None => (
                MeshDraw { base_vertex: geometry.base_vertex, indices: geometry.indices.clone(), instance, bounds: geometry.bounds, geometry: geometry.id },
                None,
            ),
        };
        self.meshes.insert(key, MeshSlot { geometry: geometry_key, skin, draw, transform: mesh.transform, uv_per_pixel: 0.0 });
        Some(uploaded)
    }

    pub fn get(&self, key: EntityKey) -> Option<&MeshDraw> {
        self.meshes.get(&key).map(|slot| &slot.draw)
    }

    /// UV units a pixel spans on `key`'s mesh where it is nearest the camera (texture streaming's
    /// measure of detail: a texture `n` texels wide needs its mip `log2(n · uv_per_pixel)`), or 0
    /// for full detail if the mesh isn't in the arena or no camera has seen it.
    pub fn uv_per_pixel(&self, key: EntityKey) -> f32 {
        self.meshes.get(&key).map_or(0.0, |slot| slot.uv_per_pixel)
    }

    pub fn vertex_buffer(&self) -> &wgpu::Buffer {
        &self.vertices.buffer
    }

    pub fn index_buffer(&self) -> &wgpu::Buffer {
        &self.indices.buffer
    }

    pub fn instance_buffer(&self) -> &wgpu::Buffer {
        &self.instances
    }

    /// Bumped every time a backing buffer is replaced. Rebuild bind groups that
    /// reference `instance_buffer()` when it changes.
    pub fn generation(&self) -> u64 {
        self.generation + self.vertices.grows + self.indices.grows
    }

    pub fn vertex_usage(&self) -> (u32, u32) {
        (self.vertices.used, self.vertices.capacity)
    }

    pub fn index_usage(&self) -> (u32, u32) {
        (self.indices.used, self.indices.capacity)
    }
}

fn gpu_model(mesh: &Mesh, origin: RenderOrigin) -> GpuModel {
    let transform = origin.matrix(mesh.transform);
    let m = &mesh.material;
    let [er, eg, eb] = m.emissive.map(|c| c * m.emissive_strength);
    let [ar, ag, ab] = m.attenuation_color;
    let [dr, dg, db] = m.diffuse_transmission_color;
    let distance = if m.attenuation_distance.is_finite() { m.attenuation_distance } else { 0.0 };
    GpuModel {
        model: transform.into(),
        normal: transform.inversed().transposed().into(),
        material: [mesh.alpha_cutoff().unwrap_or(0.0), if mesh.double_sided { 1.0 } else { 0.0 }, m.metallic, m.roughness],
        base_color: m.base_color,
        emissive: [er, eg, eb, m.subsurface_thickness],
        transmission: [m.transmission, m.ior, m.thickness, distance],
        attenuation: [ar, ag, ab, if mesh.displacement_texture.is_some() { m.displacement } else { 0.0 }],
        diffuse_transmission: [dr, dg, db, m.diffuse_transmission],
        prev_model: transform.into(),
        motion: [0; 4],
        wet: [m.wet.wetness, if m.wet.streaks { 1.0 } else { 0.0 }, m.wind, mesh.fade],
        ripples: m.wet.ripples.map_or([0.0; 4], |r| [r.density, r.speed, r.radius, r.strength]),
        layers: [m.clearcoat, m.clearcoat_roughness, m.anisotropy, m.anisotropy_rotation],
        sheen: [m.sheen_color[0], m.sheen_color[1], m.sheen_color[2], m.sheen_roughness],
        subsurface: [m.subsurface_color[0], m.subsurface_color[1], m.subsurface_color[2], m.subsurface_radius],
        hair: {
            let [x, y, z] = m.hair.map_or([0.0; 3], |h| [1.0, h.direction, h.shift]);
            [x, y, z, if m.vertex_emission { 1.0 } else { 0.0 }]
        },
    }
}

/// Distance from `eye` to the nearest point of the sphere around `bounds` (mesh-local) placed by
/// `transform`, at least a centimetre.
fn lod_distance(transform: DMat4, bounds: &Aabb, eye: ultraviolet::DVec3) -> f64 {
    let center = (bounds.min + bounds.max) * 0.5;
    let center = transform.transform_point3(ultraviolet::DVec3::new(center.x.into(), center.y.into(), center.z.into()));
    let radius = f64::from((bounds.max - bounds.min).mag() * 0.5) * scale_of(transform);
    ((center - eye).mag() - radius).max(0.01)
}

/// UV units per mesh-local unit of length over `indices`' triangles: the square root of their UV
/// area over their surface area. 0 without UV area.
fn uv_density(vertices: &[Vertex], indices: &[u32]) -> f32 {
    let (mut surface, mut uv) = (0.0f64, 0.0f64);
    for tri in indices.as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| &vertices[i as usize]);
        let edge = |p: [f32; 3], q: [f32; 3]| ultraviolet::DVec3::new((q[0] - p[0]).into(), (q[1] - p[1]).into(), (q[2] - p[2]).into());
        surface += edge(a.position, b.position).cross(edge(a.position, c.position)).mag();
        let (u1, v1) = (f64::from(b.uv[0] - a.uv[0]), f64::from(b.uv[1] - a.uv[1]));
        let (u2, v2) = (f64::from(c.uv[0] - a.uv[0]), f64::from(c.uv[1] - a.uv[1]));
        uv += (u1 * v2 - u2 * v1).abs();
    }
    if surface > 0.0 { (uv / surface).sqrt() as f32 } else { 0.0 }
}

/// The largest scale `transform` applies along any axis.
fn scale_of(transform: DMat4) -> f64 {
    (0..3).map(|i| transform.cols[i].xyz().mag()).fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ultraviolet::{DVec3, Vec3};

    #[test]
    fn uv_density_is_uv_length_per_unit() {
        let vertex = |position: [f32; 3], uv: [f32; 2]| Vertex { position, normal: [0.0, 1.0, 0.0], color: [1.0; 3], uv, tangent: [1.0, 0.0, 0.0, 1.0] };
        // A 2×2 quad mapped to one UV tile: half a UV unit per unit.
        let quad = [vertex([0.0; 3], [0.0, 0.0]), vertex([2.0, 0.0, 0.0], [1.0, 0.0]), vertex([0.0, 0.0, 2.0], [0.0, 1.0]), vertex([2.0, 0.0, 2.0], [1.0, 1.0])];
        assert!((uv_density(&quad, &[0, 2, 1, 1, 2, 3]) - 0.5).abs() < 1e-6);
        assert_eq!(uv_density(&quad, &[]), 0.0);
    }

    #[test]
    fn lod_distance_is_to_the_scaled_bounds_from_the_eye() {
        let bounds = Aabb { min: Vec3::new(-1.0, -1.0, -1.0), max: Vec3::new(1.0, 1.0, 1.0) };
        let placed = DMat4::from_translation(DVec3::new(100.0, 0.0, 0.0)) * DMat4::from_scale(2.0);
        assert_eq!(scale_of(placed), 2.0);
        let radius = 2.0 * 3f64.sqrt();
        assert!((lod_distance(placed, &bounds, DVec3::zero()) - (100.0 - radius)).abs() < 1e-4);
        // From inside its bounds a mesh is as close as can be.
        assert_eq!(lod_distance(placed, &bounds, DVec3::new(100.0, 1.0, 0.0)), 0.01);
    }
}
