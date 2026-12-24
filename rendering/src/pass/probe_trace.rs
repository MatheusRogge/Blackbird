use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use bytemuck::{Pod, Zeroable};
use engine_core::world::World;
use ultraviolet::Mat4;

use crate::{
    graph::{NodeId, RenderGraph},
    pass::{
        Pass, PassContext, PassDesc,
        bvh_upload::BvhOutputs,
        probe_atlas::{ProbeAtlasOutputs, ProbeSlice, PROBE_CASCADES, PROBE_COUNT, RAYS_PER_PROBE},
        light_upload::LightBuffers,
    },
    resource::{ResourceDescriptor, ResourceId},
    shader::ShaderAsset,
};

const RAY_BUFFER_SIZE: u64 = (PROBE_CASCADES * PROBE_COUNT * RAYS_PER_PROBE * 16) as u64;
/// Mirrors `@workgroup_size` of `probe_trace.wgsl`'s `main`.
const WORKGROUP_SIZE: u32 = 64;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ProbeTraceFrame {
    frame_rotation: [[f32; 4]; 3], // mat3x3 col-major, each col padded → 48 bytes
    inv_view: [[f32; 4]; 4],       // mat4x4 → 64 bytes
    frame_index: u32,              // offset 112
    /// The probes traced: index ≡ phase (mod interval).
    phase: u32,                    // offset 116
    interval: u32,                 // offset 120
    _pad: u32,                     // offset 124 → total 128 bytes
}

pub struct ProbeTraceOutputs {
    pub ray_radiance_id: ResourceId,
    pub ray_direction_id: ResourceId,
    /// `ProbeTraceFrame`, for `probe_update`'s slice.
    pub frame_uniform_id: ResourceId,
}

pub struct ProbeTracePass {
    node_id: Option<NodeId>,
    bvh_nodes_id: ResourceId,
    bvh_tris_id: ResourceId,
    bvh_info_id: ResourceId,
    bvh_instances_id: ResourceId,
    probe_params_id: ResourceId,
    sky_buffer_id: ResourceId,
    sky_panorama_id: ResourceId,
    cloud_shadow_id: ResourceId,
    cloud_shadow_params_id: ResourceId,
    point_buffer_id: ResourceId,
    spot_buffer_id: ResourceId,
    area_buffer_id: ResourceId,
    counts_buffer_id: ResourceId,
    ray_radiance_id: ResourceId,
    ray_direction_id: ResourceId,
    irradiance_atlas_ids: [ResourceId; 2],
    visibility_atlas_ids: [ResourceId; 2],
    current_atlas: Arc<AtomicUsize>,
    update_slice: Arc<Mutex<ProbeSlice>>,
    bvh_ready: Arc<AtomicBool>,
    pipeline: Option<(wgpu::ComputePipeline, wgpu::BindGroupLayout, wgpu::Sampler)>,
    /// `bind_groups[i]` reads probe atlas `i`, for the bounces after the first. The atlases are
    /// `history_reads`: `probe_update` writes them from this pass's rays.
    bind_groups: [Option<wgpu::BindGroup>; 2],
    frame_uniform_id: ResourceId,
    frame_index: u32,
    shader: ShaderAsset,
}

impl ProbeTracePass {
    pub fn new(
        graph: &mut RenderGraph,
        bvh: &BvhOutputs,
        probe_atlas: &ProbeAtlasOutputs,
        light_buffers: &LightBuffers,
        shader: ShaderAsset,
    ) -> (Self, ProbeTraceOutputs) {
        let ray_radiance_id = graph.alloc_resource_id(ResourceDescriptor::Buffer {
            size: RAY_BUFFER_SIZE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let ray_direction_id = graph.alloc_resource_id(ResourceDescriptor::Buffer {
            size: RAY_BUFFER_SIZE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let frame_uniform_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: std::mem::size_of::<ProbeTraceFrame>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let outputs = ProbeTraceOutputs { ray_radiance_id, ray_direction_id, frame_uniform_id };

        (
            Self {
                node_id: None,
                bvh_nodes_id: bvh.nodes_id,
                bvh_tris_id: bvh.tris_id,
                bvh_info_id: bvh.info_id,
                bvh_instances_id: bvh.instances_id,
                probe_params_id: probe_atlas.probe_params_id,
                sky_buffer_id: light_buffers.sky_buffer_id,
                sky_panorama_id: light_buffers.sky_panorama_id,
                cloud_shadow_id: light_buffers.cloud_shadow_id,
                cloud_shadow_params_id: light_buffers.cloud_shadow_params_id,
                point_buffer_id: light_buffers.point_buffer_id,
                spot_buffer_id: light_buffers.spot_buffer_id,
                area_buffer_id: light_buffers.area_buffer_id,
                counts_buffer_id: light_buffers.counts_buffer_id,
                ray_radiance_id,
                ray_direction_id,
                irradiance_atlas_ids: probe_atlas.irradiance_atlas_ids,
                visibility_atlas_ids: probe_atlas.visibility_atlas_ids,
                current_atlas: Arc::clone(&probe_atlas.current_atlas),
                update_slice: Arc::clone(&probe_atlas.update_slice),
                bvh_ready: Arc::clone(&bvh.ready),
                pipeline: None,
                bind_groups: [None, None],
                frame_uniform_id,
                frame_index: 0,
                shader,
            },
            outputs,
        )
    }
}

fn make_frame_rotation(frame_index: u32) -> [[f32; 4]; 3] {
    let angle = (frame_index as f32) * 2.399_963;
    let t = frame_index as f32;
    let x = (t * 0.7132).sin();
    let y = (t * 0.3541).cos();
    let z = (t * 0.5234).sin();
    let len = (x * x + y * y + z * z).sqrt().max(1e-6);
    let (x, y, z) = (x / len, y / len, z / len);
    let c = angle.cos();
    let s = angle.sin();
    let t1 = 1.0 - c;
    [
        [t1 * x * x + c,     t1 * x * y + s * z, t1 * x * z - s * y, 0.0],
        [t1 * x * y - s * z, t1 * y * y + c,     t1 * y * z + s * x, 0.0],
        [t1 * x * z + s * y, t1 * y * z - s * x, t1 * z * z + c,     0.0],
    ]
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn mat4_to_cols(m: Mat4) -> [[f32; 4]; 4] {
    let c = m.cols;
    [c[0].into(), c[1].into(), c[2].into(), c[3].into()]
}

impl PassDesc for ProbeTracePass {
    fn name(&self) -> &'static str {
        "probe_trace"
    }

    fn reads(&self) -> Vec<ResourceId> {
        vec![
            self.bvh_nodes_id,
            self.bvh_tris_id,
            self.bvh_info_id,
            self.bvh_instances_id,
            self.probe_params_id,
            self.sky_buffer_id,
            self.sky_panorama_id,
            self.cloud_shadow_id,
            self.cloud_shadow_params_id,
            self.point_buffer_id,
            self.spot_buffer_id,
            self.area_buffer_id,
            self.counts_buffer_id,
        ]
    }

    fn history_reads(&self) -> Vec<ResourceId> {
        [self.irradiance_atlas_ids, self.visibility_atlas_ids].concat()
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![self.ray_radiance_id, self.ray_direction_id, self.frame_uniform_id]
    }
}

impl Pass for ProbeTracePass {
    fn bind_node_id(&mut self, node_id: NodeId) {
        self.node_id = Some(node_id);
    }

    fn execute(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassContext<'_>,
        world: &World,
    ) {
        if self.pipeline.is_none() {
            let module = self
                .shader
                .compile(device)
                .expect("probe_trace shader compile failed");

            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("probe_trace_bgl"),
                entries: &[
                    // 0: BVH nodes
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // 1: BVH triangles
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // 2: BVH info
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // 3: probe params
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // 4: sky lights (storage)
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // 5: light counts
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // 6: frame uniform
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // 7: ray_radiance output
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // 8: ray_direction output
                    wgpu::BindGroupLayoutEntry {
                        binding: 8,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // 9-11: point, spot and area lights
                    storage_entry(9),
                    storage_entry(10),
                    storage_entry(11),
                    // 12-14: the current probe atlases and their sampler
                    texture_entry(12),
                    texture_entry(13),
                    wgpu::BindGroupLayoutEntry {
                        binding: 14,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    // 15: BVH instances
                    storage_entry(15),
                    // 16: the sky with its clouds by direction
                    texture_entry(16),
                    // 17, 18: the cloud shadow map and its CloudShadow
                    texture_entry(17),
                    wgpu::BindGroupLayoutEntry {
                        binding: 18,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                        count: None,
                    },
                ],
            });

            let pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("probe_trace_pipeline_layout"),
                    bind_group_layouts: &[Some(&bgl)],
                    immediate_size: 0,
                });

            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("probe_trace_pipeline"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("probe_trace_atlas"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            });
            self.pipeline = Some((pipeline, bgl, sampler));
        }

        // Rays into an empty BVH would land in the probes as black, at the hysteresis-free first
        // update, leaving them to climb out slowly once it's built (the static BLAS is built off
        // the render thread, so the first frames have none).
        if !self.bvh_ready.load(Ordering::Relaxed) {
            return;
        }
        self.frame_index = self.frame_index.wrapping_add(1);
        let slice = *self.update_slice.lock().expect("update_slice poisoned");

        let Some(&bvh_nodes_buf) = ctx.buffers.get(&self.bvh_nodes_id) else { return };
        let Some(&bvh_tris_buf) = ctx.buffers.get(&self.bvh_tris_id) else { return };
        let Some(&bvh_info_buf) = ctx.buffers.get(&self.bvh_info_id) else { return };
        let Some(&bvh_instances_buf) = ctx.buffers.get(&self.bvh_instances_id) else { return };
        let Some(&probe_params_buf) = ctx.buffers.get(&self.probe_params_id) else { return };
        let Some(&sky_buf) = ctx.buffers.get(&self.sky_buffer_id) else { return };
        let Some(&counts_buf) = ctx.buffers.get(&self.counts_buffer_id) else { return };
        let Some(&point_buf) = ctx.buffers.get(&self.point_buffer_id) else { return };
        let Some(&spot_buf) = ctx.buffers.get(&self.spot_buffer_id) else { return };
        let Some(&area_buf) = ctx.buffers.get(&self.area_buffer_id) else { return };
        let Some(&radiance_buf) = ctx.buffers.get(&self.ray_radiance_id) else { return };
        let Some(&direction_buf) = ctx.buffers.get(&self.ray_direction_id) else { return };
        let Some(&frame_buf) = ctx.buffers.get(&self.frame_uniform_id) else { return };
        let atlas = self.current_atlas.load(Ordering::Relaxed);
        let Some(&irradiance_view) = ctx.views.get(&self.irradiance_atlas_ids[atlas]) else { return };
        let Some(&visibility_view) = ctx.views.get(&self.visibility_atlas_ids[atlas]) else { return };
        let Some(&sky) = ctx.views.get(&self.sky_panorama_id) else { return };
        let Some(&cloud_shadow) = ctx.views.get(&self.cloud_shadow_id) else { return };
        let Some(&cloud_shadow_params) = ctx.buffers.get(&self.cloud_shadow_params_id) else { return };

        let camera = crate::camera::active(world);
        let inv_view = camera
            .map(|c| c.view_matrix_at(ctx.origin.offset).inversed())
            .unwrap_or(Mat4::identity());

        let frame_data = ProbeTraceFrame {
            frame_rotation: make_frame_rotation(self.frame_index),
            inv_view: mat4_to_cols(inv_view),
            frame_index: self.frame_index,
            phase: slice.phase,
            interval: slice.interval,
            _pad: 0,
        };
        frame_buf.write(queue, bytemuck::bytes_of(&frame_data));

        let (pipeline, bgl, sampler) = self.pipeline.as_ref().unwrap();

        if self.bind_groups[atlas].is_none() {
            self.bind_groups[atlas] = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("probe_trace_bg"),
                layout: bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: bvh_nodes_buf.binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: bvh_tris_buf.binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: bvh_info_buf.binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: probe_params_buf.binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: sky_buf.binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: counts_buf.binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: frame_buf.binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: radiance_buf.binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: direction_buf.binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: point_buf.binding() },
                    wgpu::BindGroupEntry { binding: 10, resource: spot_buf.binding() },
                    wgpu::BindGroupEntry { binding: 11, resource: area_buf.binding() },
                    wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(irradiance_view) },
                    wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(visibility_view) },
                    wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::Sampler(sampler) },
                    wgpu::BindGroupEntry { binding: 15, resource: bvh_instances_buf.binding() },
                    wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(sky) },
                    wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::TextureView(cloud_shadow) },
                    wgpu::BindGroupEntry { binding: 18, resource: cloud_shadow_params.binding() },
                ],
            }));
        }
        let bg = self.bind_groups[atlas].as_ref().unwrap();

        let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("probe_trace"),
            timestamp_writes: None,
        });
        compute_pass.set_pipeline(pipeline);
        compute_pass.set_bind_group(0, bg, &[]);
        compute_pass.dispatch_workgroups(slice.rays.div_ceil(WORKGROUP_SIZE), slice.rows(), 1);
        self.update_slice.lock().expect("update_slice poisoned").traced = true;
    }
}
