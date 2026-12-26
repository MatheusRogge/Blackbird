use bytemuck::{Pod, Zeroable};
use engine_core::world::World;

use crate::{
    graph::{NodeId, RenderGraph},
    light::{MAX_POINT_LIGHTS, MAX_SKY_LIGHTS, PointLight, SkyLight},
    pass::exposure::{SharedExposure, camera_exposure},
    pass::light_upload::LightBuffers,
    pass::{Pass, PassContext, PassDesc},
    resource::{ResourceDescriptor, ResourceId},
    shader::ShaderAsset,
};

pub const CLUSTER_X: u32 = 16;
pub const CLUSTER_Y: u32 = 9;
pub const CLUSTER_Z: u32 = 24;
pub const TOTAL_CLUSTERS: usize = (CLUSTER_X * CLUSTER_Y * CLUSTER_Z) as usize;
pub const MAX_LIGHTS_PER_CLUSTER: usize = 128;

/// Per cluster: its point, spot and area light counts, and one unused word.
const LIGHT_GRID_BYTES: u64 = (TOTAL_CLUSTERS * 4 * std::mem::size_of::<u32>()) as u64;
const LIGHT_INDICES_BYTES: u64 =
    (TOTAL_CLUSTERS * MAX_LIGHTS_PER_CLUSTER * std::mem::size_of::<u32>()) as u64;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct ClusterParams {
    pub tile_w: f32,
    pub tile_h: f32,
    pub z_near: f32,
    pub z_far: f32,
    pub log_ratio_recip: f32,
    pub num_point_lights: u32,
    pub inv_proj_00: f32,
    pub inv_proj_11: f32,
    pub screen_w: f32,
    pub screen_h: f32,
    pub debug_mode: u32,
    pub num_sky_lights: u32,
    // Inverse camera view matrix for world-position reconstruction in lighting.
    // mat4x4<f32> needs 16-byte alignment; offset 48 is already 16-byte aligned.
    pub inv_view: [[f32; 4]; 4],
    pub exposure: f32,
    pub _pad: [f32; 3],
}

pub struct ClusterOutputs {
    pub cluster_params_id: ResourceId,
    pub light_grid_id: ResourceId,
    pub light_indices_id: ResourceId,
}

pub struct ClusterAssignmentPass {
    node_id: Option<NodeId>,
    point_buffer_id: ResourceId,
    spot_buffer_id: ResourceId,
    area_buffer_id: ResourceId,
    counts_buffer_id: ResourceId,
    cluster_params_id: ResourceId,
    light_grid_id: ResourceId,
    light_indices_id: ResourceId,
    shader: ShaderAsset,
    pipeline: Option<wgpu::ComputePipeline>,
    bind_group_layout: Option<wgpu::BindGroupLayout>,
    // Cached once — all bound resources are buffers that never move.
    bind_group: Option<wgpu::BindGroup>,
    exposure: SharedExposure,
}

impl ClusterAssignmentPass {
    pub fn new(
        graph: &mut RenderGraph,
        light_buffers: &LightBuffers,
        shader: ShaderAsset,
        exposure: SharedExposure,
    ) -> (Self, ClusterOutputs) {
        let cluster_params_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: std::mem::size_of::<ClusterParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let light_grid_id = graph.alloc_resource_id(ResourceDescriptor::Buffer {
            size: LIGHT_GRID_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let light_indices_id = graph.alloc_resource_id(ResourceDescriptor::Buffer {
            size: LIGHT_INDICES_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let outputs = ClusterOutputs {
            cluster_params_id,
            light_grid_id,
            light_indices_id,
        };

        (
            Self {
                exposure,
                node_id: None,
                point_buffer_id: light_buffers.point_buffer_id,
                spot_buffer_id: light_buffers.spot_buffer_id,
                area_buffer_id: light_buffers.area_buffer_id,
                counts_buffer_id: light_buffers.counts_buffer_id,
                cluster_params_id,
                light_grid_id,
                light_indices_id,
                shader,
                pipeline: None,
                bind_group_layout: None,
                bind_group: None,
            },
            outputs,
        )
    }
}

impl PassDesc for ClusterAssignmentPass {
    fn name(&self) -> &'static str {
        "cluster_assignment"
    }

    fn reads(&self) -> Vec<ResourceId> {
        vec![self.point_buffer_id, self.spot_buffer_id, self.area_buffer_id, self.counts_buffer_id]
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![
            self.cluster_params_id,
            self.light_grid_id,
            self.light_indices_id,
        ]
    }
}

impl Pass for ClusterAssignmentPass {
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
        let camera = crate::camera::active(world);
        let Some(camera) = camera else {
            return;
        };

        let (sw, sh) = ctx.surface_size;
        let w = sw as f32;
        let h = sh as f32;
        let tan_half_fov = (camera.fovy / 2.0).tan();

        let num_lights = world
            .get_entities::<PointLight>()
            .len()
            .min(MAX_POINT_LIGHTS) as u32;

        let num_sky_lights = world
            .get_entities::<SkyLight>()
            .len()
            .min(MAX_SKY_LIGHTS) as u32;

        let inv_view = camera.view_matrix_at(ctx.origin.offset).inversed();
        let c = inv_view.cols;
        let inv_view_arr = [
            [c[0].x, c[0].y, c[0].z, c[0].w],
            [c[1].x, c[1].y, c[1].z, c[1].w],
            [c[2].x, c[2].y, c[2].z, c[2].w],
            [c[3].x, c[3].y, c[3].z, c[3].w],
        ];

        let params = ClusterParams {
            tile_w: w / CLUSTER_X as f32,
            tile_h: h / CLUSTER_Y as f32,
            z_near: camera.near,
            z_far: camera.far,
            log_ratio_recip: CLUSTER_Z as f32 / (camera.far / camera.near).ln(),
            num_point_lights: num_lights,
            inv_proj_00: camera.aspect_or(w / h) * tan_half_fov,
            inv_proj_11: tan_half_fov,
            screen_w: w,
            screen_h: h,
            debug_mode: 0,
            num_sky_lights,
            inv_view: inv_view_arr,
            exposure: camera_exposure(world, camera, &self.exposure),
            _pad: [0.0; 3],
        };

        let Some(&params_buf) = ctx.buffers.get(&self.cluster_params_id) else {
            return;
        };
        let Some(&grid_buf) = ctx.buffers.get(&self.light_grid_id) else {
            return;
        };
        let Some(&indices_buf) = ctx.buffers.get(&self.light_indices_id) else {
            return;
        };
        let Some(&point_buf) = ctx.buffers.get(&self.point_buffer_id) else {
            return;
        };
        let (Some(&spot_buf), Some(&area_buf), Some(&counts_buf)) = (
            ctx.buffers.get(&self.spot_buffer_id),
            ctx.buffers.get(&self.area_buffer_id),
            ctx.buffers.get(&self.counts_buffer_id),
        ) else {
            return;
        };

        params_buf.write(queue, bytemuck::bytes_of(&params));

        if self.pipeline.is_none() {
            let module = self
                .shader
                .compile(device)
                .expect("cluster_assignment shader compile failed");

            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("cluster_assignment_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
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
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    storage_entry(4),
                    storage_entry(5),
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
                ],
            });

            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("cluster_assignment_pipeline_layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });

            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cluster_assignment_pipeline"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cluster_assignment_bg"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: point_buf.binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: grid_buf.binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: indices_buf.binding(),
                    },
                    wgpu::BindGroupEntry { binding: 4, resource: spot_buf.binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: area_buf.binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: counts_buf.binding() },
                ],
            });

            self.pipeline = Some(pipeline);
            self.bind_group_layout = Some(layout);
            self.bind_group = Some(bg);
        }

        let pipeline = self.pipeline.as_ref().unwrap();
        let bg = self.bind_group.as_ref().unwrap();

        let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cluster_assignment"),
            timestamp_writes: None,
        });

        compute_pass.set_pipeline(pipeline);
        compute_pass.set_bind_group(0, bg, &[]);
        // 3456 clusters / 64 threads per workgroup = 54 workgroups exactly.
        const THREADS: u32 = 64;
        let workgroups = (CLUSTER_X * CLUSTER_Y * CLUSTER_Z).div_ceil(THREADS);
        compute_pass.dispatch_workgroups(workgroups, 1, 1);
    }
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
