//! Volumetric fog: the `HeightFog` lit in a froxel volume (screen cells × distance slices out to
//! `FOG_VOLUME_DISTANCE` in `wgsl/sky.wgsl`, squared spacing). `cs_fog_inject` (`lighting.wgsl`,
//! with `lighting`'s groups 1–4) lights each froxel at a depth jittered per frame by the clustered
//! lights with their shadows (`particle_direct`), the DDGI probes and the fog's own colour, and
//! blends it with last frame's value reprojected there; `cs_fog_integrate` then accumulates
//! in-scattering and transmittance front to back along each cell. `composite` applies the result.
//! Skipped without fog (no `HeightFog`, or the `fog` debug flag off).

use std::sync::{Arc, RwLock};

use engine_core::world::World;

use crate::{
    debug_flags::RenderDebugFlags,
    fog::HeightFog,
    graph::{NodeId, RenderGraph},
    pass::{
        Pass, PassContext, PassDesc,
        cluster_assignment::ClusterOutputs,
        light_upload::LightBuffers,
        lighting::{LightingBindings, LightingOutputs},
        probe_atlas::ProbeAtlasOutputs,
        reflection_probe::ReflectionProbeOutputs,
        shadow::ShadowOutputs,
    },
    resource::{ResourceDescriptor, ResourceId},
    shader::ShaderAsset,
};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Screen cells across, down, and distance slices.
const SIZE: [u32; 3] = [96, 54, 64];
/// Share of a froxel's value kept from last frame: averages the depth jitter over ~10 frames.
const HISTORY_WEIGHT: f32 = 0.9;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct FogParams {
    /// This frame's offset (0..1) of the sample depth within each slice.
    jitter: f32,
    /// `HISTORY_WEIGHT`, or 0 when last frame's volume is missing or stale.
    history: f32,
    _pad: [f32; 2],
}

struct Gpu {
    inject: wgpu::ComputePipeline,
    integrate: wgpu::ComputePipeline,
    params: wgpu::Buffer,
    /// `inject[i]` reads scatter volume `i` as history and writes the other; `integrate[i]` reads
    /// the one `inject[i]` wrote.
    inject_groups: [wgpu::BindGroup; 2],
    integrate_groups: [wgpu::BindGroup; 2],
}

pub struct FogVolumePass {
    node_id: Option<NodeId>,
    shader: ShaderAsset,
    bindings: LightingBindings,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,
    debug_flags_id: ResourceId,
    volume_id: ResourceId,
    gpu: Option<Gpu>,
    /// The scatter volume last written, if last frame ran.
    last: Option<usize>,
    frame: u32,
}

impl FogVolumePass {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        graph: &mut RenderGraph,
        lighting: &LightingOutputs,
        cluster: &ClusterOutputs,
        light_buffers: &LightBuffers,
        shadow: &ShadowOutputs,
        probe_atlas: &ProbeAtlasOutputs,
        camera_buffer_id: ResourceId,
        reflection: &ReflectionProbeOutputs,
        lighting_shader: ShaderAsset,
        debug_flags: Arc<RwLock<RenderDebugFlags>>,
    ) -> (Self, ResourceId) {
        let volume_id = graph.alloc_resource_id(ResourceDescriptor::Fixed3DTexture {
            size: SIZE,
            format: FORMAT,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        });
        let pass = Self {
            node_id: None,
            shader: lighting_shader,
            bindings: LightingBindings::new(cluster, light_buffers, shadow, probe_atlas, camera_buffer_id, lighting.debug_flags_id, reflection),
            debug_flags,
            debug_flags_id: lighting.debug_flags_id,
            volume_id,
            gpu: None,
            last: None,
            frame: 0,
        };
        (pass, volume_id)
    }

    fn create_gpu(&mut self, device: &wgpu::Device, volume: &wgpu::TextureView) -> Gpu {
        let module = self.shader.compile(device).expect("lighting shader compile failed");
        let compute = wgpu::ShaderStages::COMPUTE;
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: compute,
            ty: wgpu::BindingType::Texture {
                multisampled: false,
                view_dimension: wgpu::TextureViewDimension::D3,
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
            },
            count: None,
        };
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: compute,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: FORMAT,
                view_dimension: wgpu::TextureViewDimension::D3,
            },
            count: None,
        };
        let inject_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fog_inject_bgl"),
            entries: &[
                texture(40),
                storage(41),
                wgpu::BindGroupLayoutEntry {
                    binding: 42,
                    visibility: compute,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let [cluster, shadow, probe, debug_flags] = self.bindings.layouts(device);
        let inject = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fog_inject"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("fog_inject"),
                bind_group_layouts: &[Some(&inject_layout), Some(cluster), Some(shadow), Some(probe), Some(debug_flags)],
                immediate_size: 0,
            })),
            module: &module,
            entry_point: Some("cs_fog_inject"),
            compilation_options: Default::default(),
            cache: None,
        });
        let integrate_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fog_integrate_bgl"),
            entries: &[texture(43), storage(44)],
        });
        let integrate = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fog_integrate"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("fog_integrate"),
                bind_group_layouts: &[Some(&integrate_layout)],
                immediate_size: 0,
            })),
            module: &module,
            entry_point: Some("cs_fog_integrate"),
            compilation_options: Default::default(),
            cache: None,
        });

        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fog_params"),
            size: size_of::<FogParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scatter: [wgpu::TextureView; 2] = std::array::from_fn(|_| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("fog_scatter"),
                    size: wgpu::Extent3d { width: SIZE[0], height: SIZE[1], depth_or_array_layers: SIZE[2] },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format: FORMAT,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        });
        let view = wgpu::BindingResource::TextureView;
        let inject_groups = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fog_inject"),
                layout: &inject_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 40, resource: view(&scatter[i]) },
                    wgpu::BindGroupEntry { binding: 41, resource: view(&scatter[1 - i]) },
                    wgpu::BindGroupEntry { binding: 42, resource: params.as_entire_binding() },
                ],
            })
        });
        let integrate_groups = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fog_integrate"),
                layout: &integrate_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 43, resource: view(&scatter[1 - i]) },
                    wgpu::BindGroupEntry { binding: 44, resource: view(volume) },
                ],
            })
        });
        Gpu { inject, integrate, params, inject_groups, integrate_groups }
    }
}

impl PassDesc for FogVolumePass {
    fn name(&self) -> &'static str {
        "fog_volume"
    }

    fn reads(&self) -> Vec<ResourceId> {
        let mut reads = self.bindings.reads();
        reads.push(self.debug_flags_id);
        reads
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![self.volume_id]
    }
}

impl Pass for FogVolumePass {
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
        let enabled = self.debug_flags.read().expect("debug_flags poisoned").fog
            && world.get_entities::<HeightFog>().first().is_some_and(|f| f.density > 0.0);
        let Some(&volume) = ctx.views.get(&self.volume_id).filter(|_| enabled) else {
            self.last = None;
            return;
        };
        if self.gpu.is_none() {
            self.gpu = Some(self.create_gpu(device, volume));
        }
        let Some(lighting_bgs) = self.bindings.bind_groups(device, ctx) else { return };
        let Some(gpu) = &self.gpu else { return };

        // The golden ratio's fractional part: successive frames' jitters fill each slice evenly.
        self.frame = self.frame.wrapping_add(1);
        let jitter = (self.frame as f32 * 0.618_034).fract();
        let side = self.last.unwrap_or(0);
        let params = FogParams { jitter, history: if self.last.is_some() { HISTORY_WEIGHT } else { 0.0 }, _pad: [0.0; 2] };
        queue.write_buffer(&gpu.params, 0, bytemuck::bytes_of(&params));

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("fog_volume"), timestamp_writes: None });
        pass.set_pipeline(&gpu.inject);
        pass.set_bind_group(0, &gpu.inject_groups[side], &[]);
        for (i, bind_group) in lighting_bgs.iter().enumerate() {
            pass.set_bind_group(i as u32 + 1, *bind_group, &[]);
        }
        pass.dispatch_workgroups(SIZE[0].div_ceil(4), SIZE[1].div_ceil(4), SIZE[2].div_ceil(4));
        pass.set_pipeline(&gpu.integrate);
        pass.set_bind_group(0, &gpu.integrate_groups[side], &[]);
        pass.dispatch_workgroups(SIZE[0].div_ceil(8), SIZE[1].div_ceil(8), 1);
        self.last = Some(1 - side);
    }
}
