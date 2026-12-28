//! The sky and the air (Hillaire 2020, `pbr/shaders/sky.wgsl`): transmittance and
//! multiple-scattering tables, built once; then each frame the sky's radiance by direction from
//! the camera (the background, reflections, probe rays) and the aerial perspective volume
//! (in-scattering and transmittance before each pixel, applied in composite). Both are lit by the
//! first `SkyLight`, scaled as `rendering::atmosphere` describes. The tables are rebuilt when the
//! weather's aerosols (`environment::aerosols`) change.

use std::sync::{Arc, RwLock};

use engine_core::world::World;

use crate::{
    atmosphere,
    graph::{NodeId, RenderGraph},
    debug_flags::RenderDebugFlags,
    pass::{Pass, PassContext, PassDesc, light_upload::LightBuffers, shadow::ShadowOutputs},
    resource::{ResourceDescriptor, ResourceId},
    shader::ShaderAsset,
};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const TRANSMITTANCE_SIZE: (u32, u32) = (256, 64);
const MULTISCATTER_SIZE: u32 = 32;
const SKY_VIEW_SIZE: (u32, u32) = (192, 108);
/// Screen cells × slices; mirrors `AERIAL_SLICES` in `wgsl/sky.wgsl`.
const AERIAL_SIZE: u32 = 32;
/// The sky with its clouds by world direction, written by `CloudsPass`.
pub(crate) const PANORAMA_SIZE: (u32, u32) = (256, 128);

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct SkyParams {
    sun: [f32; 4],
    /// rgb: the first sky light's illuminance above the atmosphere; w: the night sky's airglow
    /// (nits, `environment::airglow`).
    illuminance: [f32; 4],
    /// x: the aerosols' share of clean air's (`environment::aerosols`); y: the share of the sky the
    /// clouds leave open (1 − coverage), which lights the aerial perspective's air;
    /// z: 1 where the scene shades that air.
    aerosols: [f32; 4],
}

/// The sky-view, aerial perspective and sky panorama textures, allocated with the light buffers
/// that carry them.
pub(crate) fn alloc_luts(graph: &mut RenderGraph) -> (ResourceId, ResourceId, ResourceId) {
    let usage = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
    let sky_view = graph.alloc_resource_id(ResourceDescriptor::FixedTexture {
        size: wgpu::Extent3d { width: SKY_VIEW_SIZE.0, height: SKY_VIEW_SIZE.1, depth_or_array_layers: 1 },
        usage,
        format: FORMAT,
    });
    let aerial = graph.alloc_resource_id(ResourceDescriptor::Fixed3DTexture { size: [AERIAL_SIZE; 3], format: FORMAT, usage });
    let panorama = graph.alloc_resource_id(ResourceDescriptor::FixedTexture {
        size: wgpu::Extent3d { width: PANORAMA_SIZE.0, height: PANORAMA_SIZE.1, depth_or_array_layers: 1 },
        usage,
        format: FORMAT,
    });
    (sky_view, aerial, panorama)
}

struct Gpu {
    transmittance: wgpu::ComputePipeline,
    multiscatter: wgpu::ComputePipeline,
    sky_view: wgpu::ComputePipeline,
    aerial: wgpu::ComputePipeline,
    params: wgpu::Buffer,
    sampler: wgpu::Sampler,
    transmittance_view: wgpu::TextureView,
    multiscatter_view: wgpu::TextureView,
    /// The per-frame groups (sky view, aerial perspective); `None` until the tables are built.
    frame_groups: Option<[wgpu::BindGroup; 2]>,
    /// `SkyParams::aerosols` the tables were built for.
    built_aerosols: Option<f32>,
}

pub struct SkyPass {
    node_id: Option<NodeId>,
    camera_buffer_id: ResourceId,
    sky_view_id: ResourceId,
    aerial_id: ResourceId,
    shadow_map_id: ResourceId,
    shadow_params_id: ResourceId,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,
    shader: ShaderAsset,
    gpu: Option<Gpu>,
}

impl SkyPass {
    pub fn new(
        light_buffers: &LightBuffers,
        shadow: &ShadowOutputs,
        camera_buffer_id: ResourceId,
        shader: ShaderAsset,
        debug_flags: Arc<RwLock<RenderDebugFlags>>,
    ) -> Self {
        Self {
            node_id: None,
            camera_buffer_id,
            sky_view_id: light_buffers.sky_view_id,
            aerial_id: light_buffers.aerial_perspective_id,
            shadow_map_id: shadow.shadow_map_id,
            shadow_params_id: shadow.shadow_params_id,
            debug_flags,
            shader,
            gpu: None,
        }
    }

    fn create_gpu(&self, device: &wgpu::Device) -> Gpu {
        let module = self.shader.compile(device).expect("sky shader compilation failed");
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let texture = |label, width, height| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: FORMAT,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        Gpu {
            transmittance: pipeline("cs_transmittance"),
            multiscatter: pipeline("cs_multiscatter"),
            sky_view: pipeline("cs_sky_view"),
            aerial: pipeline("cs_aerial_perspective"),
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sky_params"),
                size: size_of::<SkyParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("sky_lut"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            transmittance_view: texture("sky_transmittance", TRANSMITTANCE_SIZE.0, TRANSMITTANCE_SIZE.1),
            multiscatter_view: texture("sky_multiscatter", MULTISCATTER_SIZE, MULTISCATTER_SIZE),
            frame_groups: None,
            built_aerosols: None,
        }
    }
}

/// `SkyParams` for the first sky light, or none (a black sky), through the weather's aerosols.
fn sky_params(world: &World, shadows: bool) -> SkyParams {
    let open = 1.0 - crate::environment::clouds(world).map_or(0.0, |c| c.coverage.clamp(0.0, 1.0));
    let aerosols = [crate::environment::aerosols(world), open, f32::from(shadows), 0.0];
    let Some(light) = crate::environment::sky_lights(world).first().copied() else {
        return SkyParams { sun: [0.0, 1.0, 0.0, 0.0], illuminance: [0.0; 4], aerosols };
    };
    let sun = -light.direction.normalized();
    let illuminance = light.color * light.intensity * atmosphere::space_illuminance_scale();
    let airglow = crate::environment::airglow(world);
    SkyParams { sun: [sun.x, sun.y, sun.z, 0.0], illuminance: [illuminance.x, illuminance.y, illuminance.z, airglow], aerosols }
}

fn dispatch(encoder: &mut wgpu::CommandEncoder, pipeline: &wgpu::ComputePipeline, group: &wgpu::BindGroup, size: [u32; 3], workgroup: [u32; 3]) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sky"), timestamp_writes: None });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.dispatch_workgroups(size[0].div_ceil(workgroup[0]), size[1].div_ceil(workgroup[1]), size[2].div_ceil(workgroup[2]));
}

impl PassDesc for SkyPass {
    fn name(&self) -> &'static str {
        "sky"
    }

    fn reads(&self) -> Vec<ResourceId> {
        vec![self.camera_buffer_id, self.shadow_map_id, self.shadow_params_id]
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![self.sky_view_id, self.aerial_id]
    }
}

impl Pass for SkyPass {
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
        if self.gpu.is_none() {
            self.gpu = Some(self.create_gpu(device));
        }
        let gpu = self.gpu.as_mut().expect("sky gpu");
        let (Some(camera), Some(shadow_params), Some(&sky_view), Some(&aerial), Some(&shadow_map)) = (
            ctx.buffers.get(&self.camera_buffer_id),
            ctx.buffers.get(&self.shadow_params_id),
            ctx.views.get(&self.sky_view_id),
            ctx.views.get(&self.aerial_id),
            ctx.views.get(&self.shadow_map_id),
        ) else {
            return;
        };
        let params = sky_params(world, self.debug_flags.read().expect("debug_flags poisoned").shadows);
        queue.write_buffer(&gpu.params, 0, bytemuck::bytes_of(&params));

        let view = wgpu::BindingResource::TextureView;
        let group = |pipeline: &wgpu::ComputePipeline, entries: &[(u32, wgpu::BindingResource)]| {
            let entries: Vec<_> =
                entries.iter().map(|(binding, resource)| wgpu::BindGroupEntry { binding: *binding, resource: resource.clone() }).collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("sky"), layout: &pipeline.get_bind_group_layout(0), entries: &entries })
        };
        if gpu.built_aerosols != Some(params.aerosols[0]) {
            let transmittance = group(&gpu.transmittance, &[(1, gpu.params.as_entire_binding()), (5, view(&gpu.transmittance_view))]);
            dispatch(encoder, &gpu.transmittance, &transmittance, [TRANSMITTANCE_SIZE.0, TRANSMITTANCE_SIZE.1, 1], [8, 8, 1]);
            let multiscatter = group(
                &gpu.multiscatter,
                &[
                    (1, gpu.params.as_entire_binding()),
                    (2, view(&gpu.transmittance_view)),
                    (4, wgpu::BindingResource::Sampler(&gpu.sampler)),
                    (5, view(&gpu.multiscatter_view)),
                ],
            );
            dispatch(encoder, &gpu.multiscatter, &multiscatter, [MULTISCATTER_SIZE, MULTISCATTER_SIZE, 1], [8, 8, 1]);
            gpu.built_aerosols = Some(params.aerosols[0]);
        }
        if gpu.frame_groups.is_none() {
            let inputs = |out: u32, target| {
                [
                    (0, camera.binding()),
                    (1, gpu.params.as_entire_binding()),
                    (2, view(&gpu.transmittance_view)),
                    (3, view(&gpu.multiscatter_view)),
                    (4, wgpu::BindingResource::Sampler(&gpu.sampler)),
                    (out, view(target)),
                ]
            };
            let shadow = [(7, view(shadow_map)), (8, shadow_params.binding())];
            let aerial_inputs = [&inputs(6, aerial)[..], &shadow].concat();
            gpu.frame_groups = Some([group(&gpu.sky_view, &inputs(5, sky_view)), group(&gpu.aerial, &aerial_inputs)]);
        }
        let Some([sky_view_group, aerial_group]) = &gpu.frame_groups else { return };
        dispatch(encoder, &gpu.sky_view, sky_view_group, [SKY_VIEW_SIZE.0, SKY_VIEW_SIZE.1, 1], [8, 8, 1]);
        dispatch(encoder, &gpu.aerial, aerial_group, [AERIAL_SIZE, AERIAL_SIZE, 1], [8, 8, 1]);
    }
}
