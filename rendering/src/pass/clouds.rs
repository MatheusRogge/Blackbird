//! Volumetric clouds (`pbr/shaders/clouds.wgsl`): a layer 1.5 to 5 km above the ground, shaped
//! by noise generated on the GPU once (128³ Perlin-Worley, 32³ Worley detail, a 512² weather map
//! over 32 km) and lit by the first `SkyLight` and the sky view. Marched at half width and half
//! height, one pixel in each 2 × 2 block per frame, the rest reprojected from last frame by
//! their cloud distance, then upsampled into a screen texture that composite lays over the scene.
//! Marches stop at the farthest geometry in their 2 × 2 block, and the sky pass's aerial
//! perspective is applied at the cloud distance. It also lays the clouds over the sky view in the
//! light buffers' sky panorama, an eighth of its rows a frame, which reflections, probe captures and
//! probe rays read for the sky.

use engine_core::world::World;
use ultraviolet::Vec3;

use crate::{
    atmosphere,
    graph::{NodeId, RenderGraph},
    light::SkyLight,
    pass::{Pass, PassContext, PassDesc, light_upload::LightBuffers, sky::PANORAMA_SIZE},
    resource::{ResourceDescriptor, ResourceId},
    shader::ShaderAsset,
};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const SHAPE_SIZE: u32 = 128;
const DETAIL_SIZE: u32 = 32;
const WEATHER_SIZE: u32 = 512;
/// Metres the weather map tiles over; mirrors `WEATHER_SIZE` in the shader.
const WEATHER_METRES: f64 = 32000.0;
/// Metres per second the clouds drift.
const WIND: [f64; 2] = [10.0, 4.0];
/// Share of the sky clouds may cover.
const COVERAGE: f32 = 0.45;

/// Mirrors `CloudParams` in the shader.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct CloudParams {
    sun: [f32; 4],
    sun_illuminance: [f32; 4],
    wind: [f32; 4],
}

/// The marched clouds at half resolution: colour (exposed radiance, transmittance) and distance.
struct Target {
    color: wgpu::TextureView,
    distance: wgpu::TextureView,
}

struct Gpu {
    march: wgpu::ComputePipeline,
    panorama: wgpu::ComputePipeline,
    upsample: wgpu::ComputePipeline,
    params: wgpu::Buffer,
    repeat: wgpu::Sampler,
    clamp: wgpu::Sampler,
    shape: wgpu::TextureView,
    detail: wgpu::TextureView,
    weather: wgpu::TextureView,
}

pub struct CloudsPass {
    node_id: Option<NodeId>,
    camera_buffer_id: ResourceId,
    depth_id: ResourceId,
    cluster_params_id: ResourceId,
    sky_view_id: ResourceId,
    aerial_perspective_id: ResourceId,
    sky_panorama_id: ResourceId,
    output_id: ResourceId,
    shader: ShaderAsset,
    gpu: Option<Gpu>,
    /// This frame's and last frame's targets, swapped every frame, and their size.
    targets: Option<((u32, u32), [Target; 2])>,
    /// How far (m) the wind has carried the clouds, wrapped to the weather map.
    wind: [f64; 2],
}

impl CloudsPass {
    pub fn new(
        graph: &mut RenderGraph,
        camera_buffer_id: ResourceId,
        depth_id: ResourceId,
        cluster_params_id: ResourceId,
        light_buffers: &LightBuffers,
        shader: ShaderAsset,
    ) -> (Self, ResourceId) {
        let output_id = graph.alloc_resource_id(ResourceDescriptor::ScreenTexture {
            format: FORMAT,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        });
        let pass = Self {
            node_id: None,
            camera_buffer_id,
            depth_id,
            cluster_params_id,
            sky_view_id: light_buffers.sky_view_id,
            aerial_perspective_id: light_buffers.aerial_perspective_id,
            sky_panorama_id: light_buffers.sky_panorama_id,
            output_id,
            shader,
            gpu: None,
            targets: None,
            wind: [0.0; 2],
        };
        (pass, output_id)
    }

    /// Pipelines, and the noise textures generated into `encoder`.
    fn create_gpu(shader: &ShaderAsset, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) -> Gpu {
        let module = shader.compile(device).expect("clouds shader compilation failed");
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
        let texture = |label, size: wgpu::Extent3d, dimension| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let cube = |n| wgpu::Extent3d { width: n, height: n, depth_or_array_layers: n };
        let shape = texture("cloud_shape", cube(SHAPE_SIZE), wgpu::TextureDimension::D3);
        let detail = texture("cloud_detail", cube(DETAIL_SIZE), wgpu::TextureDimension::D3);
        let weather = texture("cloud_weather", wgpu::Extent3d { width: WEATHER_SIZE, height: WEATHER_SIZE, depth_or_array_layers: 1 }, wgpu::TextureDimension::D2);
        for (entry, binding, view, size, workgroup) in [
            ("cs_shape_noise", 10, &shape, [SHAPE_SIZE; 3], [4, 4, 4]),
            ("cs_detail_noise", 11, &detail, [DETAIL_SIZE; 3], [4, 4, 4]),
            ("cs_weather", 12, &weather, [WEATHER_SIZE, WEATHER_SIZE, 1], [8, 8, 1]),
        ] {
            let pipeline = pipeline(entry);
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(entry),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(view) }],
            });
            dispatch(encoder, &pipeline, &group, size, workgroup);
        }
        let sampler = |label, address_mode| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                address_mode_u: address_mode,
                address_mode_v: address_mode,
                address_mode_w: address_mode,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            })
        };
        Gpu {
            march: pipeline("cs_march"),
            panorama: pipeline("cs_panorama"),
            upsample: pipeline("cs_upsample"),
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cloud_params"),
                size: size_of::<CloudParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            repeat: sampler("cloud_repeat", wgpu::AddressMode::Repeat),
            clamp: sampler("cloud_clamp", wgpu::AddressMode::ClampToEdge),
            shape,
            detail,
            weather,
        }
    }

    fn create_targets(device: &wgpu::Device, (width, height): (u32, u32)) -> [Target; 2] {
        let view = |label| {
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
        std::array::from_fn(|_| Target { color: view("clouds"), distance: view("cloud_distance") })
    }
}

/// `CloudParams` for the first sky light; none draws no clouds.
fn cloud_params(world: &World, wind: [f64; 2], fresh: bool) -> CloudParams {
    let wind = [wind[0] as f32, wind[1] as f32, COVERAGE, if fresh { 1.0 } else { 0.0 }];
    let Some(light) = world.get_entities::<SkyLight>().first().copied() else {
        return CloudParams { sun: [0.0, 1.0, 0.0, 0.0], sun_illuminance: [0.0; 4], wind };
    };
    let direction = light.direction.normalized();
    let sun = -direction;
    let illuminance: Vec3 = atmosphere::ground_color(light.color, direction) * light.intensity;
    CloudParams { sun: [sun.x, sun.y, sun.z, 1.0], sun_illuminance: [illuminance.x, illuminance.y, illuminance.z, 0.0], wind }
}

fn dispatch(encoder: &mut wgpu::CommandEncoder, pipeline: &wgpu::ComputePipeline, group: &wgpu::BindGroup, size: [u32; 3], workgroup: [u32; 3]) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("clouds"), timestamp_writes: None });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.dispatch_workgroups(size[0].div_ceil(workgroup[0]), size[1].div_ceil(workgroup[1]), size[2].div_ceil(workgroup[2]));
}

impl PassDesc for CloudsPass {
    fn name(&self) -> &'static str {
        "clouds"
    }

    fn reads(&self) -> Vec<ResourceId> {
        vec![self.camera_buffer_id, self.depth_id, self.cluster_params_id, self.sky_view_id, self.aerial_perspective_id]
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![self.output_id, self.sky_panorama_id]
    }
}

impl Pass for CloudsPass {
    fn bind_node_id(&mut self, node_id: NodeId) {
        self.node_id = Some(node_id);
    }

    fn on_resize(&mut self, _width: u32, _height: u32) {
        self.targets = None;
    }

    fn execute(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, ctx: &PassContext<'_>, world: &World) {
        let (Some(camera), Some(&depth), Some(cluster_params), Some(&sky_view), Some(&aerial), Some(&output), Some(&panorama)) = (
            ctx.buffers.get(&self.camera_buffer_id),
            ctx.views.get(&self.depth_id),
            ctx.buffers.get(&self.cluster_params_id),
            ctx.views.get(&self.sky_view_id),
            ctx.views.get(&self.aerial_perspective_id),
            ctx.views.get(&self.output_id),
            ctx.views.get(&self.sky_panorama_id),
        ) else {
            return;
        };
        let size = (ctx.surface_size.0.div_ceil(2).max(1), ctx.surface_size.1.div_ceil(2).max(1));
        let fresh = self.targets.as_ref().is_none_or(|(s, _)| *s != size);
        if fresh {
            self.targets = Some((size, Self::create_targets(device, size)));
        }
        let gpu = self.gpu.get_or_insert_with(|| Self::create_gpu(&self.shader, device, encoder));
        let Some((_, targets)) = &mut self.targets else { return };

        let delta = f64::from(crate::camera::active(world).map_or(0.0, |c| c.frame_time));
        self.wind = std::array::from_fn(|i| (self.wind[i] + WIND[i] * delta).rem_euclid(WEATHER_METRES));
        queue.write_buffer(&gpu.params, 0, bytemuck::bytes_of(&cloud_params(world, self.wind, fresh)));

        let [current, previous] = &*targets;
        let view = wgpu::BindingResource::TextureView;
        let group = |pipeline: &wgpu::ComputePipeline, entries: &[(u32, wgpu::BindingResource)]| {
            let entries: Vec<_> = entries.iter().map(|(binding, resource)| wgpu::BindGroupEntry { binding: *binding, resource: resource.clone() }).collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("clouds"), layout: &pipeline.get_bind_group_layout(0), entries: &entries })
        };
        let march = group(
            &gpu.march,
            &[
                (0, camera.binding()),
                (1, cluster_params.binding()),
                (2, gpu.params.as_entire_binding()),
                (3, view(&gpu.shape)),
                (4, view(&gpu.detail)),
                (5, view(&gpu.weather)),
                (6, wgpu::BindingResource::Sampler(&gpu.repeat)),
                (7, view(sky_view)),
                (8, wgpu::BindingResource::Sampler(&gpu.clamp)),
                (9, view(&previous.color)),
                (13, view(&previous.distance)),
                (14, view(&current.color)),
                (15, view(&current.distance)),
                (18, view(depth)),
                (19, view(aerial)),
            ],
        );
        dispatch(encoder, &gpu.march, &march, [size.0, size.1, 1], [8, 8, 1]);
        let rows = if fresh { PANORAMA_SIZE.1 } else { PANORAMA_SIZE.1 / 8 };
        let panorama = group(
            &gpu.panorama,
            &[
                (0, camera.binding()),
                (2, gpu.params.as_entire_binding()),
                (3, view(&gpu.shape)),
                (4, view(&gpu.detail)),
                (5, view(&gpu.weather)),
                (6, wgpu::BindingResource::Sampler(&gpu.repeat)),
                (7, view(sky_view)),
                (8, wgpu::BindingResource::Sampler(&gpu.clamp)),
                (21, view(panorama)),
            ],
        );
        dispatch(encoder, &gpu.panorama, &panorama, [PANORAMA_SIZE.0, rows, 1], [8, 8, 1]);
        let upsample = group(&gpu.upsample, &[(0, camera.binding()), (16, view(&current.color)), (17, view(output)), (18, view(depth)), (20, view(&current.distance))]);
        dispatch(encoder, &gpu.upsample, &upsample, [ctx.surface_size.0, ctx.surface_size.1, 1], [8, 8, 1]);
        targets.swap(0, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clouds_follow_the_first_sky_light_and_none_draws_none() {
        let mut world = World::default();
        assert_eq!(cloud_params(&world, [0.0; 2], true).sun[3], 0.0);
        world.add_entity(SkyLight { direction: Vec3::new(0.0, -1.0, 0.0), color: Vec3::one(), intensity: 1000.0 });
        let params = cloud_params(&world, [5.0, 6.0], false);
        assert_eq!(params.sun, [0.0, 1.0, 0.0, 1.0]);
        assert!((params.sun_illuminance[1] - 1000.0).abs() < 50.0, "{:?}", params.sun_illuminance);
        assert_eq!(params.wind, [5.0, 6.0, COVERAGE, 0.0]);
    }
}
