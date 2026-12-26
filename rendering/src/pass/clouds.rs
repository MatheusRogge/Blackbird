//! Volumetric clouds (`pbr/shaders/clouds.wgsl`) for the weather's `clouds::Clouds`: a layer 1.5 to
//! 5 km above the ground, shaped
//! by noise generated on the GPU once (128³ Perlin-Worley, 32³ Worley detail, a 512² weather map
//! over 32 km) and lit by the first `SkyLight` and the sky view. Marched at half width and half
//! height, one pixel in each block per frame (`cloud_checker` wide), the rest reprojected from last frame by
//! their cloud distance, then upsampled into a screen texture that composite lays over the scene.
//! Marches stop at the farthest geometry in their 2 × 2 block, and the sky pass's aerial
//! perspective is applied at the cloud distance. It also lays the clouds over the sky view in the
//! light buffers' sky panorama, an eighth of its rows a frame, which reflections, probe captures and
//! probe rays read for the sky. Every `cloud_shadow_interval` frames it also renders the cloud shadow
//! map: the sun's transmittance through the layer over the ground around the camera, which the
//! first sky light's direct light is multiplied by (`wgsl/sky.wgsl`'s `cloud_shadow_coord`), and
//! `composite` lights the far height fog with.

use std::sync::{Arc, RwLock};

use engine_core::world::World;
use ultraviolet::{DVec3, Vec3};

use crate::{
    atmosphere,
    clouds::CloudVolume,
    environment,
    debug_flags::RenderDebugFlags,
    graph::{NodeId, RenderGraph},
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
/// `CloudVolume`s that apply; mirrors `MAX_VOLUMES` in the shader.
pub const MAX_VOLUMES: usize = 8;
/// Mirror `CLOUD_BOTTOM` and `CLOUD_TOP` in the shader (m above y = 0).
const CLOUD_BOTTOM: f64 = 1500.0;
const CLOUD_TOP: f32 = 5000.0;
const SHADOW_SIZE: u32 = 512;
/// Half the width (m) of the cloud base the shadow map covers, centred where the sun crosses it on
/// its way to the camera.
const SHADOW_HALF_EXTENT: f64 = 8000.0;
/// Lower suns light the camera through clouds beyond the map, so they cast no cloud shadow.
const SHADOW_MIN_SUN_HEIGHT: f32 = 0.05;

/// Mirrors `CloudParams` in the shader.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct CloudParams {
    sun: [f32; 4],
    sun_illuminance: [f32; 4],
    wind: [f32; 4],
    /// x: most steps through the layer; y: side of the blocks one pixel of is marched per frame;
    /// z: `CloudVolume`s in `volumes`; w: the weather's rain or snow (`WeatherState::rain`).
    march: [f32; 4],
    /// A lightning flash (`environment::lightning`): centre x, z (world), radius, radiance; 0 none.
    flash: [f32; 4],
    /// Per `CloudVolume`: centre x, z (world), radius, coverage; then precipitation.
    volumes: [[f32; 4]; 2 * MAX_VOLUMES],
}

/// Mirrors `CloudShadow` in `wgsl/sky.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct CloudShadowParams {
    /// xy: the map's centre on the cloud base (world xz, origin-relative); z: half its width, 0
    /// for no map; w: the clouds' top.
    center: [f32; 4],
    /// xyz: toward the first sky light (0 with none); w: the clouds' base.
    sun: [f32; 4],
    /// rgb: the first sky light's illuminance at the ground, with or without clouds, for
    /// `composite`'s far fog.
    light: [f32; 4],
}

/// The cloud shadow map and its `CloudShadowParams`, allocated with the light buffers that carry
/// them.
pub(crate) fn alloc_shadow(graph: &mut RenderGraph) -> (ResourceId, ResourceId) {
    let map = graph.alloc_resource_id(ResourceDescriptor::FixedTexture {
        size: wgpu::Extent3d { width: SHADOW_SIZE, height: SHADOW_SIZE, depth_or_array_layers: 1 },
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        format: FORMAT,
    });
    let params = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
        size: size_of::<CloudShadowParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    (map, params)
}

/// The cloud shadow map's centre (world xz): where the sun (`sun`, toward it) crosses the cloud
/// base on its way to `eye`, or to the base below it from inside or above the layer, snapped to the
/// map's texels so the shadows don't shimmer. None with the sun too low.
fn shadow_center(eye: DVec3, sun: Vec3) -> Option<[f64; 2]> {
    if sun.y < SHADOW_MIN_SUN_HEIGHT {
        return None;
    }
    let t = (CLOUD_BOTTOM - eye.y.min(CLOUD_BOTTOM)) / f64::from(sun.y);
    let texel = 2.0 * SHADOW_HALF_EXTENT / f64::from(SHADOW_SIZE);
    let snap = |v: f64| (v / texel).round() * texel;
    Some([snap(eye.x + f64::from(sun.x) * t), snap(eye.z + f64::from(sun.z) * t)])
}

/// The marched clouds at half resolution: colour (exposed radiance, transmittance) and distance.
struct Target {
    color: wgpu::TextureView,
    distance: wgpu::TextureView,
}

struct Gpu {
    march: wgpu::ComputePipeline,
    panorama: wgpu::ComputePipeline,
    shadow: wgpu::ComputePipeline,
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
    cloud_shadow_id: ResourceId,
    cloud_shadow_params_id: ResourceId,
    output_id: ResourceId,
    shader: ShaderAsset,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,
    gpu: Option<Gpu>,
    /// This frame's and last frame's targets, swapped every frame, and their size.
    targets: Option<((u32, u32), [Target; 2])>,
    /// How far (m) the wind has carried the clouds, wrapped to the weather map.
    wind: [f64; 2],
    /// Lightning lit the clouds last frame.
    flashed: bool,
    /// The shadow map's centre (world xz) when it was last rendered, and frames since.
    shadow: (Option<[f64; 2]>, u32),
}

impl CloudsPass {
    pub fn new(
        graph: &mut RenderGraph,
        camera_buffer_id: ResourceId,
        depth_id: ResourceId,
        cluster_params_id: ResourceId,
        light_buffers: &LightBuffers,
        shader: ShaderAsset,
        debug_flags: Arc<RwLock<RenderDebugFlags>>,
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
            cloud_shadow_id: light_buffers.cloud_shadow_id,
            cloud_shadow_params_id: light_buffers.cloud_shadow_params_id,
            output_id,
            shader,
            debug_flags,
            gpu: None,
            targets: None,
            wind: [0.0; 2],
            flashed: false,
            shadow: (None, 0),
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
            shadow: pipeline("cs_shadow"),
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

/// `CloudParams` for the weather's clouds (`wind`: how far it has carried them) and the first sky
/// light; without either, no clouds.
fn cloud_params(world: &World, wind: [f64; 2], fresh: bool) -> CloudParams {
    let clouds = environment::clouds(world);
    let wind = [wind[0] as f32, wind[1] as f32, clouds.map_or(0.0, |c| c.coverage), if fresh { 1.0 } else { 0.0 }];
    let (Some(_), Some((sun, illuminance))) = (clouds, first_sun(world)) else {
        return CloudParams { sun: [0.0, 1.0, 0.0, 0.0], sun_illuminance: [0.0; 4], wind, march: [0.0; 4], flash: [0.0; 4], volumes: [[0.0; 4]; 2 * MAX_VOLUMES] };
    };
    let mut volumes = [[0.0; 4]; 2 * MAX_VOLUMES];
    let storms = world.get_entities::<CloudVolume>();
    for (i, v) in storms.iter().take(MAX_VOLUMES).enumerate() {
        volumes[2 * i] = [v.center.x as f32, v.center.y as f32, v.radius, v.coverage];
        volumes[2 * i + 1] = [v.precipitation, 0.0, 0.0, 0.0];
    }
    // The weather's own, not a local storm's: those shape their clouds themselves.
    let rain = world.get_entities::<environment::Weather>().first().map_or(0.0, |w| w.current.rain);
    let march = [0.0, 0.0, storms.len().min(MAX_VOLUMES) as f32, rain];
    let eye = crate::camera::active(world).map_or(ultraviolet::DVec3::zero(), |c| c.eye);
    let flash = environment::lightning(world).map_or([0.0; 4], |f| {
        [(eye.x + f64::from(f.offset[0])) as f32, (eye.z + f64::from(f.offset[1])) as f32, f.radius, f.radiance]
    });
    CloudParams { sun: [sun.x, sun.y, sun.z, 1.0], sun_illuminance: [illuminance.x, illuminance.y, illuminance.z, 0.0], wind, march, flash, volumes }
}

/// Toward the first sky light, and its illuminance at the ground.
fn first_sun(world: &World) -> Option<(Vec3, Vec3)> {
    let light = environment::sky_lights(world).first().copied()?;
    let direction = light.direction.normalized();
    Some((-direction, atmosphere::ground_color(light.color, direction, environment::aerosols(world)) * light.intensity))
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
        vec![self.output_id, self.sky_panorama_id, self.cloud_shadow_id, self.cloud_shadow_params_id]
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
        let (Some(&shadow_map), Some(shadow_params)) = (ctx.views.get(&self.cloud_shadow_id), ctx.buffers.get(&self.cloud_shadow_params_id)) else {
            return;
        };
        let size = (ctx.surface_size.0.div_ceil(2).max(1), ctx.surface_size.1.div_ceil(2).max(1));
        let fresh = self.targets.as_ref().is_none_or(|(s, _)| *s != size);
        if fresh {
            self.targets = Some((size, Self::create_targets(device, size)));
        }
        let gpu = self.gpu.get_or_insert_with(|| Self::create_gpu(&self.shader, device, encoder));
        let Some((_, targets)) = &mut self.targets else { return };

        let active = crate::camera::active(world);
        let delta = f64::from(active.map_or(0.0, |c| c.frame_time));
        let drift = environment::clouds(world).map_or([0.0; 2], |c| c.wind);
        self.wind = std::array::from_fn(|i| (self.wind[i] + f64::from(drift[i]) * delta).rem_euclid(WEATHER_METRES));
        let (steps, checker, shadow_interval) = {
            let flags = self.debug_flags.read().expect("debug_flags poisoned");
            (flags.cloud_steps.max(1), flags.cloud_checker.clamp(1, 4), flags.cloud_shadow_interval.max(1))
        };
        let mut params = cloud_params(world, self.wind, fresh);
        params.march[0] = steps as f32;
        params.march[1] = checker as f32;
        // A flash outruns the history: march every pixel while it lights the clouds and once after.
        let flashing = params.flash[3] > 0.0;
        if flashing || self.flashed {
            params.wind[3] = 1.0;
        }
        self.flashed = flashing;
        queue.write_buffer(&gpu.params, 0, bytemuck::bytes_of(&params));

        let sun = Vec3::new(params.sun[0], params.sun[1], params.sun[2]);
        let refresh_shadow = self.shadow.1.is_multiple_of(shadow_interval);
        if refresh_shadow {
            self.shadow.0 = active.filter(|_| params.sun[3] > 0.0).and_then(|c| shadow_center(c.eye, sun));
        }
        self.shadow.1 = self.shadow.1.wrapping_add(1);
        // Written every frame: the centre is relative to this frame's origin.
        let mut shadow = CloudShadowParams::default();
        if let Some([x, z]) = self.shadow.0 {
            shadow.center = [(x - ctx.origin.offset.x) as f32, (z - ctx.origin.offset.z) as f32, SHADOW_HALF_EXTENT as f32, CLOUD_TOP];
        }
        if let Some((sun, light)) = first_sun(world) {
            shadow.sun = [sun.x, sun.y, sun.z, CLOUD_BOTTOM as f32];
            shadow.light = [light.x, light.y, light.z, environment::stars(world)];
        }
        shadow_params.write(queue, bytemuck::bytes_of(&shadow));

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
        let rows = if params.wind[3] > 0.0 { PANORAMA_SIZE.1 } else { PANORAMA_SIZE.1 / 8 };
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
                (23, shadow_params.binding()),
            ],
        );
        dispatch(encoder, &gpu.panorama, &panorama, [PANORAMA_SIZE.0, rows, 1], [8, 8, 1]);
        if refresh_shadow && self.shadow.0.is_some() {
            let shadow = group(
                &gpu.shadow,
                &[
                    (0, camera.binding()),
                    (2, gpu.params.as_entire_binding()),
                    (3, view(&gpu.shape)),
                    (4, view(&gpu.detail)),
                    (5, view(&gpu.weather)),
                    (6, wgpu::BindingResource::Sampler(&gpu.repeat)),
                    (23, shadow_params.binding()),
                    (24, view(shadow_map)),
                ],
            );
            dispatch(encoder, &gpu.shadow, &shadow, [SHADOW_SIZE, SHADOW_SIZE, 1], [8, 8, 1]);
        }
        let upsample = group(&gpu.upsample, &[(0, camera.binding()), (16, view(&current.color)), (17, view(output)), (18, view(depth)), (20, view(&current.distance))]);
        dispatch(encoder, &gpu.upsample, &upsample, [ctx.surface_size.0, ctx.surface_size.1, 1], [8, 8, 1]);
        targets.swap(0, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        environment::{Weather, WeatherKind},
        light::SkyLight,
    };

    #[test]
    fn clouds_need_a_cloudy_weather_and_follow_the_first_sky_light() {
        let mut world = World::default();
        world.add_entity(SkyLight { direction: Vec3::new(0.0, -1.0, 0.0), color: Vec3::one(), intensity: 1000.0 });
        assert_eq!(cloud_params(&world, [0.0; 2], true).sun[3], 0.0);
        world.add_entity(Weather { time: None, ..Weather::new(WeatherKind::Clear) });
        let params = cloud_params(&world, [5.0, 6.0], false);
        assert_eq!(params.sun, [0.0, 1.0, 0.0, 1.0]);
        assert!((params.sun_illuminance[1] - 1000.0).abs() < 50.0, "{:?}", params.sun_illuminance);
        assert_eq!(params.wind, [5.0, 6.0, 0.2, 0.0]);
        assert_eq!(params.march[2], 0.0);
        world.add_entity(CloudVolume { center: ultraviolet::DVec2::new(100.0, -50.0), radius: 2000.0, coverage: 0.9, precipitation: 0.7 });
        let params = cloud_params(&world, [0.0; 2], false);
        assert_eq!((params.march[2], params.volumes[0], params.volumes[1][0]), (1.0, [100.0, -50.0, 2000.0, 0.9], 0.7));
    }

    #[test]
    fn the_shadow_map_centres_where_the_sun_crosses_the_cloud_base_toward_the_camera() {
        let texel = 2.0 * SHADOW_HALF_EXTENT / f64::from(SHADOW_SIZE);
        let sun = Vec3::new(1.0, 1.0, 0.0).normalized();
        let [x, z] = shadow_center(DVec3::new(100.0, 500.0, -40.0), sun).unwrap();
        assert!((x - 1100.0).abs() <= texel / 2.0 && z.abs() <= texel / 2.0 + 40.0, "{x} {z}");
        assert_eq!(x % texel, 0.0);
        assert_eq!(shadow_center(DVec3::new(64.0, 7000.0, 0.0), sun), Some([62.5, 0.0]));
        assert_eq!(shadow_center(DVec3::zero(), Vec3::new(1.0, 0.01, 0.0).normalized()), None);
    }
}
