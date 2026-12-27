//! Auto exposure: a log2-luminance histogram of the exposed frame (`exposure.wgsl`, embedded),
//! read back through a ring of buffers without waiting (like `shadow_pages`), steers a shared
//! adapted exposure toward `KEY`, sunlit places above it and shaded ones below. Only cameras with
//! `Camera::auto_exposure` use it; their own `exposure` then compensates on top of it
//! (`camera_exposure`), and it costs nothing otherwise.
//! It adapts as eyes do: to light at once, to darkness slowly and never all the way, and by night
//! `present.wgsl` sees with the rods (`NightVision`).

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use engine_core::{entity::EntityKey, world::World};

use crate::{
    camera::Camera,
    environment::LightRange,
    graph::NodeId,
    pass::{Pass, PassContext, PassDesc},
    resource::ResourceId,
};

const SHADER: &str = include_str!("exposure.wgsl");
/// Mirror `exposure.wgsl`: bin 0 is black, bins 1.. split log2 luminance `MIN_LOG2` ..
/// `MIN_LOG2 + LOG2_RANGE` evenly.
const BINS: usize = 64;
const MIN_LOG2: f32 = -12.0;
const LOG2_RANGE: f32 = 18.0;
const WORKGROUP: u32 = 16;
/// Mirrors `PIXEL_STEP` in `exposure.wgsl`.
const PIXEL_STEP: u32 = 2;
const HISTOGRAM_BYTES: u64 = (BINS * size_of::<u32>()) as u64;
const RING: usize = 3;
/// The average is taken over the pixels between these brightness percentiles: the darkest half
/// (shadows, night sky) and the brightest few (lamps, signs) don't pull the exposure.
const LOW_PERCENTILE: f32 = 0.5;
const HIGH_PERCENTILE: f32 = 0.95;
/// Exposed luminance the average is brought to: the brighter half of a daylit view reflects about
/// twice mid-grey, so bringing it to mid-grey would leave every day a stop too dark.
const KEY: f32 = 0.36;
/// What `environment::noon_exposure` exposes mid-grey ground at noon to.
const MID_GREY: f32 = 0.18;
/// Rates (1/s) at which the remaining log2 distance to the target decays: toward light (95 % in
/// 1 s), into the dark while the cones adapt (4 s), and past them as the rods do (25 s; minutes in
/// real eyes).
const LIGHT_RATE: f32 = 3.0;
const CONE_RATE: f32 = 0.75;
const ROD_RATE: f32 = 0.12;
/// Share of the scene's adaptation range (`LightRange::adaptation_stops`) the cones cover.
const CONE_SHARE: f32 = 0.6;
/// Share of the stops a place is darker than noon that eyes make up for: shade looks darker than
/// the open.
const DARK_COMPENSATION: f32 = 0.65;
/// Stops a place as bright as noon is shown above `KEY`, so that the sun looks bright.
const SUNLIT_BOOST: f32 = 1.0;
/// Stops above noon at which nothing of that is left: only lamps brighter than the scene's sun
/// reach it, and they aren't daylight.
const LAMPLIT: f32 = 4.0;
/// Share of the stops from noon to moonlight below which rods start to take over from the cones,
/// and where they have.
const RODS: [f32; 2] = [0.8, 1.2];
/// Radius of the blur of what only rods see, as a share of the image's height (1.5 px at 1080p).
const ROD_BLUR: f32 = 1.5 / 1080.0;

/// The adapted exposure (physical radiance to display values before compensation) and the camera
/// it was measured through, `None` until the first histogram comes back.
pub type SharedExposure = Arc<Mutex<Option<(EntityKey, f32)>>>;

/// The exposure a frame renders `camera` with: its own, or with auto exposure the adapted one
/// times its own as compensation. Until the first histogram comes back that is the last camera's
/// on a cut, or the sun's (`environment::starting_exposure`) in a scene just loaded, whose old camera
/// is gone.
pub fn camera_exposure(world: &World, camera: &Camera, adapted: &SharedExposure) -> f32 {
    if !camera.auto_exposure {
        return camera.exposure;
    }
    let adapted = *adapted.lock().expect("exposure poisoned");
    let adapted = adapted.filter(|&(key, _)| world.get_entity::<Camera>(key).is_some()).map(|(_, exposure)| exposure);
    camera.exposure * adapted.or_else(|| crate::environment::starting_exposure(world)).unwrap_or(1.0)
}

/// Mirrors `NightVision` in present.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct NightVision {
    /// Exposed luminance to luminance relative to mid-grey at noon; 0 sees with the cones only.
    pub to_noon: f32,
    /// log2 of that where rods start to take over, and where they have.
    pub rods: [f32; 2],
    pub blur: f32,
}

/// How `present` shows the dark parts of a frame: with an adapting camera in a scene whose clock
/// tells night from day.
pub fn night_vision(world: &World, adapted: &SharedExposure) -> NightVision {
    let (Some(camera), Some(range)) = (crate::camera::active(world), crate::environment::light_range(world)) else {
        return NightVision::default();
    };
    if !camera.auto_exposure {
        return NightVision::default();
    }
    NightVision {
        to_noon: range.noon / (camera_exposure(world, camera, adapted).max(1e-12) * MID_GREY),
        rods: RODS.map(|share| -share * range.moon_stops),
        blur: ROD_BLUR,
    }
}

/// `current` (log2 exposure) after `elapsed` seconds of adapting toward `target`.
fn step(current: f32, target: f32, elapsed: f32, range: Option<LightRange>) -> f32 {
    let rate = if target <= current {
        LIGHT_RATE
    } else if let Some(range) = range {
        // The rods take over in the last stop before the cones' limit.
        let past = current - range.noon.log2() - range.adaptation_stops * CONE_SHARE;
        CONE_RATE + (ROD_RATE - CONE_RATE) * (past + 1.0).clamp(0.0, 1.0)
    } else {
        CONE_RATE
    };
    current + (target - current) * (1.0 - (-rate * elapsed).exp())
}

/// The stops past noon's exposure to show a place with that needs `stops` to be brought to `KEY`.
fn perceived(stops: f32) -> f32 {
    if stops > 0.0 {
        SUNLIT_BOOST + stops * DARK_COMPENSATION
    } else {
        stops + SUNLIT_BOOST * (1.0 + stops / LAMPLIT).max(0.0)
    }
}

/// The adapted exposure after a histogram of a frame rendered with `exposure`: `current` moved for
/// `elapsed` seconds toward the exposure that shows the frame's average (between the percentiles, in
/// log2) as `perceived`, or straight there for the first one. `noon` is `environment::noon_exposure`.
fn adapt(
    histogram: &[u32; BINS],
    exposure: f32,
    current: Option<f32>,
    elapsed: f32,
    noon: Option<f32>,
    range: Option<LightRange>,
) -> Option<f32> {
    let total: u32 = histogram[1..].iter().sum();
    if total == 0 {
        return current;
    }
    let (lo, hi) = (total as f32 * LOW_PERCENTILE, total as f32 * HIGH_PERCENTILE);
    let (mut seen, mut sum, mut weight) = (0.0, 0.0, 0.0);
    for (bin, &count) in histogram.iter().enumerate().skip(1) {
        let count = count as f32;
        let inside = (seen + count).min(hi) - seen.max(lo);
        if inside > 0.0 {
            sum += (MIN_LOG2 + (bin as f32 - 0.5) / (BINS - 2) as f32 * LOG2_RANGE) * inside;
            weight += inside;
        }
        seen += count;
    }
    let luminance = (sum / weight).exp2() / exposure;
    let mut target = (KEY / luminance).log2();
    if let Some(noon) = noon {
        let stops = perceived(target - noon.log2());
        target = noon.log2() + range.map_or(stops, |range| stops.min(range.adaptation_stops));
    }
    Some(current.map_or(target, |c| step(c.log2(), target, elapsed, range)).exp2())
}

#[derive(Default)]
enum State {
    #[default]
    Free,
    /// Copied in this frame's commands, rendered through this camera with this exposure.
    Copied(EntityKey, f32),
    Mapping(Arc<AtomicBool>, EntityKey, f32),
}

struct Gpu {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    histogram: wgpu::Buffer,
    ring: Vec<(wgpu::Buffer, State)>,
    /// Keyed by the color view address.
    bind_group: Option<(usize, wgpu::BindGroup)>,
}

pub struct ExposurePass {
    node_id: Option<NodeId>,
    color_id: ResourceId,
    adapted: SharedExposure,
    /// Seconds since a histogram last moved `adapted`.
    elapsed: f32,
    gpu: Option<Gpu>,
}

impl ExposurePass {
    /// Measures `color_id`, an HDR frame already multiplied by the exposure.
    pub fn new(color_id: ResourceId, adapted: SharedExposure) -> Self {
        Self { node_id: None, color_id, adapted, elapsed: 0.0, gpu: None }
    }

    fn create_gpu(device: &wgpu::Device) -> Gpu {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("exposure"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("exposure"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("exposure"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("exposure"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            })),
            module: &module,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = |label, usage| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: HISTOGRAM_BYTES, usage, mapped_at_creation: false })
        };
        Gpu {
            pipeline,
            layout,
            histogram: buffer("exposure_histogram", wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST),
            ring: (0..RING)
                .map(|_| (buffer("exposure_readback", wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ), State::Free))
                .collect(),
            bind_group: None,
        }
    }
}

impl PassDesc for ExposurePass {
    fn name(&self) -> &'static str {
        "exposure"
    }

    fn reads(&self) -> Vec<ResourceId> {
        vec![self.color_id]
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![]
    }

    fn has_side_effects(&self) -> bool {
        true
    }
}

impl Pass for ExposurePass {
    fn bind_node_id(&mut self, node_id: NodeId) {
        self.node_id = Some(node_id);
    }

    /// A resize recreates the color target in the same graph slot, so its view keeps the address
    /// the bind group is keyed by: drop the bind group, or it goes on reading the old texture.
    fn on_resize(&mut self, _width: u32, _height: u32) {
        if let Some(gpu) = &mut self.gpu {
            gpu.bind_group = None;
        }
    }

    fn execute(
        &mut self,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassContext<'_>,
        world: &World,
    ) {
        let gpu = self.gpu.get_or_insert_with(|| Self::create_gpu(device));
        let Some(&color) = ctx.views.get(&self.color_id) else { return };
        let (Some(key), Some(camera)) = (crate::camera::active_key(world), crate::camera::active(world)) else { return };
        if !camera.auto_exposure {
            return;
        }
        self.elapsed += camera.frame_time;
        // The exposure this frame was lit with, before any histogram below moves it.
        let exposure = camera_exposure(world, camera, &self.adapted);

        for (buffer, state) in &mut gpu.ring {
            match std::mem::take(state) {
                State::Mapping(ready, camera_key, used) if ready.load(Ordering::Acquire) => {
                    let histogram: [u32; BINS] = {
                        let data = buffer.slice(..).get_mapped_range().expect("exposure histogram not mapped");
                        bytemuck::cast_slice::<u8, u32>(&data).try_into().expect("histogram length")
                    };
                    buffer.unmap();
                    // Measured before a cut.
                    if camera_key != key {
                        continue;
                    }
                    let mut adapted = self.adapted.lock().expect("exposure poisoned");
                    let current = adapted.filter(|&(k, _)| k == key).map(|(_, exposure)| exposure);
                    let (noon, range) = (crate::environment::noon_exposure(world), crate::environment::light_range(world));
                    if let Some(next) = adapt(&histogram, used, current, std::mem::take(&mut self.elapsed), noon, range) {
                        *adapted = Some((key, next));
                    }
                }
                State::Copied(camera_key, used) => {
                    let ready = Arc::new(AtomicBool::new(false));
                    let flag = Arc::clone(&ready);
                    buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
                        if result.is_ok() {
                            flag.store(true, Ordering::Release);
                        }
                    });
                    *state = State::Mapping(ready, camera_key, used);
                }
                other => *state = other,
            }
        }
        let _ = device.poll(wgpu::PollType::Poll);

        // Eyes don't adapt to a flash: measured, it left the night dim for seconds.
        if crate::environment::lightning(world).is_some() {
            self.elapsed = 0.0;
            return;
        }
        let Some((buffer, state)) = gpu.ring.iter_mut().find(|(_, s)| matches!(s, State::Free)) else { return };
        let view = std::ptr::from_ref(color) as usize;
        if gpu.bind_group.as_ref().is_none_or(|(k, _)| *k != view) {
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("exposure"),
                layout: &gpu.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(color) },
                    wgpu::BindGroupEntry { binding: 1, resource: gpu.histogram.as_entire_binding() },
                ],
            });
            gpu.bind_group = Some((view, bind_group));
        }
        let Some((_, bind_group)) = &gpu.bind_group else { return };

        encoder.clear_buffer(&gpu.histogram, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("exposure"), timestamp_writes: None });
            pass.set_pipeline(&gpu.pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            let (width, height) = ctx.surface_size;
            pass.dispatch_workgroups(width.div_ceil(WORKGROUP * PIXEL_STEP), height.div_ceil(WORKGROUP * PIXEL_STEP), 1);
        }
        encoder.copy_buffer_to_buffer(&gpu.histogram, 0, buffer, 0, HISTOGRAM_BYTES);
        *state = State::Copied(key, exposure);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A histogram with `count` pixels at each exposed log2 luminance.
    fn histogram(at: &[(f32, u32)]) -> [u32; BINS] {
        let mut bins = [0; BINS];
        for &(log2, count) in at {
            let t = ((log2 - MIN_LOG2) / LOG2_RANGE).clamp(0.0, 1.0);
            bins[((t * (BINS - 2) as f32) as usize + 1).min(BINS - 1)] += count;
        }
        bins
    }

    #[test]
    fn a_uniform_frame_is_brought_to_the_key() {
        // Exposed luminance 2 at exposure 0.5: physical 4, so the target exposure is KEY / 4.
        let target = adapt(&histogram(&[(1.0, 1000)]), 0.5, None, 0.0, None, None).unwrap();
        assert!((target - KEY / 4.0).abs() / (KEY / 4.0) < 0.15, "{target}");
    }

    #[test]
    fn the_darkest_half_and_brightest_few_are_ignored() {
        // Half the frame black-ish, a few lamps: the average is the mid-tones'.
        let frame = histogram(&[(-10.0, 500), (0.0, 470), (5.5, 30)]);
        let target = adapt(&frame, 1.0, None, 0.0, None, None).unwrap();
        assert!((target - KEY).abs() / KEY < 0.15, "{target}");
    }

    #[test]
    fn adaptation_moves_part_of_the_way() {
        let step = |from, elapsed| adapt(&histogram(&[(0.0, 100)]), 1.0, Some(from), elapsed, None, None).unwrap();
        let next = step(KEY * 4.0, 1.0 / 60.0);
        assert!(next < KEY * 4.0 && next > KEY * 3.0, "{next}");
        assert_eq!(adapt(&[0; BINS], 1.0, Some(2.0), 1.0, None, None), Some(2.0), "no pixels: unchanged");
        // One second takes as far at 15 fps as at 60.
        let second = |fps: u32| (0..fps).fold(KEY * 1024.0, |from, _| step(from, 1.0 / fps as f32));
        assert!((second(15) / second(60) - 1.0).abs() < 0.01, "{} {}", second(15), second(60));
    }

    #[test]
    fn eyes_take_to_light_faster_than_to_darkness_and_to_real_darkness_slowest() {
        let range = Some(LightRange { noon: 1.0, adaptation_stops: 10.0, moon_stops: 9.0 });
        let after = |from: f32, to: f32, seconds: u32| (0..seconds * 60).fold(from, |c, _| step(c, to, 1.0 / 60.0, range));
        assert!(after(8.0, 0.0, 1) < 0.5, "into the light");
        assert!((0.8..2.5).contains(&after(0.0, 4.0, 1)) && after(0.0, 4.0, 4) > 3.5, "into a dim room");
        let dark = after(0.0, 10.0, 6);
        assert!(dark > 5.0 && dark < 8.0, "the cones are done, the rods aren't: {dark}");
        assert!(after(0.0, 10.0, 40) > 9.7);
        let capped = adapt(&histogram(&[(-12.0, 100)]), 1.0, None, 0.0, Some(1.0), range.map(|r| LightRange { adaptation_stops: 5.0, ..r }));
        assert_eq!(capped, Some(32.0));
    }

    #[test]
    fn the_open_looks_brighter_than_the_shade_with_or_without_a_clock() {
        // What a place `stops` darker than noon is shown at, in stops from `KEY`.
        let shown = |stops: f32| {
            let target = adapt(&histogram(&[(KEY.log2() - stops, 100)]), 1.0, None, 0.0, Some(1.0), None).unwrap();
            target.log2() - stops
        };
        assert!((shown(1.0) - 0.65).abs() < 0.2, "a sunlit roof: {}", shown(1.0));
        assert!((shown(6.0) + 1.1).abs() < 0.2, "a shaded courtyard: {}", shown(6.0));
        assert!(shown(-5.0).abs() < 0.2, "lamps far brighter than the sun: {}", shown(-5.0));
        for quarter in -30..30 {
            assert!(perceived(quarter as f32 / 4.0) < perceived((quarter + 1) as f32 / 4.0));
        }
    }

    #[test]
    fn a_new_scene_starts_from_its_sun_and_a_cut_from_the_last_camera() {
        let camera = || Camera {
            up: ultraviolet::Vec3::unit_y(),
            eye: ultraviolet::DVec3::zero(),
            target: ultraviolet::DVec3::unit_z(),
            fovy: 1.0,
            aspect: None,
            near: 0.1,
            far: 100.0,
            exposure: 2.0,
            auto_exposure: true,
            depth_of_field: None,
            shutter_speed: None,
            frame_time: crate::camera::DEFAULT_FRAME_TIME,
            active: false,
        };
        let mut world = World::default();
        let first = world.add_entity(camera());
        let adapted = SharedExposure::default();
        assert_eq!(camera_exposure(&world, &camera(), &adapted), 2.0, "nothing to go by");
        world.add_entity(crate::light::SkyLight { direction: -ultraviolet::Vec3::unit_y(), color: ultraviolet::Vec3::one(), intensity: 100.0 });
        let sun = 2.0 * std::f32::consts::PI / 100.0;
        assert_eq!(camera_exposure(&world, &camera(), &adapted), sun);
        *adapted.lock().unwrap() = Some((first, 0.5));
        world.add_entity(camera());
        assert_eq!(camera_exposure(&world, &camera(), &adapted), 1.0, "a cut keeps the last camera's");
        world.remove_entity(first);
        assert_eq!(camera_exposure(&world, &camera(), &adapted), sun, "another scene's is dropped");
    }
}
