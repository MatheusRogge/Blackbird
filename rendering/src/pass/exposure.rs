//! Auto exposure: a log2-luminance histogram of the exposed frame (`exposure.wgsl`, embedded),
//! read back through a ring of buffers without waiting (like `shadow_pages`), steers a shared
//! adapted exposure toward mid-grey. Only cameras with `Camera::auto_exposure` use it; their own
//! `exposure` then compensates on top of it (`camera_exposure`), and it costs nothing otherwise.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use engine_core::world::World;

use crate::{
    camera::Camera,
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
/// Exposed luminance the average is brought to (mid-grey before tone mapping).
const KEY: f32 = 0.18;
/// Share of the remaining log2 distance to the target covered per frame (~95 % in 1 s at 60 fps).
const ADAPT_PER_FRAME: f32 = 0.05;

/// The adapted exposure (physical radiance to display values before compensation), `None`
/// until the first histogram comes back.
pub type SharedExposure = Arc<Mutex<Option<f32>>>;

/// The exposure a frame renders `camera` with: its own, or with auto exposure the adapted one
/// times its own as compensation.
pub fn camera_exposure(camera: &Camera, adapted: &SharedExposure) -> f32 {
    if !camera.auto_exposure {
        return camera.exposure;
    }
    camera.exposure * adapted.lock().expect("exposure poisoned").unwrap_or(1.0)
}

/// The adapted exposure after a histogram of a frame rendered with `exposure`: `current` moved
/// toward the exposure that brings the frame's average (between the percentiles, in log2) to `KEY`,
/// or straight there for the first one.
fn adapt(histogram: &[u32; BINS], exposure: f32, current: Option<f32>) -> Option<f32> {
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
    let target = KEY / luminance;
    Some(current.map_or(target, |m| m * (target / m).powf(ADAPT_PER_FRAME)))
}

#[derive(Default)]
enum State {
    #[default]
    Free,
    /// Copied in this frame's commands, rendered with this exposure.
    Copied(f32),
    Mapping(Arc<AtomicBool>, f32),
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
    gpu: Option<Gpu>,
}

impl ExposurePass {
    /// Measures `color_id`, an HDR frame already multiplied by the exposure.
    pub fn new(color_id: ResourceId, adapted: SharedExposure) -> Self {
        Self { node_id: None, color_id, adapted, gpu: None }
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
        let camera = crate::camera::active(world);
        let Some(camera) = camera.filter(|c| c.auto_exposure) else { return };
        // The exposure this frame was lit with, before any histogram below moves it.
        let exposure = camera_exposure(camera, &self.adapted);

        for (buffer, state) in &mut gpu.ring {
            match std::mem::take(state) {
                State::Mapping(ready, used) if ready.load(Ordering::Acquire) => {
                    let histogram: [u32; BINS] = {
                        let data = buffer.slice(..).get_mapped_range().expect("exposure histogram not mapped");
                        bytemuck::cast_slice::<u8, u32>(&data).try_into().expect("histogram length")
                    };
                    buffer.unmap();
                    let mut adapted = self.adapted.lock().expect("exposure poisoned");
                    *adapted = adapt(&histogram, used, *adapted);
                    if let Some(max) = crate::environment::max_exposure(world) {
                        *adapted = adapted.map(|a| a.min(max));
                    }
                }
                State::Copied(used) => {
                    let ready = Arc::new(AtomicBool::new(false));
                    let flag = Arc::clone(&ready);
                    buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
                        if result.is_ok() {
                            flag.store(true, Ordering::Release);
                        }
                    });
                    *state = State::Mapping(ready, used);
                }
                other => *state = other,
            }
        }
        let _ = device.poll(wgpu::PollType::Poll);

        let Some((buffer, state)) = gpu.ring.iter_mut().find(|(_, s)| matches!(s, State::Free)) else { return };
        let key = std::ptr::from_ref(color) as usize;
        if gpu.bind_group.as_ref().is_none_or(|(k, _)| *k != key) {
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("exposure"),
                layout: &gpu.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(color) },
                    wgpu::BindGroupEntry { binding: 1, resource: gpu.histogram.as_entire_binding() },
                ],
            });
            gpu.bind_group = Some((key, bind_group));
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
        *state = State::Copied(exposure);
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
        let target = adapt(&histogram(&[(1.0, 1000)]), 0.5, None).unwrap();
        assert!((target - KEY / 4.0).abs() / (KEY / 4.0) < 0.15, "{target}");
    }

    #[test]
    fn the_darkest_half_and_brightest_few_are_ignored() {
        // Half the frame black-ish, a few lamps: the average is the mid-tones'.
        let frame = histogram(&[(-10.0, 500), (0.0, 470), (5.5, 30)]);
        let target = adapt(&frame, 1.0, None).unwrap();
        assert!((target - KEY).abs() / KEY < 0.15, "{target}");
    }

    #[test]
    fn adaptation_moves_part_of_the_way() {
        let next = adapt(&histogram(&[(0.0, 100)]), 1.0, Some(KEY * 4.0)).unwrap();
        assert!(next < KEY * 4.0 && next > KEY * 3.0, "{next}");
        assert_eq!(adapt(&[0; BINS], 1.0, Some(2.0)), Some(2.0), "no pixels: unchanged");
    }
}
