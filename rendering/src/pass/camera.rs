use std::sync::{Arc, RwLock};

use crate::{
    camera::Camera,
    debug_flags::RenderDebugFlags,
    graph::{NodeId, RenderGraph},
    pass::{PassContext, Pass, PassDesc},
    resource::{BindingResource, ResourceDescriptor, ResourceId},
};
use engine_core::{entity::EntityKey, world::World};
use ultraviolet::Mat4;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniform {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub inv_view: [[f32; 4]; 4],
    /// near, far, frame index (mod `FRAME_PERIOD`, for temporal jitter), texture mip bias (negative
    /// while TAA upscales, else 0). Near and far are for linearizing reversed-Z depth.
    pub depth_params: [f32; 4],
    /// Last frame's `view_proj`, for reprojecting history (`ssr_temporal`).
    pub prev_view_proj: [[f32; 4]; 4],
    /// The subpixel offset in `view_proj` (and so in every matrix above), this frame's in xy and
    /// last frame's in zw, in NDC; zero with `taa` off. `taa` undoes it to reproject.
    pub jitter: [f32; 4],
    /// x: world seconds the camera has ticked (wrapping at `TIME_PERIOD`), for animated surfaces
    /// (`gbuffer`'s rain ripples and wind); y: last frame's x, for motion vectors; zw: what plants
    /// sway by (`environment::sway`).
    pub time: [f32; 4],
    /// The weather's `HeightFog` (`environment::fog`; density 0 for none):
    /// density, height falloff, height; w: the weather's wetness (`environment::wetness`).
    pub fog: [f32; 4],
    /// rgb: the fog's radiance (nits); w: the weather's rain.
    pub fog_color: [f32; 4],
    /// xyz: the render origin (`crate::origin`), which every world position above is relative to;
    /// w: 1 while lightning flashes (`environment::lightning`) and the frame after, whose history
    /// holds its light.
    pub origin: [f32; 4],
    /// x: the weather's snow cover, y: its frost (`environment::snow_cover`); zw: x and z of
    /// the unit vector toward the first sky light, whose y is positive.
    pub weather: [f32; 4],
}

/// Halton(2, 3) offset `index` (from 1), in pixels within ±0.5.
fn halton_jitter(index: u32) -> [f32; 2] {
    let halton = |mut i: u32, base: u32| {
        let (mut f, mut r) = (1.0, 0.0);
        while i > 0 {
            f /= base as f32;
            r += f * (i % base) as f32;
            i /= base;
        }
        r
    };
    [halton(index, 2) - 0.5, halton(index, 3) - 0.5]
}

/// Jitter positions `taa` cycles through.
const JITTER_PERIOD: u32 = 8;

/// The frame index in `depth_params.z` wraps here, keeping it exact in f32.
const FRAME_PERIOD: u32 = 1024;

/// `CameraUniform::time` wraps here (s), keeping millisecond precision in f32.
pub(crate) const TIME_PERIOD: f32 = 3600.0;

/// `time` after `camera`'s last tick, wrapping at `TIME_PERIOD`. Passes that animate with
/// `CameraUniform::time` without binding it (`shadow`'s wind) keep their own copy in step.
pub(crate) fn advance_time(time: f32, camera: &Camera) -> f32 {
    (time + camera.frame_time) % TIME_PERIOD
}

impl CameraUniform {
    fn from_camera(camera: &Camera, origin: ultraviolet::DVec3, (width, height): (u32, u32), prev: Option<&Self>, frame: u32, jittered: bool) -> Self {
        let [x, y] = if jittered { halton_jitter(frame % JITTER_PERIOD + 1) } else { [0.0; 2] };
        let jitter = [2.0 * x / width as f32, 2.0 * y / height as f32];
        // Offsets clip xy by jitter × w, i.e. NDC by the jitter.
        let mut offset = Mat4::identity();
        offset.cols[3].x = jitter[0];
        offset.cols[3].y = jitter[1];
        let view_proj = offset * camera.view_proj_matrix_at(origin, width as f32 / height as f32);
        Self {
            view_proj: view_proj.into(),
            inv_view_proj: view_proj.inversed().into(),
            inv_view: camera.view_matrix_at(origin).inversed().into(),
            depth_params: [camera.near, camera.far, (frame % FRAME_PERIOD) as f32, 0.0],
            prev_view_proj: prev.map_or(view_proj.into(), |p| p.view_proj),
            jitter: [jitter[0], jitter[1], prev.map_or(jitter[0], |p| p.jitter[0]), prev.map_or(jitter[1], |p| p.jitter[1])],
            time: [0.0; 4],
            fog: [0.0; 4],
            fog_color: [0.0; 4],
            origin: [origin.x as f32, origin.y as f32, origin.z as f32, 0.0],
            weather: [0.0; 4],
        }
    }
}

pub struct CameraPass {
    node_id: Option<NodeId>,
    pub camera_buffer_id: ResourceId,
    prev: Option<CameraUniform>,
    /// The camera `prev` came from: a cut to another one starts without motion.
    prev_camera: Option<EntityKey>,
    /// The render origin `prev` is relative to.
    prev_origin: ultraviolet::DVec3,
    frame: u32,
    time: f32,
    /// Lightning flashed last frame.
    flashed: bool,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,
}

impl CameraPass {
    pub fn new(graph: &mut RenderGraph, debug_flags: Arc<RwLock<RenderDebugFlags>>) -> (Self, ResourceId) {
        let camera_buffer_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        (
            Self {
                node_id: None,
                camera_buffer_id,
                prev: None,
                prev_camera: None,
                prev_origin: ultraviolet::DVec3::zero(),
                frame: 0,
                time: 0.0,
                flashed: false,
                debug_flags,
            },
            camera_buffer_id,
        )
    }
}

impl PassDesc for CameraPass {
    fn name(&self) -> &'static str {
        "camera"
    }

    fn reads(&self) -> Vec<ResourceId> {
        vec![]
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![self.camera_buffer_id]
    }

    fn layout_entries(&self) -> Vec<wgpu::BindGroupLayoutEntry> {
        vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            count: None,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        }]
    }

    fn binding_resources(&self) -> Vec<BindingResource> {
        vec![BindingResource {
            slot: 0,
            resource_id: self.camera_buffer_id,
            descriptor: ResourceDescriptor::UploadBuffer {
                size: std::mem::size_of::<CameraUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            },
        }]
    }
}

impl Pass for CameraPass {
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
        let (Some(key), Some(main_camera)) = (crate::camera::active_key(world), crate::camera::active(world)) else {
            return;
        };
        if self.prev_camera.replace(key) != Some(key) {
            self.prev = None;
        }

        let (jittered, fog) = {
            let flags = self.debug_flags.read().expect("debug_flags RwLock poisoned");
            (flags.taa, flags.fog)
        };
        // Last frame's matrices, moved to this frame's origin: a point's old-origin position is its
        // new one plus the origin's move.
        let shift = ctx.origin.offset - std::mem::replace(&mut self.prev_origin, ctx.origin.offset);
        if let Some(prev) = self.prev.as_mut().filter(|_| shift != ultraviolet::DVec3::zero()) {
            prev.view_proj = (Mat4::from(prev.view_proj) * Mat4::from_translation(crate::origin::vec3(shift))).into();
        }
        let mut uniform =
            CameraUniform::from_camera(main_camera, ctx.origin.offset, ctx.surface_size, self.prev.as_ref(), self.frame, jittered);
        // Upscaling (TAAU), textures are sampled as sharp as the output needs: TAA gathers the
        // detail over frames, which mips picked for the smaller frame would already have lost.
        let scale = ctx.surface_size.0 as f32 / ctx.output[2].max(1) as f32;
        uniform.depth_params[3] = if jittered && scale < 1.0 { scale.log2() } else { 0.0 };
        uniform.time[1] = self.time;
        self.time = advance_time(self.time, main_camera);
        uniform.time[0] = self.time;
        [uniform.time[2], uniform.time[3]] = crate::environment::sway(world);
        [uniform.weather[0], uniform.weather[1]] = crate::environment::snow_cover(world);
        if let Some(sun) = crate::environment::sky_lights(world).first() {
            let toward = -sun.direction.normalized();
            [uniform.weather[2], uniform.weather[3]] = [toward.x, toward.z];
        }
        let flashing = crate::environment::lightning(world).is_some();
        uniform.origin[3] = f32::from(std::mem::replace(&mut self.flashed, flashing) || flashing);
        let [wetness, rain] = crate::environment::wetness(world);
        uniform.fog[3] = wetness;
        uniform.fog_color[3] = rain;
        if let Some(f) = crate::environment::fog(world).filter(|_| fog) {
            uniform.fog = [f.density.max(0.0), f.height_falloff.max(0.0), f.height, wetness];
            uniform.fog_color = [f.color.x, f.color.y, f.color.z, rain];
        }
        self.prev = Some(uniform);
        self.frame = self.frame.wrapping_add(1);
        let data = bytemuck::bytes_of(&uniform);

        ctx.buffers[&self.camera_buffer_id].write(queue, data);
    }
}
