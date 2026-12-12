//! Per-object motion blur (`pbr/shaders/motion_blur.wgsl`, McGuire et al. 2012) on the anti-aliased
//! HDR frame (`taa`'s output, at the output resolution), from the G-buffer's motion vectors over the
//! shutter's open time: a physical camera's shutter speed over the frame's world time, else
//! `RenderDebugFlags::shutter_angle`. Only moving objects blur unless `camera_motion_blur`. Off with
//! the `motion_blur` flag (a quality preset toggle): the frame is copied through.

use std::sync::{Arc, RwLock};

use engine_core::world::World;

use crate::{
    camera::Camera,
    debug_flags::RenderDebugFlags,
    graph::{NodeId, RenderGraph},
    pass::{Pass, PassContext, PassDesc},
    resource::{ResourceDescriptor, ResourceId},
    shader::ShaderAsset,
};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const VELOCITY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
/// Mirrors `TILE` in motion_blur.wgsl: tile side and longest half blur extent, in render pixels.
const TILE: u32 = 20;

struct Pipelines {
    velocity: wgpu::RenderPipeline,
    tile_max: wgpu::RenderPipeline,
    neighbor_max: wgpu::RenderPipeline,
    gather: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

/// The intermediate targets (half blur extents at the render resolution, per-tile maxima) and each
/// stage's bind group, which binds the targets it doesn't render into. Rebuilt with the sizes or
/// any input view.
struct Targets {
    key: (u32, u32, u32, u32, [usize; 3]),
    blur_velocity: wgpu::TextureView,
    tiles: wgpu::TextureView,
    neighbors: wgpu::TextureView,
    groups: [wgpu::BindGroup; 4],
}

pub struct MotionBlurPass {
    node_id: Option<NodeId>,
    input_id: ResourceId,
    depth_id: ResourceId,
    velocity_id: ResourceId,
    camera_buffer_id: ResourceId,
    params_id: ResourceId,
    output_id: ResourceId,
    shader: ShaderAsset,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,
    pipelines: Option<Pipelines>,
    targets: Option<Targets>,
}

impl MotionBlurPass {
    /// `input_id` must be an `OutputTexture` allowing `COPY_SRC`. Returns the pass and its output.
    pub fn new(
        graph: &mut RenderGraph,
        input_id: ResourceId,
        depth_id: ResourceId,
        velocity_id: ResourceId,
        camera_buffer_id: ResourceId,
        shader: ShaderAsset,
        debug_flags: Arc<RwLock<RenderDebugFlags>>,
    ) -> (Self, ResourceId) {
        let output_id = graph.alloc_resource_id(ResourceDescriptor::OutputTexture {
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        });
        let params_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let pass = Self {
            node_id: None,
            input_id,
            depth_id,
            velocity_id,
            camera_buffer_id,
            params_id,
            output_id,
            shader,
            debug_flags,
            pipelines: None,
            targets: None,
        };
        (pass, output_id)
    }

    fn create_pipelines(&self, device: &wgpu::Device) -> Pipelines {
        let module = self.shader.compile(device).expect("motion blur shader compile failed");
        let texture = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { multisampled: false, view_dimension: wgpu::TextureViewDimension::D2, sample_type },
            count: None,
        };
        let uniform = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let float = wgpu::TextureSampleType::Float { filterable: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("motion_blur"),
            entries: &[
                texture(0, float),
                texture(1, wgpu::TextureSampleType::Depth),
                texture(2, wgpu::TextureSampleType::Float { filterable: false }),
                uniform(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                uniform(5),
                texture(6, float),
                texture(7, float),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("motion_blur"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str, format: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    targets: &[Some(format.into())],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        Pipelines {
            velocity: pipeline("fs_velocity", VELOCITY_FORMAT),
            tile_max: pipeline("fs_tile_max", VELOCITY_FORMAT),
            neighbor_max: pipeline("fs_neighbor_max", VELOCITY_FORMAT),
            gather: pipeline("fs_gather", FORMAT),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("motion_blur"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            layout,
        }
    }
}

/// Share of a frame the shutter is open: a physical shutter speed over the frame's world time, else
/// the shutter angle, at most the whole frame.
fn shutter_fraction(camera: &Camera, shutter_angle: f32) -> f32 {
    camera.shutter_speed.map_or(shutter_angle / 360.0, |s| s / camera.frame_time.max(1e-4)).clamp(0.0, 1.0)
}

fn draw(encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, pipeline: &wgpu::RenderPipeline, bind_group: &wgpu::BindGroup) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("motion_blur"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
        })],
        ..Default::default()
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

impl PassDesc for MotionBlurPass {
    fn name(&self) -> &'static str {
        "motion_blur"
    }

    fn reads(&self) -> Vec<ResourceId> {
        vec![self.input_id, self.depth_id, self.velocity_id, self.camera_buffer_id]
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![self.output_id, self.params_id]
    }
}

impl Pass for MotionBlurPass {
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
        let view = |id| ctx.views.get(id).copied();
        let (Some(input), Some(&input_texture), Some(depth), Some(velocity), Some(output), Some(&output_texture), Some(&camera), Some(&params)) = (
            view(&self.input_id),
            ctx.textures.get(&self.input_id),
            view(&self.depth_id),
            view(&self.velocity_id),
            view(&self.output_id),
            ctx.textures.get(&self.output_id),
            ctx.buffers.get(&self.camera_buffer_id),
            ctx.buffers.get(&self.params_id),
        ) else {
            return;
        };
        if self.pipelines.is_none() {
            self.pipelines = Some(self.create_pipelines(device));
        }
        let out_size = (ctx.output[2].max(1), ctx.output[3].max(1));
        let (enabled, camera_motion, shutter_angle) = {
            let flags = self.debug_flags.read().expect("debug_flags poisoned");
            (flags.motion_blur, flags.camera_motion_blur, flags.shutter_angle)
        };
        let active = crate::camera::active(world);
        let fraction = active.map_or(0.0, |c| shutter_fraction(c, shutter_angle));
        if !enabled || fraction <= 0.0 {
            let extent = wgpu::Extent3d { width: out_size.0, height: out_size.1, depth_or_array_layers: 1 };
            encoder.copy_texture_to_texture(input_texture.as_image_copy(), output_texture.as_image_copy(), extent);
            return;
        }
        params.write(queue, bytemuck::cast_slice(&[fraction, f32::from(u8::from(camera_motion)), 0.0, 0.0]));

        let Some(pipelines) = &self.pipelines else { return };
        let (w, h) = ctx.surface_size;
        let key = (w, h, out_size.0, out_size.1, [input, depth, velocity].map(|v| std::ptr::from_ref(v) as usize));
        if self.targets.as_ref().is_none_or(|t| t.key != key) {
            let target = |label, width: u32, height: u32| {
                device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some(label),
                        size: wgpu::Extent3d { width: width.max(1), height: height.max(1), depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: VELOCITY_FORMAT,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    })
                    .create_view(&wgpu::TextureViewDescriptor::default())
            };
            let blur_velocity = target("motion_blur_velocity", w, h);
            let tiles = target("motion_blur_tiles", w.div_ceil(TILE), h.div_ceil(TILE));
            let neighbors = target("motion_blur_neighbors", w.div_ceil(TILE), h.div_ceil(TILE));
            let bind_group = |velocities: &wgpu::TextureView, tile: &wgpu::TextureView| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("motion_blur"),
                    layout: &pipelines.layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(input) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(velocity) },
                        wgpu::BindGroupEntry { binding: 3, resource: camera.binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&pipelines.sampler) },
                        wgpu::BindGroupEntry { binding: 5, resource: params.binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(velocities) },
                        wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(tile) },
                    ],
                })
            };
            let groups = [
                bind_group(&neighbors, &neighbors),
                bind_group(&blur_velocity, &neighbors),
                bind_group(&blur_velocity, &tiles),
                bind_group(&blur_velocity, &neighbors),
            ];
            self.targets = Some(Targets { key, blur_velocity, tiles, neighbors, groups });
        }
        let Some(t) = &self.targets else { return };
        draw(encoder, &t.blur_velocity, &pipelines.velocity, &t.groups[0]);
        draw(encoder, &t.tiles, &pipelines.tile_max, &t.groups[1]);
        draw(encoder, &t.neighbors, &pipelines.neighbor_max, &t.groups[2]);
        draw(encoder, output, &pipelines.gather, &t.groups[3]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::DEFAULT_FRAME_TIME;

    fn camera(shutter_speed: Option<f32>) -> Camera {
        Camera {
            up: ultraviolet::Vec3::unit_y(),
            eye: ultraviolet::DVec3::zero(),
            target: -ultraviolet::DVec3::unit_z(),
            fovy: 1.0,
            aspect: None,
            near: 0.1,
            far: 100.0,
            exposure: 1.0,
            auto_exposure: false,
            depth_of_field: None,
            shutter_speed,
            frame_time: DEFAULT_FRAME_TIME,
            active: false,
        }
    }

    #[test]
    fn shutter_fraction_follows_the_shutter() {
        assert_eq!(shutter_fraction(&camera(None), 180.0), 0.5);
        // 1/120 s at 60 fps is half a frame; 1/30 s can't stay open longer than the frame.
        assert!((shutter_fraction(&camera(Some(1.0 / 120.0)), 180.0) - 0.5).abs() < 1e-5);
        assert_eq!(shutter_fraction(&camera(Some(1.0 / 30.0)), 180.0), 1.0);
    }
}
