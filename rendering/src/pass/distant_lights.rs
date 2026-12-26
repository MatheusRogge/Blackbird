//! Far point, spot and area lights as small additive discs over the HDR scene (`distant_lights.wgsl`,
//! embedded), each carrying the light's illuminance at the eye. Copies its input into its own
//! target first. Skipped in G-buffer debug views.

use std::sync::{Arc, RwLock};

use engine_core::world::World;
use ultraviolet::Vec3;

use crate::{
    debug_flags::{GBufferView, RenderDebugFlags},
    graph::{NodeId, RenderGraph},
    light::{AreaLight, PointLight, SpotLight},
    pass::{Pass, PassContext, PassDesc, exposure::{SharedExposure, camera_exposure}},
    resource::{ResourceDescriptor, ResourceId},
};

const SHADER: &str = include_str!("distant_lights.wgsl");
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Metres from the camera where discs start to fade in, and where they are at full strength.
const NEAR: f32 = 150.0;
const FULL: f32 = 300.0;

/// Disc radius in pixels.
const RADIUS_PX: f32 = 1.5;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Sprite {
    position: [f32; 3],
    radiance: [f32; 3],
}

/// The share of a spot's intensity seen along `to_eye` (unit).
fn spot_factor(l: &SpotLight, to_eye: Vec3) -> f32 {
    let (inner, outer) = (l.inner_angle.cos(), l.outer_angle.cos());
    let t = ((l.direction.normalized().dot(to_eye) - outer) / (inner - outer).max(1e-4)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Each far light's position and colour × intensity (cd) toward `eye`, faded in from `NEAR`.
fn sprites(world: &World, eye: Vec3) -> Vec<(Vec3, Vec3)> {
    let fade = |p: Vec3| {
        let t = (((p - eye).mag() - NEAR) / (FULL - NEAR)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let to_eye = |p: Vec3| (eye - p).normalized();
    let points = world.get_entities::<PointLight>().into_iter().map(|l| (l.position, l.color * l.intensity));
    let spots = world.get_entities::<SpotLight>().into_iter().map(|l| (l.position, l.color * l.intensity * spot_factor(l, to_eye(l.position))));
    let areas = world.get_entities::<AreaLight>().into_iter().map(|l| {
        let normal = l.right.cross(l.up).normalized();
        let facing = normal.dot(to_eye(l.position));
        let facing = if l.two_sided { facing.abs() } else { facing.max(0.0) };
        (l.position, l.color * l.intensity * 4.0 * l.right.mag() * l.up.mag() * facing)
    });
    points.chain(spots).chain(areas).map(|(p, c)| (p, c * fade(p))).filter(|(_, c)| c.component_max() > 0.0).collect()
}

struct Pipeline {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
}

pub struct DistantLightsPass {
    node_id: Option<NodeId>,
    scene_id: ResourceId,
    depth_id: ResourceId,
    camera_buffer_id: ResourceId,
    output_id: ResourceId,
    exposure: SharedExposure,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,
    pipeline: Option<Pipeline>,
    instances: Option<wgpu::Buffer>,
}

impl DistantLightsPass {
    /// `scene_id` must allow `COPY_SRC`. Returns the pass and its output.
    pub fn new(
        graph: &mut RenderGraph,
        scene_id: ResourceId,
        depth_id: ResourceId,
        camera_buffer_id: ResourceId,
        exposure: SharedExposure,
        debug_flags: Arc<RwLock<RenderDebugFlags>>,
    ) -> (Self, ResourceId) {
        let output_id = graph.alloc_resource_id(ResourceDescriptor::ScreenTexture {
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
        });
        let pass = Self {
            node_id: None,
            scene_id,
            depth_id,
            camera_buffer_id,
            output_id,
            exposure,
            debug_flags,
            pipeline: None,
            instances: None,
        };
        (pass, output_id)
    }

    fn create_pipeline(device: &wgpu::Device) -> Pipeline {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("distant_lights"),
            source: wgpu::ShaderSource::Wgsl(crate::shader::expand(SHADER).expect("distant_lights imports").into()),
        });
        let uniform = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("distant_lights"), entries: &[uniform(0), uniform(1)] });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("distant_lights"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let additive = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("distant_lights"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<Sprite>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: FORMAT,
                    blend: Some(wgpu::BlendState { color: additive, alpha: additive }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("distant_lights params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Pipeline { pipeline, layout, params }
    }
}

impl PassDesc for DistantLightsPass {
    fn name(&self) -> &'static str {
        "distant_lights"
    }

    fn reads(&self) -> Vec<ResourceId> {
        vec![self.scene_id, self.depth_id, self.camera_buffer_id]
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![self.output_id]
    }
}

impl Pass for DistantLightsPass {
    fn bind_node_id(&mut self, node_id: NodeId) {
        self.node_id = Some(node_id);
    }

    fn execute(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, ctx: &PassContext<'_>, world: &World) {
        let (Some(&scene), Some(&output), Some(&output_view), Some(&depth), Some(&camera_buffer)) = (
            ctx.textures.get(&self.scene_id),
            ctx.textures.get(&self.output_id),
            ctx.views.get(&self.output_id),
            ctx.views.get(&self.depth_id),
            ctx.buffers.get(&self.camera_buffer_id),
        ) else {
            return;
        };
        let (w, h) = ctx.surface_size;
        encoder.copy_texture_to_texture(scene.as_image_copy(), output.as_image_copy(), wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
        let Some(camera) = crate::camera::active(world) else { return };
        if self.debug_flags.read().expect("debug_flags poisoned").view != GBufferView::Lit {
            return;
        }
        let eye = crate::origin::vec3(camera.eye);
        let lights = sprites(world, eye);
        if lights.is_empty() {
            return;
        }

        let pixel_angle = 2.0 * (camera.fovy * 0.5).tan() / h as f32;
        let normalization = 3.0 / (std::f32::consts::PI * RADIUS_PX * RADIUS_PX * pixel_angle * pixel_angle);
        let scale = camera_exposure(world, camera, &self.exposure) * normalization;
        let instances: Vec<Sprite> = lights
            .iter()
            .map(|&(position, intensity)| {
                let d2 = (position - eye).mag_sq().max(1.0);
                let p = ctx.origin.point(crate::origin::dvec3(position));
                Sprite { position: [p.x, p.y, p.z], radiance: (intensity * (scale / d2)).into() }
            })
            .collect();

        let pipeline = self.pipeline.get_or_insert_with(|| Self::create_pipeline(device));
        let bytes = bytemuck::cast_slice(&instances);
        if self.instances.as_ref().is_none_or(|b| b.size() < bytes.len() as u64) {
            self.instances = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("distant_lights instances"),
                size: (bytes.len() as u64).next_power_of_two(),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let buffer = self.instances.as_ref().expect("instance buffer just made");
        queue.write_buffer(buffer, 0, bytes);
        let radius = [2.0 * RADIUS_PX / w as f32, 2.0 * RADIUS_PX / h as f32, 0.0, 0.0];
        queue.write_buffer(&pipeline.params, 0, bytemuck::cast_slice(&radius));
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("distant_lights"),
            layout: &pipeline.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: camera_buffer.binding() },
                wgpu::BindGroupEntry { binding: 1, resource: pipeline.params.as_entire_binding() },
            ],
        });

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("distant_lights"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth, depth_ops: None, stencil_ops: None }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.set_vertex_buffer(0, buffer.slice(..bytes.len() as u64));
        pass.draw(0..6, 0..instances.len() as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn far_lights_fade_in_and_follow_their_cone_and_face() {
        let mut world = World::default();
        let eye = Vec3::zero();
        world.add_entity(PointLight { position: Vec3::new(100.0, 0.0, 0.0), color: Vec3::one(), intensity: 10.0, radius: 5.0, source_radius: 0.0 });
        world.add_entity(PointLight { position: Vec3::new(2000.0, 0.0, 0.0), color: Vec3::one(), intensity: 10.0, radius: 5.0, source_radius: 0.0 });
        let spot = |direction| SpotLight {
            position: Vec3::new(0.0, 0.0, 500.0),
            direction,
            inner_angle: 0.3,
            outer_angle: 0.5,
            color: Vec3::one(),
            intensity: 20.0,
            radius: 5.0,
            source_radius: 0.0,
        };
        world.add_entity(spot(-Vec3::unit_z()));
        world.add_entity(spot(Vec3::unit_z()));
        let lit = sprites(&world, eye);
        assert_eq!(lit.len(), 2, "the near light and the spot facing away draw nothing: {lit:?}");
        assert_eq!(lit[0], (Vec3::new(2000.0, 0.0, 0.0), Vec3::broadcast(10.0)));
        assert_eq!(lit[1], (Vec3::new(0.0, 0.0, 500.0), Vec3::broadcast(20.0)));
    }
}
