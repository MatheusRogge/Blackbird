//! Spot lights' shafts through the height fog past the froxel volume (`fog_volume`), which ends at
//! `FOG_VOLUME_DISTANCE`, and narrow ones' (`BEAM_COS`) from the lamp on: per pixel, `fs_far_beams` (`lighting.wgsl`, with `lighting`'s groups 1–4)
//! cuts the view ray with each spot's cone and integrates the light scattered there, with the
//! light's shadows. `composite` adds the result. Only cleared without fog, steps or such a spot.

use std::sync::{Arc, RwLock};

use engine_core::world::World;
use ultraviolet::Vec3;

use crate::{
    debug_flags::RenderDebugFlags,
    graph::{NodeId, RenderGraph},
    light::SpotLight,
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
/// Mirrors `wgsl/sky.wgsl`.
const FOG_VOLUME_DISTANCE: f32 = 128.0;

/// cos 10°. Mirrors `lighting.wgsl`.
const BEAM_COS: f32 = 0.98481;

/// Whether `light` is a narrow beam or lights air farther from `eye` than the froxel volume goes.
fn draws(eye: Vec3, light: &SpotLight) -> bool {
    light.intensity > 0.0
        && (light.outer_angle.cos() > BEAM_COS || (light.position - eye).mag() + light.radius > FOG_VOLUME_DISTANCE)
}

pub struct FarBeamsPass {
    node_id: Option<NodeId>,
    shader: ShaderAsset,
    bindings: LightingBindings,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,
    debug_flags_id: ResourceId,
    depth_id: ResourceId,
    output_id: ResourceId,
    pipeline: Option<(wgpu::RenderPipeline, wgpu::BindGroupLayout)>,
    depth_group: Option<wgpu::BindGroup>,
}

impl FarBeamsPass {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        graph: &mut RenderGraph,
        depth_id: ResourceId,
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
        let output_id = graph.alloc_resource_id(ResourceDescriptor::ScreenTexture {
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        });
        let pass = Self {
            node_id: None,
            shader: lighting_shader,
            bindings: LightingBindings::new(cluster, light_buffers, shadow, probe_atlas, camera_buffer_id, lighting.debug_flags_id, reflection),
            debug_flags,
            debug_flags_id: lighting.debug_flags_id,
            depth_id,
            output_id,
            pipeline: None,
            depth_group: None,
        };
        (pass, output_id)
    }

    fn create_pipeline(&mut self, device: &wgpu::Device) -> (wgpu::RenderPipeline, wgpu::BindGroupLayout) {
        let module = self.shader.compile(device).expect("lighting shader compile failed");
        let depth_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("far_beams_depth"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    multisampled: false,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    sample_type: wgpu::TextureSampleType::Depth,
                },
                count: None,
            }],
        });
        let [cluster, shadow, probe, debug_flags] = self.bindings.layouts(device);
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("far_beams"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("far_beams"),
                bind_group_layouts: &[Some(&depth_layout), Some(cluster), Some(shadow), Some(probe), Some(debug_flags)],
                immediate_size: 0,
            })),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_far_beams"),
                targets: &[Some(FORMAT.into())],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        (pipeline, depth_layout)
    }
}

impl PassDesc for FarBeamsPass {
    fn name(&self) -> &'static str {
        "far_beams"
    }

    fn reads(&self) -> Vec<ResourceId> {
        let mut reads = self.bindings.reads();
        reads.extend([self.debug_flags_id, self.depth_id]);
        reads
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![self.output_id]
    }
}

impl Pass for FarBeamsPass {
    fn bind_node_id(&mut self, node_id: NodeId) {
        self.node_id = Some(node_id);
    }

    fn on_resize(&mut self, _width: u32, _height: u32) {
        self.depth_group = None;
    }

    fn execute(
        &mut self,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassContext<'_>,
        world: &World,
    ) {
        let (Some(&output), Some(&depth)) = (ctx.views.get(&self.output_id), ctx.views.get(&self.depth_id)) else { return };
        if self.pipeline.is_none() {
            self.pipeline = Some(self.create_pipeline(device));
        }
        let enabled = {
            let flags = self.debug_flags.read().expect("debug_flags poisoned");
            flags.fog && flags.direct && flags.far_fog_steps > 0
        } && crate::environment::fog(world).is_some_and(|f| f.density > 0.0)
            && crate::camera::active(world).is_some_and(|camera| {
                let eye = crate::origin::vec3(camera.eye);
                world.get_entities::<SpotLight>().into_iter().any(|l| draws(eye, l))
            });
        let lighting_bgs = if enabled { self.bindings.bind_groups(device, ctx) } else { None };

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("far_beams"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })],
            ..Default::default()
        });
        let (Some(lighting_bgs), Some((pipeline, depth_layout))) = (lighting_bgs, &self.pipeline) else { return };
        let depth_group = self.depth_group.get_or_insert_with(|| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("far_beams_depth"),
                layout: depth_layout,
                entries: &[wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(depth) }],
            })
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &*depth_group, &[]);
        for (i, bind_group) in lighting_bgs.iter().enumerate() {
            pass.set_bind_group(i as u32 + 1, *bind_group, &[]);
        }
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_narrow_spots_and_those_reaching_past_the_volume_draw() {
        let spot = |z: f32, radius: f32, intensity: f32, outer_angle: f32| SpotLight {
            position: Vec3::new(0.0, 0.0, z),
            direction: Vec3::unit_x(),
            color: Vec3::one(),
            intensity,
            radius,
            source_radius: 0.0,
            inner_angle: 0.1,
            outer_angle,
        };
        let draws = |light| draws(Vec3::zero(), &light);
        assert!(!draws(spot(-20.0, 90.0, 1.0, 0.2)), "ends at 110 m");
        assert!(draws(spot(-20.0, 90.0, 1.0, 0.1)), "narrow");
        assert!(draws(spot(-180.0, 10.0, 1.0, 0.2)) && draws(spot(-20.0, 400.0, 1.0, 0.2)));
        assert!(!draws(spot(-180.0, 10.0, 0.0, 0.1)), "off");
    }
}
