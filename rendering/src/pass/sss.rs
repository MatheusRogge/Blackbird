//! Screen-space subsurface scattering (`pbr/shaders/sss.wgsl`): blurs the diffuse light `lighting`
//! renders for subsurface pixels (`MaterialFactors::subsurface_radius`) along x, then y, and adds
//! blurred − sharp onto `lit` in place. With the `subsurface` flag off (a quality preset toggle), or
//! no mesh that scatters, it does nothing.

use std::sync::{Arc, RwLock};

use engine_core::world::World;

use crate::{
    debug_flags::RenderDebugFlags,
    graph::{NodeId, RenderGraph},
    mesh::Mesh,
    pass::{Pass, PassContext, PassDesc, gbuffer::GBufferOutputs, lighting::LightingOutputs},
    resource::{ResourceDescriptor, ResourceId},
    shader::ShaderAsset,
};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The widest scatter radius (m) the G-buffer stores. Mirrors `MAX_SUBSURFACE_RADIUS` in
/// `wgsl/gbuffer.wgsl`.
pub const MAX_RADIUS: f32 = 0.05;

struct Pipelines {
    horizontal: wgpu::RenderPipeline,
    vertical: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
}

/// The horizontal pass's target and both passes' bind groups (the second binds it), rebuilt with
/// the size or any input view.
struct Targets {
    key: (u32, u32, [usize; 4]),
    blur: wgpu::TextureView,
    groups: [wgpu::BindGroup; 2],
}

pub struct SssPass {
    node_id: Option<NodeId>,
    lit_id: ResourceId,
    diffuse_id: ResourceId,
    depth_id: ResourceId,
    material_id: ResourceId,
    params_id: ResourceId,
    camera_buffer_id: ResourceId,
    pub uniform_id: ResourceId,
    shader: ShaderAsset,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,
    pipelines: Option<Pipelines>,
    targets: Option<Targets>,
}

impl SssPass {
    /// Writes into `lighting.lit_id`, which readers then get after this pass. A later pass that writes
    /// into it too must read `uniform_id`, to come after this one.
    pub fn new(
        graph: &mut RenderGraph,
        lighting: &LightingOutputs,
        gbuffer: &GBufferOutputs,
        camera_buffer_id: ResourceId,
        shader: ShaderAsset,
        debug_flags: Arc<RwLock<RenderDebugFlags>>,
    ) -> Self {
        let uniform_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        Self {
            node_id: None,
            lit_id: lighting.lit_id,
            diffuse_id: lighting.diffuse_id,
            depth_id: gbuffer.depth_id,
            material_id: gbuffer.material_id,
            params_id: gbuffer.params_id,
            camera_buffer_id,
            uniform_id,
            shader,
            debug_flags,
            pipelines: None,
            targets: None,
        }
    }

    fn create_pipelines(&self, device: &wgpu::Device) -> Pipelines {
        let module = self.shader.compile(device).expect("sss shader compile failed");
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
        let float = wgpu::TextureSampleType::Float { filterable: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sss"),
            entries: &[
                texture(1, float),
                texture(2, wgpu::TextureSampleType::Depth),
                texture(3, float),
                texture(4, float),
                uniform(5),
                uniform(6),
                texture(7, float),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sss"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str, blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState { format: FORMAT, blend, write_mask: wgpu::ColorWrites::COLOR })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let add = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
        Pipelines {
            horizontal: pipeline("fs_horizontal", None),
            vertical: pipeline("fs_vertical", Some(wgpu::BlendState { color: add, alpha: add })),
            layout,
        }
    }
}

/// Render pixels per metre at 1 m: how a scatter radius projects at a pixel's depth (over it).
fn pixels_per_metre(fovy: f32, height: u32) -> f32 {
    0.5 * height as f32 / (fovy * 0.5).tan()
}

/// Whether any mesh scatters light under its surface (`lighting` and `sss` skip their work if not).
pub fn scatters(world: &World) -> bool {
    world.get_entities::<Mesh>().iter().any(|m| m.material.subsurface_radius > 0.0)
}

fn draw(encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, load: wgpu::LoadOp<wgpu::Color>, pipeline: &wgpu::RenderPipeline, bind_group: &wgpu::BindGroup) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("sss"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
        })],
        ..Default::default()
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

impl PassDesc for SssPass {
    fn name(&self) -> &'static str {
        "sss"
    }

    // `lit` is only written: listed as read too it would be its own writer, a cycle. Reading the
    // diffuse target orders this pass after `lighting`.
    fn reads(&self) -> Vec<ResourceId> {
        vec![self.diffuse_id, self.depth_id, self.material_id, self.params_id, self.camera_buffer_id]
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![self.lit_id, self.uniform_id]
    }
}

impl Pass for SssPass {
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
        let (Some(lit), Some(diffuse), Some(depth), Some(material), Some(params), Some(&camera), Some(&uniform)) = (
            view(&self.lit_id),
            view(&self.diffuse_id),
            view(&self.depth_id),
            view(&self.material_id),
            view(&self.params_id),
            ctx.buffers.get(&self.camera_buffer_id),
            ctx.buffers.get(&self.uniform_id),
        ) else {
            return;
        };
        if self.pipelines.is_none() {
            self.pipelines = Some(self.create_pipelines(device));
        }
        let (w, h) = ctx.surface_size;
        let enabled = self.debug_flags.read().expect("debug_flags poisoned").subsurface;
        let (true, true, Some(camera_fovy)) = (enabled, scatters(world), crate::camera::active(world).map(|c| c.fovy)) else {
            return;
        };
        uniform.write(queue, bytemuck::cast_slice(&[pixels_per_metre(camera_fovy, h), 0.0, 0.0, 0.0]));

        let Some(pipelines) = &self.pipelines else { return };
        let key = (w, h, [diffuse, depth, material, params].map(|v| std::ptr::from_ref(v) as usize));
        if self.targets.as_ref().is_none_or(|t| t.key != key) {
            let blur = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("sss_blur"),
                    size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default());
            let bind_group = |second: &wgpu::TextureView| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sss"),
                    layout: &pipelines.layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(diffuse) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(depth) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(material) },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(params) },
                        wgpu::BindGroupEntry { binding: 5, resource: camera.binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: uniform.binding() },
                        wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(second) },
                    ],
                })
            };
            // The horizontal pass renders into `blur`, so it binds the diffuse target in its slot.
            let groups = [bind_group(diffuse), bind_group(&blur)];
            self.targets = Some(Targets { key, blur, groups });
        }
        let Some(t) = &self.targets else { return };
        draw(encoder, &t.blur, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), &pipelines.horizontal, &t.groups[0]);
        draw(encoder, lit, wgpu::LoadOp::Load, &pipelines.vertical, &t.groups[1]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_radius_projects_by_depth_and_field_of_view() {
        // 90° vertical field of view, 1080 rows: 1 m at 1 m spans half the screen.
        assert!((pixels_per_metre(std::f32::consts::FRAC_PI_2, 1080) - 540.0).abs() < 1e-3);
    }
}
