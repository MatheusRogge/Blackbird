//! Depth of field (`pbr/shaders/dof.wgsl`) for a camera with `Camera::depth_of_field`: the
//! anti-aliased HDR frame (`taa`'s output, at the output resolution) blurred by each pixel's circle
//! of confusion from the thin-lens formula (sharp within the in-focus range, near and far blur
//! scaled apart, capped), at half resolution, and blended back by it. The focus distance lives in a
//! pass-owned buffer: the camera's, written each frame, or with autofocus moved there by `cs_focus`
//! on the GPU. Copied through for cameras without depth of field.

use engine_core::world::World;

use crate::{
    camera::Camera,
    graph::{NodeId, RenderGraph},
    pass::{Pass, PassContext, PassDesc},
    resource::{ResourceDescriptor, ResourceId},
    shader::ShaderAsset,
};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// `max_blur` is in pixels of an image this tall.
const REFERENCE_HEIGHT: f32 = 1080.0;

struct Pipelines {
    autofocus: wgpu::ComputePipeline,
    autofocus_layout: wgpu::BindGroupLayout,
    /// The focus distance (m), one f32.
    focus: wgpu::Buffer,
    downsample: wgpu::RenderPipeline,
    blur: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

/// The half-resolution targets and the bind groups that read them, rebuilt with the output size or
/// any input view.
struct Targets {
    key: (u32, u32, [usize; 2]),
    autofocus: wgpu::BindGroup,
    half: wgpu::TextureView,
    blur: wgpu::TextureView,
    /// Each stage binds the targets it doesn't render into.
    downsample: wgpu::BindGroup,
    blur_group: wgpu::BindGroup,
    composite: wgpu::BindGroup,
}

pub struct DofPass {
    node_id: Option<NodeId>,
    input_id: ResourceId,
    depth_id: ResourceId,
    camera_buffer_id: ResourceId,
    lens_id: ResourceId,
    output_id: ResourceId,
    shader: ShaderAsset,
    pipelines: Option<Pipelines>,
    targets: Option<Targets>,
}

impl DofPass {
    /// `input_id` must be an `OutputTexture` allowing `COPY_SRC`. Returns the pass and its output.
    pub fn new(graph: &mut RenderGraph, input_id: ResourceId, depth_id: ResourceId, camera_buffer_id: ResourceId, shader: ShaderAsset) -> (Self, ResourceId) {
        let output_id = graph.alloc_resource_id(ResourceDescriptor::OutputTexture {
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        });
        let lens_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let pass = Self { node_id: None, input_id, depth_id, camera_buffer_id, lens_id, output_id, shader, pipelines: None, targets: None };
        (pass, output_id)
    }

    fn create_pipelines(&self, device: &wgpu::Device) -> Pipelines {
        let module = self.shader.compile(device).expect("dof shader compile failed");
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
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let float = wgpu::TextureSampleType::Float { filterable: true };
        let autofocus_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dof_autofocus"),
            entries: &[
                wgpu::BindGroupLayoutEntry { visibility: wgpu::ShaderStages::COMPUTE, ..texture(0, wgpu::TextureSampleType::Depth) },
                wgpu::BindGroupLayoutEntry { visibility: wgpu::ShaderStages::COMPUTE, ..uniform(1) },
                storage(2, false),
            ],
        });
        // `cs_focus` declares its resources in group 1; group 0 is the fragment stages'.
        let empty = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("dof_empty"), entries: &[] });
        let autofocus = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("dof_autofocus"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("dof_autofocus"),
                bind_group_layouts: &[Some(&empty), Some(&autofocus_layout)],
                immediate_size: 0,
            })),
            module: &module,
            entry_point: Some("cs_focus"),
            compilation_options: Default::default(),
            cache: None,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dof"),
            entries: &[
                texture(0, float),
                texture(1, wgpu::TextureSampleType::Depth),
                uniform(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                uniform(4),
                texture(5, float),
                texture(6, float),
                storage(7, true),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dof"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    targets: &[Some(FORMAT.into())],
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
            autofocus,
            autofocus_layout,
            focus: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dof_focus"),
                size: 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            downsample: pipeline("fs_downsample"),
            blur: pipeline("fs_blur"),
            composite: pipeline("fs_composite"),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("dof"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            layout,
        }
    }
}

fn draw(encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, pipeline: &wgpu::RenderPipeline, bind_group: &wgpu::BindGroup) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("dof"),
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

impl PassDesc for DofPass {
    fn name(&self) -> &'static str {
        "dof"
    }

    fn reads(&self) -> Vec<ResourceId> {
        vec![self.input_id, self.depth_id, self.camera_buffer_id]
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![self.output_id, self.lens_id]
    }
}

impl Pass for DofPass {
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
        let (Some(&input), Some(&input_texture), Some(&depth), Some(&output), Some(&output_texture), Some(&camera), Some(&lens)) = (
            ctx.views.get(&self.input_id),
            ctx.textures.get(&self.input_id),
            ctx.views.get(&self.depth_id),
            ctx.views.get(&self.output_id),
            ctx.textures.get(&self.output_id),
            ctx.buffers.get(&self.camera_buffer_id),
            ctx.buffers.get(&self.lens_id),
        ) else {
            return;
        };
        if self.pipelines.is_none() {
            self.pipelines = Some(self.create_pipelines(device));
        }
        let size = (ctx.output[2].max(1), ctx.output[3].max(1));
        let cameras = world.get_entities::<Camera>();
        let Some((dof, fovy)) = cameras.first().and_then(|c| c.depth_of_field.map(|d| (d, c.fovy))) else {
            let extent = wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 };
            encoder.copy_texture_to_texture(input_texture.as_image_copy(), output_texture.as_image_copy(), extent);
            return;
        };
        let height = size.1 as f32;
        let (focal_length, aperture_px) = dof.lens(fovy, height);
        let max_blur = dof.max_blur * height / REFERENCE_HEIGHT;
        lens.write(queue, bytemuck::cast_slice(&[aperture_px, focal_length, dof.focus_range, max_blur, dof.near_blur, dof.far_blur, 0.0, 0.0]));

        let Some(pipelines) = &self.pipelines else { return };
        if !dof.autofocus {
            queue.write_buffer(&pipelines.focus, 0, bytemuck::bytes_of(&dof.focus_distance));
        }
        let key = (size.0, size.1, [std::ptr::from_ref(input) as usize, std::ptr::from_ref(depth) as usize]);
        if self.targets.as_ref().is_none_or(|t| t.key != key) {
            let target = |label| {
                device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some(label),
                        size: wgpu::Extent3d { width: size.0.div_ceil(2), height: size.1.div_ceil(2), depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: FORMAT,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    })
                    .create_view(&wgpu::TextureViewDescriptor::default())
            };
            let (half, blur) = (target("dof_half"), target("dof_blur"));
            let bind_group = |a: &wgpu::TextureView, b: &wgpu::TextureView| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("dof"),
                    layout: &pipelines.layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(input) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                        wgpu::BindGroupEntry { binding: 2, resource: camera.binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&pipelines.sampler) },
                        wgpu::BindGroupEntry { binding: 4, resource: lens.binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(a) },
                        wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(b) },
                        wgpu::BindGroupEntry { binding: 7, resource: pipelines.focus.as_entire_binding() },
                    ],
                })
            };
            let autofocus = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("dof_autofocus"),
                layout: &pipelines.autofocus_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(depth) },
                    wgpu::BindGroupEntry { binding: 1, resource: camera.binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: pipelines.focus.as_entire_binding() },
                ],
            });
            self.targets = Some(Targets {
                key,
                autofocus,
                downsample: bind_group(&blur, &blur),
                blur_group: bind_group(&half, &half),
                composite: bind_group(&half, &blur),
                half,
                blur,
            });
        }
        let Some(t) = &self.targets else { return };
        if dof.autofocus {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("dof_autofocus"), timestamp_writes: None });
            pass.set_pipeline(&pipelines.autofocus);
            pass.set_bind_group(1, &t.autofocus, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        draw(encoder, &t.half, &pipelines.downsample, &t.downsample);
        draw(encoder, &t.blur, &pipelines.blur, &t.blur_group);
        draw(encoder, output, &pipelines.composite, &t.composite);
    }
}

#[cfg(test)]
mod tests {
    use crate::camera::DepthOfField;

    #[test]
    fn lens_follows_the_thin_lens() {
        // A 50 mm lens (vertical fov 2·atan(12/50)) at f/2, 1000 px tall: aperture 25 mm, so focused
        // at 2 m the CoC at infinity is 25 × 50 / 1950 mm on a 24 mm sensor ≈ 26.7 px.
        let fovy = 2.0 * (0.012f32 / 0.05).atan();
        let (focal_length, aperture_px) = DepthOfField::new(2.0, 2.0).lens(fovy, 1000.0);
        assert!((focal_length - 0.05).abs() < 1e-4, "{focal_length}");
        assert!((aperture_px / (2.0 - focal_length) - 26.7).abs() < 0.2, "{aperture_px}");
        // Stopping down shrinks it in proportion.
        let (_, f8) = DepthOfField::new(8.0, 2.0).lens(fovy, 1000.0);
        assert!((f8 - aperture_px / 4.0).abs() < 1e-3);
    }
}
