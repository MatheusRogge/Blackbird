//! Temporal anti-aliasing (`taa.wgsl`, embedded): blends the jittered frame (`particles`' output)
//! into a pass-owned history reprojected through the G-buffer's velocity (the sky through depth).
//! Its output and history are at the output resolution: below 100 % render scale it upscales too
//! (TAAU). Off with the `taa` debug flag, which also stops the camera's jitter: the frame is
//! copied through, or below 100 % only reconstructed at the output resolution.

use std::sync::{Arc, RwLock};

use engine_core::{entity::EntityKey, world::World};

use crate::{
    debug_flags::RenderDebugFlags,
    graph::{NodeId, RenderGraph},
    pass::{Pass, PassContext, PassDesc},
    resource::{ResourceDescriptor, ResourceId},
};

const SHADER: &str = include_str!("taa.wgsl");
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

struct Pipelines {
    /// Input and output at the same size.
    taa: wgpu::RenderPipeline,
    /// `UPSCALE`: the input is smaller (TAAU).
    taau: wgpu::RenderPipeline,
    /// `UPSCALE` without history, for TAA off below 100 % render scale.
    upscale: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

/// Last frame's output. Pass-owned, since graph screen textures may be aliased between frames.
struct History {
    size: (u32, u32),
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

pub struct TaaPass {
    node_id: Option<NodeId>,
    color_id: ResourceId,
    depth_id: ResourceId,
    velocity_id: ResourceId,
    camera_buffer_id: ResourceId,
    output_id: ResourceId,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,
    pipeline: Option<Pipelines>,
    history: Option<History>,
    /// The camera the history was rendered from: a cut to another drops it.
    camera: Option<EntityKey>,
    /// Keyed by the input view addresses (screen textures move on resize).
    bind_group: Option<([usize; 3], wgpu::BindGroup)>,
}

impl TaaPass {
    /// `color_id` must allow `COPY_SRC`. Returns the pass and its output.
    pub fn new(
        graph: &mut RenderGraph,
        color_id: ResourceId,
        depth_id: ResourceId,
        velocity_id: ResourceId,
        camera_buffer_id: ResourceId,
        debug_flags: Arc<RwLock<RenderDebugFlags>>,
    ) -> (Self, ResourceId) {
        let output_id = graph.alloc_resource_id(ResourceDescriptor::OutputTexture {
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
        });
        let pass = Self {
            node_id: None,
            color_id,
            depth_id,
            velocity_id,
            camera_buffer_id,
            output_id,
            debug_flags,
            pipeline: None,
            history: None,
            camera: None,
            bind_group: None,
        };
        (pass, output_id)
    }

    fn create_pipeline(device: &wgpu::Device) -> Pipelines {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("taa"),
            source: wgpu::ShaderSource::Wgsl(crate::shader::expand(SHADER).expect("taa imports").into()),
        });
        let texture = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { multisampled: false, view_dimension: wgpu::TextureViewDimension::D2, sample_type },
            count: None,
        };
        let float = wgpu::TextureSampleType::Float { filterable: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("taa"),
            entries: &[
                texture(0, float),
                texture(1, float),
                texture(2, wgpu::TextureSampleType::Depth),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                texture(5, wgpu::TextureSampleType::Float { filterable: false }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("taa"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |label, constants: &[(&str, f64)]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    targets: &[Some(FORMAT.into())],
                    compilation_options: wgpu::PipelineCompilationOptions { constants, ..Default::default() },
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("taa"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Pipelines {
            taa: pipeline("taa", &[]),
            taau: pipeline("taau", &[("UPSCALE", 1.0)]),
            upscale: pipeline("taa_upscale", &[("UPSCALE", 1.0), ("USE_HISTORY", 0.0)]),
            layout,
            sampler,
        }
    }
}

impl PassDesc for TaaPass {
    fn name(&self) -> &'static str {
        "taa"
    }

    fn reads(&self) -> Vec<ResourceId> {
        vec![self.color_id, self.depth_id, self.velocity_id, self.camera_buffer_id]
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![self.output_id]
    }
}

impl Pass for TaaPass {
    fn bind_node_id(&mut self, node_id: NodeId) {
        self.node_id = Some(node_id);
    }

    fn on_resize(&mut self, _width: u32, _height: u32) {
        self.history = None;
        self.bind_group = None;
    }

    fn execute(
        &mut self,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassContext<'_>,
        world: &World,
    ) {
        let (Some(&output_view), Some(&output), Some(&color_view), Some(&color), Some(&depth), Some(&velocity), Some(&camera)) = (
            ctx.views.get(&self.output_id),
            ctx.textures.get(&self.output_id),
            ctx.views.get(&self.color_id),
            ctx.textures.get(&self.color_id),
            ctx.views.get(&self.depth_id),
            ctx.views.get(&self.velocity_id),
            ctx.buffers.get(&self.camera_buffer_id),
        ) else {
            return;
        };
        if self.pipeline.is_none() {
            self.pipeline = Some(Self::create_pipeline(device));
        }
        let (width, height) = ctx.surface_size;
        let extent = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
        let out_size = (ctx.output[2].max(1), ctx.output[3].max(1));
        let out_extent = wgpu::Extent3d { width: out_size.0, height: out_size.1, depth_or_array_layers: 1 };
        let scaled = out_size != ctx.surface_size;
        let taa = self.debug_flags.read().expect("debug_flags RwLock poisoned").taa;
        if !taa && !scaled {
            encoder.copy_texture_to_texture(color.as_image_copy(), output.as_image_copy(), extent);
            self.history = None;
            return;
        }
        let active = crate::camera::active_key(world);
        if self.camera != active {
            self.camera = active;
            self.history = None;
        }
        // A new history starts as this frame, rather than fading in from black (when upscaling,
        // the neighbourhood clip pulls it in over the first frames).
        if self.history.as_ref().is_none_or(|h| h.size != out_size) {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("taa_history"),
                size: out_extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            if !scaled {
                encoder.copy_texture_to_texture(color.as_image_copy(), texture.as_image_copy(), extent);
            }
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.history = Some(History { size: out_size, texture, view });
            self.bind_group = None;
        }
        let (Some(pipelines), Some(history)) = (&self.pipeline, &self.history) else { return };
        let (layout, sampler) = (&pipelines.layout, &pipelines.sampler);
        let pipeline = match (taa, scaled) {
            (true, false) => &pipelines.taa,
            (true, true) => &pipelines.taau,
            (false, _) => &pipelines.upscale,
        };

        let key = [color_view, depth, velocity].map(|v| std::ptr::from_ref(v) as usize);
        if self.bind_group.as_ref().is_none_or(|(k, _)| *k != key) {
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("taa"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(color_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&history.view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(depth) },
                    wgpu::BindGroupEntry { binding: 3, resource: camera.binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(sampler) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(velocity) },
                ],
            });
            self.bind_group = Some((key, bind_group));
        }
        let Some((_, bind_group)) = &self.bind_group else { return };

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("taa"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })],
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        if taa {
            encoder.copy_texture_to_texture(output.as_image_copy(), history.texture.as_image_copy(), out_extent);
        }
    }
}
