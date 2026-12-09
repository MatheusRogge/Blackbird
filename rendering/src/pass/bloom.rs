//! Physically based bloom (`pbr/shaders/bloom.wgsl`): the anti-aliased HDR frame (`taa`'s output,
//! at the output resolution) downsampled into a pass-owned mip chain and upsampled back, then
//! mixed into the frame. Off with the `bloom` flag (a quality preset setting): the frame is
//! copied through.

use std::sync::{Arc, RwLock};

use engine_core::world::World;

use crate::{
    arena::BufferRange,
    debug_flags::RenderDebugFlags,
    graph::{NodeId, RenderGraph},
    pass::{Pass, PassContext, PassDesc},
    resource::{ResourceDescriptor, ResourceId},
    shader::ShaderAsset,
};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Levels of the chain, the first at half the output resolution; fewer when the output is small.
const MAX_LEVELS: u32 = 6;

struct Pipelines {
    downsample_first: wgpu::RenderPipeline,
    downsample: wgpu::RenderPipeline,
    upsample: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

/// The mip chain and the bind groups that read it, rebuilt with the output size or input view.
struct Chain {
    size: (u32, u32),
    input: usize,
    /// One view per level, rendered into and read one at a time.
    levels: Vec<wgpu::TextureView>,
    /// Level i's downsample source: the input for 0, else level i − 1.
    down: Vec<wgpu::BindGroup>,
    /// Level i + 1 upsampled into level i.
    up: Vec<wgpu::BindGroup>,
    composite: wgpu::BindGroup,
}

pub struct BloomPass {
    node_id: Option<NodeId>,
    input_id: ResourceId,
    output_id: ResourceId,
    params_id: ResourceId,
    shader: ShaderAsset,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,
    pipelines: Option<Pipelines>,
    chain: Option<Chain>,
}

impl BloomPass {
    /// `input_id` must be an `OutputTexture` allowing `COPY_SRC`. Returns the pass and its output.
    pub fn new(graph: &mut RenderGraph, input_id: ResourceId, shader: ShaderAsset, debug_flags: Arc<RwLock<RenderDebugFlags>>) -> (Self, ResourceId) {
        let output_id = graph.alloc_resource_id(ResourceDescriptor::OutputTexture {
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        });
        let params_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        (Self { node_id: None, input_id, output_id, params_id, shader, debug_flags, pipelines: None, chain: None }, output_id)
    }

    fn create_pipelines(&self, device: &wgpu::Device) -> Pipelines {
        let module = self.shader.compile(device).expect("bloom shader compile failed");
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                multisampled: false,
                view_dimension: wgpu::TextureViewDimension::D2,
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom"),
            entries: &[
                texture(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                texture(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bloom"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent::REPLACE,
        };
        let pipeline = |entry: &str, blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState { format: FORMAT, blend, write_mask: wgpu::ColorWrites::ALL })],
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
            downsample_first: pipeline("fs_downsample_first", None),
            downsample: pipeline("fs_downsample", None),
            upsample: pipeline("fs_upsample", Some(additive)),
            composite: pipeline("fs_composite", None),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("bloom"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            layout,
        }
    }

    fn create_chain(device: &wgpu::Device, pipelines: &Pipelines, input: &wgpu::TextureView, params: BufferRange<'_>, size: (u32, u32)) -> Chain {
        let (w, h) = ((size.0 / 2).max(1), (size.1 / 2).max(1));
        let level_count = MAX_LEVELS.min(w.min(h).ilog2().max(1));
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bloom_chain"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let levels: Vec<_> = (0..level_count)
            .map(|level| {
                texture.create_view(&wgpu::TextureViewDescriptor { base_mip_level: level, mip_level_count: Some(1), ..Default::default() })
            })
            .collect();
        let whole = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = |source: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bloom"),
                layout: &pipelines.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(source) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&pipelines.sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(input) },
                    wgpu::BindGroupEntry { binding: 3, resource: params.binding() },
                ],
            })
        };
        Chain {
            size,
            input: std::ptr::from_ref(input) as usize,
            down: (0..levels.len()).map(|i| bind_group(if i == 0 { input } else { &levels[i - 1] })).collect(),
            up: (1..levels.len()).map(|i| bind_group(&levels[i])).collect(),
            // The whole chain, so the shader knows how many levels were summed.
            composite: bind_group(&whole),
            levels,
        }
    }
}

fn draw(encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, load: wgpu::LoadOp<wgpu::Color>, pipeline: &wgpu::RenderPipeline, bind_group: &wgpu::BindGroup) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("bloom"),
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

impl PassDesc for BloomPass {
    fn name(&self) -> &'static str {
        "bloom"
    }

    fn reads(&self) -> Vec<ResourceId> {
        vec![self.input_id]
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![self.output_id, self.params_id]
    }
}

impl Pass for BloomPass {
    fn bind_node_id(&mut self, node_id: NodeId) {
        self.node_id = Some(node_id);
    }

    fn execute(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassContext<'_>,
        _world: &World,
    ) {
        let (Some(&input), Some(&input_texture), Some(&output), Some(&output_texture), Some(&params)) = (
            ctx.views.get(&self.input_id),
            ctx.textures.get(&self.input_id),
            ctx.views.get(&self.output_id),
            ctx.textures.get(&self.output_id),
            ctx.buffers.get(&self.params_id),
        ) else {
            return;
        };
        if self.pipelines.is_none() {
            self.pipelines = Some(self.create_pipelines(device));
        }
        let size = (ctx.output[2].max(1), ctx.output[3].max(1));
        let (bloom, intensity) = {
            let flags = self.debug_flags.read().expect("debug_flags poisoned");
            (flags.bloom, flags.bloom_intensity)
        };
        params.write(queue, bytemuck::cast_slice(&[intensity, 0.0, 0.0, 0.0]));
        if !bloom {
            let extent = wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 };
            encoder.copy_texture_to_texture(input_texture.as_image_copy(), output_texture.as_image_copy(), extent);
            return;
        }
        let Some(pipelines) = &self.pipelines else { return };
        if self.chain.as_ref().is_none_or(|c| c.size != size || c.input != std::ptr::from_ref(input) as usize) {
            self.chain = Some(Self::create_chain(device, pipelines, input, params, size));
        }
        let Some(chain) = &self.chain else { return };

        for (i, level) in chain.levels.iter().enumerate() {
            let pipeline = if i == 0 { &pipelines.downsample_first } else { &pipelines.downsample };
            draw(encoder, level, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), pipeline, &chain.down[i]);
        }
        for i in (0..chain.up.len()).rev() {
            draw(encoder, &chain.levels[i], wgpu::LoadOp::Load, &pipelines.upsample, &chain.up[i]);
        }
        draw(encoder, output, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), &pipelines.composite, &chain.composite);
    }
}
