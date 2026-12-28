use std::sync::{Arc, RwLock};

use engine_core::world::World;

use crate::{
    debug_flags::RenderDebugFlags,
    graph::{NodeId, RenderGraph},
    mesh::{Mesh, Vertex},
    arena::{GeometryArena, GrowableBuffer, InstanceList},
    pass::material::{BindlessTextures, MATERIAL_RECORD},
    pass::occlusion::OcclusionCuller,
    pass::shadow::ShadowOutputs,
    pass::{Pass, PassContext, PassDesc},
    resource::{BindingResource, ResourceDescriptor, ResourceId},
    shader::ShaderAsset,
};

pub const VELOCITY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;

#[derive(Clone, Copy)]
pub struct GBufferOutputs {
    pub albedo_id: ResourceId,
    pub normal_id: ResourceId,
    pub material_id: ResourceId,
    /// Rgba16Float, linear emitted radiance (texture × factor × strength), not yet exposed.
    pub emissive_id: ResourceId,
    /// Rgba8Unorm, the second material channel: the shading model's parameters (the material
    /// target's alpha holds the model, `wgsl/gbuffer.wgsl`), zero for the standard model.
    pub params_id: ResourceId,
    /// Rg16Float, the UV offset from each pixel to where its surface was last frame (camera and
    /// object motion, skinned poses included); 0 where nothing is drawn.
    pub velocity_id: ResourceId,
    pub depth_id: ResourceId,
}

pub struct GBufferPass {
    node_id: Option<NodeId>,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,

    shader: ShaderAsset,
    pipeline: Option<wgpu::RenderPipeline>,
    /// Same as `pipeline` without back-face culling, for `Mesh::double_sided`.
    double_sided_pipeline: Option<wgpu::RenderPipeline>,
    /// `fs_terrain`, for `Mesh::terrain` tiles.
    terrain_pipeline: Option<wgpu::RenderPipeline>,
    /// `fs_relief`, for `Mesh::displacement_texture`: culled, then double-sided.
    relief_pipelines: Option<[wgpu::RenderPipeline; 2]>,
    camera_bind_group_layout: Option<wgpu::BindGroupLayout>,
    instance_layout: Option<wgpu::BindGroupLayout>,
    culler: Option<OcclusionCuller>,
    materials: Option<BindlessTextures>,
    /// Per instance slot, its texture slots in `materials` (`BindlessTextures::slots`).
    material_slots: GrowableBuffer,
    camera_bind_group: Option<wgpu::BindGroup>,

    camera_buffer_id: ResourceId,
    rain_cover_id: ResourceId,
    rain_view_id: ResourceId,
    albedo_id: ResourceId,
    normal_id: ResourceId,
    material_id: ResourceId,
    emissive_id: ResourceId,
    params_id: ResourceId,
    velocity_id: ResourceId,
    depth_id: ResourceId,
}

impl GBufferPass {
    pub fn new(
        graph: &mut RenderGraph,
        _camera_node_id: NodeId,
        camera_buffer_id: ResourceId,
        shadow: &ShadowOutputs,
        _surface_config: &wgpu::SurfaceConfiguration,
        shader: ShaderAsset,
        debug_flags: Arc<RwLock<RenderDebugFlags>>,
    ) -> (Self, GBufferOutputs) {
        let albedo_id = graph.alloc_resource_id(ResourceDescriptor::ScreenTexture {
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        });

        let normal_id = graph.alloc_resource_id(ResourceDescriptor::ScreenTexture {
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        });

        let material_id = graph.alloc_resource_id(ResourceDescriptor::ScreenTexture {
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        });

        let emissive_id = graph.alloc_resource_id(ResourceDescriptor::ScreenTexture {
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        });

        let params_id = graph.alloc_resource_id(ResourceDescriptor::ScreenTexture {
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        });

        let velocity_id = graph.alloc_resource_id(ResourceDescriptor::ScreenTexture {
            format: VELOCITY_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
        });

        let depth_id = graph.alloc_resource_id(ResourceDescriptor::ScreenTexture {
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
        });

        let outputs = GBufferOutputs {
            albedo_id,
            normal_id,
            material_id,
            emissive_id,
            params_id,
            velocity_id,
            depth_id,
        };

        (
            Self {
                node_id: None,
                debug_flags,
                shader,
                pipeline: None,
                double_sided_pipeline: None,
                terrain_pipeline: None,
                relief_pipelines: None,
                camera_bind_group_layout: None,
                instance_layout: None,
                culler: None,
                materials: None,
                material_slots: GrowableBuffer::new("gbuffer_material_slots", wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST),
                camera_bind_group: None,
                camera_buffer_id,
                rain_cover_id: shadow.rain_cover_id,
                rain_view_id: shadow.rain_view_id,
                albedo_id,
                normal_id,
                material_id,
                emissive_id,
                params_id,
                velocity_id,
                depth_id,
            },
            outputs,
        )
    }
}

impl PassDesc for GBufferPass {
    fn name(&self) -> &'static str {
        "gbuffer"
    }

    fn reads(&self) -> Vec<ResourceId> {
        vec![self.camera_buffer_id, self.rain_cover_id, self.rain_view_id]
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![
            self.albedo_id,
            self.normal_id,
            self.material_id,
            self.emissive_id,
            self.params_id,
            self.velocity_id,
            self.depth_id,
        ]
    }

    fn layout_entries(&self) -> Vec<wgpu::BindGroupLayoutEntry> {
        vec![
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                count: None,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    multisampled: false,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                },
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                count: None,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    multisampled: false,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                },
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                count: None,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    multisampled: false,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                },
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                count: None,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    multisampled: false,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    sample_type: wgpu::TextureSampleType::Depth,
                },
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                count: None,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            },
        ]
    }

    fn binding_resources(&self) -> Vec<BindingResource> {
        vec![
            BindingResource {
                slot: 0,
                resource_id: self.albedo_id,
                descriptor: ResourceDescriptor::ScreenTexture {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                },
            },
            BindingResource {
                slot: 1,
                resource_id: self.normal_id,
                descriptor: ResourceDescriptor::ScreenTexture {
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                },
            },
            BindingResource {
                slot: 2,
                resource_id: self.material_id,
                descriptor: ResourceDescriptor::ScreenTexture {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                },
            },
            BindingResource {
                slot: 3,
                resource_id: self.depth_id,
                descriptor: ResourceDescriptor::ScreenTexture {
                    format: wgpu::TextureFormat::Depth32Float,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                },
            },
        ]
    }

    fn samplers(&self) -> Vec<(u32, wgpu::SamplerDescriptor<'static>)> {
        vec![(
            4,
            wgpu::SamplerDescriptor {
                label: Some("gbuffer_sampler"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            },
        )]
    }
}

impl Pass for GBufferPass {
    fn bind_node_id(&mut self, node_id: NodeId) {
        self.node_id = Some(node_id);
    }

    fn on_resize(&mut self, _width: u32, _height: u32) {
        self.camera_bind_group = None;
    }

    fn draw_counts(&self) -> Option<crate::profiler::DrawCounts> {
        self.culler.as_ref().map(OcclusionCuller::counts)
    }

    fn execute(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassContext<'_>,
        world: &World,
    ) {
        let depth_view = ctx.views[&self.depth_id];
        let albedo_view = ctx.views[&self.albedo_id];
        let normal_view = ctx.views[&self.normal_id];
        let material_view = ctx.views[&self.material_id];
        let emissive_view = ctx.views[&self.emissive_id];
        let params_view = ctx.views[&self.params_id];
        let velocity_view = ctx.views[&self.velocity_id];

        if self.pipeline.is_none() {
            let shader_module = self
                .shader
                .compile(device)
                .expect("shader compilation failed");

            let uniform = |binding, visibility| wgpu::BindGroupLayoutEntry {
                binding,
                count: None,
                visibility,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            };
            let camera_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("gbuffer_camera_layout"),
                entries: &[
                    uniform(0, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT),
                    uniform(1, wgpu::ShaderStages::FRAGMENT),
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        count: None,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            multisampled: false,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            sample_type: wgpu::TextureSampleType::Depth,
                        },
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        count: None,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    },
                ],
            });

            let materials = BindlessTextures::new(device, queue, "gbuffer_materials");

            let instance_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("gbuffer_instance_layout"),
                entries: &[
                    GeometryArena::instance_layout_entry(0),
                    InstanceList::layout_entry(1, wgpu::ShaderStages::VERTEX),
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("gbuffer_pipeline_layout"),
                bind_group_layouts: &[Some(&camera_layout), Some(materials.layout()), Some(&instance_layout)],
                immediate_size: 0,
            });

            let create_pipeline = |label: &str, fragment: &str, cull_mode: Option<wgpu::Face>| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader_module,
                        entry_point: Some("vs_main"),
                        buffers: &[Some(Vertex::buffer_descriptor())],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader_module,
                        entry_point: Some(fragment),
                        targets: &[
                            Some(wgpu::ColorTargetState {
                                format: wgpu::TextureFormat::Rgba8Unorm,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            }),
                            Some(wgpu::ColorTargetState {
                                format: wgpu::TextureFormat::Rgba16Float,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            }),
                            Some(wgpu::ColorTargetState {
                                format: wgpu::TextureFormat::Rgba8Unorm,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            }),
                            Some(wgpu::ColorTargetState {
                                format: wgpu::TextureFormat::Rgba16Float,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            }),
                            Some(wgpu::ColorTargetState {
                                format: wgpu::TextureFormat::Rgba8Unorm,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            }),
                            Some(VELOCITY_FORMAT.into()),
                        ],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        strip_index_format: None,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode,
                        unclipped_depth: false,
                        polygon_mode: wgpu::PolygonMode::Fill,
                        conservative: false,
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                })
            };
            self.pipeline = Some(create_pipeline("gbuffer_pipeline", "fs_main", Some(wgpu::Face::Back)));
            self.double_sided_pipeline = Some(create_pipeline("gbuffer_double_sided_pipeline", "fs_main", None));
            self.relief_pipelines = Some([
                create_pipeline("gbuffer_relief_pipeline", "fs_relief", Some(wgpu::Face::Back)),
                create_pipeline("gbuffer_double_sided_relief_pipeline", "fs_relief", None),
            ]);
            self.terrain_pipeline = Some(create_pipeline("gbuffer_terrain_pipeline", "fs_terrain", Some(wgpu::Face::Back)));
            self.camera_bind_group_layout = Some(camera_layout);
            self.instance_layout = Some(instance_layout);
            self.materials = Some(materials);
            self.culler = Some(OcclusionCuller::new(device));
        }

        if self.camera_bind_group.is_none()
            && let (Some(layout), Some(buf), Some(rain_view), Some(&rain_cover)) = (
                self.camera_bind_group_layout.as_ref(),
                ctx.buffers.get(&self.camera_buffer_id),
                ctx.buffers.get(&self.rain_view_id),
                ctx.views.get(&self.rain_cover_id),
            )
        {
            let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("rain_cover_sampler"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                compare: Some(wgpu::CompareFunction::LessEqual),
                ..Default::default()
            });
            self.camera_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gbuffer_camera_bg"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: buf.binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: rain_view.binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(rain_cover) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&sampler) },
                ],
            }));
        }

        let meshes: Vec<_> = world
            .get_entity_handles::<Mesh>()
            .into_iter()
            .filter(|h| !h.entity.is_blended())
            .collect();

        let (Some(pipeline), Some(double_sided_pipeline), Some(terrain_pipeline), Some(relief_pipelines), Some(materials), Some(culler), Some(instance_layout)) = (
            &self.pipeline,
            &self.double_sided_pipeline,
            &self.terrain_pipeline,
            &self.relief_pipelines,
            &mut self.materials,
            &mut self.culler,
            &self.instance_layout,
        ) else {
            return;
        };
        // Before the render pass opens, so no resource creation happens during command recording.
        let prepare = engine_core::profiling::scope("materials");
        materials.prepare(device, queue, meshes.iter().map(|h| (h.entity, ctx.geometry.uv_per_pixel(h.id))));

        // Frustum-culled on the CPU, then bucketed by pipeline (terrain, relief, double-sided) for the GPU's
        // occlusion culling (`occlusion`); meshes sharing both and geometry become one instanced
        // draw. Materials are bindless, so they don't split draws.
        drop(prepare);
        let cull = engine_core::profiling::scope("cull_sort");
        let (w, h) = ctx.surface_size;
        let view_proj = crate::camera::active(world).map(|c| c.view_proj_matrix(w as f32 / h as f32));
        let relief = self.debug_flags.read().expect("debug_flags poisoned").relief;
        let mut visible: Vec<_> = meshes
            .iter()
            .filter_map(|handle| {
                let draw = ctx.geometry.get(handle.id)?;
                let in_view = view_proj.is_none_or(|vp| !draw.bounds.outside_clip(vp * crate::origin::mat4(handle.entity.transform)));
                let bounds = draw.bounds.transformed(ctx.origin.matrix(handle.entity.transform));
                in_view.then_some(((handle.entity.terrain.is_some(), relief && handle.entity.displacement_texture.is_some(), handle.entity.double_sided), bounds, draw, handle.entity))
            })
            .collect();
        visible.sort_by_cached_key(|(key, _, draw, _)| (*key, draw.geometry, draw.indices.start));
        let slot_count = visible.iter().map(|(_, _, d, _)| d.instance as usize + 1).max().unwrap_or(1);
        let mut slots = vec![[0u32; MATERIAL_RECORD]; slot_count];
        for (_, _, draw, mesh) in &visible {
            slots[draw.instance as usize] = materials.slots(mesh);
        }
        queue.write_buffer(self.material_slots.fit(device, size_of_val(slots.as_slice()) as u64), 0, bytemuck::cast_slice(&slots));
        let mut keys: Vec<(bool, bool, bool)> = Vec::new();
        let bucketed: Vec<_> = visible
            .iter()
            .map(|&(key, bounds, draw, _)| {
                if keys.last() != Some(&key) {
                    keys.push(key);
                }
                (keys.len() as u32 - 1, bounds, draw)
            })
            .collect();
        let camera = ctx.buffers.get(&self.camera_buffer_id).expect("gbuffer reads the camera buffer");
        let depth = ctx.textures[&self.depth_id];
        culler.prepare(device, queue, camera.binding(), (depth.width(), depth.height()), &bucketed);
        drop(cull);

        let instance_bind_group = culler.instance_ids().map(|ids| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gbuffer_instances"),
                layout: instance_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ctx.geometry.instance_buffer().as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: ids.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: ctx.geometry.vertex_buffer().as_entire_binding() },
                    self.material_slots.entry(3),
                ],
            })
        });

        let colors = [albedo_view, normal_view, material_view, emissive_view, params_view, velocity_view];
        for phase in 0..2 {
            culler.cull(encoder, phase);
            let mut pass = begin_pass(encoder, &colors, depth_view, phase == 0);
            if let (Some(instance_bg), Some(camera_bg), Some(materials_bg)) =
                (&instance_bind_group, &self.camera_bind_group, materials.bind_group())
            {
                pass.set_bind_group(0, camera_bg, &[]);
                pass.set_bind_group(1, materials_bg, &[]);
                pass.set_bind_group(2, instance_bg, &[]);
                pass.set_vertex_buffer(0, ctx.geometry.vertex_buffer().slice(..));
                pass.set_index_buffer(ctx.geometry.index_buffer().slice(..), wgpu::IndexFormat::Uint32);
                for (bucket, &(terrain, relief, double_sided)) in keys.iter().enumerate() {
                    pass.set_pipeline(match (terrain, relief, double_sided) {
                        (true, ..) => terrain_pipeline,
                        (_, true, _) => &relief_pipelines[usize::from(double_sided)],
                        (.., true) => double_sided_pipeline,
                        _ => pipeline,
                    });
                    culler.draw(&mut pass, bucket);
                }
            }
            drop(pass);
            if phase == 0 {
                culler.build_hiz(device, encoder, depth_view);
            }
        }
    }
}

/// The G-buffer's render pass: the first of the two culling phases clears its targets, the second
/// draws over them.
fn begin_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    colors: &[&wgpu::TextureView; 6],
    depth: &wgpu::TextureView,
    clear: bool,
) -> wgpu::RenderPass<'e> {
    let load = |value| if clear { wgpu::LoadOp::Clear(value) } else { wgpu::LoadOp::Load };
    // Params and velocity clear to zero alpha too.
    let clear_colors = [wgpu::Color::BLACK; 4].into_iter().chain([wgpu::Color::TRANSPARENT; 2]);
    let attachments: Vec<_> = colors
        .iter()
        .zip(clear_colors)
        .map(|(view, color)| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: load(color), store: wgpu::StoreOp::Store },
            })
        })
        .collect();
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("gbuffer"),
        color_attachments: &attachments,
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: Some(wgpu::Operations {
                load: if clear { wgpu::LoadOp::Clear(0.0) } else { wgpu::LoadOp::Load },
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    })
}
