//! Draws the sea (`ocean::Ocean`) with the waves of `pass::ocean_sim`, over the lit opaque scene
//! before `composite` puts the air in front of both. Shaded by `vs_water` / `fs_water` of
//! `lighting.wgsl` with the scene's lights, shadows and probes.

use std::sync::{Arc, Mutex, RwLock};

use engine_core::world::World;

use crate::{
    debug_flags::RenderDebugFlags,
    graph::{NodeId, RenderGraph},
    ocean::TILE_QUADS,
    pass::ao::AoOutputs,
    pass::bvh_upload::BvhOutputs,
    pass::cluster_assignment::ClusterOutputs,
    pass::gbuffer::{GBufferOutputs, VELOCITY_FORMAT},
    pass::light_upload::LightBuffers,
    pass::lighting::{LightingBindings, LightingOutputs},
    pass::ocean_sim::{OceanFrame, OceanOutputs},
    pass::probe_atlas::ProbeAtlasOutputs,
    pass::reflection_probe::ReflectionProbeOutputs,
    pass::shadow::ShadowOutputs,
    pass::{Pass, PassContext, PassDesc},
    resource::{ResourceDescriptor, ResourceId},
    shader::ShaderAsset,
};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The G-buffer's depth and velocity with the sea in them, for the passes from `composite` on.
pub struct WaterOutputs {
    pub depth_id: ResourceId,
    pub velocity_id: ResourceId,
}

struct Pipeline {
    pipeline: wgpu::RenderPipeline,
    reflections: wgpu::RenderPipeline,
    scene_layout: wgpu::BindGroupLayout,
    indices: wgpu::Buffer,
    scene_sampler: wgpu::Sampler,
    ocean_sampler: wgpu::Sampler,
}

/// The lit scene as the sea's reflections see it: the pass draws into the original.
struct Scene {
    size: (u32, u32),
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    /// `fs_water_reflections`' targets at half the size, while on.
    half: Option<HalfReflections>,
    /// One texel, which tells `fs_water` to trace its own.
    no_reflections: wgpu::TextureView,
}

struct HalfReflections {
    color: wgpu::TextureView,
    depth: wgpu::TextureView,
}

/// The scene group of the main draw, and of the half-resolution one, which writes what that reads.
struct SceneBindGroups {
    main: wgpu::BindGroup,
    half: Option<wgpu::BindGroup>,
}

type BindGroupKey = (u64, [[usize; 2]; 4]);

pub struct WaterPass {
    node_id: Option<NodeId>,
    shader: ShaderAsset,
    bindings: LightingBindings,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,
    frame: Arc<Mutex<Option<OceanFrame>>>,
    pipeline: Option<Pipeline>,
    scene: Option<Scene>,
    /// Per `OceanFrame::generation`, as the displacement textures swap every frame, and the BVH
    /// buffers' addresses, as those grow.
    scene_bgs: Vec<(BindGroupKey, SceneBindGroups)>,

    lit_id: ResourceId,
    normal_id: ResourceId,
    opaque_depth_id: ResourceId,
    opaque_velocity_id: ResourceId,
    contact_depth_id: ResourceId,
    glass_transmittance_id: ResourceId,
    specular_weight_id: ResourceId,
    debug_flags_id: ResourceId,
    sss_uniform_id: ResourceId,
    params_id: ResourceId,
    tiles_id: ResourceId,
    rain_cover_id: ResourceId,
    rain_view_id: ResourceId,
    /// Nodes, triangles, info, instances.
    bvh_ids: [ResourceId; 4],
    depth_id: ResourceId,
    velocity_id: ResourceId,
}

impl WaterPass {
    /// Draws into `lighting.lit_id`, which readers then get after this pass; `sss_uniform_id` puts it
    /// after `sss`, which does the same.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        graph: &mut RenderGraph,
        ocean: &OceanOutputs,
        bvh: &BvhOutputs,
        gbuffer: &GBufferOutputs,
        ao: &AoOutputs,
        lighting: &LightingOutputs,
        sss_uniform_id: ResourceId,
        cluster: &ClusterOutputs,
        light_buffers: &LightBuffers,
        shadow: &ShadowOutputs,
        probe_atlas: &ProbeAtlasOutputs,
        camera_buffer_id: ResourceId,
        reflection: &ReflectionProbeOutputs,
        lighting_shader: ShaderAsset,
        debug_flags: Arc<RwLock<RenderDebugFlags>>,
    ) -> (Self, WaterOutputs) {
        let mut target = |format| {
            graph.alloc_resource_id(ResourceDescriptor::ScreenTexture {
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            })
        };
        let (depth_id, velocity_id) = (target(wgpu::TextureFormat::Depth32Float), target(VELOCITY_FORMAT));
        let pass = Self {
            node_id: None,
            shader: lighting_shader,
            bindings: LightingBindings::new(cluster, light_buffers, shadow, probe_atlas, camera_buffer_id, lighting.debug_flags_id, reflection),
            debug_flags,
            frame: Arc::clone(&ocean.frame),
            pipeline: None,
            scene: None,
            scene_bgs: Vec::new(),
            lit_id: lighting.lit_id,
            normal_id: gbuffer.normal_id,
            opaque_depth_id: gbuffer.depth_id,
            opaque_velocity_id: gbuffer.velocity_id,
            contact_depth_id: ao.contact_depth_id,
            glass_transmittance_id: ao.glass_transmittance_id,
            specular_weight_id: lighting.specular_weight_id,
            debug_flags_id: lighting.debug_flags_id,
            sss_uniform_id,
            params_id: ocean.params_id,
            tiles_id: ocean.tiles_id,
            rain_cover_id: shadow.rain_cover_id,
            rain_view_id: shadow.rain_view_id,
            bvh_ids: [bvh.nodes_id, bvh.tris_id, bvh.info_id, bvh.instances_id],
            depth_id,
            velocity_id,
        };
        (pass, WaterOutputs { depth_id, velocity_id })
    }

    fn create_pipeline(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Pipeline {
        let module = self.shader.compile(device).expect("lighting shader compile failed");
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let texture = |view_dimension, sample_type| wgpu::BindingType::Texture { multisampled: false, view_dimension, sample_type };
        let color = texture(wgpu::TextureViewDimension::D2, wgpu::TextureSampleType::Float { filterable: true });
        let waves = texture(wgpu::TextureViewDimension::D2Array, wgpu::TextureSampleType::Float { filterable: true });
        let buffer = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
        let sampler = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let scene_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water_scene_bgl"),
            entries: &[
                entry(1, fragment, color),
                entry(3, fragment, texture(wgpu::TextureViewDimension::D2, wgpu::TextureSampleType::Depth)),
                entry(4, fragment, sampler),
                entry(8, fragment, color),
                entry(17, fragment, texture(wgpu::TextureViewDimension::D2, wgpu::TextureSampleType::Float { filterable: false })),
                entry(18, fragment, color),
                entry(20, fragment, color),
                entry(21, fragment, color),
                entry(22, fragment, buffer(wgpu::BufferBindingType::Storage { read_only: true })),
                entry(23, fragment, buffer(wgpu::BufferBindingType::Storage { read_only: true })),
                entry(24, fragment, buffer(wgpu::BufferBindingType::Uniform)),
                entry(26, fragment, buffer(wgpu::BufferBindingType::Storage { read_only: true })),
                entry(46, wgpu::ShaderStages::VERTEX_FRAGMENT, buffer(wgpu::BufferBindingType::Uniform)),
                entry(47, wgpu::ShaderStages::VERTEX, buffer(wgpu::BufferBindingType::Storage { read_only: true })),
                entry(48, wgpu::ShaderStages::VERTEX, waves),
                entry(49, wgpu::ShaderStages::VERTEX, waves),
                entry(50, fragment, waves),
                entry(51, wgpu::ShaderStages::VERTEX_FRAGMENT, sampler),
                entry(52, fragment, color),
                entry(53, fragment, waves),
                entry(54, fragment, waves),
                entry(55, fragment, texture(wgpu::TextureViewDimension::D2, wgpu::TextureSampleType::Depth)),
                entry(56, fragment, buffer(wgpu::BufferBindingType::Uniform)),
                entry(57, wgpu::ShaderStages::VERTEX_FRAGMENT, color),
                entry(58, wgpu::ShaderStages::VERTEX_FRAGMENT, texture(wgpu::TextureViewDimension::D2, wgpu::TextureSampleType::Float { filterable: false })),
                entry(59, wgpu::ShaderStages::VERTEX_FRAGMENT, color),
            ],
        });
        let [cluster, shadow, probe, debug_flags] = self.bindings.layouts(device);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water_pipeline_layout"),
            bind_group_layouts: &[Some(&scene_layout), Some(cluster), Some(shadow), Some(probe), Some(debug_flags)],
            immediate_size: 0,
        });
        let pipeline = |label, entry_point, targets: &[Option<wgpu::ColorTargetState>]| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_water"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(entry_point),
                targets,
                compilation_options: Default::default(),
            }),
            // Both faces: a steep crest can lean over.
            primitive: wgpu::PrimitiveState::default(),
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
        });
        let indices = tile_indices();
        let index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water_tile_indices"),
            size: size_of_val(indices.as_slice()) as u64,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&index_buffer, 0, bytemuck::cast_slice(&indices));
        let linear = wgpu::SamplerDescriptor {
            label: Some("water"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        };
        let repeat = wgpu::AddressMode::Repeat;
        Pipeline {
            pipeline: pipeline("water", "fs_water", &[Some(FORMAT.into()), Some(VELOCITY_FORMAT.into())]),
            reflections: pipeline("water_reflections", "fs_water_reflections", &[Some(FORMAT.into())]),
            scene_layout,
            indices: index_buffer,
            scene_sampler: device.create_sampler(&linear),
            ocean_sampler: device.create_sampler(&wgpu::SamplerDescriptor { address_mode_u: repeat, address_mode_v: repeat, anisotropy_clamp: 4, ..linear }),
        }
    }
}

/// The triangles of a grid of `TILE_QUADS`² quads over vertices numbered row by row.
fn tile_indices() -> Vec<u16> {
    let side = (TILE_QUADS + 1) as u16;
    (0..TILE_QUADS as u16)
        .flat_map(|z| (0..TILE_QUADS as u16).map(move |x| z * side + x))
        .flat_map(|a| [a, a + side, a + 1, a + 1, a + side, a + side + 1])
        .collect()
}

impl PassDesc for WaterPass {
    fn name(&self) -> &'static str {
        "water"
    }

    fn reads(&self) -> Vec<ResourceId> {
        let mut reads = vec![
            self.normal_id,
            self.opaque_depth_id,
            self.opaque_velocity_id,
            self.contact_depth_id,
            self.glass_transmittance_id,
            self.specular_weight_id,
            self.debug_flags_id,
            self.sss_uniform_id,
            self.params_id,
            self.tiles_id,
            self.rain_cover_id,
            self.rain_view_id,
        ];
        reads.extend(self.bvh_ids);
        reads.extend(self.bindings.reads());
        reads
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![self.lit_id, self.depth_id, self.velocity_id]
    }
}

impl Pass for WaterPass {
    fn bind_node_id(&mut self, node_id: NodeId) {
        self.node_id = Some(node_id);
    }

    fn on_resize(&mut self, _width: u32, _height: u32) {
        self.scene = None;
        self.scene_bgs.clear();
    }

    fn execute(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassContext<'_>,
        _world: &World,
    ) {
        let texture = |id: &ResourceId| ctx.textures.get(id).copied();
        let (width, height) = ctx.surface_size;
        let extent = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
        // Later passes read these copies whether or not there is a sea.
        for (from, to) in [(self.opaque_depth_id, self.depth_id), (self.opaque_velocity_id, self.velocity_id)] {
            let (Some(from), Some(to)) = (texture(&from), texture(&to)) else { return };
            encoder.copy_texture_to_texture(from.as_image_copy(), to.as_image_copy(), extent);
        }
        let Some(frame) = self.frame.lock().expect("ocean frame poisoned").clone() else { return };
        let ids = [
            self.lit_id,
            self.depth_id,
            self.velocity_id,
            self.normal_id,
            self.opaque_depth_id,
            self.contact_depth_id,
            self.glass_transmittance_id,
            self.specular_weight_id,
            self.rain_cover_id,
        ];
        let [Some(lit), Some(depth), Some(velocity), Some(normal), Some(opaque_depth), Some(contact_depth), Some(glass), Some(specular_weight), Some(rain_cover)] =
            ids.map(|id| ctx.views.get(&id).copied())
        else {
            return;
        };
        let (Some(lit_texture), Some(params), Some(tiles), Some(rain_view)) =
            (texture(&self.lit_id), ctx.buffers.get(&self.params_id), ctx.buffers.get(&self.tiles_id), ctx.buffers.get(&self.rain_view_id))
        else {
            return;
        };
        let [Some(bvh_nodes), Some(bvh_tris), Some(bvh_info), Some(bvh_instances)] = self.bvh_ids.map(|id| ctx.buffers.get(&id)) else { return };

        if self.pipeline.is_none() {
            self.pipeline = Some(self.create_pipeline(device, queue));
        }
        let Some(pipeline) = &self.pipeline else { return };
        let half = self.debug_flags.read().expect("debug_flags poisoned").half_water_reflections;
        if self.scene.as_ref().is_none_or(|s| s.size != ctx.surface_size || s.half.is_some() != half) {
            let texture = |label, width, height, format, usage| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
            };
            let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
            let (sampled, target) = (wgpu::TextureUsages::TEXTURE_BINDING, wgpu::TextureUsages::RENDER_ATTACHMENT);
            let half = half.then(|| {
                let (w, h) = (width.div_ceil(2).max(2), height.div_ceil(2));
                HalfReflections {
                    color: view(&texture("water_reflections", w, h, FORMAT, target | sampled)),
                    depth: view(&texture("water_reflections_depth", w, h, wgpu::TextureFormat::Depth32Float, target)),
                }
            });
            let scene = texture("water_scene", width, height, FORMAT, sampled | wgpu::TextureUsages::COPY_DST);
            self.scene = Some(Scene {
                size: ctx.surface_size,
                view: view(&scene),
                texture: scene,
                half,
                no_reflections: view(&texture("water_no_reflections", 1, 1, FORMAT, sampled)),
            });
            self.scene_bgs.clear();
        }
        let Some(scene) = &self.scene else { return };
        encoder.copy_texture_to_texture(lit_texture.as_image_copy(), scene.texture.as_image_copy(), extent);

        let bvh = [bvh_nodes, bvh_tris, bvh_info, bvh_instances].map(|b| [std::ptr::from_ref(b.buffer) as usize, b.offset as usize]);
        let key = (frame.generation, bvh);
        if !self.scene_bgs.iter().any(|(k, _)| *k == key) {
            // The two a running sea alternates between, and the one before each: older ones are gone.
            if self.scene_bgs.len() >= 4 {
                self.scene_bgs.clear();
            }
            let view = wgpu::BindingResource::TextureView;
            let bind_group = |reflections| {
                let entries = [
                    (1, view(normal)),
                    (3, view(opaque_depth)),
                    (4, wgpu::BindingResource::Sampler(&pipeline.scene_sampler)),
                    (8, view(&scene.view)),
                    (17, view(contact_depth)),
                    (18, view(glass)),
                    (20, view(&scene.view)),
                    (21, view(specular_weight)),
                    (22, bvh_nodes.binding()),
                    (23, bvh_tris.binding()),
                    (24, bvh_info.binding()),
                    (26, bvh_instances.binding()),
                    (46, params.binding()),
                    (47, tiles.binding()),
                    (48, view(&frame.views[0])),
                    (49, view(&frame.views[1])),
                    (50, view(&frame.views[2])),
                    (51, wgpu::BindingResource::Sampler(&pipeline.ocean_sampler)),
                    (52, view(reflections)),
                    (53, view(&frame.views[3])),
                    (54, view(&frame.views[4])),
                    (55, view(rain_cover)),
                    (56, rain_view.binding()),
                    (57, view(&frame.views[5])),
                    (58, view(&frame.views[6])),
                    (59, view(&frame.views[7])),
                ]
                .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource });
                device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("water_scene_bg"), layout: &pipeline.scene_layout, entries: &entries })
            };
            let groups = match &scene.half {
                Some(half) => SceneBindGroups { main: bind_group(&half.color), half: Some(bind_group(&scene.no_reflections)) },
                None => SceneBindGroups { main: bind_group(&scene.no_reflections), half: None },
            };
            self.scene_bgs.push((key, groups));
        }
        let Some((_, scene_bgs)) = self.scene_bgs.iter().find(|(k, _)| *k == key) else { return };
        let Some(lighting_bgs) = self.bindings.bind_groups(device, ctx) else { return };

        let draw = |pass: &mut wgpu::RenderPass<'_>, render_pipeline, scene_bg: &wgpu::BindGroup| {
            pass.set_pipeline(render_pipeline);
            pass.set_bind_group(0, scene_bg, &[]);
            for (i, bind_group) in lighting_bgs.iter().enumerate() {
                pass.set_bind_group(i as u32 + 1, *bind_group, &[]);
            }
            pass.set_index_buffer(pipeline.indices.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..TILE_QUADS * TILE_QUADS * 6, 0, 0..frame.tiles);
        };
        if let (Some(half), Some(scene_bg)) = (&scene.half, &scene_bgs.half) {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("water_reflections"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &half.color,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: -1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &half.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            draw(&mut pass, &pipeline.reflections, scene_bg);
        }

        let keep = wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store };
        let color = |view| Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: keep });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("water"),
            color_attachments: &[color(lit), color(velocity)],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        draw(&mut pass, &pipeline.pipeline, &scene_bgs.main);
    }
}
