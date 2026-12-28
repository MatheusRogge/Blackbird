use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicUsize, Ordering};

use engine_core::world::World;

use crate::{
    arena::BufferRange,
    graph::{NodeId, RenderGraph},
    pass::{
        Pass, PassContext, PassDesc,
        light_upload::LightBuffers,
        probe_atlas::{ProbeAtlasOutputs, ProbeSlice, IRRADIANCE_TEXEL_SIZE, PROBES_PER_ROW, PROBE_COUNT, VISIBILITY_TEXEL_SIZE},
        probe_trace::ProbeTraceOutputs,
    },
    resource::ResourceId,
    shader::ShaderAsset,
};

pub struct ProbeUpdatePass {
    node_id: Option<NodeId>,
    ray_radiance_id:      ResourceId,
    ray_direction_id:     ResourceId,
    probe_params_id:      ResourceId,
    trace_frame_id:       ResourceId,
    sky_panorama_id:      ResourceId,
    sky_buffer_id:        ResourceId,
    counts_buffer_id:     ResourceId,
    irradiance_atlas_ids: [ResourceId; 2],
    visibility_atlas_ids: [ResourceId; 2],
    current_atlas:        Arc<AtomicUsize>,
    update_slice:         Arc<Mutex<ProbeSlice>>,

    irradiance_pipelines: [Option<wgpu::ComputePipeline>; 2],
    visibility_pipelines:  [Option<wgpu::ComputePipeline>; 2],
    daylight_pipeline:    Option<wgpu::ComputePipeline>,
    fade_pipeline:        Option<wgpu::ComputePipeline>,
    // bind_groups[i] reads atlas[i] and writes atlas[1-i]
    bind_groups: [Option<wgpu::BindGroup>; 2],

    shader: ShaderAsset,
}

impl ProbeUpdatePass {
    pub fn new(
        _graph: &mut RenderGraph,
        probe_atlas: &ProbeAtlasOutputs,
        probe_trace: &ProbeTraceOutputs,
        light_buffers: &LightBuffers,
        shader: ShaderAsset,
    ) -> Self {
        Self {
            node_id: None,
            ray_radiance_id:      probe_trace.ray_radiance_id,
            ray_direction_id:     probe_trace.ray_direction_id,
            probe_params_id:      probe_atlas.probe_params_id,
            trace_frame_id:       probe_trace.frame_uniform_id,
            sky_panorama_id:      light_buffers.sky_panorama_id,
            sky_buffer_id:        light_buffers.sky_buffer_id,
            counts_buffer_id:     light_buffers.counts_buffer_id,
            irradiance_atlas_ids: probe_atlas.irradiance_atlas_ids,
            visibility_atlas_ids: probe_atlas.visibility_atlas_ids,
            current_atlas:        Arc::clone(&probe_atlas.current_atlas),
            update_slice:         Arc::clone(&probe_atlas.update_slice),

            irradiance_pipelines: [None, None],
            visibility_pipelines:  [None, None],
            daylight_pipeline:    None,
            fade_pipeline:        None,
            bind_groups:          [None, None],

            shader,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_bind_groups(
        &mut self,
        device: &wgpu::Device,
        radiance_buf:    BufferRange,
        direction_buf:   BufferRange,
        probe_params_buf: BufferRange,
        trace_frame_buf: BufferRange,
        sky_buf:         BufferRange,
        counts_buf:      BufferRange,
        sky_panorama:    &wgpu::TextureView,
        irr_views:  [&wgpu::TextureView; 2],
        vis_views:  [&wgpu::TextureView; 2],
    ) {
        let module = self.shader.compile(device).expect("probe_update shader compile failed");

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("probe_update_bgl"),
            entries: &[
                // 0: ray_radiance
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 1: ray_direction
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 2: probe_params
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 3: irradiance_prev (sampled, previous frame's atlas)
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    },
                    count: None,
                },
                // 4: irradiance_next (write-only storage)
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                // 5: visibility_prev
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    },
                    count: None,
                },
                // 6: visibility_next (write-only storage)
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                // 7: probe_trace's frame uniform (the slice)
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 8: the sky's panorama
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    },
                    count: None,
                },
                // 9: sky lights
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                // 10: light counts
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                // 11: the shader's Daylight
                wgpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let daylight = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe_daylight"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("probe_update_pipeline_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        for slot in 0..2usize {
            let irr_prev = irr_views[slot];
            let irr_next = irr_views[1 - slot];
            let vis_prev = vis_views[slot];
            let vis_next = vis_views[1 - slot];

            self.bind_groups[slot] = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("probe_update_bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: radiance_buf.binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: direction_buf.binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: probe_params_buf.binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(irr_prev) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(irr_next) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(vis_prev) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(vis_next) },
                    wgpu::BindGroupEntry { binding: 7, resource: trace_frame_buf.binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(sky_panorama) },
                    wgpu::BindGroupEntry { binding: 9, resource: sky_buf.binding() },
                    wgpu::BindGroupEntry { binding: 10, resource: counts_buf.binding() },
                    wgpu::BindGroupEntry { binding: 11, resource: daylight.as_entire_binding() },
                ],
            }));
        }

        let make_pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        self.irradiance_pipelines = [Some(make_pipeline("update_irradiance")), Some(make_pipeline("update_irradiance"))];
        self.visibility_pipelines  = [Some(make_pipeline("update_visibility")),  Some(make_pipeline("update_visibility"))];
        self.daylight_pipeline = Some(make_pipeline("update_daylight"));
        self.fade_pipeline = Some(make_pipeline("fade_irradiance"));
    }
}

impl PassDesc for ProbeUpdatePass {
    fn name(&self) -> &'static str { "probe_update" }

    fn reads(&self) -> Vec<ResourceId> {
        vec![self.ray_radiance_id, self.ray_direction_id, self.probe_params_id, self.trace_frame_id, self.sky_panorama_id, self.sky_buffer_id, self.counts_buffer_id]
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![
            self.irradiance_atlas_ids[0], self.irradiance_atlas_ids[1],
            self.visibility_atlas_ids[0], self.visibility_atlas_ids[1],
        ]
    }
}

impl Pass for ProbeUpdatePass {
    fn bind_node_id(&mut self, node_id: NodeId) { self.node_id = Some(node_id); }

    fn execute(
        &mut self,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassContext<'_>,
        _world: &World,
    ) {
        if !self.update_slice.lock().expect("update_slice poisoned").traced {
            return;
        }
        let Some(&radiance_buf)    = ctx.buffers.get(&self.ray_radiance_id)  else { return };
        let Some(&direction_buf)   = ctx.buffers.get(&self.ray_direction_id) else { return };
        let Some(&probe_params_buf) = ctx.buffers.get(&self.probe_params_id)  else { return };
        let Some(&trace_frame_buf)  = ctx.buffers.get(&self.trace_frame_id)   else { return };
        let Some(&sky_buf)          = ctx.buffers.get(&self.sky_buffer_id)    else { return };
        let Some(&counts_buf)       = ctx.buffers.get(&self.counts_buffer_id) else { return };
        let Some(&sky_panorama)     = ctx.views.get(&self.sky_panorama_id)    else { return };

        let Some(&irr0) = ctx.views.get(&self.irradiance_atlas_ids[0]) else { return };
        let Some(&irr1) = ctx.views.get(&self.irradiance_atlas_ids[1]) else { return };
        let Some(&vis0) = ctx.views.get(&self.visibility_atlas_ids[0]) else { return };
        let Some(&vis1) = ctx.views.get(&self.visibility_atlas_ids[1]) else { return };

        if self.bind_groups[0].is_none() {
            self.build_bind_groups(device, radiance_buf, direction_buf, probe_params_buf, trace_frame_buf,
                                   sky_buf, counts_buf, sky_panorama,
                                   [irr0, irr1], [vis0, vis1]);
        }

        // read_idx is the slot that was last written (the "current" good data).
        // We read from it and write to the other slot.
        let read_idx  = self.current_atlas.load(Ordering::Relaxed);
        let write_idx = 1 - read_idx;

        let irr_pipeline = self.irradiance_pipelines[read_idx].as_ref().unwrap();
        let vis_pipeline  = self.visibility_pipelines[read_idx].as_ref().unwrap();
        let bg = self.bind_groups[read_idx].as_ref().unwrap();
        let slice = *self.update_slice.lock().expect("update_slice poisoned");

        // Probes the slice skips carry over: only the tile rows of the cascades in use.
        let rows = (slice.cascades * PROBE_COUNT).div_ceil(PROBES_PER_ROW);
        let partial = slice.rows() < slice.cascades * PROBE_COUNT;
        if partial {
            let (Some(from), Some(to)) = (ctx.textures.get(&self.visibility_atlas_ids[read_idx]), ctx.textures.get(&self.visibility_atlas_ids[write_idx])) else {
                return;
            };
            let size = wgpu::Extent3d { height: rows * (VISIBILITY_TEXEL_SIZE + 2), ..from.size() };
            encoder.copy_texture_to_texture(from.as_image_copy(), to.as_image_copy(), size);
        }
        let mut dispatch = |label, pipeline: &wgpu::ComputePipeline, [x, y, z]: [u32; 3]| {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(x, y, z);
        };
        dispatch("probe_daylight", self.daylight_pipeline.as_ref().unwrap(), [1, 1, 1]);

        if partial {
            let tile = IRRADIANCE_TEXEL_SIZE + 2;
            dispatch("probe_fade", self.fade_pipeline.as_ref().unwrap(), [(PROBES_PER_ROW * tile).div_ceil(8), (rows * tile).div_ceil(8), 1]);
        }
        dispatch("probe_update_irradiance", irr_pipeline, [1, 1, slice.rows()]);
        dispatch("probe_update_visibility", vis_pipeline, [1, 1, slice.rows()]);

        // Flip: write_idx is now the freshly-written atlas.
        self.current_atlas.store(write_idx, Ordering::Relaxed);
    }
}
