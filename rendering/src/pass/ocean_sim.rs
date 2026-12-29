//! The sea's waves (`ocean::Ocean`, `pbr/shaders/ocean_sim.wgsl`): each frame a spectrum built from
//! the wind goes through an inverse FFT per cascade into displacement and slope textures, which
//! `pass::water` draws the tiles picked here with. Does nothing without a sea in view.

use std::{
    sync::{Arc, Mutex, RwLock},
    thread::JoinHandle,
};

use bytemuck::{Pod, Zeroable};
use engine_core::world::World;
use ultraviolet::DVec3;

use crate::{
    bounds::Frustum,
    debug_flags::{GBufferView, RenderDebugFlags},
    graph::{NodeId, RenderGraph},
    ocean::{self, CASCADE_LENGTHS, FoamPattern, MAX_CALM_AREAS, MAX_TILES, SeaWind, Spectrum, WaterDetail},
    pass::{Pass, PassContext, PassDesc},
    resource::{ResourceDescriptor, ResourceId},
    shader::ShaderAsset,
    surf::{self, SurfMap},
    terrain::{Heightfield, Terrain},
    waterline::{self, Waterlines},
};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const SHORE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
const SURF_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
/// Texels of FFT lines one workgroup of `cs_fft` does. Mirrors `LINE` in the shader.
const LINE: u32 = 256;
/// Texels along each side of the foam's pattern.
const FOAM_PATTERN_SIZE: u32 = 512;
/// Far plane (m) for picking tiles: the sea is drawn past the camera's own.
const TILE_FAR: f32 = 1.0e6;
/// Texels along each side of the map of what stands in the water, and the metres it spans.
const OBJECTS_SIZE: u32 = 2048;
const OBJECTS_SPAN: f32 = 1536.0;
const OBJECTS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg8Unorm;
/// Waves lower than this (m) neither break against things nor show their lee.
const OBJECTS_FROM: f32 = 0.05;
/// How far waves reach from the still surface, in significant heights: crests rarely pass 1, but
/// breaking ones throw their lip further.
const REACH: f32 = 3.0;

/// Mirrors `OceanParams` in `wgsl/ocean.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OceanParams {
    lengths: [f32; 4],
    band_low: [f32; 4],
    band_high: [f32; 4],
    origin_uv: [[f32; 4]; 4],
    wind: [f32; 4],
    swell: f32,
    choppiness: f32,
    sea_level: f32,
    unresolved: f32,
    time: f32,
    size: u32,
    cascades: u32,
    calm_count: u32,
    foam: [f32; 4],
    shore: [f32; 4],
    carried: [f32; 4],
    extinction: [f32; 4],
    far: [f32; 4],
    surf: [f32; 4],
    before: [f32; 4],
    objects: [f32; 4],
    calm: [[f32; 4]; MAX_CALM_AREAS],
}

/// What `water` draws this frame.
#[derive(Clone)]
pub(crate) struct OceanFrame {
    /// Bumped when the views change.
    pub generation: u64,
    pub tiles: u32,
    /// The displacement this frame and the last, the slopes and the foam, a layer per cascade;
    /// then the foam's pattern, the shore map, the surf's and that of what stands in the water.
    pub views: [wgpu::TextureView; 8],
}

pub struct OceanOutputs {
    pub params_id: ResourceId,
    pub tiles_id: ResourceId,
    /// `None` when there is no sea to draw.
    pub(crate) frame: Arc<Mutex<Option<OceanFrame>>>,
}

struct Pipelines {
    spectrum: wgpu::ComputePipeline,
    animate: wgpu::ComputePipeline,
    fft: [wgpu::ComputePipeline; 2],
    assemble: wgpu::ComputePipeline,
    downsample: wgpu::ComputePipeline,
    foam_pattern: wgpu::ComputePipeline,
}

/// A full view of one of the pass's textures and one of each mip.
struct Waves {
    view: wgpu::TextureView,
    mips: Vec<wgpu::TextureView>,
}

struct Targets {
    size: u32,
    cascades: u32,
    /// Displacement: this frame's and last frame's, swapped by `current`.
    displacement: [Waves; 2],
    slope: Waves,
    foam: Waves,
    foam_pattern: Waves,
    /// One per mip.
    pattern_groups: Vec<wgpu::BindGroup>,
    spectrum_group: wgpu::BindGroup,
    animate_group: wgpu::BindGroup,
    fft_groups: [wgpu::BindGroup; 2],
    /// Per `displacement` slot: the assembly's, then each further mip's.
    texture_groups: [Vec<wgpu::BindGroup>; 2],
}

/// Draws the map of what stands in the water (`waterline.wgsl`).
struct Objects {
    pipeline: wgpu::RenderPipeline,
    points: wgpu::Buffer,
    view: wgpu::TextureView,
    /// For the surf map of this `OceanSimPass::generation`.
    group: Option<(u64, wgpu::BindGroup)>,
}

impl Objects {
    fn new(device: &wgpu::Device) -> Self {
        let module = ShaderAsset::from_raw(include_str!("waterline.wgsl")).compile(device).expect("waterline shader compilation failed");
        let most = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Max };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("waterline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<[f32; 4]>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x4],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState { format: OBJECTS_FORMAT, blend: Some(wgpu::BlendState { color: most, alpha: most }), write_mask: wgpu::ColorWrites::ALL })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ocean_objects"),
            size: wgpu::Extent3d { width: OBJECTS_SIZE, height: OBJECTS_SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: OBJECTS_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let points = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("waterline_points"),
            size: (waterline::MAX_POINTS * size_of::<[f32; 4]>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { pipeline, points, view: texture.create_view(&wgpu::TextureViewDescriptor::default()), group: None }
    }
}

/// How deep the water is over the world's first terrain (`ocean::shore_map`) and how the swell
/// arrives there (`surf::surf_map`).
struct Shore {
    /// What it was made from: the heights, where they lie, and the sea's level.
    heightfield: Arc<Heightfield>,
    origin: DVec3,
    sea_level: f32,
    size: [u32; 2],
    view: wgpu::TextureView,
    /// The surf's period and direction, as asked for, and how it runs without walls, if there is any.
    swell: (f32, Option<f32>),
    surf_map: Option<Arc<SurfMap>>,
    surf: wgpu::TextureView,
    /// `surf` without any walls.
    open_surf: wgpu::TextureView,
    /// The walls `surf` runs around (`Waterlines::walls`), or will once `bending` is done.
    walls: Vec<Arc<[[f64; 2]]>>,
    bending: Option<JoinHandle<Vec<[f32; 4]>>>,
}

impl Shore {
    /// Works out on a thread how the surf runs around `walls`; until that is done it runs as before.
    fn bend(&mut self, queue: &wgpu::Queue, walls: Vec<Arc<[[f64; 2]]>>) {
        let Some(map) = &self.surf_map else { return };
        if let Some(done) = self.bending.take_if(|b| b.is_finished()) {
            write_texels(queue, self.surf.texture(), bytemuck::cast_slice(&done.join().expect("the surf's thread panicked")));
        }
        let same = walls.len() == self.walls.len() && walls.iter().zip(&self.walls).all(|(a, b)| Arc::ptr_eq(a, b));
        if self.bending.is_none() && !same {
            self.walls = walls.clone();
            let map = Arc::clone(map);
            let thread = std::thread::Builder::new().name("surf".into());
            self.bending = Some(thread.spawn(move || map.texels(walls.iter().flat_map(|w| w.iter()))).expect("failed to spawn the surf's thread"));
        }
    }
}

fn write_texels(queue: &wgpu::Queue, texture: &wgpu::Texture, texels: &[u8]) {
    let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(texels.len() as u32 / texture.height()), rows_per_image: None };
    queue.write_texture(texture.as_image_copy(), texels, layout, texture.size());
}

fn shore_texture(device: &wgpu::Device, queue: &wgpu::Queue, [width, height]: [u32; 2], format: wgpu::TextureFormat, texels: &[u8]) -> wgpu::TextureView {
    let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ocean_shore"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    write_texels(queue, &texture, texels);
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

pub struct OceanSimPass {
    node_id: Option<NodeId>,
    shader: ShaderAsset,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,
    params_id: ResourceId,
    tiles_id: ResourceId,
    frame: Arc<Mutex<Option<OceanFrame>>>,
    pipelines: Option<Pipelines>,
    targets: Option<Targets>,
    /// What the GPU's spectrum was built from.
    built: Option<Spectrum>,
    current: usize,
    generation: u64,
    /// Whether the last frame simulated, so that its displacement gives this one's motion.
    continuous: bool,
    /// `CameraUniform::time.x`, kept in step (`camera::advance_time`).
    time: f32,
    /// `time` when the waves were last simulated.
    simulated: f32,
    wind: SeaWind,
    foam: FoamPattern,
    shore: Option<Shore>,
    /// Stand in for the shore map and the surf's without a terrain.
    no_shore: Option<[wgpu::TextureView; 2]>,
    waterlines: Waterlines,
    objects: Option<Objects>,
}

impl OceanSimPass {
    pub fn new(graph: &mut RenderGraph, shader: ShaderAsset, debug_flags: Arc<RwLock<RenderDebugFlags>>) -> (Self, OceanOutputs) {
        let params_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: size_of::<OceanParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let tiles_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: (MAX_TILES * size_of::<[f32; 4]>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let frame = Arc::new(Mutex::new(None));
        let pass = Self {
            node_id: None,
            shader,
            debug_flags,
            params_id,
            tiles_id,
            frame: Arc::clone(&frame),
            pipelines: None,
            targets: None,
            built: None,
            current: 0,
            generation: 0,
            continuous: false,
            time: 0.0,
            simulated: 0.0,
            wind: SeaWind::default(),
            foam: FoamPattern::default(),
            shore: None,
            no_shore: None,
            waterlines: Waterlines::default(),
            objects: None,
        };
        (pass, OceanOutputs { params_id, tiles_id, frame })
    }

    fn create_pipelines(&self, device: &wgpu::Device) -> Pipelines {
        let module = self.shader.compile(device).expect("ocean_sim shader compilation failed");
        let pipeline = |entry, constants: &[(&str, f64)]| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions { constants, zero_initialize_workgroup_memory: false },
                cache: None,
            })
        };
        Pipelines {
            spectrum: pipeline("cs_spectrum", &[]),
            animate: pipeline("cs_animate", &[]),
            fft: [0.0, 1.0].map(|axis| pipeline("cs_fft", &[("AXIS", axis)])),
            assemble: pipeline("cs_assemble", &[]),
            downsample: pipeline("cs_downsample", &[]),
            foam_pattern: pipeline("cs_foam_pattern", &[]),
        }
    }
}

fn waves(device: &wgpu::Device, label: &str, size: u32, cascades: u32) -> Waves {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: cascades },
        mip_level_count: size.ilog2() + 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = |base_mip_level, mip_level_count| {
        texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_mip_level,
            mip_level_count,
            ..Default::default()
        })
    };
    Waves { view: view(0, None), mips: (0..=size.ilog2()).map(|level| view(level, Some(1))).collect() }
}

fn create_targets(device: &wgpu::Device, pipelines: &Pipelines, params: wgpu::BindingResource<'_>, size: u32, cascades: u32) -> Targets {
    let cells = u64::from(size * size * cascades);
    let storage = |label, stride| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: cells * stride,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    };
    let spectrum = storage("ocean_spectrum", 16);
    let signals = storage("ocean_signals", 32);
    let displacement = [0, 1].map(|_| waves(device, "ocean_displacement", size, cascades));
    let slope = waves(device, "ocean_slope", size, cascades);
    let foam = waves(device, "ocean_foam", size, cascades);
    let folded = storage("ocean_folded", 4);
    let foam_pattern = waves(device, "ocean_foam_pattern", FOAM_PATTERN_SIZE, 1);

    let group = |pipeline: &wgpu::ComputePipeline, entries: &[(u32, wgpu::BindingResource<'_>)]| {
        let entries: Vec<_> = entries.iter().map(|(binding, resource)| wgpu::BindGroupEntry { binding: *binding, resource: resource.clone() }).collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("ocean_sim"), layout: &pipeline.get_bind_group_layout(0), entries: &entries })
    };
    let view = wgpu::BindingResource::TextureView;
    let (params, spectrum, signals) = ((0, params), (1, spectrum.as_entire_binding()), (2, signals.as_entire_binding()));
    let texture_groups = [0, 1].map(|slot: usize| {
        let displacement = &displacement[slot].mips;
        let entries = [
            params.clone(),
            signals.clone(),
            (3, view(&displacement[0])),
            (4, view(&slope.mips[0])),
            (7, view(&foam.mips[0])),
            (9, folded.as_entire_binding()),
        ];
        let mut groups = vec![group(&pipelines.assemble, &entries)];
        groups.extend((1..displacement.len()).map(|level| {
            let (from, to) = (level - 1, level);
            let entries = [
                (3, view(&displacement[to])),
                (4, view(&slope.mips[to])),
                (5, view(&displacement[from])),
                (6, view(&slope.mips[from])),
                (7, view(&foam.mips[to])),
                (8, view(&foam.mips[from])),
            ];
            group(&pipelines.downsample, &entries)
        }));
        groups
    });
    let pattern_groups = foam_pattern.mips.iter().map(|mip| group(&pipelines.foam_pattern, &[(7, view(mip))])).collect();
    Targets {
        size,
        cascades,
        spectrum_group: group(&pipelines.spectrum, &[params.clone(), spectrum.clone()]),
        animate_group: group(&pipelines.animate, &[params.clone(), spectrum, signals.clone()]),
        fft_groups: [0, 1].map(|axis: usize| group(&pipelines.fft[axis], &[params.clone(), signals.clone()])),
        texture_groups,
        displacement,
        slope,
        foam,
        pattern_groups,
        foam_pattern,
    }
}

impl PassDesc for OceanSimPass {
    fn name(&self) -> &'static str {
        "ocean_sim"
    }

    fn reads(&self) -> Vec<ResourceId> {
        vec![]
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![self.params_id, self.tiles_id]
    }
}

impl Pass for OceanSimPass {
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
        let shared = Arc::clone(&self.frame);
        let mut frame = shared.lock().expect("ocean frame poisoned");
        *frame = None;
        let continuous = std::mem::take(&mut self.continuous);
        let Some(camera) = crate::camera::active(world) else { return };
        self.time = crate::pass::camera::advance_time(self.time, camera);
        let Some(sea) = ocean::active(world) else {
            self.wind = SeaWind::default();
            return;
        };
        // Also while the sea is out of view: it is as rough as it should be on looking back.
        let wind = self.wind.follow(crate::environment::mean_wind(world), camera.frame_time);
        let (Some(params_buffer), Some(tiles_buffer)) = (ctx.buffers.get(&self.params_id), ctx.buffers.get(&self.tiles_id)) else { return };

        if self.pipelines.is_none() {
            self.pipelines = Some(self.create_pipelines(device));
        }
        let Some(pipelines) = &self.pipelines else { return };
        let detail = {
            let flags = self.debug_flags.read().expect("debug_flags poisoned");
            if flags.view != GBufferView::Lit {
                return;
            }
            WaterDetail::new(flags.water_detail)
        };

        let terrain = world.get_entities::<Terrain>().first().copied();
        let swell = (surf::period(sea.swell_height), sea.swell_direction);
        let current = |shore: &Shore, t: &Terrain| Arc::ptr_eq(&shore.heightfield, &t.heightfield) && shore.origin == t.origin && shore.sea_level == sea.sea_level && shore.swell == swell;
        let stale = match (&self.shore, terrain) {
            (Some(shore), Some(terrain)) => !current(shore, terrain),
            (shore, terrain) => shore.is_some() != terrain.is_some(),
        };
        if stale {
            self.shore = terrain.map(|t| {
                let (size, texels) = ocean::shore_map(t, sea.sea_level);
                let surf = surf::surf_map(t, size, sea.sea_level, swell.0, swell.1);
                let (surf_size, surf_texels) = surf.as_ref().map_or(([1, 1], vec![[0.0; 4]]), |map| (size, map.texels([])));
                let [surf_view, open_surf] = [(); 2].map(|()| shore_texture(device, queue, surf_size, SURF_FORMAT, bytemuck::cast_slice(&surf_texels)));
                Shore {
                    heightfield: Arc::clone(&t.heightfield),
                    origin: t.origin,
                    sea_level: sea.sea_level,
                    size,
                    view: shore_texture(device, queue, size, SHORE_FORMAT, &texels),
                    swell,
                    surf_map: surf.map(Arc::new),
                    surf: surf_view,
                    open_surf,
                    walls: Vec::new(),
                    bending: None,
                }
            });
            self.generation += 1;
        }
        let toward = self.shore.as_ref().and_then(|s| s.surf_map.as_ref()).map(|map| map.toward);
        let shore_uv = terrain.zip(self.shore.as_ref()).map_or([0.0; 4], |(t, shore)| ocean::shore_uv(t, shore.size, &ctx.origin));
        let [shore_view, surf_view] = match &self.shore {
            Some(shore) => [shore.view.clone(), shore.surf.clone()],
            None => self.no_shore.get_or_insert_with(|| [shore_texture(device, queue, [1, 1], SHORE_FORMAT, &[255]), shore_texture(device, queue, [1, 1], SURF_FORMAT, &[0; 16])]).clone(),
        };

        let spectrum = Spectrum::new(sea, wind, toward, detail);
        let (w, h) = ctx.surface_size;
        let far = crate::camera::Camera { far: TILE_FAR, ..camera.clone() };
        let frustum = Frustum::new(far.view_proj_matrix_at(ctx.origin.offset, w as f32 / h as f32));
        let reach = REACH * spectrum.significant_height() * sea.choppiness.max(1.0);
        let tiles = ocean::tiles(camera.eye, &ctx.origin, sea.sea_level, detail.cell, reach, &frustum);
        if tiles.is_empty() {
            return;
        }
        tiles_buffer.write(queue, bytemuck::cast_slice(&tiles));

        let mut continuous = continuous;
        if self.targets.as_ref().is_none_or(|t| (t.size, t.cascades) != (detail.size, detail.cascades)) {
            self.targets = Some(create_targets(device, pipelines, params_buffer.binding(), detail.size, detail.cascades));
            self.built = None;
            self.generation += 1;
            continuous = false;
        }
        let Some(targets) = &self.targets else { return };

        let bands: [[f32; 2]; 4] = std::array::from_fn(|c| if c < detail.cascades as usize { spectrum.band(c) } else { [0.0; 2] });
        let mut calm = [[0.0; 4]; MAX_CALM_AREAS];
        for (slot, area) in calm.iter_mut().zip(&sea.calm) {
            let (x, z) = (area.center[0] - ctx.origin.offset.x, area.center[1] - ctx.origin.offset.z);
            *slot = [x as f32, z as f32, area.radius.max(0.01), area.waves.clamp(0.0, 1.0)];
        }
        let elapsed = (self.time - self.simulated).rem_euclid(crate::pass::camera::TIME_PERIOD);
        self.simulated = self.time;
        let [foam_x, foam_z] = self.foam.origin(&ctx.origin, camera.eye, spectrum.direction);
        let height = spectrum.significant_height();
        // On whole texels, or what stands still would flicker as the camera moves.
        let texel = OBJECTS_SPAN / OBJECTS_SIZE as f32;
        let [center_x, center_z] = [camera.eye.x - ctx.origin.offset.x, camera.eye.z - ctx.origin.offset.z].map(|v| (v as f32 / texel).round() * texel);
        let points = if height > OBJECTS_FROM {
            self.waterlines.points(world, sea.sea_level, camera.eye, f64::from(OBJECTS_SPAN * 0.5), ctx.origin.offset, [spectrum.far[0], spectrum.far[1]])
        } else {
            Vec::new()
        };
        if let Some(shore) = &mut self.shore {
            shore.bend(queue, self.waterlines.walls());
        }
        let params = OceanParams {
            lengths: CASCADE_LENGTHS,
            band_low: bands.map(|b| b[0]),
            band_high: bands.map(|b| b[1]),
            origin_uv: CASCADE_LENGTHS.map(|length| {
                let [x, z] = ocean::origin_uv(&ctx.origin, length);
                let [turned_x, turned_z] = ocean::turned_origin_uv(&ctx.origin, length);
                [x, z, turned_x, turned_z]
            }),
            wind: [spectrum.direction[0], spectrum.direction[1], spectrum.peak, spectrum.alpha],
            swell: spectrum.swell,
            choppiness: sea.choppiness.max(0.0),
            sea_level: sea.sea_level,
            unresolved: spectrum.unresolved_slope(),
            time: self.time,
            size: detail.size,
            cascades: detail.cascades,
            calm_count: sea.calm.len().min(MAX_CALM_AREAS) as u32,
            foam: [foam_x, foam_z, ocean::foam_left(elapsed), spectrum.foam_from()],
            shore: shore_uv,
            carried: spectrum.carried(),
            extinction: ocean::extinction(sea.visibility),
            far: spectrum.far,
            surf: toward.map_or([0.0; 4], |[x, z]| [x, z, height, swell.0]),
            before: [if continuous { self.time - elapsed } else { self.time }, height, 0.0, 0.0],
            objects: if points.is_empty() { [0.0; 4] } else { [1.0 / OBJECTS_SPAN, 0.5 - center_x / OBJECTS_SPAN, 0.5 - center_z / OBJECTS_SPAN, 0.0] },
            calm,
        };
        params_buffer.write(queue, bytemuck::bytes_of(&params));

        let objects = self.objects.get_or_insert_with(|| Objects::new(device));
        if !points.is_empty() {
            queue.write_buffer(&objects.points, 0, bytemuck::cast_slice(&points));
            if objects.group.as_ref().is_none_or(|(generation, _)| *generation != self.generation) {
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("waterline"),
                    layout: &objects.pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: params_buffer.binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(self.shore.as_ref().map_or(&surf_view, |s| &s.open_surf)) },
                    ],
                });
                objects.group = Some((self.generation, group));
            }
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("waterline"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &objects.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&objects.pipeline);
            pass.set_bind_group(0, objects.group.as_ref().map(|(_, group)| group), &[]);
            pass.set_vertex_buffer(0, objects.points.slice(..));
            pass.draw(0..12, 0..points.len() as u32);
        }

        self.current = 1 - self.current;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ocean_sim"), timestamp_writes: None });
        let mut run = |pipeline: &wgpu::ComputePipeline, group: &wgpu::BindGroup, groups: [u32; 3]| {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
        };
        let grid = |size: u32| [size.div_ceil(8), size.div_ceil(8), detail.cascades];
        if self.built.is_none() {
            for (level, group) in targets.pattern_groups.iter().enumerate() {
                let groups = (FOAM_PATTERN_SIZE >> level).div_ceil(8);
                run(&pipelines.foam_pattern, group, [groups, groups, 1]);
            }
        }
        if self.built != Some(spectrum) {
            run(&pipelines.spectrum, &targets.spectrum_group, grid(detail.size));
            self.built = Some(spectrum);
        }
        run(&pipelines.animate, &targets.animate_group, grid(detail.size));
        for (pipeline, group) in pipelines.fft.iter().zip(&targets.fft_groups) {
            run(pipeline, group, [detail.size * detail.size * detail.cascades / LINE, 1, 1]);
        }
        for (level, group) in targets.texture_groups[self.current].iter().enumerate() {
            run(if level == 0 { &pipelines.assemble } else { &pipelines.downsample }, group, grid(detail.size >> level));
        }
        drop(pass);

        let now = &targets.displacement[self.current].view;
        let before = if continuous { &targets.displacement[1 - self.current].view } else { now };
        *frame = Some(OceanFrame {
            // The two orders of the displacement textures, and a first frame's lone one, apart.
            generation: self.generation * 4 + self.current as u64 + 2 * u64::from(!continuous),
            tiles: tiles.len() as u32,
            views: [now.clone(), before.clone(), targets.slope.view.clone(), targets.foam.view.clone(), targets.foam_pattern.view.clone(), shore_view, surf_view, objects.view.clone()],
        });
        self.continuous = true;
    }
}
