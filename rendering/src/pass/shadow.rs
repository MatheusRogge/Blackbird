
use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, RwLock},
};

use bytemuck::{Pod, Zeroable};
use engine_core::{
    entity::EntityKey,
    world::{EntityHandle, World},
};
use ultraviolet::{Mat4, Vec3, Vec4};

use crate::{
    arena::{Batch, GeometryArena, InstanceList, MeshDraw},
    bounds::{Aabb, Frustum},
    camera::Camera,
    debug_flags::RenderDebugFlags,
    graph::{NodeId, RenderGraph},
    light::{
        MAX_SHADOWED_LIGHTS, ShadowCaster, SharedShadowCasters,
        virtual_shadow::{ATLAS_SIZE, DIRTY_GRID, DirtyCells, PAGE_SIZE, PAGES_PER_FACE, SharedPageRequests, TABLE_LEN, VirtualShadows, page_origin},
    },
    mesh::Mesh,
    pass::{
        Pass, PassContext, PassDesc,
        material::albedo_alpha_cutoff,
        mipmap::{MipGenerator, TextureKind},
        shadow_cull::PageCuller,
    },
    resource::{ResourceDescriptor, ResourceId},
    shader::ShaderAsset,
    texture::TextureAsset,
};

/// The cascades a view depth picks between, then the horizon cascade.
pub const NUM_CASCADES: usize = NUM_SPLITS + 1;
const NUM_SPLITS: usize = 4;
pub const SHADOW_MAP_SIZE: u32 = 2048;

const CASCADE_LAMBDA: f32 = 0.75;
const CASCADE_VP_STRIDE: u64 = 256;
/// The far cascade and the horizon cascade reach this many times the shadow distance around the
/// camera.
const FAR_CASCADE_SCALES: [f32; 2] = [4.0, 20.0];
/// Casters smaller than this many texels are left out of the horizon cascade.
const HORIZON_MIN_TEXELS: f32 = 2.0;
/// The far cascades move in steps of this fraction of its radius, redrawn on each.
const FAR_CASCADE_STEPS: f32 = 8.0;
/// Frames between redraws of a far cascade that hasn't moved, to pick up streamed or moved casters.
const FAR_REFRESH_FRAMES: u64 = 60;
/// The fewest frames between redraws of the horizon cascade while the sun or the camera moves.
const HORIZON_MIN_FRAMES: u64 = 8;
const VP_SIZE: u64 = std::mem::size_of::<ShadowView>() as u64;

/// The rain cover map: depth from straight above, which `gbuffer` keeps the weather off covered
/// surfaces with.
const RAIN_COVER_SIZE: u32 = 1024;
/// How far it reaches around the camera (m); everything past it counts as open to the sky.
const RAIN_COVER_RADIUS: f32 = 100.0;

/// One shadow view, at `CASCADE_VP_STRIDE` in the cascade / cube face uniform buffers. Mirrors
/// `LightUniform` in `shadow.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ShadowView {
    view_proj: [[f32; 4]; 4],
    /// w = 0: xyz is the direction light travels (cascades); w = 1: xyz is the light's origin
    /// (cube faces).
    light: [f32; 4],
    /// x: `time`, yzw: the render origin (`ShadowPass::time_origin`).
    time_origin: [f32; 4],
    /// xy: what plants sway by (`environment::sway`); zw: unused.
    wind: [f32; 4],
}

/// Face slots in `LocalShadowParams`: six per shadowed light (spot lights use the first).
pub const LOCAL_SHADOW_FACES: usize = MAX_SHADOWED_LIGHTS * 6;

/// Glass tint maps (`fs_glass` in `shadow.wgsl`), one layer per cascade / cube face: rgb is the
/// transmittance of every blended surface along the light ray, a the depth of the one nearest the
/// light. 16-bit float so that depth keeps its precision. Glass shadows are soft, so they use a
/// lower resolution than the depth maps.
const GLASS_TINT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The local tint atlas has the depth atlas's page layout at 1 / this the resolution.
const LOCAL_TINT_SCALE: u32 = 2;
pub const GLASS_TINT_SIZE: u32 = 1024;
/// Clear value: no tint, and a depth beyond any receiver.
const GLASS_TINT_CLEAR: wgpu::Color = wgpu::Color { r: 1.0, g: 1.0, b: 1.0, a: 1.0e4 };
const GLASS_TINT_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Dst,
        dst_factor: wgpu::BlendFactor::Zero,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Min,
    },
};
/// Cube faces in the order `lighting.wgsl` picks them by dominant axis: +X, −X, +Y, −Y, +Z, −Z.
const CUBE_FACES: [(Vec3, Vec3); 6] = [
    (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, -1.0, 0.0)),
    (Vec3::new(-1.0, 0.0, 0.0), Vec3::new(0.0, -1.0, 0.0)),
    (Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0)),
    (Vec3::new(0.0, -1.0, 0.0), Vec3::new(0.0, 0.0, -1.0)),
    (Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, -1.0, 0.0)),
    (Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, -1.0, 0.0)),
];

/// One local light face: its view-projection and the light its pages are rendered for (identical
/// on every face of a slot). A changed light resets its pages and re-renders its coarsest ones the
/// same frame, so pages and face always agree.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LocalShadowFace {
    pub view_proj: [[f32; 4]; 4],
    /// x: 1 if the face has pages (0: no shadowed light, or a face behind a one-sided light,
    /// unshadowed). yzw unused.
    pub info: [u32; 4],
    /// Shadow origin in world space (xyz), light half size (w).
    pub light: [f32; 4],
    /// Face count (6 cube, 1 spot), tan of half the field of view, near plane, far plane.
    pub shape: [f32; 4],
}

/// Side of the cells (metres) moved meshes' boxes are merged by before lights test them.
const MOVED_MERGE_CELL: f32 = 1.0;

/// The most pages rendered per frame besides the pinned coarse ones, which always render
/// (`RenderDebugFlags::shadow_page_budget` picks how many).
const LOCAL_PAGE_BUDGET: usize = 64;
/// The most pages one frame restores from the static atlas to draw moving casters on.
const LOCAL_OVERLAY_PAGES: usize = 512;
/// Page views (`ShadowView`) one frame can render: every pinned page of every slot, the budget and
/// the moving casters' pages.
const LOCAL_VIEWS: usize = LOCAL_SHADOW_FACES + LOCAL_PAGE_BUDGET + LOCAL_OVERLAY_PAGES;
/// Frames a caster stays still before it rejoins the static atlas, like `bvh_upload`'s.
const SETTLE_FRAMES: u64 = 120;
/// Pages asked for within this many frames get moving casters redrawn; the rest wait until they
/// are asked for again (requests arrive a few frames late, through a ring of readbacks).
const OVERLAY_REQUEST_FRAMES: u64 = 4;
const RESTORE_SHADER: &str = include_str!("shadow_restore.wgsl");

/// Every local light face, slot-major (`slot * 6 + face`). Mirrors `LocalShadowParams` in
/// `lighting.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LocalShadowParams {
    /// x: world size of a screen pixel per metre of view depth, which picks a lookup's mip.
    pub lod: [f32; 4],
    pub faces: [LocalShadowFace; LOCAL_SHADOW_FACES],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct ShadowParams {
    pub view_to_shadow: [[[f32; 4]; 4]; NUM_CASCADES],
    pub cascade_splits: [f32; NUM_SPLITS],
    pub bias: f32,
    pub inv_shadow_map_size: f32,
    pub _pad: [f32; 2],
}

pub struct ShadowOutputs {
    pub shadow_map_id: ResourceId,
    pub shadow_params_id: ResourceId,
    /// Depth32Float `ATLAS_SIZE`² atlas of local light faces (`light::shadow_atlas`).
    pub local_shadow_map_id: ResourceId,
    /// Uniform `LocalShadowParams`.
    pub local_shadow_params_id: ResourceId,
    /// `GLASS_TINT_FORMAT`, `NUM_CASCADES` layers of `GLASS_TINT_SIZE`².
    pub glass_tint_id: ResourceId,
    /// `GLASS_TINT_FORMAT` atlas laid out like the depth atlas, at 1 / `LOCAL_TINT_SCALE` its size.
    pub local_glass_tint_id: ResourceId,
    /// Storage `u32` per virtual page (`virtual_shadow::TABLE_LEN`): physical page + 1, 0 if not
    /// resident.
    pub local_pages_id: ResourceId,
    /// Depth32Float `RAIN_COVER_SIZE`², drawn only while the weather wets or whitens surfaces.
    pub rain_cover_id: ResourceId,
    /// Uniform `ShadowView` the rain cover map was drawn with.
    pub rain_view_id: ResourceId,
}

type AlbedoCache = HashMap<u64, (wgpu::Texture, wgpu::BindGroup)>;

/// Uploads mesh albedo textures (with mips) into bind groups for `shadow.wgsl`'s group 2.
struct AlbedoUpload {
    mips: MipGenerator,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

impl AlbedoUpload {
    /// Uploads the albedo of every mesh in `meshes` that `cache` doesn't hold yet (plus the white
    /// fallback at key 0) as `kind(mesh)`, and drops the ones no mesh uses any more.
    fn sync<'m>(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cache: &mut AlbedoCache,
        meshes: impl Iterator<Item = &'m Mesh>,
        kind: impl Fn(&Mesh) -> TextureKind,
    ) {
        let upload = |asset: &TextureAsset, kind| {
            let (texture, view) = self.mips.upload(device, queue, asset, kind);
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow_albedo_texture"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            });
            (texture, bind_group)
        };
        cache.entry(0).or_insert_with(|| {
            let white = TextureAsset::new(1, 1, vec![255; 4]);
            upload(&white, TextureKind::Linear { alpha_cutoff: None })
        });
        let mut live = HashSet::from([0]);
        for mesh in meshes {
            let Some(texture) = &mesh.albedo_texture else { continue };
            live.insert(texture.id());
            cache.entry(texture.id()).or_insert_with(|| upload(texture, kind(mesh)));
        }
        cache.retain(|key, _| live.contains(key));
    }
}

/// Draws `glass` into one layer of a glass tint map, clearing it first.
#[allow(clippy::too_many_arguments)]
fn draw_glass(
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    (vp_bg, vp_offset): (&wgpu::BindGroup, u32),
    instance_bg: &wgpu::BindGroup,
    instances: &mut InstanceList,
    textures: &AlbedoCache,
    geometry: &GeometryArena,
    glass: &[Caster<'_>],
    view_proj: Mat4,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("shadow_glass_tint"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(GLASS_TINT_CLEAR), store: wgpu::StoreOp::Store },
        })],
        ..Default::default()
    });
    if glass.is_empty() {
        return;
    }
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, vp_bg, &[vp_offset]);
    pass.set_bind_group(1, instance_bg, &[]);
    pass.set_vertex_buffer(0, geometry.vertex_buffer().slice(..));
    pass.set_index_buffer(geometry.index_buffer().slice(..), wgpu::IndexFormat::Uint32);
    for batch in batches(instances, visible(glass, &Frustum::new(view_proj))) {
        let Some((_, texture_bg)) = textures.get(&batch.key).or(textures.get(&0)) else {
            continue;
        };
        pass.set_bind_group(2, texture_bg, &[]);
        pass.draw_indexed(batch.indices, batch.base_vertex, batch.instances);
    }
}

pub struct ShadowPass {
    node_id: Option<NodeId>,
    shader: ShaderAsset,
    pipeline: Option<wgpu::RenderPipeline>,
    /// Unculled pipeline that discards cut-out texels, for `Mesh::is_masked` meshes.
    masked_pipeline: Option<wgpu::RenderPipeline>,
    albedo: Option<AlbedoUpload>,
    /// Albedo textures of masked meshes (alpha only), keyed by `TextureAsset::id`; key 0 is white.
    masked_textures: AlbedoCache,
    /// Tints blended meshes into the glass tint maps, unculled, multiplying (see `GLASS_TINT_BLEND`).
    glass_pipeline: Option<wgpu::RenderPipeline>,
    /// Albedo textures of blended meshes (sRGB color), keyed like `masked_textures`.
    glass_textures: AlbedoCache,
    bgl: Option<wgpu::BindGroupLayout>,
    instance_layout: Option<wgpu::BindGroupLayout>,
    /// Keyed by (geometry generation, instance list generation).
    instance_bind_group: Option<((u64, u64), wgpu::BindGroup)>,
    /// Every view's instanced draws this frame (cascades, local faces, glass tint), but the
    /// local pages' opaque ones, which `culler` makes on the GPU.
    instances: InstanceList,
    culler: Option<PageCuller>,
    /// Culls the moving opaque casters against every page they're redrawn on.
    overlay_culler: Option<PageCuller>,
    /// Moving masked casters' draws over the local pages they touch, sized once they're known.
    overlay_instances: InstanceList,
    /// Keyed by (geometry generation, overlay instance list generation).
    overlay_bind_group: Option<((u64, u64), wgpu::BindGroup)>,
    /// Writes a static atlas page's depth into the live atlas (`shadow_restore.wgsl`).
    restore_pipeline: Option<(wgpu::RenderPipeline, wgpu::BindGroupLayout)>,
    /// Keyed by the static atlas view's address.
    restore_bind_group: Option<(usize, wgpu::BindGroup)>,

    shadow_map_id: ResourceId,
    shadow_params_id: ResourceId,
    cascade_vp_id: ResourceId,

    cascade_views: Vec<wgpu::TextureView>,
    glass_tint_id: ResourceId,
    glass_tint_views: Vec<wgpu::TextureView>,
    cascade_bind_group: Option<wgpu::BindGroup>,

    /// Read only to run after `light_upload`, which fills `casters` this frame.
    shadowed_buffer_id: ResourceId,
    casters: SharedShadowCasters,
    local_map_id: ResourceId,
    /// The local pages with still casters only, which moving ones are drawn over each frame.
    local_static_map_id: ResourceId,
    local_params_id: ResourceId,
    local_vp_id: ResourceId,
    local_glass_tint_id: ResourceId,
    local_pages_id: ResourceId,
    virtual_shadows: VirtualShadows,
    /// The latest page requests from `pass::shadow_pages`, taken once applied.
    page_requests: SharedPageRequests,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,
    local_bind_group: Option<wgpu::BindGroup>,
    /// Unculled, depth-biased variants of the two pipelines: cube faces see both sides of walls.
    local_pipeline: Option<wgpu::RenderPipeline>,
    local_masked_pipeline: Option<wgpu::RenderPipeline>,
    /// Clear one atlas tile (`vs_clear`): far depth, and the glass tint clear value.
    clear_depth_pipeline: Option<wgpu::RenderPipeline>,
    clear_tint_pipeline: Option<wgpu::RenderPipeline>,
    /// What each slot's pages are rendered for.
    rendered: [Option<ShadowCaster>; MAX_SHADOWED_LIGHTS],
    /// Every caster's transform and world bounds last frame, to find what moved, and the frame it
    /// was last seen.
    last_casters: HashMap<EntityKey, (ultraviolet::DMat4, Aabb, u64)>,
    /// When each moving caster last moved; one still for `SETTLE_FRAMES` leaves.
    last_moved: HashMap<EntityKey, u64>,
    /// Pages moving casters changed under while nobody was looking them up: redrawn once asked for.
    overlay_stale: HashSet<u16>,
    last_generation: u64,
    frame: u64,
    /// `CameraUniform::time.x`, kept in step (`camera::advance_time`) for the wind.
    time: f32,
    /// `environment::sway` this frame.
    wind: [f32; 4],
    local_params: LocalShadowParams,
    /// The last cascade while the scene reaches past the shadow distance: what it was drawn for,
    /// its view-projection and the frame it was drawn on.
    far_cascades: [Option<(FarKey, Mat4, u64)>; FAR_CASCADE_SCALES.len()],
    rain_cover_id: ResourceId,
    rain_view_id: ResourceId,
    rain_bind_group: Option<wgpu::BindGroup>,
    /// What the rain cover map was drawn for, and the frame it was drawn on.
    rain_cover: Option<(FarKey, u64)>,
}

/// What the far cascade's and the rain cover's maps depend on, but for the casters.
#[derive(Clone, Copy, PartialEq)]
struct FarKey {
    cell: [i32; 2],
    dir: Vec3,
    origin: ultraviolet::DVec3,
    radius: f32,
}

/// Key of a mesh's albedo texture in `ShadowPass::masked_textures`: its `TextureAsset::id`, 0 for none.
fn albedo_key(mesh: &Mesh) -> u64 {
    mesh.albedo_texture.as_ref().map_or(0, |t| t.id())
}

impl ShadowPass {
    fn time_origin(time: f32, ctx: &PassContext<'_>) -> [f32; 4] {
        let o = crate::origin::vec3(ctx.origin.offset);
        [time, o.x, o.y, o.z]
    }

    pub fn new(
        graph: &mut RenderGraph,
        shader: ShaderAsset,
        shadowed_buffer_id: ResourceId,
        casters: SharedShadowCasters,
        page_requests: SharedPageRequests,
    ) -> (Self, ShadowOutputs) {
        let shadow_map_id = graph.alloc_resource_id(ResourceDescriptor::FixedTexture {
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: NUM_CASCADES as u32,
            },
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        });

        let shadow_params_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: std::mem::size_of::<ShadowParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let cascade_vp_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: CASCADE_VP_STRIDE * NUM_CASCADES as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let local_atlas = || ResourceDescriptor::FixedTexture {
            size: wgpu::Extent3d { width: ATLAS_SIZE, height: ATLAS_SIZE, depth_or_array_layers: 1 },
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        };
        let local_map_id = graph.alloc_resource_id(local_atlas());
        let local_static_map_id = graph.alloc_resource_id(local_atlas());

        let local_params_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: std::mem::size_of::<LocalShadowParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let local_vp_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: CASCADE_VP_STRIDE * LOCAL_VIEWS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let tint_map = |size, layers| ResourceDescriptor::FixedTexture {
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: layers },
            format: GLASS_TINT_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        };
        let glass_tint_id = graph.alloc_resource_id(tint_map(GLASS_TINT_SIZE, NUM_CASCADES as u32));
        let local_glass_tint_id = graph.alloc_resource_id(tint_map(ATLAS_SIZE / LOCAL_TINT_SCALE, 1));
        let local_pages_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: (TABLE_LEN * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let rain_cover_id = graph.alloc_resource_id(ResourceDescriptor::FixedTexture {
            size: wgpu::Extent3d { width: RAIN_COVER_SIZE, height: RAIN_COVER_SIZE, depth_or_array_layers: 1 },
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        });
        let rain_view_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: VP_SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let outputs = ShadowOutputs {
            shadow_map_id,
            shadow_params_id,
            local_shadow_map_id: local_map_id,
            local_shadow_params_id: local_params_id,
            glass_tint_id,
            local_glass_tint_id,
            local_pages_id,
            rain_cover_id,
            rain_view_id,
        };

        (
            Self {
                node_id: None,
                shader,
                pipeline: None,
                masked_pipeline: None,
                albedo: None,
                masked_textures: HashMap::new(),
                glass_pipeline: None,
                glass_textures: HashMap::new(),
                bgl: None,
                instance_layout: None,
                instance_bind_group: None,
                instances: InstanceList::default(),
                culler: None,
                overlay_culler: None,
                overlay_instances: InstanceList::default(),
                overlay_bind_group: None,
                restore_pipeline: None,
                restore_bind_group: None,
                shadow_map_id,
                shadow_params_id,
                cascade_vp_id,
                cascade_views: Vec::new(),
                glass_tint_id,
                glass_tint_views: Vec::new(),
                cascade_bind_group: None,
                shadowed_buffer_id,
                casters,
                local_map_id,
                local_static_map_id,
                local_params_id,
                local_vp_id,
                local_glass_tint_id,
                local_pages_id,
                virtual_shadows: VirtualShadows::default(),
                page_requests,
                debug_flags: graph.debug_flags_arc(),
                local_bind_group: None,
                local_pipeline: None,
                local_masked_pipeline: None,
                clear_depth_pipeline: None,
                clear_tint_pipeline: None,
                rendered: [None; MAX_SHADOWED_LIGHTS],
                last_casters: HashMap::new(),
                last_moved: HashMap::new(),
                overlay_stale: HashSet::new(),
                last_generation: 0,
                frame: 0,
                time: 0.0,
                wind: [0.0; 4],
                local_params: LocalShadowParams::zeroed(),
                far_cascades: [None, None],
                rain_cover_id,
                rain_view_id,
                rain_bind_group: None,
                rain_cover: None,
            },
            outputs,
        )
    }
}

impl ShadowPass {
    /// Draws the rain cover map while the weather wets or whitens surfaces: again when the camera
    /// moves a step, and every `FAR_REFRESH_FRAMES` for streamed or moved casters. Moving casters
    /// stay out, or they would leave their dry patch behind between redraws, and so do plants.
    fn render_rain_cover(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        ctx: &PassContext<'_>,
        world: &World,
        eye: Vec3,
        casters: [&[Caster<'_>]; 3],
    ) {
        // `particle_sim` stops the rain and snow with it too.
        if crate::environment::wetness(world) == [0.0; 2]
            && crate::environment::snow_cover(world) == [0.0; 2]
            && crate::environment::rain(world, eye.y).is_none()
        {
            return;
        }
        let dir = -Vec3::unit_y();
        let view = Mat4::look_at(Vec3::zero(), dir, Vec3::unit_x());
        let (cell, square) = far_square(&view, eye, RAIN_COVER_RADIUS);
        let key = FarKey { cell, dir, origin: ctx.origin.offset, radius: RAIN_COVER_RADIUS };
        if self.rain_cover.is_some_and(|(k, drawn)| k == key && self.frame.saturating_sub(drawn) < FAR_REFRESH_FRAMES) {
            return;
        }
        let (Some(&target), Some(&view_buf), Some(bind_group), Some((_, instance_bg)), Some(pipeline), Some(masked_pipeline)) = (
            ctx.views.get(&self.rain_cover_id),
            ctx.buffers.get(&self.rain_view_id),
            &self.rain_bind_group,
            &self.instance_bind_group,
            &self.local_pipeline,
            &self.local_masked_pipeline,
        ) else {
            return;
        };
        self.rain_cover = Some((key, self.frame));

        let offset = ctx.origin.offset_f32();
        let covers = |c: &&Caster<'_>| !c.sways && !c.bounds.is_empty() && !self.last_moved.contains_key(&c.id);
        let [opaque, masked, glass] = casters.map(|list| list.iter().filter(covers).collect::<Vec<_>>());
        let bounds: Vec<Aabb> = opaque
            .iter()
            .chain(&masked)
            .chain(&glass)
            .map(|c| Aabb { min: c.bounds.min - offset, max: c.bounds.max - offset })
            .collect();
        let (n, f) = depth_range(&bounds, &view, square).unwrap_or((0.0, 1.0));
        let vp = ortho_rh_wgpu(square[0], square[1], square[2], square[3], n, f) * view;
        let uniform = ShadowView {
            view_proj: vp.into(),
            light: [dir.x, dir.y, dir.z, 0.0],
            time_origin: Self::time_origin(self.time, ctx),
            wind: self.wind,
        };
        view_buf.write(queue, bytemuck::bytes_of(&uniform));

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rain_cover"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: target,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_bind_group(0, bind_group, &[0]);
        pass.set_bind_group(1, instance_bg, &[]);
        pass.set_vertex_buffer(0, ctx.geometry.vertex_buffer().slice(..));
        pass.set_index_buffer(ctx.geometry.index_buffer().slice(..), wgpu::IndexFormat::Uint32);
        let frustum = Frustum::new(ctx.origin.world_view_proj(vp));
        pass.set_pipeline(pipeline);
        for batch in batches(&mut self.instances, visible(opaque.into_iter().chain(glass), &frustum)) {
            pass.draw_indexed(batch.indices, batch.base_vertex, batch.instances);
        }
        pass.set_pipeline(masked_pipeline);
        for batch in batches(&mut self.instances, visible(masked, &frustum)) {
            let Some((_, texture_bg)) = self.masked_textures.get(&batch.key).or(self.masked_textures.get(&0)) else {
                continue;
            };
            pass.set_bind_group(2, texture_bg, &[]);
            pass.draw_indexed(batch.indices, batch.base_vertex, batch.instances);
        }
    }

    /// Local light shadows as virtual shadow maps (`light::virtual_shadow`): resets the pages of
    /// slots whose light, or whose geometry in range, changed; applies the latest page requests
    /// (`pass::shadow_pages`); renders pending pages, all pinned coarse pages plus up to
    /// `LOCAL_PAGE_BUDGET` others, into their physical pages; and uploads the faces and the
    /// changed parts of the page table.
    #[allow(clippy::too_many_arguments)]
    fn render_local_shadows(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        ctx: &PassContext<'_>,
        opaque: &[Caster<'_>],
        masked: &[Caster<'_>],
        glass: &[Caster<'_>],
        pixel_per_depth: f32,
    ) {
        let offset = ctx.origin.offset_f32();
        let (Some(&vp_buf), Some(&params_buf), Some(&table_buf)) = (
            ctx.buffers.get(&self.local_vp_id),
            ctx.buffers.get(&self.local_params_id),
            ctx.buffers.get(&self.local_pages_id),
        ) else {
            return;
        };
        let (Some(&depth_view), Some(&static_view), Some(&tint_view)) = (
            ctx.views.get(&self.local_map_id),
            ctx.views.get(&self.local_static_map_id),
            ctx.views.get(&self.local_glass_tint_id),
        ) else {
            return;
        };
        let (
            Some(pipeline),
            Some(masked_pipeline),
            Some(glass_pipeline),
            Some(clear_depth),
            Some(clear_tint),
            Some(bind_group),
            Some((_, instance_bg)),
            Some(instance_layout),
            Some(culler),
            Some(overlay_culler),
            Some((restore_pipeline, restore_layout)),
        ) = (
            &self.local_pipeline,
            &self.local_masked_pipeline,
            &self.glass_pipeline,
            &self.clear_depth_pipeline,
            &self.clear_tint_pipeline,
            &self.local_bind_group,
            &self.instance_bind_group,
            &self.instance_layout,
            &mut self.culler,
            &mut self.overlay_culler,
            &self.restore_pipeline,
        )
        else {
            return;
        };
        let time_origin = Self::time_origin(self.time, ctx);

        // Still casters live in the static atlas, whose pages re-render only under one that appears,
        // goes, starts moving or settles. A moving one (moved within `SETTLE_FRAMES`) is drawn
        // every frame over the pages it touches now and touched last frame, each restored from the
        // static atlas first, so its shadow keeps up without re-rendering what stands still.
        // Re-rendering every page under a moving mesh instead left Osaka's ~500 such pages taking
        // turns, a walker's shadow updating every ~8 frames.
        let frame = self.frame + 1;
        let mut static_changes = Vec::new();
        let mut moving_changes = Vec::new();
        let can_move = opaque.iter().chain(masked).map(|c| (c, true));
        for (caster, can_move) in can_move.chain(glass.iter().map(|c| (c, false))) {
            let last_moved = self.last_moved.get(&caster.id).copied();
            let last = self.last_casters.entry(caster.id).or_insert((caster.transform, Aabb::empty(), 0));
            let (transform, old, seen) = (last.0, last.1, last.2);
            *last = (caster.transform, caster.bounds, frame);
            match seen {
                0 => static_changes.push(caster.bounds),
                // A skinned mesh moves without its transform changing, but its bounds follow it.
                _ if transform == caster.transform && old == caster.bounds => {
                    if last_moved.is_some_and(|f| frame - f >= SETTLE_FRAMES) {
                        self.last_moved.remove(&caster.id);
                        static_changes.push(caster.bounds);
                    }
                }
                _ if can_move => {
                    if last_moved.is_some() {
                        moving_changes.push(old.union(&caster.bounds));
                    } else {
                        static_changes.push(old);
                        moving_changes.push(caster.bounds);
                    }
                    self.last_moved.insert(caster.id, frame);
                }
                _ => static_changes.push(old.union(&caster.bounds)),
            }
        }
        let seen = opaque.len() + masked.len() + glass.len();
        if self.last_casters.len() > seen {
            let last_moved = &mut self.last_moved;
            self.last_casters.retain(|id, &mut (_, old, seen)| {
                if seen == frame {
                    return true;
                }
                if last_moved.remove(id).is_some() { moving_changes.push(old) } else { static_changes.push(old) }
                false
            });
        }
        let static_changes = merge_by_cell(static_changes);
        let moving_changes = merge_by_cell(moving_changes);
        let is_moving = |c: &&Caster<'_>| self.last_moved.contains_key(&c.id);
        let (opaque_moving, opaque_still): (Vec<&Caster<'_>>, Vec<&Caster<'_>>) = opaque.iter().partition(is_moving);
        let (masked_moving, masked_still): (Vec<&Caster<'_>>, Vec<&Caster<'_>>) = masked.iter().partition(is_moving);
        let rebuilt = std::mem::replace(&mut self.last_generation, ctx.geometry.generation()) != ctx.geometry.generation();

        self.frame = frame;
        let mut dirty = HashMap::new();
        let mut moving_dirty = HashMap::new();
        let casters = *self.casters.lock().expect("shadow_casters poisoned");
        for (slot, caster) in casters.iter().enumerate() {
            let Some(caster) = caster else {
                if self.rendered[slot].take().is_some() {
                    self.virtual_shadows.release_slot(slot);
                }
                continue;
            };
            if rebuilt || !self.rendered[slot].is_some_and(|r| r.renders_like(caster)) {
                self.virtual_shadows.reset_slot(slot, caster.faces_enabled(), self.frame);
            } else {
                dirty_cells(&mut dirty, slot, caster, &static_changes);
                dirty_cells(&mut moving_dirty, slot, caster, &moving_changes);
            }
            self.rendered[slot] = Some(*caster);
        }
        if !dirty.is_empty() {
            let _s = engine_core::profiling::scope("invalidate");
            self.virtual_shadows.invalidate(&dirty);
        }
        if let Some(mask) = self.page_requests.lock().expect("page requests poisoned").take() {
            let bias = self.rendered.map(|caster| caster.map_or(0, |c| c.page_bias()));
            let _s = engine_core::profiling::scope("request");
            self.virtual_shadows.request(&mask, self.frame, &bias);
        }

        self.local_params.lod = [pixel_per_depth, 0.0, 0.0, 0.0];
        for (slot, rendered) in self.rendered.iter().enumerate() {
            for face in 0..6 {
                let index = slot * 6 + face;
                let Some(caster) = rendered else {
                    self.local_params.faces[index] = LocalShadowFace::zeroed();
                    continue;
                };
                let (near, far) = caster.planes();
                let tan_half_fov = caster.spot.map_or(1.0, |s| s.tan_half_fov);
                let cols = face_view_proj(caster, face, offset).cols;
                let light = caster.origin - offset;
                self.local_params.faces[index] = LocalShadowFace {
                    view_proj: [cols[0].into(), cols[1].into(), cols[2].into(), cols[3].into()],
                    info: [u32::from(self.virtual_shadows.face_enabled(index as u32)), 0, 0, 0],
                    light: [light.x, light.y, light.z, caster.half_size],
                    shape: [caster.faces() as f32, tan_half_fov, near, far],
                };
            }
        }
        params_buf.write(queue, bytemuck::bytes_of(&self.local_params));

        let budget = self.debug_flags.read().expect("debug_flags poisoned").shadow_page_budget;
        let mut jobs = {
            let _s = engine_core::profiling::scope("pending");
            self.virtual_shadows.pending(budget.min(LOCAL_PAGE_BUDGET))
        };
        jobs.truncate(LOCAL_SHADOW_FACES + LOCAL_PAGE_BUDGET);
        // Pages rendered into the static atlas this frame come first; every page gets the moving
        // casters drawn over its restored static map.
        let static_jobs = jobs.len();
        if !moving_dirty.is_empty() || !self.overlay_stale.is_empty() {
            let rendering: HashSet<u16> = jobs.iter().map(|&(_, page)| page).collect();
            let mut overlay = self.virtual_shadows.mapped_under(&moving_dirty);
            for page in &rendering {
                self.overlay_stale.remove(page);
            }
            self.overlay_stale.extend(overlay.iter().map(|&(_, page)| page).filter(|page| !rendering.contains(page)));
            let since = frame.saturating_sub(OVERLAY_REQUEST_FRAMES);
            overlay = self.virtual_shadows.mapped_pages(&self.overlay_stale);
            overlay.retain(|&(_, page)| self.virtual_shadows.requested_since(page, since));
            // Coarser pages cover more of the light; they go first if there are too many.
            overlay.sort_by_key(|(key, _)| std::cmp::Reverse(key.mip));
            overlay.truncate(LOCAL_VIEWS - static_jobs);
            for (_, page) in &overlay {
                self.overlay_stale.remove(page);
            }
            jobs.extend(overlay);
        }
        // (physical page, view-projection, uniform offset, face) of every page to render this frame.
        let mut pages: Vec<(u16, Mat4, u32, u32)> = Vec::with_capacity(jobs.len());
        let mut static_count = 0;
        for (i, &(key, page)) in jobs.iter().enumerate() {
            let slot = key.face as usize / 6;
            let Some(caster) = self.rendered[slot] else { continue };
            // World positions for culling, origin-relative ones for the GPU.
            let vp = key.view_proj(face_view_proj(&caster, key.face as usize % 6, Vec3::zero()));
            let cols = key.view_proj(face_view_proj(&caster, key.face as usize % 6, offset)).cols;
            let light = caster.origin - offset;
            let view = ShadowView {
                view_proj: [cols[0].into(), cols[1].into(), cols[2].into(), cols[3].into()],
                light: [light.x, light.y, light.z, 1.0],
                time_origin,
                wind: self.wind,
            };
            let offset = CASCADE_VP_STRIDE * i as u64;
            vp_buf.write_at(queue, offset, bytemuck::bytes_of(&view));
            pages.push((page, vp, offset as u32, key.face));
            static_count += usize::from(i < static_jobs);
        }
        // A page's view lies inside its face's, so pages test only what their face sees.
        let mut face_masked: HashMap<u32, Vec<&Caster<'_>>> = HashMap::new();
        for &(.., face) in &pages[..static_count] {
            face_masked.entry(face).or_insert_with(|| {
                let Some(caster) = self.rendered[face as usize / 6] else { return Vec::new() };
                let frustum = Frustum::new(face_view_proj(&caster, face as usize % 6, Vec3::zero()));
                masked_still.iter().copied().filter(|c| !frustum.excludes(&c.bounds)).collect()
            });
        }
        let frusta: Vec<Frustum> = pages.iter().map(|&(_, vp, ..)| Frustum::new(vp)).collect();
        culler.cull(device, queue, encoder, opaque_still.iter().map(|c| (c.bounds, c.draw)), &frusta[..static_count]);
        overlay_culler.cull(device, queue, encoder, opaque_moving.iter().map(|c| (c.bounds, c.draw)), &frusta);
        let culled_bg = |culler: &PageCuller| {
            culler.instance_ids().map(|ids| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("shadow_culled_instances"),
                    layout: instance_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: ctx.geometry.instance_buffer().as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: ids.as_entire_binding() },
                    ],
                })
            })
        };
        let (overlay_culled_bg, culled_bg) = (culled_bg(overlay_culler), culled_bg(culler));

        self.overlay_instances.begin(device, masked_moving.len() * pages.len());
        let generation = (ctx.geometry.generation(), self.overlay_instances.generation());
        if self.overlay_bind_group.as_ref().is_none_or(|(g, _)| *g != generation)
            && let Some(ids) = self.overlay_instances.buffer()
        {
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow_overlay_instances"),
                layout: instance_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ctx.geometry.instance_buffer().as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: ids.as_entire_binding() },
                ],
            });
            self.overlay_bind_group = Some((generation, bind_group));
        }
        let key = std::ptr::from_ref(static_view) as usize;
        if self.restore_bind_group.as_ref().is_none_or(|(k, _)| *k != key) {
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow_restore"),
                layout: restore_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(static_view) }],
            });
            self.restore_bind_group = Some((key, bind_group));
        }
        let (Some((_, overlay_bg)), Some((_, restore_bg))) = (&self.overlay_bind_group, &self.restore_bind_group) else {
            return;
        };

        if !pages.is_empty() {
            let viewport = |pass: &mut wgpu::RenderPass<'_>, page: u16| {
                let (x, y) = page_origin(page);
                pass.set_viewport(x as f32, y as f32, PAGE_SIZE as f32, PAGE_SIZE as f32, 0.0, 1.0);
                pass.set_scissor_rect(x, y, PAGE_SIZE, PAGE_SIZE);
            };
            let tint_viewport = |pass: &mut wgpu::RenderPass<'_>, page: u16| {
                let (x, y) = page_origin(page);
                let (x, y, size) = (x / LOCAL_TINT_SCALE, y / LOCAL_TINT_SCALE, PAGE_SIZE / LOCAL_TINT_SCALE);
                pass.set_viewport(x as f32, y as f32, size as f32, size as f32, 0.0, 1.0);
                pass.set_scissor_rect(x, y, size, size);
            };
            let depth_pass = |encoder: &mut wgpu::CommandEncoder, label, view| {
                encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(label),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                })
                .forget_lifetime()
            };
            let draw_masked = |pass: &mut wgpu::RenderPass<'_>, instances: &mut InstanceList, casters: &[&Caster<'_>], frustum: &Frustum| {
                let mut current_texture = None;
                for batch in batches(instances, visible(casters.iter().copied(), frustum)) {
                    if current_texture != Some(batch.key) {
                        let Some((_, texture_bg)) = self.masked_textures.get(&batch.key).or(self.masked_textures.get(&0)) else {
                            continue;
                        };
                        pass.set_bind_group(2, texture_bg, &[]);
                        current_texture = Some(batch.key);
                    }
                    pass.draw_indexed(batch.indices, batch.base_vertex, batch.instances);
                }
            };

            // Still casters into the static atlas.
            let mut pass = depth_pass(encoder, "shadow_local_static", static_view);
            for (i, &(page, _, offset, face)) in pages[..static_count].iter().enumerate() {
                viewport(&mut pass, page);
                pass.set_pipeline(clear_depth);
                pass.draw(0..3, 0..1);

                pass.set_vertex_buffer(0, ctx.geometry.vertex_buffer().slice(..));
                pass.set_index_buffer(ctx.geometry.index_buffer().slice(..), wgpu::IndexFormat::Uint32);
                if let Some(culled_bg) = &culled_bg {
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, bind_group, &[offset]);
                    pass.set_bind_group(1, culled_bg, &[]);
                    culler.draw(&mut pass, i);
                }

                let face_masked = &face_masked[&face];
                if face_masked.is_empty() {
                    continue;
                }
                pass.set_pipeline(masked_pipeline);
                pass.set_bind_group(0, bind_group, &[offset]);
                pass.set_bind_group(1, instance_bg, &[]);
                draw_masked(&mut pass, &mut self.instances, face_masked, &frusta[i]);
            }
            drop(pass);

            // The live atlas: each page's static map, then the moving casters over it.
            let mut pass = depth_pass(encoder, "shadow_local_pages", depth_view);
            for (i, &(page, _, offset, _)) in pages.iter().enumerate() {
                viewport(&mut pass, page);
                pass.set_pipeline(restore_pipeline);
                pass.set_bind_group(0, restore_bg, &[]);
                pass.draw(0..3, 0..1);
                if opaque_moving.is_empty() && masked_moving.is_empty() {
                    continue;
                }
                pass.set_vertex_buffer(0, ctx.geometry.vertex_buffer().slice(..));
                pass.set_index_buffer(ctx.geometry.index_buffer().slice(..), wgpu::IndexFormat::Uint32);
                if let Some(overlay_culled_bg) = &overlay_culled_bg {
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, bind_group, &[offset]);
                    pass.set_bind_group(1, overlay_culled_bg, &[]);
                    overlay_culler.draw(&mut pass, i);
                }
                if masked_moving.is_empty() {
                    continue;
                }
                pass.set_pipeline(masked_pipeline);
                pass.set_bind_group(0, bind_group, &[offset]);
                pass.set_bind_group(1, overlay_bg, &[]);
                draw_masked(&mut pass, &mut self.overlay_instances, &masked_moving, &frusta[i]);
            }
            drop(pass);

            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow_local_glass_tint"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: tint_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            for &(page, vp, offset, _) in &pages[..static_count] {
                tint_viewport(&mut pass, page);
                pass.set_pipeline(clear_tint);
                pass.draw(0..3, 0..1);
                if glass.is_empty() {
                    continue;
                }
                pass.set_pipeline(glass_pipeline);
                pass.set_bind_group(0, bind_group, &[offset]);
                pass.set_bind_group(1, instance_bg, &[]);
                pass.set_vertex_buffer(0, ctx.geometry.vertex_buffer().slice(..));
                pass.set_index_buffer(ctx.geometry.index_buffer().slice(..), wgpu::IndexFormat::Uint32);
                for batch in batches(&mut self.instances, visible(glass, &Frustum::new(vp))) {
                    let Some((_, texture_bg)) = self.glass_textures.get(&batch.key).or(self.glass_textures.get(&0)) else {
                        continue;
                    };
                    pass.set_bind_group(2, texture_bg, &[]);
                    pass.draw_indexed(batch.indices, batch.base_vertex, batch.instances);
                }
            }
        }
        self.overlay_instances.finish(queue);
        for &(page, ..) in &pages[..static_count] {
            self.virtual_shadows.rendered(page, self.frame);
        }

        for face in self.virtual_shadows.take_dirty_faces() {
            let range = face as usize * PAGES_PER_FACE as usize..(face as usize + 1) * PAGES_PER_FACE as usize;
            let offset = range.start as u64 * 4;
            table_buf.write_at(queue, offset, bytemuck::cast_slice(&self.virtual_shadows.table()[range]));
        }
    }
}

/// `boxes` merged by the `MOVED_MERGE_CELL` their centre falls in, so each light projects tens of
/// boxes, not the hundreds of meshes (curtain joints, pedestrians' parts) that changed.
fn merge_by_cell(boxes: Vec<Aabb>) -> Vec<Aabb> {
    let mut merged: HashMap<[i32; 3], Aabb> = HashMap::new();
    for b in boxes.into_iter().filter(|b| !b.is_empty()) {
        let c = (b.min + b.max) * (0.5 / MOVED_MERGE_CELL);
        merged.entry([c.x.floor() as i32, c.y.floor() as i32, c.z.floor() as i32]).and_modify(|m| *m = m.union(&b)).or_insert(b);
    }
    merged.into_values().collect()
}

/// Adds to `dirty` the cells of `slot`'s faces that `moved` (world boxes of meshes that moved)
/// project onto, for `VirtualShadows::invalidate`.
fn dirty_cells(dirty: &mut HashMap<u32, DirtyCells>, slot: usize, caster: &ShadowCaster, moved: &[Aabb]) {
    let reach = caster.range * caster.range;
    let in_range: Vec<&Aabb> = moved
        .iter()
        .filter(|b| {
            let gap = Vec3::zero().max_by_component(b.min - caster.origin).max_by_component(caster.origin - b.max);
            gap.mag_sq() <= reach
        })
        .collect();
    if in_range.is_empty() {
        return;
    }
    let enabled = caster.faces_enabled();
    for face in (0..caster.faces()).filter(|&f| enabled[f]) {
        let view_proj = face_view_proj(caster, face, Vec3::zero());
        let frustum = Frustum::new(view_proj);
        let mut cells: DirtyCells = [false; (DIRTY_GRID * DIRTY_GRID) as usize];
        let mut any = false;
        let cols = view_proj.cols;
        for b in in_range.iter().filter(|b| !frustum.excludes(b)) {
            let (mut lo, mut hi) = ([1.0f32; 2], [0.0f32; 2]);
            // The corners' clip positions from the min corner's and the projected edges.
            let base = view_proj * Vec4::new(b.min.x, b.min.y, b.min.z, 1.0);
            let size = b.max - b.min;
            let edges = [cols[0] * size.x, cols[1] * size.y, cols[2] * size.z];
            for corner in 0..8 {
                let mut clip = base;
                for (axis, edge) in edges.iter().enumerate() {
                    if corner & (1 << axis) != 0 {
                        clip += *edge;
                    }
                }
                if clip.w <= 1e-4 {
                    // Reaches behind the light: it may cover any part of the face.
                    (lo, hi) = ([0.0; 2], [1.0; 2]);
                    break;
                }
                let uv = [(clip.x / clip.w + 1.0) * 0.5, (1.0 - clip.y / clip.w) * 0.5];
                for i in 0..2 {
                    lo[i] = lo[i].min(uv[i]);
                    hi[i] = hi[i].max(uv[i]);
                }
            }
            let cell = |t: f32| ((t * DIRTY_GRID as f32) as i32).clamp(0, DIRTY_GRID as i32 - 1) as usize;
            for y in cell(lo[1])..=cell(hi[1]) {
                for x in cell(lo[0])..=cell(hi[0]) {
                    cells[y * DIRTY_GRID as usize + x] = true;
                }
            }
            any = true;
        }
        if any {
            dirty.insert((slot * 6 + face) as u32, cells);
        }
    }
}

/// View-projection of `face` of `caster` (a spot's single face, or a cube face), of positions
/// relative to `origin` (zero for world positions).
fn face_view_proj(caster: &ShadowCaster, face: usize, origin: Vec3) -> Mat4 {
    let (near, far) = caster.planes();
    let eye = caster.origin - origin;
    match caster.spot {
        Some(spot) => {
            let fov = 2.0 * spot.tan_half_fov.atan();
            let up = if spot.direction.y.abs() > 0.99 { Vec3::unit_x() } else { Vec3::unit_y() };
            ultraviolet::projection::perspective_wgpu_dx(fov, 1.0, near, far)
                * Mat4::look_at(eye, eye + spot.direction, up)
        }
        None => {
            let (dir, up) = CUBE_FACES[face];
            ultraviolet::projection::perspective_wgpu_dx(std::f32::consts::FRAC_PI_2, 1.0, near, far)
                * Mat4::look_at(eye, eye + dir, up)
        }
    }
}

/// `draws` as instanced draws: meshes sharing geometry and `key` are one.
fn batches<'d>(instances: &mut InstanceList, draws: impl Iterator<Item = (u64, &'d MeshDraw)>) -> Vec<Batch<u64>> {
    instances.batch(draws.map(|(key, draw)| (key, 0.0, draw)).collect())
}

/// A mesh with geometry as the shadow maps see it this frame. Its world bounds are computed once
/// and tested against every view's planes: projecting each mesh's corners for every rendered page
/// (Osaka animated: 229 pages × 1600 meshes) was most of the pass's CPU time.
struct Caster<'d> {
    id: EntityKey,
    bounds: Aabb,
    draw: &'d MeshDraw,
    /// The albedo texture (`albedo_key`) for masked meshes and glass, 0 for opaque ones.
    key: u64,
    transform: ultraviolet::DMat4,
    /// Plants (`MaterialFactors::wind`).
    sways: bool,
}

impl<'d> Caster<'d> {
    fn new(handle: &EntityHandle<'_, Mesh>, geometry: &'d GeometryArena, textured: bool) -> Option<Self> {
        let draw = geometry.get(handle.id)?;
        Some(Self {
            id: handle.id,
            bounds: draw.bounds.transformed(crate::origin::mat4(handle.entity.transform)),
            draw,
            key: if textured { albedo_key(handle.entity) } else { 0 },
            transform: handle.entity.transform,
            sways: handle.entity.material.wind > 0.0,
        })
    }
}

/// The casters whose bounds reach into `frustum`.
fn visible<'c, 'd: 'c>(
    casters: impl IntoIterator<Item = &'c Caster<'d>> + 'c,
    frustum: &'c Frustum,
) -> impl Iterator<Item = (u64, &'d MeshDraw)> + 'c {
    casters.into_iter().filter(|c| !frustum.excludes(&c.bounds)).map(|c| (c.key, c.draw))
}

fn ortho_rh_wgpu(l: f32, r: f32, b: f32, t: f32, n: f32, f: f32) -> Mat4 {
    let rml = r - l;
    let tmb = t - b;
    let fmn = f - n;
    Mat4::new(
        Vec4::new(2.0 / rml, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 / tmb, 0.0, 0.0),
        Vec4::new(0.0, 0.0, -1.0 / fmn, 0.0),
        Vec4::new(-(r + l) / rml, -(t + b) / tmb, -n / fmn, 1.0),
    )
}

/// The light-space square (left, right, bottom, top) of one cascade slice.
///
/// Uses a bounding sphere (not an AABB) to fix the XY extents so the ortho
/// projection size is rotation-invariant — the camera rotating no longer changes
/// the projection bounds, eliminating the warping artefact. The sphere centre is
/// then snapped to the nearest shadow texel so the grid only shifts by whole-
/// texel steps during camera translation.
/// `light_view` takes positions relative to `origin`.
fn cascade_square(camera: &Camera, origin: ultraviolet::DVec3, aspect: f32, light_view: &Mat4, near_z: f32, far_z: f32) -> [f32; 4] {
    let th = (camera.fovy * 0.5).tan();
    let nh = near_z * th;
    let nw = nh * aspect;
    let fh = far_z * th;
    let fw = fh * aspect;

    let corners_vs = [
        Vec3::new(-nw, -nh, -near_z), Vec3::new( nw, -nh, -near_z),
        Vec3::new(-nw,  nh, -near_z), Vec3::new( nw,  nh, -near_z),
        Vec3::new(-fw, -fh, -far_z),  Vec3::new( fw, -fh, -far_z),
        Vec3::new(-fw,  fh, -far_z),  Vec3::new( fw,  fh, -far_z),
    ];

    let inv_cam_view = camera.view_matrix_at(origin).inversed();

    // Convert corners to world space.
    let mut corners_ws = [Vec3::zero(); 8];
    let mut center_ws  = Vec3::zero();
    for (i, c) in corners_vs.iter().enumerate() {
        let w4 = inv_cam_view * Vec4::new(c.x, c.y, c.z, 1.0);
        corners_ws[i] = Vec3::new(w4.x, w4.y, w4.z);
        center_ws += corners_ws[i];
    }
    center_ws /= 8.0;

    // Bounding sphere radius — constant for a given (near_z, far_z, fov, aspect)
    // regardless of camera orientation, so the XY projection bounds never change
    // size as the camera rotates.
    let radius = corners_ws
        .iter()
        .map(|c| (*c - center_ws).mag())
        .fold(0f32, f32::max);

    // Project sphere centre into light space and snap to whole-texel steps.
    let c_ls = *light_view * Vec4::new(center_ws.x, center_ws.y, center_ws.z, 1.0);
    let texel = 2.0 * radius / SHADOW_MAP_SIZE as f32;
    let sx = (c_ls.x / texel).round() * texel;
    let sy = (c_ls.y / texel).round() * texel;

    [sx - radius, sx + radius, sy - radius, sy + radius]
}

/// The far cascade's cell and square around `eye` in `view` (light space): `radius` wide, moved
/// in whole steps of radius / FAR_CASCADE_STEPS so it keeps still while the camera does, and stays
/// texel aligned.
fn far_square(view: &Mat4, eye: Vec3, radius: f32) -> ([i32; 2], [f32; 4]) {
    let e = view.transform_point3(eye);
    let step = radius / FAR_CASCADE_STEPS;
    let cell = [(e.x / step).round() as i32, (e.y / step).round() as i32];
    let (x, y) = (cell[0] as f32 * step, cell[1] as f32 * step);
    (cell, [x - radius, x + radius, y - radius, y + radius])
}

/// The ortho near and far planes in `view` spanning `bounds` (origin-relative) that reach into
/// `square`, or None if none does.
fn depth_range<'b>(bounds: impl IntoIterator<Item = &'b Aabb>, view: &Mat4, square: [f32; 4]) -> Option<(f32, f32)> {
    let (mut min_z, mut max_z) = (f32::MAX, f32::MIN);
    for b in bounds {
        let mut ls = Aabb::empty();
        for c in b.corners() {
            ls.extend(view.transform_point3(c));
        }
        if ls.max.x >= square[0] && ls.min.x <= square[1] && ls.max.y >= square[2] && ls.min.y <= square[3] {
            min_z = min_z.min(ls.min.z);
            max_z = max_z.max(ls.max.z);
        }
    }
    let pad = (max_z - min_z) * 0.01 + 1e-3;
    (min_z <= max_z).then(|| (-max_z - pad, -min_z + pad))
}

/// PSSM split scheme blending logarithmic and uniform distributions, over the first `count`
/// cascades; the rest end at `far`.
fn compute_cascade_splits(near: f32, far: f32, count: usize) -> [f32; NUM_SPLITS] {
    let mut splits = [far; NUM_SPLITS];
    for (i, split) in splits.iter_mut().take(count).enumerate() {
        let t = (i + 1) as f32 / count as f32;
        let log = near * (far / near).powf(t);
        let uni = near + (far - near) * t;
        *split = CASCADE_LAMBDA * log + (1.0 - CASCADE_LAMBDA) * uni;
    }
    splits
}

impl PassDesc for ShadowPass {
    fn name(&self) -> &'static str {
        "shadow"
    }

    fn reads(&self) -> Vec<ResourceId> {
        vec![self.shadowed_buffer_id]
    }

    fn writes(&self) -> Vec<ResourceId> {
        vec![
            self.shadow_map_id,
            self.shadow_params_id,
            self.cascade_vp_id,
            self.local_map_id,
            self.local_static_map_id,
            self.local_params_id,
            self.local_vp_id,
            self.glass_tint_id,
            self.local_glass_tint_id,
            self.local_pages_id,
            self.rain_cover_id,
            self.rain_view_id,
        ]
    }
}

impl Pass for ShadowPass {
    fn bind_node_id(&mut self, node_id: NodeId) {
        self.node_id = Some(node_id);
    }

    fn draw_counts(&self) -> Option<crate::profiler::DrawCounts> {
        let (all, overlay) = (self.instances.counts(), self.overlay_instances.counts());
        Some(crate::profiler::DrawCounts { draws: all.draws + overlay.draws, instances: all.instances + overlay.instances })
    }

    fn execute(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassContext<'_>,
        world: &World,
    ) {
        let Some(&params_buf) = ctx.buffers.get(&self.shadow_params_id) else {
            return;
        };
        let Some(&cascade_vp_buf) = ctx.buffers.get(&self.cascade_vp_id) else {
            return;
        };

        // Lazy init: pipeline + cascade bind group + per-layer views.
        if self.pipeline.is_none() {
            let module = self.shader.compile(device).expect("shadow shader compile failed");

            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("shadow_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(VP_SIZE),
                    },
                    count: None,
                }],
            });

            let instance_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("shadow_instance_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ..GeometryArena::instance_layout_entry(0)
                    },
                    InstanceList::layout_entry(1, wgpu::ShaderStages::VERTEX),
                ],
            });

            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow_pipeline_layout"),
                bind_group_layouts: &[Some(&bgl), Some(&instance_layout)],
                immediate_size: 0,
            });

            let depth_pipeline = |label: &str,
                                  layout: &wgpu::PipelineLayout,
                                  masked: bool,
                                  cull_mode: Option<wgpu::Face>,
                                  bias: wgpu::DepthBiasState| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some(if masked { "vs_masked" } else { "vs_main" }),
                        buffers: &[Some(crate::mesh::Vertex::buffer_descriptor())],
                        compilation_options: Default::default(),
                    },
                    fragment: masked.then(|| wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs_masked"),
                        targets: &[],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState { cull_mode, ..Default::default() },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::LessEqual),
                        stencil: wgpu::StencilState::default(),
                        bias,
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                })
            };
            // Cube faces sit inside rooms and see walls from both sides, so they can't rely on
            // front-face culling against acne like the cascades do.
            let local_bias = wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 };

            let pipeline = depth_pipeline(
                "shadow_pipeline",
                &pipeline_layout,
                false,
                Some(wgpu::Face::Front),
                wgpu::DepthBiasState::default(),
            );
            self.local_pipeline = Some(depth_pipeline("shadow_local_pipeline", &pipeline_layout, false, None, local_bias));

            let masked_texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("shadow_masked_texture_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            multisampled: false,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

            let masked_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow_masked_pipeline_layout"),
                bind_group_layouts: &[Some(&bgl), Some(&instance_layout), Some(&masked_texture_layout)],
                immediate_size: 0,
            });

            let masked_pipeline = depth_pipeline(
                "shadow_masked_pipeline",
                &masked_pipeline_layout,
                true,
                None,
                wgpu::DepthBiasState::default(),
            );
            self.local_masked_pipeline =
                Some(depth_pipeline("shadow_local_masked_pipeline", &masked_pipeline_layout, true, None, local_bias));

            self.glass_pipeline = Some(device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("shadow_glass_pipeline"),
                layout: Some(&masked_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_glass"),
                    buffers: &[Some(crate::mesh::Vertex::buffer_descriptor())],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_glass"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: GLASS_TINT_FORMAT,
                        blend: Some(GLASS_TINT_BLEND),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            }));

            let clear_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow_clear_layout"),
                bind_group_layouts: &[],
                immediate_size: 0,
            });
            let clear_pipeline = |label: &str, fragment: Option<wgpu::FragmentState>, depth: bool| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&clear_layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs_clear"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment,
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: depth.then(|| wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::Always),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                })
            };
            self.clear_depth_pipeline = Some(clear_pipeline("shadow_clear_depth", None, true));
            self.clear_tint_pipeline = Some(clear_pipeline(
                "shadow_clear_tint",
                Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_clear_tint"),
                    targets: &[Some(GLASS_TINT_FORMAT.into())],
                    compilation_options: Default::default(),
                }),
                false,
            ));

            self.albedo = Some(AlbedoUpload {
                mips: MipGenerator::new(device, queue),
                layout: masked_texture_layout,
                sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                    label: Some("shadow_albedo_sampler"),
                    address_mode_u: wgpu::AddressMode::Repeat,
                    address_mode_v: wgpu::AddressMode::Repeat,
                    mag_filter: wgpu::FilterMode::Linear,
                    min_filter: wgpu::FilterMode::Linear,
                    mipmap_filter: wgpu::MipmapFilterMode::Linear,
                    ..Default::default()
                }),
            });
            self.masked_pipeline = Some(masked_pipeline);

            self.cascade_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow_cascade_bg"),
                layout: &bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        size: wgpu::BufferSize::new(VP_SIZE),
                        ..cascade_vp_buf.buffer_binding()
                    }),
                }],
            }));

            let view_bind_group = |label: &str, id: &ResourceId| {
                let buffer = ctx.buffers.get(id)?;
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout: &bgl,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            size: wgpu::BufferSize::new(VP_SIZE),
                            ..buffer.buffer_binding()
                        }),
                    }],
                }))
            };
            self.local_bind_group = view_bind_group("shadow_local_bg", &self.local_vp_id);
            self.rain_bind_group = view_bind_group("rain_cover_bg", &self.rain_view_id);

            self.bgl = Some(bgl);
            self.instance_layout = Some(instance_layout);
            self.culler = Some(PageCuller::new(device));
            self.overlay_culler = Some(PageCuller::new(device));

            let restore_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("shadow_restore"),
                source: wgpu::ShaderSource::Wgsl(RESTORE_SHADER.into()),
            });
            let restore_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("shadow_restore"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Depth,
                    },
                    count: None,
                }],
            });
            let restore = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("shadow_restore"),
                layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("shadow_restore"),
                    bind_group_layouts: &[Some(&restore_layout)],
                    immediate_size: 0,
                })),
                vertex: wgpu::VertexState {
                    module: &restore_module,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &restore_module,
                    entry_point: Some("fs_main"),
                    targets: &[],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });
            self.restore_pipeline = Some((restore, restore_layout));
            self.pipeline = Some(pipeline);
        }

        let camera = crate::camera::active(world);
        let Some(camera) = camera else {
            return;
        };
        self.time = crate::pass::camera::advance_time(self.time, camera);
        let [x, z] = crate::environment::sway(world);
        self.wind = [x, z, 0.0, 0.0];

        let sky_lights = crate::environment::sky_lights(world);
        let dir = sky_lights
            .first()
            .map(|l| l.direction.normalized())
            .unwrap_or(Vec3::new(0.0, -1.0, 0.0));

        let up = if dir.dot(Vec3::unit_y()).abs() > 0.99 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            Vec3::unit_y()
        };
        // Origin-relative, like everything given to the GPU.
        let offset = ctx.origin.offset_f32();
        let eye = ctx.origin.point(camera.eye);
        let light_view = Mat4::look_at(eye - dir, eye, up);

        // Glass and other blended surfaces stay out of the depth maps; they tint the light that
        // passes them through the glass tint maps instead.
        let casters_scope = engine_core::profiling::scope("casters");
        let (casting, shadowless): (Vec<_>, Vec<_>) =
            world.get_entity_handles::<Mesh>().into_iter().partition(|h| h.entity.casts_shadow);
        let (glass, meshes): (Vec<_>, Vec<_>) = casting.into_iter().partition(|h| h.entity.is_blended());
        let opaque_casters: Vec<_> =
            meshes.iter().filter(|h| !h.entity.is_masked()).filter_map(|h| Caster::new(h, ctx.geometry, false)).collect();
        let mut masked_casters: Vec<_> =
            meshes.iter().filter(|h| h.entity.is_masked()).filter_map(|h| Caster::new(h, ctx.geometry, true)).collect();
        masked_casters.sort_unstable_by_key(|c| c.key);
        let glass_casters: Vec<_> = glass.iter().filter_map(|h| Caster::new(h, ctx.geometry, true)).collect();
        // Meshes that cast nothing still receive the sun's shadows, so its splits reach them.
        let receivers: Vec<_> = shadowless.iter().filter_map(|h| Caster::new(h, ctx.geometry, false)).collect();
        let mut scene = Aabb::empty();
        for caster in opaque_casters.iter().chain(&masked_casters).chain(&glass_casters).chain(&receivers) {
            if !caster.bounds.is_empty() {
                scene.extend(caster.bounds.min);
                scene.extend(caster.bounds.max);
            }
        }
        drop(casters_scope);
        if scene.is_empty() {
            return;
        }

        // Cascades only need to reach the farthest scene point, and their depth
        // range only needs to span the scene, so precision and bias follow the
        // scene's scale rather than the camera's far plane.
        let view = camera.view_matrix_at(ctx.origin.offset);
        let (mut min_z, mut max_z) = (f32::MAX, f32::MIN);
        let mut shadow_far = 0f32;
        for corner in scene.corners().map(|c| c - offset) {
            shadow_far = shadow_far.max(-view.transform_point3(corner).z);
            let z = light_view.transform_point3(corner).z;
            min_z = min_z.min(z);
            max_z = max_z.max(z);
        }
        let shadow_far = shadow_far.clamp(camera.near * 2.0, camera.far);
        let pad = (max_z - min_z) * 0.01 + 1e-3;
        let scene_depth = (-max_z - pad, -min_z + pad);

        // A scene reaching past the shadow distance splits the first cascades over that distance
        // only, each spanning the depth of the casters under it rather than the whole scene's
        // (the bias is a share of it), and the last is a coarse map around the camera, redrawn
        // as the camera moves a step, the sun turns or every FAR_REFRESH_FRAMES.
        let shadow_distance = self.debug_flags.read().expect("debug_flags poisoned").shadow_distance as f32;
        let bounded = shadow_far > shadow_distance.max(camera.near * 2.0);
        let splits = if bounded {
            compute_cascade_splits(camera.near, shadow_distance, NUM_SPLITS - 1)
        } else {
            compute_cascade_splits(camera.near, shadow_far, NUM_SPLITS)
        };
        let caster_bounds: Vec<Aabb> = if bounded {
            opaque_casters
                .iter()
                .chain(&masked_casters)
                .filter(|c| !c.bounds.is_empty())
                .map(|c| Aabb { min: c.bounds.min - offset, max: c.bounds.max - offset })
                .collect()
        } else {
            Vec::new()
        };
        let far = std::array::from_fn::<_, { FAR_CASCADE_SCALES.len() }, _>(|i| {
            if !bounded {
                self.far_cascades[i] = None;
                return None;
            }
            let view = Mat4::look_at(-dir, Vec3::zero(), up);
            let radius = shadow_distance * FAR_CASCADE_SCALES[i];
            let (cell, square) = far_square(&view, eye, radius);
            let key = FarKey { cell, dir, origin: ctx.origin.offset, radius };
            let redraw = self.far_cascades[i].as_ref().is_none_or(|(k, _, drawn)| {
                let age = self.frame.saturating_sub(*drawn);
                let settled = i == 0 || age >= HORIZON_MIN_FRAMES || k.origin != key.origin || k.radius != key.radius;
                (*k != key && settled) || age >= FAR_REFRESH_FRAMES
            });
            if redraw {
                let (n, f) = depth_range(&caster_bounds, &view, square).unwrap_or(scene_depth);
                let vp = ortho_rh_wgpu(square[0], square[1], square[2], square[3], n, f) * view;
                self.far_cascades[i] = Some((key, vp, self.frame));
            }
            Some(redraw)
        });

        // Per-layer render attachment views, created once from the graph-allocated textures.
        let layer_views = |id: &ResourceId, layers: usize| -> Vec<wgpu::TextureView> {
            let Some(&tex) = ctx.textures.get(id) else { return Vec::new() };
            (0..layers as u32)
                .map(|layer| {
                    tex.create_view(&wgpu::TextureViewDescriptor {
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        base_array_layer: layer,
                        array_layer_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect()
        };
        if self.cascade_views.is_empty() {
            self.cascade_views = layer_views(&self.shadow_map_id, NUM_CASCADES);
        }
        if self.glass_tint_views.is_empty() {
            self.glass_tint_views = layer_views(&self.glass_tint_id, NUM_CASCADES);
        }

        if self.cascade_views.is_empty() || self.glass_tint_views.is_empty() {
            return;
        }

        // Every mesh can be drawn once per cascade, once per local light face and once in the rain
        // cover map.
        let views = NUM_CASCADES + 6 * MAX_SHADOWED_LIGHTS + 1;
        self.instances.begin(device, (meshes.len() + glass.len()) * views);
        let generation = (ctx.geometry.generation(), self.instances.generation());
        if self.instance_bind_group.as_ref().is_none_or(|(g, _)| *g != generation)
            && let (Some(layout), Some(ids)) = (self.instance_layout.as_ref(), self.instances.buffer())
        {
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow_instances"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ctx.geometry.instance_buffer().as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: ids.as_entire_binding() },
                ],
            });
            self.instance_bind_group = Some((generation, bind_group));
        }
        if let Some(albedo) = &self.albedo {
            let masked = meshes.iter().map(|h| h.entity).filter(|m| m.is_masked());
            albedo.sync(device, queue, &mut self.masked_textures, masked, |mesh| TextureKind::Linear {
                alpha_cutoff: albedo_alpha_cutoff(mesh),
            });
            let blended = glass.iter().map(|h| h.entity);
            albedo.sync(device, queue, &mut self.glass_textures, blended, |_| TextureKind::Color {
                alpha_cutoff: None,
            });
        }

        self.render_rain_cover(encoder, queue, ctx, world, eye, [&opaque_casters, &masked_casters, &glass_casters]);

        let Some((_, instance_bg)) = self.instance_bind_group.as_ref() else {
            return;
        };

        let (Some(pipeline), Some(masked_pipeline), Some(glass_pipeline)) =
            (&self.pipeline, &self.masked_pipeline, &self.glass_pipeline)
        else {
            return;
        };
        let inv_cam_view = camera.view_matrix_at(ctx.origin.offset).inversed();
        let (w, h) = ctx.surface_size;
        let aspect = camera.aspect_or(w as f32 / h as f32);

        let mut view_to_shadow_raw = [[[0f32; 4]; 4]; NUM_CASCADES];
        let cascades_scope = engine_core::profiling::scope("cascades");

        for i in 0..NUM_CASCADES {
            let far_index = i.checked_sub(NUM_SPLITS - 1);
            let light_vp = match far_index.and_then(|f| Some((self.far_cascades[f].as_ref()?, far[f]?))) {
                Some(((_, vp, _), redraw)) => {
                    let v2s = *vp * inv_cam_view;
                    view_to_shadow_raw[i] = v2s.cols.map(Into::into);
                    if !redraw {
                        continue;
                    }
                    *vp
                }
                None if i >= NUM_SPLITS => continue,
                None => {
                    let near_z = if i == 0 { camera.near } else { splits[i - 1] };
                    let square = cascade_square(camera, ctx.origin.offset, aspect, &light_view, near_z, splits[i]);
                    let (n, f) = if bounded {
                        depth_range(&caster_bounds, &light_view, square).unwrap_or(scene_depth)
                    } else {
                        scene_depth
                    };
                    let vp = ortho_rh_wgpu(square[0], square[1], square[2], square[3], n, f) * light_view;
                    view_to_shadow_raw[i] = (vp * inv_cam_view).cols.map(Into::into);
                    vp
                }
            };
            let world_vp = ctx.origin.world_view_proj(light_vp);

            let lp_cols = light_vp.cols;
            let vp_raw: [[f32; 4]; 4] = [
                lp_cols[0].into(), lp_cols[1].into(), lp_cols[2].into(), lp_cols[3].into(),
            ];
            let vp_offset = CASCADE_VP_STRIDE * i as u64;
            let view = ShadowView { view_proj: vp_raw, light: [dir.x, dir.y, dir.z, 0.0], time_origin: Self::time_origin(self.time, ctx), wind: self.wind };
            cascade_vp_buf.write_at(queue, vp_offset, bytemuck::bytes_of(&view));

            let layer_view = &self.cascade_views[i];
            let bg = self.cascade_bind_group.as_ref().expect("shadow cascade bind group");

            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(&format!("shadow_cascade{i}")),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: layer_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[vp_offset as u32]);
            pass.set_bind_group(1, instance_bg, &[]);
            pass.set_vertex_buffer(0, ctx.geometry.vertex_buffer().slice(..));
            pass.set_index_buffer(ctx.geometry.index_buffer().slice(..), wgpu::IndexFormat::Uint32);

            let frustum = Frustum::new(world_vp);
            let min_size = if i == NUM_SPLITS {
                HORIZON_MIN_TEXELS * 2.0 * shadow_distance * FAR_CASCADE_SCALES[1] / SHADOW_MAP_SIZE as f32
            } else {
                0.0
            };
            let casters = opaque_casters.iter().filter(|c| (c.bounds.max - c.bounds.min).component_max() >= min_size);
            for batch in batches(&mut self.instances, visible(casters, &frustum)) {
                pass.draw_indexed(batch.indices, batch.base_vertex, batch.instances);
            }

            // Leaves, plants and panes are far smaller than the horizon cascade's texels.
            if !masked_casters.is_empty() && i != NUM_SPLITS {
                pass.set_pipeline(masked_pipeline);
                pass.set_bind_group(0, bg, &[vp_offset as u32]);
                pass.set_bind_group(1, instance_bg, &[]);
                let mut current_texture = None;
                for batch in batches(&mut self.instances, visible(&masked_casters, &frustum)) {
                    if current_texture != Some(batch.key) {
                        let Some((_, texture_bg)) =
                            self.masked_textures.get(&batch.key).or(self.masked_textures.get(&0))
                        else {
                            continue;
                        };
                        pass.set_bind_group(2, texture_bg, &[]);
                        current_texture = Some(batch.key);
                    }
                    pass.draw_indexed(batch.indices, batch.base_vertex, batch.instances);
                }
            }
            drop(pass);

            draw_glass(
                encoder,
                &self.glass_tint_views[i],
                glass_pipeline,
                (bg, vp_offset as u32),
                instance_bg,
                &mut self.instances,
                &self.glass_textures,
                ctx.geometry,
                if i == NUM_SPLITS { &[] } else { &glass_casters },
                world_vp,
            );
        }

        drop(cascades_scope);
        let pixel_per_depth = 2.0 * (camera.fovy * 0.5).tan() / ctx.surface_size.1.max(1) as f32;
        let _s = engine_core::profiling::scope("local");
        self.render_local_shadows(device, encoder, queue, ctx, &opaque_casters, &masked_casters, &glass_casters, pixel_per_depth);
        self.instances.finish(queue);

        let params = ShadowParams {
            view_to_shadow: view_to_shadow_raw,
            cascade_splits: splits,
            bias: 0.002,
            inv_shadow_map_size: 1.0 / SHADOW_MAP_SIZE as f32,
            _pad: [0.0; 2],
        };
        params_buf.write(queue, bytemuck::bytes_of(&params));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_splits_reach_the_shadow_distance_and_leave_the_last_to_the_far_cascade() {
        let splits = compute_cascade_splits(0.1, 150.0, NUM_SPLITS - 1);
        assert!(splits[0] < splits[1] && splits[1] < splits[2]);
        assert_eq!(splits[2], 150.0);
        assert_eq!(splits[3], 150.0);
    }

    #[test]
    fn far_cascade_keeps_still_until_the_camera_moves_a_step() {
        let view = Mat4::look_at(Vec3::new(0.3, 1.0, 0.2).normalized(), Vec3::zero(), Vec3::unit_y());
        let radius = 600.0;
        let (cell, square) = far_square(&view, Vec3::new(10.0, 2.0, 5.0), radius);
        assert_eq!(far_square(&view, Vec3::new(20.0, 2.0, 15.0), radius).0, cell);
        assert_ne!(far_square(&view, Vec3::new(10.0 + radius, 2.0, 5.0), radius).0, cell);
        // The camera stays well inside, so the shadow distance always does.
        let e = view.transform_point3(Vec3::new(10.0, 2.0, 5.0));
        let margin = radius * (1.0 - 0.5 / FAR_CASCADE_STEPS);
        assert!(e.x - square[0] >= margin && square[1] - e.x >= margin);
    }

    #[test]
    fn the_rain_view_looks_straight_down_with_roofs_nearer_than_floors() {
        let view = Mat4::look_at(Vec3::zero(), -Vec3::unit_y(), Vec3::unit_x());
        let eye = Vec3::new(30.0, 2.0, -70.0);
        let (_, s) = far_square(&view, eye, RAIN_COVER_RADIUS);
        let house = Aabb { min: eye - Vec3::broadcast(5.0), max: eye + Vec3::broadcast(5.0) };
        let (n, f) = depth_range([&house], &view, s).unwrap();
        let vp = ortho_rh_wgpu(s[0], s[1], s[2], s[3], n, f) * view;
        let (roof, floor) = (vp.transform_point3(eye + Vec3::unit_y() * 5.0), vp.transform_point3(eye - Vec3::unit_y() * 5.0));
        assert!(0.0 < roof.z && roof.z < floor.z && floor.z < 1.0, "{} {}", roof.z, floor.z);
        assert!((roof.x - floor.x).abs() < 1e-5 && (roof.y - floor.y).abs() < 1e-5);
        assert!(floor.x.abs() < 0.1 && floor.y.abs() < 0.1, "the camera stays near the middle");
    }

    #[test]
    fn depth_range_spans_only_the_casters_under_the_square() {
        let view = Mat4::look_at(Vec3::unit_y(), Vec3::zero(), Vec3::unit_z());
        let near = Aabb { min: Vec3::new(-1.0, 0.0, -1.0), max: Vec3::new(1.0, 10.0, 1.0) };
        let far = Aabb { min: Vec3::new(500.0, -300.0, 500.0), max: Vec3::new(501.0, 300.0, 501.0) };
        let (n, f) = depth_range([&near, &far], &view, [-5.0, 5.0, -5.0, 5.0]).unwrap();
        assert!(f - n < 12.0, "{n}..{f}");
        assert!(depth_range([&far], &view, [-5.0, 5.0, -5.0, 5.0]).is_none());
    }
}
