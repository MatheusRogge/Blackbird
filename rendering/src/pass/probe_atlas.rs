use std::sync::{Arc, Mutex, RwLock};
use std::sync::atomic::AtomicUsize;

use bytemuck::{Pod, Zeroable};
use engine_core::world::World;
use ultraviolet::Vec3;

use crate::{
    bounds::Aabb,
    mesh::Mesh,
    debug_flags::RenderDebugFlags,
    graph::{NodeId, RenderGraph},
    pass::{Pass, PassContext, PassDesc},
    resource::{ResourceDescriptor, ResourceId},
};

pub const PROBE_GRID_DIM: [u32; 3] = [12, 6, 12];
/// Probes per cascade.
pub const PROBE_COUNT: u32 = 12 * 6 * 12; // 864
/// Nested probe grids, each `CASCADE_RATIO` times as spread out as the one before.
pub const PROBE_CASCADES: u32 = 4;
pub const CASCADE_RATIO: f32 = 2.0;
pub const RAYS_PER_PROBE: u32 = 128;
pub const IRRADIANCE_TEXEL_SIZE: u32 = 8;
pub const VISIBILITY_TEXEL_SIZE: u32 = 16;

pub const PROBES_PER_ROW: u32 = 30;
const PROBES_PER_COL: u32 = 116; // ceil(4 × 864 / 30) = 116, 30×116 = 3480 ≥ 3456

pub const IRRADIANCE_ATLAS_WIDTH: u32 = PROBES_PER_ROW * (IRRADIANCE_TEXEL_SIZE + 2);
pub const IRRADIANCE_ATLAS_HEIGHT: u32 = PROBES_PER_COL * (IRRADIANCE_TEXEL_SIZE + 2);
pub const VISIBILITY_ATLAS_WIDTH: u32 = PROBES_PER_ROW * (VISIBILITY_TEXEL_SIZE + 2);
pub const VISIBILITY_ATLAS_HEIGHT: u32 = PROBES_PER_COL * (VISIBILITY_TEXEL_SIZE + 2);

// Copied whole by `probe_update` so the probes it skips carry over to the other ping-pong side.
const ATLAS_USAGE: wgpu::TextureUsages = wgpu::TextureUsages::TEXTURE_BINDING
    .union(wgpu::TextureUsages::STORAGE_BINDING)
    .union(wgpu::TextureUsages::COPY_SRC)
    .union(wgpu::TextureUsages::COPY_DST);

pub struct ProbeGridConfig {
    pub grid_dim: [u32; 3],
    pub grid_origin: [f32; 3],
    pub probe_spacing: f32,
}

impl Default for ProbeGridConfig {
    fn default() -> Self {
        Self {
            grid_dim: PROBE_GRID_DIM,
            grid_origin: [-28.0, -2.0, -28.0],
            probe_spacing: 5.0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct ProbeCascade {
    /// Origin-relative.
    pub grid_origin: [f32; 3],           // offset  0
    pub probe_spacing: f32,              // offset 12
    /// `grid_origin` in this cascade's cells from the anchor. Probes are stored in the atlas by
    /// world cell modulo `grid_dim`, so a probe keeps its slot while the grid slides past it.
    pub cell_origin: [i32; 3],           // offset 16
    pub max_ray_distance: f32,           // offset 28
    /// `Placement::lit`.
    pub lit_min: [f32; 3],               // offset 32
    pub _pad0: f32,
    pub lit_max: [f32; 3],               // offset 48
    pub _pad1: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct ProbeGridParams {
    pub grid_dim: [u32; 3],              // offset  0
    /// Per cascade; cascade c's probes take atlas slots c·probe_count onwards.
    pub probe_count: u32,                // offset 12
    pub rays_per_probe: u32,             // offset 16
    pub irradiance_texel_size: u32,      // offset 20
    pub visibility_texel_size: u32,      // offset 24
    pub hysteresis: f32,                 // offset 28
    pub normal_bias: f32,                // offset 32
    pub view_bias: f32,                  // offset 36
    pub indirect_intensity: f32,         // offset 40
    pub bounce: f32,                     // offset 44
    pub cascade_count: u32,              // offset 48
    pub _pad: [u32; 3],                  // offset 52
    pub cascades: [ProbeCascade; PROBE_CASCADES as usize], // offset 64, 64 each
}

const _: () = assert!(size_of::<ProbeGridParams>() == 64 + 64 * PROBE_CASCADES as usize);

pub struct ProbeAtlasOutputs {
    /// Ping-pong pair; index 0 is current on startup.
    pub irradiance_atlas_ids: [ResourceId; 2],
    pub visibility_atlas_ids: [ResourceId; 2],
    pub probe_params_id: ResourceId,
    /// Which slot (0 or 1) was written most recently — read by LightingPass.
    pub current_atlas: Arc<AtomicUsize>,
    /// The probes traced and updated this frame.
    pub update_slice: Arc<Mutex<ProbeSlice>>,
}

/// The probes of cascade c whose index ≡ `phase` (mod `interval` · 4^c, `interval` being
/// `RenderDebugFlags::ddgi_update_interval`): each probe updates every that many frames, a slice of
/// them every frame, so the cost is flat instead of all of it every `interval`th frame. Coarser
/// cascades light what is farther away, where a lag shows less.
#[derive(Clone, Copy)]
pub struct ProbeSlice {
    pub phase: u32,
    pub interval: u32,
    /// Cascades in use (`ProbeGridParams::cascade_count`).
    pub cascades: u32,
    /// Rays per probe this frame (`RenderDebugFlags::ddgi_rays_per_probe`), also in `ProbeGridParams`.
    pub rays: u32,
    /// Set by `probe_trace` when it traced the slice this frame, which `probe_update` needs.
    pub traced: bool,
}

impl ProbeSlice {
    /// Probes in the slice, counting the rows past a cascade's end that trace nothing: the
    /// dispatch size (mirrors `slice_probe` in probes.wgsl).
    pub fn rows(&self) -> u32 {
        (0..self.cascades).map(|c| PROBE_COUNT.div_ceil(self.interval << (2 * c))).sum()
    }
}

pub struct ProbeAtlasPass {
    node_id: Option<NodeId>,
    config: ProbeGridConfig,
    probe_params_id: ResourceId,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,
    frame: u32,
    update_slice: Arc<Mutex<ProbeSlice>>,
}

impl ProbeAtlasPass {
    pub fn new(
        graph: &mut RenderGraph,
        config: ProbeGridConfig,
        debug_flags: Arc<RwLock<RenderDebugFlags>>,
    ) -> (Self, ProbeAtlasOutputs) {
        let irradiance_atlas_ids = [
            graph.alloc_resource_id(ResourceDescriptor::FixedTexture {
                size: wgpu::Extent3d { width: IRRADIANCE_ATLAS_WIDTH, height: IRRADIANCE_ATLAS_HEIGHT, depth_or_array_layers: 1 },
                format: wgpu::TextureFormat::Rgba16Float,
                usage: ATLAS_USAGE,
            }),
            graph.alloc_resource_id(ResourceDescriptor::FixedTexture {
                size: wgpu::Extent3d { width: IRRADIANCE_ATLAS_WIDTH, height: IRRADIANCE_ATLAS_HEIGHT, depth_or_array_layers: 1 },
                format: wgpu::TextureFormat::Rgba16Float,
                usage: ATLAS_USAGE,
            }),
        ];
        let visibility_atlas_ids = [
            graph.alloc_resource_id(ResourceDescriptor::FixedTexture {
                size: wgpu::Extent3d { width: VISIBILITY_ATLAS_WIDTH, height: VISIBILITY_ATLAS_HEIGHT, depth_or_array_layers: 1 },
                format: wgpu::TextureFormat::Rgba16Float,
                usage: ATLAS_USAGE,
            }),
            graph.alloc_resource_id(ResourceDescriptor::FixedTexture {
                size: wgpu::Extent3d { width: VISIBILITY_ATLAS_WIDTH, height: VISIBILITY_ATLAS_HEIGHT, depth_or_array_layers: 1 },
                format: wgpu::TextureFormat::Rgba16Float,
                usage: ATLAS_USAGE,
            }),
        ];

        let probe_params_id = graph.alloc_resource_id(ResourceDescriptor::UploadBuffer {
            size: std::mem::size_of::<ProbeGridParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let current_atlas = Arc::new(AtomicUsize::new(0));
        let update_slice = Arc::new(Mutex::new(ProbeSlice { phase: 0, interval: 1, cascades: 1, rays: RAYS_PER_PROBE, traced: false }));
        let outputs = ProbeAtlasOutputs {
            irradiance_atlas_ids,
            visibility_atlas_ids,
            probe_params_id,
            current_atlas,
            update_slice: Arc::clone(&update_slice),
        };

        (
            Self {
                node_id: None,
                config,
                probe_params_id,
                debug_flags,
                frame: 0,
                update_slice,
            },
            outputs,
        )
    }
}

impl PassDesc for ProbeAtlasPass {
    fn name(&self) -> &'static str {
        "probe_atlas"
    }

    fn reads(&self) -> Vec<ResourceId> {
        vec![]
    }

    // Only claims the params buffer; the atlas textures are allocated but
    // owned/written by ProbeUpdatePass (Phase 4).
    fn writes(&self) -> Vec<ResourceId> {
        vec![self.probe_params_id]
    }
}

impl Pass for ProbeAtlasPass {
    fn bind_node_id(&mut self, node_id: NodeId) {
        self.node_id = Some(node_id);
    }

    fn execute(
        &mut self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _encoder: &mut wgpu::CommandEncoder,
        ctx: &PassContext<'_>,
        world: &World,
    ) {
        let Some(&params_buf) = ctx.buffers.get(&self.probe_params_id) else {
            return;
        };

        let cfg = &self.config;
        let probe_count = cfg.grid_dim[0] * cfg.grid_dim[1] * cfg.grid_dim[2];

        let flags = self.debug_flags.read().expect("debug_flags poisoned");
        let (hysteresis, normal_bias, view_bias, probe_spacing, anchor) = (
            flags.ddgi_hysteresis,
            flags.ddgi_normal_bias,
            flags.ddgi_view_bias,
            flags.ddgi_probe_spacing,
            flags.ddgi_grid_anchor,
        );
        let (indirect_intensity, bounce) = (flags.ddgi_indirect_intensity, flags.ddgi_bounce);
        let interval = flags.ddgi_update_interval.max(1);
        let rays = flags.ddgi_rays_per_probe.clamp(1, RAYS_PER_PROBE);
        drop(flags);
        let eye = crate::camera::active(world).map(|c| crate::origin::vec3(c.eye)).unwrap_or_default();
        let mut scene = Aabb::empty();
        for handle in world.get_entity_handles::<Mesh>() {
            if let Some(draw) = ctx.geometry.get(handle.id) {
                let bounds = draw.bounds.transformed(crate::origin::mat4(handle.entity.transform));
                if !bounds.is_empty() {
                    scene.extend(bounds.min);
                    scene.extend(bounds.max);
                }
            }
        }

        let dim = cfg.grid_dim;
        let mut cascades = [ProbeCascade::zeroed(); PROBE_CASCADES as usize];
        let mut cascade_count = 0;
        for (c, cascade) in cascades.iter_mut().enumerate() {
            let spacing = probe_spacing * CASCADE_RATIO.powi(c as i32);
            let Placement { cell: cell_origin, lit: [lit_min, lit_max], covers_scene } = place_grid(eye, &scene, anchor, spacing, dim);
            // Origin-relative for the GPU; `cell_origin` stays in world cells, which pick atlas slots.
            let grid_origin = std::array::from_fn(|i| {
                (f64::from(anchor[i]) + f64::from(cell_origin[i]) * f64::from(spacing) - ctx.origin.offset[i]) as f32
            });
            let max_ray_distance = dim[0].max(dim[1]).max(dim[2]) as f32 * spacing;
            *cascade = ProbeCascade { grid_origin, probe_spacing: spacing, cell_origin, max_ray_distance, lit_min, _pad0: 0.0, lit_max, _pad1: 0.0 };
            cascade_count += 1;
            // Every point a coarser cascade would light is already in this one.
            if covers_scene {
                break;
            }
        }

        let phase = self.frame % (interval << (2 * (PROBE_CASCADES - 1)));
        *self.update_slice.lock().expect("update_slice poisoned") =
            ProbeSlice { phase, interval, cascades: cascade_count, rays, traced: false };
        self.frame = (phase + 1) % (interval << (2 * (PROBE_CASCADES - 1)));

        let params = ProbeGridParams {
            grid_dim: dim,
            probe_count,
            rays_per_probe: rays,
            irradiance_texel_size: IRRADIANCE_TEXEL_SIZE,
            visibility_texel_size: VISIBILITY_TEXEL_SIZE,
            hysteresis,
            normal_bias,
            view_bias,
            indirect_intensity,
            bounce,
            cascade_count,
            _pad: [0; 3],
            cascades,
        };

        params_buf.write(queue, bytemuck::bytes_of(&params));
    }
}

struct Placement {
    /// The cell (of the spacing, from the anchor) the grid starts at.
    cell: [i32; 3],
    /// The corners, in cells from `cell`, of the box the grid lights before the next, coarser one
    /// takes over. It moves smoothly with the eye: faded at the edges of the probes themselves, which
    /// move in whole cells, everything there popped from one grid's light to the other's.
    lit: [[f32; 3]; 2],
    covers_scene: bool,
}

/// Places a grid of `dim` probes `spacing` apart. Probes sit at world-aligned multiples of the spacing. The grid centres on the
/// eye, kept inside the scene's bounds: a scene that fits gets one fixed grid covering all of it, a
/// larger one a grid that slides only as far as its edges. Following the camera alone left far
/// parts of a fitting scene outside the grid, without indirect light, until the camera walked
/// towards them.
fn place_grid(eye: Vec3, scene: &Aabb, anchor: [f32; 3], spacing: f32, dim: [u32; 3]) -> Placement {
    let mut covers_scene = !scene.is_empty();
    let mut lit = [[0.0; 3], dim.map(|d| d as f32 - 1.0)];
    let cell = std::array::from_fn(|i| {
        let steps = dim[i] as i32 - 1;
        let centred = (eye[i] - anchor[i]) / spacing - steps as f32 * 0.5;
        if scene.is_empty() {
            return centred.round() as i32;
        }
        let first = ((scene.min[i] - anchor[i]) / spacing).floor();
        let last = ((scene.max[i] - anchor[i]) / spacing).ceil() - steps as f32;
        if last <= first {
            return (first as i32 + last as i32).div_euclid(2);
        }
        covers_scene = false;
        let start = centred.clamp(first, last);
        let cell = start.round();
        // Rounding moves the probes up to half a cell, so the box keeps that far inside them, but
        // reaches the scene's edges where the grid stops at them.
        lit[0][i] = start - cell + (start - first).min(0.5);
        lit[1][i] = start - cell + steps as f32 - (last - start).min(0.5);
        cell as i32
    });
    Placement { cell, lit, covers_scene }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coarser_cascades_start_where_the_scene_outgrows_one() {
        let mut scene = Aabb::empty();
        scene.extend(Vec3::new(-20.0, 0.0, -20.0));
        scene.extend(Vec3::new(20.0, 10.0, 20.0));
        let fitting = place_grid(Vec3::zero(), &scene, [0.0; 3], 5.0, PROBE_GRID_DIM);
        assert_eq!(fitting.lit, [[0.0; 3], [11.0, 5.0, 11.0]]);
        assert!(fitting.covers_scene, "40 × 10 × 40 m fits a 55 × 25 × 55 m grid");

        scene.extend(Vec3::new(300.0, 10.0, 20.0));
        let Placement { cell, covers_scene, .. } = place_grid(Vec3::new(290.0, 2.0, 0.0), &scene, [0.0; 3], 5.0, PROBE_GRID_DIM);
        assert!(!covers_scene);
        // Slid to the scene's far edge in x: its last probe at 300 m.
        assert_eq!(cell[0] + PROBE_GRID_DIM[0] as i32 - 1, 60);
        assert!(!place_grid(Vec3::new(290.0, 2.0, 0.0), &scene, [0.0; 3], 20.0, PROBE_GRID_DIM).covers_scene);
        assert!(place_grid(Vec3::new(290.0, 2.0, 0.0), &scene, [0.0; 3], 40.0, PROBE_GRID_DIM).covers_scene);
    }

    #[test]
    fn the_lit_box_moves_smoothly_and_stays_among_the_probes() {
        let mut scene = Aabb::empty();
        scene.extend(Vec3::new(-203.0, -100.0, -200.0));
        scene.extend(Vec3::new(207.0, 100.0, 200.0));
        let edges = |x: f32| {
            let p = place_grid(Vec3::new(x, 0.0, 0.0), &scene, [0.0; 3], 5.0, PROBE_GRID_DIM);
            assert!(p.lit[0][0] >= 0.0 && p.lit[1][0] <= 11.0, "{:?}", p.lit);
            [0, 1].map(|side| p.cell[0] as f32 + p.lit[side][0])
        };
        let mut last = edges(-210.0);
        for step in 1..=4200 {
            let now = edges(-210.0 + step as f32 * 0.1);
            assert!((0..2).all(|side| (now[side] - last[side] - 0.02).abs() < 0.021), "{last:?} to {now:?}");
            last = now;
        }
        assert_eq!((edges(-210.0)[0], edges(210.0)[1]), (-41.0, 42.0), "reaches the scene's edges");
    }
}
