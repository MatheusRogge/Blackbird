use std::sync::Arc;

use engine_core::entity::Entity;

pub use ultraviolet::{DMat4, Mat4, Vec3};

use crate::{terrain::TerrainMaterial, texture::TextureAsset};

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
    pub uv: [f32; 2],
    /// xyz: the tangent; w: the bitangent's sign, times 1 + the vertex's height (m) above its
    /// plant's foot in plant chunks (`MaterialFactors::wind`), which the wind bends by. Other
    /// meshes keep ±1. With `MaterialFactors::vertex_emission`, xyz is the emitted radiance instead.
    pub tangent: [f32; 4],
}

impl Vertex {
    const ATTRIBS: [wgpu::VertexAttribute; 5] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32x2, 4 => Float32x4];

    pub fn buffer_descriptor() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            attributes: &Self::ATTRIBS,
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
        }
    }
}

/// glTF metallic-roughness factors. Each multiplies its texture, if any. The default is a
/// dielectric at roughness 0.5, not glTF's fully rough metal, so meshes built in code look plain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialFactors {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    /// `KHR_materials_emissive_strength`, a multiplier on `emissive`.
    pub emissive_strength: f32,
    /// `KHR_materials_transmission`: the fraction of light passing through a `Blend` surface
    /// instead of being diffusely reflected.
    pub transmission: f32,
    /// `KHR_materials_ior`: the dielectric reflectance and, with `thickness`, the refraction of
    /// transmissive surfaces.
    pub ior: f32,
    /// `KHR_materials_volume` thickness in mesh-local units. 0 is thin-walled: no refraction offset.
    pub thickness: f32,
    /// `KHR_materials_volume`: transmitted light reaches `attenuation_color` after travelling
    /// `attenuation_distance` (world units) inside the volume. Infinite means no absorption.
    pub attenuation_color: [f32; 3],
    pub attenuation_distance: f32,
    /// `KHR_materials_diffuse_transmission`: the fraction of diffuse light that passes through
    /// the surface (thin foliage) instead of being reflected, tinted by `diffuse_transmission_color`.
    pub diffuse_transmission: f32,
    pub diffuse_transmission_color: [f32; 3],
    /// Rain on the surface (`gbuffer`).
    pub wet: Wet,
    /// `KHR_materials_clearcoat`: a glossy dielectric layer (factor 0 … 1) over the base, with its
    /// own perceptual roughness.
    pub clearcoat: f32,
    pub clearcoat_roughness: f32,
    /// `KHR_materials_sheen`: a retroreflective fabric lobe (black = none).
    pub sheen_color: [f32; 3],
    pub sheen_roughness: f32,
    /// `KHR_materials_anisotropy`: how far highlights stretch along the direction `rotation`
    /// radians from the tangent toward the bitangent (0 = isotropic).
    pub anisotropy: f32,
    pub anisotropy_rotation: f32,
    /// Subsurface scattering (`pass::sss`): how far (m, 0 = none, at most `pass::sss::MAX_RADIUS`)
    /// light spreads under the surface, and each channel's share of that (skin: red furthest).
    pub subsurface_radius: f32,
    pub subsurface_color: [f32; 3],
    /// How thick (m) a subsurface material is where light passes through it from behind (ears,
    /// nostrils); 0 = none passes.
    pub subsurface_thickness: f32,
    /// Hair cards: shaded as strands instead of the standard surface.
    pub hair: Option<Hair>,
    /// Sway in the wind (`model.wgsl`'s `wind_offset`): metres a point 1 m above its plant's foot
    /// bends downwind, growing with the square of that height, which `Vertex::tangent`'s w holds
    /// (vegetation); 0 = still.
    pub wind: f32,
    /// Vertex tangents hold the radiance (nits, linear RGB) each vertex emits, instead of `emissive`
    /// and its texture; such a mesh can't have a normal map (HLODs).
    pub vertex_emission: bool,
    /// Depth (m) of `Mesh::displacement_texture`'s relief; without that texture, how far the
    /// geometry itself was displaced, which GI rays may ignore.
    pub displacement: f32,
}

/// Strands running `direction` radians from the tangent toward the bitangent (π/2: along the
/// texture's V), their highlights shifted by the cuticle tilt `shift` (radians, at most
/// `MAX_HAIR_SHIFT` in `wgsl/gbuffer.wgsl`). Color is the base color, roughness the strands'.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hair {
    pub direction: f32,
    pub shift: f32,
}

/// Rain on a surface, applied where `gbuffer` writes it: `wetness` (0 … 1) darkens a dielectric's
/// albedo and smooths it toward a water film, in vertical `streaks` that run slowly downward if set,
/// and `ripples` ring standing water on upward-facing surfaces.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Wet {
    pub wetness: f32,
    pub streaks: bool,
    pub ripples: Option<Ripples>,
}

/// Raindrop rings: `density` per m² per second, expanding at `speed` (m/s) up to `radius` (m),
/// tilting the normal by up to `strength`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ripples {
    pub density: f32,
    pub speed: f32,
    pub radius: f32,
    pub strength: f32,
}

impl Default for MaterialFactors {
    fn default() -> Self {
        Self {
            base_color: [1.0; 4],
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            transmission: 0.0,
            ior: 1.5,
            thickness: 0.0,
            attenuation_color: [1.0; 3],
            attenuation_distance: f32::INFINITY,
            diffuse_transmission: 0.0,
            diffuse_transmission_color: [1.0; 3],
            wet: Wet::default(),
            clearcoat: 0.0,
            clearcoat_roughness: 0.0,
            sheen_color: [0.0; 3],
            sheen_roughness: 0.0,
            anisotropy: 0.0,
            anisotropy_rotation: 0.0,
            subsurface_radius: 0.0,
            subsurface_color: [1.0; 3],
            subsurface_thickness: 0.0,
            hair: None,
            wind: 0.0,
            vertex_emission: false,
            displacement: 0.0,
        }
    }
}

/// glTF `alphaMode`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum AlphaMode {
    #[default]
    Opaque,
    /// Alpha-tested ("cutout"): fragments with albedo alpha below the cutoff are discarded, in the
    /// G-buffer and in shadow maps.
    Mask(f32),
    /// Drawn after the opaque scene by the `transparent` pass, blended back to front. Casts no
    /// shadows and doesn't block GI rays.
    Blend,
}

#[derive(Debug, Clone)]
pub struct Mesh {
    /// Shared by every mesh cloned from this one: the GPU keeps one copy per pair of allocations
    /// (`GeometryArena`), and meshes sharing it are drawn instanced.
    pub indices: Arc<[u32]>,
    pub vertices: Arc<[Vertex]>,
    /// Coarser versions of `indices` over the same vertices, finest first (`Lod`), all in
    /// `lod_indices`. Drawn in place of `indices` when their error is under a pixel; the GI BVH,
    /// picking and emissive lights use `indices`.
    pub lods: Arc<[Lod]>,
    pub lod_indices: Arc<[u32]>,
    pub albedo_texture: Option<Arc<TextureAsset>>,
    pub normal_texture: Option<Arc<TextureAsset>>,
    /// glTF layout: G = roughness, B = metallic, linear.
    pub metallic_roughness_texture: Option<Arc<TextureAsset>>,
    /// sRGB.
    pub emissive_texture: Option<Arc<TextureAsset>>,
    /// `KHR_materials_diffuse_transmission`'s textures: the factor in A (linear), and the color in
    /// RGB (sRGB), multiplying `MaterialFactors::diffuse_transmission` / `_color`.
    pub diffuse_transmission_texture: Option<Arc<TextureAsset>>,
    pub diffuse_transmission_color_texture: Option<Arc<TextureAsset>>,
    /// Height in R (linear), 1 at the surface and 0 `MaterialFactors::displacement` under it, which
    /// `gbuffer` traces per pixel. Not for blended meshes.
    pub displacement_texture: Option<Arc<TextureAsset>>,
    pub material: MaterialFactors,
    pub alpha_mode: AlphaMode,
    /// Rendered without back-face culling, with normals flipped on back faces.
    pub double_sided: bool,
    /// Off for small moving things near lamps (moths): one that moves has `shadow` redraw the
    /// pages under it of every light it is near, every frame.
    pub casts_shadow: bool,
    /// Local-to-world transform, read every frame, in f64 so it stays precise far from the world's
    /// origin. Vertices stay in local space. Identity for a skinned mesh, whose joint matrices place it.
    pub transform: DMat4,
    pub skin: Option<Skin>,
    /// A terrain tile: `gbuffer` shades it with these splat-blended layers instead of the textures
    /// above (which other passes, and the GI's averaged material, still use).
    pub terrain: Option<Arc<TerrainMaterial>>,
    /// Share of its pixels drawn, dithered (`gbuffer`): 1 draws all of them; a mesh fading in at
    /// `t` draws the pixels one fading out at `-(1 - t)` leaves, so the two crossfade.
    pub fade: f32,
}

/// `count` indices from `start` in `Mesh::lod_indices`, the mesh simplified so its surface strays
/// at most `error` (mesh-local units) from the full one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lod {
    pub start: u32,
    pub count: u32,
    pub error: f32,
}

/// A vertex's four joints (indices into `Skin::joint_matrices`) and their weights.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SkinWeights {
    pub joints: [u32; 4],
    /// Sum to 1.
    pub weights: [f32; 4],
}

/// Linear blend skinning: the `GeometryArena` writes each frame's skinned vertices (world space)
/// into the mesh's own range of the vertex buffer, which every pass then draws.
#[derive(Debug, Clone)]
pub struct Skin {
    /// One per vertex, shared like `Mesh::vertices`.
    pub weights: Arc<[SkinWeights]>,
    /// Each joint's world matrix times its inverse bind matrix, set by whatever animates it.
    pub joint_matrices: Vec<DMat4>,
}

impl Default for Mesh {
    fn default() -> Self {
        Self {
            indices: Arc::new([]),
            vertices: Arc::new([]),
            lods: Arc::new([]),
            lod_indices: Arc::new([]),
            albedo_texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
            emissive_texture: None,
            diffuse_transmission_texture: None,
            diffuse_transmission_color_texture: None,
            displacement_texture: None,
            material: MaterialFactors::default(),
            alpha_mode: AlphaMode::Opaque,
            double_sided: false,
            casts_shadow: true,
            transform: DMat4::identity(),
            skin: None,
            terrain: None,
            fade: 1.0,
        }
    }
}

impl Mesh {
    pub fn new(
        vertices: Vec<Vertex>,
        indices: Vec<u32>,
        albedo_texture: Option<Arc<TextureAsset>>,
        normal_texture: Option<Arc<TextureAsset>>,
    ) -> Self {
        Self {
            indices: indices.into(),
            vertices: vertices.into(),
            lods: Arc::new([]),
            lod_indices: Arc::new([]),
            albedo_texture,
            normal_texture,
            metallic_roughness_texture: None,
            emissive_texture: None,
            diffuse_transmission_texture: None,
            diffuse_transmission_color_texture: None,
            displacement_texture: None,
            material: MaterialFactors::default(),
            alpha_mode: AlphaMode::Opaque,
            double_sided: false,
            casts_shadow: true,
            transform: DMat4::identity(),
            skin: None,
            terrain: None,
            fade: 1.0,
        }
    }

    pub fn with_material(
        mut self,
        material: MaterialFactors,
        metallic_roughness_texture: Option<Arc<TextureAsset>>,
        emissive_texture: Option<Arc<TextureAsset>>,
    ) -> Self {
        self.material = material;
        self.metallic_roughness_texture = metallic_roughness_texture;
        self.emissive_texture = emissive_texture;
        self
    }

    pub fn with_diffuse_transmission_textures(mut self, factor: Option<Arc<TextureAsset>>, color: Option<Arc<TextureAsset>>) -> Self {
        self.diffuse_transmission_texture = factor;
        self.diffuse_transmission_color_texture = color;
        self
    }

    pub fn with_alpha_mode(mut self, alpha_mode: AlphaMode) -> Self {
        self.alpha_mode = alpha_mode;
        self
    }

    pub fn alpha_cutoff(&self) -> Option<f32> {
        match self.alpha_mode {
            AlphaMode::Mask(cutoff) => Some(cutoff),
            AlphaMode::Opaque | AlphaMode::Blend => None,
        }
    }

    pub fn is_blended(&self) -> bool {
        self.alpha_mode == AlphaMode::Blend
    }

    pub fn with_double_sided(mut self, double_sided: bool) -> Self {
        self.double_sided = double_sided;
        self
    }

    /// Needs the alpha-tested / double-sided path rather than the plain opaque one.
    pub fn is_masked(&self) -> bool {
        self.alpha_cutoff().is_some() || self.double_sided
    }

    pub fn with_transform(mut self, transform: DMat4) -> Self {
        self.transform = transform;
        self
    }

    pub fn get_vertex_buffer_content(&self) -> &[u8] {
        bytemuck::cast_slice(&self.vertices)
    }

    pub fn get_indices_buffer_content(&self) -> &[u8] {
        bytemuck::cast_slice(&self.indices)
    }
}

impl Entity for Mesh {}
