use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use crate::{
    mesh::Mesh,
    pass::mipmap::{MipGenerator, TextureKind, mip_level_count},
    terrain::{MAX_TERRAIN_LAYERS, TerrainMaterial},
    texture::TextureAsset,
};

/// `TextureAsset::id`s of a mesh's material (albedo, normal, metallic-roughness, emissive, diffuse
/// transmission factor and color), 0 for none.
pub type MaterialKey = (u64, u64, u64, u64, u64, u64);

fn texture_key(texture: &Option<Arc<TextureAsset>>) -> u64 {
    texture.as_ref().map_or(0, |t| t.id())
}

pub fn material_key(mesh: &Mesh) -> MaterialKey {
    (
        texture_key(&mesh.albedo_texture),
        texture_key(&mesh.normal_texture),
        texture_key(&mesh.metallic_roughness_texture),
        texture_key(&mesh.emissive_texture),
        texture_key(&mesh.diffuse_transmission_texture),
        texture_key(&mesh.diffuse_transmission_color_texture),
    )
}

/// The alpha test `mesh`'s albedo texture is sampled with: its cutoff divided by the base color
/// factor's alpha, which multiplies the texture's.
pub(crate) fn albedo_alpha_cutoff(mesh: &Mesh) -> Option<f32> {
    mesh.alpha_cutoff().map(|cutoff| (cutoff / mesh.material.base_color[3].max(1e-3)).min(1.0))
}

/// A mesh's material textures, in `MaterialKey` order, with how each is uploaded.
fn mesh_textures(mesh: &Mesh) -> [(&Option<Arc<TextureAsset>>, TextureKind); 6] {
    [
        (&mesh.albedo_texture, TextureKind::Color { alpha_cutoff: albedo_alpha_cutoff(mesh) }),
        (&mesh.normal_texture, TextureKind::Normal),
        (&mesh.metallic_roughness_texture, TextureKind::Linear { alpha_cutoff: None }),
        (&mesh.emissive_texture, TextureKind::Color { alpha_cutoff: None }),
        (&mesh.diffuse_transmission_texture, TextureKind::Linear { alpha_cutoff: None }),
        (&mesh.diffuse_transmission_color_texture, TextureKind::Color { alpha_cutoff: None }),
    ]
}

fn material_sampler(device: &wgpu::Device, label: &str) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some(label),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        anisotropy_clamp: 16,
        ..Default::default()
    })
}

/// The white and flat-normal fallbacks for missing textures.
fn fallbacks(device: &wgpu::Device, queue: &wgpu::Queue, mips: &MipGenerator, label: &str) -> [(wgpu::Texture, wgpu::TextureView); 2] {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
    let white = TextureAsset::new(1, 1, vec![255, 255, 255, 255]);
    let white = mips.upload(device, queue, &mut encoder, &white, TextureKind::Color { alpha_cutoff: None });
    // [128, 128, 255] decodes to (0, 0, 1) in tangent space — a flat normal map
    let flat = TextureAsset::new(1, 1, vec![128, 128, 255, 255]);
    let flat = mips.upload(device, queue, &mut encoder, &flat, TextureKind::Normal);
    queue.submit([encoder.finish()]);
    [white, flat]
}

/// GPU copies of mesh material textures and one bind group per material: albedo, normal,
/// metallic-roughness and emissive textures at bindings 0–3, a repeating trilinear, 16×
/// anisotropic sampler at 4, and the diffuse transmission factor and color textures at 5–6 (only
/// `gbuffer.wgsl` samples those). Textures get full mip chains (see `MipGenerator`); albedo of
/// alpha-tested meshes keeps its alpha coverage per mip.
/// Missing textures use white / flat / white / white / white / white fallbacks (glTF emissive is factor × texture,
/// so no texture means the factor alone).
pub struct MaterialTextures {
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// Keyed by `TextureAsset::id`. Entries no mesh uses any more are dropped by `prepare`.
    textures: HashMap<u64, (wgpu::Texture, wgpu::TextureView)>,
    bind_groups: HashMap<MaterialKey, wgpu::BindGroup>,
    fallback_white: (wgpu::Texture, wgpu::TextureView),
    fallback_normal: (wgpu::Texture, wgpu::TextureView),
    fallback_bind_group: wgpu::BindGroup,
    mips: MipGenerator,
    max_size: u32,
}

impl MaterialTextures {
    /// Textures are uploaded from the first mip no wider or taller than `max_size`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, max_size: u32) -> Self {
        let texture_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            count: None,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                multisampled: false,
                view_dimension: wgpu::TextureViewDimension::D2,
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
            },
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                texture_entry(0),
                texture_entry(1),
                texture_entry(2),
                texture_entry(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    count: None,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                },
                texture_entry(5),
                texture_entry(6),
            ],
        });

        let sampler = material_sampler(device, label);
        let mips = MipGenerator::new(device);
        let [fallback_white, fallback_normal] = fallbacks(device, queue, &mips, label);

        let fallback_bind_group = Self::create_bind_group(
            device,
            &layout,
            &sampler,
            [&fallback_white.1, &fallback_normal.1, &fallback_white.1, &fallback_white.1, &fallback_white.1, &fallback_white.1],
        );

        Self {
            layout,
            sampler,
            textures: HashMap::new(),
            bind_groups: HashMap::new(),
            fallback_white,
            fallback_normal,
            fallback_bind_group,
            mips,
            max_size,
        }
    }

    pub fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    fn create_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        views: [&wgpu::TextureView; 6],
    ) -> wgpu::BindGroup {
        let [albedo, normal, metallic_roughness, emissive, transmission, transmission_color] = views;
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(albedo) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(normal) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(metallic_roughness) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(emissive) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(sampler) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(transmission) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(transmission_color) },
            ],
        })
    }

    /// Uploads the textures of `meshes` that aren't on the GPU yet (their mip chains are recorded
    /// into `encoder`) and builds their bind groups, then drops textures and bind groups none of
    /// them use. Call before opening the render pass. A texture keeps the kind it was first
    /// uploaded with, so an albedo shared by an alpha-tested and an opaque mesh keeps one cutoff.
    pub fn prepare<'m>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        meshes: impl IntoIterator<Item = &'m Mesh>,
    ) {
        let mut live: HashSet<u64> = HashSet::from([0]);
        let mut live_keys: HashSet<MaterialKey> = HashSet::new();
        for mesh in meshes {
            // A key names all six textures, so meshes sharing one add nothing.
            let key = material_key(mesh);
            if !live_keys.insert(key) {
                continue;
            }
            for (texture, kind) in mesh_textures(mesh) {
                if let Some(tex) = texture {
                    live.insert(tex.id());
                    let base = tex.width.max(tex.height).div_ceil(self.max_size).next_power_of_two().ilog2();
                    self.textures
                        .entry(tex.id())
                        .or_insert_with(|| self.mips.upload_from(device, queue, encoder, tex, kind, base));
                }
            }

            if !self.bind_groups.contains_key(&key) {
                let (albedo, normal, mr, emissive, transmission, transmission_color) = key;
                let textures = &self.textures;
                let white = &self.fallback_white.1;
                let view = |id: u64, fallback| textures.get(&id).map_or(fallback, |(_, v)| v);
                let views = [
                    view(albedo, white),
                    view(normal, &self.fallback_normal.1),
                    view(mr, white),
                    view(emissive, white),
                    view(transmission, white),
                    view(transmission_color, white),
                ];
                let bind_group = Self::create_bind_group(device, &self.layout, &self.sampler, views);
                self.bind_groups.insert(key, bind_group);
            }
        }

        self.textures.retain(|id, _| live.contains(id));
        self.bind_groups.retain(|key, _| live_keys.contains(key));
    }

    pub fn bind_group(&self, key: MaterialKey) -> &wgpu::BindGroup {
        self.bind_groups.get(&key).unwrap_or(&self.fallback_bind_group)
    }
}

/// Most textures `BindlessTextures` holds at once; more fall back to white (with a warning).
pub const MAX_BINDLESS_TEXTURES: u32 = 4096;
/// Slots of the fallbacks for a missing texture.
const WHITE_SLOT: u32 = 0;
const FLAT_NORMAL_SLOT: u32 = 1;
/// Mip levels of detail kept beyond what `wanted_base` measures, for UVs denser than the mesh's
/// average and the sampler's anisotropic footprint.
const STREAMING_DETAIL_BIAS: f32 = 1.0;
/// Bytes of source texels re-uploaded per frame at a new base mip (at least one texture). New
/// textures don't count: they upload at once.
const REBASE_BYTES_PER_FRAME: usize = 64 << 20;

/// `u32`s per instance slot in `gbuffer.wgsl`'s `material_slots`: the six `MaterialKey` textures'
/// slots, then for a terrain tile its layer count (0 for other meshes), its splat map's slot, its
/// layers' albedo, normal and metallic-roughness slots (4 each) and their tilings (`f32` bits).
pub const MATERIAL_RECORD: usize = 24;
const TERRAIN_LAYER_COUNT: usize = 6;
const TERRAIN_SPLAT: usize = 7;
const TERRAIN_ALBEDO: usize = 8;
const TERRAIN_NORMAL: usize = 12;
const TERRAIN_METALLIC_ROUGHNESS: usize = 16;
const TERRAIN_TILING: usize = 20;

fn layer_tiling(tiling: f32) -> f32 {
    if tiling > 0.0 { tiling } else { 1.0 }
}

/// A terrain material's textures with their kinds and how many times each repeats over the
/// terrain's UVs (1 for the splat map).
fn terrain_textures(material: &TerrainMaterial) -> impl Iterator<Item = (&Arc<TextureAsset>, TextureKind, f32)> {
    let splat = material.splat.iter().map(|t| (t, TextureKind::Linear { alpha_cutoff: None }, 1.0));
    let layers = material.layers.iter().take(MAX_TERRAIN_LAYERS).flat_map(|layer| {
        let tiling = layer_tiling(layer.tiling);
        [
            (&layer.albedo, TextureKind::Color { alpha_cutoff: None }),
            (&layer.normal, TextureKind::Normal),
            (&layer.metallic_roughness, TextureKind::Linear { alpha_cutoff: None }),
        ]
        .into_iter()
        .filter_map(move |(texture, kind)| texture.as_ref().map(|t| (t, kind, tiling)))
    });
    splat.chain(layers)
}

/// The first mip `texture` needs where a pixel spans `2^uv_lod` UV units.
fn wanted_base(texture: &TextureAsset, uv_lod: f32) -> u32 {
    let levels = mip_level_count(texture.width, texture.height);
    let lod = (levels - 1) as f32 + uv_lod - STREAMING_DETAIL_BIAS;
    // NaN (no UV density, so 0 × ∞) and -∞ (0 UV per pixel) both mean full detail.
    let lod = if lod.is_nan() { 0.0 } else { lod.floor().max(0.0) };
    (lod as u32).min(levels - 1)
}

/// A texture in `BindlessTextures`.
struct Resident {
    slot: u32,
    /// The source's mip the texture starts at.
    base: u32,
    /// Source texel bytes; the GPU holds about `4/3 · bytes / 4^base`.
    bytes: usize,
    kind: TextureKind,
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
}

/// GPU copies of mesh material textures in one binding array (`binding_array<texture_2d<f32>,
/// MAX_BINDLESS_TEXTURES>` at binding 0, the material sampler at 1), so meshes with different
/// materials can share a draw: each mesh's textures are slots into the array (`slots`). Textures
/// are uploaded as `MaterialTextures` does, but streamed: each holds only the mips from the finest
/// one its meshes need on screen (`wanted_base`) down, re-uploaded when that changes. The bind
/// group is rebuilt when a texture comes, goes or changes base.
pub struct BindlessTextures {
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// Keyed by `TextureAsset::id`. Ones no mesh uses are dropped by `prepare`.
    textures: HashMap<u64, Resident>,
    /// `prepare`'s per-frame (base, texture, kind) by `TextureAsset::id`, kept for its capacity.
    wanted: HashMap<u64, (u32, Arc<TextureAsset>, TextureKind)>,
    /// Slots of dropped textures, reused before `next`.
    free: Vec<u32>,
    next: u32,
    fallbacks: [(wgpu::Texture, wgpu::TextureView); 2],
    bind_group: Option<wgpu::BindGroup>,
    warned_full: bool,
    mips: MipGenerator,
}

impl BindlessTextures {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, label: &str) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: std::num::NonZeroU32::new(MAX_BINDLESS_TEXTURES),
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let mips = MipGenerator::new(device);
        Self {
            layout,
            sampler: material_sampler(device, label),
            textures: HashMap::new(),
            wanted: HashMap::new(),
            free: Vec::new(),
            next: FLAT_NORMAL_SLOT + 1,
            fallbacks: fallbacks(device, queue, &mips, label),
            bind_group: None,
            warned_full: false,
            mips,
        }
    }

    pub fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// Uploads the textures of `meshes` that aren't on the GPU yet (mip chains recorded into
    /// `encoder`), drops the ones none of them use, re-uploads ones at a new base mip (finer at
    /// once, coarser only two levels past what they hold, so a camera hovering at a threshold
    /// doesn't churn; up to `REBASE_BYTES_PER_FRAME`, finer first), and rebuilds the bind group if
    /// any of that happened. Each mesh comes with its `GeometryArena::uv_per_pixel`. Call before
    /// opening the render pass. A texture keeps the kind it was first uploaded with.
    pub fn prepare<'m>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        meshes: impl IntoIterator<Item = (&'m Mesh, f32)>,
    ) {
        let wanted = &mut self.wanted;
        wanted.clear();
        let mut want = |tex: &Arc<TextureAsset>, kind, uv_lod| {
            let base = wanted_base(tex, uv_lod);
            wanted.entry(tex.id()).and_modify(|w| w.0 = w.0.min(base)).or_insert_with(|| (base, Arc::clone(tex), kind));
        };
        for (mesh, uv_per_pixel) in meshes {
            let uv_lod = uv_per_pixel.log2();
            for (texture, kind) in mesh_textures(mesh) {
                if let Some(tex) = texture {
                    want(tex, kind, uv_lod);
                }
            }
            for (tex, kind, tiling) in mesh.terrain.iter().flat_map(|t| terrain_textures(t)) {
                want(tex, kind, uv_lod + tiling.log2());
            }
        }
        let mut changed = self.bind_group.is_none();
        let free = &mut self.free;
        self.textures.retain(|id, resident| {
            let keep = wanted.contains_key(id);
            if !keep {
                free.push(resident.slot);
                changed = true;
            }
            keep
        });

        // (levels finer, id, base): coarser ones have negative levels finer.
        let mut rebases: Vec<(i64, u64, u32)> = Vec::new();
        for (&id, &(base, ref tex, kind)) in wanted.iter() {
            if let Some(resident) = self.textures.get(&id) {
                if base < resident.base || base > resident.base + 1 {
                    rebases.push((i64::from(resident.base) - i64::from(base), id, base));
                }
                continue;
            }
            let Some(slot) = self.free.pop().or_else(|| (self.next < MAX_BINDLESS_TEXTURES).then(|| {
                self.next += 1;
                self.next - 1
            })) else {
                if !std::mem::replace(&mut self.warned_full, true) {
                    log::warn!("over {MAX_BINDLESS_TEXTURES} material textures: the rest draw as white");
                }
                continue;
            };
            let (texture, view) = self.mips.upload_from(device, queue, encoder, tex, kind, base);
            self.textures.insert(id, Resident { slot, base, bytes: tex.data.len(), kind, _texture: texture, view });
            changed = true;
        }

        rebases.sort_unstable_by_key(|&(finer, id, _)| (std::cmp::Reverse(finer), id));
        let mut budget = REBASE_BYTES_PER_FRAME;
        for (i, (_, id, base)) in rebases.into_iter().enumerate() {
            let tex = &wanted[&id].1;
            if i > 0 && tex.data.len() > budget {
                break;
            }
            budget = budget.saturating_sub(tex.data.len());
            let resident = self.textures.get_mut(&id).expect("rebases are resident");
            let (texture, view) = self.mips.upload_from(device, queue, encoder, tex, resident.kind, base);
            (resident.base, resident._texture, resident.view) = (base, texture, view);
            changed = true;
        }

        if changed {
            if log::log_enabled!(log::Level::Debug) {
                let full: usize = self.textures.values().map(|r| r.bytes).sum();
                let resident: usize = self.textures.values().map(|r| r.bytes >> (2 * r.base)).sum();
                log::debug!("material textures: {} resident, {} of {} MiB", self.textures.len(), (resident * 4 / 3) >> 20, (full * 4 / 3) >> 20);
            }
            let [(_, white), (_, flat)] = &self.fallbacks;
            let mut views = vec![white; self.next as usize];
            views[FLAT_NORMAL_SLOT as usize] = flat;
            for resident in self.textures.values() {
                views[resident.slot as usize] = &resident.view;
            }
            self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bindless_textures"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureViewArray(&views) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            }));
        }
    }

    /// `prepare`'s bind group; `None` before the first `prepare`.
    pub fn bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.bind_group.as_ref()
    }

    fn slot(&self, texture: &Option<Arc<TextureAsset>>, fallback: u32) -> u32 {
        texture.as_ref().and_then(|t| self.textures.get(&t.id())).map_or(fallback, |r| r.slot)
    }

    /// `mesh`'s `MATERIAL_RECORD`.
    pub fn slots(&self, mesh: &Mesh) -> [u32; MATERIAL_RECORD] {
        let mut record = [WHITE_SLOT; MATERIAL_RECORD];
        for (i, (texture, _)) in mesh_textures(mesh).into_iter().enumerate() {
            record[i] = self.slot(texture, if i == 1 { FLAT_NORMAL_SLOT } else { WHITE_SLOT });
        }
        record[TERRAIN_LAYER_COUNT] = 0;
        if let Some(terrain) = &mesh.terrain {
            record[TERRAIN_SPLAT] = self.slot(&terrain.splat, WHITE_SLOT);
            for (i, layer) in terrain.layers.iter().take(MAX_TERRAIN_LAYERS).enumerate() {
                record[TERRAIN_LAYER_COUNT] += 1;
                record[TERRAIN_ALBEDO + i] = self.slot(&layer.albedo, WHITE_SLOT);
                record[TERRAIN_NORMAL + i] = self.slot(&layer.normal, FLAT_NORMAL_SLOT);
                record[TERRAIN_METALLIC_ROUGHNESS + i] = self.slot(&layer.metallic_roughness, WHITE_SLOT);
                record[TERRAIN_TILING + i] = layer_tiling(layer.tiling).to_bits();
            }
        }
        record
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wanted_base_follows_texels_per_pixel() {
        let texture = TextureAsset::new(1024, 512, vec![0; 1024 * 512 * 4]);
        let at = |uv_per_pixel: f32| wanted_base(&texture, uv_per_pixel.log2());
        // One texel per pixel: full detail.
        assert_eq!(at(1.0 / 1024.0), 0);
        // 16 texels per pixel is mip 4, less the bias.
        assert_eq!(at(16.0 / 1024.0), 4 - STREAMING_DETAIL_BIAS as u32);
        // Never past the last level.
        assert_eq!(at(1e6), 10);
        assert_eq!(at(0.0), 0);
        assert_eq!(at(f32::NAN), 0);
    }
}
