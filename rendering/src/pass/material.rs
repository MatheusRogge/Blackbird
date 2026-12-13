use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use crate::{
    mesh::Mesh,
    pass::mipmap::{MipGenerator, TextureKind},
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
}

impl MaterialTextures {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, label: &str) -> Self {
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
            for (texture, kind) in mesh_textures(mesh) {
                if let Some(tex) = texture {
                    live.insert(tex.id());
                    self.textures
                        .entry(tex.id())
                        .or_insert_with(|| self.mips.upload(device, queue, encoder, tex, kind));
                }
            }

            let key = material_key(mesh);
            live_keys.insert(key);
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

/// GPU copies of mesh material textures in one binding array (`binding_array<texture_2d<f32>,
/// MAX_BINDLESS_TEXTURES>` at binding 0, the material sampler at 1), so meshes with different
/// materials can share a draw: each mesh's textures are slots into the array (`slots`). Textures
/// are uploaded as `MaterialTextures` does; the bind group is rebuilt when one comes or goes.
pub struct BindlessTextures {
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// Keyed by `TextureAsset::id`: (slot, texture, view). Ones no mesh uses are dropped by `prepare`.
    textures: HashMap<u64, (u32, wgpu::Texture, wgpu::TextureView)>,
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
    /// `encoder`), drops the ones none of them use, and rebuilds the bind group if either happened.
    /// Call before opening the render pass. A texture keeps the kind it was first uploaded with.
    pub fn prepare<'m>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        meshes: impl IntoIterator<Item = &'m Mesh>,
    ) {
        let mut live: HashSet<u64> = HashSet::new();
        let mut changed = self.bind_group.is_none();
        for mesh in meshes {
            for (texture, kind) in mesh_textures(mesh) {
                let Some(tex) = texture else { continue };
                live.insert(tex.id());
                if self.textures.contains_key(&tex.id()) {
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
                let (texture, view) = self.mips.upload(device, queue, encoder, tex, kind);
                self.textures.insert(tex.id(), (slot, texture, view));
                changed = true;
            }
        }
        let free = &mut self.free;
        self.textures.retain(|id, (slot, _, _)| {
            let keep = live.contains(id);
            if !keep {
                free.push(*slot);
                changed = true;
            }
            keep
        });
        if changed {
            let [(_, white), (_, flat)] = &self.fallbacks;
            let mut views = vec![white; self.next as usize];
            views[FLAT_NORMAL_SLOT as usize] = flat;
            for (slot, _, view) in self.textures.values() {
                views[*slot as usize] = view;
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

    /// `mesh`'s texture slots in `MaterialKey` order, padded to 8 for the shader's array stride.
    pub fn slots(&self, mesh: &Mesh) -> [u32; 8] {
        let mut slots = [WHITE_SLOT; 8];
        for (i, (texture, _)) in mesh_textures(mesh).into_iter().enumerate() {
            let fallback = if i == 1 { FLAT_NORMAL_SLOT } else { WHITE_SLOT };
            slots[i] = texture.as_ref().and_then(|t| self.textures.get(&t.id())).map_or(fallback, |(slot, _, _)| *slot);
        }
        slots
    }
}
