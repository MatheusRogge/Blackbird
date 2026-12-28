pub mod animation;
pub mod camera;
pub mod lights;
pub mod objects;
pub mod streaming;
pub mod ocean;
pub mod particles;
pub mod displacement;
pub mod subsurface;
pub mod terrain;
pub mod weather;
pub mod hair;
mod hlod;
mod lod;
pub mod interactions;
pub mod wet;

use assets::{Asset, AssetError, AssetResolver, LoadContext};
use engine_core::{entity::EntityKey, world::World};
use gltf::{Gltf, buffer, image, image::Format, mesh::util::ReadIndices};
use rayon::prelude::*;
use rendering::{
    TextureAsset,
    camera::Camera,
    mesh::{AlphaMode, DMat4, Mat4, MaterialFactors, Mesh, Skin, SkinWeights, Vertex},
    origin::{dmat4, dvec3, mat4},
};
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet, VecDeque},
    path::Path,
    sync::{
        Arc, Mutex, OnceLock,
        mpsc::{self, Receiver},
    },
    time::{Duration, Instant},
};
use thiserror::Error;
use ultraviolet::{DVec3, Vec4};

#[derive(Error, Debug)]
pub enum GLTFAssetError {
    #[error(transparent)]
    Asset(#[from] AssetError),

    #[error(transparent)]
    DocumentError(#[from] gltf::Error),

    #[error("image {uri}: {source}")]
    Image { uri: String, source: ::image::ImageError },
}

impl From<GLTFAssetError> for AssetError {
    fn from(value: GLTFAssetError) -> Self {
        match value {
            GLTFAssetError::Asset(e) => e,
            other => AssetError::Other(format!("GLTF document error: {other}")),
        }
    }
}

/// A built primitive and its material's index (`None` for the default material).
type Primitive = (Mesh, Option<usize>);

pub struct GLTFAsset {
    pub document: gltf::Document,
    pub buffers: Vec<gltf::buffer::Data>,
    pub images: Vec<gltf::image::Data>,
    /// The scene's `terrain::TerrainData`, built; `None` without one or if it failed to load (logged).
    pub terrain: Option<Arc<terrain::LoadedTerrain>>,
    /// Each image's file content hash; `None` for an embedded one.
    image_keys: Vec<Option<u64>>,
    /// Each glTF mesh's primitives, built once and shared by every `GltfScene` of this asset.
    archetypes: Vec<OnceLock<Vec<Primitive>>>,
    textures: Mutex<TextureCache>,
}

impl GLTFAsset {
    pub fn new(document: gltf::Document, buffers: Vec<buffer::Data>, images: Vec<image::Data>, terrain: Option<Arc<terrain::LoadedTerrain>>) -> Self {
        let image_keys = vec![None; images.len()];
        Self::with_image_keys(document, buffers, images, image_keys, terrain)
    }

    fn with_image_keys(
        document: gltf::Document,
        buffers: Vec<buffer::Data>,
        images: Vec<image::Data>,
        image_keys: Vec<Option<u64>>,
        terrain: Option<Arc<terrain::LoadedTerrain>>,
    ) -> Self {
        let archetypes = document.meshes().map(|_| OnceLock::new()).collect();
        Self { document, buffers, images, terrain, image_keys, archetypes, textures: Mutex::default() }
    }

    /// glTF mesh `index`'s primitives, built on first use.
    fn archetype(&self, index: usize) -> &[Primitive] {
        self.archetypes[index].get_or_init(|| {
            let mesh = self.document.meshes().nth(index).expect("an archetype per document mesh");
            let mut textures = self.textures.lock().expect("gltf texture cache poisoned");
            build_mesh_primitives(&self.document, &mesh, &self.buffers, &self.images, &self.image_keys, &mut textures)
        })
    }
}

impl Asset for GLTFAsset {}

/// Loads `.gltf`/`.glb`. External buffers and images are read through the `LoadContext`, so
/// scenes load the same from loose files and from packs.
pub struct GLTFAssetResolver;

/// A relative URI naming a file next to the document, percent-decoded. `None` for data URIs.
pub fn external_uri(uri: &str) -> Option<Cow<'_, str>> {
    if uri.starts_with("data:") {
        return None;
    }
    Some(urlencoding::decode(uri).unwrap_or(Cow::Borrowed(uri)))
}

fn decode_image(bytes: &[u8], uri: &str) -> Result<image::Data, GLTFAssetError> {
    let rgba = ::image::load_from_memory(bytes)
        .map_err(|source| GLTFAssetError::Image { uri: uri.to_string(), source })?
        .into_rgba8();
    Ok(image::Data {
        width: rgba.width(),
        height: rgba.height(),
        format: Format::R8G8B8A8,
        pixels: rgba.into_raw(),
    })
}

/// Reads a file by URI (percent-decoded, relative to the document).
type ReadFile<'a> = dyn Fn(&str) -> Result<Vec<u8>, AssetError> + Sync + 'a;

/// An image, and its file's content hash (`None` for an embedded one).
fn load_image(read: &ReadFile<'_>, img: gltf::Image<'_>, buffers: &[buffer::Data]) -> Result<(image::Data, Option<u64>), GLTFAssetError> {
    Ok(match img.source() {
        image::Source::Uri { uri, .. } if let Some(file) = external_uri(uri) => {
            let bytes = read(&file)?;
            (decode_image(&bytes, uri)?, Some(assets::manifest::content_hash(&bytes)))
        }
        source => (image::Data::from_source(source, Some(Path::new("")), buffers)?, None),
    })
}

/// Parses a `.gltf` / `.glb` and reads its buffers and images, external ones through `read`.
type Document = (gltf::Document, Vec<buffer::Data>, Vec<image::Data>, Vec<Option<u64>>);

fn read_document(bytes: &[u8], read: &ReadFile<'_>) -> Result<Document, GLTFAssetError> {
    let Gltf { document, mut blob } = Gltf::from_slice(bytes)?;

    let mut buffers = Vec::new();
    for buffer in document.buffers() {
        let data = match buffer.source() {
            buffer::Source::Uri(uri) if let Some(file) = external_uri(uri) => {
                let mut data = read(&file)?;
                data.resize(data.len().next_multiple_of(4), 0);
                buffer::Data(data)
            }
            source => buffer::Data::from_source_and_blob(source, None, &mut blob)?,
        };
        if data.len() < buffer.length() {
            return Err(gltf::Error::BufferLength {
                buffer: buffer.index(),
                expected: buffer.length(),
                actual: data.len(),
            }
            .into());
        }
        buffers.push(data);
    }
    let images: Vec<gltf::Image<'_>> = document.images().collect();
    let (images, keys) = images.into_par_iter().map(|img| load_image(read, img, &buffers)).collect::<Result<Vec<_>, _>>()?.into_iter().unzip();
    Ok((document, buffers, images, keys))
}

/// The meshes of a `.gltf` / `.glb` file's default scene, each placed by its node's world
/// transform, with LODs; skins are dropped. External files are read through `read`.
pub(crate) fn read_model_meshes(bytes: &[u8], read: &ReadFile<'_>) -> Result<Vec<Mesh>, GLTFAssetError> {
    let (document, buffers, images, keys) = read_document(bytes, read)?;
    let mut textures = TextureCache::default();
    let mut out = Vec::new();
    for (node, world) in mesh_nodes(&document) {
        let Some(mesh) = document.nodes().nth(node).and_then(|n| n.mesh()) else { continue };
        for (mut built, _) in build_mesh_primitives(&document, &mesh, &buffers, &images, &keys, &mut textures) {
            if built.skin.take().is_some() {
                let (lods, lod_indices) = lod::build_lods(&built.vertices, &built.indices);
                (built.lods, built.lod_indices) = (lods.into(), lod_indices.into());
            }
            built.transform = world;
            out.push(built);
        }
    }
    Ok(out)
}

impl AssetResolver for GLTFAssetResolver {
    type Asset = GLTFAsset;
    type Error = GLTFAssetError;

    fn resolve(&self, ctx: &mut LoadContext<'_>) -> Result<Self::Asset, Self::Error> {
        let (document, buffers, images, keys) = read_document(ctx.bytes(), &|uri| ctx.read_relative(uri))?;
        let terrain = terrain::read_terrain(&document).and_then(|data| {
            terrain::load(&data, |uri| ctx.read_relative(&external_uri(uri).unwrap_or(Cow::Borrowed(uri))))
                .inspect_err(|e| log::warn!("{}: terrain: {e}", ctx.path().display()))
                .ok()
        });
        Ok(GLTFAsset::with_image_keys(document, buffers, images, keys, terrain.map(Arc::new)))
    }

    fn dependencies(&self, ctx: &LoadContext<'_>) -> Result<Vec<String>, Self::Error> {
        let document = Gltf::from_slice_without_validation(ctx.bytes())?.document;
        let buffers = document.buffers().filter_map(|b| match b.source() {
            buffer::Source::Uri(uri) => external_uri(uri),
            buffer::Source::Bin => None,
        });
        let images = document.images().filter_map(|i| match i.source() {
            image::Source::Uri { uri, .. } => external_uri(uri),
            image::Source::View { .. } => None,
        });
        // Placed models (`objects`) load as their own assets, so builds must ship them too.
        let objects = objects::read_objects(&document).unwrap_or_else(|e| {
            log::warn!("{}: invalid {}: {e}", ctx.path().display(), objects::EXTRAS_KEY);
            Vec::new()
        });
        let models: Vec<Cow<'_, str>> =
            objects.iter().filter_map(|o| o.model_uri().and_then(external_uri).map(|u| Cow::Owned(u.into_owned()))).collect();
        let terrain: Vec<Cow<'_, str>> = terrain::read_terrain(&document)
            .iter()
            .flat_map(|t| t.uris().filter_map(external_uri).map(|u| Cow::Owned(u.into_owned())).collect::<Vec<_>>())
            .collect();
        Ok(buffers.chain(images).chain(models).chain(terrain).map(Cow::into_owned).collect())
    }
}

fn image_to_texture_asset(img: &gltf::image::Data) -> Option<Arc<TextureAsset>> {
    let rgba: Vec<u8> = match img.format {
        Format::R8G8B8A8 => img.pixels.clone(),
        Format::R8G8B8 => img
            .pixels
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|&[r, g, b]| [r, g, b, 255])
            .collect(),
        other => {
            log::warn!("Unsupported image format: {:?} — skipping texture", other);
            return None;
        }
    };

    Some(Arc::new(TextureAsset::new(img.width, img.height, rgba)))
}

/// Live textures by image file content hash, shared across assets.
static SHARED_TEXTURES: Mutex<Vec<(u64, std::sync::Weak<TextureAsset>)>> = Mutex::new(Vec::new());

/// Decodes each image at most once, so primitives sharing a texture share one
/// `Arc` (and one GPU texture).
#[derive(Default)]
struct TextureCache {
    textures: HashMap<usize, Option<Arc<TextureAsset>>>,
}

impl TextureCache {
    fn get(&mut self, images: &[gltf::image::Data], keys: &[Option<u64>], texture: gltf::Texture<'_>) -> Option<Arc<TextureAsset>> {
        let index = texture.source().index();
        self.textures
            .entry(index)
            .or_insert_with(|| {
                let Some(key) = keys.get(index).copied().flatten() else { return images.get(index).and_then(image_to_texture_asset) };
                let mut shared = SHARED_TEXTURES.lock().expect("shared textures poisoned");
                shared.retain(|(_, t)| t.strong_count() > 0);
                if let Some(texture) = shared.iter().find(|(k, _)| *k == key).and_then(|(_, t)| t.upgrade()) {
                    return Some(texture);
                }
                let texture = images.get(index).and_then(image_to_texture_asset)?;
                shared.push((key, Arc::downgrade(&texture)));
                Some(texture)
            })
            .clone()
    }
}

/// Each primitive's `Mesh`, with its material's index (`None` for the default material).
fn build_mesh_primitives(
    document: &gltf::Document,
    mesh: &gltf::Mesh<'_>,
    buffers: &[gltf::buffer::Data],
    images: &[gltf::image::Data],
    image_keys: &[Option<u64>],
    textures: &mut TextureCache,
) -> Vec<(Mesh, Option<usize>)> {
    let mut out = Vec::new();

    for primitive in mesh.primitives() {
        let reader = primitive.reader(|e| buffers.get(e.index()).map(|e| e.0.as_slice()));

        let positions: Vec<[f32; 3]> = match reader.read_positions() {
            Some(it) => it.collect(),
            None => continue,
        };

        let mut vertices: Vec<Vertex> = positions
            .into_iter()
            .map(|position| Vertex {
                position,
                color: [1.0, 1.0, 1.0],
                normal: [0.0, 0.0, 0.0],
                uv: [0.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            })
            .collect();

        if let Some(normals) = reader.read_normals() {
            for (i, normal) in normals.enumerate() {
                if let Some(v) = vertices.get_mut(i) {
                    v.normal = normal;
                }
            }
        }

        if let Some(colors) = reader.read_colors(0) {
            for (i, color) in colors.into_rgb_f32().enumerate() {
                if let Some(v) = vertices.get_mut(i) {
                    v.color = color;
                }
            }
        }

        if let Some(uvs) = reader.read_tex_coords(0) {
            for (i, uv) in uvs.into_f32().enumerate() {
                if let Some(v) = vertices.get_mut(i) {
                    v.uv = uv;
                }
            }
        }

        if let Some(tangents) = reader.read_tangents() {
            for (i, tangent) in tangents.enumerate() {
                if let Some(v) = vertices.get_mut(i) {
                    v.tangent = tangent;
                }
            }
        }

        let skin = reader.read_joints(0).zip(reader.read_weights(0)).map(|(joints, weights)| {
            let mut weights: Vec<SkinWeights> = joints.into_u16().zip(weights.into_f32()).map(|(j, w)| skin_weights(j, w)).collect();
            weights.resize(vertices.len(), skin_weights([0; 4], [0.0; 4]));
            Skin { weights: weights.into(), joint_matrices: Vec::new() }
        });

        let mut indices: Vec<u32> = match reader.read_indices() {
            Some(ReadIndices::U32(iter)) => iter.collect(),
            Some(ReadIndices::U16(iter)) => iter.map(|e| e as u32).collect(),
            Some(ReadIndices::U8(iter)) => iter.map(|e| e as u32).collect(),
            None => (0..vertices.len() as u32).collect(),
        };
        if vertices.is_empty() || indices.iter().any(|&i| i as usize >= vertices.len()) {
            log::warn!("skipping primitive {} of mesh {}: no vertices or an index out of range", primitive.index(), mesh.index());
            continue;
        }

        let material = primitive.material();
        let pbr = material.pbr_metallic_roughness();

        let albedo_texture = pbr
            .base_color_texture()
            .and_then(|info| textures.get(images, image_keys, info.texture()));

        let normal_texture = material
            .normal_texture()
            .and_then(|info| textures.get(images, image_keys, info.texture()));

        let metallic_roughness_texture = pbr
            .metallic_roughness_texture()
            .and_then(|info| textures.get(images, image_keys, info.texture()));

        let emissive_texture = material
            .emissive_texture()
            .and_then(|info| textures.get(images, image_keys, info.texture()));

        // `KHR_materials_diffuse_transmission`'s textures, which the `gltf` crate doesn't parse.
        let mut extension_texture = |key: &str| {
            let index = material.extension_value(DIFFUSE_TRANSMISSION)?.get(key)?.get("index")?.as_u64()?;
            textures.get(images, image_keys, document.textures().nth(index as usize)?)
        };
        let diffuse_transmission_texture = extension_texture("diffuseTransmissionTexture");
        let diffuse_transmission_color_texture = extension_texture("diffuseTransmissionColorTexture");

        let displacement = displacement::read(&material);
        let mut displacement_texture = displacement
            .and_then(|d| document.textures().nth(d.texture))
            .and_then(|t| textures.get(images, image_keys, t));
        if let (Some(d), Some(spacing), None) = (displacement, displacement.and_then(|d| d.tessellation), &skin)
            && let Some(texture) = displacement_texture.take()
        {
            displacement::tessellate(&mut vertices, &mut indices, &texture, d.scale, spacing);
        }

        let volume = material.volume();
        let subsurface = subsurface::read(&material);
        let factors = MaterialFactors {
            base_color: pbr.base_color_factor(),
            metallic: pbr.metallic_factor(),
            roughness: pbr.roughness_factor(),
            emissive: material.emissive_factor(),
            emissive_strength: material.emissive_strength().unwrap_or(1.0),
            transmission: material.transmission().map_or(0.0, |t| t.transmission_factor()),
            ior: material.ior().unwrap_or(1.5),
            thickness: volume.as_ref().map_or(0.0, |v| v.thickness_factor()),
            attenuation_color: volume.as_ref().map_or([1.0; 3], |v| v.attenuation_color()),
            attenuation_distance: volume.as_ref().map_or(f32::INFINITY, |v| v.attenuation_distance()),
            wet: wet::read(&material),
            subsurface_radius: subsurface.map_or(0.0, |s| s.radius),
            subsurface_color: subsurface.map_or([1.0; 3], |s| s.color),
            subsurface_thickness: subsurface.map_or(0.0, |s| s.thickness),
            hair: hair::read(&material),
            displacement: displacement.map_or(0.0, |d| d.scale),
            ..layers(&material)
        };

        let alpha_mode = match material.alpha_mode() {
            gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
            gltf::material::AlphaMode::Mask => AlphaMode::Mask(material.alpha_cutoff().unwrap_or(0.5)),
            gltf::material::AlphaMode::Blend => AlphaMode::Blend,
        };
        let mut built = Mesh::new(vertices, indices, albedo_texture, normal_texture)
            .with_material(factors, metallic_roughness_texture, emissive_texture)
            .with_diffuse_transmission_textures(diffuse_transmission_texture, diffuse_transmission_color_texture)
            .with_alpha_mode(alpha_mode)
            .with_double_sided(material.double_sided());
        // A skinned mesh is drawn whole (its bounds move with the pose).
        if skin.is_none() {
            let (lods, lod_indices) = lod::build_lods(&built.vertices, &built.indices);
            (built.lods, built.lod_indices) = (lods.into(), lod_indices.into());
        }
        built.displacement_texture = displacement_texture;
        built.casts_shadow = casts_shadow(&material);
        built.skin = skin;
        out.push((built, material.index()));
    }

    out
}

const DIFFUSE_TRANSMISSION: &str = "KHR_materials_diffuse_transmission";

/// Weights normalized to sum to 1; a vertex with none follows its first joint.
fn skin_weights(joints: [u16; 4], weights: [f32; 4]) -> SkinWeights {
    let sum: f32 = weights.iter().sum();
    SkinWeights { joints: joints.map(u32::from), weights: if sum > 0.0 { weights.map(|w| w / sum) } else { [1.0, 0.0, 0.0, 0.0] } }
}

/// The factors of the material extensions the `gltf` crate doesn't parse:
/// `KHR_materials_diffuse_transmission`, `_clearcoat`, `_sheen` and `_anisotropy`. Their textures
/// are ignored, except diffuse transmission's (read in `build_mesh_primitives`).
fn layers(material: &gltf::Material<'_>) -> MaterialFactors {
    let number = |ext: &str, key: &str, default: f32| {
        material.extension_value(ext).and_then(|e| e.get(key)?.as_f64()).map_or(default, |v| v as f32)
    };
    let color = |ext: &str, key: &str, default: [f32; 3]| {
        material
            .extension_value(ext)
            .and_then(|e| e.get(key)?.as_array())
            .and_then(|c| match c.as_slice() {
                [r, g, b] => Some([r.as_f64()?, g.as_f64()?, b.as_f64()?].map(|v| v as f32)),
                _ => None,
            })
            .unwrap_or(default)
    };
    const CLEARCOAT: &str = "KHR_materials_clearcoat";
    const SHEEN: &str = "KHR_materials_sheen";
    const ANISOTROPY: &str = "KHR_materials_anisotropy";
    MaterialFactors {
        diffuse_transmission: number(DIFFUSE_TRANSMISSION, "diffuseTransmissionFactor", 0.0).clamp(0.0, 1.0),
        diffuse_transmission_color: color(DIFFUSE_TRANSMISSION, "diffuseTransmissionColorFactor", [1.0; 3]),
        clearcoat: number(CLEARCOAT, "clearcoatFactor", 0.0).clamp(0.0, 1.0),
        clearcoat_roughness: number(CLEARCOAT, "clearcoatRoughnessFactor", 0.0).clamp(0.0, 1.0),
        sheen_color: color(SHEEN, "sheenColorFactor", [0.0; 3]).map(|c| c.clamp(0.0, 1.0)),
        sheen_roughness: number(SHEEN, "sheenRoughnessFactor", 0.0).clamp(0.0, 1.0),
        anisotropy: number(ANISOTROPY, "anisotropyStrength", 0.0).clamp(0.0, 1.0),
        anisotropy_rotation: number(ANISOTROPY, "anisotropyRotation", 0.0),
        ..MaterialFactors::default()
    }
}

/// Matrix of a node's own transform, relative to its parent.
pub fn local_matrix(node: &gltf::Node<'_>) -> Mat4 {
    node.transform().matrix().into()
}

/// Calls `f` with every node of the default scene (or of all root nodes if there is none)
/// and its world matrix (composed in f64, so nodes far from the world's origin stay precise), in
/// depth-first order.
fn visit_scene<'a>(document: &'a gltf::Document, mut f: impl FnMut(gltf::Node<'a>, DMat4)) {
    fn visit<'a>(node: gltf::Node<'a>, parent: DMat4, f: &mut impl FnMut(gltf::Node<'a>, DMat4)) {
        let world = parent * dmat4(local_matrix(&node));
        f(node.clone(), world);
        for child in node.children() {
            visit(child, world, f);
        }
    }

    let roots: Vec<gltf::Node<'_>> = match document.default_scene().or_else(|| document.scenes().next()) {
        Some(scene) => scene.nodes().collect(),
        None => {
            let children: HashSet<usize> = document
                .nodes()
                .flat_map(|n| n.children().map(|c| c.index()))
                .collect();
            document.nodes().filter(|n| !children.contains(&n.index())).collect()
        }
    };

    for root in roots {
        visit(root, DMat4::identity(), &mut f);
    }
}

/// A glTF skin: its joint nodes and their inverse bind matrices.
pub(crate) struct SkinData {
    pub(crate) joints: Vec<usize>,
    inverse_binds: Vec<Mat4>,
}

impl SkinData {
    fn read(skin: &gltf::Skin<'_>, buffers: &[gltf::buffer::Data]) -> Self {
        let joints: Vec<usize> = skin.joints().map(|j| j.index()).collect();
        let inverse_binds = skin
            .reader(|b| buffers.get(b.index()).map(|d| d.0.as_slice()))
            .read_inverse_bind_matrices()
            .map_or_else(|| vec![Mat4::identity(); joints.len()], |it| it.map(Mat4::from).collect());
        Self { joints, inverse_binds }
    }

    /// Each joint's world matrix (by node, identity for a node it can't place) times its inverse
    /// bind matrix: the matrices `Skin::joint_matrices` holds.
    pub(crate) fn joint_matrices(&self, world: impl Fn(usize) -> Option<DMat4>) -> Vec<DMat4> {
        self.joints.iter().zip(&self.inverse_binds).map(|(&j, &ib)| world(j).unwrap_or_else(DMat4::identity) * dmat4(ib)).collect()
    }
}

fn mesh_nodes(document: &gltf::Document) -> Vec<(usize, DMat4)> {
    let mut out = Vec::new();
    visit_scene(document, |node, world| {
        if node.mesh().is_some() {
            out.push((node.index(), world));
        }
    });
    out
}

pub struct GltfScene {
    asset: Arc<GLTFAsset>,
    /// Applied on top of every node's world transform (`with_root`).
    root: DMat4,
    pending: Vec<(usize, DMat4)>,
    next_node: usize,
    cameras_loaded: bool,
    /// The `Terrain` and its tiles, spawned by the first `load_batch`.
    terrain_entities: Vec<EntityKey>,
    /// Primitives by glTF mesh, built once and cloned for each node using the mesh, so the nodes
    /// share their geometry (`Mesh::vertices` / `indices`). Dropped once loading is done.
    built_meshes: HashMap<usize, Vec<(Mesh, Option<usize>)>>,
    /// Meshes the `gltf_build` thread has built (`spawn_builder`).
    builds: Option<Receiver<BuiltMesh>>,
    /// Meshes the `gltf_build` thread has yet to build, in the order it takes them.
    build_queue: Arc<Mutex<VecDeque<usize>>>,
    /// Where content is wanted (`set_cell`, `request_cell`); `None` loads everything.
    cell: Option<streaming::Cell>,
    /// `cell`'s key when the remaining nodes were last sorted.
    sorted_for: Option<streaming::CellKey>,
    /// Each mesh node's bounds and priority, by node index.
    streaming: HashMap<usize, streaming::NodeStreaming>,
    /// Pending nodes within reach, as of the last sort.
    waiting: HashSet<usize>,
    /// Whether `hlod`s stand in for far and still-loading cells (`with_hlods`).
    use_hlods: bool,
    /// HLODs, children before parents, once the `gltf_hlod` thread has built them.
    hlods: Vec<hlod::Hlod>,
    hlod_build: Option<Receiver<Vec<hlod::Hlod>>>,
    /// The level-0 HLOD standing in for each node it covers.
    node_hlod: HashMap<usize, usize>,
    /// Drawn HLODs and their entities.
    hlod_entities: HashMap<usize, EntityKey>,
    /// Level-0 HLODs far enough that their nodes aren't wanted.
    far_hlods: HashSet<usize>,
    /// Loaded nodes held out of the world while their cell's HLOD stands in for them.
    staged: HashSet<usize>,
    /// Mesh entities crossfading (with HLODs): whether each fades in, and how far along it is (0–1).
    fades: Vec<(EntityKey, bool, f32)>,
    /// Seconds `set_cell` has seen pass since `load_batch` last moved `fades` on.
    fade_elapsed: f32,
    /// Pixels tall the view renders to (`set_view_height`); 0 for unknown.
    view_height: u32,
    /// Most bytes of geometry and textures the loaded nodes may hold (`with_budget`).
    budget: Option<u64>,
    /// What the loaded nodes hold, each counted once however many nodes share it: its bytes and
    /// how many loaded nodes use it.
    resident: HashMap<Resource, (u64, u32)>,
    resident_bytes: u64,
    /// Loading stopped at the budget with nothing farther to evict; waits for the camera to move.
    full: bool,
    node_entities: HashMap<usize, Vec<EntityKey>>,
    node_cameras: HashMap<usize, EntityKey>,
    node_emitters: HashMap<usize, EntityKey>,
    clips: Vec<animation::PlayingClip>,
    /// Mesh entities by the index of their material.
    material_meshes: HashMap<usize, Vec<EntityKey>>,
    /// Light entities by `KHR_lights_punctual` index, and by `blackbird_lights` index (`bind_lights`).
    punctual_lights: HashMap<usize, EntityKey>,
    area_lights: HashMap<usize, EntityKey>,
    /// Punctual light entities by the node they hang from.
    node_lights: HashMap<usize, EntityKey>,
    /// Translation, rotation, scale of the nodes animation has moved.
    animated_nodes: HashMap<usize, animation::Trs>,
    /// What animation overwrote on entities, for `reset_animation`.
    originals: HashMap<animation::Target, engine_core::animation::Value>,
    /// The world's `Weather`, which weather tracks animate (found again when it is replaced).
    weather: Option<EntityKey>,
    skins: Vec<SkinData>,
    /// Skinned mesh entities and their skin's index.
    skinned: Vec<(EntityKey, usize)>,
    /// Every node's world matrix in the glTF's rest pose, to place skins while loading.
    rest_worlds: HashMap<usize, DMat4>,
}

/// Seconds a mesh takes to fade in or out (`fades`).
const FADE_TIME: f32 = 0.5;

/// Game-thread time `load_tick` spends spawning nodes; it holds the world's write lock meanwhile.
const TICK_BUDGET: Duration = Duration::from_millis(1);

type BuiltMesh = (usize, Vec<(Mesh, Option<usize>)>);

/// GPU memory a loaded node holds: its glTF mesh's geometry and each texture it samples.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Resource {
    Mesh(usize),
    Texture(u64),
}

/// The material's `extras.blackbird_casts_shadow`, true without one.
fn casts_shadow(material: &gltf::Material<'_>) -> bool {
    let extras = material.extras().as_ref().and_then(|raw| serde_json::from_str::<serde_json::Value>(raw.get()).ok());
    extras.and_then(|e| e.get("blackbird_casts_shadow")?.as_bool()).unwrap_or(true)
}

/// The resources of glTF mesh `mesh` built as `primitives`, each once, with their bytes on the GPU.
fn resources(mesh: usize, primitives: &[(Mesh, Option<usize>)]) -> HashMap<Resource, u64> {
    let mut out = HashMap::new();
    let geometry = primitives.iter().map(|(m, _)| size_of_val(&*m.vertices) + size_of_val(&*m.indices) + size_of_val(&*m.lod_indices)).sum::<usize>();
    out.insert(Resource::Mesh(mesh), geometry as u64);
    for (m, _) in primitives {
        let textures = [
            &m.albedo_texture,
            &m.normal_texture,
            &m.metallic_roughness_texture,
            &m.emissive_texture,
            &m.diffuse_transmission_texture,
            &m.diffuse_transmission_color_texture,
            &m.displacement_texture,
        ];
        for t in textures.into_iter().flatten() {
            // RGBA8 plus a third for the mips.
            out.insert(Resource::Texture(t.id()), t.width as u64 * t.height as u64 * 4 * 4 / 3);
        }
    }
    out
}

/// The meshes of `pending`'s nodes, each once, in the nodes' order.
fn mesh_order(document: &gltf::Document, pending: &[(usize, DMat4)]) -> Vec<usize> {
    let nodes: Vec<_> = document.nodes().collect();
    let mut seen = HashSet::new();
    pending.iter().filter_map(|&(n, _)| nodes.get(n)?.mesh()).map(|m| m.index()).filter(|&m| seen.insert(m)).collect()
}

/// A `gltf_build` thread building the meshes in `queue` from its front, off the game thread. It
/// stops when the queue is empty or the receiver is dropped.
fn spawn_builder(asset: &Arc<GLTFAsset>, queue: Arc<Mutex<VecDeque<usize>>>) -> Receiver<BuiltMesh> {
    let (tx, rx) = mpsc::channel();
    let asset = Arc::clone(asset);
    std::thread::Builder::new()
        .name("gltf_build".into())
        .spawn(move || {
            loop {
                let next = queue.lock().expect("gltf build queue poisoned").pop_front();
                let Some(index) = next else { return };
                if tx.send((index, asset.archetype(index).to_vec())).is_err() {
                    return;
                }
            }
        })
        .expect("failed to spawn the gltf_build thread");
    rx
}

impl GltfScene {
    pub fn new(asset: Arc<GLTFAsset>) -> Self {
        let pending = mesh_nodes(&asset.document);
        let build_queue = Arc::new(Mutex::new(mesh_order(&asset.document, &pending).into()));
        Self {
            builds: Some(spawn_builder(&asset, Arc::clone(&build_queue))),
            build_queue,
            cell: None,
            sorted_for: None,
            streaming: asset.document.nodes().filter_map(|n| Some((n.index(), streaming::NodeStreaming::read(&n)?))).collect(),
            waiting: HashSet::new(),
            use_hlods: false,
            hlods: Vec::new(),
            hlod_build: None,
            node_hlod: HashMap::new(),
            hlod_entities: HashMap::new(),
            far_hlods: HashSet::new(),
            staged: HashSet::new(),
            fades: Vec::new(),
            fade_elapsed: 0.0,
            view_height: 0,
            budget: None,
            resident: HashMap::new(),
            resident_bytes: 0,
            full: false,
            clips: animation::load_clips(&asset.document, &asset.buffers),
            material_meshes: HashMap::new(),
            punctual_lights: HashMap::new(),
            area_lights: HashMap::new(),
            node_lights: HashMap::new(),
            animated_nodes: HashMap::new(),
            originals: HashMap::new(),
            weather: None,
            pending,
            skins: asset.document.skins().map(|s| SkinData::read(&s, &asset.buffers)).collect(),
            skinned: Vec::new(),
            rest_worlds: {
                let mut worlds = HashMap::new();
                visit_scene(&asset.document, |node, world| {
                    worlds.insert(node.index(), world);
                });
                worlds
            },
            root: DMat4::identity(),
            asset,
            next_node: 0,
            cameras_loaded: false,
            terrain_entities: Vec::new(),
            built_meshes: HashMap::new(),
            node_entities: HashMap::new(),
            node_cameras: HashMap::new(),
            node_emitters: HashMap::new(),
        }
    }

    /// Places the whole scene under `root`, e.g. a model placed by a scene object.
    pub fn with_root(mut self, root: DMat4) -> Self {
        self.root = root;
        self
    }

    /// Caps the GPU memory (bytes of geometry and textures, each counted once) the loaded nodes
    /// hold. A node that doesn't fit unloads the nodes scoring worse than it, worst
    /// first; with none left, loading waits until the camera enters another cell. Skinned nodes and
    /// nodes at or under an animated one stay loaded.
    pub fn with_budget(mut self, bytes: u64) -> Self {
        self.budget = Some(bytes);
        self
    }

    /// Draws HLODs (`hlod`) for far cells and for cells still loading. The scene then never
    /// completes.
    pub fn with_hlods(mut self) -> Self {
        self.use_hlods = true;
        self
    }

    /// Leaves out the nodes whose `blackbird_streaming` priority is below `lowest`.
    pub fn with_lowest_priority(mut self, lowest: streaming::Priority) -> Self {
        let streaming = &self.streaming;
        self.pending.retain(|(n, _)| streaming.get(n).is_none_or(|s| s.priority <= lowest));
        *self.build_queue.lock().expect("gltf build queue poisoned") = mesh_order(&self.asset.document, &self.pending).into();
        self
    }

    /// Bytes of geometry and textures the loaded nodes hold (see `with_budget`).
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// The camera moved to `eye`, looking along `forward` (zero for none), `delta` seconds after
    /// the last call. Loads only the nodes within reach (`streaming::Cell`), best score first.
    pub fn set_cell(&mut self, eye: DVec3, forward: DVec3, delta: f32) {
        let first = self.cell.is_none();
        let cell = self.cell.get_or_insert_with(Default::default);
        cell.move_to(eye, forward, if first { 0.0 } else { delta });
        self.fade_elapsed += delta;
        self.start_hlods();
        self.resort();
    }

    /// The view's height in pixels: HLODs switch where their error projects under a pixel at it
    /// and the active camera's field of view.
    pub fn set_view_height(&mut self, pixels: u32) {
        self.view_height = pixels;
    }

    /// Whether the HLODs, if any, are built (`set_cell`'s first call starts them).
    pub fn hlods_ready(&self) -> bool {
        self.hlod_build.is_none()
    }

    /// Starts the `gltf_hlod` thread once, if `with_hlods`. Animated nodes stay out of HLODs.
    fn start_hlods(&mut self) {
        if !self.use_hlods || self.hlod_build.is_some() || !self.hlods.is_empty() {
            return;
        }
        let document = &self.asset.document;
        let mut moved = HashSet::new();
        for clip in &self.clips {
            for (target, _) in &clip.clip.tracks {
                if let animation::Target::Translation(n) | animation::Target::Rotation(n) | animation::Target::Scale(n) = *target {
                    moved.insert(n);
                }
            }
        }
        let mut excluded = HashSet::new();
        if let Some(scene) = document.default_scene().or_else(|| document.scenes().next()) {
            let mut stack: Vec<_> = scene.nodes().map(|n| (n, false)).collect();
            while let Some((node, under)) = stack.pop() {
                let under = under || moved.contains(&node.index());
                if under {
                    excluded.insert(node.index());
                }
                stack.extend(node.children().map(|child| (child, under)));
            }
        }
        let (tx, rx) = mpsc::channel();
        let (asset, root) = (Arc::clone(&self.asset), self.root);
        std::thread::Builder::new()
            .name("gltf_hlod".into())
            .spawn(move || {
                let _ = tx.send(hlod::build(&asset.document, &asset.buffers, &asset.images, root, &excluded));
            })
            .expect("failed to spawn the gltf_hlod thread");
        self.hlod_build = Some(rx);
    }

    /// Streams content around `point` too, until `release_cell(point)`.
    pub fn request_cell(&mut self, point: DVec3) {
        let cell = self.cell.get_or_insert_with(|| streaming::Cell { eye: point, ..Default::default() });
        cell.requested.push(point);
        cell.requests_changed += 1;
        self.resort();
    }

    pub fn release_cell(&mut self, point: DVec3) {
        if let Some(cell) = &mut self.cell {
            cell.requested.retain(|&p| p != point);
            cell.requests_changed += 1;
        }
        self.resort();
    }

    /// Whether every node `point` is within reach of has loaded.
    pub fn is_cell_ready(&self, point: DVec3) -> bool {
        self.pending[self.next_node..].iter().all(|&(node, world)| {
            self.streaming.get(&node).is_none_or(|s| streaming::NodeStreaming::score(s.bounds(self.root * world), s, point, f64::INFINITY).is_none())
        })
    }

    /// Re-sorts the nodes still to come if the streaming cell's key changed.
    fn resort(&mut self) {
        let key = self.cell.as_ref().map(streaming::Cell::key);
        if key == self.sorted_for || self.is_complete() {
            return;
        }
        self.sorted_for = key;
        self.full = false;
        self.sort_pending();
        let order = mesh_order(&self.asset.document, &self.pending[self.next_node..]);
        let mut queue = self.build_queue.lock().expect("gltf build queue poisoned");
        let mut queued: HashSet<usize> = queue.drain(..).collect();
        queue.extend(order.into_iter().filter(|m| queued.remove(m)));
    }

    pub fn document(&self) -> &gltf::Document {
        &self.asset.document
    }

    pub fn is_complete(&self) -> bool {
        self.next_node >= self.pending.len() && self.cameras_loaded && self.hlod_build.is_none() && self.hlods.is_empty()
    }

    /// Mesh entities created so far, keyed by glTF node index. Each primitive of
    /// the node's mesh is one entity.
    pub fn node_entities(&self) -> &HashMap<usize, Vec<EntityKey>> {
        &self.node_entities
    }

    /// Camera entities keyed by glTF node index. Created by the first `load_batch`.
    pub fn node_cameras(&self) -> &HashMap<usize, EntityKey> {
        &self.node_cameras
    }

    /// The scene's `Terrain` and its tile meshes (`terrain`), created by the first `load_batch`.
    pub fn terrain_entities(&self) -> &[EntityKey] {
        &self.terrain_entities
    }

    /// `ParticleEmitter` entities keyed by glTF node index (`particles`). Created by the first
    /// `load_batch`.
    pub fn node_emitters(&self) -> &HashMap<usize, EntityKey> {
        &self.node_emitters
    }

    /// The camera entity of the node the scene marks as its main camera.
    pub fn main_camera(&self) -> Option<EntityKey> {
        let document = &self.asset.document;
        let scene = document.default_scene().or_else(|| document.scenes().next())?;
        self.node_cameras.get(&camera::main_camera(&scene)?).copied()
    }

    /// Inserts the meshes of up to `count` nodes into `world`, each placed at its node's world
    /// transform, in order and as far as the `gltf_build` thread has built their meshes and the
    /// budget allows (`with_budget`). Returns `true` if more remain.
    pub fn load_batch(&mut self, world: &mut World, count: usize) -> bool {
        let mut spawned = 0;
        self.load(world, || {
            spawned += 1;
            spawned <= count
        })
    }

    /// `load_batch` for as many nodes as fit in `TICK_BUDGET`, so loading keeps pace whatever the
    /// frame rate (a fixed 10 nodes a tick took a minute to fill MountainCity at 9 fps).
    pub fn load_tick(&mut self, world: &mut World) -> bool {
        let start = Instant::now();
        self.load(world, || start.elapsed() < TICK_BUDGET)
    }

    fn load(&mut self, world: &mut World, mut more: impl FnMut() -> bool) -> bool {
        if !self.cameras_loaded {
            self.node_cameras = load_cameras(&self.asset.document, self.root, world);
            if let Some(camera) = self.main_camera().and_then(|key| world.get_entity_mut::<Camera>(key)) {
                camera.active = true;
            }
            self.node_emitters = load_emitters(&self.asset.document, self.root, world);
            for storm in weather::read_storms(&self.asset.document) {
                world.add_entity(storm);
            }
            if let Some(weather) = weather::read_weather(&self.asset.document) {
                world.add_entity(weather);
            }
            // A placed model's terrain and sea stay out: they would overlap the scene's.
            if self.root == DMat4::identity() {
                if let Some(terrain) = &self.asset.terrain {
                    self.terrain_entities = terrain.spawn(world);
                }
                if let Some(sea) = ocean::read_ocean(&self.asset.document) {
                    world.add_entity(sea);
                }
            }
            self.cameras_loaded = true;
        }

        if let Some(builds) = &self.builds {
            self.built_meshes.extend(builds.try_iter());
        }
        self.advance_fades(world);
        let asset = Arc::clone(&self.asset);
        while more() {
            if self.full {
                break;
            }
            let Some(&(node_index, transform)) = self.pending.get(self.next_node) else { break };
            let Some(node) = asset.document.nodes().nth(node_index) else {
                self.next_node += 1;
                continue;
            };
            let Some(mesh) = node.mesh() else {
                self.next_node += 1;
                continue;
            };
            // Sorted, so every node after one out of reach is out of reach too.
            let Some(score) = self.score(node_index, transform) else {
                self.full = true;
                break;
            };
            let Some(primitives) = self.built_meshes.get(&mesh.index()) else { break };
            let needs = resources(mesh.index(), primitives);
            if !self.make_room(world, &needs, score) {
                self.full = true;
                break;
            }
            for (resource, bytes) in needs {
                let (bytes, users) = self.resident.entry(resource).or_insert((bytes, 0));
                if *users == 0 {
                    self.resident_bytes += *bytes;
                }
                *users += 1;
            }
            if self.node_hlod.get(&node_index).is_some_and(|h| self.hlod_entities.contains_key(h)) {
                self.staged.insert(node_index);
            } else {
                self.spawn_node(world, node_index, transform);
            }
            self.waiting.remove(&node_index);
            self.next_node += 1;
        }
        self.update_hlods(world);
        if self.is_complete() {
            self.built_meshes.clear();
            self.builds = None;
            self.rest_worlds.clear();
        }

        !self.is_complete()
    }

    /// Adds `node`'s mesh entities, at `transform` under the root.
    fn spawn_node(&mut self, world: &mut World, node_index: usize, transform: DMat4) {
        let Some(mesh) = self.asset.document.nodes().nth(node_index).and_then(|n| n.mesh()) else { return };
        let skin = self.asset.document.nodes().nth(node_index).and_then(|n| n.skin()).map(|s| s.index()).filter(|&s| s < self.skins.len());
        {
            let primitives = &self.built_meshes[&mesh.index()];
            let keys = self.node_entities.entry(node_index).or_default();
            for (entity, material) in primitives.iter() {
                let mut entity = entity.clone();
                // glTF places a skinned mesh by its joints alone, ignoring its node's transform.
                match (skin, &mut entity.skin) {
                    (Some(skin), Some(mesh_skin)) => {
                        let (root, rest) = (self.root, &self.rest_worlds);
                        mesh_skin.joint_matrices = self.skins[skin].joint_matrices(|j| rest.get(&j).map(|&w| root * w));
                    }
                    _ => {
                        entity.skin = None;
                        entity.transform = self.root * transform;
                    }
                }
                let skinned = entity.skin.is_some();
                if self.use_hlods {
                    entity.fade = 0.0;
                }
                let key = world.add_entity(entity);
                if self.use_hlods {
                    self.fades.push((key, true, 0.0));
                }
                if let Some(skin) = skin.filter(|_| skinned) {
                    self.skinned.push((key, skin));
                }
                keys.push(key);
                if let Some(material) = *material {
                    self.material_meshes.entry(material).or_default().push(key);
                }
            }
        }
    }

    /// Removes `nodes`' mesh entities from `world` (they stay loaded).
    fn despawn_nodes(&mut self, world: &mut World, nodes: &HashSet<usize>) {
        let mut removed = HashSet::new();
        for node in nodes {
            for key in self.node_entities.remove(node).into_iter().flatten() {
                self.retire(world, key);
                removed.insert(key);
            }
        }
        for keys in self.material_meshes.values_mut() {
            keys.retain(|k| !removed.contains(k));
        }
    }

    /// Removes mesh entity `key` from `world`: with HLODs, once it has faded out.
    fn retire(&mut self, world: &mut World, key: EntityKey) {
        if !self.use_hlods {
            world.remove_entity(key);
            return;
        }
        let t = match self.fades.iter().position(|f| f.0 == key) {
            Some(i) => 1.0 - self.fades.swap_remove(i).2,
            None => 0.0,
        };
        if let Some(mesh) = world.get_entity_mut::<Mesh>(key) {
            mesh.fade = t - 1.0;
        }
        self.fades.push((key, false, t));
    }

    /// Moves `fades` on by the time `set_cell` has seen pass, removing what has faded out.
    fn advance_fades(&mut self, world: &mut World) {
        let step = std::mem::take(&mut self.fade_elapsed) / FADE_TIME;
        self.fades.retain_mut(|(key, fading_in, t)| {
            *t = (*t + step).min(1.0);
            let done = *t >= 1.0;
            if !*fading_in && done {
                world.remove_entity(*key);
                return false;
            }
            let Some(mesh) = world.get_entity_mut::<Mesh>(*key) else { return false };
            mesh.fade = if *fading_in { *t } else { *t - 1.0 };
            !done
        });
    }

    /// Unloads the loaded `nodes` and puts them back to load.
    fn unload(&mut self, world: &mut World, nodes: &HashSet<usize>) {
        self.despawn_nodes(world, nodes);
        for &node in nodes {
            self.release(node);
        }
        self.requeue(nodes);
    }

    /// Drops loaded `node`'s share of the resident resources (and its staging).
    fn release(&mut self, node: usize) {
        self.staged.remove(&node);
        let Some(mesh) = self.asset.document.nodes().nth(node).and_then(|n| n.mesh()).map(|m| m.index()) else { return };
        for resource in resources(mesh, &self.built_meshes[&mesh]).into_keys() {
            let Some((bytes, users)) = self.resident.get_mut(&resource) else { continue };
            *users -= 1;
            if *users == 0 {
                self.resident_bytes -= *bytes;
                self.resident.remove(&resource);
            }
        }
    }

    /// Moves the loaded `nodes` back among the nodes to load, and re-sorts those.
    fn requeue(&mut self, nodes: &HashSet<usize>) {
        let (gone, kept): (Vec<_>, Vec<_>) = self.pending.drain(..self.next_node).partition(|(n, _)| nodes.contains(n));
        self.next_node = kept.len();
        self.pending.splice(0..0, kept);
        self.pending.extend(gone);
        self.sort_pending();
    }

    /// Draws each HLOD far from the eye (unloading its cells' nodes) and each level-0 one whose
    /// cell still has nodes to load (holding its loaded nodes out of the world).
    fn update_hlods(&mut self, world: &mut World) {
        if let Some(Ok(hlods)) = self.hlod_build.as_ref().map(Receiver::try_recv) {
            self.hlod_build = None;
            self.node_hlod = hlods.iter().enumerate().filter(|(_, h)| h.level == 0).flat_map(|(i, h)| h.children.iter().map(move |&n| (n, i))).collect();
            self.hlods = hlods;
            self.sorted_for = None;
        }
        let Some(eye) = self.cell.as_ref().map(|c| c.eye).filter(|_| !self.hlods.is_empty()) else { return };
        let pixels_per_radian = match (self.view_height, rendering::camera::active(world)) {
            (height @ 1.., Some(camera)) => f64::from(height) / (2.0 * f64::from(camera.fovy * 0.5).tan()),
            _ => hlod::SWITCH_PER_ERROR,
        };
        let mut is_child = vec![false; self.hlods.len()];
        for h in self.hlods.iter().filter(|h| h.level > 0) {
            for &c in &h.children {
                is_child[c] = true;
            }
        }
        let (mut draw, mut far) = (HashSet::new(), HashSet::new());
        let mut stack: Vec<usize> = (0..self.hlods.len()).filter(|&i| !is_child[i]).collect();
        while let Some(i) = stack.pop() {
            let h = &self.hlods[i];
            if h.is_far(eye, self.hlod_entities.contains_key(&i), pixels_per_radian) {
                draw.insert(i);
                let mut under = vec![i];
                while let Some(j) = under.pop() {
                    if self.hlods[j].level == 0 {
                        far.insert(j);
                    } else {
                        under.extend(&self.hlods[j].children);
                    }
                }
            } else if h.level > 0 {
                stack.extend(&h.children);
            } else if h.children.iter().any(|n| self.waiting.contains(n)) {
                draw.insert(i);
            }
        }

        if far != self.far_hlods {
            let newly_far: HashSet<usize> = far.difference(&self.far_hlods).flat_map(|&h| self.hlods[h].children.iter().copied()).collect();
            let loaded: HashSet<usize> = self.pending[..self.next_node].iter().map(|&(n, _)| n).filter(|n| newly_far.contains(n)).collect();
            self.far_hlods = far;
            self.unload(world, &loaded);
            self.sorted_for = None;
            self.resort();
        }
        let mut hold = HashSet::new();
        let mut release = Vec::new();
        for (i, h) in self.hlods.iter().enumerate().filter(|(_, h)| h.level == 0) {
            for &n in &h.children {
                match (draw.contains(&i), self.staged.contains(&n), self.node_entities.contains_key(&n)) {
                    (true, false, true) => {
                        hold.insert(n);
                    }
                    (false, true, _) => release.push(n),
                    _ => {}
                }
            }
        }
        let transforms: HashMap<usize, DMat4> = self.pending[..self.next_node].iter().copied().collect();
        for n in release {
            self.staged.remove(&n);
            self.spawn_node(world, n, transforms[&n]);
        }
        self.despawn_nodes(world, &hold);
        self.staged.extend(hold);
        for &i in &draw {
            if !self.hlod_entities.contains_key(&i) {
                let key = world.add_entity(Mesh { fade: 0.0, ..self.hlods[i].mesh.clone() });
                self.hlod_entities.insert(i, key);
                self.fades.push((key, true, 0.0));
            }
        }
        let mut retired = Vec::new();
        self.hlod_entities.retain(|i, &mut key| {
            let keep = draw.contains(i);
            if !keep {
                retired.push(key);
            }
            keep
        });
        for key in retired {
            self.retire(world, key);
        }
    }

    /// `node`'s score from the streaming cell; 0 before `set_cell`, `None` in a far cell.
    fn score(&self, node: usize, world: DMat4) -> Option<f64> {
        if self.node_hlod.get(&node).is_some_and(|h| self.far_hlods.contains(h)) {
            return None;
        }
        match (&self.cell, self.streaming.get(&node)) {
            (Some(cell), Some(streaming)) => cell.score(streaming, self.root * world),
            _ => Some(0.0),
        }
    }

    /// Sorts the nodes still to come by score, those out of reach last, keeping ties in order.
    fn sort_pending(&mut self) {
        let mut pending = std::mem::take(&mut self.pending);
        let mut waiting = HashSet::new();
        pending[self.next_node..].sort_by_cached_key(|&(n, world)| {
            let score = self.score(n, world);
            if score.is_some() {
                waiting.insert(n);
            }
            score.map_or(i64::MAX, |s| (s * 1000.0) as i64)
        });
        self.pending = pending;
        self.waiting = waiting;
    }

    /// Bytes of `needs` no loaded node holds yet.
    fn missing(&self, needs: &HashMap<Resource, u64>) -> u64 {
        needs.iter().filter(|(r, _)| !self.resident.contains_key(r)).map(|(_, &b)| b).sum()
    }

    /// Unloads the loaded nodes scoring worse than `score`, worst first, until `needs` fits in the
    /// budget. False if it still doesn't fit.
    fn make_room(&mut self, world: &mut World, needs: &HashMap<Resource, u64>, score: f64) -> bool {
        let Some(budget) = self.budget else { return true };
        if self.resident_bytes + self.missing(needs) <= budget {
            return true;
        }
        let pinned = self.pinned_nodes();
        let mut victims: Vec<(f64, usize)> = self.pending[..self.next_node]
            .iter()
            .filter(|(node, _)| !pinned.contains(node))
            .map(|&(node, transform)| (self.score(node, transform).unwrap_or(f64::INFINITY), node))
            .filter(|&(s, _)| s > score)
            .collect();
        victims.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut evicted = HashSet::new();
        for (_, node) in victims {
            if self.resident_bytes + self.missing(needs) <= budget {
                break;
            }
            self.release(node);
            evicted.insert(node);
        }
        self.despawn_nodes(world, &evicted);
        self.requeue(&evicted);
        self.resident_bytes + self.missing(needs) <= budget
    }

    /// Nodes eviction leaves loaded: skinned ones, and those at or under a node animation moved
    /// (put back at their glTF transform, they would jump).
    fn pinned_nodes(&self) -> HashSet<usize> {
        let document = &self.asset.document;
        let mut pinned: HashSet<usize> = document.nodes().filter(|n| n.skin().is_some()).map(|n| n.index()).collect();
        let Some(scene) = document.default_scene().or_else(|| document.scenes().next()) else { return pinned };
        let mut stack: Vec<_> = scene.nodes().map(|n| (n, false)).collect();
        while let Some((node, moved)) = stack.pop() {
            let moved = moved || self.animated_nodes.contains_key(&node.index());
            if moved {
                pinned.insert(node.index());
            }
            stack.extend(node.children().map(|child| (child, moved)));
        }
        pinned
    }
}

fn load_emitters(document: &gltf::Document, root: DMat4, world: &mut World) -> HashMap<usize, EntityKey> {
    let mut emitters = HashMap::new();
    visit_scene(document, |node, transform| {
        let Some(data) = particles::ParticleData::read(&node) else { return };
        let seed = node.index() as u32;
        emitters.insert(node.index(), world.add_entity(data.emitter(mat4(root * transform), seed)));
    });
    emitters
}

/// Each perspective camera node becomes a `Camera` looking down the node's −Z. Exposure is
/// 1 unless the camera has physical settings (`PhysicalCamera::camera_exposure`).
fn load_cameras(document: &gltf::Document, root: DMat4, world: &mut World) -> HashMap<usize, EntityKey> {
    let mut cameras = HashMap::new();
    visit_scene(document, |node, transform| {
        let transform = root * transform;
        let Some(camera) = node.camera() else { return };
        let gltf::camera::Projection::Perspective(perspective) = camera.projection() else { return };
        let eye = transform.cols[3].xyz();
        let transform = mat4(transform);
        let forward = dvec3((transform * Vec4::new(0.0, 0.0, -1.0, 0.0)).xyz().normalized());
        let up = (transform * Vec4::new(0.0, 1.0, 0.0, 0.0)).xyz().normalized();
        let physical = crate::camera::PhysicalCamera::read(&camera);
        let key = world.add_entity(Camera {
            fovy: perspective.yfov(),
            near: perspective.znear(),
            far: perspective.zfar().unwrap_or(crate::camera::INFINITE_FAR),
            exposure: physical.map_or(1.0, |p| p.camera_exposure()),
            auto_exposure: physical.is_some_and(|p| p.auto_exposure),
            depth_of_field: physical.and_then(|p| p.depth_of_field()),
            shutter_speed: physical.map(|p| p.shutter_speed),
            frame_time: rendering::camera::DEFAULT_FRAME_TIME,
            active: false,
            aspect: perspective.aspect_ratio(),
            up,
            eye,
            target: eye + forward,
        });
        cameras.insert(node.index(), key);
    });
    cameras
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn materials_cast_shadows_unless_told_not_to() {
        let json = r#"{ "asset": { "version": "2.0" }, "materials": [
            {}, { "extras": { "blackbird_casts_shadow": false } }, { "extras": { "blackbird_casts_shadow": "no" } }
        ] }"#;
        let document = ::gltf::Gltf::from_slice(json.as_bytes()).expect("valid glTF").document;
        assert_eq!(document.materials().map(|m| casts_shadow(&m)).collect::<Vec<_>>(), [true, false, true]);
    }

    #[test]
    fn loads_the_nodes_nearest_the_cell_first() {
        let json = r#"{
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 36, "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA" }],
            "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0] }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "scene": 0,
            "scenes": [{ "nodes": [0, 1, 2] }],
            "nodes": [{ "mesh": 0 }, { "mesh": 0, "translation": [300, 0, 0] }, { "mesh": 0, "translation": [600, 0, 0] }]
        }"#;
        let (document, buffers, images) = ::gltf::import_slice(json.as_bytes()).expect("valid glTF");
        let mut scene = GltfScene::new(Arc::new(GLTFAsset::new(document, buffers, images, None)));
        scene.set_cell(DVec3::new(610.0, 2.0, 5.0), DVec3::zero(), 0.0);
        let mut world = World::default();
        let mut loaded = Vec::new();
        while scene.load_batch(&mut world, 1) || loaded.len() < 3 {
            let new: Vec<usize> = scene.node_entities().keys().copied().filter(|n| !loaded.contains(n)).collect();
            loaded.extend(new);
        }
        assert_eq!(loaded, [2, 1, 0]);
    }

    #[test]
    fn unloads_the_farthest_cells_to_stay_in_budget() {
        let json = r#"{
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 36, "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA" }],
            "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0] }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }, { "primitives": [{ "attributes": { "POSITION": 0 } }] }, { "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "scene": 0,
            "scenes": [{ "nodes": [0, 1, 2] }],
            "nodes": [{ "mesh": 0 }, { "mesh": 1, "translation": [300, 0, 0] }, { "mesh": 2, "translation": [600, 0, 0] }]
        }"#;
        let (document, buffers, images) = ::gltf::import_slice(json.as_bytes()).expect("valid glTF");
        let mesh_bytes = (3 * size_of::<rendering::mesh::Vertex>() + 3 * 4) as u64;
        let mut scene = GltfScene::new(Arc::new(GLTFAsset::new(document, buffers, images, None))).with_budget(2 * mesh_bytes);
        let mut world = World::default();
        let load_until_settled = |scene: &mut GltfScene, world: &mut World| {
            for _ in 0..10_000 {
                scene.load_batch(world, 10);
                std::thread::yield_now();
            }
            let mut nodes: Vec<usize> = scene.node_entities().keys().copied().collect();
            nodes.sort();
            (nodes, world.get_entities::<Mesh>().len(), scene.resident_bytes())
        };

        scene.set_cell(DVec3::new(610.0, 0.0, 0.0), DVec3::zero(), 0.0);
        assert_eq!(load_until_settled(&mut scene, &mut world), (vec![1, 2], 2, 2 * mesh_bytes));
        assert!(!scene.is_complete());

        scene.set_cell(DVec3::new(-10.0, 0.0, 0.0), DVec3::zero(), 0.0);
        assert_eq!(load_until_settled(&mut scene, &mut world), (vec![0, 1], 2, 2 * mesh_bytes));
    }

    #[test]
    fn loads_only_kept_priorities_within_reach() {
        let json = r#"{
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 36, "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA" }],
            "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0] }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "scene": 0,
            "scenes": [{ "nodes": [0, 1, 2] }],
            "nodes": [
                { "mesh": 0 },
                { "mesh": 0, "extras": { "blackbird_streaming": { "priority": "low" } } },
                { "mesh": 0, "translation": [300, 0, 0], "extras": { "blackbird_streaming": { "priority": "high", "distance": 10 } } }
            ]
        }"#;
        let (document, buffers, images) = ::gltf::import_slice(json.as_bytes()).expect("valid glTF");
        let mut scene = GltfScene::new(Arc::new(GLTFAsset::new(document, buffers, images, None)))
            .with_lowest_priority(streaming::Priority::lowest_kept(2));
        let mut world = World::default();
        let mut load_until_settled = |scene: &mut GltfScene| {
            for _ in 0..10_000 {
                scene.load_batch(&mut world, 10);
                std::thread::yield_now();
            }
            let mut nodes: Vec<usize> = scene.node_entities().keys().copied().collect();
            nodes.sort();
            nodes
        };
        scene.set_cell(DVec3::new(0.5, 0.0, 0.0), DVec3::zero(), 0.0);
        assert_eq!(load_until_settled(&mut scene), [0]);
        let far = DVec3::new(305.0, 0.0, 0.0);
        assert!(!scene.is_cell_ready(far));
        scene.request_cell(far);
        assert_eq!(load_until_settled(&mut scene), [0, 2]);
        assert!(scene.is_cell_ready(far));
        assert!(scene.is_complete());
    }

    #[test]
    fn hlods_stand_in_for_far_cells() {
        let json = r#"{
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 36, "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA" }],
            "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0] }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "scene": 0,
            "scenes": [{ "nodes": [0, 1] }],
            "nodes": [{ "mesh": 0 }, { "mesh": 0, "translation": [700, 0, 0] }]
        }"#;
        let (document, buffers, images) = ::gltf::import_slice(json.as_bytes()).expect("valid glTF");
        let mut scene = GltfScene::new(Arc::new(GLTFAsset::new(document, buffers, images, None))).with_hlods();
        let mut world = World::default();
        let mut settle = |scene: &mut GltfScene| {
            for _ in 0..10_000 {
                scene.load_batch(&mut world, 10);
                std::thread::yield_now();
            }
            let mut nodes: Vec<usize> = scene.node_entities().keys().copied().collect();
            nodes.sort();
            (nodes, scene.hlod_entities.len(), world.get_entities::<Mesh>().len())
        };
        scene.set_cell(DVec3::new(0.5, 0.5, 0.0), DVec3::zero(), 0.0);
        assert_eq!(settle(&mut scene), (vec![0], 1, 2), "the near cell's node, an HLOD for the far one");
        scene.set_cell(DVec3::new(700.5, 0.5, 0.0), DVec3::zero(), 0.1);
        assert_eq!(settle(&mut scene), (vec![1], 1, 4), "a teleport crossfades them");
        scene.set_cell(DVec3::new(700.5, 0.5, 0.0), DVec3::zero(), FADE_TIME);
        assert_eq!(settle(&mut scene), (vec![1], 1, 2), "and the faded out leave");
        assert!(!scene.is_complete());
    }

    #[test]
    fn placements_share_archetypes_and_models_share_texture_files() {
        let json = r#"{
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 36, "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA" }],
            "bufferViews": [{ "buffer": 0, "byteLength": 36 }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0] }],
            "images": [{ "uri": "trim.png" }],
            "textures": [{ "source": 0 }],
            "materials": [{ "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 } } }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "material": 0 }] }],
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }]
        }"#;
        let model = || {
            let Gltf { document, mut blob } = Gltf::from_slice(json.as_bytes()).expect("valid glTF");
            let buffers = document.buffers().map(|b| buffer::Data::from_source_and_blob(b.source(), None, &mut blob).expect("data URI")).collect();
            let image = image::Data { width: 1, height: 1, format: Format::R8G8B8A8, pixels: vec![200, 100, 50, 255] };
            Arc::new(GLTFAsset::with_image_keys(document, buffers, vec![image], vec![Some(42)], None))
        };
        let load = |asset: &Arc<GLTFAsset>, world: &mut World| {
            let mut scene = GltfScene::new(Arc::clone(asset));
            while scene.load_batch(world, 10) {}
            let key = scene.node_entities()[&0][0];
            world.get_entity::<Mesh>(key).expect("mesh").clone()
        };
        let mut world = World::default();
        let lamp = model();
        let (a, b) = (load(&lamp, &mut world), load(&lamp, &mut world));
        assert!(Arc::ptr_eq(&a.vertices, &b.vertices), "one archetype for both placements");
        let other = load(&model(), &mut world);
        assert!(!Arc::ptr_eq(&a.vertices, &other.vertices));
        assert!(Arc::ptr_eq(a.albedo_texture.as_ref().unwrap(), other.albedo_texture.as_ref().unwrap()), "one texture per file content");
    }

    #[test]
    fn skin_weights_are_normalized() {
        assert_eq!(skin_weights([3, 1, 0, 0], [2.0, 2.0, 0.0, 0.0]).weights, [0.5, 0.5, 0.0, 0.0]);
        assert_eq!(skin_weights([3, 1, 0, 0], [0.0; 4]), SkinWeights { joints: [3, 1, 0, 0], weights: [1.0, 0.0, 0.0, 0.0] });
    }

    #[test]
    fn primitives_with_out_of_range_indices_are_skipped() {
        let json = r#"{
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 44}],
            "bufferViews": [{"buffer": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 6}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}, {"attributes": {"POSITION": 0}}]}]
        }"#;
        let document = Gltf::from_slice(json.as_bytes()).unwrap().document;
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bytes: Vec<u8> = positions.iter().flat_map(|v| v.to_le_bytes()).collect();
        bytes.extend([0u16, 1, 5].iter().flat_map(|i| i.to_le_bytes()));
        bytes.resize(44, 0);
        let mesh = document.meshes().next().unwrap();
        let primitives = build_mesh_primitives(&document, &mesh, &[buffer::Data(bytes)], &[], &[], &mut TextureCache::default());
        assert_eq!(primitives.len(), 1, "only the non-indexed primitive is kept");
    }
}
