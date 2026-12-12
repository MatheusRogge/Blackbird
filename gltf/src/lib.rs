pub mod animation;
pub mod camera;
pub mod lights;
pub mod objects;
pub mod particles;
pub mod subsurface;
pub mod weather;
pub mod hair;
pub mod wet;

use assets::{Asset, AssetError, AssetResolver, LoadContext};
use engine_core::{entity::EntityKey, world::World};
use gltf::{Gltf, buffer, image, image::Format, mesh::util::ReadIndices};
use rayon::prelude::*;
use rendering::{
    TextureAsset,
    camera::Camera,
    mesh::{AlphaMode, DMat4, Mat4, MaterialFactors, Mesh, Skin, SkinWeights, Vertex},
    origin::{Cell, cell_of, dmat4, dvec3, mat4},
};
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet, VecDeque},
    path::Path,
    sync::{
        Arc, Mutex,
        mpsc::{self, Receiver},
    },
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

pub struct GLTFAsset {
    pub document: gltf::Document,
    pub buffers: Vec<gltf::buffer::Data>,
    pub images: Vec<gltf::image::Data>,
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

fn load_image(ctx: &LoadContext<'_>, img: gltf::Image<'_>, buffers: &[buffer::Data]) -> Result<image::Data, GLTFAssetError> {
    Ok(match img.source() {
        image::Source::Uri { uri, .. } if let Some(file) = external_uri(uri) => decode_image(&ctx.read_relative(&file)?, uri)?,
        source => image::Data::from_source(source, Some(Path::new("")), buffers)?,
    })
}

/// Reads and decodes the images on rayon's pool: one by one, Osaka's 93 PNGs took 0.3 s (2 s with
/// a cold disk cache).
fn load_images(
    ctx: &LoadContext<'_>,
    document: &gltf::Document,
    buffers: &[buffer::Data],
) -> Result<Vec<image::Data>, GLTFAssetError> {
    let images: Vec<gltf::Image<'_>> = document.images().collect();
    images.into_par_iter().map(|img| load_image(ctx, img, buffers)).collect()
}

impl AssetResolver for GLTFAssetResolver {
    type Asset = GLTFAsset;
    type Error = GLTFAssetError;

    fn resolve(&self, ctx: &mut LoadContext<'_>) -> Result<Self::Asset, Self::Error> {
        let Gltf { document, mut blob } = Gltf::from_slice(ctx.bytes())?;

        let mut buffers = Vec::new();
        for buffer in document.buffers() {
            let data = match buffer.source() {
                buffer::Source::Uri(uri) if let Some(file) = external_uri(uri) => {
                    let mut data = ctx.read_relative(&file)?;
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
        let images = load_images(ctx, &document, &buffers)?;
        Ok(GLTFAsset { document, buffers, images })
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
        Ok(buffers.chain(images).chain(models).map(Cow::into_owned).collect())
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

/// Decodes each image at most once, so primitives sharing a texture share one
/// `Arc` (and one GPU texture).
#[derive(Default)]
struct TextureCache {
    textures: HashMap<usize, Option<Arc<TextureAsset>>>,
}

impl TextureCache {
    fn get(&mut self, images: &[gltf::image::Data], texture: gltf::Texture<'_>) -> Option<Arc<TextureAsset>> {
        let index = texture.source().index();
        self.textures
            .entry(index)
            .or_insert_with(|| images.get(index).and_then(image_to_texture_asset))
            .clone()
    }
}

/// Each primitive's `Mesh`, with its material's index (`None` for the default material).
fn build_mesh_primitives(
    document: &gltf::Document,
    mesh: &gltf::Mesh<'_>,
    buffers: &[gltf::buffer::Data],
    images: &[gltf::image::Data],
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

        let indices: Vec<u32> = match reader.read_indices() {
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
            .and_then(|info| textures.get(images, info.texture()));

        let normal_texture = material
            .normal_texture()
            .and_then(|info| textures.get(images, info.texture()));

        let metallic_roughness_texture = pbr
            .metallic_roughness_texture()
            .and_then(|info| textures.get(images, info.texture()));

        let emissive_texture = material
            .emissive_texture()
            .and_then(|info| textures.get(images, info.texture()));

        // `KHR_materials_diffuse_transmission`'s textures, which the `gltf` crate doesn't parse.
        let mut extension_texture = |key: &str| {
            let index = material.extension_value(DIFFUSE_TRANSMISSION)?.get(key)?.get("index")?.as_u64()?;
            textures.get(images, document.textures().nth(index as usize)?)
        };
        let diffuse_transmission_texture = extension_texture("diffuseTransmissionTexture");
        let diffuse_transmission_color_texture = extension_texture("diffuseTransmissionColorTexture");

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
    /// Primitives by glTF mesh, built once and cloned for each node using the mesh, so the nodes
    /// share their geometry (`Mesh::vertices` / `indices`). Dropped once loading is done.
    built_meshes: HashMap<usize, Vec<(Mesh, Option<usize>)>>,
    /// Meshes the `gltf_build` thread has built (`spawn_builder`).
    builds: Option<Receiver<BuiltMesh>>,
    /// Meshes the `gltf_build` thread has yet to build, in the order it takes them.
    build_queue: Arc<Mutex<VecDeque<usize>>>,
    /// The cell `set_focus` last sorted the remaining nodes around.
    focus: Option<Cell>,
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
    skins: Vec<SkinData>,
    /// Skinned mesh entities and their skin's index.
    skinned: Vec<(EntityKey, usize)>,
    /// Every node's world matrix in the glTF's rest pose, to place skins while loading.
    rest_worlds: HashMap<usize, DMat4>,
}

type BuiltMesh = (usize, Vec<(Mesh, Option<usize>)>);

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
            let meshes: Vec<_> = asset.document.meshes().collect();
            let mut textures = TextureCache::default();
            loop {
                let next = queue.lock().expect("gltf build queue poisoned").pop_front();
                let Some(index) = next else { return };
                let built = build_mesh_primitives(&asset.document, &meshes[index], &asset.buffers, &asset.images, &mut textures);
                if tx.send((index, built)).is_err() {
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
            focus: None,
            clips: animation::load_clips(&asset.document, &asset.buffers),
            material_meshes: HashMap::new(),
            punctual_lights: HashMap::new(),
            area_lights: HashMap::new(),
            node_lights: HashMap::new(),
            animated_nodes: HashMap::new(),
            originals: HashMap::new(),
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

    /// Loads the nodes still to come nearest `eye` first, by streaming cell (`origin::CELL_SIZE`;
    /// ties keep their glTF order), and has their meshes built in that order. Cheap unless `eye`
    /// entered another cell.
    pub fn set_focus(&mut self, eye: DVec3) {
        let cell = cell_of(eye);
        if self.focus == Some(cell) || self.is_complete() {
            return;
        }
        self.focus = Some(cell);
        let root = self.root;
        self.pending[self.next_node..].sort_by_cached_key(|(_, world)| {
            let (x, z) = cell_of((root * *world).cols[3].xyz());
            (x - cell.0).abs().max((z - cell.1).abs())
        });
        let order = mesh_order(&self.asset.document, &self.pending[self.next_node..]);
        let mut queue = self.build_queue.lock().expect("gltf build queue poisoned");
        let mut queued: HashSet<usize> = queue.drain(..).collect();
        queue.extend(order.into_iter().filter(|m| queued.remove(m)));
    }

    pub fn document(&self) -> &gltf::Document {
        &self.asset.document
    }

    pub fn is_complete(&self) -> bool {
        self.next_node >= self.pending.len() && self.cameras_loaded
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
    /// transform, in order and as far as the `gltf_build` thread has built their meshes. Returns
    /// `true` if more remain.
    pub fn load_batch(&mut self, world: &mut World, count: usize) -> bool {
        if !self.cameras_loaded {
            self.node_cameras = load_cameras(&self.asset.document, self.root, world);
            if let Some(camera) = self.main_camera().and_then(|key| world.get_entity_mut::<Camera>(key)) {
                camera.active = true;
            }
            self.node_emitters = load_emitters(&self.asset.document, self.root, world);
            if let Some(fog) = weather::read_fog(&self.asset.document) {
                world.add_entity(fog);
            }
            self.cameras_loaded = true;
        }

        if let Some(builds) = &self.builds {
            self.built_meshes.extend(builds.try_iter());
        }
        let document = &self.asset.document;
        let mesh_of = |node_index: usize| document.nodes().nth(node_index).and_then(|n| n.mesh()).map(|m| m.index());
        let limit = (self.next_node + count).min(self.pending.len());
        let end = (self.next_node..limit)
            .find(|&i| mesh_of(self.pending[i].0).is_some_and(|m| !self.built_meshes.contains_key(&m)))
            .unwrap_or(limit);
        for &(node_index, transform) in &self.pending[self.next_node..end] {
            let Some(node) = self.asset.document.nodes().nth(node_index) else { continue };
            let Some(mesh) = node.mesh() else { continue };
            let skin = node.skin().map(|s| s.index()).filter(|&s| s < self.skins.len());
            let Some(primitives) = self.built_meshes.get(&mesh.index()) else { continue };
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
                let key = world.add_entity(entity);
                if let Some(skin) = skin.filter(|_| skinned) {
                    self.skinned.push((key, skin));
                }
                keys.push(key);
                if let Some(material) = *material {
                    self.material_meshes.entry(material).or_default().push(key);
                }
            }
        }
        self.next_node = end;
        if self.next_node >= self.pending.len() {
            self.built_meshes.clear();
            self.builds = None;
            self.rest_worlds.clear();
        }

        !self.is_complete()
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
/// 1 unless the camera has physical settings.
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
            exposure: physical.map_or(1.0, |p| p.exposure()),
            auto_exposure: false,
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
    fn loads_the_nodes_nearest_the_focus_first() {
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
        let mut scene = GltfScene::new(Arc::new(GLTFAsset { document, buffers, images }));
        scene.set_focus(DVec3::new(610.0, 2.0, 5.0));
        let mut world = World::default();
        let mut loaded = Vec::new();
        while scene.load_batch(&mut world, 1) || loaded.len() < 3 {
            let new: Vec<usize> = scene.node_entities().keys().copied().filter(|n| !loaded.contains(n)).collect();
            loaded.extend(new);
        }
        assert_eq!(loaded, [2, 1, 0]);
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
        let primitives = build_mesh_primitives(&document, &mesh, &[buffer::Data(bytes)], &[], &mut TextureCache::default());
        assert_eq!(primitives.len(), 1, "only the non-indexed primitive is kept");
    }
}
