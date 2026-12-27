//! The scene's terrain in root `extras.blackbird_terrain` (`EXTRAS_KEY`, `TerrainData`): a 16-bit
//! grayscale PNG heightmap stretched over `size` metres, shaded by up to four splat-blended layers.
//! `load` builds it into a `rendering::terrain::Terrain` (heights for gameplay) and `Mesh` tiles
//! with LODs, which every pass draws like other meshes, and scatters its `vegetation` over it as
//! plain meshes that sway in the wind.

use std::{
    collections::{BTreeMap, HashMap},
    f64::consts::TAU,
    path::Path,
    sync::Arc,
};

use assets::AssetError;
use engine_core::{entity::EntityKey, world::World};
use rayon::prelude::*;
use rendering::{
    TextureAsset,
    mesh::{DMat4, MaterialFactors, Mesh, Vertex},
    terrain::{Heightfield, MAX_TERRAIN_LAYERS, Terrain, TerrainLayer, TerrainMaterial},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use ultraviolet::DVec3;

use crate::{GLTFAssetError, lod::build_lods};

pub const EXTRAS_KEY: &str = "blackbird_terrain";
/// Quads along each side of a tile: 64 m at a metre per sample, so a tile sits within a 128 m
/// streaming cell's BLAS.
const TILE_QUADS: u32 = 64;
/// Most vertices along a side of the whole terrain; a larger heightmap is sampled every few texels
/// (`height_at` still reads every one).
const MAX_VERTICES_PER_SIDE: u32 = 1025;
/// Most plants of one kind, which merged chunks copy geometry for.
const MAX_PLANTS: usize = 200_000;
/// Metres along each side of the squares whose plants merge into one mesh per model primitive:
/// halved from the largest until one holds at most `PLANT_CHUNK_TRIANGLES`. Each is culled and
/// picks its LOD as a whole, so a big one of dense debris draws far more than is seen of it.
const PLANT_CHUNK: std::ops::RangeInclusive<f64> = 8.0..=64.0;
const PLANT_CHUNK_TRIANGLES: f64 = 80_000.0;

/// URIs are relative to the scene file, like a buffer's.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct TerrainData {
    /// Grayscale PNG (16-bit for smooth slopes; 8-bit works): black is `height[0]`, white `height[1]`.
    pub heightmap: String,
    /// Metres along X and Z.
    #[serde(default = "default_size")]
    pub size: [f64; 2],
    /// Metres above `position` of the heightmap's black and white.
    #[serde(default = "default_height")]
    pub height: [f32; 2],
    /// The terrain's centre in X and Z, and the height its heights are measured from.
    #[serde(default)]
    pub position: [f64; 3],
    /// RGBA weights of layers 0–3 over the whole terrain. Without one, every layer weighs the same.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub splat: Option<String>,
    #[serde(default)]
    pub layers: Vec<LayerData>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vegetation: Vec<VegetationData>,
}

/// One kind of plant scattered over the terrain where a splat layer covers it.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct VegetationData {
    /// A `.gltf` / `.glb` whose default scene is one plant, its origin at the foot.
    pub mesh: String,
    /// The splat layer (0–3) it grows on: the layer's weight is the chance a plant grows there.
    #[serde(default)]
    pub layer: usize,
    /// Plants per square metre where the layer covers the ground fully.
    #[serde(default = "default_density")]
    pub density: f32,
    /// The steepest ground it grows on, in degrees.
    #[serde(default = "default_max_slope")]
    pub max_slope: f32,
    /// Each plant's uniform scale, picked between these.
    #[serde(default = "default_scale")]
    pub scale: [f32; 2],
    /// `rendering::mesh::MaterialFactors::wind`: metres a point 1 m up bends downwind.
    #[serde(default = "default_wind")]
    pub wind: f32,
    /// Varies the placement: the same seed scatters the same plants.
    #[serde(default)]
    pub seed: u64,
}

impl VegetationData {
    pub fn new(mesh: String) -> Self {
        Self { mesh, layer: 0, density: default_density(), max_slope: default_max_slope(), scale: default_scale(), wind: default_wind(), seed: 0 }
    }
}

fn default_density() -> f32 {
    0.05
}

fn default_max_slope() -> f32 {
    35.0
}

fn default_scale() -> [f32; 2] {
    [0.8, 1.2]
}

fn default_wind() -> f32 {
    0.05
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct LayerData {
    /// sRGB; its alpha is the layer's height where layers blend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub albedo: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal: Option<String>,
    /// glTF layout: G = roughness.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metallic_roughness: Option<String>,
    /// Times the textures repeat across the terrain.
    #[serde(default = "default_tiling")]
    pub tiling: f32,
}

fn default_size() -> [f64; 2] {
    [512.0; 2]
}

fn default_height() -> [f32; 2] {
    [0.0, 100.0]
}

fn default_tiling() -> f32 {
    64.0
}

impl Default for LayerData {
    fn default() -> Self {
        Self { albedo: None, normal: None, metallic_roughness: None, tiling: default_tiling() }
    }
}

impl TerrainData {
    pub fn new(heightmap: String) -> Self {
        Self {
            heightmap,
            size: default_size(),
            height: default_height(),
            position: [0.0; 3],
            splat: None,
            layers: Vec::new(),
            vegetation: Vec::new(),
        }
    }

    /// Replaces every file it names (an empty heightmap stays empty) with `map` of it, e.g. to
    /// make them relative to another file.
    pub fn map_uris(&mut self, mut map: impl FnMut(&str) -> String) {
        if !self.heightmap.is_empty() {
            self.heightmap = map(&self.heightmap);
        }
        let layers = self.layers.iter_mut().flat_map(|l| [&mut l.albedo, &mut l.normal, &mut l.metallic_roughness]);
        for uri in std::iter::once(&mut self.splat).chain(layers).flatten() {
            *uri = map(uri);
        }
        for plant in self.vegetation.iter_mut().filter(|p| !p.mesh.is_empty()) {
            plant.mesh = map(&plant.mesh);
        }
    }

    /// Every file it names: the images, then the plants' models.
    pub fn uris(&self) -> impl Iterator<Item = &str> {
        self.images().chain(self.plants().map(|p| p.mesh.as_str()))
    }

    /// The heightmap, splat map and layer textures.
    fn images(&self) -> impl Iterator<Item = &str> {
        let layers = self.layers.iter().flat_map(|l| [&l.albedo, &l.normal, &l.metallic_roughness]);
        std::iter::once(&self.heightmap).chain(self.splat.iter()).chain(layers.flatten()).map(String::as_str)
    }

    /// The plants that name a model (the editor adds them without one).
    fn plants(&self) -> impl Iterator<Item = &VegetationData> {
        self.vegetation.iter().filter(|p| !p.mesh.is_empty())
    }
}

/// The terrain in `doc`'s root `extras`, if any. An invalid one is logged and skipped.
pub fn read_terrain(doc: &gltf::Document) -> Option<TerrainData> {
    let raw = doc.as_json().extras.as_ref()?;
    let Ok(Value::Object(mut extras)) = serde_json::from_str::<Value>(raw.get()) else { return None };
    match serde_json::from_value::<TerrainData>(extras.remove(EXTRAS_KEY)?) {
        Ok(terrain) => Some(terrain),
        Err(err) => {
            log::warn!("invalid {EXTRAS_KEY}: {err}");
            None
        }
    }
}

/// A terrain ready to spawn: its heights, its tiles and its plants' meshes.
pub struct LoadedTerrain {
    pub terrain: Terrain,
    pub tiles: Vec<Mesh>,
    pub plants: Vec<Mesh>,
}

impl LoadedTerrain {
    /// Adds the `Terrain`, its tiles and plants to `world`, returning their keys.
    pub fn spawn(&self, world: &mut World) -> Vec<EntityKey> {
        let mut keys = vec![world.add_entity(self.terrain.clone())];
        keys.extend(self.tiles.iter().chain(&self.plants).map(|mesh| world.add_entity(mesh.clone())));
        keys
    }
}

fn decode_texture(bytes: &[u8], uri: &str) -> Result<Arc<TextureAsset>, GLTFAssetError> {
    let rgba = image::load_from_memory(bytes).map_err(|source| GLTFAssetError::Image { uri: uri.to_string(), source })?.into_rgba8();
    Ok(Arc::new(TextureAsset::new(rgba.width(), rgba.height(), rgba.into_raw())))
}

fn decode_heightfield(bytes: &[u8], uri: &str, [low, high]: [f32; 2]) -> Result<Heightfield, GLTFAssetError> {
    let gray = image::load_from_memory(bytes).map_err(|source| GLTFAssetError::Image { uri: uri.to_string(), source })?.into_luma16();
    let heights = gray.pixels().map(|p| low + (high - low) * f32::from(p.0[0]) / f32::from(u16::MAX)).collect();
    Ok(Heightfield { columns: gray.width().max(1), rows: gray.height().max(1), heights })
}

/// Reads `data`'s files through `read` (URIs as written; images decoded in parallel) and builds
/// the terrain.
pub fn load(data: &TerrainData, read: impl Fn(&str) -> Result<Vec<u8>, AssetError> + Sync) -> Result<LoadedTerrain, GLTFAssetError> {
    let heightfield = decode_heightfield(&read(&data.heightmap)?, &data.heightmap, data.height)?;
    let mut uris: Vec<&str> = data.images().skip(1).collect();
    uris.sort_unstable();
    uris.dedup();
    let textures: HashMap<&str, Arc<TextureAsset>> =
        uris.into_par_iter().map(|uri| Ok((uri, decode_texture(&read(uri)?, uri)?))).collect::<Result<_, GLTFAssetError>>()?;
    let texture = |uri: &Option<String>| uri.as_deref().map(|u| Arc::clone(&textures[u]));
    let material = TerrainMaterial {
        splat: texture(&data.splat),
        layers: data
            .layers
            .iter()
            .take(MAX_TERRAIN_LAYERS)
            .map(|l| TerrainLayer {
                albedo: texture(&l.albedo),
                normal: texture(&l.normal),
                metallic_roughness: texture(&l.metallic_roughness),
                tiling: l.tiling,
            })
            .collect(),
    };
    let [x, y, z] = data.position;
    let terrain = Terrain {
        heightfield: Arc::new(heightfield),
        origin: DVec3::new(x - data.size[0] * 0.5, y, z - data.size[1] * 0.5),
        size: data.size,
    };
    let splat = material.splat.clone();
    let tiles = build_tiles(&terrain, Arc::new(material));
    let plants = data
        .plants()
        .collect::<Vec<_>>()
        .into_par_iter()
        .flat_map(|plant| {
            // The model's own files are relative to it.
            let model = read(&plant.mesh).map_err(GLTFAssetError::from).and_then(|bytes| {
                crate::read_model_meshes(&bytes, &|uri| {
                    read(&assets::path::resolve_relative(Path::new(&plant.mesh), uri).to_string_lossy().replace('\\', "/"))
                })
            });
            match model {
                Ok(model) => scatter(&terrain, splat.as_deref(), plant, &model),
                Err(err) => {
                    log::warn!("vegetation {}: {err}", plant.mesh);
                    Vec::new()
                }
            }
        })
        .collect();
    Ok(LoadedTerrain { terrain, tiles, plants })
}

/// splitmix64: a small, fast, well-mixed generator, so placement needs no dependency.
fn next_random(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)) as f64 / u64::MAX as f64
}

/// The side of the chunks for plants of `triangles` each, `density` a square metre.
fn plant_chunk(density: f64, triangles: usize) -> f64 {
    let mut side = *PLANT_CHUNK.end();
    while side > *PLANT_CHUNK.start() && side * side * density * triangles as f64 > PLANT_CHUNK_TRIANGLES {
        side /= 2.0;
    }
    side
}

/// Copies of `model` (its meshes, placed by their transforms relative to the plant's foot) at
/// random points of the terrain, kept with the chance of `plant.layer`'s splat weight there (1
/// without a splat map) where the ground is no steeper than `plant.max_slope`, each turned about Y
/// and scaled at random. Plants are merged into one mesh per model primitive and
/// `plant_chunk` square: thousands of separate meshes cost every pass CPU each frame.
fn scatter(terrain: &Terrain, splat: Option<&TextureAsset>, plant: &VegetationData, model: &[Mesh]) -> Vec<Mesh> {
    let wanted = (terrain.size[0] * terrain.size[1] * f64::from(plant.density.max(0.0))) as usize;
    if wanted > MAX_PLANTS {
        log::warn!("vegetation {}: {wanted} plants capped at {MAX_PLANTS}", plant.mesh);
    }
    let field = &terrain.heightfield;
    let (columns, rows) = (f64::from(field.columns - 1), f64::from(field.rows - 1));
    let (step_x, step_z) = (terrain.size[0] / columns.max(1.0), terrain.size[1] / rows.max(1.0));
    let min_up = f64::from(plant.max_slope).to_radians().cos();
    let weight = |u: f64, v: f64| {
        splat.map_or(1.0, |s| {
            let (x, y) = ((u * f64::from(s.width - 1)).round() as usize, (v * f64::from(s.height - 1)).round() as usize);
            f64::from(s.data[(y * s.width as usize + x) * 4 + plant.layer.min(3)]) / 255.0
        })
    };
    let side = plant_chunk(f64::from(plant.density), model.iter().map(|m| m.indices.len() / 3).sum());
    let mut state = plant.seed;
    // Each plant's foot and placement, by chunk.
    let mut chunks: BTreeMap<(i64, i64), Vec<(DVec3, DMat4)>> = BTreeMap::new();
    for _ in 0..wanted.min(MAX_PLANTS) {
        let [u, v, chance, turn, size] = std::array::from_fn(|_| next_random(&mut state));
        if chance >= weight(u, v) {
            continue;
        }
        let (c, r) = (u * columns, v * rows);
        // A sample to either side, clamped to the grid.
        let (c0, c1, r0, r1) = ((c - 1.0).max(0.0), (c + 1.0).min(columns), (r - 1.0).max(0.0), (r + 1.0).min(rows));
        let dx = (field.sample(c1, r) - field.sample(c0, r)) / ((c1 - c0) * step_x).max(f64::EPSILON);
        let dz = (field.sample(c, r1) - field.sample(c, r0)) / ((r1 - r0) * step_z).max(f64::EPSILON);
        if 1.0 / (1.0 + dx * dx + dz * dz).sqrt() < min_up {
            continue;
        }
        let (x, z) = (u * terrain.size[0], v * terrain.size[1]);
        let foot = terrain.origin + DVec3::new(x, field.sample(c, r), z);
        let scale = f64::from(plant.scale[0]) + size * f64::from(plant.scale[1] - plant.scale[0]);
        let placement = DMat4::from_translation(foot) * DMat4::from_rotation_y(turn * TAU) * DMat4::from_scale(scale);
        let chunk = ((x / side) as i64, (z / side) as i64);
        chunks.entry(chunk).or_default().push((foot, placement));
    }
    chunks
        .into_iter()
        .flat_map(|((cx, cz), plants)| {
            let corner = terrain.origin + DVec3::new(cx as f64 * side, 0.0, cz as f64 * side);
            model.iter().map(move |mesh| merge(mesh, &plants, corner, plant.wind)).collect::<Vec<_>>()
        })
        .collect()
}

/// `mesh` copied to each `(foot, placement)` as one mesh placed at `corner`, its tangents' w
/// holding each vertex's height above its foot (`rendering::mesh::Vertex::tangent`), with LODs.
fn merge(mesh: &Mesh, plants: &[(DVec3, DMat4)], corner: DVec3, wind: f32) -> Mesh {
    let to_f32 = |v: DVec3| [v.x as f32, v.y as f32, v.z as f32];
    let mut vertices = Vec::with_capacity(mesh.vertices.len() * plants.len());
    let mut indices = Vec::with_capacity(mesh.indices.len() * plants.len());
    for (foot, placement) in plants {
        let transform = *placement * mesh.transform;
        let base = vertices.len() as u32;
        vertices.extend(mesh.vertices.iter().map(|v| {
            let world = transform.transform_point3(DVec3::from(v.position.map(f64::from)));
            // Uniform scale and a turn: directions only need normalizing.
            let normal = transform.transform_vec3(DVec3::from(v.normal.map(f64::from))).normalized();
            let tangent = transform.transform_vec3(DVec3::new(v.tangent[0].into(), v.tangent[1].into(), v.tangent[2].into())).normalized();
            let height = (world.y - foot.y).max(0.0) as f32;
            Vertex {
                position: to_f32(world - corner),
                normal: to_f32(normal),
                tangent: [tangent.x as f32, tangent.y as f32, tangent.z as f32, v.tangent[3].signum() * (1.0 + height)],
                ..*v
            }
        }));
        indices.extend(mesh.indices.iter().map(|i| i + base));
    }
    let (lods, lod_indices) = build_lods(&vertices, &indices);
    let mut chunk = mesh.clone();
    (chunk.vertices, chunk.indices) = (vertices.into(), indices.into());
    (chunk.lods, chunk.lod_indices) = (lods.into(), lod_indices.into());
    chunk.transform = DMat4::from_translation(corner);
    chunk.material.wind = wind;
    chunk
}

/// The layers' average albedo (linear), weighted by the splat map's average, for passes that
/// shade a tile with its base color alone (reflection probes, the GI's hits).
fn average_albedo(material: &TerrainMaterial) -> [f32; 4] {
    let weights = material.splat.as_ref().map_or([1.0; 4], |s| s.mean(false));
    let (mut color, mut total) = ([0.0f32; 3], 0.0);
    for (layer, weight) in material.layers.iter().zip(weights) {
        let mean = layer.albedo.as_ref().map_or([1.0; 4], |a| a.mean(true));
        for (c, m) in color.iter_mut().zip(mean) {
            *c += m * weight;
        }
        total += weight;
    }
    if total <= 0.0 {
        return [1.0; 4];
    }
    [color[0] / total, color[1] / total, color[2] / total, 1.0]
}

/// The terrain as tiles of `TILE_QUADS`² quads, each a mesh placed at its −X −Z corner, with
/// normals from the heightfield (so they match across tile edges) and UVs 0–1 over the terrain.
fn build_tiles(terrain: &Terrain, material: Arc<TerrainMaterial>) -> Vec<Mesh> {
    let field = &terrain.heightfield;
    let step = (field.columns.max(field.rows) - 1).div_ceil(MAX_VERTICES_PER_SIDE - 1).max(1);
    // Grid vertex i samples column / row min(i · step, last).
    let vertices_along = |samples: u32| (samples - 1).div_ceil(step) + 1;
    let (columns, rows) = (vertices_along(field.columns), vertices_along(field.rows));
    let sample = |i: u32, samples: u32| (i * step).min(samples - 1);
    let metres = |s: u32, samples: u32, size: f64| if samples > 1 { f64::from(s) / f64::from(samples - 1) * size } else { 0.0 };
    let factors = MaterialFactors { base_color: average_albedo(&material), metallic: 0.0, roughness: 1.0, ..MaterialFactors::default() };

    let tiles: Vec<(u32, u32)> = (0..(rows - 1).div_ceil(TILE_QUADS).max(1))
        .flat_map(|tz| (0..(columns - 1).div_ceil(TILE_QUADS).max(1)).map(move |tx| (tx, tz)))
        .collect();
    tiles
        .into_par_iter()
        .map(|(tx, tz)| {
            let (c0, r0) = (tx * TILE_QUADS, tz * TILE_QUADS);
            let (c1, r1) = ((c0 + TILE_QUADS).min(columns - 1), (r0 + TILE_QUADS).min(rows - 1));
            let corner = (metres(sample(c0, field.columns), field.columns, terrain.size[0]), metres(sample(r0, field.rows), field.rows, terrain.size[1]));
            let mut vertices = Vec::new();
            for r in r0..=r1 {
                for c in c0..=c1 {
                    let (sc, sr) = (sample(c, field.columns), sample(r, field.rows));
                    let (x, z) = (metres(sc, field.columns, terrain.size[0]), metres(sr, field.rows, terrain.size[1]));
                    // Central differences over the neighbouring samples, one-sided at the edges.
                    let slope = |a: u32, b: u32, ha: f32, hb: f32, samples: u32, size: f64| {
                        let run = metres(b, samples, size) - metres(a, samples, size);
                        if run > 0.0 { (f64::from(hb - ha) / run) as f32 } else { 0.0 }
                    };
                    let (cl, cr) = (sc.saturating_sub(step), (sc + step).min(field.columns - 1));
                    let (rl, rr) = (sr.saturating_sub(step), (sr + step).min(field.rows - 1));
                    let dx = slope(cl, cr, field.at(cl, sr), field.at(cr, sr), field.columns, terrain.size[0]);
                    let dz = slope(rl, rr, field.at(sc, rl), field.at(sc, rr), field.rows, terrain.size[1]);
                    let normal = ultraviolet::Vec3::new(-dx, 1.0, -dz).normalized();
                    let tangent = ultraviolet::Vec3::new(1.0, dx, 0.0).normalized();
                    vertices.push(Vertex {
                        position: [(x - corner.0) as f32, field.at(sc, sr), (z - corner.1) as f32],
                        normal: normal.into(),
                        color: [1.0; 3],
                        uv: [(x / terrain.size[0]) as f32, (z / terrain.size[1]) as f32],
                        // Bitangent = cross(normal, tangent) × w runs along +Z, with V.
                        tangent: [tangent.x, tangent.y, tangent.z, -1.0],
                    });
                }
            }
            let width = c1 - c0 + 1;
            let mut indices = Vec::new();
            for r in 0..r1 - r0 {
                for c in 0..c1 - c0 {
                    let v = r * width + c;
                    // Counter-clockwise seen from above.
                    indices.extend([v, v + width, v + 1, v + 1, v + width, v + width + 1]);
                }
            }
            let (lods, lod_indices) = build_lods(&vertices, &indices);
            let mut mesh = Mesh::new(vertices, indices, None, None).with_material(factors, None, None).with_transform(DMat4::from_translation(
                terrain.origin + DVec3::new(corner.0, 0.0, corner.1),
            ));
            mesh.lods = lods.into();
            mesh.lod_indices = lod_indices.into();
            mesh.terrain = Some(Arc::clone(&material));
            mesh
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bumpy(columns: u32, rows: u32) -> Terrain {
        let heights = (0..rows).flat_map(|r| (0..columns).map(move |c| ((c * 7 + r * 13) % 11) as f32 * 0.3)).collect();
        Terrain { heightfield: Arc::new(Heightfield { columns, rows, heights }), origin: DVec3::new(-100.0, 5.0, 40.0), size: [200.0, 100.0] }
    }

    #[test]
    fn reads_the_extras_with_defaults() {
        let json = r#"{"asset": {"version": "2.0"}, "extras": {"blackbird_terrain": {"heightmap": "h.png",
            "splat": "s.png", "layers": [{"albedo": "grass.png", "tiling": 32}, {"normal": "rock_n.png"}]}}}"#;
        let doc = gltf::Gltf::from_slice(json.as_bytes()).expect("valid glTF").document;
        let data = read_terrain(&doc).expect("a terrain");
        assert_eq!((data.size, data.height, data.position), ([512.0; 2], [0.0, 100.0], [0.0; 3]));
        assert_eq!((data.layers[0].tiling, data.layers[1].tiling), (32.0, 64.0));
        assert_eq!(data.uris().collect::<Vec<_>>(), ["h.png", "s.png", "grass.png", "rock_n.png"]);
    }

    #[test]
    fn tiles_cover_the_terrain_at_its_heights() {
        let terrain = bumpy(150, 70);
        let tiles = build_tiles(&terrain, Arc::new(TerrainMaterial::default()));
        // 149 × 69 quads: 3 × 2 tiles.
        assert_eq!(tiles.len(), 6);
        let quads: usize = tiles.iter().map(|t| t.indices.len() / 6).sum();
        assert_eq!(quads, 149 * 69);
        for tile in &tiles {
            for v in tile.vertices.iter() {
                let world = tile.transform.transform_point3(DVec3::new(v.position[0].into(), v.position[1].into(), v.position[2].into()));
                // Edge vertices land within f32 rounding of the border.
                let (x, z) = (world.x.clamp(-100.0, 100.0), world.z.clamp(40.0, 140.0));
                let expected = terrain.height_at(x, z).expect("on the terrain");
                assert!((world.y - expected).abs() < 1e-3, "{world:?} vs {expected}");
                let uv = [((world.x - terrain.origin.x) / 200.0) as f32, ((world.z - terrain.origin.z) / 100.0) as f32];
                assert!((v.uv[0] - uv[0]).abs() < 1e-5 && (v.uv[1] - uv[1]).abs() < 1e-5);
            }
            // Facing up.
            for t in tile.indices.as_chunks::<3>().0 {
                let p = t.map(|i| ultraviolet::Vec3::from(tile.vertices[i as usize].position));
                assert!((p[1] - p[0]).cross(p[2] - p[0]).y > 0.0);
            }
        }
    }

    #[test]
    fn plants_grow_on_their_layer_below_their_slope() {
        let flat = Terrain { heightfield: Arc::new(Heightfield { columns: 2, rows: 2, heights: vec![3.0; 4] }), ..bumpy(2, 2) };
        let vertex = |position| Vertex { position, normal: [0.0, 0.0, 1.0], color: [1.0; 3], uv: [0.0; 2], tangent: [1.0, 0.0, 0.0, -1.0] };
        let model = [Mesh::new(vec![vertex([0.0; 3]), vertex([0.0, 1.0, 0.0]), vertex([1.0, 0.0, 0.0])], vec![0, 1, 2], None, None)];
        let plant = VegetationData { density: 0.5, scale: [2.0, 2.0], wind: 0.3, ..VegetationData::new("p.glb".into()) };
        let count = |chunks: &[Mesh]| chunks.iter().map(|c| c.vertices.len() / 3).sum::<usize>();
        // 200 × 100 m at 0.5 a square metre, all kept without a splat map, in 4 × 2 chunks of 64 m.
        let chunks = scatter(&flat, None, &plant, &model);
        assert_eq!((chunks.len(), count(&chunks)), (8, 10_000));
        for chunk in &chunks {
            assert_eq!(chunk.material.wind, 0.3);
            let corner = chunk.transform.transform_point3(DVec3::zero());
            for (i, v) in chunk.vertices.iter().enumerate() {
                let world = chunk.transform.transform_point3(DVec3::from(v.position.map(f64::from)));
                assert!(world.x >= corner.x - 2.0 && world.x <= corner.x + 66.0 && (-102.0..=102.0).contains(&world.x));
                // Feet on the ground, the tip 2 m up: its height is in the tangent's w, sign kept.
                let height = if i % 3 == 1 { 2.0 } else { 0.0 };
                assert!((world.y - 8.0 - height).abs() < 1e-4, "{world:?}");
                assert!((v.tangent[3] + 1.0 + height as f32).abs() < 1e-4 && v.normal[1].abs() < 1e-6);
            }
        }
        // The same seed scatters the same plants.
        let bytes = |c: &Mesh| bytemuck::cast_slice::<Vertex, u8>(&c.vertices).to_vec();
        assert_eq!(scatter(&flat, None, &plant, &model).iter().map(bytes).collect::<Vec<_>>(), chunks.iter().map(bytes).collect::<Vec<_>>());
        // A splat map covering layer 1 only.
        let splat = TextureAsset::new(1, 1, vec![0, 255, 0, 0]);
        assert!(scatter(&flat, Some(&splat), &plant, &model).is_empty());
        assert_eq!(count(&scatter(&flat, Some(&splat), &VegetationData { layer: 1, ..plant.clone() }, &model)), 10_000);
        // A 45° ramp.
        let ramp = Terrain { heightfield: Arc::new(Heightfield { columns: 2, rows: 2, heights: vec![0.0, 200.0, 0.0, 200.0] }), ..bumpy(2, 2) };
        assert!(scatter(&ramp, None, &plant, &model).is_empty());
        assert_eq!(count(&scatter(&ramp, None, &VegetationData { max_slope: 46.0, ..plant }, &model)), 10_000);
    }

    #[test]
    fn dense_plants_get_smaller_chunks() {
        // Firs, ferns, and moss.
        assert_eq!([(0.0028, 200), (0.056, 640), (1.1, 454)].map(|(density, triangles)| plant_chunk(density, triangles)), [64.0, 32.0, 8.0]);
    }

    #[test]
    fn large_heightmaps_are_sampled_every_few_texels() {
        let tiles = build_tiles(&bumpy(2049, 3), Arc::new(TerrainMaterial::default()));
        let columns: usize = tiles.iter().map(|t| t.vertices.len() / 2 - 1).sum();
        // 1024 quads along X, at 2 texels each.
        assert_eq!(columns, 1024);
    }

    #[test]
    fn normals_match_across_tile_edges() {
        let tiles = build_tiles(&bumpy(130, 10), Arc::new(TerrainMaterial::default()));
        let world = |tile: &Mesh, v: &Vertex| tile.transform.transform_point3(DVec3::new(v.position[0].into(), 0.0, v.position[2].into()));
        let last = tiles[0].vertices.iter().map(|v| v.position[0]).fold(0.0, f32::max);
        let edge: Vec<_> = tiles[0].vertices.iter().filter(|v| v.position[0] == last).map(|v| (world(&tiles[0], v), v.normal)).collect();
        assert!(!edge.is_empty());
        for (p, normal) in edge {
            let other = tiles[1].vertices.iter().find(|v| (world(&tiles[1], v) - p).mag() < 1e-3).expect("shared edge vertex");
            assert_eq!(other.normal, normal);
        }
    }
}
