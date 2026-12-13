//! The scene's terrain in root `extras.blackbird_terrain` (`EXTRAS_KEY`, `TerrainData`): a 16-bit
//! grayscale PNG heightmap stretched over `size` metres, shaded by up to four splat-blended layers.
//! `load` builds it into a `rendering::terrain::Terrain` (heights for gameplay) and `Mesh` tiles
//! with LODs, which every pass draws like other meshes.

use std::{collections::HashMap, sync::Arc};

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
        Self { heightmap, size: default_size(), height: default_height(), position: [0.0; 3], splat: None, layers: Vec::new() }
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
    }

    /// Every file it names: the heightmap, splat map and layer textures.
    pub fn uris(&self) -> impl Iterator<Item = &str> {
        let layers = self.layers.iter().flat_map(|l| [&l.albedo, &l.normal, &l.metallic_roughness]);
        std::iter::once(&self.heightmap).chain(self.splat.iter()).chain(layers.flatten()).map(String::as_str)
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

/// A terrain ready to spawn: its heights and its tiles.
pub struct LoadedTerrain {
    pub terrain: Terrain,
    pub tiles: Vec<Mesh>,
}

impl LoadedTerrain {
    /// Adds the `Terrain` and its tiles to `world`, returning their keys.
    pub fn spawn(&self, world: &mut World) -> Vec<EntityKey> {
        let mut keys = vec![world.add_entity(self.terrain.clone())];
        keys.extend(self.tiles.iter().map(|tile| world.add_entity(tile.clone())));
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
    let mut uris: Vec<&str> = data.uris().skip(1).collect();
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
    let tiles = build_tiles(&terrain, Arc::new(material));
    Ok(LoadedTerrain { terrain, tiles })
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
