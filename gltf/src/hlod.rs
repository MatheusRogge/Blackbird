//! Hierarchical LODs of a scene's static meshes: each streaming cell's opaque meshes merged and
//! simplified (level 0), then 4 × 4 of those (level 1), then 4 × 4 of those (level 2). Colour is
//! per vertex, each material's mean albedo × the mesh's vertex colour. What emits light keeps its triangles, as lit windows and
//! lamps are the first things simplifying welds away.

use std::collections::{BTreeMap, HashMap, HashSet};

use meshopt::{SimplifyOptions, VertexDataAdapter};
use rendering::{
    mesh::{DMat4, MaterialFactors, Mesh, Vertex},
    origin::{CELL_SIZE, cell_of},
};
use ultraviolet::{DVec3, Vec3};

use crate::{lod::build_lods, streaming::NodeStreaming};

/// Cells per side an HLOD covers, by level.
const CELLS: [i32; 3] = [1, 4, 16];

/// Metres from an HLOD past which it is drawn, by level.
const SWITCH: [f64; 3] = [600.0, 1000.0, 3000.0];

/// Merged meshes under this many triangles are kept whole.
const MIN_TRIANGLES: usize = 64;

/// Metres of distance per metre of error at which the error is about a pixel at 1080p and 60°,
/// what the levels are simplified for.
pub(crate) const SWITCH_PER_ERROR: f64 = 1000.0;

pub(crate) struct Hlod {
    pub(crate) level: usize,
    pub(crate) mesh: Mesh,
    /// How far (m) the mesh strays from what it stands in for, its children's error included.
    pub(crate) error: f64,
    pub(crate) min: DVec3,
    pub(crate) max: DVec3,
    /// Level 0: the glTF nodes it stands in for; above: its child HLODs (indices).
    pub(crate) children: Vec<usize>,
}

impl Hlod {
    /// Whether the camera at `eye` is far enough to draw this instead of its children: past its
    /// level's switch and where its error is under a pixel, the view's `pixels_per_radian` (its
    /// height over 2 tan(fov / 2)), with 10 % hysteresis once drawn.
    pub(crate) fn is_far(&self, eye: DVec3, drawn: bool, pixels_per_radian: f64) -> bool {
        let gap = (eye.clamped(self.min, self.max) - eye).mag();
        let switch = (self.error * pixels_per_radian).max(SWITCH[self.level]);
        gap > if drawn { switch * 0.9 } else { switch }
    }
}

/// Steps per channel (of the square root) triangles are told apart by colour with.
const SHADES: f32 = 8.0;

/// Meshes wider than this stay out: they would stretch their cell until the camera never left it.
const MAX_WIDTH: f64 = 2.0 * CELL_SIZE;

/// Metres emitting triangles may stray, at every level: enough to spare the segments of a bulb.
const GLOW_ERROR: f32 = 0.01;

/// A merged triangle soup in the space of `corner`, its vertices' tangents holding the radiance
/// they emit (`MaterialFactors::vertex_emission`).
#[derive(Default)]
struct Soup {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    error: f64,
    children: Vec<usize>,
}

impl Soup {
    fn push(&mut self, vertices: impl IntoIterator<Item = Vertex>, indices: impl IntoIterator<Item = u32>) {
        let base = self.vertices.len() as u32;
        self.vertices.extend(vertices);
        self.indices.extend(indices.into_iter().map(|i| i + base));
    }

    /// Simplified within its level's error budget, as an HLOD at `corner`.
    fn finish(mut self, level: usize, corner: DVec3) -> Option<Hlod> {
        if self.indices.is_empty() {
            return None;
        }
        let emits = |t: &&[u32; 3]| t.iter().any(|&i| self.vertices[i as usize].tangent[..3].iter().any(|&c| c > 0.0));
        let (glow, dark): (Vec<&[u32; 3]>, Vec<&[u32; 3]>) = self.indices.as_chunks::<3>().0.iter().partition(emits);
        let (mut glow, mut dark) = (glow.into_iter().flatten().copied().collect::<Vec<u32>>(), dark.into_iter().flatten().copied().collect::<Vec<u32>>());
        let child_error = self.error;
        let mut simplified = false;
        if dark.len() / 3 >= MIN_TRIANGLES {
            let budget = (SWITCH[level] / SWITCH_PER_ERROR - self.error).max(0.0) as f32;
            // Each shade on its own, or welding would smear roofs down their walls.
            let mut by_shade: BTreeMap<[u32; 3], Vec<u32>> = BTreeMap::new();
            for t in dark.as_chunks::<3>().0 {
                let mean = |c: usize| t.iter().map(|&i| self.vertices[i as usize].color[c]).sum::<f32>() / 3.0;
                by_shade.entry(std::array::from_fn(|c| (mean(c).max(0.0).sqrt() * SHADES).round() as u32)).or_default().extend(t);
            }
            dark.clear();
            let mut worst = 0.0f32;
            for indices in by_shade.into_values() {
                // What is under the budget across is dropped.
                let (fewer, error) = simplified_alone(&self.vertices, &indices, |indices, adapter, scale| {
                    let mut error = 0.0;
                    let fewer = meshopt::simplify_sloppy(indices, adapter, 0, budget / scale, Some(&mut error));
                    (fewer, error)
                });
                if !fewer.is_empty() {
                    worst = worst.max(error);
                    dark.extend(fewer);
                }
            }
            self.error += f64::from(worst);
            simplified = true;
        }
        if level == 0 && !glow.is_empty() {
            (glow, _) = simplified_alone(&self.vertices, &glow, |indices, adapter, scale| {
                (meshopt::simplify(indices, adapter, 0, GLOW_ERROR / scale, SimplifyOptions::None, None), 0.0)
            });
        }
        if dark.is_empty() && glow.is_empty() {
            return None;
        }

        let mut remap = HashMap::new();
        let mut vertices = Vec::new();
        for t in dark.as_chunks_mut::<3>().0 {
            // Welding leaves a building's corner one of its faces' normals, so each triangle takes its own.
            let [a, b, c] = t.map(|i| Vec3::from(self.vertices[i as usize].position));
            let normal = (b - a).cross(c - a);
            let flat = (simplified && normal.mag_sq() > 0.0).then(|| <[f32; 3]>::from(normal.normalized()));
            for i in t {
                let normal = flat.unwrap_or(self.vertices[*i as usize].normal);
                *i = *remap.entry((*i, normal.map(|c| (c * 64.0).round() as i32))).or_insert_with(|| {
                    vertices.push(Vertex { normal, ..self.vertices[*i as usize] });
                    vertices.len() as u32 - 1
                });
            }
        }
        // Each emitting triangle moves forward by as much as the walls may have, so they can't bury it.
        let forward = (self.error - child_error) as f32;
        let first_glowing = vertices.len() as u32;
        for t in glow.as_chunks::<3>().0 {
            let mut corners = t.map(|i| self.vertices[i as usize]);
            let [a, b, c] = corners.map(|v| Vec3::from(v.position));
            let normal = (b - a).cross(c - a);
            if normal.mag_sq() > 0.0 {
                for v in &mut corners {
                    v.position = (Vec3::from(v.position) + normal.normalized() * forward).into();
                }
            }
            vertices.extend(corners);
        }
        let glowing = first_glowing..vertices.len() as u32;

        let (mut min, mut max) = (DVec3::broadcast(f64::MAX), DVec3::broadcast(f64::MIN));
        for v in &vertices {
            let p = corner + DVec3::from(v.position.map(f64::from));
            (min, max) = (min.min_by_component(p), max.max_by_component(p));
        }
        let (mut lods, dark_lods) = build_lods(&vertices, &dark);
        let mut lod_indices = Vec::new();
        for lod in &mut lods {
            let start = lod_indices.len();
            lod_indices.extend(&dark_lods[lod.start as usize..(lod.start + lod.count) as usize]);
            lod_indices.extend(glowing.clone());
            (lod.start, lod.count) = (start as u32, (lod_indices.len() - start) as u32);
        }
        dark.extend(glowing);
        let mesh = Mesh {
            vertices: vertices.into(),
            indices: dark.into(),
            lods: lods.into(),
            lod_indices: lod_indices.into(),
            material: MaterialFactors { base_color: [1.0; 4], metallic: 0.0, roughness: 0.8, vertex_emission: true, ..MaterialFactors::default() },
            transform: DMat4::from_translation(corner),
            ..Mesh::default()
        };
        Some(Hlod { level, mesh, error: self.error, min, max, children: self.children })
    }
}

/// `simplify`'s triangles and error (as a share of the scale it is given, here in metres) for `indices`
/// with only the vertices they use: it may weld to any it sees.
fn simplified_alone(
    vertices: &[Vertex],
    indices: &[u32],
    simplify: impl FnOnce(&[u32], &VertexDataAdapter<'_>, f32) -> (Vec<u32>, f32),
) -> (Vec<u32>, f32) {
    let mut used = indices.to_vec();
    used.sort_unstable();
    used.dedup();
    let own: Vec<Vertex> = used.iter().map(|&i| vertices[i as usize]).collect();
    let local: Vec<u32> = indices.iter().map(|i| used.binary_search(i).expect("used holds every index") as u32).collect();
    let adapter = VertexDataAdapter::new(bytemuck::cast_slice(&own), size_of::<Vertex>(), std::mem::offset_of!(Vertex, position))
        .expect("Vertex holds its position");
    let scale = meshopt::simplify_scale(&adapter);
    let (fewer, error) = simplify(&local, &adapter, scale);
    (fewer.into_iter().map(|i| used[i as usize]).collect(), error * scale)
}

/// Each material's mean linear albedo and emitted radiance, factors included, by material index.
fn material_colors(document: &gltf::Document, images: &[gltf::image::Data]) -> Vec<([f32; 3], [f32; 3])> {
    let mut image_means: HashMap<usize, [f32; 3]> = HashMap::new();
    document
        .materials()
        .map(|material| {
            let pbr = material.pbr_metallic_roughness();
            let mut mean = |texture: Option<gltf::texture::Info>| texture.map_or([1.0; 3], |info| {
                let index = info.texture().source().index();
                *image_means.entry(index).or_insert_with(|| {
                    let mean = images.get(index).and_then(crate::image_to_texture_asset).map_or([1.0; 4], |t| t.mean(true));
                    [mean[0], mean[1], mean[2]]
                })
            });
            let (factor, albedo) = (pbr.base_color_factor(), mean(pbr.base_color_texture()));
            let emitted = material.emissive_factor().map(|c| c * material.emissive_strength().unwrap_or(1.0));
            let emission = if emitted == [0.0; 3] { emitted } else { mean(material.emissive_texture()) };
            (std::array::from_fn(|c| albedo[c] * factor[c]), std::array::from_fn(|c| emission[c] * emitted[c]))
        })
        .collect()
}

/// The HLODs of `document`'s default scene placed under `root`, children before parents, from
/// every mesh node but `excluded`, skinned and over-wide ones (and only their opaque primitives).
pub(crate) fn build(document: &gltf::Document, buffers: &[gltf::buffer::Data], images: &[gltf::image::Data], root: DMat4, excluded: &HashSet<usize>) -> Vec<Hlod> {
    let colors = material_colors(document, images);
    let corner = |(x, z): (i32, i32), level: usize| DVec3::new(f64::from(x * CELLS[level]) * CELL_SIZE, 0.0, f64::from(z * CELLS[level]) * CELL_SIZE);
    let mut cells: BTreeMap<(i32, i32), Soup> = BTreeMap::new();
    for (node, world) in crate::mesh_nodes(document) {
        let gltf_node = document.nodes().nth(node).expect("mesh_nodes lists document nodes");
        if excluded.contains(&node) || gltf_node.skin().is_some() {
            continue;
        }
        let world = root * world;
        // By its geometry, not its origin: scenes may bake theirs in place.
        let Some((min, max)) = NodeStreaming::read(&gltf_node).map(|s| s.bounds(world)) else { continue };
        if (max.x - min.x).max(max.z - min.z) > MAX_WIDTH {
            continue;
        }
        let cell = cell_of((min + max) * 0.5);
        let origin = corner(cell, 0);
        let mirrored = world.determinant() < 0.0;
        let soup = cells.entry(cell).or_default();
        let mut used = false;
        for primitive in gltf_node.mesh().into_iter().flat_map(|m| m.primitives()) {
            if primitive.mode() != gltf::mesh::Mode::Triangles || primitive.material().alpha_mode() != gltf::material::AlphaMode::Opaque {
                continue;
            }
            let reader = primitive.reader(|b| buffers.get(b.index()).map(|d| d.0.as_slice()));
            let Some(positions) = reader.read_positions() else { continue };
            let positions: Vec<[f32; 3]> = positions.collect();
            let normals: Vec<[f32; 3]> = reader.read_normals().map_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()], Iterator::collect);
            let mut indices: Vec<u32> = reader.read_indices().map_or_else(|| (0..positions.len() as u32).collect(), |i| i.into_u32().collect());
            if indices.iter().any(|&i| i as usize >= positions.len()) || normals.len() != positions.len() {
                continue;
            }
            if mirrored {
                for triangle in indices.as_chunks_mut::<3>().0 {
                    triangle.swap(1, 2);
                }
            }
            let (color, [r, g, b]) = primitive.material().index().and_then(|i| colors.get(i)).copied().unwrap_or(([1.0; 3], [0.0; 3]));
            let mut tints: Vec<[f32; 3]> = reader.read_colors(0).map_or_else(Vec::new, |c| c.into_rgb_f32().collect());
            tints.resize(positions.len(), [1.0; 3]);
            let to_f32 = |v: DVec3| [v.x as f32, v.y as f32, v.z as f32];
            let vertices = positions.iter().zip(&normals).zip(&tints).map(|((p, n), tint)| Vertex {
                position: to_f32(world.transform_point3(DVec3::from(p.map(f64::from))) - origin),
                normal: to_f32(world.transform_vec3(DVec3::from(n.map(f64::from))).normalized()),
                color: std::array::from_fn(|c| color[c] * tint[c]),
                uv: [0.0; 2],
                tangent: [r, g, b, 1.0],
            });
            soup.push(vertices, indices);
            used = true;
        }
        if used {
            soup.children.push(node);
        }
    }

    let mut hlods: Vec<Hlod> = Vec::new();
    let mut level_cells: Vec<((i32, i32), usize)> = Vec::new();
    for (cell, soup) in cells {
        if let Some(hlod) = soup.finish(0, corner(cell, 0)) {
            level_cells.push((cell, hlods.len()));
            hlods.push(hlod);
        }
    }
    for level in 1..CELLS.len() {
        let ratio = CELLS[level] / CELLS[level - 1];
        let mut groups: BTreeMap<(i32, i32), Soup> = BTreeMap::new();
        for &((x, z), child) in &level_cells {
            let group = (x.div_euclid(ratio), z.div_euclid(ratio));
            let offset = hlods[child].mesh.transform.cols[3].xyz() - corner(group, level);
            let soup = groups.entry(group).or_default();
            let mesh = &hlods[child].mesh;
            let shift = |v: &Vertex| Vertex { position: [v.position[0] + offset.x as f32, v.position[1] + offset.y as f32, v.position[2] + offset.z as f32], ..*v };
            soup.push(mesh.vertices.iter().map(shift), mesh.indices.iter().copied());
            soup.error = soup.error.max(hlods[child].error);
            soup.children.push(child);
        }
        level_cells.clear();
        for (group, soup) in groups {
            if let Some(hlod) = soup.finish(level, corner(group, level)) {
                level_cells.push((group, hlods.len()));
                hlods.push(hlod);
            }
        }
    }
    hlods
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 100 m wall of 0.5 m quads facing +Z, with a 1 × 2 m lit pane 5 cm before it every 10 m,
    /// and a lamp of 10 cm floating 3 m off.
    fn lit_wall() -> Soup {
        let mut soup = Soup::default();
        let mut quad = |x: f32, y: f32, z: f32, w: f32, h: f32, emission: f32| {
            let vertex = |x: f32, y: f32| Vertex {
                position: [x, y, z],
                normal: [0.0, 0.0, 1.0],
                color: [0.5; 3],
                uv: [0.0; 2],
                tangent: [emission, emission * 0.5, 0.0, 1.0],
            };
            soup.push([vertex(x, y), vertex(x + w, y), vertex(x + w, y + h), vertex(x, y + h)], [0, 1, 2, 0, 2, 3]);
        };
        for i in 0..200 {
            for j in 0..20 {
                quad(i as f32 * 0.5, j as f32 * 0.5, 0.0, 0.5, 0.5, 0.0);
            }
        }
        for i in 0..10 {
            quad(i as f32 * 10.0 + 4.0, 4.0, 0.05, 1.0, 2.0, 14.0);
        }
        quad(52.0, 8.0, 3.0, 0.1, 0.1, 2500.0);
        soup
    }

    fn light(vertices: &[Vertex], indices: &[u32]) -> f32 {
        let area = |[a, b, c]: [Vec3; 3]| (b - a).cross(c - a).mag() * 0.5;
        indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| area(t.map(|i| vertices[i as usize].position.into())) * t.iter().map(|&i| vertices[i as usize].tangent[0]).sum::<f32>() / 3.0)
            .sum()
    }

    #[test]
    fn simplified_meshes_give_off_the_light_of_what_they_stand_in_for() {
        let soup = lit_wall();
        let before = light(&soup.vertices, &soup.indices);
        for level in 0..CELLS.len() {
            let hlod = lit_wall().finish(level, DVec3::zero()).unwrap();
            let mesh = &hlod.mesh;
            assert!(mesh.indices.len() < soup.indices.len(), "level {level}: {}", mesh.indices.len());
            let after = light(&mesh.vertices, &mesh.indices);
            assert!((after / before - 1.0).abs() < 0.01, "level {level}: {before} -> {after}");
            let lit = mesh.vertices.iter().filter(|v| v.tangent[0] == 14.0);
            assert!(lit.clone().count() > 0 && lit.clone().all(|v| v.position[2] >= hlod.error as f32), "level {level}: a wall may bury a window");
            for lod in mesh.lods.iter() {
                let lod = light(&mesh.vertices, &mesh.lod_indices[lod.start as usize..(lod.start + lod.count) as usize]);
                assert!((lod / before - 1.0).abs() < 0.01, "level {level}: {lod}");
            }
        }
    }

    #[test]
    fn simplified_boxes_keep_their_faces_normals() {
        let mut soup = Soup::default();
        for house in 0..20 {
            for axis in 0..3 {
                for side in [0.0, 1.0] {
                    let at = |u: f32, v: f32| {
                        let mut p = [0.0; 3];
                        (p[axis], p[(axis + 1) % 3], p[(axis + 2) % 3]) = (side * 8.0, u * 8.0, v * 8.0);
                        let mut normal = [0.0; 3];
                        normal[axis] = side * 2.0 - 1.0;
                        // Each face its own colour.
                        Vertex { position: [p[0] + house as f32 * 12.0, p[1], p[2]], normal, color: normal.map(|c| c * 0.5 + 0.5), uv: [0.0; 2], tangent: [0.0, 0.0, 0.0, 1.0] }
                    };
                    let order = if side > 0.0 { [0, 1, 2, 0, 2, 3] } else { [0, 2, 1, 0, 3, 2] };
                    soup.push([at(0.0, 0.0), at(1.0, 0.0), at(1.0, 1.0), at(0.0, 1.0)], order);
                }
            }
        }
        let mesh = soup.finish(0, DVec3::zero()).unwrap().mesh;
        for t in mesh.indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| mesh.vertices[i as usize]);
            let face = (Vec3::from(b.position) - Vec3::from(a.position)).cross(Vec3::from(c.position) - Vec3::from(a.position)).normalized();
            for v in [a, b, c] {
                assert!(face.dot(v.normal.into()) > 0.99, "{face:?} {:?}", v.normal);
                assert_eq!(v.color, v.normal.map(|c| c * 0.5 + 0.5));
            }
        }
    }

    #[test]
    fn meshes_go_to_the_cell_their_geometry_is_in() {
        // Three triangles, all of nodes at the origin: at it, 700 m away, and 1 km wide.
        let json = r#"{
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 108, "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAAvRAAAAAAAAAAAAEAvRAAAAAAAAAAAAAAvRAAAgD8AAAAAAAAAAAAAAAAAAAAAAAB6RAAAAAAAAAAAAAAAAAAAgD8AAAAA" }],
            "bufferViews": [{ "buffer": 0, "byteLength": 108 }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0] },
                { "bufferView": 0, "byteOffset": 36, "componentType": 5126, "count": 3, "type": "VEC3", "min": [700, 0, 0], "max": [701, 1, 0] },
                { "bufferView": 0, "byteOffset": 72, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1000, 1, 0] }
            ],
            "meshes": [
                { "primitives": [{ "attributes": { "POSITION": 0 } }] },
                { "primitives": [{ "attributes": { "POSITION": 1 } }] },
                { "primitives": [{ "attributes": { "POSITION": 2 } }] }
            ],
            "scene": 0,
            "scenes": [{ "nodes": [0, 1, 2] }],
            "nodes": [{ "mesh": 0 }, { "mesh": 1 }, { "mesh": 2 }]
        }"#;
        let (document, buffers, images) = gltf::import_slice(json.as_bytes()).expect("valid glTF");
        let hlods = build(&document, &buffers, &images, DMat4::identity(), &HashSet::new());
        let cells: Vec<_> = hlods.iter().filter(|h| h.level == 0).map(|h| (h.children.clone(), h.min.x, h.max.x)).collect();
        assert_eq!(cells, [(vec![0], 0.0, 1.0), (vec![1], 700.0, 701.0)]);
    }

    #[test]
    fn far_hlods_draw_and_hold_near_their_line() {
        let hlod = Hlod { level: 0, mesh: Mesh::default(), error: 0.5, min: DVec3::zero(), max: DVec3::one(), children: Vec::new() };
        let at = |x: f64| DVec3::new(1.0 + x, 0.5, 0.5);
        assert!(!hlod.is_far(at(500.0), false, SWITCH_PER_ERROR));
        assert!(hlod.is_far(at(700.0), false, SWITCH_PER_ERROR));
        assert!(hlod.is_far(at(560.0), true, SWITCH_PER_ERROR));
        assert!(!hlod.is_far(at(520.0), true, SWITCH_PER_ERROR));
        // At 4K the error shows twice as far; the level's switch stays the nearest.
        assert!(!hlod.is_far(at(900.0), false, 2.0 * SWITCH_PER_ERROR));
        assert!(hlod.is_far(at(1100.0), false, 2.0 * SWITCH_PER_ERROR));
        assert!(hlod.is_far(at(610.0), false, 100.0));
    }
}
