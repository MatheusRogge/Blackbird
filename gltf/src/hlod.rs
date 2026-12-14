//! Hierarchical LODs of a scene's static meshes, after GTA V's LOD and SLOD parents: each
//! streaming cell's opaque meshes merged into one coarse mesh (level 0), 4 × 4 of those merged
//! again (level 1), and 4 × 4 of those (level 2, 16 × 16 cells). A parent stands in for its
//! children while the camera is far enough that its error stays under about a pixel, or while
//! the cell's own nodes are still loading (`GltfScene`). Colour is per vertex, each material's
//! mean albedo, under one plain material, so an HLOD is one draw.

use std::collections::{BTreeMap, HashMap, HashSet};

use meshopt::VertexDataAdapter;
use rendering::{
    mesh::{DMat4, MaterialFactors, Mesh, Vertex},
    origin::{CELL_SIZE, cell_of},
};
use ultraviolet::DVec3;

use crate::lod::build_lods;

/// Cells per side an HLOD covers, by level.
const CELLS: [i32; 3] = [1, 4, 16];

/// Metres from an HLOD past which it is drawn, by level (GTA V's LOD, SLOD1, SLOD2 ranges). Each
/// is simplified as far as its error stays under about a pixel there (`SWITCH_PER_ERROR`).
const SWITCH: [f64; 3] = [300.0, 1000.0, 3000.0];

/// Merged meshes under this many triangles are kept whole.
const MIN_TRIANGLES: usize = 64;

/// Metres of distance per metre of error where the error projects to about a pixel at 1080p with
/// a 60° field of view.
const SWITCH_PER_ERROR: f64 = 1000.0;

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
    /// Whether the camera at `eye` is far enough to draw this instead of its children. Once drawn,
    /// it holds until 10 % closer, so a camera at the line doesn't flicker between them.
    pub(crate) fn is_far(&self, eye: DVec3, drawn: bool) -> bool {
        let gap = (eye.clamped(self.min, self.max) - eye).mag();
        let switch = (self.error * SWITCH_PER_ERROR).max(SWITCH[self.level]);
        gap > if drawn { switch * 0.9 } else { switch }
    }
}

/// A merged triangle soup in the space of `corner`.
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

    /// Simplified as far as its own error stays under `SWITCH[level]`'s pixel, unused vertices
    /// dropped, as an HLOD at `corner`.
    fn finish(mut self, level: usize, corner: DVec3) -> Option<Hlod> {
        if self.indices.is_empty() {
            return None;
        }
        if self.indices.len() / 3 >= MIN_TRIANGLES {
            let adapter = VertexDataAdapter::new(bytemuck::cast_slice(&self.vertices), size_of::<Vertex>(), std::mem::offset_of!(Vertex, position))
                .expect("Vertex holds its position");
            let scale = meshopt::simplify_scale(&adapter);
            let budget = (SWITCH[level] / SWITCH_PER_ERROR - self.error).max(0.0) as f32 / scale;
            let mut error = 0.0;
            let simplified = meshopt::simplify_sloppy(&self.indices, &adapter, MIN_TRIANGLES * 3, budget, Some(&mut error));
            if !simplified.is_empty() {
                self.error += f64::from(error * scale);
                self.indices = simplified;
            }
        }
        let mut remap = HashMap::new();
        let mut vertices = Vec::new();
        for i in &mut self.indices {
            *i = *remap.entry(*i).or_insert_with(|| {
                vertices.push(self.vertices[*i as usize]);
                vertices.len() as u32 - 1
            });
        }
        let (mut min, mut max) = (DVec3::broadcast(f64::MAX), DVec3::broadcast(f64::MIN));
        for v in &vertices {
            let p = corner + DVec3::from(v.position.map(f64::from));
            (min, max) = (min.min_by_component(p), max.max_by_component(p));
        }
        let (lods, lod_indices) = build_lods(&vertices, &self.indices);
        let mesh = Mesh {
            vertices: vertices.into(),
            indices: self.indices.into(),
            lods: lods.into(),
            lod_indices: lod_indices.into(),
            material: MaterialFactors { base_color: [1.0; 4], metallic: 0.0, roughness: 0.8, ..MaterialFactors::default() },
            transform: DMat4::from_translation(corner),
            ..Mesh::default()
        };
        Some(Hlod { level, mesh, error: self.error, min, max, children: self.children })
    }
}

/// Mean linear albedo of each material's base colour, its factor included, by material index.
fn material_colors(document: &gltf::Document, images: &[gltf::image::Data]) -> Vec<[f32; 3]> {
    let mut image_means: HashMap<usize, [f32; 3]> = HashMap::new();
    document
        .materials()
        .map(|material| {
            let pbr = material.pbr_metallic_roughness();
            let mean = pbr.base_color_texture().map_or([1.0; 3], |info| {
                let index = info.texture().source().index();
                *image_means.entry(index).or_insert_with(|| {
                    let mean = images.get(index).and_then(crate::image_to_texture_asset).map_or([1.0; 4], |t| t.mean(true));
                    [mean[0], mean[1], mean[2]]
                })
            });
            let factor = pbr.base_color_factor();
            [mean[0] * factor[0], mean[1] * factor[1], mean[2] * factor[2]]
        })
        .collect()
}

/// The HLODs of `document`'s default scene placed under `root`, children before parents, from
/// every mesh node but `excluded` and skinned ones (and only their opaque primitives).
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
        let cell = cell_of(world.cols[3].xyz());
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
            let color = primitive.material().index().and_then(|i| colors.get(i)).copied().unwrap_or([1.0; 3]);
            let to_f32 = |v: DVec3| [v.x as f32, v.y as f32, v.z as f32];
            let vertices = positions.iter().zip(&normals).map(|(p, n)| Vertex {
                position: to_f32(world.transform_point3(DVec3::from(p.map(f64::from))) - origin),
                normal: to_f32(world.transform_vec3(DVec3::from(n.map(f64::from))).normalized()),
                color,
                uv: [0.0; 2],
                tangent: [1.0, 0.0, 0.0, 1.0],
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

    #[test]
    fn far_hlods_draw_and_hold_near_their_line() {
        let hlod = Hlod { level: 0, mesh: Mesh::default(), error: 0.5, min: DVec3::zero(), max: DVec3::one(), children: Vec::new() };
        let at = |x: f64| DVec3::new(1.0 + x, 0.5, 0.5);
        assert!(!hlod.is_far(at(400.0), false));
        assert!(hlod.is_far(at(600.0), false));
        assert!(hlod.is_far(at(480.0), true));
        assert!(!hlod.is_far(at(440.0), true));
    }
}
