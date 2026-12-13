//! Coarser versions of a mesh's triangles (`rendering::mesh::Lod`), drawn instead of it when it
//! is small on screen.

use meshopt::{SimplifyOptions, VertexDataAdapter};
use rendering::mesh::{Lod, Vertex};

/// Meshes with fewer indices than this keep only their full triangles.
const MIN_INDICES: usize = 3 * 128;
/// A level must keep at most this share of the previous one's indices, or simplification stops.
const MIN_REDUCTION: f32 = 0.8;
/// Normal and UV weights in the error, against position as a share of the mesh's extent. A nearly
/// flat region (a curtain's folds) moved little but still shaded differently under position alone.
const ATTRIBUTE_WEIGHTS: [f32; 5] = [1.0, 1.0, 1.0, 0.5, 0.5];

/// Levels of `indices`, each aiming at half the triangles of the one before, simplified from the
/// full mesh with its open borders locked (so meshes meeting along them don't crack) and its
/// normals and UVs counted in the error (`ATTRIBUTE_WEIGHTS`), until one
/// gets below `MIN_INDICES` or stops shrinking. Returns the levels and their indices end to end.
pub fn build_lods(vertices: &[Vertex], indices: &[u32]) -> (Vec<Lod>, Vec<u32>) {
    let (mut lods, mut all) = (Vec::new(), Vec::new());
    if indices.len() < MIN_INDICES {
        return (lods, all);
    }
    let adapter = VertexDataAdapter::new(bytemuck::cast_slice(vertices), size_of::<Vertex>(), std::mem::offset_of!(Vertex, position))
        .expect("Vertex holds its position");
    let scale = meshopt::simplify_scale(&adapter);
    let attributes: Vec<f32> = vertices.iter().flat_map(|v| [v.normal[0], v.normal[1], v.normal[2], v.uv[0], v.uv[1]]).collect();
    // An empty slice still passes a non-null pointer, which meshopt reads a lock per vertex from.
    let locks = vec![false; vertices.len()];
    let mut previous = indices.len();
    loop {
        let target = (previous / 2) / 3 * 3;
        if target < MIN_INDICES {
            break;
        }
        let mut error = 0.0;
        let lod = meshopt::simplify_with_attributes_and_locks(
            indices,
            &adapter,
            &attributes,
            &ATTRIBUTE_WEIGHTS,
            size_of_val(&ATTRIBUTE_WEIGHTS),
            &locks,
            target,
            1.0,
            SimplifyOptions::LockBorder,
            Some(&mut error),
        );
        if lod.is_empty() || lod.len() as f32 > previous as f32 * MIN_REDUCTION {
            break;
        }
        lods.push(Lod { start: all.len() as u32, count: lod.len() as u32, error: error * scale });
        previous = lod.len();
        all.extend(lod);
    }
    (lods, all)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An n×n grid of quads in XZ, bent into a gentle bump.
    fn bumpy_grid(n: u32) -> (Vec<Vertex>, Vec<u32>) {
        let mut vertices = Vec::new();
        for z in 0..=n {
            for x in 0..=n {
                let (fx, fz) = (x as f32 / n as f32, z as f32 / n as f32);
                let y = 0.1 * (fx * std::f32::consts::PI).sin() * (fz * std::f32::consts::PI).sin();
                vertices.push(Vertex { position: [fx, y, fz], normal: [0.0, 1.0, 0.0], color: [1.0; 3], uv: [fx, fz], tangent: [1.0, 0.0, 0.0, 1.0] });
            }
        }
        let mut indices = Vec::new();
        for z in 0..n {
            for x in 0..n {
                let i = z * (n + 1) + x;
                indices.extend([i, i + n + 1, i + 1, i + 1, i + n + 1, i + n + 2]);
            }
        }
        (vertices, indices)
    }

    #[test]
    fn levels_shrink_and_grow_coarser() {
        let (vertices, indices) = bumpy_grid(32);
        let (lods, all) = build_lods(&vertices, &indices);
        assert!(lods.len() >= 2, "{lods:?}");
        let mut previous = (indices.len() as u32, 0.0);
        for lod in &lods {
            assert!(lod.count <= previous.0 * 4 / 5 && lod.count % 3 == 0, "{lod:?}");
            assert!(lod.error >= previous.1 && lod.error < 0.1, "{lod:?}");
            assert!(all[lod.start as usize..][..lod.count as usize].iter().all(|&i| (i as usize) < vertices.len()));
            previous = (lod.count, lod.error);
        }
    }

    #[test]
    fn small_meshes_get_no_levels() {
        let (vertices, indices) = bumpy_grid(4);
        assert!(build_lods(&vertices, &indices).0.is_empty());
    }
}
