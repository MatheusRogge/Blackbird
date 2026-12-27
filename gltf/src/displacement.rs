//! Height maps in a material's `extras`: `blackbird_displacement { texture, scale, tessellation }`
//! (no ratified glTF extension covers them). White is the authored surface, black `scale` metres
//! under it. Without `tessellation` pixels trace the relief (`gbuffer`'s `fs_relief`); with it the
//! mesh is subdivided here until its vertices are that many metres apart and moved, so its outline
//! and shadows follow too.

use std::collections::HashMap;

use rendering::{
    mesh::{Vec3, Vertex},
    texture::TextureAsset,
};
use serde::Deserialize;
use serde_json::Value;

pub const EXTRAS_KEY: &str = "blackbird_displacement";

/// Deepest relief (m).
const MAX_SCALE: f32 = 0.5;
/// Most triangles a primitive is subdivided into; it keeps coarser ones past that.
const MAX_TRIANGLES: usize = 1 << 17;

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct DisplacementData {
    /// Index into the glTF's `textures`; red is the height.
    pub texture: usize,
    pub scale: f32,
    /// Metres (mesh-local) between vertices; `None` leaves the mesh flat.
    #[serde(default)]
    pub tessellation: Option<f32>,
}

/// The material's displacement; an invalid one is logged and ignored.
pub fn read(material: &gltf::Material<'_>) -> Option<DisplacementData> {
    let raw = material.extras().as_ref()?;
    let Ok(Value::Object(extras)) = serde_json::from_str::<Value>(raw.get()) else { return None };
    let data: DisplacementData = serde_json::from_value(extras.get(EXTRAS_KEY)?.clone())
        .inspect_err(|err| log::warn!("material {:?}: invalid {EXTRAS_KEY}: {err}", material.name().unwrap_or("<unnamed>")))
        .ok()?;
    (data.scale > 0.0).then(|| DisplacementData { scale: data.scale.min(MAX_SCALE), tessellation: data.tessellation.filter(|&t| t > 0.0), ..data })
}

/// Subdivides the triangles until no edge is longer than `spacing` and sinks the vertices by
/// `texture`. Vertices sharing a position move together, along their mean normal by their mean
/// height, so corners and UV seams don't crack open.
pub(crate) fn tessellate(vertices: &mut Vec<Vertex>, indices: &mut Vec<u32>, texture: &TextureAsset, scale: f32, spacing: f32) {
    while subdivide(vertices, indices, spacing) {}

    let position = |i: u32| Vec3::from(vertices[i as usize].position);
    let (mut uv_area, mut triangles) = (0.0, 0);
    for &[a, b, c] in indices.as_chunks::<3>().0 {
        let [a, b, c] = [a, b, c].map(|i| vertices[i as usize].uv);
        uv_area += ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs() * 0.5;
        triangles += 1;
    }
    // Heights are averaged over the texels a vertex stands for: detail finer than that would alias.
    let texels = (2.0 * uv_area / triangles.max(1) as f32 * (texture.width * texture.height) as f32).sqrt();
    let radius = (texels * 0.5) as i32;

    let mut shared: HashMap<[u32; 3], (Vec3, f32, f32)> = HashMap::new();
    let key = |p: [f32; 3]| p.map(|c| (c + 0.0).to_bits());
    for (i, v) in vertices.iter().enumerate() {
        let entry = shared.entry(key(position(i as u32).into())).or_insert((Vec3::zero(), 0.0, 0.0));
        entry.0 += v.normal.into();
        entry.1 += height(texture, v.uv, radius);
        entry.2 += 1.0;
    }
    for v in vertices {
        let (normal, height, count) = shared[&key(v.position)];
        if normal.mag_sq() > 1e-12 {
            v.position = (Vec3::from(v.position) - normal.normalized() * ((1.0 - height / count) * scale)).into();
        }
    }
}

/// Splits every edge longer than `spacing` in half; whether to go on. An edge splits by its length
/// alone, so triangles sharing one (even across a UV seam) agree and no gap opens.
fn subdivide(vertices: &mut Vec<Vertex>, indices: &mut Vec<u32>, spacing: f32) -> bool {
    let mut middles: HashMap<(u32, u32), u32> = HashMap::new();
    let mut out = Vec::with_capacity(indices.len() * 4);
    let before = vertices.len();
    for &[a, b, c] in indices.as_chunks::<3>().0 {
        let mut middle = |a: u32, b: u32| {
            let (a, b) = (a.min(b), a.max(b));
            let (va, vb) = (vertices[a as usize], vertices[b as usize]);
            if (Vec3::from(vb.position) - Vec3::from(va.position)).mag() <= spacing {
                return None;
            }
            Some(*middles.entry((a, b)).or_insert_with(|| {
                vertices.push(halfway(&va, &vb));
                vertices.len() as u32 - 1
            }))
        };
        match (middle(a, b), middle(b, c), middle(c, a)) {
            (None, None, None) => out.extend([a, b, c]),
            (Some(ab), None, None) => out.extend([a, ab, c, ab, b, c]),
            (None, Some(bc), None) => out.extend([b, bc, a, bc, c, a]),
            (None, None, Some(ca)) => out.extend([c, ca, b, ca, a, b]),
            (Some(ab), Some(bc), None) => out.extend([ab, b, bc, a, ab, bc, a, bc, c]),
            (None, Some(bc), Some(ca)) => out.extend([bc, c, ca, b, bc, ca, b, ca, a]),
            (Some(ab), None, Some(ca)) => out.extend([ca, a, ab, c, ca, ab, c, ab, b]),
            (Some(ab), Some(bc), Some(ca)) => out.extend([a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca]),
        }
    }
    if out.len() / 3 > MAX_TRIANGLES {
        log::warn!("displacement: {} triangles are as fine as {MAX_TRIANGLES} allow, coarser than {spacing} m", indices.len() / 3);
        vertices.truncate(before);
        return false;
    }
    let split = !middles.is_empty();
    *indices = out;
    split
}

fn halfway(a: &Vertex, b: &Vertex) -> Vertex {
    fn mean<const N: usize>(a: [f32; N], b: [f32; N]) -> [f32; N] {
        std::array::from_fn(|i| (a[i] + b[i]) * 0.5)
    }
    let unit = |v: [f32; 3], or: [f32; 3]| if Vec3::from(v).mag_sq() > 1e-12 { Vec3::from(v).normalized().into() } else { or };
    let [x, y, z] = unit(mean([a.tangent[0], a.tangent[1], a.tangent[2]], [b.tangent[0], b.tangent[1], b.tangent[2]]), [1.0, 0.0, 0.0]);
    Vertex {
        position: mean(a.position, b.position),
        normal: unit(mean(a.normal, b.normal), a.normal),
        color: mean(a.color, b.color),
        uv: mean(a.uv, b.uv),
        tangent: [x, y, z, a.tangent[3]],
    }
}

/// `texture`'s red at `uv` (0–1, repeating), averaged over the texels within `radius`, at most 8
/// samples a side.
fn height(texture: &TextureAsset, uv: [f32; 2], radius: i32) -> f32 {
    let (width, height) = (texture.width as i32, texture.height as i32);
    let (x, y) = ((uv[0] * width as f32).floor() as i32, (uv[1] * height as f32).floor() as i32);
    let step = (radius / 4).max(1) as usize;
    let (mut sum, mut count) = (0.0, 0.0);
    for dy in (-radius..=radius).step_by(step) {
        for dx in (-radius..=radius).step_by(step) {
            let texel = (y + dy).rem_euclid(height) * width + (x + dx).rem_euclid(width);
            sum += f32::from(texture.data[texel as usize * 4]) / 255.0;
            count += 1.0;
        }
    }
    sum / count
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vertex(position: [f32; 3], normal: [f32; 3], uv: [f32; 2]) -> Vertex {
        Vertex { position, normal, color: [1.0; 3], uv, tangent: [1.0, 0.0, 0.0, 1.0] }
    }

    /// Two 1 m squares meeting at a right angle along X = 1, with vertices of their own there and
    /// different UVs.
    fn corner() -> (Vec<Vertex>, Vec<u32>) {
        let (up, side) = ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0]);
        let vertices = vec![
            vertex([0.0, 0.0, 0.0], up, [0.0, 0.0]),
            vertex([0.0, 0.0, 1.0], up, [0.0, 1.0]),
            vertex([1.0, 0.0, 1.0], up, [1.0, 1.0]),
            vertex([1.0, 0.0, 0.0], up, [1.0, 0.0]),
            vertex([1.0, 0.0, 0.0], side, [0.3, 0.0]),
            vertex([1.0, 0.0, 1.0], side, [0.3, 0.7]),
            vertex([1.0, -1.0, 1.0], side, [0.9, 0.7]),
            vertex([1.0, -1.0, 0.0], side, [0.9, 0.0]),
        ];
        (vertices, vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7])
    }

    fn noise() -> TextureAsset {
        TextureAsset::new(16, 16, (0..256u32).flat_map(|i| [(i.wrapping_mul(2654435761) >> 24) as u8; 4]).collect())
    }

    #[test]
    fn surfaces_are_subdivided_and_stay_closed() {
        let (mut vertices, mut indices) = corner();
        tessellate(&mut vertices, &mut indices, &TextureAsset::new(1, 1, vec![255; 4]), 0.1, 0.1);
        let position = |i: &u32| Vec3::from(vertices[*i as usize].position);
        let mut area = 0.0;
        for t in indices.as_chunks::<3>().0 {
            let [a, b, c] = [position(&t[0]), position(&t[1]), position(&t[2])];
            assert!([b - a, c - b, a - c].iter().all(|e| e.mag() <= 0.1));
            let normal = (b - a).cross(c - a);
            assert!(normal.dot(vertices[t[0] as usize].normal.into()) > 0.0, "keeps its winding");
            area += normal.mag() * 0.5;
        }
        assert!((area - 2.0).abs() < 1e-3, "white stays where it was: {area}");

        let (mut vertices, mut indices) = corner();
        tessellate(&mut vertices, &mut indices, &noise(), 0.1, 0.1);
        let bits = |i: u32| vertices[i as usize].position.map(|c| (c + 0.0).to_bits());
        let mut edges: HashMap<_, i32> = HashMap::new();
        for &[a, b, c] in indices.as_chunks::<3>().0 {
            for (a, b) in [(a, b), (b, c), (c, a)] {
                *edges.entry((bits(a), bits(b))).or_default() += 1;
                *edges.entry((bits(b), bits(a))).or_default() -= 1;
            }
        }
        // Only the outline, 6 m of it, borders a single triangle: the seam holds.
        let open = edges.values().filter(|&&n| n > 0).count();
        assert_eq!(open, 6 * 16);
        assert!(vertices.iter().any(|v| v.position[1] < -0.02 && v.normal[1] > 0.5), "and it moved");
    }

    #[test]
    fn subdividing_stops_at_the_limit() {
        let (mut vertices, mut indices) = corner();
        tessellate(&mut vertices, &mut indices, &noise(), 0.1, 1e-4);
        assert!(indices.len() / 3 <= MAX_TRIANGLES && indices.len() / 3 > MAX_TRIANGLES / 8);
        assert!(indices.iter().all(|&i| (i as usize) < vertices.len()));
    }
}
