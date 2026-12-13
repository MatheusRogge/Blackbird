//! Heightfield terrain: the `Terrain` entity holds the heights for gameplay queries (`height_at`),
//! and the terrain is drawn as ordinary `Mesh` tiles (built by the glTF loader) whose
//! `Mesh::terrain` material blends up to four tiled layers by a splat map in `gbuffer`.

use std::sync::Arc;

use engine_core::entity::Entity;
use ultraviolet::DVec3;

use crate::texture::TextureAsset;

/// Heights on a regular grid: `columns` samples along X by `rows` along Z, row-major from −X −Z.
#[derive(Debug, Clone, PartialEq)]
pub struct Heightfield {
    pub columns: u32,
    pub rows: u32,
    /// Metres above the terrain's origin.
    pub heights: Vec<f32>,
}

impl Heightfield {
    pub fn at(&self, column: u32, row: u32) -> f32 {
        self.heights[(row.min(self.rows - 1) * self.columns + column.min(self.columns - 1)) as usize]
    }

    /// Bilinear height at fractional grid coordinates, clamped to the grid.
    pub fn sample(&self, column: f64, row: f64) -> f64 {
        let column = column.clamp(0.0, f64::from(self.columns - 1));
        let row = row.clamp(0.0, f64::from(self.rows - 1));
        let (c, r) = (column.floor() as u32, row.floor() as u32);
        let (fc, fr) = (column - f64::from(c), row - f64::from(r));
        let h = |dc, dr| f64::from(self.at(c + dc, r + dr));
        let top = h(0, 0) * (1.0 - fc) + h(1, 0) * fc;
        let bottom = h(0, 1) * (1.0 - fc) + h(1, 1) * fc;
        top * (1.0 - fr) + bottom * fr
    }
}

/// A terrain in the world: `heightfield` stretched over `size` (metres in X and Z) with its −X −Z
/// corner at `origin`. Its tiles are separate `Mesh` entities.
#[derive(Debug, Clone)]
pub struct Terrain {
    pub heightfield: Arc<Heightfield>,
    pub origin: DVec3,
    pub size: [f64; 2],
}

impl Terrain {
    /// The terrain's height (world Y) under world `x`, `z`, bilinear between samples, or `None`
    /// outside it.
    pub fn height_at(&self, x: f64, z: f64) -> Option<f64> {
        let (u, v) = ((x - self.origin.x) / self.size[0], (z - self.origin.z) / self.size[1]);
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return None;
        }
        let field = &self.heightfield;
        Some(self.origin.y + field.sample(u * f64::from(field.columns - 1), v * f64::from(field.rows - 1)))
    }
}

impl Entity for Terrain {}

/// One of a terrain's material layers, repeated `tiling` times across the whole terrain. A missing
/// texture is white (albedo, metallic-roughness) or flat (normal). Albedo alpha is the layer's
/// height for blending: where the splat map mixes layers, the higher one shows through.
#[derive(Debug, Clone, Default)]
pub struct TerrainLayer {
    pub albedo: Option<Arc<TextureAsset>>,
    pub normal: Option<Arc<TextureAsset>>,
    /// glTF layout: G = roughness (metallic is always 0).
    pub metallic_roughness: Option<Arc<TextureAsset>>,
    pub tiling: f32,
}

/// Most layers a terrain blends.
pub const MAX_TERRAIN_LAYERS: usize = 4;

/// A terrain tile's material: `layers` (at most `MAX_TERRAIN_LAYERS`) weighted by the splat map's
/// R, G, B and A over the whole terrain (UV 0–1). Without a splat map every layer weighs the same.
#[derive(Debug, Clone, Default)]
pub struct TerrainMaterial {
    pub splat: Option<Arc<TextureAsset>>,
    pub layers: Vec<TerrainLayer>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn height_at_is_bilinear_inside_and_none_outside() {
        let heightfield = Arc::new(Heightfield { columns: 2, rows: 2, heights: vec![0.0, 2.0, 4.0, 6.0] });
        let terrain = Terrain { heightfield, origin: DVec3::new(10.0, 1.0, 20.0), size: [4.0, 8.0] };
        assert_eq!(terrain.height_at(10.0, 20.0), Some(1.0));
        assert_eq!(terrain.height_at(14.0, 28.0), Some(7.0));
        assert_eq!(terrain.height_at(12.0, 24.0), Some(4.0));
        assert_eq!(terrain.height_at(9.0, 24.0), None);
        assert_eq!(terrain.height_at(12.0, 28.5), None);
    }
}
