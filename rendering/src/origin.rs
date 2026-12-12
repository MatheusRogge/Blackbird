//! Camera-relative rendering. Everything the GPU sees in world space is relative to a render
//! origin near the camera, so f32 keeps sub-millimetre precision there however far the camera is
//! from the world's origin. The origin moves horizontally only (height stays absolute, which the
//! fog and the sky read), snapped to `ORIGIN_CELL`, and only once the camera strays a cell from it,
//! so passes that cache world-space data rarely see it change.

use ultraviolet::{DMat4, DVec3, DVec4, Mat4, Vec3, Vec4};

// Ultraviolet has no conversions between its f32 and f64 types.
pub fn dvec3(v: Vec3) -> DVec3 {
    DVec3::new(v.x as f64, v.y as f64, v.z as f64)
}

pub fn vec3(v: DVec3) -> Vec3 {
    Vec3::new(v.x as f32, v.y as f32, v.z as f32)
}

pub fn dmat4(m: Mat4) -> DMat4 {
    let c = |v: Vec4| DVec4::new(v.x as f64, v.y as f64, v.z as f64, v.w as f64);
    DMat4::new(c(m.cols[0]), c(m.cols[1]), c(m.cols[2]), c(m.cols[3]))
}

pub fn mat4(m: DMat4) -> Mat4 {
    let c = |v: DVec4| Vec4::new(v.x as f32, v.y as f32, v.z as f32, v.w as f32);
    Mat4::new(c(m.cols[0]), c(m.cols[1]), c(m.cols[2]), c(m.cols[3]))
}

/// The streaming grid (m, in XZ): the BVH keeps a static BLAS per cell and `GltfScene` loads the
/// cells nearest its focus first. A divisor of `ORIGIN_CELL`.
pub const CELL_SIZE: f64 = 128.0;

pub type Cell = (i32, i32);

pub fn cell_of(p: DVec3) -> Cell {
    ((p.x / CELL_SIZE).floor() as i32, (p.z / CELL_SIZE).floor() as i32)
}

pub fn cell_origin((x, z): Cell) -> DVec3 {
    DVec3::new(x as f64 * CELL_SIZE, 0.0, z as f64 * CELL_SIZE)
}

/// The origin's grid (m). A power of two, so it is a whole number of every power-of-two texel or
/// page the passes snap to.
pub const ORIGIN_CELL: f32 = 512.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RenderOrigin {
    /// Subtracted from world positions before they reach the GPU; y is always 0. A multiple of
    /// `ORIGIN_CELL`, so exact in f32 too.
    pub offset: DVec3,
    /// Counts the origin's moves, for passes that keep world-space data across frames.
    pub generation: u32,
}

impl RenderOrigin {
    /// Moves the origin to the cell under `eye` once `eye` is more than a cell from it (so back and
    /// forth across a cell's edge doesn't move it). True if it moved.
    pub fn follow(&mut self, eye: DVec3) -> bool {
        let away = eye - self.offset;
        let cell = ORIGIN_CELL as f64;
        if away.x.abs() <= cell && away.z.abs() <= cell {
            return false;
        }
        let snap = |v: f64| (v / cell).round() * cell;
        self.offset = DVec3::new(snap(eye.x), 0.0, snap(eye.z));
        self.generation = self.generation.wrapping_add(1);
        true
    }

    pub fn point(&self, p: DVec3) -> Vec3 {
        vec3(p - self.offset)
    }

    /// `m` (local to world) as local to origin-relative world: the translation by −offset before it.
    pub fn matrix(&self, m: DMat4) -> Mat4 {
        let mut out = m;
        for c in &mut out.cols {
            c.x -= self.offset.x * c.w;
            c.z -= self.offset.z * c.w;
        }
        mat4(out)
    }

    /// The offset in f32 (exact, see `offset`).
    pub fn offset_f32(&self) -> Vec3 {
        vec3(self.offset)
    }

    /// `view_proj`, which takes origin-relative positions, as one taking world positions: for
    /// culling world-space bounds against a view built for the GPU.
    pub fn world_view_proj(&self, view_proj: Mat4) -> Mat4 {
        view_proj * Mat4::from_translation(-self.offset_f32())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_the_camera_a_cell_at_a_time() {
        let mut origin = RenderOrigin::default();
        assert!(!origin.follow(DVec3::new(500.0, 900.0, -500.0)));
        assert!(origin.follow(DVec3::new(10_300.0, 2.0, -40.0)));
        assert_eq!(origin.offset, DVec3::new(10_240.0, 0.0, 0.0));
        // Past the cell's edge but within a cell of the origin: stays.
        assert!(!origin.follow(DVec3::new(10_600.0, 2.0, 0.0)));
        assert_eq!(origin.generation, 1);
    }

    #[test]
    fn matrix_matches_point() {
        let origin = RenderOrigin { offset: DVec3::new(1024.0, 0.0, -2048.0), generation: 1 };
        let m = DMat4::from_translation(DVec3::new(1030.0, 5.0, -2050.0)) * DMat4::from_rotation_y(0.7);
        let local = Vec3::new(1.0, 2.0, 3.0);
        let a = origin.matrix(m).transform_point3(local);
        let b = origin.point(m.transform_point3(dvec3(local)));
        assert!((a - b).mag() < 1e-5);
    }

    #[test]
    fn keeps_millimetres_far_from_the_world_origin() {
        let mut origin = RenderOrigin::default();
        let eye = DVec3::new(100_000.0, 2.0, -100_000.0);
        origin.follow(eye);
        let step = DVec3::new(0.0003, 0.0, 0.0);
        // 0.3 mm survives; f32 world positions here are 8 mm apart.
        assert!((origin.point(eye + step) - origin.point(eye) - vec3(step)).mag() < 1e-4);
    }
}
