//! Camera-relative rendering. Everything the GPU sees in world space is relative to a render
//! origin near the camera, so f32 keeps sub-millimetre precision there however far the camera is
//! from the world's origin. The origin moves horizontally only (height stays absolute, which the
//! fog and the sky read), snapped to `ORIGIN_CELL`, and only once the camera strays a cell from it,
//! so passes that cache world-space data rarely see it change.

use ultraviolet::{Mat4, Vec3};

/// The origin's grid (m). A power of two, so it is a whole number of every power-of-two texel or
/// page the passes snap to.
pub const ORIGIN_CELL: f32 = 512.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RenderOrigin {
    /// Subtracted from world positions before they reach the GPU; y is always 0.
    pub offset: Vec3,
    /// Counts the origin's moves, for passes that keep world-space data across frames.
    pub generation: u32,
}

impl RenderOrigin {
    /// Moves the origin to the cell under `eye` once `eye` is more than a cell from it (so back and
    /// forth across a cell's edge doesn't move it). True if it moved.
    pub fn follow(&mut self, eye: Vec3) -> bool {
        let away = eye - self.offset;
        if away.x.abs() <= ORIGIN_CELL && away.z.abs() <= ORIGIN_CELL {
            return false;
        }
        let snap = |v: f32| (v / ORIGIN_CELL).round() * ORIGIN_CELL;
        self.offset = Vec3::new(snap(eye.x), 0.0, snap(eye.z));
        self.generation = self.generation.wrapping_add(1);
        true
    }

    pub fn point(&self, p: Vec3) -> Vec3 {
        p - self.offset
    }

    /// `m` (local to world) as local to origin-relative world: the translation by −offset before it.
    pub fn matrix(&self, m: Mat4) -> Mat4 {
        let mut out = m;
        for c in &mut out.cols {
            c.x -= self.offset.x * c.w;
            c.z -= self.offset.z * c.w;
        }
        out
    }

    /// `view_proj`, which takes origin-relative positions, as one taking world positions: for
    /// culling world-space bounds against a view built for the GPU.
    pub fn world_view_proj(&self, view_proj: Mat4) -> Mat4 {
        view_proj * Mat4::from_translation(-self.offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_the_camera_a_cell_at_a_time() {
        let mut origin = RenderOrigin::default();
        assert!(!origin.follow(Vec3::new(500.0, 900.0, -500.0)));
        assert!(origin.follow(Vec3::new(10_300.0, 2.0, -40.0)));
        assert_eq!(origin.offset, Vec3::new(10_240.0, 0.0, 0.0));
        // Past the cell's edge but within a cell of the origin: stays.
        assert!(!origin.follow(Vec3::new(10_600.0, 2.0, 0.0)));
        assert_eq!(origin.generation, 1);
    }

    #[test]
    fn matrix_matches_point() {
        let origin = RenderOrigin { offset: Vec3::new(1024.0, 0.0, -2048.0), generation: 1 };
        let m = Mat4::from_translation(Vec3::new(1030.0, 5.0, -2050.0)) * Mat4::from_rotation_y(0.7);
        let local = Vec3::new(1.0, 2.0, 3.0);
        let a = origin.matrix(m).transform_point3(local);
        let b = origin.point(m.transform_point3(local));
        assert!((a - b).mag() < 1e-3);
    }
}
