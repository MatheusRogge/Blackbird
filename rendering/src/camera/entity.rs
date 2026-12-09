use engine_core::entity::{Controllable, Entity};
use ultraviolet::{Mat4, Vec3, projection};

pub struct Camera {
    pub up: Vec3,
    pub eye: Vec3,
    pub target: Vec3,
    pub fovy: f32,
    /// Width / height. `None` follows the viewport.
    pub aspect: Option<f32>,
    pub near: f32,
    pub far: f32,
    /// Linear multiplier from physical radiance to display values. Light intensities are in
    /// glTF units (candela, lux, nits), so a bright daylight scene wants a small exposure. With
    /// `auto_exposure`, a compensation multiplied into the adapted exposure instead.
    pub exposure: f32,
    /// Adapt the exposure to the frame's brightness (`pass::exposure`).
    pub auto_exposure: bool,
}

impl Camera {
    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at(self.eye, self.target, self.up)
    }

    pub fn aspect_or(&self, viewport_aspect: f32) -> f32 {
        self.aspect.unwrap_or(viewport_aspect)
    }

    pub fn view_proj_matrix(&self, viewport_aspect: f32) -> Mat4 {
        // Reversed-Z for better depth precision — near/far swapped,
        // clip depth maps to [1, 0] instead of [0, 1].
        let proj = projection::perspective_reversed_z_wgpu_dx_gl(
            self.fovy,
            self.aspect_or(viewport_aspect),
            self.near,
            self.far,
        );

        proj * self.view_matrix()
    }
}

impl Entity for Camera {}

impl Controllable for Camera {
    fn translate(&mut self, delta: Vec3) {
        self.eye += delta;
        self.target += delta;
    }

    fn forward(&self) -> Vec3 {
        (self.target - self.eye).normalized()
    }

    fn right(&self) -> Vec3 {
        let f = (self.target - self.eye).normalized();
        f.cross(self.up).normalized()
    }
}
