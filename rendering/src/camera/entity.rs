use engine_core::entity::{Controllable, Entity};
use ultraviolet::{DVec3, Mat4, Vec3, projection};

use crate::origin::{dvec3, vec3};

#[derive(Clone)]
pub struct Camera {
    pub up: Vec3,
    /// World position, in f64 so it stays precise far from the world's origin.
    pub eye: DVec3,
    pub target: DVec3,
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
    /// Blur by distance from the focus, like a lens (`pass::dof`); `None` keeps everything sharp.
    pub depth_of_field: Option<DepthOfField>,
    /// Exposure time (s) of a physical camera, which sets how long moving things smear
    /// (`pass::motion_blur`); `None` uses the shutter angle setting.
    pub shutter_speed: Option<f32>,
    /// The world time (s) the last tick advanced, which motion vectors span; set by `tick`.
    pub frame_time: f32,
    /// The camera the renderer draws from (`camera::active`); with none marked, the first.
    pub active: bool,
}

/// `Camera::frame_time` until the first tick.
pub const DEFAULT_FRAME_TIME: f32 = 1.0 / 60.0;

/// 35 mm full frame: 24 mm tall. The sensor size turns the field of view into a focal length.
pub const FULL_FRAME_SENSOR_HEIGHT: f32 = 0.024;

/// A thin lens (the aperture's f-number, the sensor's height in m) and how it focuses: at
/// `focus_distance` (m) or, with `autofocus`, on the nearest surface at the screen's centre, with
/// `focus_range` (m) around it fully sharp. `near_blur` and `far_blur` scale the foreground's and
/// background's blur, capped at `max_blur` pixels of a 1080p-tall image (scaled with the output).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthOfField {
    pub f_stop: f32,
    pub focus_distance: f32,
    pub autofocus: bool,
    pub focus_range: f32,
    pub near_blur: f32,
    pub far_blur: f32,
    pub max_blur: f32,
    pub sensor_height: f32,
}

impl DepthOfField {
    pub fn new(f_stop: f32, focus_distance: f32) -> Self {
        Self {
            f_stop,
            focus_distance,
            autofocus: false,
            focus_range: 0.0,
            near_blur: 1.0,
            far_blur: 1.0,
            max_blur: 32.0,
            sensor_height: FULL_FRAME_SENSOR_HEIGHT,
        }
    }

    /// The lens's focal length (m) for a vertical field of view `fovy`, and its aperture × focal
    /// length in screen pixels for an image `height` pixels tall: the circle of confusion at depth
    /// z with focus S is that / (S − focal length) × (1 − S / z).
    pub fn lens(&self, fovy: f32, height: f32) -> (f32, f32) {
        let focal_length = self.sensor_height / (2.0 * (fovy * 0.5).tan());
        let aperture = focal_length / self.f_stop.max(0.1);
        (focal_length, aperture * focal_length / self.sensor_height * height)
    }
}

impl Camera {
    pub fn view_matrix(&self) -> Mat4 {
        self.view_matrix_at(DVec3::zero())
    }

    /// The view from world space relative to `origin` (`crate::origin::RenderOrigin::offset`).
    pub fn view_matrix_at(&self, origin: DVec3) -> Mat4 {
        let eye = vec3(self.eye - origin);
        Mat4::look_at(eye, eye + self.forward(), self.up)
    }

    pub fn aspect_or(&self, viewport_aspect: f32) -> f32 {
        self.aspect.unwrap_or(viewport_aspect)
    }

    pub fn view_proj_matrix(&self, viewport_aspect: f32) -> Mat4 {
        self.view_proj_matrix_at(DVec3::zero(), viewport_aspect)
    }

    pub fn view_proj_matrix_at(&self, origin: DVec3, viewport_aspect: f32) -> Mat4 {
        // Reversed-Z for better depth precision — near/far swapped,
        // clip depth maps to [1, 0] instead of [0, 1].
        let proj = projection::perspective_reversed_z_wgpu_dx_gl(
            self.fovy,
            self.aspect_or(viewport_aspect),
            self.near,
            self.far,
        );

        proj * self.view_matrix_at(origin)
    }
}

impl Entity for Camera {
    fn tick(&mut self, delta: f32) {
        self.frame_time = delta;
    }
}

impl Controllable for Camera {
    fn translate(&mut self, delta: Vec3) {
        self.eye += dvec3(delta);
        self.target += dvec3(delta);
    }

    fn forward(&self) -> Vec3 {
        vec3((self.target - self.eye).normalized())
    }

    fn right(&self) -> Vec3 {
        self.forward().cross(self.up).normalized()
    }
}
