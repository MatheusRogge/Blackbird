use engine_core::entity::Entity;
use ultraviolet::Vec3;

pub struct PointLight {
    pub position: Vec3,
    pub color: Vec3,
    pub intensity: f32,
    /// Range: where the light is cut off.
    pub radius: f32,
    /// Radius of the emitting sphere (0 = a point). Widens and softens highlights and shadows.
    pub source_radius: f32,
}

impl Entity for PointLight {}

pub struct SpotLight {
    pub position: Vec3,
    pub direction: Vec3,
    pub color: Vec3,
    pub intensity: f32,
    /// Range: where the light is cut off.
    pub radius: f32,
    /// Radius of the emitting sphere (0 = a point). Widens and softens highlights and shadows.
    pub source_radius: f32,
    pub inner_angle: f32,
    pub outer_angle: f32,
}

impl Entity for SpotLight {}

/// `right` / `up` are half-extent vectors. A one-sided light emits only toward `right × up`.
pub struct AreaLight {
    pub position: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub color: Vec3,
    pub intensity: f32,
    pub two_sided: bool,
}

impl Entity for AreaLight {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyLight {
    pub direction: Vec3, // direction light travels (toward ground), need not be normalised
    pub color: Vec3,
    pub intensity: f32,
}

impl Entity for SkyLight {}
