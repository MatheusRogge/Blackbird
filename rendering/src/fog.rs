use engine_core::entity::Entity;
use ultraviolet::Vec3;

/// Exponential height fog over the whole scene (`composite`): its density falls off with height
/// above `height`, so it pools in streets and thins out toward the sky. The first one in the world
/// applies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeightFog {
    /// Extinction per meter at `height`.
    pub density: f32,
    /// How fast the density falls with height, per meter (0 = uniform).
    pub height_falloff: f32,
    /// Height (m) where the density is `density`.
    pub height: f32,
    /// Radiance (nits) the fog scatters toward the camera, before the haze around bright pixels.
    pub color: Vec3,
}

impl Entity for HeightFog {}
