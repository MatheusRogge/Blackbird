use engine_core::entity::Entity;
use ultraviolet::DVec2;

/// The scene's volumetric cloud layer (`pass::clouds`), 1.5 to 5 km above the ground, lit by the
/// first `SkyLight` and shadowing it. The first one in the world applies; with none there are no
/// clouds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clouds {
    /// Share of the sky the clouds may cover (0 … 1).
    pub coverage: f32,
    /// Metres per second the clouds drift along world x and z.
    pub wind: [f32; 2],
}

impl Default for Clouds {
    fn default() -> Self {
        Self { coverage: 0.45, wind: [10.0, 4.0] }
    }
}

impl Entity for Clouds {}

/// A local storm: within `radius` of `center` the clouds cover at least `coverage` of the sky and
/// grow dark and tall with `precipitation`, fading out over the outer half along the weather's own
/// coverage. Only the first
/// `pass::clouds::MAX_VOLUMES` apply; game code moves them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CloudVolume {
    /// World x and z (m).
    pub center: DVec2,
    pub radius: f32,
    /// 0 … 1.
    pub coverage: f32,
    /// 0 … 1.
    pub precipitation: f32,
}

impl Entity for CloudVolume {}
