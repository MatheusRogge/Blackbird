//! Earth's atmosphere (Hillaire 2020): Rayleigh and Mie scattering and ozone absorption over a
//! planet whose ground is at world y = 0. The sky pass (`pbr/shaders/sky.wgsl`) builds its lookup
//! tables from the same constants; this side tints sky lights by the air between them and the ground.
//!
//! A `SkyLight`'s `intensity` stays the lux it gives at the ground when overhead through clean
//! air: lower suns dim and redden through more air, more aerosols dim and redden it further (the
//! weather's `environment::aerosols`, the share of clean air's), and the sky is in proportion to it.

use ultraviolet::Vec3;

/// Mirror `pbr/shaders/sky.wgsl`. Lengths in km, coefficients per km.
const BOTTOM_RADIUS: f32 = 6360.0;
const TOP_RADIUS: f32 = 6460.0;
const RAYLEIGH_SCATTERING: Vec3 = Vec3::new(5.802e-3, 13.558e-3, 33.1e-3);
const RAYLEIGH_HEIGHT: f32 = 8.0;
const MIE_EXTINCTION: f32 = 4.40e-3;
const MIE_HEIGHT: f32 = 1.2;
/// Mirrors `AEROSOL_SPECTRUM` in `sky.wgsl`.
const AEROSOL_SPECTRUM: Vec3 = Vec3::new(0.86, 1.0, 1.24);
const OZONE_ABSORPTION: Vec3 = Vec3::new(0.650e-3, 1.881e-3, 0.085e-3);
const OZONE_CENTER: f32 = 25.0;
const OZONE_HALF_WIDTH: f32 = 15.0;

fn extinction(height: f32, aerosols: f32) -> Vec3 {
    let ozone = (1.0 - (height - OZONE_CENTER).abs() / OZONE_HALF_WIDTH).max(0.0);
    RAYLEIGH_SCATTERING * (-height / RAYLEIGH_HEIGHT).exp()
        + (Vec3::one() + AEROSOL_SPECTRUM * (aerosols - 1.0)) * MIE_EXTINCTION * (-height / MIE_HEIGHT).exp()
        + OZONE_ABSORPTION * ozone
}

/// Share of light from space that reaches the ground through the air toward a direction whose
/// cosine to the zenith is `cos_zenith`, with `aerosols` times clean air's; none from below the
/// horizon.
pub fn transmittance(cos_zenith: f32, aerosols: f32) -> Vec3 {
    if cos_zenith <= 0.0 {
        return Vec3::zero();
    }
    let r = BOTTOM_RADIUS;
    let length = -r * cos_zenith + (r * r * (cos_zenith * cos_zenith - 1.0) + TOP_RADIUS * TOP_RADIUS).sqrt();
    const STEPS: usize = 64;
    let dt = length / STEPS as f32;
    let depth = (0..STEPS).fold(Vec3::zero(), |depth, i| {
        let t = (i as f32 + 0.5) * dt;
        depth + extinction((r * r + t * t + 2.0 * r * cos_zenith * t).sqrt() - r, aerosols) * dt
    });
    Vec3::new((-depth.x).exp(), (-depth.y).exp(), (-depth.z).exp())
}

fn luminance(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

/// Illuminance above the atmosphere per lux of `intensity`: what gives that lux at the ground
/// with the light overhead through clean air.
pub fn space_illuminance_scale() -> f32 {
    1.0 / luminance(transmittance(1.0, 1.0))
}

/// A sky light's colour at the ground, for a light travelling along `direction` (unit) through
/// `aerosols` times clean air's.
pub fn ground_color(color: Vec3, direction: Vec3, aerosols: f32) -> Vec3 {
    color * transmittance(-direction.y, aerosols) * space_illuminance_scale()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_overhead_sun_keeps_its_lux_and_low_suns_redden() {
        let overhead = ground_color(Vec3::one(), -Vec3::unit_y(), 1.0);
        assert!((luminance(overhead) - 1.0).abs() < 1e-4, "{overhead:?}");
        assert!(overhead.x > overhead.y && overhead.y > overhead.z, "air takes more blue: {overhead:?}");

        let low = transmittance(0.05, 1.0);
        assert!(luminance(low) < 0.5 * luminance(transmittance(1.0, 1.0)), "{low:?}");
        assert!(low.z / low.x < overhead.z / overhead.x, "a low sun is redder: {low:?}");
        assert_eq!(transmittance(-0.1, 1.0), Vec3::zero());
    }

    #[test]
    fn aerosols_dim_and_redden_the_sun() {
        let (clean, hazy) = (transmittance(0.2, 1.0), transmittance(0.2, 4.0));
        assert!(luminance(hazy) < luminance(clean), "{clean:?} {hazy:?}");
        assert!(hazy.z / hazy.x < clean.z / clean.x, "redder: {clean:?} {hazy:?}");
    }
}
