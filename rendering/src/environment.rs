//! Time of day and weather. `TimeOfDay` turns the first `SkyLight` into the sun at its hour, and
//! into a dim moon opposite it at night; `Weather` blends the clouds, fog, wetness and rain toward
//! a preset. Both apply at render time: passes read `sky_lights`, `clouds`, `fog` and `wetness`
//! instead of the entities, so every host (editor, player, capture) gets them without wiring.

use engine_core::{entity::Entity, world::World};
use ultraviolet::Vec3;

use crate::{clouds::Clouds, fog::HeightFog, light::SkyLight};

/// The sun's place in the sky from a clock, a latitude and a date. The first one applies, to the
/// first `SkyLight`, whose colour and intensity it keeps by day.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimeOfDay {
    /// Hours since midnight (0..24), advanced by `tick`.
    pub hour: f32,
    /// Real minutes a whole day takes; 0 stops the clock.
    pub day_length: f32,
    /// Degrees north of the equator.
    pub latitude: f32,
    /// Day of the year (0 = 1 January): how high the sun climbs.
    pub day_of_year: f32,
    /// Degrees from world −Z to north, turning toward +X.
    pub north: f32,
    /// Moonlight's illuminance as a share of the sun's.
    pub moon: f32,
}

impl Default for TimeOfDay {
    fn default() -> Self {
        Self { hour: 10.0, day_length: 0.0, latitude: 40.0, day_of_year: 172.0, north: 0.0, moon: 0.002 }
    }
}

impl Entity for TimeOfDay {
    fn tick(&mut self, delta: f32) {
        if self.day_length > 0.0 {
            self.hour = (self.hour + delta * 24.0 / (self.day_length * 60.0)).rem_euclid(24.0);
        }
    }
}

/// Sun heights (sine of its elevation) between which the sun's light fades out after sunset, and
/// the moon's then fades in: both are dark at the swap.
const DUSK: [f32; 2] = [-0.05, -0.1];
const NIGHT: f32 = -0.2;
/// Star radiance per unit of moonlight illuminance.
const STARS: f32 = 1.0;
/// Stops auto exposure may brighten past what the authored sun at noon needs, so night stays dark
/// (and day interiors still adapt).
const ADAPTATION_STOPS: f32 = 5.0;

impl TimeOfDay {
    /// Unit vector toward the sun (world).
    pub fn sun_direction(&self) -> Vec3 {
        let declination = (-23.44f32).to_radians() * (std::f32::consts::TAU * (self.day_of_year + 10.0) / 365.0).cos();
        let hour_angle = ((self.hour - 12.0) * 15.0).to_radians();
        let latitude = self.latitude.to_radians();
        let (sd, cd) = declination.sin_cos();
        let (sl, cl) = latitude.sin_cos();
        let east = -cd * hour_angle.sin();
        let up = sd * sl + cd * cl * hour_angle.cos();
        let north = sd * cl - cd * sl * hour_angle.cos();
        let (sn, cn) = self.north.to_radians().sin_cos();
        (Vec3::new(cn, 0.0, sn) * east + Vec3::unit_y() * up + Vec3::new(sn, 0.0, -cn) * north).normalized()
    }

    /// `sun` lit from where the sun stands at this hour, or, at night, the moon opposite it.
    pub fn light(&self, sun: SkyLight) -> SkyLight {
        let to_sun = self.sun_direction();
        if to_sun.y > DUSK[1] {
            let intensity = sun.intensity * smoothstep(DUSK[1], DUSK[0], to_sun.y);
            return SkyLight { direction: -to_sun, intensity, ..sun };
        }
        let intensity = sun.intensity * self.moon * smoothstep(DUSK[1], NIGHT, to_sun.y);
        SkyLight { direction: to_sun, intensity, ..sun }
    }

    /// Radiance (nits) of the brightest stars under `sun` (the authored light): none by day.
    pub fn stars(&self, sun: &SkyLight) -> f32 {
        sun.intensity * self.moon * STARS * smoothstep(DUSK[0], NIGHT, self.sun_direction().y)
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A weather preset: what `Weather` blends toward.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeatherKind {
    Clear,
    #[default]
    Cloudy,
    Overcast,
    Rain,
    Storm,
}

impl WeatherKind {
    pub const ALL: [Self; 5] = [Self::Clear, Self::Cloudy, Self::Overcast, Self::Rain, Self::Storm];

    pub fn label(self) -> &'static str {
        match self {
            Self::Clear => "clear",
            Self::Cloudy => "cloudy",
            Self::Overcast => "overcast",
            Self::Rain => "rain",
            Self::Storm => "storm",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.label().eq_ignore_ascii_case(name))
    }

    pub fn target(self) -> WeatherState {
        let (coverage, fog, rain, wetness, wind) = match self {
            Self::Clear => (0.2, 0.0, 0.0, 0.0, 0.5),
            Self::Cloudy => (0.45, 0.0, 0.0, 0.0, 1.0),
            Self::Overcast => (0.8, 0.00015, 0.0, 0.0, 1.5),
            Self::Rain => (0.9, 0.0004, 0.6, 0.8, 2.0),
            Self::Storm => (1.0, 0.0008, 1.0, 1.0, 3.0),
        };
        WeatherState { coverage, fog, rain, wetness, wind }
    }
}

/// What the weather does right now.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WeatherState {
    /// Cloud coverage (replaces `Clouds::coverage`).
    pub coverage: f32,
    /// Fog density per metre, at least (raises the scene's `HeightFog`, or makes one).
    pub fog: f32,
    /// 0..1: scales the spawn rate of camera-following particle emitters (the rain).
    pub rain: f32,
    /// 0..1: how wet every surface is, at least, with ripples on upward ones while it rains.
    pub wetness: f32,
    /// Scales `Clouds::wind`.
    pub wind: f32,
}

impl WeatherState {
    fn lerp(self, to: Self, t: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * t;
        Self {
            coverage: mix(self.coverage, to.coverage),
            fog: mix(self.fog, to.fog),
            rain: mix(self.rain, to.rain),
            wetness: mix(self.wetness, to.wetness),
            wind: mix(self.wind, to.wind),
        }
    }
}

/// The scene's weather: `current` moves toward `kind`'s preset, most of the way in `transition`
/// seconds. The first one applies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weather {
    pub kind: WeatherKind,
    pub transition: f32,
    pub current: WeatherState,
}

impl Weather {
    /// Already at `kind`'s preset.
    pub fn new(kind: WeatherKind) -> Self {
        Self { kind, transition: 30.0, current: kind.target() }
    }
}

impl Default for Weather {
    fn default() -> Self {
        Self::new(WeatherKind::default())
    }
}

impl Entity for Weather {
    fn tick(&mut self, delta: f32) {
        // 95 % of the way in `transition`.
        let t = if self.transition > 0.0 { 1.0 - (-3.0 * delta / self.transition).exp() } else { 1.0 };
        self.current = self.current.lerp(self.kind.target(), t);
    }
}

fn weather(world: &World) -> Option<WeatherState> {
    world.get_entities::<Weather>().first().map(|w| w.current)
}

/// The sky lights as they shine now: the first one placed by the `TimeOfDay`, if any.
pub fn sky_lights(world: &World) -> Vec<SkyLight> {
    let mut lights: Vec<SkyLight> = world.get_entities::<SkyLight>().into_iter().copied().collect();
    if let (Some(first), Some(time)) = (lights.first_mut(), world.get_entities::<TimeOfDay>().first()) {
        *first = time.light(*first);
    }
    lights
}

/// Radiance (nits) of the brightest stars: only at night under a `TimeOfDay`.
pub fn stars(world: &World) -> f32 {
    match (world.get_entities::<SkyLight>().first(), world.get_entities::<TimeOfDay>().first()) {
        (Some(sun), Some(time)) => time.stars(sun),
        _ => 0.0,
    }
}

/// The most auto exposure may adapt to under a `TimeOfDay`: mid-grey ground under the authored
/// sun overhead (illuminance × 0.18 / π) brought to mid-grey, then `ADAPTATION_STOPS` brighter.
pub fn max_exposure(world: &World) -> Option<f32> {
    world.get_entities::<TimeOfDay>().first()?;
    let sun = world.get_entities::<SkyLight>().first()?.intensity.max(1e-6);
    Some(std::f32::consts::PI / sun * ADAPTATION_STOPS.exp2())
}

/// The clouds as the weather makes them; a `Weather` brings clouds to a scene without any.
pub fn clouds(world: &World) -> Option<Clouds> {
    let clouds = world.get_entities::<Clouds>().first().copied().copied();
    let Some(w) = weather(world) else { return clouds };
    let base = clouds.unwrap_or_default();
    Some(Clouds { coverage: w.coverage, wind: base.wind.map(|v| v * w.wind) })
}

/// The height fog as the weather thickens it.
pub fn fog(world: &World) -> Option<HeightFog> {
    let fog = world.get_entities::<HeightFog>().first().copied().copied();
    match weather(world).filter(|w| w.fog > 0.0) {
        Some(w) => {
            let base = fog.unwrap_or(HeightFog { density: 0.0, height_falloff: 0.002, height: 0.0, color: Vec3::zero() });
            Some(HeightFog { density: base.density.max(w.fog), ..base })
        }
        None => fog,
    }
}

/// The weather's wetness and rain (0..1 each), 0 without a `Weather`.
pub fn wetness(world: &World) -> [f32; 2] {
    weather(world).map_or([0.0; 2], |w| [w.wetness, w.rain])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sun() -> SkyLight {
        SkyLight { direction: -Vec3::unit_y(), color: Vec3::one(), intensity: 100.0 }
    }

    #[test]
    fn the_sun_rises_in_the_east_peaks_south_at_noon_and_sets_in_the_west() {
        let at = |hour| TimeOfDay { hour, day_of_year: 79.0, ..Default::default() }.sun_direction();
        let (morning, noon, evening) = (at(9.0), at(12.0), at(15.0));
        assert!(morning.x > 0.5 && morning.y > 0.0, "{morning:?}");
        assert!(noon.x.abs() < 1e-3 && noon.z > 0.0 && (noon.y - 50f32.to_radians().sin()).abs() < 0.02, "south of -Z north: {noon:?}");
        assert!(evening.x < -0.5, "{evening:?}");
        assert!(at(0.0).y < -0.5);
        let turned = TimeOfDay { hour: 12.0, day_of_year: 79.0, north: 90.0, ..Default::default() }.sun_direction();
        assert!(turned.x < -0.5, "north toward +X puts the noon sun at -X: {turned:?}");
    }

    #[test]
    fn night_swaps_the_sun_for_a_dim_moon_through_darkness() {
        let time = |hour| TimeOfDay { hour, ..Default::default() };
        let day = time(12.0).light(sun());
        assert_eq!(day.intensity, 100.0);
        assert!((day.direction + time(12.0).sun_direction()).mag() < 1e-5);
        let night = time(0.0).light(sun());
        assert!((night.intensity - 100.0 * 0.002).abs() < 1e-4 && night.direction.y < 0.0, "{night:?}");
        let mut last = f32::MAX;
        for step in 0..200 {
            let t = time(19.0 + step as f32 * 0.01);
            if (DUSK[1]..DUSK[0]).contains(&t.sun_direction().y) {
                let i = t.light(sun()).intensity;
                assert!(i <= last + 1e-4, "the sun only fades at dusk");
                last = i;
            }
        }
        assert_eq!(time(12.0).stars(&sun()), 0.0);
        assert!(time(0.0).stars(&sun()) > 0.0);
    }

    #[test]
    fn the_clock_wraps_and_weather_blends_toward_its_preset() {
        let mut t = TimeOfDay { hour: 23.5, day_length: 1.0, ..Default::default() };
        t.tick(5.0);
        assert!((t.hour - 1.5).abs() < 1e-4, "{}", t.hour);
        let mut w = Weather::new(WeatherKind::Clear);
        w.kind = WeatherKind::Storm;
        w.tick(w.transition);
        assert!((w.current.rain - 0.95).abs() < 0.01 && w.current.coverage > 0.9, "{:?}", w.current);
        assert_eq!(WeatherKind::from_name("Rain"), Some(WeatherKind::Rain));
    }

    #[test]
    fn weather_overrides_coverage_and_raises_fog() {
        let mut world = World::default();
        world.add_entity(Clouds { coverage: 0.3, wind: [2.0, 0.0] });
        world.add_entity(HeightFog { density: 0.01, height_falloff: 0.1, height: 0.0, color: Vec3::one() });
        assert_eq!(clouds(&world).map(|c| c.coverage), Some(0.3));
        world.add_entity(Weather::new(WeatherKind::Storm));
        assert_eq!(clouds(&world), Some(Clouds { coverage: 1.0, wind: [6.0, 0.0] }));
        assert_eq!(fog(&world).map(|f| f.density), Some(0.01), "authored fog denser than the storm's stays");
        assert_eq!(wetness(&world), [1.0, 1.0]);
    }
}
