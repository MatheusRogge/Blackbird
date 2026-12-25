//! The scene's weather: one `Weather` entity holds the clock that moves the sun (and the moon and
//! stars at night), the clouds, wind, fog, rain and wetness, blending them toward its `target`. It
//! applies at render time: passes read `sky_lights`, `clouds`, `fog`, `wetness` and `rain` instead
//! of the entity, so every host (editor, player, capture) gets it without wiring.

use engine_core::{entity::Entity, world::World};
use ultraviolet::{Mat4, Vec3};

use crate::{
    clouds::Clouds,
    fog::HeightFog,
    light::SkyLight,
    particles::{EmitterShape, ParticleCollision, ParticleEmitter, ParticleRender},
};

/// The sun's place in the sky from a clock, a latitude and a date. It aims the first `SkyLight`
/// and sets its colour (white above the air, which reddens it at the ground; the moon's cooler),
/// keeping its intensity by day.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimeOfDay {
    /// Hours since midnight (0..24), advanced by `advance`.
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

impl TimeOfDay {
    /// Runs the clock `delta` seconds.
    pub fn advance(&mut self, delta: f32) {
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
/// Moonlight's colour, at luminance 1: cooler than the sun's, as night vision sees it.
const MOON_COLOR: Vec3 = Vec3::new(0.855, 1.015, 1.282);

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
            return SkyLight { direction: -to_sun, intensity, color: Vec3::one() };
        }
        let intensity = sun.intensity * self.moon * smoothstep(DUSK[1], NIGHT, to_sun.y);
        SkyLight { direction: to_sun, intensity, color: MOON_COLOR }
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

/// A preset the weather's `target` can be set to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeatherKind {
    Clear,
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
        let (coverage, humidity, rain, wind) = match self {
            Self::Clear => (0.2, 0.3, 0.0, 5.0),
            Self::Cloudy => (0.45, 0.5, 0.0, 10.0),
            Self::Overcast => (0.8, 0.75, 0.0, 15.0),
            Self::Rain => (0.9, 0.9, 0.6, 20.0),
            Self::Storm => (1.0, 0.95, 1.0, 30.0),
        };
        WeatherState { coverage, humidity, rain, wind }
    }

    /// The preset `state` is exactly, if any.
    pub fn matching(state: WeatherState) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.target() == state)
    }
}

/// The weather's conditions, the ones that blend.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WeatherState {
    /// Share of the sky the clouds cover (0..1); 0: no clouds.
    pub coverage: f32,
    /// 0..1: the air's moisture at the warmest hour; with the clock, rain and wind it makes the fog
    /// (`Weather::fog_density`).
    pub humidity: f32,
    /// 0..1: how hard it rains (`rain`).
    pub rain: f32,
    /// m/s, toward `Weather::wind_direction`: carries the clouds and slants the rain.
    pub wind: f32,
}

impl WeatherState {
    fn lerp(self, to: Self, t: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * t;
        Self {
            coverage: mix(self.coverage, to.coverage),
            humidity: mix(self.humidity, to.humidity),
            rain: mix(self.rain, to.rain),
            wind: mix(self.wind, to.wind),
        }
    }
}

/// The scene's weather and time of day. `current` moves toward `target` (a preset's or the
/// author's own values), most of the way in `transition` seconds. The first one applies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weather {
    /// The clock that moves the first `SkyLight`; `None` leaves it as authored.
    pub time: Option<TimeOfDay>,
    pub target: WeatherState,
    pub current: WeatherState,
    pub transition: f32,
    /// Degrees from world +X toward +Z the wind blows toward.
    pub wind_direction: f32,
    /// How fast the fog thins with height, per metre (0 = uniform).
    pub fog_falloff: f32,
    /// Height (m) where the fog has its density.
    pub fog_height: f32,
    /// Radiance (nits) the fog scatters toward the camera on top of what the lights give it.
    pub fog_color: Vec3,
    /// 0..1: how wet every surface is, at least, with ripples on upward ones while it rains. It
    /// soaks up in the rain and dries in sun, wind and dry air (`tick`).
    pub wetness: f32,
    /// Seconds the weather has run, the rain's simulation clock.
    pub clock: f64,
}

impl Weather {
    /// Already at `kind`'s preset, soaked if it rains.
    pub fn new(kind: WeatherKind) -> Self {
        let target = kind.target();
        Self {
            time: Some(TimeOfDay::default()),
            target,
            current: target,
            transition: 30.0,
            wind_direction: 22.0,
            fog_falloff: 0.002,
            fog_height: 0.0,
            fog_color: Vec3::zero(),
            wetness: if target.rain > 0.0 { 1.0 } else { 0.0 },
            clock: 0.0,
        }
    }

    /// The share of the surfaces' wetness that dries each second now: faster in sun, wind and dry
    /// air, slowly on a still, humid night.
    fn drying(&self) -> f32 {
        let sun = self.time.map_or(0.3, |t| t.sun_direction().y.max(0.0));
        DRYING * (0.2 + sun + self.current.wind.max(0.0) / 10.0) * (1.0 - 0.8 * self.current.humidity)
    }

    /// Fog extinction per metre at `fog_height` the conditions make now: a haze in humid air, mist
    /// in the rain, and fog where the air saturates, which it nears as it cools toward dawn and
    /// which wind breaks up.
    pub fn fog_density(&self) -> f32 {
        let WeatherState { humidity, rain, wind, .. } = self.current;
        // 1 at dawn, the coolest hour, 0 mid-afternoon; between without a clock.
        let cool = self.time.map_or(0.5, |t| 0.5 + 0.5 * (std::f32::consts::TAU * (t.hour - 5.0) / 24.0).cos());
        let relative = humidity + DEW_SWING * cool + RAIN_MOISTURE * rain;
        let saturated = smoothstep(SATURATION, 1.0, relative) * (-wind.max(0.0) / CALM_WIND).exp();
        HAZE * humidity + RAIN_MIST * rain + SATURATED_FOG * saturated
    }

    /// The hue the fog's haze gives sunlight travelling along `direction` (unit): its transmittance
    /// through the fog up to the cloud base, at luminance 1, since the passes dim the light by the
    /// fog themselves. Haze takes more blue than red, so a hazy sun is warmer, the more so the
    /// lower it stands.
    fn haze(&self, direction: Vec3) -> Vec3 {
        let (density, falloff) = (self.fog_density(), self.fog_falloff);
        let column = if falloff > 1e-6 {
            density * (falloff * self.fog_height).min(20.0).exp() * (1.0 - (-falloff * HAZE_TOP).exp()) / falloff
        } else {
            density * HAZE_TOP
        };
        // Past this the light is gone anyway; deeper would only push the hue to pure red.
        let depth = (column / (-direction.y).max(0.05)).min(MAX_HAZE_DEPTH);
        let t = Vec3::new((-depth * HAZE_SPECTRUM.x).exp(), (-depth * HAZE_SPECTRUM.y).exp(), (-depth * HAZE_SPECTRUM.z).exp());
        t / t.dot(LUMINANCE)
    }

    /// The wind as m/s along world x and z.
    fn wind(&self) -> [f32; 2] {
        let (s, c) = self.wind_direction.to_radians().sin_cos();
        [c * self.current.wind, s * self.current.wind]
    }
}

impl Default for Weather {
    fn default() -> Self {
        Self::new(WeatherKind::Cloudy)
    }
}

impl Entity for Weather {
    fn tick(&mut self, delta: f32) {
        // 95 % of the way in `transition`.
        let t = if self.transition > 0.0 { 1.0 - (-3.0 * delta / self.transition).exp() } else { 1.0 };
        self.current = self.current.lerp(self.target, t);
        // Wetness decays exactly over the step, so a long one can't overshoot.
        self.wetness = (self.wetness * (-self.drying() * delta).exp() + SOAKING * self.current.rain * delta).clamp(0.0, 1.0);
        if let Some(time) = &mut self.time {
            time.advance(delta);
        }
        self.clock += f64::from(delta);
    }
}

/// Wetness full rain adds per second: soaked in about a minute. Real seconds, like `transition`,
/// not the clock's hours.
const SOAKING: f32 = 1.0 / 60.0;
/// Share of the wetness that dries per second, before sun, wind and humidity.
const DRYING: f32 = 1.0 / 300.0;
/// Fog per metre in fully humid air that isn't saturated.
const HAZE: f32 = 0.0002;
/// Fog per metre the mist of full rain adds.
const RAIN_MIST: f32 = 0.0005;
/// Fog per metre of saturated, still air: about 100 m of visibility.
const SATURATED_FOG: f32 = 0.03;
/// Relative humidity the air gains cooling from mid-afternoon to dawn.
const DEW_SWING: f32 = 0.15;
/// Relative humidity full rain adds.
const RAIN_MOISTURE: f32 = 0.1;
/// Relative humidity where fog starts to form, full at 1.
const SATURATION: f32 = 0.9;
/// Wind (m/s) that thins saturated fog to 1/e.
const CALM_WIND: f32 = 4.0;
/// Height (m) of the cloud base, where the fog's haze ends.
const HAZE_TOP: f32 = 1500.0;
/// Haze extinction in r, g, b relative to green (Ångström exponent about 0.6: fog droplets are
/// nearly grey, finer haze less so).
const HAZE_SPECTRUM: Vec3 = Vec3::new(0.93, 1.0, 1.11);
const MAX_HAZE_DEPTH: f32 = 6.0;
const LUMINANCE: Vec3 = Vec3::new(0.2126, 0.7152, 0.0722);

fn weather(world: &World) -> Option<&Weather> {
    world.get_entities::<Weather>().first().copied()
}

fn time(world: &World) -> Option<&TimeOfDay> {
    weather(world)?.time.as_ref()
}

/// The sky lights as they shine now: the first one placed and coloured by the weather's clock, if
/// any, and tinted by its haze.
pub fn sky_lights(world: &World) -> Vec<SkyLight> {
    let mut lights: Vec<SkyLight> = world.get_entities::<SkyLight>().into_iter().copied().collect();
    if let (Some(first), Some(w)) = (lights.first_mut(), weather(world)) {
        if let Some(time) = &w.time {
            *first = time.light(*first);
        }
        first.color *= w.haze(first.direction);
    }
    lights
}

/// Radiance (nits) of the brightest stars: only at night under the weather's clock.
pub fn stars(world: &World) -> f32 {
    match (world.get_entities::<SkyLight>().first(), time(world)) {
        (Some(sun), Some(time)) => time.stars(sun),
        _ => 0.0,
    }
}

/// The most auto exposure may adapt to under the weather's clock: mid-grey ground under the
/// authored sun overhead (illuminance × 0.18 / π) brought to mid-grey, then `ADAPTATION_STOPS`
/// brighter.
pub fn max_exposure(world: &World) -> Option<f32> {
    time(world)?;
    let sun = world.get_entities::<SkyLight>().first()?.intensity.max(1e-6);
    Some(std::f32::consts::PI / sun * ADAPTATION_STOPS.exp2())
}

/// The clouds the weather makes, if it has any.
pub fn clouds(world: &World) -> Option<Clouds> {
    let w = weather(world).filter(|w| w.current.coverage > 0.0)?;
    Some(Clouds { coverage: w.current.coverage, wind: w.wind() })
}

/// The weather's height fog, if it has any.
pub fn fog(world: &World) -> Option<HeightFog> {
    let w = weather(world)?;
    let density = w.fog_density();
    (density > 0.0).then_some(())?;
    Some(HeightFog { density, height_falloff: w.fog_falloff, height: w.fog_height, color: w.fog_color })
}

/// The weather's wetness and rain (0..1 each), 0 without a `Weather`.
pub fn wetness(world: &World) -> [f32; 2] {
    weather(world).map_or([0.0; 2], |w| [w.wetness, w.current.rain])
}

/// Wind (m/s) at which plants sway as much as their material's `wind` says.
const SWAY_WIND: f32 = 10.0;
/// The most plants sway, in multiples of their material's `wind`.
const MAX_SWAY: f32 = 3.0;

/// What plants sway by: downwind in world x and z, as long as the wind's strength relative to
/// `SWAY_WIND`. Without a `Weather`, a steady breeze toward +X+Z at strength 1.
pub fn sway(world: &World) -> [f32; 2] {
    weather(world).map_or([0.8, 0.6], |w| {
        let (s, c) = w.wind_direction.to_radians().sin_cos();
        let strength = (w.current.wind / SWAY_WIND).min(MAX_SWAY);
        [c * strength, s * strength]
    })
}

/// Drops at full rain, alive at once.
const RAIN_DROPS: u32 = 40_000;
/// Metres the rain falls each second.
const RAIN_SPEED: f32 = 9.0;

/// The weather's rain: streaks falling in a box around the camera (`ParticleEmitter::follow_camera`,
/// raised to `eye_y`), slanted by the wind, dying on visible surfaces. `None` while neither it nor
/// its target rains; its spawn rate follows `current.rain`, so it thins and stops as that falls.
pub fn rain(world: &World, eye_y: f32) -> Option<ParticleEmitter> {
    let w = weather(world).filter(|w| w.current.rain.max(w.target.rain) > 0.0)?;
    let [x, z] = w.wind();
    // Drops lean with the wind, up to about 20°.
    let lean = 3.0 / w.current.wind.max(3.0);
    let lifetime = [1.4, 1.7];
    Some(ParticleEmitter {
        transform: Mat4::from_translation(Vec3::new(0.0, eye_y + 6.0, 0.0)),
        shape: EmitterShape::Box { half_extents: Vec3::new(15.0, 8.0, 15.0), shear: Default::default() },
        count: RAIN_DROPS,
        spawn_rate: w.current.rain.clamp(0.0, 1.0) * RAIN_DROPS as f32 / lifetime[1],
        lifetime,
        size: [0.0012, 0.0025],
        velocity: Vec3::new(x * lean, -RAIN_SPEED, z * lean),
        turbulence: 0.15,
        color: Vec3::new(0.75, 0.8, 0.9),
        opacity: 0.2,
        collision: ParticleCollision::Kill,
        render: ParticleRender::Streak,
        stretch: 0.035,
        follow_camera: true,
        time: w.clock,
        ..Default::default()
    })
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
        let day = time(12.0).light(SkyLight { color: Vec3::new(1.0, 0.2, 0.2), ..sun() });
        assert_eq!((day.intensity, day.color), (100.0, Vec3::one()), "the clock owns the colour");
        assert!((day.direction + time(12.0).sun_direction()).mag() < 1e-5);
        let night = time(0.0).light(sun());
        assert!((night.intensity - 100.0 * 0.002).abs() < 1e-4 && night.direction.y < 0.0, "{night:?}");
        assert!(night.color.z > night.color.x && (night.color.dot(LUMINANCE) - 1.0).abs() < 0.01, "a cool moon: {night:?}");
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
    fn the_clock_wraps_and_weather_blends_toward_its_target() {
        let mut t = TimeOfDay { hour: 23.5, day_length: 1.0, ..Default::default() };
        t.advance(5.0);
        assert!((t.hour - 1.5).abs() < 1e-4, "{}", t.hour);
        let mut w = Weather::new(WeatherKind::Clear);
        w.target = WeatherKind::Storm.target();
        w.tick(w.transition);
        assert!((w.current.rain - 0.95).abs() < 0.01 && w.current.coverage > 0.9, "{:?}", w.current);
        assert_eq!(WeatherKind::from_name("Rain"), Some(WeatherKind::Rain));
        assert_eq!(WeatherKind::matching(w.target), Some(WeatherKind::Storm));
        assert_eq!(WeatherKind::matching(w.current), None);
    }

    #[test]
    fn humid_still_air_fogs_at_dawn_and_clears_by_afternoon_or_in_wind() {
        let at = |hour, wind| {
            let state = WeatherState { humidity: 0.85, wind, ..Default::default() };
            Weather { time: Some(TimeOfDay { hour, ..Default::default() }), current: state, ..Weather::default() }.fog_density()
        };
        assert!(at(5.0, 0.0) > 0.02, "dense at dawn: {}", at(5.0, 0.0));
        assert!((at(17.0, 0.0) - HAZE * 0.85).abs() < 1e-6, "haze only by afternoon: {}", at(17.0, 0.0));
        assert!(at(5.0, 15.0) < 0.001, "wind breaks it up: {}", at(5.0, 15.0));
        let overcast = Weather { current: WeatherKind::Overcast.target(), ..Weather::default() };
        assert!(overcast.fog_density() < 0.0002, "presets keep their light haze: {}", overcast.fog_density());
    }

    #[test]
    fn surfaces_soak_in_the_rain_and_dry_faster_in_sun_and_wind() {
        let mut w = Weather { time: None, ..Weather::new(WeatherKind::Clear) };
        assert_eq!(w.wetness, 0.0);
        w.target = WeatherKind::Rain.target();
        w.current = w.target;
        for _ in 0..120 {
            w.tick(1.0);
        }
        assert_eq!(w.wetness, 1.0, "two minutes of rain soak everything");
        let dry_after = |state: WeatherState, hour: f32| {
            let mut w = Weather { time: Some(TimeOfDay { hour, ..Default::default() }), target: state, current: state, wetness: 1.0, ..Weather::default() };
            w.tick(300.0);
            w.wetness
        };
        let sunny = dry_after(WeatherKind::Clear.target(), 12.0);
        let night = dry_after(WeatherState { humidity: 0.9, ..Default::default() }, 0.0);
        assert!(sunny < 0.4 && night > 0.8, "sunny noon {sunny}, still humid night {night}");
    }

    #[test]
    fn haze_warms_the_sun_more_the_lower_it_stands_without_dimming_it() {
        let mut world = World::default();
        world.add_entity(SkyLight { direction: Vec3::new(0.0, -1.0, 1.0).normalized(), ..sun() });
        let calm = Weather { time: None, target: WeatherState::default(), current: WeatherState::default(), ..Weather::default() };
        let key = world.add_entity(calm);
        assert_eq!(sky_lights(&world)[0].color, Vec3::one(), "dry air, no tint");
        let tint = |world: &mut World, y: f32| {
            world.get_entities_mut::<SkyLight>()[0].direction = Vec3::new(0.0, y, 1.0).normalized();
            sky_lights(world)[0].color
        };
        world.get_entity_mut::<Weather>(key).unwrap().current = WeatherKind::Storm.target();
        let (high, low) = (tint(&mut world, -4.0), tint(&mut world, -0.1));
        for c in [high, low] {
            assert!((c.dot(LUMINANCE) - 1.0).abs() < 1e-4 && c.x > c.y && c.y > c.z, "{c:?}");
        }
        assert!(low.z / low.x < high.z / high.x, "lower is warmer: {high:?} {low:?}");
    }

    #[test]
    fn one_weather_makes_the_clouds_fog_wetness_and_rain() {
        let mut world = World::default();
        assert_eq!((clouds(&world), fog(&world), wetness(&world)), (None, None, [0.0; 2]));
        assert!(rain(&world, 0.0).is_none());
        let key = world.add_entity(Weather { wind_direction: 90.0, fog_color: Vec3::one(), ..Weather::new(WeatherKind::Storm) });
        let c = clouds(&world).unwrap();
        assert!(c.coverage == 1.0 && c.wind[0].abs() < 1e-4 && (c.wind[1] - 30.0).abs() < 1e-4, "{c:?}");
        let f = fog(&world).unwrap();
        assert!((0.0006..0.0008).contains(&f.density) && f.height_falloff == 0.002 && f.color == Vec3::one(), "the storm's wind leaves haze and mist: {f:?}");
        assert_eq!(wetness(&world), [1.0, 1.0]);
        let [x, z] = sway(&world);
        assert!(x.abs() < 1e-4 && (z - MAX_SWAY).abs() < 1e-4, "storm wind sways plants downwind, capped: {x} {z}");
        let drops = rain(&world, 100.0).unwrap();
        assert!(drops.follow_camera && drops.transform.cols[3].y == 106.0 && drops.velocity.z > 0.0 && drops.velocity.z <= 3.0, "{drops:?}");
        let w = world.get_entity_mut::<Weather>(key).unwrap();
        w.target = WeatherState::default();
        w.current = WeatherState { humidity: 0.5, ..Default::default() };
        assert!(clouds(&world).is_none() && rain(&world, 0.0).is_none(), "coverage and rain 0: none");
        assert_eq!(fog(&world).map(|f| f.density), Some(0.0001));
        world.get_entity_mut::<Weather>(key).unwrap().current.humidity = 0.0;
        assert_eq!(fog(&world), None);
    }
}
