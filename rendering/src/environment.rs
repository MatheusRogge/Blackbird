//! The scene's weather: one `Weather` entity holds the clock that moves the sun (and the moon and
//! stars at night), the clouds, wind, fog, rain and wetness, blending them toward its `target`. It
//! applies at render time: passes read `sky_lights`, `clouds`, `fog`, `wetness` and `rain` instead
//! of the entity, so every host (editor, player, capture) gets it without wiring.

use engine_core::{entity::Entity, world::World};
use ultraviolet::{Mat4, Vec3};

use crate::{
    clouds::{CloudVolume, Clouds},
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
    /// Stops auto exposure may brighten past what the authored sun at noon needs, so night stays
    /// dark (and day interiors still adapt). A moon of 0.002 is 9 stops below the sun, a real full one ~18.
    pub adaptation_stops: f32,
}

impl Default for TimeOfDay {
    fn default() -> Self {
        Self { hour: 10.0, day_length: 0.0, latitude: 40.0, day_of_year: 172.0, north: 0.0, moon: 0.002, adaptation_stops: 5.0 }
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

/// Sun heights (sine of its elevation) between which the sun's light (its twilight glow in the sky,
/// its direct light being gone below the horizon) fades out after sunset; the moon then fades in
/// by `MOONRISE`. Both are dark at the swap, which hides the sky's change of direction; airglow
/// carries the scene through it.
const DUSK: [f32; 2] = [-0.05, -0.1];
const MOONRISE: f32 = -0.12;
/// Sun height where the stars are fully out.
const NIGHT: f32 = -0.2;
/// The night sky's own glow (airglow and starlight) in nits per lux of moonlight, a floor under
/// the sky from sunset on: π × this lights the ground with ~10 % of the moonlight.
const AIRGLOW: f32 = 0.03;
/// Star radiance per unit of moonlight illuminance.
const STARS: f32 = 1.0;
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
        let intensity = sun.intensity * self.moon * smoothstep(DUSK[1], MOONRISE, to_sun.y);
        SkyLight { direction: to_sun, intensity, color: MOON_COLOR }
    }

    /// Radiance (nits) of the night sky's airglow under `sun` (the authored light): none by day,
    /// rising from sunset to full by the moon's swap.
    pub fn airglow(&self, sun: &SkyLight) -> f32 {
        sun.intensity * self.moon * AIRGLOW * smoothstep(0.0, DUSK[1], self.sun_direction().y)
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
    Snow,
}

impl WeatherKind {
    pub const ALL: [Self; 6] = [Self::Clear, Self::Cloudy, Self::Overcast, Self::Rain, Self::Storm, Self::Snow];

    pub fn label(self) -> &'static str {
        match self {
            Self::Clear => "clear",
            Self::Cloudy => "cloudy",
            Self::Overcast => "overcast",
            Self::Rain => "rain",
            Self::Storm => "storm",
            Self::Snow => "snow",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.label().eq_ignore_ascii_case(name))
    }

    pub fn target(self) -> WeatherState {
        let (coverage, humidity, rain, wind, gustiness, temperature) = match self {
            Self::Clear => (0.2, 0.3, 0.0, 5.0, 0.2, 22.0),
            Self::Cloudy => (0.45, 0.5, 0.0, 10.0, 0.3, 18.0),
            Self::Overcast => (0.8, 0.75, 0.0, 15.0, 0.25, 14.0),
            Self::Rain => (0.9, 0.9, 0.6, 20.0, 0.4, 12.0),
            Self::Storm => (1.0, 0.95, 1.0, 30.0, 0.8, 20.0),
            Self::Snow => (0.85, 0.85, 0.5, 8.0, 0.3, -4.0),
        };
        WeatherState { coverage, humidity, rain, wind, gustiness, temperature, turbidity: 1.0 }
    }

    /// The preset `state` is exactly, if any.
    pub fn matching(state: WeatherState) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.target() == state)
    }
}

/// The weather's conditions, the ones that blend.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeatherState {
    /// Share of the sky the clouds cover (0..1); 0: no clouds.
    pub coverage: f32,
    /// 0..1: relative humidity at `temperature`; it rises as the air cools (`Weather::relative_humidity`)
    /// and makes the fog (`Weather::fog_density`).
    pub humidity: f32,
    /// 0..1: how hard it rains, or snows when cold (`rain`, `Weather::snow`).
    pub rain: f32,
    /// m/s, toward `Weather::wind_direction`: carries the clouds and slants the rain.
    pub wind: f32,
    /// 0..1: how much the wind near the ground surges and lulls around `wind` (`Weather::gust`).
    pub gustiness: f32,
    /// °C, the day's mean air temperature, which the clock swings around (`Weather::temperature`).
    pub temperature: f32,
    /// Dust, smoke and pollution in the air, as a share of clean air's (1): milkier skies, a
    /// dimmer, redder sun (`Weather::aerosols`).
    pub turbidity: f32,
}

/// Calm: no clouds, rain or wind, dry, mild.
impl Default for WeatherState {
    fn default() -> Self {
        Self { coverage: 0.0, humidity: 0.0, rain: 0.0, wind: 0.0, gustiness: 0.0, temperature: 15.0, turbidity: 1.0 }
    }
}

impl WeatherState {
    fn lerp(self, to: Self, t: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * t;
        Self {
            coverage: mix(self.coverage, to.coverage),
            humidity: mix(self.humidity, to.humidity),
            rain: mix(self.rain, to.rain),
            wind: mix(self.wind, to.wind),
            gustiness: mix(self.gustiness, to.gustiness),
            temperature: mix(self.temperature, to.temperature),
            turbidity: mix(self.turbidity, to.turbidity),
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
    /// 0..1: how deep the snow lies on upward surfaces. It gathers while it snows and melts above
    /// 0 °C into wetness (`tick`).
    pub snow_cover: f32,
    /// Seconds the weather has run, the rain's simulation clock.
    pub clock: f64,
}

impl Weather {
    /// Already at `kind`'s preset, soaked if it rains, snowed over if it snows.
    pub fn new(kind: WeatherKind) -> Self {
        let target = kind.target();
        let mut w = Self {
            time: Some(TimeOfDay::default()),
            target,
            current: target,
            transition: 30.0,
            wind_direction: 22.0,
            fog_falloff: 0.002,
            fog_height: 0.0,
            fog_color: Vec3::zero(),
            wetness: 0.0,
            snow_cover: 0.0,
            clock: 0.0,
        };
        if target.rain > 0.0 {
            w.wetness = 1.0 - w.snow();
            w.snow_cover = w.snow();
        }
        w
    }

    /// The share of the surfaces' wetness that dries each second now: faster in sun, wind, warm and
    /// dry air, slowly on a still, humid or cold night.
    fn drying(&self) -> f32 {
        let sun = self.time.map_or(0.3, |t| t.sun_direction().y.max(0.0));
        let warmth = (0.25 + self.temperature() / 20.0).clamp(0.1, 2.0);
        let dryness = 1.0 - 0.8 * self.relative_humidity().min(1.0);
        DRYING * (0.2 + sun + self.current.wind.max(0.0) / 10.0) * warmth * dryness
    }

    /// °C now: the day's mean, swung by the clock up to `DIURNAL_SWING` warmer mid-afternoon and
    /// colder before dawn, less under cloud, which holds the warmth in and the sun out.
    pub fn temperature(&self) -> f32 {
        let swing = DIURNAL_SWING * (1.0 - 0.7 * self.current.coverage);
        let day = self.time.map_or(0.0, |t| (std::f32::consts::TAU * (t.hour - WARMEST_HOUR) / 24.0).cos());
        self.current.temperature + swing * day
    }

    /// Relative humidity now: `humidity` at the mean temperature, carried to the current one with
    /// the same moisture (Magnus), plus what the rain adds. Past 1 the air is saturated.
    pub fn relative_humidity(&self) -> f32 {
        let saturation = |t: f32| (17.62 * t / (243.12 + t)).exp();
        let c = self.current;
        c.humidity * saturation(c.temperature) / saturation(self.temperature()) + RAIN_MOISTURE * c.rain
    }

    /// The air's aerosols as a share of clean air's: `turbidity`, swollen up to threefold as the air
    /// nears saturation (they draw water) and halved by full rain (it washes them out).
    pub fn aerosols(&self) -> f32 {
        let swelling = 1.0 + 2.0 * smoothstep(0.6, 1.0, self.relative_humidity().min(1.0));
        self.current.turbidity.max(0.0) * swelling * (1.0 - 0.5 * self.current.rain.clamp(0.0, 1.0))
    }

    /// 0..1: how thundery the weather is: heavy, warm rain under full cover.
    pub fn storminess(&self) -> f32 {
        let c = self.current;
        smoothstep(0.6, 1.0, c.rain) * smoothstep(0.8, 1.0, c.coverage) * smoothstep(5.0, 15.0, self.temperature())
    }

    /// The lightning flashing now, if any: at full storminess one every `FLASH_INTERVAL` s on
    /// average, at times and places drawn from the weather's clock (so a replay flashes alike),
    /// each a few strokes over half a second somewhere 1 to 8 km from the camera.
    pub fn lightning(&self) -> Option<Flash> {
        let chance = self.storminess() * FLASH_SLOT / FLASH_INTERVAL;
        let slot = (self.clock / f64::from(FLASH_SLOT)).floor();
        let key = slot as i64 as u64;
        if chance <= 0.0 || unit_hash(key.wrapping_mul(3)) >= chance {
            return None;
        }
        let t = (self.clock - slot * f64::from(FLASH_SLOT)) as f32;
        let strokes = [(0.0, 1.0), (0.09, 0.5 + 0.5 * unit_hash(key ^ 0x51)), (0.22, 0.3 + 0.7 * unit_hash(key ^ 0xa7))];
        let brightness: f32 = strokes.iter().filter(|&&(at, _)| t >= at).map(|&(at, amplitude)| amplitude * (-(t - at) / STROKE_DECAY).exp()).sum();
        if brightness < FLASH_END {
            return None;
        }
        let angle = unit_hash(key.wrapping_mul(3) + 1) * std::f32::consts::TAU;
        let distance = 1000.0 + 7000.0 * unit_hash(key.wrapping_mul(3) + 2);
        Some(Flash { offset: [angle.cos() * distance, angle.sin() * distance], radius: FLASH_RADIUS, radiance: FLASH_RADIANCE * brightness })
    }

    /// 0..1: how heavy the frost is: on surfaces below freezing in air near saturation, as on clear
    /// still nights; gone as soon as the air warms.
    pub fn frost(&self) -> f32 {
        smoothstep(1.0, -3.0, self.temperature()) * smoothstep(0.8, 1.0, self.relative_humidity())
    }

    /// 0..1: how much of the precipitation falls as snow: all of it at 0 °C and below, sleet up to
    /// `SLEET` °C, rain above.
    pub fn snow(&self) -> f32 {
        smoothstep(SLEET, 0.0, self.temperature())
    }

    /// Fog extinction per metre at `fog_height` the conditions make now: a haze in humid air, mist
    /// in the rain, and fog where the air saturates, which it nears as it cools toward dawn (most
    /// under a clear sky) and which wind breaks up.
    pub fn fog_density(&self) -> f32 {
        let WeatherState { rain, wind, .. } = self.current;
        let relative = self.relative_humidity();
        let saturated = smoothstep(SATURATION, 1.0, relative) * (-wind.max(0.0) / CALM_WIND).exp();
        self.haze_density() + RAIN_MIST * rain + SATURATED_FOG * saturated
    }

    /// The share of `fog_density` that is haze: particles fine enough to take more blue than red.
    fn haze_density(&self) -> f32 {
        HAZE * self.relative_humidity().min(1.0)
    }

    /// The hue the haze gives sunlight travelling along `direction` (unit): its transmittance up to
    /// the cloud base from `fog_height`, at luminance 1, since the passes dim the light by the fog
    /// themselves. The whole sky takes this hue, so the layer below that height, however thick,
    /// stays out of it: it turned the sky over a valley's fog orange. A hazy
    /// sun is warmer, the more so the lower it stands. The droplets of fog and mist are grey: tinting
    /// by them too turned moonlit fog brown.
    fn haze(&self, direction: Vec3) -> Vec3 {
        let (density, falloff) = (self.haze_density(), self.fog_falloff);
        let column = if falloff > 1e-6 {
            density * (1.0 - (-falloff * HAZE_TOP).exp()) / falloff
        } else {
            density * HAZE_TOP
        };
        // Past this the light is gone anyway; deeper would only push the hue to pure red.
        let depth = (column / (-direction.y).max(0.05)).min(MAX_HAZE_DEPTH);
        let t = Vec3::new((-depth * HAZE_SPECTRUM.x).exp(), (-depth * HAZE_SPECTRUM.y).exp(), (-depth * HAZE_SPECTRUM.z).exp());
        t / t.dot(LUMINANCE)
    }

    /// The wind as m/s along world x and z, `gusts` folded in or the steady mean.
    fn wind(&self, gusts: bool) -> [f32; 2] {
        let speed = self.current.wind * if gusts { self.gust() } else { 1.0 };
        let (s, c) = self.wind_direction.to_radians().sin_cos();
        [c * speed, s * speed]
    }

    /// What the ground wind is now as a share of `wind`: lulls a little below it and surges up to
    /// 1 + 1.25 × `gustiness` above, in uneven gusts some seconds apart on the weather's clock.
    pub fn gust(&self) -> f32 {
        let t = self.clock;
        let wave = 0.5 * (t * 0.31).sin() + 0.3 * (t * 0.73 + 1.3).sin() + 0.2 * (t * 1.9 + 4.1).sin();
        let surge = ((wave as f32 + 1.0) * 0.5).powi(3);
        1.0 + self.current.gustiness.clamp(0.0, 1.0) * (1.5 * surge - 0.25)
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
        // Wetness decays exactly over the step, so a long one can't overshoot. Snow doesn't soak.
        let soaking = SOAKING * self.current.rain * (1.0 - self.snow());
        // Snow gathers while it snows and melts above freezing, the meltwater wetting the surfaces.
        let gathered = SNOW_GATHER * self.current.rain * self.snow() * delta;
        let melted = self.snow_cover * (1.0 - (-MELTING * self.temperature().max(0.0) * delta).exp());
        self.snow_cover = (self.snow_cover - melted + gathered).clamp(0.0, 1.0);
        self.wetness = (self.wetness * (-self.drying() * delta).exp() + soaking * delta + melted).clamp(0.0, 1.0);
        if let Some(time) = &mut self.time {
            time.advance(delta);
        }
        self.clock += f64::from(delta);
    }
}

/// Wetness full rain adds per second: soaked in about a minute. Real seconds, like `transition`,
/// not the clock's hours.
const SOAKING: f32 = 1.0 / 60.0;
/// Snow cover full snowfall adds per second: deep in about five minutes. Real seconds.
const SNOW_GATHER: f32 = 1.0 / 300.0;
/// Share of the snow cover that melts per second per °C above freezing.
const MELTING: f32 = 1.0 / 3000.0;
/// Share of the wetness that dries per second, before sun, wind and humidity.
const DRYING: f32 = 1.0 / 300.0;
/// Fog per metre in fully humid air that isn't saturated.
const HAZE: f32 = 0.0002;
/// Fog per metre the mist of full rain adds.
const RAIN_MIST: f32 = 0.0005;
/// Fog per metre of saturated, still air: about 100 m of visibility.
const SATURATED_FOG: f32 = 0.03;
/// °C the clock swings the temperature above and below the day's mean under a clear sky.
const DIURNAL_SWING: f32 = 6.0;
/// Hour of the day's warmest air (and, twelve hours off, its coldest).
const WARMEST_HOUR: f32 = 15.0;
/// °C up to which precipitation is partly snow.
const SLEET: f32 = 2.0;
/// Relative humidity full rain adds.
const RAIN_MOISTURE: f32 = 0.1;
/// Relative humidity where fog starts to form, full at 1.
const SATURATION: f32 = 0.9;
/// Wind (m/s) that thins saturated fog to 1/e.
const CALM_WIND: f32 = 4.0;
/// Height (m) of the cloud base, where the fog's haze ends.
const HAZE_TOP: f32 = 1500.0;
/// Haze extinction in r, g, b relative to green (Ångström exponent about 0.6).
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

/// Radiance (nits) of the night sky's airglow under the weather's clock (`TimeOfDay::airglow`).
pub fn airglow(world: &World) -> f32 {
    match (world.get_entities::<SkyLight>().first(), time(world)) {
        (Some(sun), Some(time)) => time.airglow(sun),
        _ => 0.0,
    }
}

/// The exposure that brings mid-grey ground under the authored sun overhead (illuminance × 0.18 / π)
/// to mid-grey; none without a sun.
pub fn noon_exposure(world: &World) -> Option<f32> {
    let sun = world.get_entities::<SkyLight>().first()?.intensity;
    (sun > 0.0).then(|| std::f32::consts::PI / sun)
}

/// The most auto exposure may adapt to under the weather's clock: `noon_exposure`, then its
/// `adaptation_stops` brighter.
pub fn max_exposure(world: &World) -> Option<f32> {
    Some(noon_exposure(world)? * time(world)?.adaptation_stops.exp2())
}

/// The light levels a scene with a clock spans, which its eyes (`pass::exposure`) are fitted to:
/// authored suns are often far dimmer than the real one, so absolute levels say nothing.
#[derive(Clone, Copy, Debug)]
pub struct LightRange {
    /// `noon_exposure`.
    pub noon: f32,
    /// Stops auto exposure may go past it (`TimeOfDay::adaptation_stops`).
    pub adaptation_stops: f32,
    /// Stops from the noon sun down to the full moon.
    pub moon_stops: f32,
}

pub fn light_range(world: &World) -> Option<LightRange> {
    let time = time(world)?;
    // A real full moon is ~18.6 stops down; a moon brighter than 4 is a stylised one, not daylight.
    let moon_stops = -time.moon.max(1e-6).log2();
    Some(LightRange { noon: noon_exposure(world)?, adaptation_stops: time.adaptation_stops, moon_stops: moon_stops.clamp(4.0, 19.0) })
}

/// Where auto exposure starts before it has measured a frame: `noon_exposure` for the sun or moon
/// as it shines now, up to `max_exposure`; none without a sun.
pub fn starting_exposure(world: &World) -> Option<f32> {
    let noon = noon_exposure(world)?;
    let Some(max) = max_exposure(world) else { return Some(noon) };
    Some((std::f32::consts::PI / sky_lights(world).first()?.intensity).min(max))
}

/// The weather's steady wind: m/s, and degrees from world +X toward +Z it blows toward.
pub fn mean_wind(world: &World) -> Option<(f32, f32)> {
    weather(world).map(|w| (w.current.wind, w.wind_direction))
}

/// The clouds the weather makes, if it has any.
pub fn clouds(world: &World) -> Option<Clouds> {
    let w = weather(world).filter(|w| w.current.coverage > 0.0)?;
    // Gusts are the ground's; the cloud layer drifts with the steady wind.
    Some(Clouds { coverage: w.current.coverage, wind: w.wind(false) })
}

/// The weather's height fog, if it has any.
pub fn fog(world: &World) -> Option<HeightFog> {
    let w = weather(world)?;
    let density = w.fog_density();
    (density > 0.0).then_some(())?;
    Some(HeightFog { density, height_falloff: w.fog_falloff, height: w.fog_height, color: w.fog_color })
}

/// The weather's wetness and liquid rain (0..1 each; snow makes no ripples) where the camera is,
/// local storms included (`storm_rain`); 0 without a `Weather`.
pub fn wetness(world: &World) -> [f32; 2] {
    let Some(w) = weather(world) else { return [0.0; 2] };
    let storm = storm_rain(world);
    // shortcut: under a storm surfaces are wet at once rather than soaking (`tick` can't see the
    // camera); track a per-storm wetness if walking into one needs to show it soak.
    let wetness = w.wetness.max(storm * (1.0 - w.snow()));
    [wetness, w.current.rain.max(storm) * (1.0 - w.snow())]
}

/// The weather's snow cover and frost (0..1 each), 0 without a `Weather`.
pub fn snow_cover(world: &World) -> [f32; 2] {
    weather(world).map_or([0.0; 2], |w| [w.snow_cover, w.frost()])
}

/// The most rain a local storm (`CloudVolume`) drops on the camera: its precipitation, full over
/// its inner part and fading toward its edge as the clouds' storms do; 0 outside every storm.
pub fn storm_rain(world: &World) -> f32 {
    let eye = crate::camera::active(world).map_or(ultraviolet::DVec3::zero(), |c| c.eye);
    world
        .get_entities::<CloudVolume>()
        .iter()
        .map(|v| {
            let d = (eye.x - v.center.x).hypot(eye.z - v.center.y) as f32;
            // clouds.wgsl's edge with the weather map's mean coverage.
            v.precipitation.clamp(0.0, 1.0) * smoothstep(0.0, 1.0, (1.0 - d / v.radius.max(1.0)) * 2.0 - 0.3)
        })
        .fold(0.0, f32::max)
}

/// Wind (m/s) at which plants sway as much as their material's `wind` says.
const SWAY_WIND: f32 = 10.0;
/// The most plants sway in the steady wind, in multiples of their material's `wind`; gusts add to it.
const MAX_SWAY: f32 = 2.0;

/// The weather's aerosols as a share of clean air's, what the sky and sunlight pass through
/// (`atmosphere`): `Weather::aerosols` in steps of `AEROSOL_STEP`, so the sky's tables are rebuilt
/// only when it moves a step; 1 without a `Weather`.
pub fn aerosols(world: &World) -> f32 {
    weather(world).map_or(1.0, |w| (w.aerosols() / AEROSOL_STEP).round() * AEROSOL_STEP)
}

const AEROSOL_STEP: f32 = 1.0 / 16.0;

/// A lightning flash lighting the clouds from inside (`pass::clouds`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flash {
    /// Metres along world x and z from the camera.
    pub offset: [f32; 2],
    /// Metres over which its light fades.
    pub radius: f32,
    /// Nits it adds to the clouds' light at its centre.
    pub radiance: f32,
}

/// The weather's lightning flashing now, if any (`Weather::lightning`).
pub fn lightning(world: &World) -> Option<Flash> {
    weather(world)?.lightning()
}

/// Seconds per chance of a flash.
const FLASH_SLOT: f32 = 1.0;
/// Mean seconds between flashes at full storminess.
const FLASH_INTERVAL: f32 = 8.0;
/// Seconds a stroke's light takes to fall to 1/e.
const STROKE_DECAY: f32 = 0.025;
const FLASH_RADIUS: f32 = 2500.0;
/// Nits a flash's first stroke adds to the clouds at its centre.
const FLASH_RADIANCE: f32 = 600.0;

/// Share of a first stroke's light below which a flash is over: under what shows on a dark night.
const FLASH_END: f32 = 5e-4;

/// `key` hashed to 0..1 (SplitMix64).
fn unit_hash(key: u64) -> f32 {
    let mut z = key.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
}

/// What plants sway by: downwind in world x and z, as long as the wind's strength relative to
/// `SWAY_WIND` (capped at `MAX_SWAY`) times its gusts. Without a `Weather`, a steady breeze toward
/// +X+Z at strength 1.
pub fn sway(world: &World) -> [f32; 2] {
    weather(world).map_or([0.8, 0.6], |w| {
        let (s, c) = w.wind_direction.to_radians().sin_cos();
        let strength = (w.current.wind / SWAY_WIND).min(MAX_SWAY) * w.gust();
        [c * strength, s * strength]
    })
}

/// Drops at full rain, alive at once.
const RAIN_DROPS: u32 = 40_000;
/// Diameters (m) of the smallest and largest drops, a few times a real one's.
const DROP_SIZE: [f32; 2] = [0.004, 0.008];
/// Over 1 because a streak spreads its drop's light along its whole length: a drop 5 m away still
/// covers only about a tenth of what is behind it.
const DROP_OPACITY: f32 = 10.0;
/// Metres the rain falls each second.
const RAIN_SPEED: f32 = 9.0;
/// Metres snowflakes fall each second.
const SNOW_SPEED: f32 = 1.2;
/// Metres a drop or flake falls through the box before it dies.
const FALL_HEIGHT: f32 = 15.0;

/// The weather's rain, or snow when cold (`Weather::snow`, sleet between): streaks, or slow
/// drifting flakes, falling in a box around the camera (`ParticleEmitter::follow_camera`, raised
/// to `eye_y`), slanted by the wind, dying on visible surfaces and under cover (`shadow`'s rain cover map). `None` while neither it nor its
/// target rains nor a local storm over the camera (`storm_rain`); its spawn rate follows the
/// heavier of `current.rain` and the storm's, so it thins and stops as that falls.
pub fn rain(world: &World, eye_y: f32) -> Option<ParticleEmitter> {
    let storm = storm_rain(world);
    let w = weather(world).filter(|w| w.current.rain.max(w.target.rain).max(storm) > 0.0)?;
    let falling = w.current.rain.max(storm);
    let [x, z] = w.wind(true);
    let snow = w.snow();
    let mix = |rain: f32, snow_value: f32| rain + (snow_value - rain) * snow;
    // Drops lean with the wind, up to about 20°; flakes go with it.
    let lean = mix(3.0 / x.hypot(z).max(3.0), 1.0);
    let fall = mix(RAIN_SPEED, SNOW_SPEED);
    let lifetime = [0.85 * FALL_HEIGHT / fall, FALL_HEIGHT / fall];
    // Spawned upwind by half their drift, so they pass the camera halfway through their life.
    let upwind = -0.5 * lifetime[1] * lean;
    Some(ParticleEmitter {
        transform: Mat4::from_translation(Vec3::new(x * upwind, eye_y + 6.0, z * upwind)),
        shape: EmitterShape::Box { half_extents: Vec3::new(15.0, 8.0, 15.0), shear: Default::default() },
        count: RAIN_DROPS,
        spawn_rate: falling.clamp(0.0, 1.0) * RAIN_DROPS as f32 / lifetime[1],
        lifetime,
        size: [mix(DROP_SIZE[0], 0.004), mix(DROP_SIZE[1], 0.01)],
        velocity: Vec3::new(x * lean, -fall, z * lean),
        turbulence: mix(0.15, 0.6),
        color: Vec3::new(mix(0.75, 0.9), mix(0.8, 0.92), mix(0.9, 0.95)),
        opacity: mix(DROP_OPACITY, 0.7),
        collision: ParticleCollision::Kill,
        render: if snow > 0.5 { ParticleRender::Disc } else { ParticleRender::Streak },
        stretch: mix(0.035, 0.0),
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
    fn auto_exposure_starts_from_the_light_of_the_hour_up_to_the_scenes_ceiling() {
        let noon = std::f32::consts::PI / sun().intensity;
        let at = |hour, adaptation_stops| {
            let mut world = World::default();
            world.add_entity(sun());
            world.add_entity(Weather { time: Some(TimeOfDay { hour, moon: 0.001, adaptation_stops, ..Default::default() }), ..Weather::default() });
            (starting_exposure(&world).unwrap() / noon, max_exposure(&world).unwrap() / noon)
        };
        let close = |(a, b): (f32, f32), (c, d): (f32, f32)| (a / c - 1.0).abs() < 1e-3 && (b / d - 1.0).abs() < 1e-3;
        assert!(close(at(12.0, 5.0), (1.0, 32.0)), "{:?}", at(12.0, 5.0));
        assert!(close(at(0.0, 5.0), (32.0, 32.0)), "the moon needs more than allowed: {:?}", at(0.0, 5.0));
        assert!(close(at(0.0, 12.0), (1000.0, 4096.0)), "{:?}", at(0.0, 12.0));
    }

    #[test]
    fn dusk_never_goes_darker_than_the_airglow() {
        let sun = sun();
        let moonlight = sun.intensity * TimeOfDay::default().moon;
        // Day 232 at latitude 40: the sun sets around 19:00 and is past the swap by 20:15.
        for minute in 0..240 {
            let time = TimeOfDay { hour: 18.5 + minute as f32 / 60.0, day_of_year: 232.0, ..Default::default() };
            let y = time.sun_direction().y;
            // Until halfway through its fade the sun's twilight glow still lights the sky.
            if y > (DUSK[0] + DUSK[1]) * 0.5 {
                continue;
            }
            let moon = if y < DUSK[1] { time.light(sun).intensity } else { 0.0 };
            let ambient = std::f32::consts::PI * time.airglow(&sun);
            assert!(moon + ambient >= 0.05 * moonlight, "dark at {:.2} h (sun {y:.3}): moon {moon}, airglow {ambient}", time.hour);
        }
        let deep = TimeOfDay { hour: 0.0, day_of_year: 232.0, ..Default::default() };
        assert!((deep.airglow(&sun) - moonlight * AIRGLOW).abs() < 1e-6);
        assert_eq!(TimeOfDay { hour: 12.0, ..Default::default() }.airglow(&sun), 0.0, "none by day");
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
        let weather = |hour, wind, coverage| {
            let state = WeatherState { humidity: 0.85, wind, coverage, ..Default::default() };
            Weather { time: Some(TimeOfDay { hour, ..Default::default() }), current: state, ..Weather::default() }
        };
        let at = |hour, wind| weather(hour, wind, 0.0).fog_density();
        assert!(at(4.0, 0.0) > 0.02, "dense at dawn: {}", at(4.0, 0.0));
        assert!(at(15.0, 0.0) < HAZE, "haze only by afternoon: {}", at(15.0, 0.0));
        assert!(at(4.0, 15.0) < 0.001, "wind breaks it up: {}", at(4.0, 15.0));
        let (clear, covered) = (weather(3.0, 0.0, 0.0), weather(3.0, 0.0, 1.0));
        assert!(clear.temperature() < covered.temperature() && covered.temperature() < 15.0, "{} {}", clear.temperature(), covered.temperature());
        assert!(clear.relative_humidity() > covered.relative_humidity() && clear.relative_humidity() > 1.0, "a clear night cools to saturation");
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
    fn cold_precipitation_falls_as_slow_flakes_that_neither_soak_nor_ripple() {
        let mut world = World::default();
        let key = world.add_entity(Weather { time: None, ..Weather::new(WeatherKind::Snow) });
        let w = world.get_entity::<Weather>(key).unwrap();
        assert_eq!((w.snow(), w.wetness), (1.0, 0.0), "snowing, and dry");
        let flakes = rain(&world, 0.0).unwrap();
        assert!((flakes.velocity.y + SNOW_SPEED).abs() < 1e-4 && flakes.render == ParticleRender::Disc, "{flakes:?}");
        let mid = flakes.transform.cols[3].xyz() + flakes.velocity * flakes.lifetime[1] * 0.5;
        assert!(mid.x.hypot(mid.z) < 1e-3, "flakes cross the camera mid-life: {mid:?}");
        assert_eq!(wetness(&world), [0.0, 0.0]);
        let w = world.get_entity_mut::<Weather>(key).unwrap();
        w.tick(60.0);
        assert_eq!(w.wetness, 0.0);
        w.current.temperature = 1.0;
        assert!(w.snow() > 0.0 && w.snow() < 1.0, "sleet");
        w.current.temperature = 5.0;
        assert_eq!(w.snow(), 0.0);
        assert!((rain(&world, 0.0).unwrap().velocity.y + RAIN_SPEED).abs() < 1e-4);
    }

    #[test]
    fn humid_air_swells_the_aerosols_and_rain_washes_them_out() {
        let mut world = World::default();
        assert_eq!(aerosols(&world), 1.0);
        let state = WeatherState { humidity: 0.3, ..Default::default() };
        let key = world.add_entity(Weather { time: None, target: state, current: state, ..Weather::default() });
        assert_eq!(aerosols(&world), 1.0, "dry clean air");
        let w = world.get_entity_mut::<Weather>(key).unwrap();
        w.current.humidity = 0.95;
        let humid = w.aerosols();
        w.current.rain = 1.0;
        assert!(humid > 2.5 && w.aerosols() < humid * 0.6, "{humid} {}", w.aerosols());
        w.current.turbidity = 0.3;
        assert_eq!(aerosols(&world) % AEROSOL_STEP, 0.0, "in steps");
    }

    #[test]
    fn gusts_surge_and_lull_the_ground_wind_but_not_the_clouds() {
        let mut w = Weather { time: None, ..Weather::new(WeatherKind::Storm) };
        let (mut low, mut high) = (f32::MAX, f32::MIN);
        for _ in 0..600 {
            w.tick(0.1);
            low = low.min(w.gust());
            high = high.max(w.gust());
        }
        assert!(low >= 0.75 && low < 0.85 && high > 1.8 && high <= 2.0, "storm gusts {low}..{high}");
        let mut world = World::default();
        world.add_entity(w);
        assert!((clouds(&world).unwrap().wind[0].hypot(clouds(&world).unwrap().wind[1]) - 30.0).abs() < 1e-3, "clouds take the mean");
        w.current.gustiness = 0.0;
        assert_eq!(w.gust(), 1.0);
    }

    #[test]
    fn storms_flash_with_lightning_now_and_then_and_calm_or_cold_weather_never() {
        let flashes = |kind: WeatherKind| {
            let mut w = Weather { time: None, ..Weather::new(kind) };
            let (mut lit, mut brightest) = (0, 0.0f32);
            for _ in 0..(120 * 60) {
                w.tick(1.0 / 60.0);
                if let Some(f) = w.lightning() {
                    lit += 1;
                    brightest = brightest.max(f.radiance);
                    let d = f.offset[0].hypot(f.offset[1]);
                    assert!((1000.0..=8000.0).contains(&d), "{d}");
                }
            }
            (lit, brightest)
        };
        let (lit, brightest) = flashes(WeatherKind::Storm);
        // Two minutes at one flash per 8 s, each lit for a few frames.
        assert!(lit > 20 && lit < 600 && brightest > FLASH_RADIANCE * 0.9, "{lit} frames, {brightest} nits");
        assert_eq!(flashes(WeatherKind::Rain).0, 0, "steady rain has no thunder");
        assert_eq!(flashes(WeatherKind::Snow).0, 0);
        let w = Weather { clock: 1234.5, ..Weather::new(WeatherKind::Storm) };
        assert_eq!(w.lightning(), Weather { clock: 1234.5, ..Weather::new(WeatherKind::Storm) }.lightning(), "replays alike");
    }

    #[test]
    fn a_storm_over_the_camera_rains_and_wets_there_only() {
        let mut world = World::default();
        world.add_entity(Weather { time: None, ..Weather::new(WeatherKind::Cloudy) });
        assert!(rain(&world, 0.0).is_none());
        let storm = world.add_entity(CloudVolume { center: ultraviolet::DVec2::new(100.0, 0.0), radius: 2000.0, coverage: 1.0, precipitation: 0.8 });
        assert!((storm_rain(&world) - 0.8).abs() < 1e-4, "inside the inner part: {}", storm_rain(&world));
        assert!((rain(&world, 0.0).unwrap().spawn_rate - 0.8 * RAIN_DROPS as f32 / (FALL_HEIGHT / RAIN_SPEED)).abs() < 1.0);
        assert_eq!(wetness(&world), [0.8, 0.8]);
        world.get_entity_mut::<CloudVolume>(storm).unwrap().center.x = 5000.0;
        assert_eq!(storm_rain(&world), 0.0, "outside it");
        assert!(rain(&world, 0.0).is_none());
    }

    #[test]
    fn snow_gathers_while_it_snows_and_melts_into_wetness_and_cold_humid_nights_frost() {
        let mut w = Weather { time: None, ..Weather::new(WeatherKind::Clear) };
        w.target = WeatherKind::Snow.target();
        w.current = w.target;
        for _ in 0..600 {
            w.tick(1.0);
        }
        assert!(w.snow_cover > 0.999 && w.wetness == 0.0, "ten minutes of snow lie deep, dry: {} {}", w.snow_cover, w.wetness);
        w.target = WeatherState { temperature: 10.0, ..WeatherKind::Clear.target() };
        w.current = w.target;
        w.tick(60.0);
        assert!(w.snow_cover < 0.9 && w.wetness > 0.1, "a thaw melts it into wetness: {} {}", w.snow_cover, w.wetness);
        let night = |temperature| {
            let state = WeatherState { humidity: 0.95, temperature, ..Default::default() };
            Weather { time: None, target: state, current: state, ..Weather::default() }.frost()
        };
        assert!(night(-5.0) > 0.8 && night(5.0) == 0.0, "{} {}", night(-5.0), night(5.0));
        assert_eq!(Weather::new(WeatherKind::Snow).snow_cover, 1.0);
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
        let humid = WeatherState { humidity: 1.0, wind: 20.0, ..WeatherState::default() };
        world.get_entity_mut::<Weather>(key).unwrap().current = humid;
        let haze = tint(&mut world, -0.1);
        world.get_entity_mut::<Weather>(key).unwrap().current = WeatherState { wind: 0.0, ..humid };
        assert_eq!(tint(&mut world, -0.1), haze, "still air's thick fog is grey");
        world.get_entity_mut::<Weather>(key).unwrap().fog_height = 1000.0;
        assert_eq!(tint(&mut world, -0.1), haze, "a raised fog layer doesn't tint the sky over it");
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
        let gust = world.get_entity::<Weather>(key).unwrap().gust();
        assert!(x.abs() < 1e-4 && (z - MAX_SWAY * gust).abs() < 1e-4, "storm wind sways plants downwind, capped, then gusting: {x} {z}");
        let drops = rain(&world, 100.0).unwrap();
        assert!(drops.follow_camera && drops.transform.cols[3].y == 106.0 && drops.transform.cols[3].z < 0.0 && drops.velocity.z > 0.0 && drops.velocity.z <= 3.0, "{drops:?}");
        let w = world.get_entity_mut::<Weather>(key).unwrap();
        w.target = WeatherState::default();
        w.current = WeatherState { humidity: 0.5, ..Default::default() };
        assert!(clouds(&world).is_none() && rain(&world, 0.0).is_none(), "coverage and rain 0: none");
        let haze = fog(&world).unwrap().density;
        assert!(haze > 0.0 && haze <= HAZE * 0.5, "a light haze, thinner as the morning warms: {haze}");
        world.get_entity_mut::<Weather>(key).unwrap().current.humidity = 0.0;
        assert_eq!(fog(&world), None);
    }
}
