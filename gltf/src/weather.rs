//! The scene's weather in root `extras.blackbird_weather` (`EXTRAS_KEY`), read into one
//! `rendering::environment::Weather` (`read_weather`, written back by `weather_json`). Its `weather`
//! holds `{ kind?, transition, coverage, humidity, temperature, turbidity, rain, gustiness, wetness and snow_cover (where they start), wind, wind_direction, fog_falloff,
//! fog_height, fog_color, time? }`, each optional: `kind` (clear | cloudy | overcast | rain | storm | snow)
//! starts from that preset, the rest override it, and `time` (`{ hour, day_length, latitude,
//! day_of_year, north, moon, adaptation_stops }`) is the clock that moves the sun. Older files kept the fog
//! (`fog { density, height_falloff, height, color }`), clouds (`clouds { coverage, wind: [x, z] }`)
//! and clock (`time_of_day`) beside it; they are folded in, the `weather` key winning. Its
//! `storms` (`[{ center: [x, z], radius, coverage, precipitation }]`) become
//! `rendering::clouds::CloudVolume`s.

use rendering::{
    clouds::CloudVolume,
    environment::{TimeOfDay, Weather, WeatherKind, WeatherState},
};
use serde::Deserialize;
use serde_json::{Value, json};

pub const EXTRAS_KEY: &str = "blackbird_weather";

/// Keys older files kept beside `weather`, which `read_weather` folds in and the editor's save
/// removes.
/// `environment::HAZE`: what an old fog density is measured against.
const HAZE_PER_HUMIDITY: f32 = 0.0002;

pub const LEGACY_KEYS: [&str; 3] = ["fog", "clouds", "time_of_day"];

#[derive(Deserialize)]
struct FogData {
    density: f32,
    #[serde(default)]
    height_falloff: f32,
    #[serde(default)]
    height: f32,
    #[serde(default)]
    color: [f32; 3],
}

#[derive(Deserialize)]
struct CloudsData {
    #[serde(default = "default_coverage")]
    coverage: f32,
    #[serde(default = "default_wind")]
    wind: [f32; 2],
}

fn default_coverage() -> f32 {
    0.45
}

fn default_wind() -> [f32; 2] {
    [10.0, 4.0]
}

#[derive(Deserialize)]
struct StormData {
    center: [f64; 2],
    radius: f32,
    #[serde(default = "one")]
    coverage: f32,
    #[serde(default = "one")]
    precipitation: f32,
}

fn one() -> f32 {
    1.0
}

#[derive(Deserialize)]
#[serde(default)]
struct TimeOfDayData {
    hour: f32,
    day_length: f32,
    latitude: f32,
    day_of_year: f32,
    north: f32,
    moon: f32,
    adaptation_stops: f32,
}

impl Default for TimeOfDayData {
    fn default() -> Self {
        let t = TimeOfDay::default();
        Self {
            hour: t.hour,
            day_length: t.day_length,
            latitude: t.latitude,
            day_of_year: t.day_of_year,
            north: t.north,
            moon: t.moon,
            adaptation_stops: t.adaptation_stops,
        }
    }
}

impl From<TimeOfDayData> for TimeOfDay {
    fn from(t: TimeOfDayData) -> Self {
        Self {
            hour: t.hour.rem_euclid(24.0),
            day_length: t.day_length.max(0.0),
            latitude: t.latitude.clamp(-90.0, 90.0),
            day_of_year: t.day_of_year,
            north: t.north,
            moon: t.moon.max(0.0),
            adaptation_stops: t.adaptation_stops.clamp(0.0, 24.0),
        }
    }
}

#[derive(Deserialize)]
struct WeatherData {
    kind: Option<String>,
    transition: Option<f32>,
    coverage: Option<f32>,
    humidity: Option<f32>,
    temperature: Option<f32>,
    turbidity: Option<f32>,
    rain: Option<f32>,
    gustiness: Option<f32>,
    wetness: Option<f32>,
    snow_cover: Option<f32>,
    wind: Option<f32>,
    wind_direction: Option<f32>,
    fog_falloff: Option<f32>,
    fog_height: Option<f32>,
    fog_color: Option<[f32; 3]>,
    time: Option<TimeOfDayData>,
}

/// `key` of `doc`'s root `blackbird_weather`, if any. An invalid one is logged and skipped.
fn read<T: serde::de::DeserializeOwned>(doc: &gltf::Document, key: &str) -> Option<T> {
    let raw = doc.as_json().extras.as_ref()?;
    let Ok(Value::Object(mut extras)) = serde_json::from_str::<Value>(raw.get()) else { return None };
    let value = extras.remove(EXTRAS_KEY)?.get_mut(key).map(Value::take)?;
    serde_json::from_value(value).inspect_err(|err| log::warn!("invalid {EXTRAS_KEY}.{key}: {err}")).ok()
}

/// The storms in `doc`'s root `extras`.
pub fn read_storms(doc: &gltf::Document) -> Vec<CloudVolume> {
    read::<Vec<StormData>>(doc, "storms")
        .unwrap_or_default()
        .into_iter()
        .map(|s| CloudVolume { center: s.center.into(), radius: s.radius, coverage: s.coverage, precipitation: s.precipitation })
        .collect()
}

/// The weather in `doc`'s root `extras`, if it has any, already at its target. Without a `kind`
/// it starts calm (no clouds, fog, rain or clock). An unknown kind is logged and left out.
pub fn read_weather(doc: &gltf::Document) -> Option<Weather> {
    let fog = read::<FogData>(doc, "fog");
    let clouds = read::<CloudsData>(doc, "clouds");
    let time = read::<TimeOfDayData>(doc, "time_of_day");
    let data = read::<WeatherData>(doc, "weather");
    if fog.is_none() && clouds.is_none() && time.is_none() && data.is_none() {
        return None;
    }
    let mut w = Weather { time: time.map(Into::into), target: WeatherState::default(), ..Weather::default() };
    if let Some(f) = fog {
        // shortcut: any old density past a humid haze becomes saturated air, fog being derived now;
        // redo this if old scenes need their exact density.
        w.target.humidity = (f.density / HAZE_PER_HUMIDITY).min(1.0);
        (w.fog_falloff, w.fog_height, w.fog_color) = (f.height_falloff, f.height, f.color.into());
    }
    if let Some(c) = clouds {
        w.target.coverage = c.coverage;
        w.target.wind = c.wind[0].hypot(c.wind[1]);
        w.wind_direction = c.wind[1].atan2(c.wind[0]).to_degrees();
    }
    if let Some(d) = data {
        match d.kind.as_deref().map(|k| (k, WeatherKind::from_name(k))) {
            Some((_, Some(kind))) => {
                w.target = WeatherState { humidity: kind.target().humidity.max(w.target.humidity), ..kind.target() };
                (w.wetness, w.snow_cover) = (Weather::new(kind).wetness, Weather::new(kind).snow_cover);
            }
            Some((name, None)) => log::warn!("invalid {EXTRAS_KEY}.weather.kind: {name}"),
            None => {}
        }
        let t = &mut w.target;
        for (field, value) in [(&mut t.coverage, d.coverage), (&mut t.humidity, d.humidity), (&mut t.temperature, d.temperature), (&mut t.turbidity, d.turbidity), (&mut t.rain, d.rain), (&mut t.gustiness, d.gustiness), (&mut t.wind, d.wind)] {
            *field = value.unwrap_or(*field);
        }
        w.wetness = d.wetness.unwrap_or(w.wetness);
        w.snow_cover = d.snow_cover.unwrap_or(w.snow_cover);
        w.transition = d.transition.unwrap_or(w.transition).max(0.0);
        w.wind_direction = d.wind_direction.unwrap_or(w.wind_direction);
        w.fog_falloff = d.fog_falloff.unwrap_or(w.fog_falloff);
        w.fog_height = d.fog_height.unwrap_or(w.fog_height);
        w.fog_color = d.fog_color.map_or(w.fog_color, Into::into);
        w.time = d.time.map(Into::into).or(w.time);
    }
    let t = &mut w.target;
    for v in [&mut t.coverage, &mut t.humidity, &mut t.rain, &mut t.gustiness] {
        *v = v.clamp(0.0, 1.0);
    }
    w.wetness = w.wetness.clamp(0.0, 1.0);
    w.snow_cover = w.snow_cover.clamp(0.0, 1.0);
    t.wind = t.wind.max(0.0);
    t.temperature = t.temperature.clamp(-60.0, 60.0);
    t.turbidity = t.turbidity.clamp(0.0, 20.0);
    w.fog_falloff = w.fog_falloff.max(0.0);
    w.current = w.target;
    Some(w)
}

/// `weather` as `read_weather` reads it back from the `weather` key.
pub fn weather_json(w: &Weather) -> Value {
    let t = w.target;
    let mut value = json!({
        "transition": w.transition,
        "coverage": t.coverage,
        "humidity": t.humidity,
        "temperature": t.temperature,
        "turbidity": t.turbidity,
        "gustiness": t.gustiness,
        "rain": t.rain,
        "wetness": w.wetness,
        "snow_cover": w.snow_cover,
        "wind": t.wind,
        "wind_direction": w.wind_direction,
        "fog_falloff": w.fog_falloff,
        "fog_height": w.fog_height,
        "fog_color": [w.fog_color.x, w.fog_color.y, w.fog_color.z],
    });
    if let Some(time) = w.time {
        value["time"] = json!({
            "hour": time.hour,
            "day_length": time.day_length,
            "latitude": time.latitude,
            "day_of_year": time.day_of_year,
            "north": time.north,
            "moon": time.moon,
            "adaptation_stops": time.adaptation_stops,
        });
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(json: &str) -> gltf::Document {
        gltf::Gltf::from_slice(format!(r#"{{"asset": {{"version": "2.0"}}, "extras": {{"blackbird_weather": {json}}}}}"#).as_bytes()).expect("valid glTF").document
    }

    #[test]
    fn folds_the_old_fog_clouds_and_time_of_day_into_one_calm_weather() {
        let w = read_weather(&doc(r#"{"rain": 0.75, "fog": {"density": 0.012, "height_falloff": 0.06, "color": [0.3, 0.24, 0.27]}}"#)).expect("a weather");
        assert_eq!(w.target, WeatherState { humidity: 1.0, ..Default::default() }, "no clouds, rain or wind");
        assert!(w.fog_density() > 0.012, "still air that dense fogs: {}", w.fog_density());
        assert_eq!((w.fog_falloff, w.fog_height, w.fog_color), (0.06, 0.0, ultraviolet::Vec3::new(0.3, 0.24, 0.27)));
        assert_eq!((w.time, w.current), (None, w.target));
        let w = read_weather(&doc(r#"{"clouds": {"wind": [0, 5]}, "time_of_day": {"hour": 25, "latitude": -33}}"#)).unwrap();
        assert_eq!((w.target.coverage, w.target.wind, w.wind_direction), (0.45, 5.0, 90.0));
        assert_eq!(w.time, Some(TimeOfDay { hour: 1.0, latitude: -33.0, ..TimeOfDay::default() }));
        assert_eq!(read_weather(&doc(r#"{"rain": 0.75}"#)), None);
    }

    #[test]
    fn a_kind_starts_from_its_preset_and_fields_override_it() {
        let w = read_weather(&doc(r#"{"weather": {"kind": "Rain", "rain": 2, "fog_color": [1, 1, 1]}}"#)).unwrap();
        assert_eq!(w.target, WeatherState { rain: 1.0, ..WeatherKind::Rain.target() }, "rain clamped to 1");
        assert_eq!((w.fog_color, w.time, w.transition), (ultraviolet::Vec3::one(), None, 30.0));
        let w = read_weather(&doc(r#"{"weather": {"kind": "hail"}}"#)).unwrap();
        assert_eq!(w.target, WeatherState::default(), "an unknown kind is left out");
    }

    #[test]
    fn weather_json_reads_back() {
        let mut w = Weather { transition: 12.0, wind_direction: -40.0, fog_height: 3.0, fog_color: ultraviolet::Vec3::new(0.5, 0.25, 1.0), ..Weather::new(WeatherKind::Storm) };
        w.wetness = 0.3;
        w.snow_cover = 0.6;
        w.time = Some(TimeOfDay { hour: 18.5, day_length: 20.0, adaptation_stops: 12.0, ..TimeOfDay::default() });
        let read = |w: &Weather| read_weather(&doc(&json!({ "weather": weather_json(w) }).to_string())).unwrap();
        assert_eq!(read(&w), w);
        w.time = None;
        assert_eq!(read(&w), w);
    }

    #[test]
    fn reads_storms() {
        let json = r#"{"asset": {"version": "2.0"}, "extras": {"blackbird_weather": {"storms": [{"center": [10, -20], "radius": 3000, "precipitation": 0.5}]}}}"#;
        let doc = gltf::Gltf::from_slice(json.as_bytes()).expect("valid glTF").document;
        let storm = CloudVolume { center: ultraviolet::DVec2::new(10.0, -20.0), radius: 3000.0, coverage: 1.0, precipitation: 0.5 };
        assert_eq!(read_storms(&doc), vec![storm]);
    }
}
