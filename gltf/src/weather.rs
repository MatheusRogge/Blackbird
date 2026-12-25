//! The scene's weather in root `extras.blackbird_weather` (`EXTRAS_KEY`). Its `fog`
//! (`{ density, height_falloff, height, color }`) is read into a `rendering::fog::HeightFog`, and
//! its `clouds` (`{ coverage, wind: [x, z] }`, m/s) into a `rendering::clouds::Clouds`, and its
//! `storms` (`[{ center: [x, z], radius, coverage, precipitation }]`) into
//! `rendering::clouds::CloudVolume`s. Its `time_of_day` (`{ hour, day_length, latitude,
//! day_of_year, north, moon }`, each optional) becomes a `rendering::environment::TimeOfDay`, and its
//! `weather` (`{ kind: "clear" | "cloudy" | "overcast" | "rain" | "storm", transition }`) a
//! `rendering::environment::Weather` starting at its preset.

use rendering::{
    clouds::{CloudVolume, Clouds},
    environment::{TimeOfDay, Weather, WeatherKind},
    fog::HeightFog,
};
use serde::Deserialize;
use serde_json::Value;

pub const EXTRAS_KEY: &str = "blackbird_weather";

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
    Clouds::default().coverage
}

fn default_wind() -> [f32; 2] {
    Clouds::default().wind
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
}

impl Default for TimeOfDayData {
    fn default() -> Self {
        let t = TimeOfDay::default();
        Self { hour: t.hour, day_length: t.day_length, latitude: t.latitude, day_of_year: t.day_of_year, north: t.north, moon: t.moon }
    }
}

#[derive(Deserialize)]
#[serde(default)]
struct WeatherData {
    kind: String,
    transition: f32,
}

impl Default for WeatherData {
    fn default() -> Self {
        let w = Weather::default();
        Self { kind: w.kind.label().to_string(), transition: w.transition }
    }
}

/// `key` of `doc`'s root `blackbird_weather`, if any. An invalid one is logged and skipped.
fn read<T: serde::de::DeserializeOwned>(doc: &gltf::Document, key: &str) -> Option<T> {
    let raw = doc.as_json().extras.as_ref()?;
    let Ok(Value::Object(mut extras)) = serde_json::from_str::<Value>(raw.get()) else { return None };
    let value = extras.remove(EXTRAS_KEY)?.get_mut(key).map(Value::take)?;
    serde_json::from_value(value).inspect_err(|err| log::warn!("invalid {EXTRAS_KEY}.{key}: {err}")).ok()
}

/// The fog in `doc`'s root `extras`, if any.
pub fn read_fog(doc: &gltf::Document) -> Option<HeightFog> {
    read::<FogData>(doc, "fog").map(|f| HeightFog { density: f.density, height_falloff: f.height_falloff, height: f.height, color: f.color.into() })
}

/// The storms in `doc`'s root `extras`.
pub fn read_storms(doc: &gltf::Document) -> Vec<CloudVolume> {
    read::<Vec<StormData>>(doc, "storms")
        .unwrap_or_default()
        .into_iter()
        .map(|s| CloudVolume { center: s.center.into(), radius: s.radius, coverage: s.coverage, precipitation: s.precipitation })
        .collect()
}

/// The clouds in `doc`'s root `extras`, if any.
pub fn read_clouds(doc: &gltf::Document) -> Option<Clouds> {
    read::<CloudsData>(doc, "clouds").map(|c| Clouds { coverage: c.coverage, wind: c.wind })
}

/// The time of day in `doc`'s root `extras`, if any.
pub fn read_time_of_day(doc: &gltf::Document) -> Option<TimeOfDay> {
    read::<TimeOfDayData>(doc, "time_of_day").map(|t| TimeOfDay {
        hour: t.hour.rem_euclid(24.0),
        day_length: t.day_length.max(0.0),
        latitude: t.latitude.clamp(-90.0, 90.0),
        day_of_year: t.day_of_year,
        north: t.north,
        moon: t.moon.max(0.0),
    })
}

/// The weather in `doc`'s root `extras`, if any, already at its preset. An unknown kind is logged
/// and skipped.
pub fn read_weather(doc: &gltf::Document) -> Option<Weather> {
    let data = read::<WeatherData>(doc, "weather")?;
    let Some(kind) = WeatherKind::from_name(&data.kind) else {
        log::warn!("invalid {EXTRAS_KEY}.weather.kind: {}", data.kind);
        return None;
    };
    Some(Weather { transition: data.transition.max(0.0), ..Weather::new(kind) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_osaka_fog() {
        let json = r#"{"asset": {"version": "2.0"}, "extras": {"blackbird_weather": {"rain": 0.75,
            "fog": {"density": 0.012, "height_falloff": 0.06, "color": [0.3, 0.24, 0.27]}}}}"#;
        let doc = gltf::Gltf::from_slice(json.as_bytes()).expect("valid glTF").document;
        let fog = read_fog(&doc).expect("a fog");
        assert_eq!((fog.density, fog.height_falloff, fog.height), (0.012, 0.06, 0.0));
        assert_eq!(fog.color, ultraviolet::Vec3::new(0.3, 0.24, 0.27));
        assert_eq!(read_clouds(&doc), None);
    }

    #[test]
    fn reads_clouds_with_defaults() {
        let json = r#"{"asset": {"version": "2.0"}, "extras": {"blackbird_weather": {"clouds": {"coverage": 0.8}}}}"#;
        let doc = gltf::Gltf::from_slice(json.as_bytes()).expect("valid glTF").document;
        assert_eq!(read_clouds(&doc), Some(Clouds { coverage: 0.8, ..Clouds::default() }));
        assert!(read_storms(&doc).is_empty());
    }

    #[test]
    fn reads_the_time_of_day_and_weather_with_defaults() {
        let json = r#"{"asset": {"version": "2.0"}, "extras": {"blackbird_weather": {"time_of_day": {"hour": 25, "latitude": -33},
            "weather": {"kind": "Rain"}}}}"#;
        let doc = gltf::Gltf::from_slice(json.as_bytes()).expect("valid glTF").document;
        assert_eq!(read_time_of_day(&doc), Some(TimeOfDay { hour: 1.0, latitude: -33.0, ..TimeOfDay::default() }));
        assert_eq!(read_weather(&doc), Some(Weather::new(WeatherKind::Rain)));
        let json = r#"{"asset": {"version": "2.0"}, "extras": {"blackbird_weather": {"weather": {"kind": "snow"}}}}"#;
        let doc = gltf::Gltf::from_slice(json.as_bytes()).expect("valid glTF").document;
        assert_eq!((read_weather(&doc), read_time_of_day(&doc)), (None, None));
    }

    #[test]
    fn reads_storms() {
        let json = r#"{"asset": {"version": "2.0"}, "extras": {"blackbird_weather": {"storms": [{"center": [10, -20], "radius": 3000, "precipitation": 0.5}]}}}"#;
        let doc = gltf::Gltf::from_slice(json.as_bytes()).expect("valid glTF").document;
        let storm = CloudVolume { center: ultraviolet::DVec2::new(10.0, -20.0), radius: 3000.0, coverage: 1.0, precipitation: 0.5 };
        assert_eq!(read_storms(&doc), vec![storm]);
    }
}
