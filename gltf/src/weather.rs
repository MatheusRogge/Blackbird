//! The scene's weather in root `extras.blackbird_weather` (`EXTRAS_KEY`). Its `fog`
//! (`{ density, height_falloff, height, color }`) is read into a `rendering::fog::HeightFog`, and
//! its `clouds` (`{ coverage, wind: [x, z] }`, m/s) into a `rendering::clouds::Clouds`.

use rendering::{clouds::Clouds, fog::HeightFog};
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

/// The clouds in `doc`'s root `extras`, if any.
pub fn read_clouds(doc: &gltf::Document) -> Option<Clouds> {
    read::<CloudsData>(doc, "clouds").map(|c| Clouds { coverage: c.coverage, wind: c.wind })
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
    }
}
