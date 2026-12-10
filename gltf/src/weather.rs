//! The scene's weather in root `extras.blackbird_weather` (`EXTRAS_KEY`). Only its `fog`
//! (`{ density, height_falloff, height, color }`) is read, into a `rendering::fog::HeightFog`.

use rendering::fog::HeightFog;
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

/// The fog in `doc`'s root `extras`, if any. An invalid one is logged and skipped.
pub fn read_fog(doc: &gltf::Document) -> Option<HeightFog> {
    let raw = doc.as_json().extras.as_ref()?;
    let Ok(Value::Object(mut extras)) = serde_json::from_str::<Value>(raw.get()) else { return None };
    let fog = extras.remove(EXTRAS_KEY)?.get_mut("fog").map(Value::take)?;
    match serde_json::from_value::<FogData>(fog) {
        Ok(f) => Some(HeightFog { density: f.density, height_falloff: f.height_falloff, height: f.height, color: f.color.into() }),
        Err(err) => {
            log::warn!("invalid {EXTRAS_KEY}.fog: {err}");
            None
        }
    }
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
    }
}
