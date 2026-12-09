//! Rain on materials, in a material's `extras`: `blackbird_wetness { wetness, streaks }` and
//! `blackbird_rain_ripples { density, speed, radius, strength }`, read into `rendering::mesh::Wet`.

use rendering::mesh::{Ripples, Wet};
use serde::Deserialize;
use serde_json::Value;

pub const WETNESS_KEY: &str = "blackbird_wetness";
pub const RIPPLES_KEY: &str = "blackbird_rain_ripples";

#[derive(Deserialize)]
struct WetnessData {
    wetness: f32,
    #[serde(default)]
    streaks: bool,
}

#[derive(Deserialize)]
struct RipplesData {
    density: f32,
    speed: f32,
    radius: f32,
    strength: f32,
}

/// The material's rain settings; invalid ones are logged and left dry.
pub fn read(material: &gltf::Material<'_>) -> Wet {
    let Some(raw) = material.extras().as_ref() else { return Wet::default() };
    let Ok(Value::Object(extras)) = serde_json::from_str::<Value>(raw.get()) else { return Wet::default() };
    from_extras(&extras, material.name().unwrap_or("<unnamed>"))
}

fn from_extras(extras: &serde_json::Map<String, Value>, name: &str) -> Wet {
    fn parse<T: for<'de> Deserialize<'de>>(extras: &serde_json::Map<String, Value>, key: &str, name: &str) -> Option<T> {
        serde_json::from_value(extras.get(key)?.clone())
            .inspect_err(|err| log::warn!("material {name:?}: invalid {key}: {err}"))
            .ok()
    }
    let wetness: Option<WetnessData> = parse(extras, WETNESS_KEY, name);
    let ripples: Option<RipplesData> = parse(extras, RIPPLES_KEY, name);
    Wet {
        wetness: wetness.as_ref().map_or(0.0, |w| w.wetness.clamp(0.0, 1.0)),
        streaks: wetness.is_some_and(|w| w.streaks),
        ripples: ripples.filter(|r| r.density > 0.0 && r.speed > 0.0 && r.radius > 0.0).map(|r| Ripples {
            density: r.density,
            speed: r.speed,
            radius: r.radius,
            strength: r.strength.max(0.0),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_osakas_rain_settings() {
        let extras = serde_json::json!({
            "blackbird_wetness": { "wetness": 0.7, "streaks": true },
            "blackbird_rain_ripples": { "density": 14.0, "speed": 0.9, "radius": 0.12, "strength": 0.35 },
        });
        let wet = from_extras(extras.as_object().unwrap(), "Facade");
        assert_eq!((wet.wetness, wet.streaks), (0.7, true));
        assert_eq!(wet.ripples, Some(Ripples { density: 14.0, speed: 0.9, radius: 0.12, strength: 0.35 }));

        let broken = serde_json::json!({ "blackbird_wetness": { "streaks": true } });
        assert_eq!(from_extras(broken.as_object().unwrap(), "Broken"), Wet::default(), "no wetness: dry");
    }
}
