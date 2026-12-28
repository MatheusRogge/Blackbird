//! The scene's sea in root `extras.blackbird_ocean` (`EXTRAS_KEY`): `{ sea_level, wind_speed,
//! wind_direction, fetch, swell, choppiness, calm: [{ center: [x, z], radius, waves }] }`, each
//! optional (`{}` is a sea at height 0 under the weather's wind), read into a
//! `rendering::ocean::Ocean`.

use rendering::ocean::{CalmArea, Ocean};
use serde::Deserialize;
use serde_json::Value;

pub const EXTRAS_KEY: &str = "blackbird_ocean";

#[derive(Deserialize)]
#[serde(default)]
struct OceanData {
    sea_level: f32,
    wind_speed: Option<f32>,
    wind_direction: Option<f32>,
    fetch: f32,
    swell: f32,
    choppiness: f32,
    calm: Vec<CalmData>,
}

impl Default for OceanData {
    fn default() -> Self {
        let Ocean { sea_level, wind_speed, wind_direction, fetch, swell, choppiness, .. } = Ocean::default();
        Self { sea_level, wind_speed, wind_direction, fetch, swell, choppiness, calm: Vec::new() }
    }
}

#[derive(Deserialize)]
struct CalmData {
    center: [f64; 2],
    radius: f32,
    #[serde(default)]
    waves: f32,
}

/// The sea in `doc`'s root `extras`, if any. An invalid one is logged and skipped.
pub fn read_ocean(doc: &gltf::Document) -> Option<Ocean> {
    let raw = doc.as_json().extras.as_ref()?;
    let Ok(Value::Object(mut extras)) = serde_json::from_str::<Value>(raw.get()) else { return None };
    let data: OceanData = serde_json::from_value(extras.remove(EXTRAS_KEY)?).inspect_err(|err| log::warn!("invalid {EXTRAS_KEY}: {err}")).ok()?;
    Some(Ocean {
        sea_level: data.sea_level,
        wind_speed: data.wind_speed,
        wind_direction: data.wind_direction,
        fetch: data.fetch,
        swell: data.swell,
        choppiness: data.choppiness,
        calm: data.calm.into_iter().map(|c| CalmArea { center: c.center, radius: c.radius, waves: c.waves }).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(extras: &str) -> gltf::Document {
        gltf::Gltf::from_slice(format!(r#"{{"asset": {{"version": "2.0"}}, "extras": {extras}}}"#).as_bytes()).expect("valid glTF").document
    }

    #[test]
    fn reads_a_sea() {
        assert_eq!(read_ocean(&doc("{}")), None);
        assert_eq!(read_ocean(&doc(r#"{"blackbird_ocean": {}}"#)), Some(Ocean::default()));
        assert_eq!(read_ocean(&doc(r#"{"blackbird_ocean": {"fetch": "far"}}"#)), None);
        let sea = read_ocean(&doc(r#"{"blackbird_ocean": {"wind_speed": 12, "calm": [{"center": [5, -6], "radius": 100, "waves": 0.3}]}}"#));
        let calm = vec![CalmArea { center: [5.0, -6.0], radius: 100.0, waves: 0.3 }];
        assert_eq!(sea, Some(Ocean { wind_speed: Some(12.0), calm, ..Ocean::default() }));
    }
}
