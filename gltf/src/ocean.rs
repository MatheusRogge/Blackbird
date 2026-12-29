//! The scene's sea in root `extras.blackbird_ocean` (`EXTRAS_KEY`): `{ sea_level, wind_speed,
//! wind_direction, fetch, swell, swell_height, swell_direction, choppiness, visibility, calm: [{ center: [x, z], radius, waves }] }`, each
//! optional (`{}` is a sea at height 0 under the weather's wind), read into a
//! `rendering::ocean::Ocean`.

use rendering::ocean::{CalmArea, Ocean};
use serde::Deserialize;
use serde_json::{Value, json};

pub const EXTRAS_KEY: &str = "blackbird_ocean";

#[derive(Deserialize)]
#[serde(default)]
struct OceanData {
    sea_level: f32,
    wind_speed: Option<f32>,
    wind_direction: Option<f32>,
    fetch: f32,
    swell: f32,
    swell_height: f32,
    swell_direction: Option<f32>,
    choppiness: f32,
    visibility: f32,
    calm: Vec<CalmData>,
}

impl Default for OceanData {
    fn default() -> Self {
        let Ocean { sea_level, wind_speed, wind_direction, fetch, swell, swell_height, swell_direction, choppiness, visibility, .. } = Ocean::default();
        Self { sea_level, wind_speed, wind_direction, fetch, swell, swell_height, swell_direction, choppiness, visibility, calm: Vec::new() }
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
        swell_height: data.swell_height,
        swell_direction: data.swell_direction,
        choppiness: data.choppiness,
        visibility: data.visibility,
        calm: data.calm.into_iter().map(|c| CalmArea { center: c.center, radius: c.radius, waves: c.waves }).collect(),
    })
}

/// `sea` as `read_ocean` reads it back.
pub fn ocean_json(sea: &Ocean) -> Value {
    json!({
        "sea_level": sea.sea_level,
        "wind_speed": sea.wind_speed,
        "wind_direction": sea.wind_direction,
        "fetch": sea.fetch,
        "swell": sea.swell,
        "swell_height": sea.swell_height,
        "swell_direction": sea.swell_direction,
        "choppiness": sea.choppiness,
        "visibility": sea.visibility,
        "calm": sea.calm.iter().map(|c| json!({ "center": c.center, "radius": c.radius, "waves": c.waves })).collect::<Vec<_>>(),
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

    #[test]
    fn ocean_json_reads_back() {
        let calm = vec![CalmArea { center: [5.5, -6.0], radius: 100.0, waves: 0.3 }];
        for sea in [Ocean::default(), Ocean { sea_level: -1.3, wind_speed: Some(12.0), wind_direction: Some(-40.0), visibility: 12.5, swell_height: 2.5, swell_direction: Some(30.0), calm, ..Ocean::default() }] {
            assert_eq!(read_ocean(&doc(&json!({ EXTRAS_KEY: ocean_json(&sea) }).to_string())), Some(sea));
        }
    }
}
