//! Hair cards in a material's `extras`: `blackbird_hair { direction, shift }` (no glTF extension
//! covers strand shading), read into `MaterialFactors::hair`.

use rendering::mesh::Hair;
use serde::Deserialize;
use serde_json::Value;

pub const EXTRAS_KEY: &str = "blackbird_hair";

/// The widest highlight shift (radians) the G-buffer stores. Mirrors `MAX_HAIR_SHIFT` in
/// `rendering/src/wgsl/gbuffer.wgsl`.
pub const MAX_SHIFT: f32 = 0.2;

/// Strand direction (radians from the tangent toward the bitangent; default: along the texture's
/// V, as hair cards are laid out) and the highlight shift (radians; human hair's cuticles tilt ~3°).
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
struct HairData {
    #[serde(default = "along_v")]
    direction: f32,
    #[serde(default = "cuticle_tilt")]
    shift: f32,
}

fn along_v() -> f32 {
    std::f32::consts::FRAC_PI_2
}

fn cuticle_tilt() -> f32 {
    0.035
}

/// The material's hair settings; invalid ones are logged and ignored.
pub fn read(material: &gltf::Material<'_>) -> Option<Hair> {
    let raw = material.extras().as_ref()?;
    let Ok(Value::Object(extras)) = serde_json::from_str::<Value>(raw.get()) else { return None };
    from_extras(&extras, material.name().unwrap_or("<unnamed>"))
}

fn from_extras(extras: &serde_json::Map<String, Value>, name: &str) -> Option<Hair> {
    let data: HairData = serde_json::from_value(extras.get(EXTRAS_KEY)?.clone())
        .inspect_err(|err| log::warn!("material {name:?}: invalid {EXTRAS_KEY}: {err}"))
        .ok()?;
    Some(Hair { direction: data.direction, shift: data.shift.clamp(0.0, MAX_SHIFT) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_hair_settings() {
        let defaults = serde_json::json!({ "blackbird_hair": {} });
        assert_eq!(from_extras(defaults.as_object().unwrap(), "Hair"), Some(Hair { direction: along_v(), shift: 0.035 }));
        let custom = serde_json::json!({ "blackbird_hair": { "direction": 0.0, "shift": 1.0 } });
        assert_eq!(from_extras(custom.as_object().unwrap(), "Fur"), Some(Hair { direction: 0.0, shift: MAX_SHIFT }));
        assert_eq!(from_extras(serde_json::json!({}).as_object().unwrap(), "Plain"), None);
    }
}
