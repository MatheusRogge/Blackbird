//! Subsurface scattering in a material's `extras`: `blackbird_subsurface { radius, color, thickness }`
//! (no glTF extension covers screen-space scattering), read into `MaterialFactors::subsurface_radius`
//! / `subsurface_color` / `subsurface_thickness`.

use serde::Deserialize;
use serde_json::Value;

pub const EXTRAS_KEY: &str = "blackbird_subsurface";

/// How far (m) light spreads under the surface, each channel's share of it, and how thick (m) the
/// material is where light can pass through it from behind (0 = too thick: none passes).
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct SubsurfaceData {
    pub radius: f32,
    #[serde(default = "skin")]
    pub color: [f32; 3],
    #[serde(default)]
    pub thickness: f32,
}

/// Skin's: red scatters furthest (Jimenez's falloff).
fn skin() -> [f32; 3] {
    [1.0, 0.37, 0.3]
}

/// The material's subsurface settings; invalid ones are logged and ignored.
pub fn read(material: &gltf::Material<'_>) -> Option<SubsurfaceData> {
    let raw = material.extras().as_ref()?;
    let Ok(Value::Object(extras)) = serde_json::from_str::<Value>(raw.get()) else { return None };
    from_extras(&extras, material.name().unwrap_or("<unnamed>"))
}

fn from_extras(extras: &serde_json::Map<String, Value>, name: &str) -> Option<SubsurfaceData> {
    let data: SubsurfaceData = serde_json::from_value(extras.get(EXTRAS_KEY)?.clone())
        .inspect_err(|err| log::warn!("material {name:?}: invalid {EXTRAS_KEY}: {err}"))
        .ok()?;
    (data.radius > 0.0).then(|| SubsurfaceData {
        radius: data.radius.min(rendering::pass::sss::MAX_RADIUS),
        color: data.color.map(|c| c.clamp(0.0, 1.0)),
        thickness: data.thickness.max(0.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_subsurface_settings() {
        let extras = serde_json::json!({ "blackbird_subsurface": { "radius": 0.012 } });
        assert_eq!(from_extras(extras.as_object().unwrap(), "Skin"), Some(SubsurfaceData { radius: 0.012, color: skin(), thickness: 0.0 }));
        let huge = serde_json::json!({ "blackbird_subsurface": { "radius": 3.0, "color": [2.0, 0.5, 0.1], "thickness": 0.004 } });
        assert_eq!(
            from_extras(huge.as_object().unwrap(), "Wax"),
            Some(SubsurfaceData { radius: rendering::pass::sss::MAX_RADIUS, color: [1.0, 0.5, 0.1], thickness: 0.004 })
        );
        assert_eq!(from_extras(serde_json::json!({}).as_object().unwrap(), "Plain"), None);
    }
}
