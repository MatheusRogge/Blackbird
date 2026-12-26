//! Camera settings glTF can't express, kept in `extras`: physical exposure on a camera
//! (`blackbird_physical`) and the camera the player renders from on a scene
//! (`blackbird_main_camera`, a node index).

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const PHYSICAL_KEY: &str = "blackbird_physical";
pub const MAIN_CAMERA_KEY: &str = "blackbird_main_camera";
/// Far plane for a camera without `zfar`. The renderer needs a finite far plane for its
/// clusters, while glTF treats a missing `zfar` as infinite.
pub const INFINITE_FAR: f32 = 10_000.0;

/// Exposure settings of a real camera. Shutter speed is in seconds.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhysicalCamera {
    pub aperture: f32,
    pub shutter_speed: f32,
    pub iso: f32,
    /// Depth of field from the aperture; `None` keeps everything sharp (a pinhole), as
    /// exposure-only cameras want.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_of_field: Option<FocusSettings>,
    /// Adapt the exposure to the frame (`Camera::auto_exposure`) instead of using aperture,
    /// shutter and ISO, which then only shape depth of field and motion blur.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub auto_exposure: bool,
    /// EV stops added to the adapted exposure with `auto_exposure`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub exposure_compensation: f32,
}

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}

impl Default for PhysicalCamera {
    /// "Sunny 16": f/16, 1/125 s, ISO 100.
    fn default() -> Self {
        Self { aperture: 16.0, shutter_speed: 1.0 / 125.0, iso: 100.0, depth_of_field: None, auto_exposure: false, exposure_compensation: 0.0 }
    }
}

/// How a physical camera focuses, and how its blur is shaped (`rendering::camera::DepthOfField`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FocusSettings {
    /// Distance in focus (m), unless `autofocus`.
    pub focus_distance: f32,
    /// Focus on the nearest surface at the centre of the screen, easing toward it.
    pub autofocus: bool,
    /// Depth (m) around the focus that stays fully sharp.
    pub focus_range: f32,
    /// Multipliers on the foreground's and the background's blur.
    pub near_blur: f32,
    pub far_blur: f32,
    /// Widest blur, in pixels of a 1080p-tall image (scaled with the output).
    pub max_blur: f32,
}

impl Default for FocusSettings {
    fn default() -> Self {
        Self { focus_distance: 5.0, autofocus: false, focus_range: 0.0, near_blur: 1.0, far_blur: 1.0, max_blur: 32.0 }
    }
}

impl PhysicalCamera {
    pub fn ev100(&self) -> f32 {
        (self.aperture * self.aperture / self.shutter_speed * 100.0 / self.iso).log2()
    }

    /// Linear multiplier from scene luminance (nits) to display values, saturating at the
    /// sensor's maximum luminance (Lagarde & de Rousiers, "Moving Frostbite to PBR").
    pub fn exposure(&self) -> f32 {
        1.0 / (1.2 * self.ev100().exp2())
    }

    /// `Camera::exposure` for this camera: the physical exposure, or with `auto_exposure` the
    /// compensation as a multiplier.
    pub fn camera_exposure(&self) -> f32 {
        if self.auto_exposure { self.exposure_compensation.exp2() } else { self.exposure() }
    }

    /// The renderer's depth of field for this camera, if it has one.
    pub fn depth_of_field(&self) -> Option<rendering::camera::DepthOfField> {
        self.depth_of_field.map(|f| rendering::camera::DepthOfField {
            f_stop: self.aperture,
            focus_distance: f.focus_distance,
            autofocus: f.autofocus,
            focus_range: f.focus_range,
            near_blur: f.near_blur,
            far_blur: f.far_blur,
            max_blur: f.max_blur,
            sensor_height: rendering::camera::FULL_FRAME_SENSOR_HEIGHT,
        })
    }

    pub fn read(camera: &gltf::Camera<'_>) -> Option<Self> {
        let value = extra(camera.extras(), PHYSICAL_KEY)?;
        serde_json::from_value(value).ok()
    }
}

/// Node index of the scene's main camera, if one is marked.
pub fn main_camera(scene: &gltf::Scene<'_>) -> Option<usize> {
    extra(scene.extras(), MAIN_CAMERA_KEY)?.as_u64().map(|idx| idx as usize)
}

fn extra(extras: &gltf::json::Extras, key: &str) -> Option<Value> {
    let raw = extras.as_ref()?;
    match serde_json::from_str::<Value>(raw.get()) {
        Ok(Value::Object(mut map)) => map.remove(key),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sunny_sixteen_is_about_ev15() {
        let camera = PhysicalCamera::default();
        assert!((camera.ev100() - 14.97).abs() < 0.01);
        assert!((camera.exposure() - 1.0 / (1.2 * 32_000.0)).abs() < 1e-7);
    }

    #[test]
    fn reads_physical_settings_and_main_camera_from_extras() {
        let json = r#"{
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0, 1], "extras": { "blackbird_main_camera": 1, "other": true } }],
            "nodes": [{ "camera": 0 }, { "camera": 1 }],
            "cameras": [
                { "type": "perspective", "perspective": { "yfov": 0.8, "znear": 0.1 } },
                { "type": "perspective", "perspective": { "yfov": 0.8, "znear": 0.1 },
                  "extras": { "blackbird_physical": { "aperture": 2.8, "shutter_speed": 0.01, "iso": 400.0 } } }
            ]
        }"#;
        let document = gltf::Gltf::from_slice(json.as_bytes()).unwrap().document;

        let cameras: Vec<_> = document.cameras().map(|c| PhysicalCamera::read(&c)).collect();
        assert_eq!(cameras[0], None);
        assert_eq!(cameras[1], Some(PhysicalCamera { aperture: 2.8, shutter_speed: 0.01, iso: 400.0, ..Default::default() }));
        assert_eq!(main_camera(&document.default_scene().unwrap()), Some(1));
    }

    #[test]
    fn auto_exposure_makes_the_exposure_a_compensation() {
        let camera: PhysicalCamera =
            serde_json::from_str(r#"{ "aperture": 8.0, "shutter_speed": 0.01, "iso": 100.0, "auto_exposure": true, "exposure_compensation": -1.0 }"#).unwrap();
        assert_eq!(camera.camera_exposure(), 0.5);
        let fixed = PhysicalCamera { auto_exposure: false, ..camera };
        assert_eq!(fixed.camera_exposure(), fixed.exposure());
        let json = serde_json::to_value(PhysicalCamera::default()).unwrap();
        assert!(json.get("auto_exposure").is_none() && json.get("exposure_compensation").is_none(), "defaults stay out of files");
    }

    #[test]
    fn focus_settings_fill_in_defaults() {
        let camera: PhysicalCamera = serde_json::from_str(
            r#"{ "aperture": 1.4, "shutter_speed": 0.01, "iso": 800.0, "depth_of_field": { "focus_distance": 3.0, "autofocus": true } }"#,
        )
        .unwrap();
        let focus = camera.depth_of_field.unwrap();
        assert_eq!((focus.focus_distance, focus.autofocus), (3.0, true));
        assert_eq!((focus.focus_range, focus.near_blur, focus.far_blur, focus.max_blur), (0.0, 1.0, 1.0, 32.0));
        let dof = camera.depth_of_field().unwrap();
        assert_eq!((dof.f_stop, dof.autofocus), (1.4, true));
    }
}
