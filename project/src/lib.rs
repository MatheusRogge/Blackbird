use std::{
    io,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const MANIFEST_FILE: &str = "project.json";
/// Pack a production build reads, next to its executable.
pub const PACK_FILE: &str = "data.bbpak";
/// Loose assets a development build reads, next to its executable.
pub const DATA_DIR: &str = "data";
const SCENES_DIR: &str = "scenes";
const ASSETS_DIR: &str = "assets";

#[derive(Error, Debug)]
pub enum ProjectError {
    #[error("{action}: {source}")]
    Io { action: &'static str, source: io::Error },

    #[error("invalid project.json: {0}")]
    Json(#[from] serde_json::Error),

    #[error("project has no default scene; set one in the editor's Project menu")]
    NoDefaultScene,
}

fn io_err(action: &'static str) -> impl FnOnce(io::Error) -> ProjectError {
    move |source| ProjectError::Io { action, source }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraSettings {
    /// World units per second for WASD/QE movement.
    pub move_speed: f32,
    /// Speed multiplier while Shift is held.
    pub fast_multiplier: f32,
    /// Exposure in stops: the camera exposure is `2^exposure_stops`, or with `auto_exposure` the
    /// compensation on top of the adapted exposure.
    pub exposure_stops: f32,
    /// Adapt the exposure to the frame's brightness, except for cameras with physical settings.
    pub auto_exposure: bool,
}

impl CameraSettings {
    pub const MIN_SPEED: f32 = 0.01;
    pub const MAX_SPEED: f32 = 1000.0;

    pub fn exposure(&self) -> f32 {
        self.exposure_stops.exp2()
    }
}

impl Default for CameraSettings {
    fn default() -> Self {
        Self { move_speed: 10.0, fast_multiplier: 4.0, exposure_stops: 0.0, auto_exposure: false }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BuildSettings {
    /// Project-relative assets to ship even though no scene references them.
    pub include: Vec<String>,
}

/// The editor's View menu, restored when the project opens. Editor only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ViewSettings {
    pub grid: bool,
    /// Markers of unselected lights and objects.
    pub gizmos: bool,
    pub animation: bool,
    pub reflections: bool,
    pub ssr: bool,
    pub traced_reflections: bool,
    pub reflection_probe: bool,
    pub ambient_occlusion: bool,
    pub contact_shadows: bool,
    pub particles: bool,
}

impl Default for ViewSettings {
    fn default() -> Self {
        Self {
            grid: true,
            gizmos: true,
            animation: false,
            reflections: true,
            ssr: true,
            traced_reflections: true,
            reflection_probe: true,
            ambient_occlusion: true,
            contact_shadows: true,
            particles: true,
        }
    }
}

pub use engine_core::quality::{QualityPreset, QualityPresets, QualityTier};

/// The tier the project runs at and what each tier sets, tuned per project in the editor and
/// applied by the editor and the player alike.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct QualitySettings {
    pub tier: QualityTier,
    pub presets: QualityPresets,
}

/// How the rendered image is formed, used by the editor and the player alike.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ImageSettings {
    /// Share of the light bloom scatters into the glow around bright things.
    pub bloom_intensity: f32,
    /// Camera motion smears too, not just moving objects.
    pub camera_motion_blur: bool,
    /// Share of a frame the shutter is open (degrees) for cameras without a physical shutter speed.
    pub shutter_angle: f32,
    /// Colour temperature (K) rendered as white; 6500 is neutral, lower cools the image.
    pub white_balance: f32,
    /// Green (−) to magenta (+), −1 … 1.
    pub tint: f32,
    pub saturation: f32,
    /// A power on the tone-mapped image; 1 keeps the tone curve's.
    pub contrast: f32,
    /// Per-channel slope, offset and power on the tone-mapped image (ASC CDL).
    pub gain: [f32; 3],
    pub lift: [f32; 3],
    pub gamma: [f32; 3],
}

impl Default for ImageSettings {
    fn default() -> Self {
        Self {
            bloom_intensity: 0.04,
            camera_motion_blur: false,
            shutter_angle: 180.0,
            white_balance: 6500.0,
            tint: 0.0,
            saturation: 1.0,
            contrast: 1.0,
            gain: [1.0; 3],
            lift: [0.0; 3],
            gamma: [1.0; 3],
        }
    }
}

/// DDGI probe settings, used by the editor and the player alike.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GiSettings {
    /// Share of the previous probe value kept per update; higher is smoother but slower to react.
    pub hysteresis: f32,
    /// How far shading points move along their normal before sampling the probes.
    pub normal_bias: f32,
    /// How far shading points move toward the camera before sampling the probes.
    pub view_bias: f32,
    /// Distance between probes, in world units.
    pub probe_spacing: f32,
    /// A world point probes are aligned to.
    pub grid_anchor: [f32; 3],
    /// Multiplier on indirect diffuse light.
    pub indirect_intensity: f32,
    /// Share of the probes' irradiance their rays' hits reflect again: 0 = a single bounce.
    pub bounce: f32,
    /// Frames between probe updates: fewer converge faster and cost more per frame.
    pub update_interval: u32,
}

impl Default for GiSettings {
    fn default() -> Self {
        Self {
            hysteresis: 0.97,
            normal_bias: 0.2,
            view_bias: 0.1,
            probe_spacing: 5.0,
            grid_anchor: [0.0; 3],
            indirect_intensity: 1.0,
            bounce: 1.0,
            update_interval: 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Project {
    pub name: String,
    pub version: String,
    /// Scene opened with the project, relative to the project dir with `/` separators.
    pub default_scene: Option<String>,
    #[serde(default)]
    pub camera: CameraSettings,
    #[serde(default)]
    pub build: BuildSettings,
    #[serde(default)]
    pub view: ViewSettings,
    #[serde(default)]
    pub gi: GiSettings,
    #[serde(default)]
    pub quality: QualitySettings,
    #[serde(default)]
    pub image: ImageSettings,
}

impl Project {
    pub fn create(dir: &Path, name: &str) -> Result<Self, ProjectError> {
        std::fs::create_dir_all(dir.join(SCENES_DIR)).map_err(io_err("creating scenes dir"))?;
        std::fs::create_dir_all(Self::textures_dir(dir)).map_err(io_err("creating assets/textures dir"))?;
        std::fs::create_dir_all(Self::models_dir(dir)).map_err(io_err("creating assets/models dir"))?;

        let project = Self {
            name: name.to_string(),
            version: "0.1.0".to_string(),
            default_scene: None,
            camera: CameraSettings::default(),
            build: BuildSettings::default(),
            view: ViewSettings::default(),
            gi: GiSettings::default(),
            quality: QualitySettings::default(),
            image: ImageSettings::default(),
        };
        project.save(dir)?;
        Ok(project)
    }

    pub fn load(dir: &Path) -> Result<Self, ProjectError> {
        let bytes = std::fs::read(dir.join(MANIFEST_FILE)).map_err(io_err("reading project.json"))?;
        Self::parse(&bytes)
    }

    pub fn parse(bytes: &[u8]) -> Result<Self, ProjectError> {
        Ok(serde_json::from_slice(bytes)?)
    }

    pub fn save(&self, dir: &Path) -> Result<(), ProjectError> {
        let json = serde_json::to_string_pretty(self)?;
        // Write then rename, so a failed write never leaves a truncated project.json.
        let path = dir.join(MANIFEST_FILE);
        let tmp = path.with_added_extension("tmp");
        std::fs::write(&tmp, json).map_err(io_err("writing project.json"))?;
        std::fs::rename(&tmp, &path).map_err(io_err("replacing project.json"))
    }

    /// Assets a build starts its dependency walk from.
    pub fn build_roots(&self) -> Result<Vec<String>, ProjectError> {
        let scene = self.default_scene.clone().ok_or(ProjectError::NoDefaultScene)?;
        let mut roots = vec![MANIFEST_FILE.to_string(), scene];
        roots.extend(self.build.include.iter().cloned());
        Ok(roots)
    }

    /// File-name-safe form of the project name, for build outputs.
    pub fn slug(&self) -> String {
        let slug: String = self
            .name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .collect();
        if slug.is_empty() { "game".to_string() } else { slug }
    }

    pub fn scenes_dir(dir: &Path) -> PathBuf {
        dir.join(SCENES_DIR)
    }

    pub fn models_dir(dir: &Path) -> PathBuf {
        dir.join(ASSETS_DIR).join("models")
    }

    pub fn textures_dir(dir: &Path) -> PathBuf {
        dir.join(ASSETS_DIR).join("textures")
    }

    pub fn default_scene_path(&self, project_dir: &Path) -> Option<PathBuf> {
        self.default_scene.as_ref().map(|s| project_dir.join(s))
    }

    /// `path` relative to the project dir in the form stored in `default_scene`,
    /// or `None` if it lies outside the project.
    pub fn relative_path(project_dir: &Path, path: &Path) -> Option<String> {
        let rel = path.strip_prefix(project_dir).ok()?;
        let parts: Option<Vec<&str>> = rel.components().map(|c| c.as_os_str().to_str()).collect();
        Some(parts?.join("/"))
    }

    /// Every `.gltf`/`.glb` in the scenes dir, as project-relative paths, sorted.
    pub fn list_scenes(project_dir: &Path) -> Vec<String> {
        let Ok(entries) = std::fs::read_dir(Self::scenes_dir(project_dir)) else {
            return Vec::new();
        };
        let mut scenes: Vec<String> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gltf") || e.eq_ignore_ascii_case("glb")))
            .filter_map(|p| Self::relative_path(project_dir, &p))
            .collect();
        scenes.sort();
        scenes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn older_manifests_get_default_view_and_gi() {
        let project = Project::parse(br#"{"name": "old", "version": "0.1.0", "default_scene": null}"#).unwrap();
        assert_eq!(project.view, ViewSettings::default());
        assert_eq!(project.gi, GiSettings::default());
        assert_eq!(project.quality, QualitySettings::default());
    }

    #[test]
    fn view_and_gi_round_trip() {
        let mut project = Project::parse(br#"{"name": "p", "version": "0.1.0", "default_scene": null}"#).unwrap();
        project.view.grid = false;
        project.view.gizmos = false;
        project.gi.probe_spacing = 2.5;
        project.quality.tier = QualityTier::Low;
        project.quality.presets.low.shadow_page_budget = 8;
        let json = serde_json::to_vec(&project).unwrap();
        assert!(String::from_utf8_lossy(&json).contains(r#""tier":"low""#));
        assert_eq!(Project::parse(&json).unwrap(), project);
    }

    #[test]
    fn save_replaces_the_manifest_and_leaves_no_temp_file() {
        let dir = std::env::temp_dir().join(format!("blackbird-project-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut project = Project::parse(br#"{"name": "p", "version": "0.1.0", "default_scene": null}"#).unwrap();
        project.save(&dir).unwrap();
        project.name = "renamed".into();
        project.save(&dir).unwrap();
        assert_eq!(Project::load(&dir).unwrap().name, "renamed");
        assert!(!dir.join(MANIFEST_FILE).with_added_extension("tmp").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn partial_presets_fill_in_the_built_in_values() {
        let json = br#"{"name": "p", "version": "0.1.0", "default_scene": null,
            "quality": {"tier": "medium", "presets": {"low": {"shadow_page_budget": 4}}}}"#;
        let quality = Project::parse(json).unwrap().quality;
        assert_eq!(quality.tier, QualityTier::Medium);
        assert_eq!(quality.presets.low.shadow_page_budget, 4);
        assert_eq!(quality.presets.medium, QualityPreset::defaults(QualityTier::Medium));
    }
}
