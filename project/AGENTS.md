# project

The `project.json` manifest shared by `editor`, `player` and `build_tool`. Depends on `serde` and `engine_core` (feature `serde`, for the quality preset types).

```rust
Project { name, version, default_scene: Option<String>, camera: CameraSettings, build: BuildSettings, view: ViewSettings, gi: GiSettings, quality: QualitySettings, image: ImageSettings }
Project::create(dir, name) / load(dir) / save(dir) / parse(&[u8])
Project::build_roots() -> Result<Vec<String>, ProjectError>   // project.json + default scene + build.include
Project::relative_path(project_dir, path) / list_scenes(project_dir)
ImageSettings { bloom_intensity, white_balance, tint, saturation, contrast, gain, lift, gamma, camera_motion_blur, shutter_angle }   // image formation (bloom, the tone-mapping LUT's grading, motion blur's shutter), editor and player
CameraSettings { move_speed, fast_multiplier, exposure_stops, auto_exposure }   // exposure() = 2^stops: the exposure, or with auto_exposure the compensation
BuildSettings { include: Vec<String> }
ViewSettings { grid, gizmos, animation, reflections, ssr, traced_reflections, reflection_probe, ambient_occlusion, contact_shadows, particles }   // editor View menu
GiSettings { hysteresis, normal_bias, view_bias, probe_spacing, grid_anchor, indirect_intensity, bounce, update_interval }   // DDGI, editor and player
QualitySettings { tier: QualityTier, presets: QualityPresets }   // engine_core::quality, re-exported; editor and player
QualityPresets { low, medium, high, ultra: QualityPreset }   // each QualityPreset: the values its tier sets
```

- Every project path is relative to the project dir with `/` separators. That matches the logical paths used by `assets` manifests and packs, so a project path can be loaded unchanged from loose files or a `.bbpak`.
- `camera`, `build`, `view`, `gi`, `quality` and `image` are `#[serde(default)]`, so older manifests still load. Add new sections the same way.
- `build.include` lists assets the game loads by path at runtime that no scene references. Everything else ships only if a root reaches it through resolver dependencies.
- `view` is only read by the editor. `gi` is applied by both the editor and the player, so a build lights the scene with the GI settings it was tuned with. Its defaults match `RenderDebugFlags`'.
- `quality.tier` is the tier the project runs at and `quality.presets` what each tier sets, tuned per project in the editor (View ▸ Quality ▸ Edit Presets…). Missing tiers take `QualityPreset::defaults(tier)` and missing fields Ultra's, so older manifests load. The editor applies the presets and tier on open and then the saved `view` / `gi` values over them (they mirror what the flags were when saved); the player applies `gi` and then the tier, so the tier picks the DDGI update interval in builds.
