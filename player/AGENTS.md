# player

Standalone runtime for an editor project: boots `project.json`, streams the default scene, spawns its lights and makes sure there's a camera with the project's exposure. It is normally built by `build_tool`, not by hand.

## Content modes (decided at compile time by `build.rs`)
`build.rs` reads `BLACKBIRD_ASSET_MANIFEST` / `BLACKBIRD_PACK_ID` and writes `OUT_DIR/assets.rs` via `assets::codegen`: `paths::*` consts, `ASSETS: &[StaticAsset]`, `PACK_ID`. `Content::CURRENT` follows from that:

| Mode | When | Assets from |
|------|------|-------------|
| `Pack` | `PACK_ID` set (production) | `data.bbpak` beside the exe. Refused unless its content id matches `PACK_ID`. |
| `Loose` | manifest but no pack (development) | `data/` beside the exe. Loads outside the manifest log a warning. |
| `Unbound` | no manifest (`cargo run -p player -- <project-dir>`) | the project dir given as the first argument |

## Features
- `dev` (default): `engine/debug` (frame timing overlay, also on F1), log file at `<exe dir>/logs/player.log`, `dev_tools.rs`: Dev Tools window (F1) with build/asset/scene info and a log console, and a free camera (F2; WASD + LMB look).
- `production`: `log/release_max_level_warn`. With `dev` off there is no egui and no dev tools. Warnings and errors go to stderr and `<exe dir>/logs/player.log` (stderr only if that can't be created, e.g. an unwritable install folder). The Windows subsystem is GUI (no console), so both flavours route panics (a panic hook) and the error `main` returns through the logger, into the file.

Profiles live in the workspace `Cargo.toml`: `development` (dev, opt-level 1) and `production` (release + `panic = "abort"`, fat LTO, stripped).

## Gotchas
- Shaders are built into the `pbr` crate, as in the editor.
- Cameras without a glTF `aspectRatio` (and the fallback camera) follow the window aspect. Every scene camera is kept: the renderer draws from the active one, the scene's main camera (`extras.blackbird_main_camera`) to begin with, and clips with a `blackbird_active_camera` track cut between them. F2's free camera takes over the active camera. Cameras with physical settings keep their own exposure; the rest get the project's.
- The scene's lights come from `engine::gltf::lights::read_lights`. Scene cameras come from `GltfScene` (node transforms). The fallback camera sits at (0, 2, 8) looking at the origin.
- The editor's objects (`engine::gltf::objects`): shapes spawn with the scene, placed models load as their own assets (URI resolved against the scene path, each path once for all its placements, which then share its built meshes and textures) and stream in through a `GltfScene::with_root(object matrix)` each, their cameras dropped. The scene and models load nearest the active camera's eye first, with its view direction and the tick's delta for velocity prediction (`GltfScene::set_cell`; the player start, without a direction, before any camera exists). The scene keeps at most the project's quality tier's `streaming_memory_mb` of geometry and textures loaded (set when the scene loads), unloading the cells farthest from the camera past it (`GltfScene::with_budget`), with HLODs standing in for far and still-loading cells (`GltfScene::with_hlods`), switching at the last frame's height (`GltfScene::set_view_height`), so it can stay "streaming" in the dev status. If the scene has a player start, `ensure_camera` replaces every camera with one at its eye height (60° fov) facing its heading, driven by `Walker`: `PlayerController` WASD + `CameraController` first-person LMB look, height held at the start's eye level (no collision or gravity yet). In dev builds F2's free camera takes over that same camera while on.
