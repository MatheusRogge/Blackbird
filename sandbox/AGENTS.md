# sandbox

Demo binaries and the **canonical location of the PBR WGSL shaders**. Depends on `engine` with `full, debug` and `rendering` with `rendering_2d`.

## Binaries

| Bin | Source | What it shows |
|-----|--------|---------------|
| `sandbox` | `src/main.rs` | Full PBR/DDGI pipeline. Async-loads a glTF (absolute path hard-coded per OS; edit it locally), spawns a `Camera` + `SkyLight`, WASD (`PlayerController`) + mouse look (`CameraController`), streams the scene with `GltfScene::load_batch(world, 10)`. |
| `capture` | `src/bin/capture.rs` | Headless screenshot tool: loads a glTF like the player (lights, all meshes, the editor's objects (shapes, placed models), every scene camera, drawn from the active one (the main camera, then animated cuts), or a camera at the player start; `--eye` / `--target` / `--exposure` / `--move` act on the active camera), renders `--frames` frames (default 400, so GI converges; the world ticks and scene animations advance 1/60 s per frame, so `--frames` also picks the animation time) with `Renderer::new_headless`, writes a PNG. `capture <asset-root> <scene> <out.png> [--size WxH] [--frames N] [--eye x,y,z] [--target x,y,z] [--exposure E] [--auto-exposure] [--focus D] [--f-stop N] [--focus-range M] [--near-blur X] [--far-blur X] [--max-blur PX] [--autofocus] [--no-motion-blur] [--camera-motion-blur] [--shutter-angle D] [--no-subsurface] [--no-bloom] [--bloom-intensity X] [--white-balance K] [--tint T] [--saturation S] [--contrast C] [--look base\|punchy\|golden] [--quality low\|medium\|high\|ultra] [--no-specular\|--no-reflections\|--no-ssr\|--no-reflection-probe\|--no-emissive-lights\|--no-indirect\|--no-direct\|--no-shadows\|--no-particles\|--no-ao\|--no-contact-shadows\|--no-shadow-mask\|--no-traced-reflections\|--no-taa] [--view lit\|albedo\|normal\|material\|emissive\|ao\|indirect\|ssr\|reflections\|reflection-sources\|shadows\|shadow-detail] [--gi-intensity X] [--gi-bounce X] [--gi-spacing X] [--gi-hysteresis X] [--gi-interval N] [--gi-rays N] [--render-scale P] [--shadowed-lights N] [--reloads N] [--burst N] [--point x,y,z,I[,r]] [--move dx,dy,dz] [--turn D] [--move-frames N] [--hold N] [--sequence] [--no-animation] [--stats]`. `--move` / `--turn` move the camera (metres, degrees left) every frame for `--move-frames` frames before the end (and before `--hold`), so motion artifacts show; compare against a still capture at the final pose with the same `--frames` (GI is still converging at 60 frames). `--hold N` keeps the camera still for the last N frames after the move (things that should settle once the camera stops). `--sequence` also writes every frame from the start of the move as `<out>_<frame>.png`; `--no-animation` keeps scene animations (the flickering lamps) still, so frames compare. `--stats` prints per-pass timings every frame, the geometry arena's occupancy, and draws / meshes for the instanced passes. The world is ticked 1/60 s per frame, so particle simulation is repeatable (the draw list's order isn't, so additive particle results can differ in the last bits). `--burst N` makes every emitter burst N particles on the second frame. `--quality T` applies a `QualityTier`'s knobs where it appears (options after it override them), for comparing tiers with `--stats`. Under WSL the only Vulkan device is usually llvmpipe (CPU), so GPU-heavy passes cost far more here than on real hardware; compare passes relative to each other. `--reloads N` unloads and reloads the scene N times first, in the same `World`, to reproduce editor hot-reload bugs. The editor's Camera ▸ Copy View as Capture Args copies `--eye … --target … --exposure …` for its current view, to render exactly what is on screen there. **On the host GPU from WSL:** `cargo build --target x86_64-pc-windows-gnu -p sandbox --bin capture` (needs mingw-w64), then run `target/x86_64-pc-windows-gnu/debug/capture.exe` from inside the WSL tree with a Windows asset root (`'F:\…'`) and output path (`$(wslpath -w out.png)`). |
| `sprites` | `src/bin/sprites.rs` | 2D path: `SpriteRenderGraphBuilder`, `Camera2D`, procedurally generated `SpriteTexture`s, z-ordering, rotation. |

Run with `cargo run -p sandbox` or `cargo run -p sandbox --bin sprites`.

## Pattern to copy for a new demo
```rust
struct Game { /* state */ }
impl Plugin for Game {
    fn setup(&mut self, engine: &mut Engine) -> Result<(), EnginePluginError> { /* spawn entities */ Ok(()) }
    fn tick(&mut self, engine: &mut Engine, delta: f32) { /* poll AssetLoadHandle, controllers */ }
}
WindowedApplication::new(builder).add_plugin(Game::default()).run()?;
```
