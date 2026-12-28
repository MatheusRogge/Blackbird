# pbr

`RenderGraphPBRBuilder`: wires `rendering`'s passes into the full 3D pipeline (deferred PBR, DDGI, VSM, SSR, traced reflections, TAA) and owns the WGSL shaders those passes take. The pass order and what each pass reads and writes are in `rendering/AGENTS.md` (PBR pipeline). Reached through `engine::pbr` (feature `window`).

It is its own crate so a shader edit only recompiles `pbr`, `engine` and the binaries, not `rendering`. Shaders that belong to one pass and never change with the pipeline (`taa.wgsl`, `mipmap.wgsl`, `skinning.wgsl`, …) stay embedded in `rendering`.

```rust
let graph = RenderGraphPBRBuilder::new().with_debug_flags(flags); // flags: Arc<RwLock<RenderDebugFlags>>, optional
WindowedApplication::new(graph)
```

## Shaders (`shaders/`)
Each one is `include_str!`'d where `build` creates its pass, so they are part of the binary.

- Shared structs, constants and pure helpers come from `rendering/src/wgsl/` through `#import <module>` lines (see `rendering/AGENTS.md`, Gotchas). Editing a module recompiles `rendering`. `tests/shaders.rs` validates every shader with naga after expansion.
- `lighting.wgsl` is also the forward shader for blended meshes: the `transparent` pass reuses the same `ShaderAsset` with its `vs_forward` / `fs_forward` / `fs_background` / `fs_scene_copy` / `fs_scene_downsample` entry points, so there is no separate transparent shader. The `reflection_probe` and `particles` passes reuse it too (`vs_probe` / `fs_probe_depth` / `fs_probe` / `vs_probe_sky` / `fs_probe_sky`), and so does `water` (`vs_water` / `fs_water`); the probe prefilter shader lives in `rendering/src/pass/reflection_probe.wgsl`.
- Struct layouts and constants in WGSL must match the Rust `#[repr(C)]` structs and `const`s in `rendering/src/pass/*` (e.g. `PROBES_PER_ROW = 30`, `PROBES_PER_COL = 116`, `PROBE_CASCADES = 4`, `ProbeGridParams` / `ProbeCascade`, `ClusterParams`, `ShadowParams`, `DebugFlagsGpu`). Change both sides together.
- Bind group/binding indices are defined in the Rust pass that owns the pipeline. Look there before you renumber anything.
