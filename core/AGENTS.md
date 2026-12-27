# core (`engine_core`)

Engine-agnostic primitives shared by every other crate. No GPU, windowing or threading code. Dependencies: `slotmap`, `downcast-rs`, `ultraviolet`, `serde` behind the `serde` feature (enabled by `project`).

## Modules

### `entity`
- `EntityKey`: a `slotmap` key. Generational, so stale keys return `None`.
- `trait Entity: Any + Downcast + Send + Sync + 'static { fn tick(&mut self, delta: f32) {} }`
- `trait Controllable: Entity { fn translate(&mut self, Vec3); fn forward(&self) -> Vec3; fn right(&self) -> Vec3 }`. Defaults are -Z forward and +X right. Used by `engine::player_controller::PlayerController`.

### `world`
`World` is a heterogeneous store, `SlotMap<EntityKey, Box<dyn Entity>>`. It is not an ECS: each entity is one concrete type, and queries downcast by type.

| Method | Notes |
|--------|-------|
| `add_entity<E>(E) -> EntityKey` | |
| `get_entity<E>(key) -> Option<&E>` / `get_entity_mut` | `None` if the key is missing **or** the type doesn't match |
| `get_entities<E>() -> Vec<&E>` / `get_entities_mut` | Linear scan over all entities. Allocates a `Vec`. |
| `get_entity_handles<E>() -> Vec<EntityHandle<E>>` | `{ id, entity }` pairs. Use this when you need keys (e.g. GPU caches keyed by `EntityKey`). |
| `tick_all(delta)` | Calls `Entity::tick` on everything |
| `remove_entity(key) -> bool`, `clear()` | |

Iteration order is slotmap order, not insertion order guaranteed across removals. Code that takes "the first camera" (`get_entities::<Camera>().first()`) depends on this.

### `animation`
Keyframe math with no knowledge of entities. `Curve { components (1–4), rotation, keys }` with `Key { time, value: [f32; 4], interpolation, in_tangent, out_tangent }`; `sample(t)` holds the end keys outside the range. `Interpolation` (set on the earlier key of a segment): `Step`, `Linear` (slerp for rotation curves), `Smooth` (Hermite with Catmull-Rom tangents), `EaseIn` / `EaseOut` / `EaseInOut` (cubic), `Cubic` (Hermite with the keys' own tangents in value per second, like glTF CUBICSPLINE). Rotation curves are normalized after every non-step blend. `Clip<T> { name, tracks: Vec<(T, Curve)>, wrap: Loop | Once }` (`duration`, `local_time(elapsed)`, `sample(t)`), `Playback { elapsed, speed, playing }` (`advance(delta)`).

### `profiling`
`let _s = scope("name");` adds the time until the guard drops to the calling thread's per-name totals (summed over repeated uses); `take_scopes()` drains them as `(name, ms)` in first-use order. The render graph drains them after each pass (`PassStats::scopes`), before its passes and after `Renderer::render` (`FrameStats::render_scopes`); the windowed game thread after each tick (`game_scopes`). A scope on a thread nobody drains just keeps summing.

### `quality`
- `QualityTier` (Low / Medium / High / Ultra, `ALL`, `label`, `from_name`), `QualityPreset` (the values a tier sets: SSR, traced reflections, reflection probe, AO, contact shadows, shadow mask, TAA, bloom, motion blur, subsurface scattering, parallax relief (off on Low), shadow-mask light count, shadow page budget, DDGI update interval, render scale (%), DDGI rays per probe, max shadowed lights, max emissive-mesh lights, skinned BVH triangles re-posed per frame, streaming memory in MiB (1024 / 1536 / 2048 / 3072, which only the player reads: `GltfScene::with_budget`), optional streaming levels (1 / 2 / 3 / 3: how many of the high / medium / low priorities nodes mark load, `GltfScene::with_lowest_priority`), sun shadow distance in metres (150 / 200 / 300 / 400: `shadow`'s sharp cascades end there and a cached far cascade takes over); `defaults(tier)` is the built-in table, Low = GTX 970 at 1080p60), `QualityPresets { low, medium, high, ultra }` (`get` / `get_mut`). Here so `project` (saves them) and `rendering` (`RenderDebugFlags::set_quality` applies them) share one definition without depending on each other. With `serde`, saved presets missing a field take Ultra's value and a missing tier its defaults.

### `input`
- `InputEvent`: keys (`Key` enum: named keys + `Scancode(u32)`), text, modifiers, mouse buttons/move/scroll, cursor left, focus, scale factor, `FileDrop(PathBuf)`.
- `InputBuffer`: an unbounded FIFO. `push` adds to the front, `pop` takes the oldest. The windowed game loop `clear`s it at the start of each tick, dropping what no plugin handled.

Consumers drain with `std::iter::from_fn(|| input.pop())` and **re-push the events they didn't handle** (see `PlayerController`, `CameraController`). Re-push them in their original (oldest-first) order. `push` adds to the front, so reversing them would flip the queue for the next consumer. Any new input consumer must follow the same pattern, or it will starve consumers that run after it.

WASD arrives as `Key::Scancode(17/31/30/32)`, which are PC set-1 scancodes from winit.

## Gotchas
- `engine/src/{entity,input,world}.rs` are orphaned copies of these modules (not declared in `engine/src/lib.rs`). This crate is the source of truth. Don't edit the copies, delete them.
- Adding an `InputEvent` variant requires updating the exhaustive match in `ui/src/renderer.rs` and the winit translation in `engine/src/windowed.rs`.
