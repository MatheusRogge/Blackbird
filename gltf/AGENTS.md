# gltf

glTF 2.0 / GLB support. Converts documents into `rendering` entities in an `engine_core::World`. `src/lib.rs` handles loading and scenes, `src/lights.rs` handles scene lights, `src/objects.rs` the editor's placed objects. Wraps the upstream `gltf` crate (same name, so it's referenced as `::gltf` inside).

Depends on `assets`, `engine_core`, `rendering`, plus `image`, `rayon`, `urlencoding` and `serde_json`.

## API

```rust
pub struct GLTFAsset { pub document: gltf::Document, pub buffers: Vec<buffer::Data>, pub images: Vec<image::Data> }
impl Asset for GLTFAsset {}

pub struct GLTFAssetResolver;            // AssetResolver<Asset = GLTFAsset>, reports buffer/image URIs and placed-model URIs as dependencies
pub enum GLTFAssetError { Asset, DocumentError, Image }   // Asset passes through, others -> AssetError::Other
gltf::external_uri(uri) -> Option<Cow<str>>   // percent-decoded relative URI, None for data: URIs

pub struct GltfScene;
GltfScene::new(Arc<GLTFAsset>)
scene.with_root(DMat4) -> GltfScene       // place the whole scene under a transform (a placed model)
scene.load_batch(&mut World, count) -> bool   // true while more mesh nodes remain; spawns only nodes whose meshes the gltf_build thread has built
                                              // each glTF mesh is built once and cloned per node, so nodes share geometry (instanced draws)
scene.set_focus(DVec3)                    // load the remaining nodes nearest this point first (by streaming cell)
scene.is_complete() -> bool
scene.node_entities() -> &HashMap<usize, Vec<EntityKey>>   // glTF node index → its mesh entities
scene.node_emitters() -> &HashMap<usize, EntityKey>        // glTF node index → its ParticleEmitter
gltf::local_matrix(&node) -> Mat4             // node transform relative to its parent
```

`engine::register_asset_resolvers` registers the resolver for `"gltf"` and `"glb"`. The resolver eagerly imports all buffers and images. External URIs go through `LoadContext::read_relative`, so packs work. Images are read and decoded on rayon's pool (Osaka's 93 PNGs: 0.3 → 0.1 s on 4 cores), always to RGBA8. Don't go back to `gltf::import_buffers`/`import_images`: they read the filesystem directly.

### `camera.rs`
Camera settings in `extras`: `PhysicalCamera { aperture, shutter_speed (s), iso, depth_of_field: Option<FocusSettings> }` under a camera's `blackbird_physical` (`ev100()`, `exposure() = 1 / (1.2 · 2^EV100)`; `FocusSettings { focus_distance (m), autofocus, focus_range (m), near_blur, far_blur, max_blur (px at 1080p) }`, missing fields defaulted, turns on depth of field from the aperture: `depth_of_field()` is the renderer's `DepthOfField`, which `GltfScene` puts on the spawned `Camera`; older files without it stay sharp), and the main camera's node index under the default scene's `blackbird_main_camera`. The editor writes both in `editor/src/export.rs`.

### `lights.rs`
`LightData` (serde, tagged `type`: sky/point/spot/area) in physical units. `read_lights(doc)` returns `KHR_lights_punctual` node lights (world position/direction, missing `range` → cutoff radius; point/spot `source_radius` from the light's own `extras.blackbird_source_radius` (`SOURCE_RADIUS_KEY`), default 0) plus area lights from root `extras.blackbird_lights`. `LightData::spawn(world)` and `apply(world, key)` create and update the matching `rendering::light` entity. The editor writes lights back in `editor/src/lights.rs`. Keep both sides of the format in step.

### `animation.rs`
Keyframe animation (plan item 10). Two sources, both turned into `engine_core::animation::Clip<Target>`s by `load_clips` when `GltfScene::new` runs:
- **Standard glTF `animations`**: translation / rotation / scale channels (STEP, LINEAR, CUBICSPLINE; morph weights are skipped). The `gltf` crate can't parse `KHR_animation_pointer` (it requires `target.node`), so nothing else is read from them.
- **Root `extras.blackbird_animations`** (`EXTRAS_KEY`, `ClipData`): `{ name, loop (true), autoplay (true), speed (1), animation (optional standard animation index whose channels the clip also plays), tracks: [{ pointer, keys: [{ time, value (number or array), interpolation (step / linear / smooth / ease_in / ease_out / ease_in_out / cubic, default linear), in_tangent, out_tangent }] }] }`. Keys are inline JSON, so the editor can write them without buffers. Pointers follow `KHR_animation_pointer` paths (`Target::parse` / `pointer`): `/nodes/{i}/translation|rotation|scale`, `/materials/{i}/emissiveFactor`, `/materials/{i}/extensions/KHR_materials_emissive_strength/emissiveStrength`, `/extensions/KHR_lights_punctual/lights/{i}/intensity|color`, `/extras/blackbird_lights/{i}/intensity|color`, `/nodes/{i}/extras/blackbird_particles/{spawn_rate|lifetime|size|velocity|turbulence|color|opacity}`, `/cameras/{i}/perspective/yfov` (radians, written to the `Camera` of every node showing that camera), `/extras/blackbird_active_camera` (`Target::ActiveCamera`, `ACTIVE_CAMERA_KEY`: a camera node index, always sampled as step keys, setting `Camera::active` on that node's camera and clearing it on the others: camera cuts; a node without a camera keeps the current one). Unknown pointers are skipped.
- Standard animations no clip includes become their own looping, autoplaying clip. A clip's own track on a node property overrides the included standard channel for that property (`build_clips`), which is how the editor saves edited glTF channels. `standard_tracks` is public for the editor.

`GltfScene::animate(world, delta)` (game thread, every tick) advances playing clips and writes the sampled values as absolute values: material targets into every mesh entity using that material (`load_batch` records them), light targets into the entities handed over by `bind_lights` (`read_lights` order: punctual lights by their node's light index, `extras` lights by position), particle targets into the node's `ParticleEmitter`. Node transforms are kept per animated node (`Trs`); after a frame that moved one, the default scene is walked again and every node at or under an animated one gets its meshes', emitter's, camera's and punctual light's transforms re-derived. Clips that aren't playing and haven't moved are not applied. `clips()` / `clips_mut()` expose them (playback control). Sandbox, player (scene and placed models) and capture call `animate` and `bind_lights`. For the editor's preview: `set_clip_data(&[ClipData])` rebuilds the clips (`build_clips`), `set_light_bindings(punctual, area, nodes)` maps light indices (and the nodes punctual lights follow) to entities directly, `pose(world, clip, time)` applies one clip at a time without advancing anything, `pose_all(world, elapsed)` applies every clip as if all started together `elapsed` seconds ago (each at its own speed, wrapping or holding at its end), and `reset_animation(world)` writes back every material / light / particle value animation overwrote since the last reset (recorded on first write in `originals`) and puts animated nodes back at their glTF transforms.

### `wet.rs`
Rain on materials: a material's `extras.blackbird_wetness { wetness, streaks }` (`WETNESS_KEY`) and `extras.blackbird_rain_ripples { density, speed, radius, strength }` (`RIPPLES_KEY`) become `MaterialFactors::wet` (`rendering::mesh::Wet`, rendered by `gbuffer`); invalid ones are logged and left dry. The scene-level `extras.blackbird_weather` is `weather.rs`'s.

### `weather.rs`
Root `extras.blackbird_weather` (`EXTRAS_KEY`): only its `fog { density, height_falloff (default 0), height (default 0), color (default black) }` is read (`read_fog`), and `GltfScene`'s first `load_batch` spawns it as a `rendering::fog::HeightFog` (a placed model's fog too; the renderer uses the first). `rain`, `wind` and `wetness` are not read: rain is authored as particle emitters and wetness per material.

### `subsurface.rs`
A material's `extras.blackbird_subsurface { radius (m), color (default skin's (1, 0.37, 0.3)), thickness (m, default 0: no light through from behind) }` (`EXTRAS_KEY`; no ratified glTF extension covers it) becomes `MaterialFactors::subsurface_radius` / `subsurface_color` / `subsurface_thickness` (radius capped at `rendering::pass::sss::MAX_RADIUS`), scattered by the `sss` pass. Invalid ones are logged and ignored.

### `hair.rs`
A material's `extras.blackbird_hair { direction (radians from the tangent toward the bitangent, default π/2: along the texture's V, as hair cards are laid out), shift (cuticle tilt in radians, default 0.035, clamped to `MAX_SHIFT` 0.2) }` (`EXTRAS_KEY`) becomes `MaterialFactors::hair` (`rendering::mesh::Hair`), shaded as strands (`SHADING_HAIR`). The color is the base color, the roughness the strands'. Cards should be `MASK` and double-sided. Invalid ones are logged and ignored.

### `particles.rs`
`ParticleData` (serde): a node's `extras.blackbird_particles` (`EXTRAS_KEY`): `shape` (`box` with `half_extents` and optional `shear_along` direction, or `sphere` with `radius`), `count`, `spawn_rate`, `lifetime` / `size` ranges, `velocity`, `turbulence`, `color`, `opacity`, `blend` (only `additive`), `lighting` (`lit` / `unlit`), `visible_in_light_only`, `collision` (`none` / `settle` / `kill` / `splash`; also read as `collide`, with `depth` for `kill`, as Osaka writes it), `render` (`disc` / `streak` / `splash`), `stretch` (seconds of motion a streak spans), `follow_camera`; unknown keys (`notes`) are ignored, an invalid object is logged and skipped. `ParticleData::read(node)`, `emitter(transform, seed)` → `rendering::particles::ParticleEmitter` (shear becomes XZ per unit Y, ranges are sorted). The editor keeps these extras on save because it never rewrites node `extras`.

### `objects.rs`
Objects the editor places besides glTF nodes, as root `extras.blackbird_objects` (`EXTRAS_KEY`): a list of `SceneObject { name, translation, rotation ([x, y, z, w]), scale, kind }` (serde; `kind` flattened, tagged `type`):
- `shape` (`Shape`: cube / sphere / plane / cylinder, unit-sized and centered, the plane in XZ facing +Y, plus a `ShapeMaterial`). Geometry isn't stored: `Shape::mesh(&material)` generates it (counter-clockwise outward triangles, UVs and tangents; unit-tested), so player and editor build the same mesh.
- `model { uri }`: another glTF file's default scene placed under the object's transform, URI relative to the scene file like a buffer. The resolver reports these URIs as dependencies, so `collect` ships each model and, transitively, its buffers and images. One level: a placed model's own objects aren't loaded.
- `player_start`: where the player stands (feet) and faces (local −Z heading); `PLAYER_EYE_HEIGHT` (1.7 m) above it.

`read_objects(doc)`, `SceneObject::matrix()`, `objects::trs`. The editor writes them in `editor/src/export.rs`; the player and `capture` spawn them. Keep both sides in step.

## Scene loading
`GltfScene` spreads the work across frames so a large scene doesn't stall the game thread:
1. On the first `load_batch`, every node with `blackbird_particles` becomes a `ParticleEmitter` at its world transform (× the root; seeded by node index), and every perspective camera node in the scene becomes a `rendering::camera::Camera` at the node's world transform, looking down its −Z with +Y up. A missing aspect ratio follows the viewport, a missing `zfar` becomes `camera::INFINITE_FAR`, and exposure comes from the camera's physical settings (else 1). `node_cameras()` maps node index → camera entity, and `main_camera()` resolves the scene's marked camera, which starts `active`.
2. `GltfScene::new` walks the default scene (or the first scene, or every root node if there are no scenes) depth-first and records each node that has a mesh, together with its **world matrix** (parent × local).
3. `GltfScene::new` also starts a `gltf_build` thread (`spawn_builder`, a plain `std::thread`: a panic in `rayon::spawn` aborts) that builds each glTF mesh's primitives once, in the order of those nodes, and sends them back over an mpsc channel; it stops when the scene is dropped. Each `load_batch` spawns up to `count` of the nodes, in order, stopping at the first whose mesh isn't built yet, so the game thread only clones built meshes into entities. **Each primitive becomes one `rendering::mesh::Mesh` entity** with `transform` set to the node's world matrix. Vertices stay in mesh-local space. A mesh used by several nodes is created once per node. A loop like `while scene.load_batch(..) {}` spins until the thread catches up. `set_focus(eye)` stable-sorts the nodes still to come by Chebyshev distance between their streaming cell (`rendering::origin::cell_of`, 128 m in XZ, from the node's world translation × the root) and `eye`'s, and reorders the thread's queue (`build_queue`, a `Mutex<VecDeque>` it pops from) to match; it does nothing until `eye` enters another cell. Without it, nodes load in glTF order. The player focuses each scene on the active camera (the player start before one exists).

Primitive conversion (`build_mesh_primitives`):
- Reads positions (a primitive without them is skipped), normals, `COLOR_0`, `TEXCOORD_0`, tangents. Missing attributes get defaults: color white, normal zero, tangent `+X`.
- `JOINTS_0` / `WEIGHTS_0` become `Mesh::skin` (weights normalized to sum to 1, `skin_weights`; a vertex without any follows its first joint), kept only on nodes that have a skin. `GltfScene::new` reads every skin's joints and inverse bind matrices (`SkinData`). A skinned entity's `transform` stays identity (glTF ignores a skinned mesh's node transform) and its `joint_matrices` start at the rest pose (× the root); node world transforms are composed in f64 (`visit_scene`, `update_transforms`), so a scene placed far from the world's origin keeps its precision; `animate` / `pose` refresh them on the same walk that re-derives node transforms (`update_transforms` collects every node's world matrix), and `place_node` leaves skinned meshes' transforms alone. The GPU skinning itself is `rendering`'s `GeometryArena`. Morph targets aren't read.
- Indices are widened to `u32`. Non-indexed primitives get `0..n`. A primitive with no vertices or an index past its vertex count is skipped with a warning (the editor's raycast and the BVH index vertices directly).
- Material: `baseColorTexture` → `albedo_texture`, `normalTexture` → `normal_texture`, `metallicRoughnessTexture` → `metallic_roughness_texture`, `emissiveTexture` → `emissive_texture` (rendered by `gbuffer`/`lighting` and fed into DDGI), all as `rendering::TextureAsset` (RGBA8). Base color, metallic, roughness and emissive factors plus `KHR_materials_emissive_strength` (crate feature on) go to `Mesh::material`. `KHR_materials_diffuse_transmission`, `_clearcoat`, `_sheen` and `_anisotropy` aren't parsed by the `gltf` crate: their factors are read from the raw extension JSON (`extensions` crate feature, `layers`) into `MaterialFactors` (`diffuse_transmission` / `_color`, `clearcoat` / `_roughness`, `sheen_color` / `_roughness`, `anisotropy` / `_rotation`); their textures (and the clear coat normal) are ignored, except diffuse transmission's `diffuseTransmissionTexture` / `diffuseTransmissionColorTexture` (`Mesh::diffuse_transmission_texture` / `_color_texture`, looked up by index in the document). `extras.blackbird_foliage` is not read. Only `TEXCOORD_0` is used, whatever `texCoord` a texture names, and `KHR_texture_transform` is ignored. RGB8 is expanded. Other image formats are skipped with a warning. Images are decoded once per `GltfScene` and shared by `Arc`, so primitives that use the same image share one GPU texture.

## Known limitations (intentional current scope)
- Occlusion textures are ignored. `COLOR_0` alpha is dropped (`Vertex::color` is RGB).
