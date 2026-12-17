use std::path::Path;
use std::sync::Arc;

use engine::assets::AssetLoadHandle;
use engine::gltf::camera::PhysicalCamera;
use engine::gltf::objects::{self, ObjectKind, PLAYER_EYE_HEIGHT, SceneObject};
use engine::gltf::interactions::{self, Interaction};
use engine::gltf::{GLTFAsset, GltfScene, lights};
use engine::player_controller::PlayerController;
use engine::plugin::{EnginePluginError, Plugin};
use engine::rendering::camera::Camera;
use engine::camera_controller::CameraController;
use engine::{Engine, EntityKey};
use engine::rendering::origin::{dmat4, dvec3, vec3};
use ultraviolet::{DVec3, Mat4, Vec3};
use engine::{InputEvent, Key};
use project::Project;

#[cfg(feature = "dev")]
use crate::dev_tools::{FreeCamera, SharedDevState};

/// Vertical field of view of the player-start camera.
const PLAYER_FOV_Y_DEG: f32 = 60.0;
/// The E key (set-1 scancode, as `PlayerController` reads WASD) uses what the player aims at.
const INTERACT_SCANCODE: u32 = 18;

/// A model placed by one of the scene's objects: loading, then streaming in under `root`.
struct PlacedModel {
    path: String,
    root: Mat4,
    pending: Option<AssetLoadHandle<GLTFAsset>>,
    scene: Option<GltfScene>,
}

/// First person at the scene's player start: WASD walks at the start's eye height (no collision
/// or gravity yet), LMB drag looks around.
struct Walker {
    camera: EntityKey,
    look: CameraController,
    movement: PlayerController,
    eye_height: f64,
}

impl Walker {
    fn new(camera: EntityKey, move_speed: f32, eye_height: f64) -> Self {
        let mut movement = PlayerController::new(move_speed);
        movement.attach(camera);
        Self { camera, look: CameraController::new(camera), movement, eye_height }
    }

    fn tick(&mut self, engine: &mut Engine, delta: f32) {
        self.movement.tick::<Camera>(engine, delta);
        let ui_wants_pointer = engine.ui_wants_pointer();
        let (input, mut world) = engine.input_and_world();
        self.look.tick(input, &mut world, delta, ui_wants_pointer);
        if let Some(camera) = world.get_entity_mut::<Camera>(self.camera) {
            let climb = self.eye_height - camera.eye.y;
            camera.eye.y += climb;
            camera.target.y += climb;
        }
    }
}

/// Plays the project's default scene: streams it in, spawns its lights and objects, and makes
/// sure a camera exists (a walker at the player start, if the scene has one).
pub struct Game {
    project: Project,
    scene_path: String,
    pending: Option<AssetLoadHandle<GLTFAsset>>,
    scene: Option<GltfScene>,
    models: Vec<PlacedModel>,
    player_start: Option<SceneObject>,
    interactions: Vec<Interaction>,
    walker: Option<Walker>,
    camera_ready: bool,
    #[cfg(feature = "dev")]
    dev: SharedDevState,
    #[cfg(feature = "dev")]
    free_camera: Option<FreeCamera>,
}

impl Game {
    pub fn new(project: Project, scene_path: String, #[cfg(feature = "dev")] dev: SharedDevState) -> Self {
        Self {
            project,
            scene_path,
            pending: None,
            scene: None,
            models: Vec::new(),
            player_start: None,
            interactions: Vec::new(),
            walker: None,
            camera_ready: false,
            #[cfg(feature = "dev")]
            dev,
            #[cfg(feature = "dev")]
            free_camera: None,
        }
    }

    fn poll_scene(&mut self, engine: &mut Engine) {
        let Some(result) = self.pending.as_ref().and_then(AssetLoadHandle::try_get) else { return };
        self.pending = None;

        match result {
            Ok(asset) => {
                let mut lights = Vec::new();
                match lights::read_lights(&asset.document) {
                    Ok(scene_lights) => {
                        let mut world = engine.world();
                        lights = scene_lights.into_iter().map(|(node, light)| (node, light.spawn(&mut world))).collect();
                    }
                    Err(e) => log::error!("{}: invalid lights: {e}", self.scene_path),
                }
                match objects::read_objects(&asset.document) {
                    Ok(scene_objects) => self.spawn_objects(engine, scene_objects),
                    Err(e) => log::error!("{}: invalid objects: {e}", self.scene_path),
                }
                match interactions::read_interactions(&asset.document) {
                    Ok(list) => self.interactions = list,
                    Err(e) => log::error!("{}: invalid interactions: {e}", self.scene_path),
                }
                let quality = &self.project.quality;
                let preset = quality.presets.get(quality.tier);
                let mut scene = GltfScene::new(Arc::clone(&asset))
                    .with_budget(u64::from(preset.streaming_memory_mb) << 20)
                    .with_lowest_priority(engine::gltf::streaming::Priority::lowest_kept(preset.streaming_optional_levels))
                    .with_hlods();
                scene.bind_lights(lights);
                interactions::hold(scene.clips_mut(), &self.interactions);
                self.scene = Some(scene);
                log::info!("Loaded {}", self.scene_path);
            }
            Err(e) => log::error!("Loading {} failed: {e}", self.scene_path),
        }
        self.set_status();
    }

    /// Shapes go straight into the world, models start loading (paths relative to the scene), and
    /// the first player start is kept for `ensure_camera`.
    fn spawn_objects(&mut self, engine: &mut Engine, scene_objects: Vec<SceneObject>) {
        for object in scene_objects {
            match &object.kind {
                ObjectKind::Shape { shape, material } => {
                    engine.world().add_entity(shape.mesh(material).with_transform(dmat4(object.matrix())));
                }
                ObjectKind::Model { uri } => {
                    let uri = engine::gltf::external_uri(uri).map_or_else(|| uri.clone(), |u| u.into_owned());
                    let resolved = engine::assets::path::resolve_relative(Path::new(&self.scene_path), &uri);
                    let path = resolved.to_string_lossy().replace('\\', "/");
                    let shared = self.models.iter().find(|m| m.path == path).and_then(|m| m.pending.clone());
                    let pending = Some(shared.unwrap_or_else(|| engine.assets().load_async::<GLTFAsset>(&path)));
                    self.models.push(PlacedModel { path, root: object.matrix(), pending, scene: None });
                }
                ObjectKind::PlayerStart => {
                    if self.player_start.is_none() {
                        self.player_start = Some(object.clone());
                    }
                }
            }
        }
    }

    /// Where loading starts and the way it looks: the active camera's, else the player start's eye
    /// (without a direction).
    fn cell(&self, engine: &mut Engine) -> Option<(DVec3, DVec3)> {
        let world = engine.world();
        engine::rendering::camera::active_key(&world)
            .and_then(|key| world.get_entity::<Camera>(key))
            .map(|c| (c.eye, c.target - c.eye))
            .or_else(|| self.player_start.as_ref().map(|s| (dvec3(Vec3::from(s.translation)), DVec3::zero())))
    }

    /// Streams placed models in, a few nodes per tick like the scene, nearest `cell` (the camera) first.
    /// Their cameras are dropped.
    fn stream_models(&mut self, engine: &mut Engine, delta: f32) {
        let cell = self.cell(engine);
        for model in &mut self.models {
            if let Some(result) = model.pending.as_ref().and_then(AssetLoadHandle::try_get) {
                model.pending = None;
                match result {
                    Ok(asset) => model.scene = Some(GltfScene::new(asset).with_root(dmat4(model.root))),
                    Err(e) => log::error!("Loading model {} failed: {e}", model.path),
                }
            }
            if let Some(scene) = &mut model.scene
                && !scene.is_complete()
            {
                if let Some((eye, forward)) = cell {
                    scene.set_cell(eye, forward, delta);
                }
                let mut world = engine.world();
                scene.load_batch(&mut world, 10);
                for &key in scene.node_cameras().values() {
                    world.remove_entity(key);
                }
            }
        }
    }

    /// Replaces every camera with one at the player start's eye height, facing its heading, and
    /// hands it to a `Walker`.
    fn spawn_walker(&mut self, engine: &mut Engine, start: &SceneObject) {
        let mut world = engine.world();
        let cameras: Vec<EntityKey> = world.get_entity_handles::<Camera>().iter().map(|h| h.id).collect();
        for key in cameras {
            world.remove_entity(key);
        }
        let eye = dvec3(Vec3::from(start.translation) + Vec3::unit_y() * PLAYER_EYE_HEIGHT);
        let forward = start.matrix().transform_vec3(-Vec3::unit_z());
        let heading = Vec3::new(forward.x, 0.0, forward.z);
        let heading = if heading.mag_sq() > 1e-6 { heading.normalized() } else { -Vec3::unit_z() };
        let key = world.add_entity(Camera {
            up: Vec3::unit_y(),
            eye,
            target: eye + dvec3(heading),
            aspect: None,
            fovy: PLAYER_FOV_Y_DEG.to_radians(),
            near: 0.01,
            far: 10000.0,
            exposure: self.project.camera.exposure(),
            auto_exposure: self.project.camera.auto_exposure,
            depth_of_field: None,
            shutter_speed: None,
            frame_time: engine::rendering::camera::DEFAULT_FRAME_TIME,
            active: false,
        });
        drop(world);
        self.walker = Some(Walker::new(key, self.project.camera.move_speed, eye.y));
    }

    /// After the first batch the scene's own cameras exist (all kept, for animated cuts; the
    /// renderer draws from the active one, the scene's main camera to begin with). Gives cameras
    /// without physical settings the project's exposure, and falls back to a default camera.
    fn ensure_camera(&mut self, engine: &mut Engine) {
        let exposure = self.project.camera.exposure();
        let auto_exposure = self.project.camera.auto_exposure;
        let mut world = engine.world();
        if let Some(scene) = &self.scene {
            let document = scene.document();
            for (&node, &key) in scene.node_cameras() {
                let physical = document.nodes().nth(node).and_then(|n| n.camera()).and_then(|c| PhysicalCamera::read(&c));
                if physical.is_none()
                    && let Some(camera) = world.get_entity_mut::<Camera>(key)
                {
                    camera.exposure = exposure;
                    camera.auto_exposure = auto_exposure;
                }
            }
        }
        if world.get_entities::<Camera>().is_empty() {
            log::info!("{} has no camera, using a default one", self.scene_path);
            world.add_entity(Camera {
                up: (0.0, 1.0, 0.0).into(),
                eye: (0.0, 2.0, 8.0).into(),
                target: (0.0, 0.0, 0.0).into(),
                aspect: None,
                fovy: 45.0_f32.to_radians(),
                near: 0.01,
                far: 10000.0,
                exposure,
                auto_exposure,
                depth_of_field: None,
                shutter_speed: None,
                frame_time: engine::rendering::camera::DEFAULT_FRAME_TIME,
                active: false,
            });
        }
        drop(world);
        if let Some(start) = self.player_start.clone() {
            self.spawn_walker(engine, &start);
        }
        self.camera_ready = true;
    }

    /// On E, plays the clip of the interaction the active camera aims at.
    fn interact(&mut self, engine: &mut Engine, events: &[InputEvent]) {
        let pressed = events.iter().any(|e| matches!(e, InputEvent::KeyPressed { key: Key::Scancode(INTERACT_SCANCODE), .. }));
        if !pressed {
            return;
        }
        let Some(scene) = &mut self.scene else { return };
        let view = {
            let world = engine.world();
            engine::rendering::camera::active_key(&world)
                .and_then(|key| world.get_entity::<Camera>(key))
                .map(|c| (vec3(c.eye), vec3((c.target - c.eye).normalized())))
        };
        let Some((eye, forward)) = view else { return };
        if let Some(aimed) = interactions::aimed(&self.interactions, eye, forward)
            && !interactions::trigger(scene.clips_mut(), aimed)
        {
            log::warn!("{}: interaction {:?} names no clip {:?}", self.scene_path, aimed.name, aimed.clip);
        }
    }

    #[cfg(feature = "dev")]
    fn set_status(&self) {
        let status = match (&self.pending, &self.scene) {
            (Some(_), _) => format!("loading {}", self.scene_path),
            (None, Some(scene)) if scene.is_complete() => format!("{} loaded", self.scene_path),
            (None, Some(_)) => format!("streaming {}", self.scene_path),
            (None, None) => format!("{} failed to load", self.scene_path),
        };
        self.dev.lock().expect("dev state poisoned").scene_status = status;
    }

    #[cfg(not(feature = "dev"))]
    fn set_status(&self) {}

    /// Handles dev hotkeys, drives the free camera and leaves no input queued.
    #[cfg(feature = "dev")]
    fn handle_input(&mut self, engine: &mut Engine, delta: f32) {
        let events: Vec<InputEvent> = std::iter::from_fn(|| engine.input().pop()).collect();
        let keyboard_free = !engine.ui_wants_keyboard();
        let free_camera_wanted = {
            let mut dev = self.dev.lock().expect("dev state poisoned");
            for event in &events {
                match event {
                    InputEvent::KeyPressed { key: Key::F1, .. } if keyboard_free => dev.show_tools.toggle(),
                    InputEvent::KeyPressed { key: Key::F2, .. } if keyboard_free => dev.free_camera.toggle(),
                    _ => {}
                }
            }
            dev.free_camera
        };
        if keyboard_free {
            self.interact(engine, &events);
        }

        match (free_camera_wanted, self.free_camera.is_some()) {
            (true, false) => {
                let key = engine::rendering::camera::active_key(&engine.world());
                self.free_camera = key.map(|key| FreeCamera::new(key, self.project.camera.move_speed));
            }
            (false, true) => self.free_camera = None,
            _ => {}
        }

        if let Some(free_camera) = &mut self.free_camera {
            for event in events {
                engine.input().push(event);
            }
            free_camera.tick(engine, delta);
        } else if let Some(walker) = &mut self.walker {
            for event in events {
                engine.input().push(event);
            }
            walker.tick(engine, delta);
        }
        while engine.input().pop().is_some() {}
    }

    #[cfg(not(feature = "dev"))]
    fn handle_input(&mut self, engine: &mut Engine, delta: f32) {
        let events: Vec<InputEvent> = std::iter::from_fn(|| engine.input().pop()).collect();
        self.interact(engine, &events);
        if let Some(walker) = &mut self.walker {
            for event in events {
                engine.input().push(event);
            }
            walker.tick(engine, delta);
        }
        while engine.input().pop().is_some() {}
    }
}

impl Plugin for Game {
    fn setup(&mut self, engine: &mut Engine) -> Result<(), EnginePluginError> {
        self.pending = Some(engine.assets().load_async::<GLTFAsset>(&self.scene_path));
        self.set_status();
        Ok(())
    }

    fn tick(&mut self, engine: &mut Engine, delta: f32) {
        self.poll_scene(engine);
        self.stream_models(engine, delta);

        let cell = self.cell(engine);
        if let Some(scene) = &mut self.scene
            && !scene.is_complete()
        {
            if let Some((eye, forward)) = cell {
                scene.set_cell(eye, forward, delta);
            }
            scene.set_view_height(engine.view_height());
            scene.load_batch(&mut engine.world(), 10);
            if !self.camera_ready {
                self.ensure_camera(engine);
            }
            self.set_status();
        }
        {
            let mut world = engine.world();
            for scene in self.scene.iter_mut().chain(self.models.iter_mut().filter_map(|m| m.scene.as_mut())) {
                scene.animate(&mut world, delta);
            }
            if let Some(scene) = &mut self.scene {
                interactions::settle(scene.clips_mut(), &self.interactions);
            }
        }

        self.handle_input(engine, delta);
    }
}
