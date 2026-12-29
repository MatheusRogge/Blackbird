use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use engine::Engine;
use engine::EntityKey;
use engine::assets::AssetLoadHandle;
use engine::gltf::camera::INFINITE_FAR;
use engine::gltf::{GLTFAsset, GltfScene};
use engine::plugin::{EnginePluginError, Plugin};
use engine_core::world::World;
use engine::rendering::camera::Camera;
use engine::rendering::environment::Weather;
use engine::rendering::mesh::Mesh;
use engine::rendering::ocean::Ocean;
use engine::gltf::animation::ClipData;
use engine::gltf::particles::ParticleData;
use engine::rendering::particles::ParticleEmitter;
use engine::rendering::origin::{dmat4, dvec3};
use ultraviolet::{DMat4, DVec3, Mat4, Vec3};

use build_tool::{BuildKind, BuildOptions, BuildOutput};
use project::Project;

use crate::asset_browser::AssetWorker;
use crate::camera::EditorCameraController;
use crate::state::{
    EditorObject, EditorState, NodeKind, ObjectKind, Prompt, PromptAnswer, SceneLight, SceneNode, Shape, SharedState,
    Snapshot, TerrainData, recovery_path,
};
use engine::gltf::terrain::{self, LoadedTerrain};

/// TRS of every edited node, used to detect when transforms must be reapplied.
type TransformSnapshot = Vec<(usize, [f32; 10])>;

/// Quiet period after the last project change before `project.json` is written.
const PROJECT_SAVE_DELAY: Duration = Duration::from_millis(500);
/// Lines of build output kept for the build log window.
const BUILD_LOG_LINES: usize = 4000;
/// Quiet period after the last scene file event before hot reloading.
const RELOAD_QUIET: Duration = Duration::from_millis(500);
/// Delay before retrying a failed hot reload, e.g. one that read a half-written file.
const RELOAD_RETRY_DELAY: Duration = Duration::from_secs(1);
const RELOAD_MAX_RETRIES: u32 = 3;
/// How long an unsaved change waits before auto-save writes the recovery copy.
const AUTOSAVE_DELAY: Duration = Duration::from_secs(60);
/// Lens of the editor's viewport camera, restored after Assume Camera View.
pub const EDITOR_FOV_Y_DEG: f32 = 45.0;
pub const EDITOR_NEAR: f32 = 0.01;
const EDITOR_FAR: f32 = 10000.0;

/// A model file placed by objects, loaded once and shared by all of them.
enum ModelAsset {
    Loading(AssetLoadHandle<GLTFAsset>),
    Ready(Arc<GLTFAsset>),
    Failed,
}

/// What an object's entities were built from; when it changes they are rebuilt.
#[derive(Clone, PartialEq)]
enum ObjectSource {
    Shape(Shape),
    Model(String),
    Nothing,
}

impl ObjectSource {
    fn of(kind: &ObjectKind) -> Self {
        match kind {
            ObjectKind::Shape { shape, .. } => Self::Shape(*shape),
            ObjectKind::Model { uri } => Self::Model(uri.clone()),
            ObjectKind::PlayerStart => Self::Nothing,
        }
    }
}

/// Entities spawned for one object.
struct ObjectEntities {
    source: ObjectSource,
    /// Each mesh entity with its transform relative to the object.
    meshes: Vec<(EntityKey, DMat4)>,
    /// A model's particle emitters, each with its transform relative to the object.
    emitters: Vec<(EntityKey, Mat4)>,
    /// Streams a model's meshes in.
    scene: Option<GltfScene>,
    /// The object as last written to its entities.
    applied: Option<EditorObject>,
}

impl ObjectEntities {
    fn new(source: ObjectSource) -> Self {
        Self { source, meshes: Vec::new(), emitters: Vec::new(), scene: None, applied: None }
    }

    fn despawn(&self, world: &mut engine::world::World) {
        for key in self.meshes.iter().map(|m| m.0).chain(self.emitters.iter().map(|e| e.0)) {
            world.remove_entity(key);
        }
    }
}

/// What the Animation panel previews in the viewport.
#[derive(Clone, Copy, PartialEq)]
enum Previewed {
    Clip(usize),
    All,
}

enum BuildEvent {
    Line(String),
    Finished(Result<BuildOutput, String>),
}

pub struct EditorPlugin {
    state: SharedState,
    camera_controller: Option<EditorCameraController>,
    scene: Option<GltfScene>,
    pending_gltf: Option<AssetLoadHandle<GLTFAsset>>,
    watcher: Option<notify::RecommendedWatcher>,
    watch_rx: Option<mpsc::Receiver<notify::Result<notify::Event>>>,
    /// Set when a load is a hot reload: the current scene stays until it succeeds.
    reloading: bool,
    /// Set when a load reads a recovery file in place of the scene: the result is unsaved.
    restoring: bool,
    /// The scene as last written to its recovery file.
    autosaved: Option<Snapshot>,
    /// Since when the scene has had changes the recovery file doesn't.
    unsaved_since: Option<Instant>,
    /// When to hot reload: pushed back by every file event, so a reload waits for the writer to finish.
    reload_due: Option<Instant>,
    reload_retries: u32,
    ignore_changes_until: Option<Instant>,
    applied_transforms: TransformSnapshot,
    applied_entities: usize,
    applied_deleted: Vec<usize>,
    /// Entity of each `SceneLight::id`.
    light_entities: HashMap<u64, EntityKey>,
    /// The clips last handed to `scene`, as saved.
    scene_clips: Vec<ClipData>,
    /// What the viewport shows, while previewing.
    previewed: Option<Previewed>,
    /// Entities of each `EditorObject::id`.
    object_entities: HashMap<u64, ObjectEntities>,
    /// Model files by absolute path.
    models: HashMap<String, ModelAsset>,
    /// Project as last written to (or read from) `project.json`.
    saved_project: Option<Project>,
    /// Unsaved project contents and when they were last changed.
    pending_project: Option<(Project, Instant)>,
    asset_worker: AssetWorker,
    build_events: Option<mpsc::Receiver<BuildEvent>>,
    /// The terrain the world shows, as `EditorState::terrain` was when it was built (the scene
    /// loader's own counts), and the entities `sync_terrain` spawned for it.
    applied_terrain: Option<TerrainData>,
    terrain_entities: Vec<EntityKey>,
    /// A rebuild running on a `terrain-build` thread: what it builds, and where its result arrives.
    terrain_build: Option<(TerrainData, mpsc::Receiver<Result<LoadedTerrain, String>>)>,
    /// `EditorState::weather` as last written into the world (`sync_weather`).
    pushed_weather: Option<Weather>,
}

impl EditorPlugin {
    pub fn new(state: SharedState) -> Self {
        Self {
            state,
            camera_controller: None,
            scene: None,
            pending_gltf: None,
            watcher: None,
            watch_rx: None,
            reloading: false,
            restoring: false,
            autosaved: None,
            unsaved_since: None,
            reload_due: None,
            reload_retries: 0,
            ignore_changes_until: None,
            applied_transforms: Vec::new(),
            applied_entities: 0,
            applied_deleted: Vec::new(),
            light_entities: HashMap::new(),
            scene_clips: Vec::new(),
            previewed: None,
            object_entities: HashMap::new(),
            models: HashMap::new(),
            saved_project: None,
            pending_project: None,
            asset_worker: AssetWorker::spawn(),
            build_events: None,
            applied_terrain: None,
            terrain_entities: Vec::new(),
            terrain_build: None,
            pushed_weather: None,
        }
    }

    fn reset_world(&mut self, engine: &mut Engine) -> EntityKey {
        engine.world().clear();

        let camera_key = engine.world().add_entity(Camera {
            up: (0.0, 1.0, 0.0).into(),
            eye: (0.0, 5.0, 15.0).into(),
            target: (0.0, 0.0, 0.0).into(),
            aspect: None,
            fovy: EDITOR_FOV_Y_DEG.to_radians(),
            near: EDITOR_NEAR,
            far: EDITOR_FAR,
            exposure: 1.0,
            auto_exposure: false,
            depth_of_field: None,
            shutter_speed: None,
            frame_time: engine::rendering::camera::DEFAULT_FRAME_TIME,
            active: false,
        });
        self.camera_controller = Some(EditorCameraController::new(camera_key));

        camera_key
    }
}

/// The app joins the game thread on exit, so this runs when the editor closes.
impl Drop for EditorPlugin {
    fn drop(&mut self) {
        // Saves settings changed within `PROJECT_SAVE_DELAY` of closing. Not while unwinding
        // from a panic, where the state mutex may be poisoned.
        if !std::thread::panicking() {
            self.sync_project(true);
        }
    }
}

impl Plugin for EditorPlugin {
    fn setup(&mut self, engine: &mut Engine) -> Result<(), EnginePluginError> {
        let camera_key = self.reset_world(engine);
        let mut s = self.state.lock().expect("editor state mutex poisoned");
        s.editor_camera_key = Some(camera_key);
        Ok(())
    }

    fn tick(&mut self, engine: &mut Engine, delta: f32) {
        self.handle_signals(engine);
        self.handle_prompt_answer(engine);
        self.poll_load(engine);
        self.autosave();
        self.check_file_changes(engine);
        self.sync_lights(engine);
        self.sync_objects(engine);
        let weather = self.state.lock().expect("editor state mutex poisoned").weather;
        sync_weather(engine, weather, &mut self.pushed_weather);
        self.sync_terrain(engine);
        let ocean = self.state.lock().expect("editor state mutex poisoned").ocean.clone();
        sync_ocean(&mut engine.world(), ocean);
        self.apply_edits(engine);
        self.sync_project(false);
        self.handle_build();
        self.sync_assets();

        if let Some(scene) = &mut self.scene
            && !scene.is_complete()
        {
            let mut world = engine.world();
            scene.load_tick(&mut world);
            // The renderer draws from the first camera, which after `World::clear` can be a scene
            // camera rather than the editor's. Camera nodes are edited through `node_edits` instead.
            for &key in scene.node_cameras().values() {
                world.remove_entity(key);
            }
        }
        self.apply_node_transforms(engine);
        self.apply_particle_edits(engine);
        self.preview_animation(engine, delta);

        let (in_camera_preview, mut settings) = {
            let s = self.state.lock().expect("editor state mutex poisoned");
            (s.viewed_camera().is_some(), s.camera_settings.clone())
        };
        let mut dragging = false;
        if !in_camera_preview && let Some(ctrl) = &mut self.camera_controller {
            let ui_wants_pointer = engine.ui_wants_pointer();
            let ui_wants_keyboard = engine.ui_wants_keyboard();
            let speed = settings.move_speed;
            {
                let (input, mut world) = engine.input_and_world();
                ctrl.tick(input, &mut world, &mut settings, delta, ui_wants_pointer, ui_wants_keyboard);
            }
            if settings.move_speed != speed {
                self.state.lock().expect("editor state mutex poisoned").camera_settings.move_speed = settings.move_speed;
            }
            dragging = ctrl.is_dragging();
        }
        self.state.lock().expect("editor state mutex poisoned").camera_dragging = dragging;
    }
}

impl EditorPlugin {
    fn handle_signals(&mut self, engine: &mut Engine) {
        self.handle_new_project();
        self.handle_open_project();
        self.handle_open_recent(engine);
        self.handle_open_scene(engine);
        self.handle_import_scene();
        self.handle_save_scene();
        self.handle_export_scene();
    }

    fn handle_new_project(&mut self) {
        let needs_dialog = {
            let s = self.state.lock().expect("editor state mutex poisoned");
            s.new_project_requested && s.new_project_path.is_none()
        };
        if needs_dialog {
            let picked = rfd::FileDialog::new().pick_folder();
            let mut s = self.state.lock().expect("editor state mutex poisoned");
            match picked {
                Some(dir) => {
                    let name = dir
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "untitled".to_string());
                    s.new_project_path = Some((dir, name));
                }
                None => s.new_project_requested = false,
            }
        }

        let pending = self.state.lock().expect("editor state mutex poisoned").new_project_path.take();
        if let Some((dir, name)) = pending {
            let result = Project::create(&dir, &name);
            let state = Arc::clone(&self.state);
            let mut s = state.lock().expect("editor state mutex poisoned");
            s.new_project_requested = false;
            match result {
                Ok(project) => {
                    s.status = format!("Created project \"{}\"", project.name);
                    Self::record_recent(&mut s, &project.name, &dir);
                    self.set_project(&mut s, project, dir);
                }
                Err(e) => s.status = format!("New project failed: {e}"),
            }
        }
    }

    fn handle_open_project(&mut self) {
        let needs_dialog = {
            let s = self.state.lock().expect("editor state mutex poisoned");
            s.open_project_requested && s.open_project_path.is_none()
        };
        if needs_dialog {
            let picked = rfd::FileDialog::new().pick_folder();
            let mut s = self.state.lock().expect("editor state mutex poisoned");
            match picked {
                Some(dir) => s.open_project_path = Some(dir),
                None => s.open_project_requested = false,
            }
        }

        let pending = self.state.lock().expect("editor state mutex poisoned").open_project_path.take();
        if let Some(dir) = pending {
            self.load_project(dir);
        }
    }

    fn handle_open_recent(&mut self, _engine: &mut Engine) {
        let path = self.state.lock().expect("editor state mutex poisoned").open_recent_path.take();
        if let Some(dir) = path {
            self.load_project(dir);
        }
    }

    fn load_project(&mut self, dir: PathBuf) {
        let result = Project::load(&dir);
        let state = Arc::clone(&self.state);
        let mut s = state.lock().expect("editor state mutex poisoned");
        s.open_project_requested = false;
        match result {
            Ok(project) => {
                let default_scene = project.default_scene_path(&dir);
                s.status = format!("Opened project \"{}\"", project.name);
                Self::record_recent(&mut s, &project.name, &dir);
                self.set_project(&mut s, project, dir);
                if let Some(scene) = default_scene {
                    s.load_path = Some(scene);
                }
            }
            Err(e) => s.status = format!("Open project failed: {e}"),
        }
    }

    fn set_project(&mut self, s: &mut EditorState, project: Project, dir: PathBuf) {
        s.camera_settings = project.camera.clone();
        s.view_settings = project.view.clone();
        s.gi_settings = project.gi.clone();
        s.quality = project.quality.clone();
        s.image_settings = project.image.clone();
        s.apply_view_settings = true;
        s.project_scenes = Project::list_scenes(&dir);
        s.assets.folder.clear();
        s.assets.selected = None;
        self.asset_worker.rescan(&mut s.assets, &dir);
        self.saved_project = Some(project.clone());
        self.pending_project = None;
        s.project = Some(project);
        s.project_dir = Some(dir);
    }

    /// Writes `project.json` once project settings have stopped changing for a moment, or at once
    /// with `immediate`.
    fn sync_project(&mut self, immediate: bool) {
        let mut s = self.state.lock().expect("editor state mutex poisoned");
        let (camera, view, gi, quality) = (s.camera_settings.clone(), s.view_settings.clone(), s.gi_settings.clone(), s.quality.clone());
        let image = s.image_settings.clone();
        let Some(project) = s.project.as_mut() else { return };
        project.camera = camera;
        project.view = view;
        project.gi = gi;
        project.quality = quality;
        project.image = image;
        if self.saved_project.as_ref() == Some(project) {
            self.pending_project = None;
            return;
        }

        let now = Instant::now();
        match &self.pending_project {
            _ if immediate => {}
            Some((pending, changed_at)) if pending == project => {
                if now.duration_since(*changed_at) < PROJECT_SAVE_DELAY {
                    return;
                }
            }
            _ => {
                self.pending_project = Some((project.clone(), now));
                return;
            }
        }

        let project = project.clone();
        let Some(dir) = s.project_dir.clone() else { return };
        self.pending_project = None;
        // On failure the snapshot still advances, so the write is retried on the next change rather than every tick.
        if let Err(e) = project.save(&dir) {
            s.status = format!("Saving project settings failed: {e:#}");
        }
        // The default scene and build settings decide what a build ships; nothing else does.
        let ships_same = self.saved_project.as_ref().is_some_and(|saved| {
            saved.default_scene == project.default_scene && saved.build == project.build
        });
        if !ships_same {
            self.asset_worker.rescan(&mut s.assets, &dir);
        }
        self.saved_project = Some(project);
    }

    /// Re-reads the project's files after something on disk changed.
    fn refresh_project_files(&self, s: &mut EditorState) {
        if let Some(dir) = s.project_dir.clone() {
            s.project_scenes = Project::list_scenes(&dir);
            self.asset_worker.rescan(&mut s.assets, &dir);
        }
    }

    fn record_recent(s: &mut EditorState, name: &str, dir: &Path) {
        s.recent_projects.push(name, dir);
        if let Err(e) = s.recent_projects.save() {
            log::warn!("could not save recent projects: {e}");
        }
    }

    fn handle_open_scene(&mut self, engine: &mut Engine) {
        let needs_dialog = {
            let s = self.state.lock().expect("editor state mutex poisoned");
            s.open_requested && s.load_path.is_none()
        };
        if needs_dialog {
            let start_dir = self.state.lock().expect("editor state mutex poisoned")
                .project_dir.as_ref()
                .map(|d| Project::scenes_dir(d));
            let mut dialog = rfd::FileDialog::new().add_filter("GLTF / GLB", &["gltf", "glb"]);
            if let Some(dir) = start_dir {
                dialog = dialog.set_directory(dir);
            }
            let picked = dialog.pick_file();
            let mut s = self.state.lock().expect("editor state mutex poisoned");
            match picked {
                Some(path) => s.load_path = Some(path),
                None => s.open_requested = false,
            }
        }

        let load_path = self.state.lock().expect("editor state mutex poisoned").load_path.take();
        if let Some(path) = load_path {
            self.start_load(engine, path);
        }
    }

    fn handle_import_scene(&mut self) {
        let needs_dialog = {
            let s = self.state.lock().expect("editor state mutex poisoned");
            s.import_requested && s.import_path.is_none() && s.project_dir.is_some()
        };
        if needs_dialog {
            let picked = rfd::FileDialog::new()
                .add_filter("GLTF / GLB", &["gltf", "glb"])
                .pick_file();
            let mut s = self.state.lock().expect("editor state mutex poisoned");
            match picked {
                Some(path) => s.import_path = Some(path),
                None => s.import_requested = false,
            }
        }

        let (source, project_dir) = {
            let mut s = self.state.lock().expect("editor state mutex poisoned");
            match (s.import_path.take(), s.project_dir.clone()) {
                (Some(source), Some(dir)) => (source, dir),
                _ => return,
            }
        };
        let result = crate::import::import_scene(&source, &project_dir);
        let mut s = self.state.lock().expect("editor state mutex poisoned");
        s.import_requested = false;
        match result {
            Ok(scene) => {
                s.status = format!("Imported {}", scene.display());
                s.load_path = Some(scene);
                self.refresh_project_files(&mut s);
            }
            Err(e) => s.status = format!("Import failed: {e:#}"),
        }
    }

    fn handle_save_scene(&mut self) {
        let mut s = self.state.lock().expect("editor state mutex poisoned");
        if !std::mem::take(&mut s.save_requested) {
            return;
        }
        let Some(path) = s.file_path.clone() else { return };
        if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("glb")) {
            s.status = "Save failed: .glb scenes can't be saved in place, use Export Scene…".to_string();
            return;
        }

        let result = crate::export::write_gltf(&s, &path);
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        s.status = match result {
            Ok(()) => {
                // Our own write would otherwise trigger a hot reload that drops lights and selection.
                self.ignore_changes_until = Some(Instant::now() + Duration::from_millis(500));
                self.refresh_project_files(&mut s);
                s.mark_saved();
                remove_recovery(&path);
                self.autosaved = None;
                self.unsaved_since = None;
                if s.exit_after_save {
                    s.close_guard.exit();
                }
                format!("Saved {name}")
            }
            Err(e) => {
                s.exit_after_save = false;
                format!("Save failed: {e:#}")
            }
        };
    }

    fn handle_export_scene(&mut self) {
        let needs_dialog = {
            let s = self.state.lock().expect("editor state mutex poisoned");
            s.export_requested && s.export_path.is_none() && s.document.is_some()
        };
        if needs_dialog {
            let default_dir = {
                let s = self.state.lock().expect("editor state mutex poisoned");
                s.project_dir.as_ref()
                    .map(|d| Project::scenes_dir(d))
                    .or_else(|| s.file_path.as_ref()
                        .and_then(|p| p.parent().map(|d| d.to_path_buf())))
            };
            let mut dialog = rfd::FileDialog::new()
                .add_filter("GLTF", &["gltf"])
                .set_file_name("scene.gltf");
            if let Some(dir) = default_dir {
                dialog = dialog.set_directory(dir);
            }
            let picked = dialog.save_file();
            let mut s = self.state.lock().expect("editor state mutex poisoned");
            match picked {
                Some(path) => s.export_path = Some(path),
                None => s.export_requested = false,
            }
        }

        let export_path = self.state.lock().expect("editor state mutex poisoned").export_path.take();
        if let Some(path) = export_path {
            let result = {
                let s = self.state.lock().expect("editor state mutex poisoned");
                crate::export::write_gltf(&s, &path)
            };
            let mut s = self.state.lock().expect("editor state mutex poisoned");
            s.export_requested = false;
            self.refresh_project_files(&mut s);
            s.status = match result {
                Ok(()) => format!("Exported to {}", path.display()),
                Err(e) => format!("Export failed: {e}"),
            };
        }
    }

    fn start_load(&mut self, engine: &mut Engine, path: PathBuf) {
        self.clear_scene(engine, path.clone());
        self.reload_due = None;
        self.reloading = false;
        self.restoring = false;
        self.pending_gltf = Some(engine.assets().load_async::<GLTFAsset>(path.to_str().unwrap_or("")));
    }

    /// Opens `scene` with the contents of its recovery file: saving writes `scene`.
    fn start_restore(&mut self, engine: &mut Engine, scene: PathBuf, recovery: &Path) {
        self.clear_scene(engine, scene);
        self.reload_due = None;
        self.reloading = false;
        self.restoring = true;
        self.pending_gltf = Some(engine.assets().load_async::<GLTFAsset>(recovery.to_str().unwrap_or("")));
    }

    /// Loads the open scene again in the background, keeping the current one until it succeeds.
    fn start_reload(&mut self, engine: &mut Engine) {
        let Some(path) = self.state.lock().expect("editor state mutex poisoned").file_path.clone() else { return };
        self.reloading = true;
        self.pending_gltf = Some(engine.assets().load_async::<GLTFAsset>(path.to_str().unwrap_or("")));
    }

    fn clear_scene(&mut self, engine: &mut Engine, path: PathBuf) {
        self.watcher = None;
        self.watch_rx = None;
        let camera_key = self.reset_world(engine);
        self.scene = None;
        self.applied_transforms.clear();
        self.applied_entities = 0;
        self.applied_deleted.clear();
        self.light_entities.clear();
        self.object_entities.clear();
        self.applied_terrain = None;
        self.terrain_entities.clear();
        self.terrain_build = None;

        let mut s = self.state.lock().expect("editor state mutex poisoned");
        s.editor_camera_key = Some(camera_key);
        s.lights.clear();
        s.objects.clear();
        s.weather = None;
        s.terrain = None;
        s.terrain_pick = None;
        s.ocean = None;
        s.entity_objects.clear();
        s.deleted_nodes.clear();
        s.history.reset();
        s.file_path = Some(path);
        s.document = None;
        s.scene_nodes.clear();
        s.node_parents.clear();
        s.entity_nodes.clear();
        s.clear_node_edits();
        s.selected = None;
        s.camera_preview_node = None;
        s.main_camera = None;
        s.open_requested = false;
        s.status = "Loading…".to_string();
    }

    fn poll_load(&mut self, engine: &mut Engine) {
        let result = match &self.pending_gltf {
            Some(h) => h.try_get(),
            None => return,
        };
        let Some(result) = result else { return };
        self.pending_gltf = None;
        let reloading = std::mem::take(&mut self.reloading);
        let restoring = std::mem::take(&mut self.restoring);

        match result {
            Ok(asset) => {
                if reloading {
                    let path = self.state.lock().expect("editor state mutex poisoned").file_path.clone();
                    let view = self.editor_camera_pose(engine);
                    self.clear_scene(engine, path.unwrap_or_default());
                    self.restore_editor_camera_pose(engine, view);
                }
                self.reload_retries = 0;
                let doc = asset.document.clone();
                let nodes = build_scene_nodes(&doc);
                let (lights, lights_error) = match engine::gltf::lights::read_lights(&doc) {
                    Ok(lights) => (lights, None),
                    Err(e) => (Vec::new(), Some(e)),
                };
                let (objects, objects_error) = match engine::gltf::objects::read_objects(&doc) {
                    Ok(objects) => (objects, None),
                    Err(e) => (Vec::new(), Some(e)),
                };
                self.scene = Some(GltfScene::new(Arc::clone(&asset)));
                self.scene_clips.clear();
                self.previewed = None;
                let scene_path = {
                    let mut s = self.state.lock().expect("editor state mutex poisoned");
                    let path_display = s.file_path.as_ref()
                        .map(|p| p.file_name().unwrap_or_default().to_string_lossy().into_owned())
                        .unwrap_or_default();
                    s.document = Some(doc.clone());
                    s.main_camera = doc
                        .default_scene()
                        .or_else(|| doc.scenes().next())
                        .and_then(|scene| engine::gltf::camera::main_camera(&scene));
                    s.scene_nodes = nodes;
                    // Emitter nodes have no mesh to click, so the viewport marks them from their
                    // edits: seed one for each up front (it matches its baseline, so it's no change).
                    for node in doc.nodes().filter(|node| ParticleData::read(node).is_some()) {
                        s.ensure_node_edit(node.index());
                    }
                    s.node_parents = doc
                        .nodes()
                        .flat_map(|parent| parent.children().map(move |child| (child.index(), parent.index())))
                        .collect();
                    s.lights = lights
                        .into_iter()
                        .map(|(node, data)| SceneLight { id: s.new_id(), data, node })
                        .collect();
                    s.weather = engine::gltf::weather::read_weather(&doc);
                    s.ocean = engine::gltf::ocean::read_ocean(&doc);
                    // The scene loader spawns the file's terrain itself.
                    let scene_file = s.file_path.clone().unwrap_or_default();
                    s.terrain = terrain::read_terrain(&doc).map(|mut data| {
                        data.map_uris(|uri| model_path(&scene_file, uri));
                        data
                    });
                    self.applied_terrain = s.terrain.clone();
                    s.clips = crate::animation::load_clips(&doc, &asset.buffers, &s.lights);
                    s.timeline.clamp(&[]);
                    s.objects = objects
                        .into_iter()
                        .map(|mut data| {
                            if let ObjectKind::Model { uri } = &mut data.kind {
                                *uri = model_path(&scene_file, uri);
                            }
                            EditorObject { id: s.new_id(), data }
                        })
                        .collect();
                    s.history.reset();
                    self.autosaved = None;
                    self.unsaved_since = None;
                    s.status = match (lights_error, objects_error) {
                        (Some(e), _) => format!("Loaded: {path_display} (lights skipped: {e:#})"),
                        (None, Some(e)) => format!("Loaded: {path_display} (objects skipped: {e:#})"),
                        (None, None) => format!("Loaded: {path_display}"),
                    };
                    if restoring {
                        s.mark_unsaved();
                        s.status = format!("Restored unsaved changes to {path_display} from its auto-save");
                    } else {
                        s.mark_saved();
                        let recovery = recovery_path(&scene_file);
                        let modified = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
                        if let (Some(saved), Some(autosaved)) = (modified(&scene_file), modified(&recovery))
                            && autosaved > saved
                        {
                            s.prompt = Some(Prompt::Recover(recovery));
                        }
                    }
                    s.file_path.clone()
                };
                if let Some(path) = scene_path {
                    self.setup_watcher(&path, Some(&doc));
                }
            }
            Err(e) if reloading => {
                let retry = self.reload_retries < RELOAD_MAX_RETRIES;
                if retry {
                    self.reload_retries += 1;
                    self.reload_due = Some(Instant::now() + RELOAD_RETRY_DELAY);
                }
                let mut s = self.state.lock().expect("editor state mutex poisoned");
                s.status = format!(
                    "Reload failed, keeping the previous version{}: {e}",
                    if retry { " (retrying)" } else { "" },
                );
            }
            Err(e) => {
                let path = {
                    let mut s = self.state.lock().expect("editor state mutex poisoned");
                    s.status = format!("Load error: {e}");
                    s.file_path.clone()
                };
                // Without a document only the scene file can be watched; fixing it reloads.
                if let Some(path) = path {
                    self.setup_watcher(&path, None);
                }
            }
        }
    }

    /// Spawns, updates and despawns light entities to match `lights`, every tick, so inspector
    /// edits, additions, deletions and undo all show at once.
    fn sync_lights(&mut self, engine: &mut Engine) {
        let lights = self.state.lock().expect("editor state mutex poisoned").lights.clone();
        let live: HashSet<u64> = lights.iter().map(|l| l.id).collect();
        let mut world = engine.world();
        self.light_entities.retain(|id, key| {
            let keep = live.contains(id);
            if !keep {
                world.remove_entity(*key);
            }
            keep
        });
        for light in &lights {
            let key = *self.light_entities.entry(light.id).or_insert_with(|| light.data.spawn(&mut world));
            light.data.apply(&mut world, key);
        }
    }


    /// Keeps the world's terrain in line with `EditorState::terrain`: opens the inspector's file
    /// dialog, and rebuilds the terrain on a `terrain-build` thread when it changes (one build at a
    /// time; the old terrain stays until the new one is ready, and edits made meanwhile start the
    /// next build).
    fn sync_terrain(&mut self, engine: &mut Engine) {
        let (pick, project_dir) = {
            let mut s = self.state.lock().expect("editor state mutex poisoned");
            (s.terrain_pick.take(), s.project_dir.clone())
        };
        if let Some(file) = pick {
            let mut dialog = match file {
                crate::state::TerrainFile::Plant(_) => rfd::FileDialog::new().add_filter("glTF", &["gltf", "glb"]),
                _ => rfd::FileDialog::new().add_filter("PNG", &["png"]),
            };
            if let Some(dir) = project_dir {
                dialog = dialog.set_directory(dir);
            }
            if let Some(path) = dialog.pick_file() {
                let mut s = self.state.lock().expect("editor state mutex poisoned");
                if let Some(terrain) = &mut s.terrain {
                    file.set(terrain, path.to_string_lossy().into_owned());
                }
            }
        }

        let wanted = self.state.lock().expect("editor state mutex poisoned").terrain.clone();
        if let Some((data, rx)) = &self.terrain_build {
            let result = match rx.try_recv() {
                Ok(result) => result,
                Err(mpsc::TryRecvError::Empty) => return,
                Err(mpsc::TryRecvError::Disconnected) => Err("the terrain build stopped".to_string()),
            };
            let data = data.clone();
            self.terrain_build = None;
            if wanted.as_ref() == Some(&data) {
                self.remove_terrain(engine);
                match result {
                    Ok(loaded) => self.terrain_entities = loaded.spawn(&mut engine.world()),
                    Err(e) => self.state.lock().expect("editor state mutex poisoned").status = format!("Terrain: {e}"),
                }
                self.applied_terrain = Some(data);
            }
        }
        if wanted == self.applied_terrain {
            return;
        }
        match wanted {
            Some(data) if !data.heightmap.is_empty() => {
                let (tx, rx) = mpsc::channel();
                let build = data.clone();
                let spawned = std::thread::Builder::new().name("terrain-build".into()).spawn(move || {
                    let read = |uri: &str| std::fs::read(uri).map_err(|e| engine::assets::AssetError::Other(format!("{uri}: {e}")));
                    let _ = tx.send(terrain::load(&build, read).map_err(|e| e.to_string()));
                });
                if spawned.is_ok() {
                    self.terrain_build = Some((data, rx));
                }
            }
            other => {
                self.remove_terrain(engine);
                self.applied_terrain = other;
            }
        }
    }

    /// Removes the terrain's entities, whether `sync_terrain` or the scene loader spawned them.
    fn remove_terrain(&mut self, engine: &mut Engine) {
        let mut world = engine.world();
        let loaded = self.scene.as_ref().map_or(&[][..], |scene| scene.terrain_entities());
        for &key in self.terrain_entities.iter().chain(loaded) {
            world.remove_entity(key);
        }
        self.terrain_entities.clear();
    }

    /// Keeps each object's entities in line with `objects`: spawns shapes, streams placed models
    /// in, writes transforms and shape materials when they change, and despawns what was removed.
    fn sync_objects(&mut self, engine: &mut Engine) {
        let objects = self.state.lock().expect("editor state mutex poisoned").objects.clone();

        for object in &objects {
            if let ObjectKind::Model { uri } = &object.data.kind
                && !self.models.contains_key(uri)
            {
                let handle = engine.assets().load_async::<GLTFAsset>(uri);
                self.models.insert(uri.clone(), ModelAsset::Loading(handle));
            }
        }
        let mut failed = Vec::new();
        for (uri, model) in &mut self.models {
            if let ModelAsset::Loading(handle) = model
                && let Some(result) = handle.try_get()
            {
                *model = match result {
                    Ok(asset) => ModelAsset::Ready(asset),
                    Err(e) => {
                        failed.push(format!("{uri}: {e}"));
                        ModelAsset::Failed
                    }
                };
            }
        }
        if let Some(error) = failed.first() {
            self.state.lock().expect("editor state mutex poisoned").status = format!("Model failed to load: {error}");
        }

        let mut world = engine.world();
        let live: HashSet<u64> = objects.iter().map(|o| o.id).collect();
        let before = self.object_entities.values().map(|e| e.meshes.len()).sum::<usize>();
        let mut changed = false;
        self.object_entities.retain(|id, entities| {
            let keep = live.contains(id);
            if !keep {
                entities.despawn(&mut world);
                changed = true;
            }
            keep
        });

        for object in &objects {
            let source = ObjectSource::of(&object.data.kind);
            let entities = self.object_entities.entry(object.id).or_insert_with(|| ObjectEntities::new(source.clone()));
            if entities.source != source {
                entities.despawn(&mut world);
                *entities = ObjectEntities::new(source);
                changed = true;
            }

            let spawned = entities.meshes.len() + entities.emitters.len();
            match &object.data.kind {
                ObjectKind::Shape { shape, material } if entities.meshes.is_empty() => {
                    let key = world.add_entity(shape.mesh(material));
                    entities.meshes.push((key, DMat4::identity()));
                }
                ObjectKind::Model { uri } => {
                    if entities.scene.is_none()
                        && let Some(ModelAsset::Ready(asset)) = self.models.get(uri)
                    {
                        entities.scene = Some(GltfScene::new(Arc::clone(asset)));
                    }
                    if let Some(scene) = &mut entities.scene
                        && !scene.is_complete()
                    {
                        scene.load_tick(&mut world);
                        // Placed models never bring their own cameras along.
                        for &key in scene.node_cameras().values() {
                            world.remove_entity(key);
                        }
                        let known: HashSet<EntityKey> = entities.meshes.iter().map(|(k, _)| *k).collect();
                        for &key in scene.node_entities().values().flatten() {
                            if !known.contains(&key)
                                && let Some(mesh) = world.get_entity::<Mesh>(key)
                            {
                                entities.meshes.push((key, mesh.transform));
                            }
                        }
                        if entities.emitters.is_empty() {
                            entities.emitters = scene
                                .node_emitters()
                                .values()
                                .filter_map(|&key| Some((key, world.get_entity::<ParticleEmitter>(key)?.transform)))
                                .collect();
                        }
                    }
                }
                _ => {}
            }
            if entities.meshes.len() + entities.emitters.len() != spawned {
                changed = true;
                entities.applied = None;
            }

            if entities.applied.as_ref() == Some(object) {
                continue;
            }
            let matrix = object.data.matrix();
            let material = match &object.data.kind {
                ObjectKind::Shape { material, .. } => Some(material.factors()),
                _ => None,
            };
            for &(key, base) in &entities.meshes {
                if let Some(mesh) = world.get_entity_mut::<Mesh>(key) {
                    mesh.transform = dmat4(matrix) * base;
                    if let Some(material) = material {
                        mesh.material = material;
                    }
                }
            }
            for &(key, base) in &entities.emitters {
                if let Some(emitter) = world.get_entity_mut::<ParticleEmitter>(key) {
                    emitter.transform = matrix * base;
                }
            }
            entities.applied = Some(object.clone());
        }
        drop(world);

        let after = self.object_entities.values().map(|e| e.meshes.len()).sum::<usize>();
        if changed || before != after {
            let map = self
                .object_entities
                .iter()
                .flat_map(|(&id, e)| e.meshes.iter().map(move |&(key, _)| (key, id)))
                .collect();
            self.state.lock().expect("editor state mutex poisoned").entity_objects = map;
        }
    }

    fn apply_edits(&self, engine: &mut Engine) {
        let mut s = self.state.lock().expect("editor state mutex poisoned");
        let Some(cam_key) = s.editor_camera_key else { return };
        let viewed = s.viewed_camera();
        if let Some(idx) = viewed {
            s.ensure_node_edit(idx);
        }
        let preview = viewed.and_then(|idx| {
            let mut camera = s.node_edits.get(&idx)?.camera.clone()?;
            let (world, fov, _) = crate::animation::posed_camera(&s, idx).unwrap_or((s.node_world(idx), None, None));
            if let Some(fov) = fov {
                camera.fov_y_deg = fov.to_degrees();
            }
            Some((world, camera))
        });
        let (exposure, auto_exposure) = match s.view_physical() {
            Some(physical) => (physical.camera_exposure(), physical.auto_exposure),
            None => (s.camera_settings.exposure(), s.camera_settings.auto_exposure),
        };
        drop(s);

        let mut world = engine.world();
        let Some(cam) = world.get_entity_mut::<Camera>(cam_key) else { return };
        cam.exposure = exposure;
        cam.auto_exposure = auto_exposure;
        match preview {
            Some((node_world, edit)) => {
                cam.eye = dvec3(node_world.extract_translation());
                cam.target = cam.eye + dvec3(node_world.transform_vec3(-Vec3::unit_z()).normalized());
                cam.up = node_world.transform_vec3(Vec3::unit_y()).normalized();
                cam.fovy = edit.fov_y_deg.to_radians();
                cam.near = edit.near;
                cam.far = edit.far.unwrap_or(INFINITE_FAR);
                cam.aspect = edit.aspect;
                cam.depth_of_field = edit.physical.and_then(|p| p.depth_of_field());
                cam.shutter_speed = edit.physical.map(|p| p.shutter_speed);
            }
            None => {
                cam.fovy = EDITOR_FOV_Y_DEG.to_radians();
                cam.near = EDITOR_NEAR;
                cam.far = EDITOR_FAR;
                cam.aspect = None;
                cam.depth_of_field = None;
                cam.shutter_speed = None;
            }
        }
    }

    /// Rebuilds a node's emitter from its edited `ParticleData` when they differ, keeping the
    /// emitter's placement, seed, visibility and clock.
    fn apply_particle_edits(&mut self, engine: &mut Engine) {
        let Some(scene) = &self.scene else { return };
        if scene.node_emitters().is_empty() {
            return;
        }
        let mut s = self.state.lock().expect("editor state mutex poisoned");
        let bursts: Vec<(EntityKey, u32)> = std::mem::take(&mut s.particle_bursts)
            .into_iter()
            .filter_map(|(node, count)| Some((*scene.node_emitters().get(&node)?, count)))
            .collect();
        let edits: Vec<(EntityKey, ParticleData)> = scene
            .node_emitters()
            .iter()
            .filter_map(|(node, &key)| Some((key, s.node_edits.get(node)?.particles.clone()?)))
            .collect();
        drop(s);

        let mut world = engine.world();
        for (key, data) in edits {
            let Some(emitter) = world.get_entity_mut::<ParticleEmitter>(key) else { continue };
            let edited = ParticleEmitter {
                time: emitter.time,
                bursts: emitter.bursts,
                enabled: emitter.enabled,
                ..data.emitter(emitter.transform, emitter.seed)
            };
            if *emitter != edited {
                *emitter = edited;
            }
        }
        for (key, count) in bursts {
            if let Some(emitter) = world.get_entity_mut::<ParticleEmitter>(key) {
                emitter.burst(count);
            }
        }
    }

    /// Keeps the scene's clips in step with the edited ones and, while the Animation panel
    /// previews, poses the viewport at its playhead (advancing it while playing). Stopping the
    /// preview puts every animated value back.
    fn preview_animation(&mut self, engine: &mut Engine, delta: f32) {
        let Some(scene) = &mut self.scene else { return };
        let mut s = self.state.lock().expect("editor state mutex poisoned");
        let data = crate::animation::to_clip_data(&s.clips, &s.lights);
        let edited = data != self.scene_clips;
        if edited {
            scene.set_clip_data(&data);
            self.scene_clips = data;
        }
        let (mut punctual, mut area) = (HashMap::new(), HashMap::new());
        for (id, (is_area, index)) in crate::animation::light_indices(&s.lights) {
            if let Some(&key) = self.light_entities.get(&id) {
                if is_area { area.insert(index, key) } else { punctual.insert(index, key) };
            }
        }
        // `sync_lights` re-applies every light before this, so a posed node's light moves with it
        // only while previewing.
        let nodes: HashMap<usize, EntityKey> = s
            .lights
            .iter()
            .filter_map(|l| Some((l.node?, *self.light_entities.get(&l.id)?)))
            .collect();
        let state = &mut *s;
        let pose = match (&mut state.timeline.all, state.timeline.preview, state.timeline.clip.and_then(|c| state.clips.get(c))) {
            (Some(all), ..) => {
                if all.playing {
                    all.time += delta;
                }
                Some((Previewed::All, all.time))
            }
            (None, true, Some(clip)) => {
                if state.timeline.playing {
                    state.timeline.advance(clip, delta);
                }
                state.timeline.clip.map(|c| (Previewed::Clip(c), state.timeline.time))
            }
            _ => None,
        };
        drop(s);

        let mut world = engine.world();
        scene.set_light_bindings(punctual, area, nodes);
        let switched = pose.map(|(previewed, _)| previewed) != self.previewed;
        // A clip that changed may no longer animate something it did.
        if (switched || edited) && self.previewed.is_some() {
            scene.reset_animation(&mut world);
            // Animated nodes went back to their glTF transforms; put the edited ones back.
            self.applied_transforms.clear();
            // The weather went back to what it was when first animated; an edit since then wins.
            self.pushed_weather = None;
        }
        self.previewed = pose.map(|(previewed, _)| previewed);
        match pose {
            Some((Previewed::Clip(clip), time)) => scene.pose(&mut world, clip, time),
            Some((Previewed::All, time)) => scene.pose_all(&mut world, time),
            None => {}
        }
    }

    /// Pushes node world transforms into their mesh entities whenever a node
    /// edit changes or new meshes have streamed in.
    fn apply_node_transforms(&mut self, engine: &mut Engine) {
        let Some(scene) = &self.scene else { return };
        let loaded: usize = scene.node_entities().values().map(Vec::len).sum();

        let mut s = self.state.lock().expect("editor state mutex poisoned");
        let mut snapshot: TransformSnapshot = s
            .node_edits
            .iter()
            .map(|(&idx, e)| {
                let [tx, ty, tz] = e.translation;
                let [rx, ry, rz, rw] = e.rotation;
                let [sx, sy, sz] = e.scale;
                (idx, [tx, ty, tz, rx, ry, rz, rw, sx, sy, sz])
            })
            .collect();
        snapshot.sort_unstable_by_key(|(idx, _)| *idx);

        let mut deleted: Vec<usize> = s.deleted_nodes.iter().copied().collect();
        deleted.sort_unstable();
        if snapshot == self.applied_transforms && loaded == self.applied_entities && deleted == self.applied_deleted {
            return;
        }

        if loaded != self.applied_entities {
            s.entity_nodes = scene
                .node_entities()
                .iter()
                .flat_map(|(&node, keys)| keys.iter().map(move |&key| (key, node)))
                .collect();
        }

        // Deleted nodes collapse to a point until saved (meshes have no visibility flag), which
        // keeps undo a matter of restoring their transform.
        let worlds: HashMap<usize, ultraviolet::Mat4> = scene
            .node_entities()
            .keys()
            .map(|&node| {
                let world = s.node_world(node);
                let world = if s.is_node_deleted(node) { world * Mat4::from_scale(0.0) } else { world };
                (node, world)
            })
            .collect();
        let emitters: Vec<(EntityKey, Mat4, bool)> = scene
            .node_emitters()
            .iter()
            .map(|(&node, &key)| (key, s.node_world(node), !s.is_node_deleted(node)))
            .collect();
        drop(s);

        let mut world = engine.world();
        for (node, keys) in scene.node_entities() {
            for &key in keys {
                if let Some(mesh) = world.get_entity_mut::<Mesh>(key) {
                    // shortcut: the editor composes node worlds in f32, so edited scenes far from the world's origin lose precision; compose in f64 when that matters.
                    mesh.transform = dmat4(worlds[node]);
                }
            }
        }
        for (key, transform, enabled) in emitters {
            if let Some(emitter) = world.get_entity_mut::<ParticleEmitter>(key) {
                emitter.transform = transform;
                emitter.enabled = enabled;
            }
        }

        self.applied_transforms = snapshot;
        self.applied_entities = loaded;
        self.applied_deleted = deleted;
    }

    fn sync_assets(&mut self) {
        let mut s = self.state.lock().expect("editor state mutex poisoned");
        if std::mem::take(&mut s.assets.refresh_requested) {
            self.refresh_project_files(&mut s);
        }
        let dir = s.project_dir.clone();
        self.asset_worker.sync(&mut s.assets, dir.as_deref());
    }

    /// Runs builds on a background thread, streaming their output into the build log.
    fn handle_build(&mut self) {
        let state = Arc::clone(&self.state);
        let mut s = state.lock().expect("editor state mutex poisoned");

        if let Some(rx) = &self.build_events {
            let mut finished = None;
            for event in rx.try_iter() {
                match event {
                    BuildEvent::Line(line) => s.build.log.push(line),
                    BuildEvent::Finished(result) => finished = Some(result),
                }
            }
            let overflow = s.build.log.len().saturating_sub(BUILD_LOG_LINES);
            s.build.log.drain(..overflow);

            if let Some(result) = finished {
                let kind = s.build.running.take().unwrap_or(BuildKind::Development);
                self.build_events = None;
                match result {
                    Ok(output) => {
                        s.status = format!(
                            "{kind} build finished: {} ({} assets, {})",
                            output.executable.display(),
                            output.assets,
                            build_tool::format_bytes(output.stored_bytes)
                        );
                        let line = s.status.clone();
                        s.build.log.push(line);
                        s.build.last_output = Some(output.executable);
                    }
                    Err(e) => {
                        s.status = format!("{kind} build failed: {e}");
                        let line = s.status.clone();
                        s.build.log.push(line);
                        s.build.show_log = true;
                    }
                }
                self.refresh_project_files(&mut s);
            }
        }

        let Some(kind) = s.build.requested.take() else { return };
        if s.build.running.is_some() {
            return;
        }
        let Some(dir) = s.project_dir.clone() else { return };
        if let Some((project, _)) = self.pending_project.take() {
            if let Err(e) = project.save(&dir) {
                s.status = format!("Saving project settings failed: {e}");
                return;
            }
            self.saved_project = Some(project);
        }

        let (tx, rx) = mpsc::channel();
        let options = BuildOptions::new(dir, kind);
        let spawned = std::thread::Builder::new().name("build".into()).spawn(move || {
            let lines = tx.clone();
            let result = build_tool::build(&options, &mut |line| {
                let _ = lines.send(BuildEvent::Line(line));
            });
            let _ = tx.send(BuildEvent::Finished(result.map_err(|e| e.to_string())));
        });
        if let Err(e) = spawned {
            s.status = format!("Starting build failed: {e}");
            return;
        }

        self.build_events = Some(rx);
        s.build.running = Some(kind);
        s.build.log.clear();
        s.build.last_output = None;
        s.build.show_log = true;
        s.status = format!("Building {kind}… (uses the saved scene files)");
    }

    /// Watches the scene file and, given its document, every external buffer and image.
    fn setup_watcher(&mut self, scene_path: &Path, doc: Option<&gltf_api::Document>) {
        use notify::Watcher;

        let base = scene_path.parent().unwrap_or(Path::new("."));
        let mut files = vec![scene_path.to_path_buf()];
        if let Some(doc) = doc {
            let uris = doc
                .buffers()
                .filter_map(|b| match b.source() { gltf_api::buffer::Source::Uri(uri) => Some(uri), _ => None })
                .chain(doc.images().filter_map(|i| match i.source() { gltf_api::image::Source::Uri { uri, .. } => Some(uri), _ => None }));
            files.extend(uris.filter(|uri| !uri.starts_with("data:")).map(|uri| base.join(uri)));
        }
        let dirs: HashSet<PathBuf> = files.iter().map(|f| f.parent().unwrap_or(Path::new(".")).to_path_buf()).collect();
        let files: HashSet<PathBuf> = files.into_iter().collect();

        let (tx, rx) = mpsc::channel();
        // Watch the folders, not the files: a save that renames a new file over a watched one
        // (ours or another tool's) would leave a file watch on the replaced file.
        let mut watcher = match notify::RecommendedWatcher::new(
            move |res: notify::Result<notify::Event>| {
                if res.as_ref().map_or(true, |e| e.paths.iter().any(|p| files.contains(p))) {
                    let _ = tx.send(res);
                }
            },
            notify::Config::default(),
        ) {
            Ok(w) => w,
            Err(e) => { log::warn!("file watcher init failed: {e}"); return; }
        };
        for dir in &dirs {
            if let Err(e) = watcher.watch(dir, notify::RecursiveMode::NonRecursive) {
                log::warn!("could not watch {}: {e}", dir.display());
            }
        }

        self.watcher = Some(watcher);
        self.watch_rx = Some(rx);
    }

    fn check_file_changes(&mut self, engine: &mut Engine) {
        use notify::EventKind;

        let changed = match &self.watch_rx {
            None => return,
            // Drain every event, so none of a save's events linger past the ignore window.
            Some(rx) => rx
                .try_iter()
                .filter(|res| matches!(res, Ok(notify::Event { kind: EventKind::Modify(_) | EventKind::Create(_), .. })))
                .count()
                > 0,
        };

        let now = Instant::now();
        if changed && self.ignore_changes_until.is_none_or(|t| now >= t) {
            self.reload_due = Some(now + RELOAD_QUIET);
            self.reload_retries = 0;
        }

        if self.pending_gltf.is_none() && self.reload_due.is_some_and(|t| now >= t) {
            self.reload_due = None;
            // Reloading would drop the unsaved changes, so ask first.
            let mut s = self.state.lock().expect("editor state mutex poisoned");
            if s.is_dirty() {
                s.prompt.get_or_insert(Prompt::Reload);
            } else {
                drop(s);
                self.start_reload(engine);
            }
        }
    }

    /// Acts on the answer to `EditorState::prompt`.
    fn handle_prompt_answer(&mut self, engine: &mut Engine) {
        let (prompt, answer, file) = {
            let mut s = self.state.lock().expect("editor state mutex poisoned");
            let Some(answer) = s.prompt_answer.take() else { return };
            (s.prompt.take(), answer, s.file_path.clone())
        };
        match (prompt, answer) {
            (Some(Prompt::Exit), PromptAnswer::Yes) => {
                let mut s = self.state.lock().expect("editor state mutex poisoned");
                s.save_requested = true;
                s.exit_after_save = true;
            }
            (Some(Prompt::Exit), PromptAnswer::No) => {
                if let Some(file) = &file {
                    remove_recovery(file);
                }
                self.state.lock().expect("editor state mutex poisoned").close_guard.exit();
            }
            (Some(Prompt::Reload), PromptAnswer::Yes) => self.start_reload(engine),
            (Some(Prompt::Recover(recovery)), PromptAnswer::Yes) => {
                if let Some(file) = file {
                    self.start_restore(engine, file, &recovery);
                }
            }
            (Some(Prompt::Recover(recovery)), PromptAnswer::No) => {
                let _ = std::fs::remove_file(recovery);
            }
            _ => {}
        }
    }

    /// Writes the recovery copy once the scene has had changes it doesn't for `AUTOSAVE_DELAY`.
    /// Nothing is written while the scene matches its file or the last recovery copy.
    fn autosave(&mut self) {
        let mut s = self.state.lock().expect("editor state mutex poisoned");
        let Some(path) = s.file_path.clone() else { return };
        let snapshot = s.snapshot();
        if !s.is_dirty() || self.autosaved.as_ref() == Some(&snapshot) {
            self.unsaved_since = None;
            return;
        }
        let since = *self.unsaved_since.get_or_insert_with(Instant::now);
        if since.elapsed() < AUTOSAVE_DELAY {
            return;
        }
        let recovery = recovery_path(&path);
        match crate::export::write_gltf(&s, &recovery) {
            Ok(()) => {
                s.status = format!("Auto-saved unsaved changes to {}", recovery.file_name().unwrap_or_default().to_string_lossy());
                self.autosaved = Some(snapshot);
            }
            Err(e) => s.status = format!("Auto-save failed: {e:#}"),
        }
        self.unsaved_since = None;
    }

    fn editor_camera_pose(&self, engine: &mut Engine) -> Option<(DVec3, DVec3)> {
        let key = self.state.lock().expect("editor state mutex poisoned").editor_camera_key?;
        engine.world().get_entity::<Camera>(key).map(|cam| (cam.eye, cam.target))
    }

    fn restore_editor_camera_pose(&self, engine: &mut Engine, pose: Option<(DVec3, DVec3)>) {
        let Some((eye, target)) = pose else { return };
        let Some(key) = self.state.lock().expect("editor state mutex poisoned").editor_camera_key else { return };
        if let Some(cam) = engine.world().get_entity_mut::<Camera>(key) {
            cam.eye = eye;
            cam.target = target;
        }
    }
}

fn build_scene_nodes(doc: &gltf_api::Document) -> Vec<SceneNode> {
    let root_nodes: Vec<_> = doc.default_scene()
        .map(|s| s.nodes().collect::<Vec<_>>())
        .unwrap_or_else(|| doc.nodes().collect::<Vec<_>>());
    root_nodes.iter().map(node_snapshot).collect()
}

fn node_snapshot(node: &gltf_api::Node) -> SceneNode {
    SceneNode {
        index: node.index(),
        name: node.name().unwrap_or("(unnamed)").to_string(),
        kind: if let Some(mesh) = node.mesh() {
            NodeKind::Mesh(mesh.name().unwrap_or("").to_string())
        } else if node.camera().is_some() {
            NodeKind::Camera
        } else if node.light().is_some() {
            NodeKind::Light
        } else if ParticleData::read(node).is_some() {
            NodeKind::Particles
        } else {
            NodeKind::Empty
        },
        children: node.children().map(|c| node_snapshot(&c)).collect(),
    }
}

/// A model URI from a scene file as the absolute path the editor loads it from.
fn model_path(scene_file: &Path, uri: &str) -> String {
    let uri = engine::gltf::external_uri(uri).map(|u| u.into_owned()).unwrap_or_else(|| uri.to_string());
    engine::assets::path::resolve_relative(scene_file, &uri).to_string_lossy().into_owned()
}

/// Deletes the scene's recovery copy, if any: it holds nothing the scene file doesn't.
fn remove_recovery(scene: &Path) {
    let _ = std::fs::remove_file(recovery_path(scene));
}

/// Keeps the world's one `Ocean` in line with `value`. The scene loader adds the file's own too.
fn sync_ocean(world: &mut World, value: Option<Ocean>) {
    if world.get_entities::<Ocean>().into_iter().eq(value.as_ref()) {
        return;
    }
    let keys: Vec<_> = world.get_entity_handles::<Ocean>().iter().map(|h| h.id).collect();
    for key in keys {
        world.remove_entity(key);
    }
    if let Some(ocean) = value {
        world.add_entity(ocean);
    }
}

/// Keeps the world's one `Weather` in line with `value`. It changes itself every tick (the clock
/// runs, `current` blends, surfaces soak, dry and snow over), so an edit is written into it: the
/// clock keeps its hour and the wetness and snow cover their values unless that itself was edited,
/// and `current` and `clock` carry on. The scene loader adds the file's own too.
fn sync_weather(engine: &mut Engine, value: Option<Weather>, pushed: &mut Option<Weather>) {
    let mut world = engine.world();
    let keys: Vec<_> = world.get_entity_handles::<Weather>().iter().map(|h| h.id).collect();
    if keys.len() == usize::from(value.is_some()) && *pushed == value {
        return;
    }
    for &key in keys.iter().skip(usize::from(value.is_some())) {
        world.remove_entity(key);
    }
    if let Some(value) = value {
        match keys.first().and_then(|&key| world.get_entity_mut::<Weather>(key)) {
            Some(live) => {
                let time = if pushed.is_none_or(|p| p.time != value.time) { value.time } else { live.time };
                let wetness = if pushed.is_none_or(|p| p.wetness != value.wetness) { value.wetness } else { live.wetness };
                let snow_cover = if pushed.is_none_or(|p| p.snow_cover != value.snow_cover) { value.snow_cover } else { live.snow_cover };
                *live = Weather { time, wetness, snow_cover, current: live.current, clock: live.clock, ..value };
            }
            None => {
                world.add_entity(value);
            }
        }
    }
    *pushed = value;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_world_keeps_one_ocean_as_edited() {
        let mut world = World::default();
        let edited = Ocean { sea_level: 2.0, ..Ocean::default() };
        sync_ocean(&mut world, Some(edited.clone()));
        // The scene loader's own, arriving later.
        world.add_entity(Ocean::default());
        sync_ocean(&mut world, Some(edited.clone()));
        assert_eq!(world.get_entities::<Ocean>(), [&edited]);
        sync_ocean(&mut world, None);
        assert!(world.get_entities::<Ocean>().is_empty());
    }
}
