use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use engine_core::entity::EntityKey;
use gltf_api::Document;
use ultraviolet::{Mat4, Vec3};

pub use engine::gltf::camera::{FocusSettings, PhysicalCamera};
pub use engine::gltf::lights::LightData;
use engine::rendering::environment::Weather;
use engine::rendering::ocean::Ocean;
pub use engine::gltf::terrain::{LayerData, TerrainData, VegetationData};
pub use engine::gltf::objects::{ObjectKind, SceneObject as ObjectData, Shape, ShapeMaterial};
pub use project::{CameraSettings, GiSettings, ImageSettings, QualitySettings, ViewSettings};

use crate::animation::{EditorClip, Timeline};
use crate::asset_browser::AssetBrowserState;
use crate::history::History;
use engine::gltf::particles::ParticleData;
use engine::windowed::CloseGuard;
use crate::math;
use build_tool::BuildKind;
use project::Project;
use crate::recent::RecentProjects;

pub type SharedState = Arc<Mutex<EditorState>>;

#[derive(Clone, Debug)]
pub struct SceneNode {
    pub index: usize,
    pub name: String,
    pub kind: NodeKind,
    pub children: Vec<SceneNode>,
}

#[derive(Clone, Debug)]
pub enum NodeKind {
    Mesh(String),
    Camera,
    /// Carries a `KHR_lights_punctual` light, which is edited as a `SceneLight`.
    Light,
    /// Carries a particle emitter (`blackbird_particles` in its `extras`), edited through `NodeEdit::particles`.
    Particles,
    Empty,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NodeEdit {
    /// Empty means unnamed.
    pub name: String,
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
    pub base_color: Option<[f32; 4]>,
    pub metallic_factor: Option<f32>,
    pub roughness_factor: Option<f32>,
    pub emissive_factor: Option<[f32; 3]>,
    pub camera: Option<CameraEdit>,
    /// The node's particle emitter, if it has one.
    pub particles: Option<ParticleData>,
}

/// A perspective camera's glTF settings plus its Blackbird `extras`.
#[derive(Clone, Debug, PartialEq)]
pub struct CameraEdit {
    pub fov_y_deg: f32,
    pub near: f32,
    /// `None` is an infinite far plane.
    pub far: Option<f32>,
    /// Width / height. `None` follows the viewport.
    pub aspect: Option<f32>,
    /// `None` uses the project exposure.
    pub physical: Option<PhysicalCamera>,
}

impl Default for NodeEdit {
    fn default() -> Self {
        Self {
            name: String::new(),
            translation: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            base_color: None,
            metallic_factor: None,
            roughness_factor: None,
            emissive_factor: None,
            camera: None,
            particles: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GizmoMode {
    #[default]
    Translate,
    Rotate,
    Scale,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Selection {
    GltfNode(usize),
    Light(usize),
    /// `EditorObject::id`.
    Object(u64),
    /// The scene's weather (`EditorState::weather`).
    Weather,
    /// The scene's terrain (`EditorState::terrain`).
    Terrain,
    /// The scene's sea (`EditorState::ocean`).
    Ocean,
}

#[derive(Clone, Debug, PartialEq)]
pub enum LightKind {
    Sky,
    Point,
    Spot,
    Area,
}

/// Editor-only presentation of a light.
pub trait LightDataExt {
    fn icon(&self) -> &'static str;
    fn label(&self) -> &'static str;
    fn default_for(kind: LightKind) -> Self;
}

impl LightDataExt for LightData {
    fn icon(&self) -> &'static str {
        match self {
            LightData::Sky { .. }   => "☀",
            LightData::Point { .. } => "💡",
            LightData::Spot { .. }  => "◎",
            LightData::Area { .. }  => "▪",
        }
    }

    fn label(&self) -> &'static str {
        match self {
            LightData::Sky { .. }   => "☀ Sky Light",
            LightData::Point { .. } => "💡 Point Light",
            LightData::Spot { .. }  => "◎ Spot Light",
            LightData::Area { .. }  => "▪ Area Light",
        }
    }

    fn default_for(kind: LightKind) -> Self {
        match kind {
            LightKind::Sky => LightData::Sky {
                color: [0.8, 0.9, 1.0],
                intensity: 5.0,
                direction: [-0.3, -1.0, 0.2],
            },
            LightKind::Point => LightData::Point {
                position: [0.0, 2.0, 0.0],
                color: [1.0, 1.0, 1.0],
                intensity: 80.0,
                radius: 10.0,
                source_radius: 0.0,
            },
            LightKind::Spot => LightData::Spot {
                position: [0.0, 3.0, 0.0],
                direction: [0.0, -1.0, 0.0],
                color: [1.0, 1.0, 1.0],
                intensity: 80.0,
                radius: 10.0,
                source_radius: 0.0,
                inner_angle: 15.0_f32.to_radians(),
                outer_angle: 30.0_f32.to_radians(),
            },
            LightKind::Area => LightData::Area {
                position: [0.0, 3.0, 0.0],
                right: [1.0, 0.0, 0.0],
                up: [0.0, 0.0, -1.0],
                color: [1.0, 1.0, 1.0],
                intensity: 15.0,
            },
        }
    }
}

/// The plugin keeps one entity per light id, spawning and despawning to match `lights`.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneLight {
    pub id: u64,
    pub data: LightData,
    /// glTF node carrying the light's `KHR_lights_punctual` entry, if it was loaded from one.
    pub node: Option<usize>,
}

/// A shape, placed model or player start (`engine::gltf::objects`). The plugin keeps its
/// entities in sync. A model's `uri` is an absolute path while in the editor; save writes it
/// relative to the scene file.
#[derive(Clone, Debug, PartialEq)]
pub struct EditorObject {
    pub id: u64,
    pub data: ObjectData,
}

impl EditorObject {
    pub fn icon(&self) -> &'static str {
        match self.data.kind {
            ObjectKind::Shape { .. } => "⬛",
            ObjectKind::Model { .. } => "📦",
            ObjectKind::PlayerStart => "🚶",
        }
    }
}

/// A question the editor is waiting on the user for.
#[derive(Clone, Debug, PartialEq)]
pub enum Prompt {
    /// The window's close button was pressed with unsaved changes.
    Exit,
    /// The scene file changed on disk while there are unsaved changes.
    Reload,
    /// The opened scene has a recovery file newer than itself.
    Recover(PathBuf),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PromptAnswer {
    /// Exit: save, then exit. Reload: reload. Recover: restore.
    Yes,
    /// Exit: exit without saving. Reload: keep the changes. Recover: discard the recovery file.
    No,
    /// Exit only: stay.
    Cancel,
}

/// Where auto-save keeps an unsaved scene's recovery copy: a hidden file beside it, so the
/// scene's relative URIs still resolve from it.
pub fn recovery_path(scene: &Path) -> PathBuf {
    let name = scene.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    scene.with_file_name(format!(".{name}.autosave.gltf"))
}

/// What the Add menu creates.
#[derive(Clone, Debug, PartialEq)]
pub enum AddKind {
    Light(LightKind),
    Shape(Shape),
    /// Absolute path of a `.gltf` in the project.
    Model(PathBuf),
    PlayerStart,
    /// A glTF camera node at the editor camera's view.
    Camera,
    /// The scene's weather (one per scene).
    Weather,
    /// The scene's terrain (one per scene), centred on the placement.
    Terrain,
    /// The scene's sea (one per scene), at the placement's height.
    Ocean,
}

/// A terrain file the inspector's "…" button asks the plugin to pick with a file dialog.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TerrainFile {
    Heightmap,
    Splat,
    Albedo(usize),
    Normal(usize),
    MetallicRoughness(usize),
    /// A plant's model (`.gltf` / `.glb`), by index in `TerrainData::vegetation`.
    Plant(usize),
}

impl TerrainFile {
    /// The path this names in `terrain`, if its layer exists.
    pub fn slot(self, terrain: &mut TerrainData) -> Option<&mut Option<String>> {
        match self {
            TerrainFile::Heightmap | TerrainFile::Plant(_) => None,
            TerrainFile::Splat => Some(&mut terrain.splat),
            TerrainFile::Albedo(i) => terrain.layers.get_mut(i).map(|l| &mut l.albedo),
            TerrainFile::Normal(i) => terrain.layers.get_mut(i).map(|l| &mut l.normal),
            TerrainFile::MetallicRoughness(i) => terrain.layers.get_mut(i).map(|l| &mut l.metallic_roughness),
        }
    }

    /// Sets the file to `path`.
    pub fn set(self, terrain: &mut TerrainData, path: String) {
        match self {
            TerrainFile::Heightmap => terrain.heightmap = path,
            TerrainFile::Plant(i) => {
                if let Some(plant) = terrain.vegetation.get_mut(i) {
                    plant.mesh = path;
                }
            }
            other => {
                if let Some(slot) = other.slot(terrain) {
                    *slot = Some(path);
                }
            }
        }
    }
}

/// Where the Add menu's pick ray met the scene: the point, the surface normal there, and the
/// view direction (for facing new objects away from the camera).
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    pub point: Vec3,
    pub normal: Vec3,
    pub view_dir: Vec3,
    /// The editor camera's eye and forward direction (new cameras start at its view).
    pub eye: Vec3,
    pub forward: Vec3,
}

/// Everything undo / redo restores. `node_edits` only holds edits that differ from the loaded
/// node, so selecting a node (which seeds an edit) isn't a step.
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    node_edits: Vec<(usize, NodeEdit)>,
    deleted_nodes: BTreeSet<usize>,
    /// Nodes added since the scene loaded and not deleted (`added_nodes`).
    added_nodes: BTreeSet<usize>,
    lights: Vec<SceneLight>,
    objects: Vec<EditorObject>,
    main_camera: Option<usize>,
    clips: Vec<EditorClip>,
    weather: Option<Weather>,
    terrain: Option<TerrainData>,
    ocean: Option<Ocean>,
}

#[derive(Default)]
pub struct BuildState {
    pub requested: Option<BuildKind>,
    pub running: Option<BuildKind>,
    pub log: Vec<String>,
    pub show_log: bool,
    /// Executable produced by the last successful build.
    pub last_output: Option<PathBuf>,
}

pub struct EditorState {
    pub recent_projects: RecentProjects,

    pub project: Option<Project>,
    pub project_dir: Option<PathBuf>,
    /// Scenes in the project's scenes dir, refreshed by the plugin when they can change.
    pub project_scenes: Vec<String>,

    pub file_path: Option<PathBuf>,
    pub document: Option<Document>,
    pub scene_nodes: Vec<SceneNode>,
    /// Child node index → parent node index.
    pub node_parents: HashMap<usize, usize>,
    /// Mesh entity → glTF node it was loaded from. Filled by the plugin as the
    /// scene streams in.
    pub entity_nodes: HashMap<EntityKey, usize>,

    pub selected: Option<Selection>,
    pub node_edits: HashMap<usize, NodeEdit>,
    /// Animation clips (`blackbird_animations`), edited in the Animation panel.
    pub clips: Vec<EditorClip>,
    pub timeline: Timeline,
    /// Each edited node as loaded, to tell real edits from seeded ones.
    node_baselines: HashMap<usize, NodeEdit>,
    /// Deleted glTF nodes (their subtrees go with them): collapsed in the viewport, detached from
    /// the scene on save.
    pub deleted_nodes: HashSet<usize>,
    /// Nodes the editor appended to `document` (Add ▸ Camera) since it loaded. They stay in the
    /// document; undoing an add hides one as deleted, so save detaches it.
    added_nodes: HashSet<usize>,
    pub gizmo_mode: GizmoMode,

    pub editor_camera_key: Option<EntityKey>,
    pub camera_settings: CameraSettings,
    /// The camera is being looked around, orbited or panned with a held mouse button.
    pub camera_dragging: bool,
    /// The View menu (`gizmos`: markers for unselected lights and objects; the selection's gizmo
    /// is always drawn) and the GI settings, mirrored from the renderer's debug flags by the UI each
    /// frame and saved in `project.json` with the camera settings.
    pub view_settings: ViewSettings,
    pub gi_settings: GiSettings,
    pub quality: QualitySettings,
    pub image_settings: ImageSettings,
    /// The Quality Presets window (View menu).
    pub show_quality_panel: bool,
    /// Set when a project's settings are loaded: the UI pushes them into the debug flags once.
    pub apply_view_settings: bool,
    /// The Global Illumination window (View menu).
    pub show_gi_panel: bool,

    pub lights: Vec<SceneLight>,
    pub objects: Vec<EditorObject>,
    /// The scene's weather, time of day, clouds, wind, fog and rain, saved in the root
    /// `extras.blackbird_weather.weather`; the clock's `hour` is where it starts. `current` and
    /// `clock` aren't its own: the world's copy runs them.
    pub weather: Option<Weather>,
    /// The scene's terrain, saved in the root `extras.blackbird_terrain`, with absolute file paths
    /// (export writes them relative to the file, like models).
    pub terrain: Option<TerrainData>,
    /// The terrain file the inspector asked to pick, for the plugin's file dialog.
    pub terrain_pick: Option<TerrainFile>,
    /// The scene's sea, saved in the root `extras.blackbird_ocean`.
    pub ocean: Option<Ocean>,
    /// Mesh entity → object it belongs to. Filled by the plugin, used for picking.
    pub entity_objects: HashMap<EntityKey, u64>,
    next_id: u64,
    pub history: History<Snapshot>,
    /// The scene as last saved (or loaded). `None` with a document open means it was restored
    /// from a recovery file, so it differs from the file on disk.
    saved: Option<Snapshot>,
    /// Vetoes closing the window while there are unsaved changes.
    pub close_guard: CloseGuard,
    pub prompt: Option<Prompt>,
    /// The user's answer to `prompt`, for the plugin to act on.
    pub prompt_answer: Option<PromptAnswer>,
    pub exit_after_save: bool,

    pub camera_preview_node: Option<usize>,
    /// The viewport looks through the active camera (`animation::active_camera`), following cuts.
    pub preview_active_camera: bool,
    /// Node whose camera the player renders from, saved in the scene's `extras`.
    pub main_camera: Option<usize>,
    /// Inspector "Burst" requests (emitter node, particle count), drained by the plugin.
    pub particle_bursts: Vec<(usize, u32)>,
    /// Particles the inspector's Burst button spawns.
    pub burst_size: u32,

    pub new_project_requested: bool,
    pub open_project_requested: bool,
    pub open_recent_path: Option<PathBuf>,
    pub open_requested: bool,
    pub export_requested: bool,
    pub save_requested: bool,
    pub import_requested: bool,
    pub new_project_path: Option<(PathBuf, String)>,
    pub open_project_path: Option<PathBuf>,
    pub load_path: Option<PathBuf>,
    pub export_path: Option<PathBuf>,
    pub import_path: Option<PathBuf>,

    pub build: BuildState,
    pub assets: AssetBrowserState,

    pub status: String,
}

impl EditorState {
    pub fn new() -> SharedState {
        Arc::new(Mutex::new(Self {
            recent_projects: RecentProjects::load(),
            project: None,
            project_dir: None,
            project_scenes: Vec::new(),
            file_path: None,
            document: None,
            scene_nodes: Vec::new(),
            node_parents: HashMap::new(),
            entity_nodes: HashMap::new(),
            selected: None,
            node_edits: HashMap::new(),
            clips: Vec::new(),
            timeline: Timeline::default(),
            node_baselines: HashMap::new(),
            deleted_nodes: HashSet::new(),
            added_nodes: HashSet::new(),
            gizmo_mode: GizmoMode::default(),
            camera_preview_node: None,
            preview_active_camera: false,
            main_camera: None,
            particle_bursts: Vec::new(),
            burst_size: 100,
            editor_camera_key: None,
            camera_settings: CameraSettings::default(),
            camera_dragging: false,
            view_settings: ViewSettings::default(),
            gi_settings: GiSettings::default(),
            quality: QualitySettings::default(),
            image_settings: ImageSettings::default(),
            show_quality_panel: false,
            apply_view_settings: true,
            show_gi_panel: false,
            lights: Vec::new(),
            objects: Vec::new(),
            weather: None,
            terrain: None,
            terrain_pick: None,
            ocean: None,
            entity_objects: HashMap::new(),
            next_id: 1,
            history: History::default(),
            saved: None,
            close_guard: CloseGuard::default(),
            prompt: None,
            prompt_answer: None,
            exit_after_save: false,
            new_project_requested: false,
            open_project_requested: false,
            open_recent_path: None,
            open_requested: false,
            export_requested: false,
            save_requested: false,
            import_requested: false,
            new_project_path: None,
            open_project_path: None,
            load_path: None,
            export_path: None,
            import_path: None,
            build: BuildState::default(),
            assets: AssetBrowserState::default(),
            status: "No project loaded.".to_string(),
        }))
    }

    pub fn ensure_node_edit(&mut self, node_idx: usize) {
        if self.node_edits.contains_key(&node_idx) {
            return;
        }
        let mut edit = NodeEdit::default();
        if let Some(doc) = &self.document
            && let Some(node) = doc.nodes().nth(node_idx)
        {
            edit.name = node.name().unwrap_or_default().to_string();
            let (translation, rotation, scale) = node.transform().decomposed();
            edit.translation = translation;
            edit.rotation = rotation;
            edit.scale = scale;
            if let Some(mesh) = node.mesh()
                && let Some(prim) = mesh.primitives().next()
            {
                let mat = prim.material();
                let pbr = mat.pbr_metallic_roughness();
                edit.base_color = Some(pbr.base_color_factor());
                edit.metallic_factor = Some(pbr.metallic_factor());
                edit.roughness_factor = Some(pbr.roughness_factor());
                edit.emissive_factor = Some(mat.emissive_factor());
            }
            edit.particles = ParticleData::read(&node);
            if let Some(cam) = node.camera()
                && let gltf_api::camera::Projection::Perspective(p) = cam.projection()
            {
                edit.camera = Some(CameraEdit {
                    fov_y_deg: p.yfov().to_degrees(),
                    near: p.znear(),
                    far: p.zfar(),
                    aspect: p.aspect_ratio(),
                    physical: PhysicalCamera::read(&cam),
                });
            }
        }
        self.node_baselines.insert(node_idx, edit.clone());
        self.node_edits.insert(node_idx, edit);
    }

    /// Forgets node edits and baselines, for a new scene.
    pub fn clear_node_edits(&mut self) {
        self.node_edits.clear();
        self.node_baselines.clear();
        self.added_nodes.clear();
    }

    pub fn new_id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id
    }

    /// Whether the node or one of its ancestors was deleted.
    pub fn is_node_deleted(&self, node_idx: usize) -> bool {
        let mut current = Some(node_idx);
        while let Some(node) = current {
            if self.deleted_nodes.contains(&node) {
                return true;
            }
            current = self.node_parents.get(&node).copied();
        }
        false
    }

    pub fn snapshot(&self) -> Snapshot {
        let mut node_edits: Vec<_> = self
            .node_edits
            .iter()
            .filter(|(idx, edit)| self.node_baselines.get(idx) != Some(edit))
            .map(|(&idx, edit)| (idx, edit.clone()))
            .collect();
        node_edits.sort_by_key(|(idx, _)| *idx);
        Snapshot {
            node_edits,
            deleted_nodes: self.deleted_nodes.difference(&self.added_nodes).copied().collect(),
            added_nodes: self.added_nodes.difference(&self.deleted_nodes).copied().collect(),
            lights: self.lights.clone(),
            objects: self.objects.clone(),
            main_camera: self.main_camera,
            clips: self.clips.clone(),
            weather: self.weather,
            terrain: self.terrain.clone(),
            ocean: self.ocean.clone(),
        }
    }

    pub fn restore(&mut self, snapshot: Snapshot) {
        for (idx, edit) in &mut self.node_edits {
            if let Some(baseline) = self.node_baselines.get(idx) {
                *edit = baseline.clone();
            }
        }
        for (idx, edit) in snapshot.node_edits {
            self.node_edits.insert(idx, edit);
        }
        self.deleted_nodes = snapshot.deleted_nodes.into_iter().collect();
        self.deleted_nodes.extend(self.added_nodes.iter().filter(|n| !snapshot.added_nodes.contains(n)));
        self.lights = snapshot.lights;
        self.objects = snapshot.objects;
        self.main_camera = snapshot.main_camera;
        self.clips = snapshot.clips;
        self.weather = snapshot.weather;
        self.terrain = snapshot.terrain;
        self.ocean = snapshot.ocean;
        self.timeline.clamp(&self.clips);

        let names: HashMap<usize, String> = self.node_edits.iter().map(|(&idx, e)| (idx, e.name.clone())).collect();
        rename_nodes(&mut self.scene_nodes, &names);
        let valid = match &self.selected {
            Some(Selection::GltfNode(idx)) => !self.is_node_deleted(*idx),
            Some(Selection::Light(idx)) => *idx < self.lights.len(),
            Some(Selection::Object(id)) => self.objects.iter().any(|o| o.id == *id),
            Some(Selection::Weather) => self.weather.is_some(),
            Some(Selection::Terrain) => self.terrain.is_some(),
            Some(Selection::Ocean) => self.ocean.is_some(),
            None => true,
        };
        if !valid {
            self.selected = None;
        }
        if self.camera_preview_node.is_some_and(|idx| self.is_node_deleted(idx)) {
            self.camera_preview_node = None;
        }
    }

    /// Records the current scene as what's on disk.
    pub fn mark_saved(&mut self) {
        self.saved = Some(self.snapshot());
    }

    /// Marks the scene as differing from its file (it was restored from a recovery file).
    pub fn mark_unsaved(&mut self) {
        self.saved = None;
    }

    /// Whether the open scene has changes its file doesn't.
    pub fn is_dirty(&self) -> bool {
        self.document.is_some() && self.saved.as_ref() != Some(&self.snapshot())
    }

    pub fn undo(&mut self) {
        let now = self.snapshot();
        match self.history.undo(now) {
            Some(previous) => self.restore(previous),
            None => self.status = "Nothing to undo.".to_string(),
        }
    }

    pub fn redo(&mut self) {
        let now = self.snapshot();
        match self.history.redo(now) {
            Some(next) => self.restore(next),
            None => self.status = "Nothing to redo.".to_string(),
        }
    }

    /// Removes the selection from the scene. Lights on a deleted node go with it, and a light
    /// that was its node's only content takes the node along.
    pub fn delete_selected(&mut self) {
        match self.selected.take() {
            Some(Selection::GltfNode(idx)) => {
                self.deleted_nodes.insert(idx);
                let doomed: Vec<bool> =
                    self.lights.iter().map(|l| l.node.is_some_and(|n| self.is_node_deleted(n))).collect();
                let mut doomed = doomed.into_iter();
                self.lights.retain(|_| !doomed.next().unwrap_or(false));
                if self.main_camera.is_some_and(|n| self.is_node_deleted(n)) {
                    self.main_camera = None;
                }
                if self.camera_preview_node.is_some_and(|n| self.is_node_deleted(n)) {
                    self.camera_preview_node = None;
                }
            }
            Some(Selection::Light(idx)) if idx < self.lights.len() => {
                let light = self.lights.remove(idx);
                if let Some(node) = light.node
                    && self.node_kind(node).is_some_and(|k| matches!(k, NodeKind::Light))
                {
                    self.deleted_nodes.insert(node);
                }
            }
            Some(Selection::Object(id)) => self.objects.retain(|o| o.id != id),
            Some(Selection::Weather) => self.weather = None,
            Some(Selection::Terrain) => self.terrain = None,
            Some(Selection::Ocean) => self.ocean = None,
            _ => {}
        }
    }

    fn node_kind(&self, idx: usize) -> Option<&NodeKind> {
        fn find(nodes: &[SceneNode], idx: usize) -> Option<&NodeKind> {
            nodes.iter().find_map(|n| if n.index == idx { Some(&n.kind) } else { find(&n.children, idx) })
        }
        find(&self.scene_nodes, idx)
    }

    /// Adds a light or object at `placement` and selects it.
    pub fn add(&mut self, kind: AddKind, placement: Placement) {
        let Placement { point, normal, view_dir, eye, forward } = placement;
        // Facing away from the camera, upright.
        let heading = {
            let flat = Vec3::new(view_dir.x, 0.0, view_dir.z);
            if flat.mag_sq() > 1e-6 { math::quat_look(flat.normalized()) } else { [0.0, 0.0, 0.0, 1.0] }
        };
        let object = |name: &str, translation: Vec3, rotation, kind| ObjectData {
            name: name.to_string(),
            translation: translation.into(),
            rotation,
            scale: [1.0; 3],
            kind,
        };
        let data = match kind {
            AddKind::Light(kind) => {
                let mut data = LightData::default_for(kind);
                let position: [f32; 3] = (point + normal * LIGHT_OFFSET).into();
                match &mut data {
                    LightData::Sky { .. } => {}
                    LightData::Point { position: p, .. } => *p = position,
                    LightData::Spot { position: p, direction, .. } => {
                        *p = position;
                        *direction = (-normal).into();
                    }
                    LightData::Area { position: p, right, up, .. } => {
                        *p = position;
                        let r = math::rotate(math::quat_look(-normal), Vec3::unit_x());
                        let u = math::rotate(math::quat_look(-normal), Vec3::unit_y());
                        *right = (r * 0.5).into();
                        *up = (u * 0.5).into();
                    }
                }
                let id = self.new_id();
                self.lights.push(SceneLight { id, data, node: None });
                self.selected = Some(Selection::Light(self.lights.len() - 1));
                return;
            }
            AddKind::Shape(shape) => object(
                shape.label(),
                point + normal * shape.half_height(),
                math::quat_between(Vec3::unit_y(), normal),
                ObjectKind::Shape { shape, material: ShapeMaterial::default() },
            ),
            AddKind::Model(path) => {
                let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                object(&name, point, heading, ObjectKind::Model { uri: path.to_string_lossy().into_owned() })
            }
            AddKind::PlayerStart => object("Player Start", point, heading, ObjectKind::PlayerStart),
            AddKind::Weather => {
                self.weather.get_or_insert_with(Weather::default);
                self.selected = Some(Selection::Weather);
                return;
            }
            AddKind::Terrain => {
                // No heightmap yet: the inspector picks one, and the terrain appears once it loads.
                self.terrain.get_or_insert_with(|| TerrainData {
                    position: [point.x.into(), point.y.into(), point.z.into()],
                    layers: vec![LayerData::default()],
                    ..TerrainData::new(String::new())
                });
                self.selected = Some(Selection::Terrain);
                return;
            }
            AddKind::Ocean => {
                self.ocean.get_or_insert_with(|| Ocean { sea_level: point.y, ..Ocean::default() });
                self.selected = Some(Selection::Ocean);
                return;
            }
            AddKind::Camera => {
                match self.add_camera_node(eye, forward) {
                    Ok(node) => self.selected = Some(Selection::GltfNode(node)),
                    Err(e) => self.status = format!("Adding a camera failed: {e}"),
                }
                return;
            }
        };
        let id = self.new_id();
        self.objects.push(EditorObject { id, data });
        self.selected = Some(Selection::Object(id));
    }

    /// Appends a perspective camera node at `eye` looking along `forward` (upright) to the default
    /// scene and returns its index.
    fn add_camera_node(&mut self, eye: Vec3, forward: Vec3) -> anyhow::Result<usize> {
        let mut root = self.document.as_ref().ok_or_else(|| anyhow::anyhow!("no scene open"))?.as_json().clone();
        let camera = root.cameras.len();
        let node = root.nodes.len();
        let name = format!("Camera {}", root.nodes.iter().filter(|n| n.camera.is_some()).count() + 1);
        root.cameras.push(serde_json::from_value(serde_json::json!({
            "type": "perspective",
            "perspective": { "yfov": crate::plugin::EDITOR_FOV_Y_DEG.to_radians(), "znear": crate::plugin::EDITOR_NEAR },
        }))?);
        root.nodes.push(serde_json::from_value(serde_json::json!({
            "name": name,
            "camera": camera,
            "translation": <[f32; 3]>::from(eye),
            "rotation": math::quat_upright(forward),
        }))?);
        let index = gltf_api::json::Index::new(node as u32);
        match root.scene.map_or(0, |s| s.value()) {
            s if s < root.scenes.len() => root.scenes[s].nodes.push(index),
            _ => {
                // No scene shows every root node; keep showing them alongside the camera.
                let children: HashSet<usize> = root.nodes.iter().flat_map(|n| n.children.iter().flatten().map(|c| c.value())).collect();
                let roots: Vec<usize> = (0..=node).filter(|n| !children.contains(n)).collect();
                root.scenes.push(serde_json::from_value(serde_json::json!({ "nodes": roots }))?);
                root.scene = Some(gltf_api::json::Index::new(root.scenes.len() as u32 - 1));
            }
        }
        self.document = Some(Document::from_json(root)?);
        self.scene_nodes.push(SceneNode { index: node, name, kind: NodeKind::Camera, children: Vec::new() });
        self.added_nodes.insert(node);
        self.ensure_node_edit(node);
        Ok(node)
    }

    /// The camera node the viewport looks through: Assume Camera View's, else the active camera's
    /// with Look Through Active Camera on.
    pub fn viewed_camera(&self) -> Option<usize> {
        self.camera_preview_node.or_else(|| self.preview_active_camera.then(|| crate::animation::active_camera(self)).flatten())
    }

    /// The physical settings the viewport is exposed with, as posed at the playhead: those of the
    /// camera it looks through, or in the free view of the active camera. `None` uses the
    /// project's exposure.
    pub fn view_physical(&self) -> Option<PhysicalCamera> {
        let node = self.viewed_camera().or_else(|| crate::animation::active_camera(self))?;
        let mut physical = match self.node_edits.get(&node) {
            Some(edit) => edit.camera.as_ref()?.physical?,
            None => PhysicalCamera::read(&self.document.as_ref()?.nodes().nth(node)?.camera()?)?,
        };
        if let Some((_, _, Some(compensation))) = crate::animation::posed_camera(self, node) {
            physical.exposure_compensation = compensation;
        }
        Some(physical)
    }

    /// The open scene as a project-relative path, if it lives inside the project.
    pub fn scene_in_project(&self) -> Option<String> {
        Project::relative_path(self.project_dir.as_ref()?, self.file_path.as_ref()?)
    }

    /// Node transform relative to its parent, with any edit applied.
    pub fn node_local(&self, node_idx: usize) -> Mat4 {
        if let Some(edit) = self.node_edits.get(&node_idx) {
            return math::trs(edit.translation, edit.rotation, edit.scale);
        }
        self.document
            .as_ref()
            .and_then(|doc| doc.nodes().nth(node_idx))
            .map(|node| node.transform().matrix().into())
            .unwrap_or_else(Mat4::identity)
    }

    pub fn node_world(&self, node_idx: usize) -> Mat4 {
        self.parent_world(node_idx) * self.node_local(node_idx)
    }

    /// World transform of the node's parent (identity for a root node).
    pub fn parent_world(&self, node_idx: usize) -> Mat4 {
        let mut world = Mat4::identity();
        let mut current = self.node_parents.get(&node_idx).copied();
        while let Some(parent) = current {
            world = self.node_local(parent) * world;
            current = self.node_parents.get(&parent).copied();
        }
        world
    }
}

/// How far new lights sit off the surface they were placed on.
const LIGHT_OFFSET: f32 = 0.5;

fn rename_nodes(nodes: &mut [SceneNode], names: &HashMap<usize, String>) {
    for node in nodes {
        if let Some(name) = names.get(&node.index) {
            node.name = if name.is_empty() { "(unnamed)".to_string() } else { name.clone() };
        }
        rename_nodes(&mut node.children, names);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state_with_scene() -> SharedState {
        let json = r#"{ "asset": { "version": "2.0" }, "scenes": [{ "nodes": [0] }], "nodes": [{ "name": "A" }] }"#;
        let shared = EditorState::new();
        {
            let mut state = shared.lock().unwrap();
            state.document = Some(gltf_api::Gltf::from_slice(json.as_bytes()).unwrap().document);
            state.mark_saved();
            let now = state.snapshot();
            state.history.commit(now);
        }
        shared
    }

    #[test]
    fn dirty_follows_changes_and_undo() {
        let shared = state_with_scene();
        let mut state = shared.lock().unwrap();
        assert!(!state.is_dirty());

        // Selecting seeds an edit equal to the loaded node: still clean.
        state.ensure_node_edit(0);
        assert!(!state.is_dirty());

        state.node_edits.get_mut(&0).unwrap().translation = [1.0, 0.0, 0.0];
        assert!(state.is_dirty());

        state.undo();
        assert!(!state.is_dirty(), "undoing back to the saved state is clean");
        state.redo();
        assert!(state.is_dirty());
        state.mark_saved();
        assert!(!state.is_dirty());

        state.mark_unsaved();
        assert!(state.is_dirty(), "a restored recovery copy differs from the file");
    }

    #[test]
    fn an_added_camera_is_undone_and_saved_like_any_node() {
        let shared = state_with_scene();
        let mut state = shared.lock().unwrap();
        let view = Placement {
            point: Vec3::zero(),
            normal: Vec3::unit_y(),
            view_dir: -Vec3::unit_z(),
            eye: Vec3::new(1.0, 2.0, 3.0),
            forward: Vec3::new(0.0, 0.0, -1.0),
        };
        state.add(AddKind::Camera, view);
        assert_eq!(state.selected, Some(Selection::GltfNode(1)));
        let doc = state.document.as_ref().unwrap();
        let node = doc.nodes().nth(1).unwrap();
        assert!(node.camera().is_some());
        assert!(doc.scenes().next().unwrap().nodes().any(|n| n.index() == 1), "joins the first scene when none is the default");
        assert_eq!(state.node_edits[&1].translation, [1.0, 2.0, 3.0]);
        assert!(state.is_dirty());
        let now = state.snapshot();
        state.history.commit(now);

        state.undo();
        assert!(state.is_node_deleted(1), "undoing the add hides the node");
        assert!(!state.is_dirty(), "and is back to the saved scene");
        state.redo();
        assert!(!state.is_node_deleted(1));
        assert!(state.is_dirty());
    }

    #[test]
    fn the_active_camera_follows_cuts_at_the_playhead() {
        use crate::animation::{EditorClip, EditorTarget, active_camera};
        use engine::gltf::animation::Target;
        let json = r#"{ "asset": { "version": "2.0" }, "cameras": [{ "type": "perspective", "perspective": { "yfov": 1, "znear": 0.1 } }],
            "scenes": [{ "nodes": [0, 1] }], "nodes": [{ "camera": 0 }, { "camera": 0 }] }"#;
        let shared = EditorState::new();
        let mut state = shared.lock().unwrap();
        state.document = Some(gltf_api::Gltf::from_slice(json.as_bytes()).unwrap().document);
        state.main_camera = Some(0);
        assert_eq!(active_camera(&state), Some(0));

        let mut clip = EditorClip::new("Cuts".into());
        clip.set_key(EditorTarget::Scene(Target::ActiveCamera), 0.0, [0.0; 4]);
        clip.set_key(EditorTarget::Scene(Target::ActiveCamera), 1.0, [1.0, 0.0, 0.0, 0.0]);
        state.clips.push(clip);
        state.timeline.clip = Some(0);
        state.timeline.time = 0.9;
        assert_eq!(active_camera(&state), Some(0), "cuts hold until the next key");
        state.timeline.time = 1.2;
        assert_eq!(active_camera(&state), Some(1));
        state.deleted_nodes.insert(1);
        assert_eq!(active_camera(&state), Some(0), "a deleted camera falls back to the main one");
    }

    #[test]
    fn the_free_view_is_exposed_like_the_active_camera() {
        use crate::animation::{EditorClip, EditorTarget};
        use engine::gltf::animation::Target;
        let json = r#"{ "asset": { "version": "2.0" }, "cameras": [
                { "type": "perspective", "perspective": { "yfov": 1, "znear": 0.1 },
                  "extras": { "blackbird_physical": { "aperture": 4, "shutter_speed": 0.02, "iso": 100, "auto_exposure": true, "exposure_compensation": 0.5 } } },
                { "type": "perspective", "perspective": { "yfov": 1, "znear": 0.1 } }],
            "scenes": [{ "nodes": [0, 1] }], "nodes": [{ "camera": 0 }, { "camera": 1 }] }"#;
        let shared = EditorState::new();
        let mut state = shared.lock().unwrap();
        state.document = Some(gltf_api::Gltf::from_slice(json.as_bytes()).unwrap().document);
        assert_eq!(state.view_physical(), None, "no active camera: the project's");
        state.main_camera = Some(0);
        let physical = state.view_physical().unwrap();
        assert!(physical.auto_exposure && physical.exposure_compensation == 0.5);
        assert!(state.node_edits.is_empty(), "looking isn't an edit");
        state.ensure_node_edit(0);
        state.node_edits.get_mut(&0).unwrap().camera.as_mut().unwrap().physical.as_mut().unwrap().exposure_compensation = 1.0;
        assert_eq!(state.view_physical().unwrap().exposure_compensation, 1.0, "follows inspector edits");

        let mut clip = EditorClip::new("Exposure".into());
        clip.set_key(EditorTarget::Scene(Target::ExposureCompensation(0)), 0.0, [2.0, 0.0, 0.0, 0.0]);
        state.clips.push(clip);
        state.timeline.clip = Some(0);
        state.timeline.preview = true;
        assert_eq!(state.view_physical().unwrap().exposure_compensation, 2.0, "keyed compensation while previewing");

        state.camera_preview_node = Some(1);
        assert_eq!(state.view_physical(), None, "looking through a camera without physical settings");
    }

    #[test]
    fn recovery_files_are_hidden_siblings() {
        let path = recovery_path(Path::new("/project/scenes/level.gltf"));
        assert_eq!(path, Path::new("/project/scenes/.level.autosave.gltf"));
    }
}
