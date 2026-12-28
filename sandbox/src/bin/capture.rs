//! Renders a glTF scene offscreen with the PBR pipeline and writes the final frame as a PNG.
//!
//! ```text
//! cargo run -p sandbox --bin capture -- <asset-root> <scene> <out.png> [options]
//!   --size WxH           default 1280x720
//!   --frames N           frames rendered before the capture, so GI can converge (default 400)
//!   --resize-at F        render at half --size until frame F, then resize to --size (resize bugs)
//!   --start S            first play the scene S seconds unrendered (animations, weather, clock):
//!                        rendering starts there and the picture is S + N/60 s in
//!   --stats              print per-pass CPU/GPU timings after every frame
//!   --stats-json PATH    write median / mean / max of every timing over the last frames as JSON
//!   --stats-frames N     frames --stats-json summarizes (default 60)
//!   --eye x,y,z          camera position (default: the scene's main camera); animations then leave the camera alone
//!   --target x,y,z       point the camera looks at
//!   --exposure E         linear exposure override (the compensation with --auto-exposure)
//!   --auto-exposure      adapt the exposure to the frame (`Camera::auto_exposure`); a camera
//!                        that wasn't adapting gets a compensation of 1 (scene cameras with
//!                        `auto_exposure` adapt without it)
//!   --focus D --f-stop N depth of field: focus distance in metres (default 5), f-number (default 2.8)
//!   --focus-range M --near-blur X --far-blur X --max-blur PX --autofocus   its shaping (defaults 0, 1, 1, 32)
//!   --quality T          low|medium|high|ultra (default ultra): applies the tier's knobs where it appears, so options after it override them
//!   --no-specular --no-reflections --no-ssr --no-reflection-probe --no-emissive-lights --no-indirect --no-direct --no-shadows --no-particles
//!   --no-ao --no-contact-shadows --no-shadow-mask --no-traced-reflections --no-taa --no-bloom
//!   --view lit|albedo|normal|material|emissive|ao|indirect|ssr|reflections|reflection-sources|shadows|shadow-detail
//!   --bloom-intensity X  share of the light bloom scatters (default 0.04)
//!   --no-motion-blur --camera-motion-blur --shutter-angle D   motion blur (on, objects only, 180°)
//!   --no-subsurface      no subsurface scattering
//!   --no-relief          no parallax relief
//!   --no-fog             no height fog
//!   --white-balance K --tint T --saturation S --contrast C   grading (defaults 6500, 0, 1, 1)
//!   --look L             base|punchy|golden: sets saturation, contrast and lift / gamma / gain
//!   --gi-intensity X     indirect diffuse multiplier (default 1)
//!   --gi-bounce X        share of the probes' irradiance reflected again by their hits, 0–1 (default 1)
//!   --gi-spacing X       DDGI probe spacing in metres (default 5)
//!   --gi-hysteresis X    share of a probe's history kept per update (default 0.97)
//!   --gi-interval N      frames between probe updates (default 2)
//!   --gi-rays N          rays per probe per update, up to 128 (default 128)
//!   --render-scale P     render at P % of --size and upscale (default 100)
//!   --shadowed-lights N  local lights that cast shadows, up to 32 (default 32)
//!   --shadow-distance M  metres the sun's sharp cascades reach (default 400)
//!   --water-detail N     how fine the sea is (0-3, default 3)
//!   --half-water-reflections
//!   --trace-simplification P  percent still meshes are simplified by for ray tracing (0-200, default 100; 0: in full)
//!   --point x,y,z,I[,r]  add a white point light of I candela (range 10), source radius r (default 0)
//!   --reloads N          unload and reload the scene N times first, like an editor hot reload
//!   --burst N            every particle emitter bursts N particles on the second frame
//!   --move dx,dy,dz      over --move-frames frames before the end (and before --hold), move the camera by this much per frame
//!   --turn D             ... and turn it left by D degrees per frame
//!   --move-frames N      default 0
//!   --no-animation       keep scene animations (e.g. flickering lamps) at their first frame
//!   --hlods              draw far cells as the player does, by their HLODs (`GltfScene::with_hlods`)
//!   --hold N             ... then keep it still for the last N frames (default 0)
//!   --grid               draw the editor's ground grid
//!   --sequence           also write each frame from the start of the move, as <out>_<frame>.png
//! ```

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use anyhow::{Context, Result, bail};
use engine::logging::{LevelFilter, LogConfig};
use engine::assets::{AssetManager, DirectorySource};
use engine::gltf::objects::{self, ObjectKind, PLAYER_EYE_HEIGHT};
use engine::gltf::{GLTFAsset, GltfScene, lights};
use engine::rendering::camera::{Camera, DepthOfField};
use engine::rendering::debug_flags::{GBufferView, Look, QualityTier, RenderDebugFlags};
use engine::pbr::RenderGraphPBRBuilder;
use engine::rendering::renderer::Renderer;
use engine::rendering::light::{AreaLight, PointLight, SkyLight, SpotLight};
use engine::rendering::environment::{TimeOfDay, Weather, WeatherKind, WeatherState};
use engine::rendering::mesh::Mesh;
use engine::rendering::particles::ParticleEmitter;
use engine::rendering::ocean::Ocean;
use engine::rendering::terrain::Terrain;
use engine::profiling;
use engine::rendering::{FrameStats, PassStats, ScopeStats};
use engine::world::World;
use engine::{Entity, EntityKey};
use engine::rendering::origin::{dmat4, dvec3, vec3};
use ultraviolet::{DVec3, Vec3};

/// Simulated time per rendered frame (particles), so a capture is the same on any machine.
const CAPTURE_FRAME_TIME: f32 = 1.0 / 60.0;

struct Options {
    root: PathBuf,
    scene: String,
    out: PathBuf,
    size: (u32, u32),
    frames: u32,
    resize_at: Option<u32>,
    start: f32,
    eye: Option<DVec3>,
    target: Option<DVec3>,
    exposure: Option<f32>,
    auto_exposure: bool,
    depth_of_field: Option<DepthOfField>,
    reloads: u32,
    burst: u32,
    points: Vec<(Vec3, f32, f32)>,
    stats: bool,
    stats_json: Option<PathBuf>,
    stats_frames: usize,
    flags: RenderDebugFlags,
    step: DVec3,
    turn: f32,
    move_frames: u32,
    hold: u32,
    sequence: bool,
    animate: bool,
    hlods: bool,
    hour: Option<f32>,
    weather: Option<WeatherKind>,
}

fn parse_vec3(s: &str) -> Result<DVec3> {
    let v: Vec<f64> = s.split(',').map(str::parse).collect::<Result<_, _>>().context("expected x,y,z")?;
    let [x, y, z] = v[..] else { bail!("expected x,y,z, got {s}") };
    Ok(DVec3::new(x, y, z))
}

fn parse_args() -> Result<Options> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: capture <asset-root> <scene> <out.png> [options]";
    let root = args.next().context(usage)?.into();
    let scene = args.next().context(usage)?;
    let out = args.next().context(usage)?.into();
    let mut options = Options {
        root,
        scene,
        out,
        size: (1280, 720),
        frames: 400,
        resize_at: None,
        start: 0.0,
        eye: None,
        target: None,
        exposure: None,
        auto_exposure: false,
        depth_of_field: None,
        reloads: 0,
        burst: 0,
        points: Vec::new(),
        stats: false,
        stats_json: None,
        stats_frames: 60,
        flags: RenderDebugFlags::default(),
        step: DVec3::zero(),
        turn: 0.0,
        move_frames: 0,
        hold: 0,
        sequence: false,
        animate: true,
        hlods: false,
        hour: None,
        weather: None,
    };

    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        let flags = &mut options.flags;
        match arg.as_str() {
            "--size" => {
                let v = value()?;
                let (w, h) = v.split_once('x').context("--size WxH")?;
                options.size = (w.parse()?, h.parse()?);
            }
            "--frames" => options.frames = value()?.parse()?,
            "--resize-at" => options.resize_at = Some(value()?.parse()?),
            "--start" => options.start = value()?.parse::<f32>()?.max(0.0),
            "--stats" => options.stats = true,
            "--stats-json" => options.stats_json = Some(value()?.into()),
            "--stats-frames" => options.stats_frames = value()?.parse()?,
            "--eye" => options.eye = Some(parse_vec3(&value()?)?),
            "--target" => options.target = Some(parse_vec3(&value()?)?),
            "--exposure" => options.exposure = Some(value()?.parse()?),
            "--hour" => options.hour = Some(value()?.parse()?),
            "--weather" => {
                let v = value()?;
                options.weather = Some(WeatherKind::from_name(&v).with_context(|| format!("unknown weather {v}"))?);
            }
            "--auto-exposure" => options.auto_exposure = true,
            "--focus" | "--f-stop" | "--focus-range" | "--near-blur" | "--far-blur" | "--max-blur" | "--autofocus" => {
                let dof = options.depth_of_field.get_or_insert(DepthOfField::new(2.8, 5.0));
                match arg.as_str() {
                    "--focus" => dof.focus_distance = value()?.parse()?,
                    "--f-stop" => dof.f_stop = value()?.parse()?,
                    "--focus-range" => dof.focus_range = value()?.parse()?,
                    "--near-blur" => dof.near_blur = value()?.parse()?,
                    "--far-blur" => dof.far_blur = value()?.parse()?,
                    "--max-blur" => dof.max_blur = value()?.parse()?,
                    _ => dof.autofocus = true,
                }
            }
            "--reloads" => options.reloads = value()?.parse()?,
            "--burst" => options.burst = value()?.parse()?,
            "--move" => options.step = parse_vec3(&value()?)?,
            "--turn" => options.turn = value()?.parse::<f32>()?.to_radians(),
            "--move-frames" => options.move_frames = value()?.parse()?,
            "--hold" => options.hold = value()?.parse()?,
            "--sequence" => options.sequence = true,
            "--no-animation" => options.animate = false,
            "--hlods" => options.hlods = true,
            "--point" => {
                let v = value()?;
                let parts: Vec<&str> = v.split(',').collect();
                let [x, y, z, intensity, rest @ ..] = parts.as_slice() else {
                    bail!("--point x,y,z,intensity[,source_radius]");
                };
                let source_radius = rest.first().map_or(Ok(0.0), |r| r.parse())?;
                options.points.push((vec3(parse_vec3(&format!("{x},{y},{z}"))?), intensity.parse()?, source_radius));
            }
            "--quality" => {
                let name = value()?;
                flags.set_quality(QualityTier::from_name(&name).with_context(|| format!("unknown quality {name}: low, medium, high or ultra"))?);
            }
            "--no-specular" => flags.specular = false,
            "--no-reflections" => flags.reflections = false,
            "--no-ssr" => flags.ssr = false,
            "--no-traced-reflections" => flags.traced_reflections = false,
            "--no-taa" => flags.taa = false,
            "--grid" => flags.show_grid = true,
            "--no-bloom" => flags.bloom = false,
            "--no-motion-blur" => flags.motion_blur = false,
            "--no-subsurface" => flags.subsurface = false,
            "--no-relief" => flags.relief = false,
            "--no-fog" => flags.fog = false,
            "--camera-motion-blur" => flags.camera_motion_blur = true,
            "--shutter-angle" => flags.shutter_angle = value()?.parse()?,
            "--bloom-intensity" => flags.bloom_intensity = value()?.parse()?,
            "--white-balance" => flags.white_balance = value()?.parse()?,
            "--tint" => flags.tint = value()?.parse()?,
            "--saturation" => flags.saturation = value()?.parse()?,
            "--contrast" => flags.contrast = value()?.parse()?,
            "--look" => {
                let name = value()?;
                flags.set_look(Look::from_name(&name).with_context(|| format!("unknown look {name}: base, punchy or golden"))?);
            }
            "--no-reflection-probe" => flags.reflection_probe = false,
            "--no-emissive-lights" => flags.emissive_lights = false,
            "--no-indirect" => flags.indirect = false,
            "--no-direct" => flags.direct = false,
            "--no-shadows" => flags.shadows = false,
            "--no-particles" => flags.particles = false,
            "--no-ao" => flags.ambient_occlusion = false,
            "--no-contact-shadows" => flags.contact_shadows = false,
            "--no-shadow-mask" => flags.shadow_mask = false,
            "--gi-intensity" => flags.ddgi_indirect_intensity = value()?.parse()?,
            "--gi-bounce" => flags.ddgi_bounce = value()?.parse()?,
            "--gi-spacing" => flags.ddgi_probe_spacing = value()?.parse()?,
            "--gi-hysteresis" => flags.ddgi_hysteresis = value()?.parse()?,
            "--gi-interval" => flags.ddgi_update_interval = value()?.parse()?,
            "--gi-rays" => flags.ddgi_rays_per_probe = value()?.parse()?,
            "--render-scale" => flags.render_scale = value()?.parse()?,
            "--shadowed-lights" => flags.max_shadowed_lights = value()?.parse()?,
            "--shadow-distance" => flags.shadow_distance = value()?.parse()?,
            "--trace-simplification" => flags.trace_simplification = value()?.parse()?,
            "--water-detail" => flags.water_detail = value()?.parse()?,
            "--half-water-reflections" => flags.half_water_reflections = true,
            "--view" => {
                flags.view = match value()?.as_str() {
                    "lit" => GBufferView::Lit,
                    "albedo" => GBufferView::Albedo,
                    "normal" => GBufferView::Normal,
                    "material" => GBufferView::Material,
                    "emissive" => GBufferView::Emissive,
                    "shadows" => GBufferView::LocalShadows,
                    "shadow-detail" => GBufferView::ShadowDetail,
                    "ao" => GBufferView::AmbientOcclusion,
                    "indirect" => GBufferView::IndirectDiffuse,
                    "ssr" => GBufferView::Ssr,
                    "reflections" => GBufferView::Reflections,
                    "reflection-sources" => GBufferView::ReflectionSources,
                    other => bail!("unknown view {other}"),
                }
            }
            other => bail!("unknown option {other}\n{usage}"),
        }
    }
    Ok(options)
}

/// Loads the scene like the player does: lights, every mesh, the editor's objects (shapes, placed
/// models), and only the main camera, or one at the player start. Each call reads the file again,
/// so its textures are new allocations.
/// Returns the loaded scenes, which `animate` the world each frame.
fn load_scene(options: &Options, world: &mut World) -> Result<Vec<GltfScene>> {
    let mut assets = AssetManager::default();
    assets.set_source(Arc::new(DirectorySource::new(&options.root)));
    engine::register_asset_resolvers(&mut assets);
    let asset: Arc<GLTFAsset> = assets.load_asset(&options.scene)?;

    let lights: Vec<_> =
        lights::read_lights(&asset.document)?.into_iter().map(|(node, light)| (node, light.spawn(world))).collect();
    for &(position, intensity, source_radius) in &options.points {
        world.add_entity(PointLight { position, color: Vec3::one(), intensity, radius: 10.0, source_radius });
    }
    let mut scene = GltfScene::new(Arc::clone(&asset));
    if options.hlods {
        scene = scene.with_hlods();
    }
    scene.bind_lights(lights);
    if options.hlods {
        // Only the cameras: `stream` loads the rest around the active one.
        scene.load_batch(world, 0);
    } else {
        while scene.load_batch(world, 1000) {}
    }

    let mut player_start = None;
    let objects = objects::read_objects(&asset.document)?;
    let mut scenes = vec![scene];
    for object in objects {
        match &object.kind {
            ObjectKind::Shape { shape, material } => {
                world.add_entity(shape.mesh(material).with_transform(dmat4(object.matrix())));
            }
            ObjectKind::Model { uri } => {
                let uri = engine::gltf::external_uri(uri).map_or_else(|| uri.clone(), |u| u.into_owned());
                let path = engine::assets::path::resolve_relative(Path::new(&options.scene), &uri);
                let model: Arc<GLTFAsset> = assets.load_asset(path.to_string_lossy().replace('\\', "/"))?;
                let mut placed = GltfScene::new(model).with_root(dmat4(object.matrix()));
                while placed.load_batch(world, 1000) {}
                for &key in placed.node_cameras().values() {
                    world.remove_entity(key);
                }
                scenes.push(placed);
            }
            ObjectKind::PlayerStart => player_start = player_start.or(Some(object)),
        }
    }
    if let Some(start) = player_start {
        let cameras: Vec<_> = world.get_entity_handles::<Camera>().iter().map(|h| h.id).collect();
        for key in cameras {
            world.remove_entity(key);
        }
        let eye = dvec3(Vec3::from(start.translation) + Vec3::unit_y() * PLAYER_EYE_HEIGHT);
        let forward = dvec3(start.matrix().transform_vec3(-Vec3::unit_z()));
        world.add_entity(Camera {
            up: Vec3::unit_y(),
            eye,
            target: eye + DVec3::new(forward.x, 0.0, forward.z),
            aspect: None,
            fovy: 60.0_f32.to_radians(),
            near: 0.01,
            far: 10_000.0,
            exposure: 1.0,
            auto_exposure: false,
            depth_of_field: None,
            shutter_speed: None,
            frame_time: engine::rendering::camera::DEFAULT_FRAME_TIME,
            active: false,
        });
    }

    if options.hour.is_some() || options.weather.is_some() {
        if world.get_entities::<Weather>().is_empty() {
            world.add_entity(Weather { time: None, target: WeatherState::default(), current: WeatherState::default(), ..Weather::default() });
        }
        let weather = world.get_entities_mut::<Weather>().into_iter().next().expect("a weather was just added");
        if let Some(hour) = options.hour {
            weather.time.get_or_insert_with(TimeOfDay::default).hour = hour;
        }
        if let Some(kind) = options.weather {
            weather.target = kind.target();
            weather.current = weather.target;
            (weather.wetness, weather.snow_cover) = (Weather::new(kind).wetness, Weather::new(kind).snow_cover);
        }
    }

    if world.get_entities::<Camera>().is_empty() {
        world.add_entity(Camera {
            up: Vec3::unit_y(),
            eye: DVec3::new(0.0, 2.0, 8.0),
            target: DVec3::zero(),
            aspect: None,
            fovy: 45.0_f32.to_radians(),
            near: 0.01,
            far: 10_000.0,
            exposure: 1.0,
            auto_exposure: false,
            depth_of_field: None,
            shutter_speed: None,
            frame_time: engine::rendering::camera::DEFAULT_FRAME_TIME,
            active: false,
        });
    }
    let key = engine::rendering::camera::active_key(world).context("no camera")?;
    let camera = world.get_entity_mut::<Camera>(key).context("camera vanished")?;
    let forward = camera.target - camera.eye;
    if let Some(eye) = options.eye {
        camera.eye = eye;
        camera.target = eye + forward;
    }
    if let Some(target) = options.target {
        camera.target = target;
    }
    // A fixed exposure (a physical camera's is ~1e-4) would black out the frame as a compensation.
    if options.auto_exposure && !camera.auto_exposure {
        camera.auto_exposure = true;
        camera.exposure = 1.0;
    }
    if let Some(exposure) = options.exposure {
        camera.exposure = exposure;
    }
    if options.depth_of_field.is_some() {
        camera.depth_of_field = options.depth_of_field;
    }
    log::info!("camera eye {:?} target {:?} exposure {}", camera.eye, camera.target, camera.exposure);
    Ok(scenes)
}

/// Removes everything `load_scene` spawned, keeping the world (and its entity key versions).
fn clear_scene(world: &mut World) {
    fn remove<E: Entity>(world: &mut World) {
        let keys: Vec<EntityKey> = world.get_entity_handles::<E>().iter().map(|h| h.id).collect();
        for key in keys {
            world.remove_entity(key);
        }
    }
    remove::<Mesh>(world);
    remove::<Camera>(world);
    remove::<PointLight>(world);
    remove::<SpotLight>(world);
    remove::<AreaLight>(world);
    remove::<SkyLight>(world);
    remove::<ParticleEmitter>(world);
    remove::<Terrain>(world);
    remove::<Ocean>(world);
}

/// Swaps `scene`'s far cells for their HLODs and back, as the player does every tick.
fn stream(scene: &mut GltfScene, world: &mut World, view_height: u32) {
    let Some((eye, forward)) = engine::rendering::camera::active(world).map(|c| (c.eye, c.target - c.eye)) else { return };
    scene.set_view_height(view_height);
    scene.set_cell(eye, forward, CAPTURE_FRAME_TIME);
    scene.load_batch(world, 1000);
}

fn move_camera(world: &mut World, step: DVec3, turn: f32) {
    let Some(camera) = engine::rendering::camera::active_key(world).and_then(|key| world.get_entity_mut::<Camera>(key)) else {
        return;
    };
    let forward = camera.target - camera.eye;
    let (sin, cos) = f64::from(turn).sin_cos();
    let forward = DVec3::new(forward.x * cos + forward.z * sin, forward.y, forward.z * cos - forward.x * sin);
    camera.eye += step;
    camera.target = camera.eye + forward;
}

/// Advances the scenes' animations by a frame, the camera's own left out if `keep_camera`.
fn animate(scenes: &mut [GltfScene], world: &mut World, keep_camera: bool) {
    let key = engine::rendering::camera::active_key(world).filter(|_| keep_camera);
    let placed = key.and_then(|key| world.get_entity::<Camera>(key)).map(|c| (c.eye, c.target));
    for scene in scenes {
        scene.animate(world, CAPTURE_FRAME_TIME);
    }
    if let (Some(placed), Some(camera)) = (placed, key.and_then(|key| world.get_entity_mut::<Camera>(key))) {
        (camera.eye, camera.target) = placed;
    }
}

fn main() -> Result<()> {
    engine::logging::init(LogConfig { level: LevelFilter::Warn, ..LogConfig::default() })?;
    let mut options = parse_args()?;
    let mut world = World::default();
    let mut scenes = load_scene(&options, &mut world)?;

    let flags = Arc::new(RwLock::new(std::mem::take(&mut options.flags)));
    let builder = RenderGraphPBRBuilder::new().with_debug_flags(flags);

    let (width, height) = options.size;
    let (first_width, first_height) = if options.resize_at.is_some() { (width / 2, height / 2) } else { (width, height) };
    let mut renderer = pollster::block_on(Renderer::new_headless(builder, first_width, first_height))?;
    for _ in 0..options.reloads {
        for _ in 0..3 {
            renderer.render(&world, None);
        }
        clear_scene(&mut world);
        scenes = load_scene(&options, &mut world)?;
    }
    // In frame-sized steps, so what integrates over time (wetness, snow, blending conditions) ends
    // where real playback would leave it.
    for _ in 0..(options.start / CAPTURE_FRAME_TIME).round() as u32 {
        world.tick_all(CAPTURE_FRAME_TIME);
        if options.animate {
            animate(&mut scenes, &mut world, options.eye.is_some());
        }
    }
    if options.hlods {
        // Until the HLODs are built and nothing has loaded for half a second.
        let (mut meshes, mut still) = (0, 0);
        while still < 50 {
            stream(&mut scenes[0], &mut world, height);
            std::thread::sleep(std::time::Duration::from_millis(10));
            let now = world.get_entity_handles::<Mesh>().len();
            still = if now == meshes && scenes[0].hlods_ready() { still + 1 } else { 0 };
            meshes = now;
        }
        log::info!("{meshes} meshes streamed in");
    }
    profiling::take_scopes();
    let mut recent_stats = VecDeque::with_capacity(options.stats_frames);
    for frame in 0..options.frames {
        if options.resize_at == Some(frame) {
            renderer.resize(width, height);
        }
        {
            let _s = profiling::scope("world_tick");
            world.tick_all(CAPTURE_FRAME_TIME);
        }
        if options.animate {
            let _s = profiling::scope("animate");
            animate(&mut scenes, &mut world, options.eye.is_some());
        }
        if options.hlods {
            stream(&mut scenes[0], &mut world, height);
        }
        renderer.record_game_scopes(profiling::take_scopes());
        let recorded = frame + options.move_frames + options.hold >= options.frames;
        if recorded && frame + options.hold < options.frames {
            move_camera(&mut world, options.step, options.turn);
        }
        if frame == 1 && options.burst > 0 {
            for emitter in world.get_entities_mut::<ParticleEmitter>() {
                emitter.burst(options.burst);
            }
        }
        renderer.render(&world, None);
        if options.stats {
            eprintln!("{}", renderer.frame_stats());
        }
        if options.stats_json.is_some() {
            if recent_stats.len() == options.stats_frames {
                recent_stats.pop_front();
            }
            recent_stats.push_back(renderer.frame_stats().clone());
        }
        if recorded && options.sequence {
            let stem = options.out.with_extension("");
            save(&renderer, &PathBuf::from(format!("{}_{frame:04}.png", stem.display())))?;
        }
    }
    if let Some(path) = &options.stats_json {
        std::fs::write(path, serde_json::to_string_pretty(&stats_summary(recent_stats.make_contiguous()))?)?;
        println!("wrote {}", path.display());
    }
    save(&renderer, &options.out)
}

/// Median / mean / max of each timing over `frames`. Pass CPU and scope times are each frame's own;
/// GPU times are the latest read back, a few frames old.
fn stats_summary(frames: &[FrameStats]) -> serde_json::Value {
    fn summary(mut v: Vec<f32>) -> serde_json::Value {
        if v.is_empty() {
            return serde_json::Value::Null;
        }
        v.sort_by(f32::total_cmp);
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        serde_json::json!({ "med": v[v.len() / 2], "mean": mean, "max": v[v.len() - 1] })
    }
    let scopes = |of: &dyn Fn(&FrameStats) -> Option<&[ScopeStats]>| {
        let mut names: Vec<&str> = Vec::new();
        for scope in frames.iter().filter_map(of).flatten() {
            if !names.contains(&scope.name) {
                names.push(scope.name);
            }
        }
        names
            .into_iter()
            .map(|name| {
                let times = frames.iter().map(|f| of(f).and_then(|s| s.iter().find(|s| s.name == name)).map_or(0.0, |s| s.last_ms));
                (name.to_string(), summary(times.collect()))
            })
            .collect::<serde_json::Map<_, _>>()
    };
    let Some(last) = frames.last() else { return serde_json::Value::Null };
    let passes: serde_json::Map<_, _> = last
        .passes
        .iter()
        .map(|pass| {
            fn of<'a>(f: &'a FrameStats, name: &str) -> Option<&'a PassStats> {
                f.passes.iter().find(|p| p.name == name)
            }
            let pass_json = serde_json::json!({
                "cpu": summary(frames.iter().filter_map(|f| of(f, pass.name)).map(|p| p.last_ms).collect()),
                "gpu": summary(frames.iter().filter_map(|f| of(f, pass.name)).filter_map(|p| p.gpu_ms).collect()),
                "draws": pass.draws.map(|d| d.draws),
                "meshes": pass.draws.map(|d| d.instances),
                "scopes": scopes(&|f| of(f, pass.name).map(|p| p.scopes.as_slice())),
            });
            (pass.name.to_string(), pass_json)
        })
        .collect();
    serde_json::json!({
        "frames": frames.len(),
        "frame": summary(frames.iter().map(|f| f.frame_last_ms).collect()),
        "cpu": summary(frames.iter().map(|f| f.cpu_last_ms).collect()),
        "gpu_sum": summary(frames.iter().map(|f| f.passes.iter().filter_map(|p| p.gpu_ms).sum()).collect()),
        "passes": passes,
        "render_scopes": scopes(&|f| Some(f.render_scopes.as_slice())),
        "game_scopes": scopes(&|f| Some(f.game_scopes.as_slice())),
    })
}

fn save(renderer: &Renderer, path: &Path) -> Result<()> {
    let frame = renderer.read_frame()?;
    image::save_buffer(path, &frame.rgba, frame.width, frame.height, image::ExtendedColorType::Rgba8)?;
    println!("wrote {}", path.display());
    Ok(())
}
