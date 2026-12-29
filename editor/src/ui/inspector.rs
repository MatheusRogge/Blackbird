use egui::Ui;

use std::path::Path;

use engine::gltf::objects::PLAYER_EYE_HEIGHT;
use engine::gltf::particles::{Collision, Lighting, ParticleData, Render, ShapeKind};
use engine::rendering::environment::{TimeOfDay, Weather, WeatherKind};
use engine::rendering::pass::particle_sim::MAX_PARTICLES;

use engine::gltf::animation::{LightProperty, ParticleProperty, Target, WeatherProperty};

use super::animation::KeyButtons;
use crate::animation::{self, EditorTarget};
use crate::math::{euler_to_quat, quat_to_euler};
use crate::state::{
    CameraEdit, EditorObject, EditorState, LightData, LightDataExt, NodeEdit, NodeKind, ObjectKind, FocusSettings, PhysicalCamera,
    SceneNode, Selection, Shape, ShapeMaterial, TerrainData, TerrainFile, LayerData, VegetationData,
};
use engine::rendering::ocean::{CalmArea, MAX_CALM_AREAS, Ocean};
use engine::rendering::terrain::MAX_TERRAIN_LAYERS;

const UNNAMED: &str = "(unnamed)";
const DEFAULT_FAR: f32 = 1000.0;
const ASPECT_PRESETS: &[(&str, f32)] = &[("16:9", 16.0 / 9.0), ("16:10", 1.6), ("4:3", 4.0 / 3.0), ("21:9", 21.0 / 9.0), ("1:1", 1.0)];

pub fn draw(root: &mut Ui, state: &mut EditorState) {
    egui::Panel::right("inspector")
        .min_size(240.0)
        .default_size(280.0)
        .show(root, |ui| {
            ui.heading("Inspector");
            ui.separator();
            let mut keys = KeyButtons::new(state);

            match state.selected.clone() {
                None => {
                    ui.label(egui::RichText::new("Nothing selected.").weak());
                }
                Some(Selection::Light(idx)) => {
                    if let Some(light) = state.lights.get_mut(idx) {
                        let id = light.id;
                        draw_light(ui, &mut light.data, &mut keys, id);
                    }
                }
                Some(Selection::Weather) => {
                    if let Some(weather) = &mut state.weather {
                        draw_weather(ui, weather, &mut keys);
                    }
                }
                Some(Selection::Terrain) => {
                    if let Some(terrain) = &mut state.terrain {
                        draw_terrain(ui, terrain, &mut state.terrain_pick);
                    }
                }
                Some(Selection::Ocean) => {
                    if let Some(ocean) = &mut state.ocean {
                        draw_ocean(ui, ocean);
                    }
                }
                Some(Selection::Object(id)) => {
                    let project_dir = state.project_dir.clone();
                    if let Some(object) = state.objects.iter_mut().find(|o| o.id == id) {
                        ui.push_id(id, |ui| draw_object(ui, object, project_dir.as_deref()));
                    }
                }
                Some(Selection::GltfNode(idx)) => {
                    let emissive: Vec<EditorTarget> = animation::node_materials(state, idx)
                        .into_iter()
                        .map(|m| EditorTarget::Scene(Target::EmissiveFactor(m)))
                        .collect();
                    let fov = animation::node_camera(state, idx).map(|c| EditorTarget::Scene(Target::CameraFov(c)));
                    let compensation = animation::node_camera(state, idx).map(|c| EditorTarget::Scene(Target::ExposureCompensation(c)));
                    let was_active = animation::active_camera(state) == Some(idx);
                    let cut_track = state.timeline.clip.and_then(|c| state.clips.get(c)).is_some_and(|clip| {
                        clip.tracks.iter().any(|t| t.target == EditorTarget::Scene(Target::ActiveCamera))
                    });
                    let node_kind = state.scene_nodes.iter()
                        .find_map(|n| find_node(n, idx))
                        .map(|n| n.kind.clone());

                    if let Some(edit) = state.node_edits.get_mut(&idx) {
                        let name = egui::TextEdit::singleline(&mut edit.name).hint_text(UNNAMED);
                        if ui.add(name).changed() {
                            rename_node(&mut state.scene_nodes, idx, &edit.name);
                        }
                    }
                    if let Some(mesh) = state.document.as_ref()
                        .and_then(|doc| doc.nodes().nth(idx))
                        .and_then(|node| node.mesh())
                    {
                        let primitives = mesh.primitives().count();
                        ui.label(egui::RichText::new(format!(
                            "Mesh {} · {primitives} primitive{}",
                            mesh.name().unwrap_or("(unnamed)"),
                            if primitives == 1 { "" } else { "s" },
                        )).weak());
                    }
                    ui.separator();

                    if let Some(edit) = state.node_edits.get_mut(&idx) {
                        ui.push_id(idx, |ui| {
                            draw_transform(ui, &mut edit.translation, &mut edit.rotation, &mut edit.scale, Some((&mut keys, idx)));
                            if let Some(NodeKind::Mesh(_)) = &node_kind {
                                draw_material(ui, edit, &mut keys, &emissive);
                            }
                            if let Some(particles) = &mut edit.particles {
                                draw_particles(ui, particles, &mut keys, idx);
                                ui.horizontal(|ui| {
                                    if ui.button("Burst").on_hover_text("Spawn this many particles at once (not saved).").clicked() {
                                        state.particle_bursts.push((idx, state.burst_size));
                                    }
                                    ui.add(egui::DragValue::new(&mut state.burst_size).speed(10.0).range(1..=MAX_PARTICLES));
                                });
                            }
                            if let Some(camera) = &mut edit.camera {
                                let mut active = was_active;
                                let fov: Vec<EditorTarget> = fov.into_iter().collect();
                                let compensation: Vec<EditorTarget> = compensation.into_iter().collect();
                                draw_camera(ui, camera, &mut active, state.camera_settings.exposure_stops, &mut keys, &fov, &compensation);
                                if active != was_active {
                                    if !cut_track {
                                        state.main_camera = active.then_some(idx);
                                    } else if active {
                                        // With cuts animated, checking it cuts to this camera at the playhead.
                                        keys.click(EditorTarget::Scene(Target::ActiveCamera));
                                    }
                                }
                            }
                        });
                    }

                    if let Some(NodeKind::Camera) = &node_kind {
                        ui.separator();
                        let previewing = state.camera_preview_node == Some(idx);
                        let label = if previewing { "Exit Camera View" } else { "Assume Camera View" };
                        if ui.button(label).clicked() {
                            state.camera_preview_node = if previewing { None } else { Some(idx) };
                        }
                    }
                }
            }
            keys.apply(state);
        });
}

fn draw_weather(ui: &mut egui::Ui, weather: &mut Weather, keys: &mut KeyButtons) {
    let mut label = |ui: &mut egui::Ui, property| {
        keys.label(ui, animation::weather_label(property), &[EditorTarget::Scene(Target::Weather(property))])
    };
    ui.label(egui::RichText::new("🌦 Weather").strong());
    ui.separator();

    egui::CollapsingHeader::new("🕑 Time of day").default_open(true).show(ui, |ui| {
        let mut drives = weather.time.is_some();
        if ui.checkbox(&mut drives, "Move the sun").on_hover_text("Aims the first sky light from a clock; it becomes the moon at night.").changed() {
            weather.time = drives.then(TimeOfDay::default);
        }
        if let Some(time) = &mut weather.time {
            draw_time_of_day(ui, time, &mut label);
        }
    });

    egui::CollapsingHeader::new("☁ Conditions").default_open(true).show(ui, |ui| {
        let target = &mut weather.target;
        egui::Grid::new("weather_grid").num_columns(2).spacing([12.0, 4.0]).show(ui, |ui| {
            ui.label("Preset").on_hover_text("Sets every condition below; edit them afterwards to make your own.");
            let matching = WeatherKind::matching(*target);
            egui::ComboBox::from_id_salt("weather_kind").selected_text(matching.map_or("custom", WeatherKind::label)).show_ui(ui, |ui| {
                for kind in WeatherKind::ALL {
                    if ui.selectable_label(matching == Some(kind), kind.label()).clicked() {
                        *target = kind.target();
                    }
                }
            });
            ui.end_row();

            label(ui, WeatherProperty::Coverage).on_hover_text("Share of the sky the clouds cover; 0: no clouds.");
            ui.add(egui::Slider::new(&mut target.coverage, 0.0..=1.0));
            ui.end_row();

            label(ui, WeatherProperty::Wind).on_hover_text("Carries the clouds and slants the rain.");
            ui.add(egui::DragValue::new(&mut target.wind).speed(0.2).range(0.0..=100.0).suffix(" m/s"));
            ui.end_row();

            label(ui, WeatherProperty::Gustiness).on_hover_text("How much the wind near the ground surges and lulls: plants and rain move in gusts. The clouds keep the steady wind.");
            ui.add(egui::Slider::new(&mut target.gustiness, 0.0..=1.0));
            ui.end_row();

            label(ui, WeatherProperty::WindDirection).on_hover_text("Degrees from world +X toward +Z the wind blows toward.");
            ui.add(egui::DragValue::new(&mut weather.wind_direction).speed(1.0).range(-180.0..=180.0).suffix("°"));
            ui.end_row();

            label(ui, WeatherProperty::Temperature).on_hover_text("The day's mean; the clock swings it warmer mid-afternoon and colder before dawn, more under a clear sky. At 0 °C and below it snows instead of raining.");
            ui.add(egui::DragValue::new(&mut target.temperature).speed(0.2).range(-60.0..=60.0).suffix(" °C"));
            ui.end_row();

            label(ui, WeatherProperty::Humidity).on_hover_text("Relative humidity at the mean temperature: a haze when humid, fog when the air cools to saturation toward dawn, unless the wind breaks it up.");
            ui.add(egui::Slider::new(&mut target.humidity, 0.0..=1.0));
            ui.end_row();

            label(ui, WeatherProperty::Turbidity).on_hover_text("Dust, smoke and pollution, as a share of clean air's (1): milkier skies and a dimmer, redder sun. Humid air swells it; rain washes it out.");
            ui.add(egui::Slider::new(&mut target.turbidity, 0.0..=10.0).logarithmic(true));
            ui.end_row();

            label(ui, WeatherProperty::Rain).on_hover_text("How hard it rains (or snows, when cold) around the camera; adds mist and moisture.");
            ui.add(egui::Slider::new(&mut target.rain, 0.0..=1.0));
            ui.end_row();

            label(ui, WeatherProperty::Wetness).on_hover_text("How wet the surfaces start; rain soaks them, sun, wind and dry air dry them.");
            ui.add(egui::Slider::new(&mut weather.wetness, 0.0..=1.0));
            ui.end_row();

            label(ui, WeatherProperty::SnowCover).on_hover_text("How deep the snow starts on upward surfaces; it gathers while it snows and melts above 0 °C.");
            ui.add(egui::Slider::new(&mut weather.snow_cover, 0.0..=1.0));
            ui.end_row();

            ui.label("Transition").on_hover_text("Seconds to blend most of the way to new conditions.");
            ui.add(egui::DragValue::new(&mut weather.transition).speed(0.5).range(0.0..=600.0).suffix(" s"));
            ui.end_row();
        });
    });

    egui::CollapsingHeader::new("🌫 Fog").default_open(true).show(ui, |ui| {
        egui::Grid::new("fog_grid").num_columns(2).spacing([12.0, 4.0]).show(ui, |ui| {
            label(ui, WeatherProperty::FogFalloff).on_hover_text("How fast the fog thins with height, per metre (0 = uniform).");
            ui.add(egui::DragValue::new(&mut weather.fog_falloff).speed(0.005).range(0.0..=10.0).max_decimals(3).suffix(" /m"));
            ui.end_row();

            label(ui, WeatherProperty::FogHeight);
            ui.add(egui::DragValue::new(&mut weather.fog_height).speed(0.1).suffix(" m"));
            ui.end_row();

            label(ui, WeatherProperty::FogColor).on_hover_text("Glow the fog adds on its own, on top of the light it scatters.");
            let mut color: [f32; 3] = weather.fog_color.into();
            if ui.color_edit_button_rgb(&mut color).changed() {
                weather.fog_color = color.into();
            }
            ui.end_row();
        });
        let density = Weather { current: weather.target, ..*weather }.fog_density();
        ui.label(egui::RichText::new(format!("Density {density:.5} /m from the conditions at the starting hour. Lit by the scene's lights out to 128 m.")).weak());
    });
}

fn draw_time_of_day(ui: &mut egui::Ui, time: &mut TimeOfDay, label: &mut impl FnMut(&mut egui::Ui, WeatherProperty) -> egui::Response) {
    egui::Grid::new("time_of_day_grid").num_columns(2).spacing([12.0, 4.0]).show(ui, |ui| {
        label(ui, WeatherProperty::Hour).on_hover_text("Where the clock starts (and stays, with no day length).");
        ui.add(egui::Slider::new(&mut time.hour, 0.0..=24.0).custom_formatter(|h, _| {
            let minutes = (h * 60.0).round() as u32 % (24 * 60);
            format!("{:02}:{:02}", minutes / 60, minutes % 60)
        }));
        ui.end_row();

        ui.label("Day length").on_hover_text("Real minutes a whole day takes; 0 stops the clock.");
        ui.add(egui::DragValue::new(&mut time.day_length).speed(0.5).range(0.0..=1440.0).suffix(" min"));
        ui.end_row();

        ui.label("Latitude").on_hover_text("Degrees north of the equator (negative: south).");
        ui.add(egui::Slider::new(&mut time.latitude, -90.0..=90.0).suffix("°"));
        ui.end_row();

        ui.label("Day of year").on_hover_text("0 is 1 January: how high the sun climbs.");
        ui.add(egui::Slider::new(&mut time.day_of_year, 0.0..=365.0));
        ui.end_row();

        ui.label("North").on_hover_text("Degrees from world −Z to north, turning toward +X.");
        ui.add(egui::DragValue::new(&mut time.north).speed(1.0).range(-180.0..=180.0).suffix("°"));
        ui.end_row();

        ui.label("Moonlight").on_hover_text("The moon's light as a share of the sun's.");
        ui.add(egui::Slider::new(&mut time.moon, 0.0..=0.05).logarithmic(true));
        ui.end_row();

        ui.label("Night adaptation").on_hover_text("Stops auto exposure may brighten past what noon needs. Lower keeps nights darker; the dimmer the moonlight, the more it takes to see by it.");
        ui.add(egui::DragValue::new(&mut time.adaptation_stops).speed(0.05).range(0.0..=24.0).suffix(" EV"));
        ui.end_row();
    });
}

/// A file field: its name (full path on hover), "…" to pick another (`pick`), and ✕ to clear it
/// when `clear` is given.
fn terrain_file(ui: &mut egui::Ui, path: &str, file: TerrainFile, pick: &mut Option<TerrainFile>, clear: Option<&mut Option<String>>) {
    ui.horizontal(|ui| {
        let name = Path::new(path).file_name().map_or_else(|| "(none)".into(), |n| n.to_string_lossy().into_owned());
        let label = ui.label(if path.is_empty() { egui::RichText::new("(none)").weak() } else { egui::RichText::new(name) });
        if !path.is_empty() {
            label.on_hover_text(path);
        }
        if ui.small_button("…").on_hover_text("Pick a file").clicked() {
            *pick = Some(file);
        }
        if let Some(slot) = clear
            && slot.is_some()
            && ui.small_button("✕").on_hover_text("Remove").clicked()
        {
            *slot = None;
        }
    });
}

fn draw_terrain(ui: &mut egui::Ui, terrain: &mut TerrainData, pick: &mut Option<TerrainFile>) {
    ui.label(egui::RichText::new("⛰ Terrain").strong());
    ui.separator();
    egui::Grid::new("terrain_grid").num_columns(2).spacing([12.0, 4.0]).show(ui, |ui| {
        ui.label("Heightmap").on_hover_text("Grayscale PNG (16-bit for smooth slopes): black is the low height, white the high.");
        terrain_file(ui, &terrain.heightmap.clone(), TerrainFile::Heightmap, pick, None);
        ui.end_row();

        ui.label("Size").on_hover_text("Metres along X and Z.");
        ui.horizontal(|ui| {
            for size in &mut terrain.size {
                ui.add(egui::DragValue::new(size).speed(1.0).range(1.0..=100_000.0).suffix(" m"));
            }
        });
        ui.end_row();

        ui.label("Heights").on_hover_text("Metres of the heightmap's black and white above the position.");
        ui.horizontal(|ui| {
            for height in &mut terrain.height {
                ui.add(egui::DragValue::new(height).speed(0.5).suffix(" m"));
            }
        });
        ui.end_row();

        ui.label("Position").on_hover_text("The terrain's centre (X, Z) and the height its heights start from (Y).");
        ui.horizontal(|ui| {
            for v in &mut terrain.position {
                ui.add(egui::DragValue::new(v).speed(0.5));
            }
        });
        ui.end_row();

        ui.label("Splat map").on_hover_text("RGBA weights of layers 1–4. Without one, the layers blend equally.");
        let splat = terrain.splat.clone().unwrap_or_default();
        terrain_file(ui, &splat, TerrainFile::Splat, pick, Some(&mut terrain.splat));
        ui.end_row();
    });

    let mut remove = None;
    for (i, layer) in terrain.layers.iter_mut().enumerate() {
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(format!("Layer {} ({})", i + 1, ["R", "G", "B", "A"][i.min(3)])).strong());
            if ui.small_button("🗑").on_hover_text("Remove layer").clicked() {
                remove = Some(i);
            }
        });
        egui::Grid::new(("terrain_layer", i)).num_columns(2).spacing([12.0, 4.0]).show(ui, |ui| {
            let fields: [(&str, &str, TerrainFile, &mut Option<String>); 3] = [
                ("Albedo", "sRGB; alpha is the layer's height where layers blend.", TerrainFile::Albedo(i), &mut layer.albedo),
                ("Normal", "Tangent-space normal map.", TerrainFile::Normal(i), &mut layer.normal),
                ("Roughness", "Metallic-roughness texture: roughness in green.", TerrainFile::MetallicRoughness(i), &mut layer.metallic_roughness),
            ];
            for (label, hover, file, slot) in fields {
                ui.label(label).on_hover_text(hover);
                let path = slot.clone().unwrap_or_default();
                terrain_file(ui, &path, file, pick, Some(slot));
                ui.end_row();
            }
            ui.label("Tiling").on_hover_text("Times the textures repeat across the terrain.");
            ui.add(egui::DragValue::new(&mut layer.tiling).speed(0.5).range(0.01..=10_000.0));
            ui.end_row();
        });
    }
    if let Some(i) = remove {
        terrain.layers.remove(i);
    }
    ui.separator();
    if ui.add_enabled(terrain.layers.len() < MAX_TERRAIN_LAYERS, egui::Button::new("+ Layer")).clicked() {
        terrain.layers.push(LayerData::default());
    }

    let mut remove = None;
    for (i, plant) in terrain.vegetation.iter_mut().enumerate() {
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(format!("🌿 Plant {}", i + 1)).strong());
            if ui.small_button("🗑").on_hover_text("Remove plant").clicked() {
                remove = Some(i);
            }
        });
        egui::Grid::new(("terrain_plant", i)).num_columns(2).spacing([12.0, 4.0]).show(ui, |ui| {
            ui.label("Model").on_hover_text("A glTF whose scene is one plant, its origin at the foot.");
            terrain_file(ui, &plant.mesh.clone(), TerrainFile::Plant(i), pick, None);
            ui.end_row();
            ui.label("Layer").on_hover_text("The splat layer it grows on: the layer's weight is the chance a plant grows there.");
            egui::ComboBox::from_id_salt(("plant_layer", i)).selected_text(format!("Layer {}", plant.layer + 1)).show_ui(ui, |ui| {
                for layer in 0..MAX_TERRAIN_LAYERS {
                    ui.selectable_value(&mut plant.layer, layer, format!("Layer {}", layer + 1));
                }
            });
            ui.end_row();
            ui.label("Density").on_hover_text("Plants per square metre where the layer covers the ground fully.");
            ui.add(egui::DragValue::new(&mut plant.density).speed(0.001).range(0.0..=10.0).suffix(" /m²"));
            ui.end_row();
            ui.label("Max slope").on_hover_text("The steepest ground it grows on.");
            ui.add(egui::DragValue::new(&mut plant.max_slope).speed(0.5).range(0.0..=90.0).suffix("°"));
            ui.end_row();
            ui.label("Scale").on_hover_text("Each plant's scale is picked between these.");
            ui.horizontal(|ui| {
                for scale in &mut plant.scale {
                    ui.add(egui::DragValue::new(scale).speed(0.01).range(0.01..=100.0));
                }
            });
            ui.end_row();
            ui.label("Wind").on_hover_text("Metres a point 1 m up bends downwind; it grows with the square of the height.");
            ui.add(egui::DragValue::new(&mut plant.wind).speed(0.001).range(0.0..=10.0).suffix(" m"));
            ui.end_row();
            ui.label("Seed").on_hover_text("Changes where the plants grow.");
            ui.add(egui::DragValue::new(&mut plant.seed));
            ui.end_row();
        });
    }
    if let Some(i) = remove {
        terrain.vegetation.remove(i);
    }
    ui.separator();
    if ui.button("+ Plant").clicked() {
        terrain.vegetation.push(VegetationData::new(String::new()));
    }
    if terrain.heightmap.is_empty() {
        ui.label(egui::RichText::new("Pick a heightmap to build the terrain.").weak());
    }
}

fn draw_ocean(ui: &mut egui::Ui, ocean: &mut Ocean) {
    ui.label(egui::RichText::new("🌊 Ocean").strong());
    ui.separator();
    egui::Grid::new("ocean_grid").num_columns(2).spacing([12.0, 4.0]).show(ui, |ui| {
        ui.label("Sea level").on_hover_text("Height of the still water.");
        ui.add(egui::DragValue::new(&mut ocean.sea_level).speed(0.05).suffix(" m"));
        ui.end_row();

        ui.label("Wind speed").on_hover_text("Unticked, the waves follow the weather's wind: they take about a minute to rise with a storm and three to calm after it.");
        own_or(ui, &mut ocean.wind_speed, 8.0, "from the weather", |v| egui::DragValue::new(v).speed(0.2).range(0.0..=100.0).suffix(" m/s"));
        ui.end_row();

        ui.label("Wind direction").on_hover_text("Degrees from world +X toward +Z the wind blows toward. Unticked, the weather's.");
        own_or(ui, &mut ocean.wind_direction, 0.0, "from the weather", |v| egui::DragValue::new(v).speed(1.0).range(-180.0..=180.0).suffix("°"));
        ui.end_row();

        ui.label("Fetch").on_hover_text("Open water the wind has blown over: more makes higher, longer waves.");
        let mut km = ocean.fetch / 1000.0;
        if ui.add(egui::DragValue::new(&mut km).speed(0.5).range(0.1..=2000.0).suffix(" km")).changed() {
            ocean.fetch = km * 1000.0;
        }
        ui.end_row();

        ui.label("Swell height").on_hover_text("Waves that arrive from storms far off, whatever the wind here. They make the surf on a terrain's shores.");
        ui.add(egui::Slider::new(&mut ocean.swell_height, 0.0..=6.0).suffix(" m"));
        ui.end_row();

        ui.label("Swell direction").on_hover_text("Degrees from world +X toward +Z the swell runs toward. Unticked, from the open sea to the terrain's coast.");
        own_or(ui, &mut ocean.swell_direction, 0.0, "toward the coast", |v| egui::DragValue::new(v).speed(1.0).range(-180.0..=180.0).suffix("°"));
        ui.end_row();

        ui.label("Swell").on_hover_text("How far the long waves line up into parallel crests, as swell from afar does.");
        ui.add(egui::Slider::new(&mut ocean.swell, 0.0..=1.0));
        ui.end_row();

        ui.label("Choppiness").on_hover_text("How much crests sharpen: 0 is round, 1 natural.");
        ui.add(egui::Slider::new(&mut ocean.choppiness, 0.0..=1.5));
        ui.end_row();

        ui.label("Visibility").on_hover_text("How far one sees through the water: about 5 m in a murky harbour, 20 off a temperate coast, 60 in the tropics.");
        ui.add(egui::Slider::new(&mut ocean.visibility, 1.0..=100.0).logarithmic(true).suffix(" m"));
        ui.end_row();
    });

    let mut remove = None;
    for (i, area) in ocean.calm.iter_mut().enumerate() {
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(format!("Calm area {}", i + 1));
            if ui.small_button("✕").on_hover_text("Remove this area").clicked() {
                remove = Some(i);
            }
        });
        egui::Grid::new(("ocean_calm", i)).num_columns(2).spacing([12.0, 4.0]).show(ui, |ui| {
            ui.label("Centre").on_hover_text("World X and Z.");
            ui.horizontal(|ui| {
                for v in &mut area.center {
                    ui.add(egui::DragValue::new(v).speed(0.5).suffix(" m"));
                }
            });
            ui.end_row();

            ui.label("Radius").on_hover_text("The waves grow back to full over its outer third.");
            ui.add(egui::DragValue::new(&mut area.radius).speed(1.0).range(1.0..=100_000.0).suffix(" m"));
            ui.end_row();

            ui.label("Waves").on_hover_text("Share of the open sea's wave height left inside: 0 is a mirror.");
            ui.add(egui::Slider::new(&mut area.waves, 0.0..=1.0));
            ui.end_row();
        });
    }
    if let Some(i) = remove {
        ocean.calm.remove(i);
    }
    ui.separator();
    if ui.add_enabled(ocean.calm.len() < MAX_CALM_AREAS, egui::Button::new("+ Calm area"))
        .on_hover_text("Sheltered water, such as a harbour. Where areas overlap the calmest wins.")
        .clicked()
    {
        ocean.calm.push(CalmArea { center: [0.0; 2], radius: 100.0, waves: 0.3 });
    }
}

/// A checkbox giving the sea a value of its own, and that value or what it follows `otherwise`.
fn own_or<'a>(ui: &mut egui::Ui, value: &'a mut Option<f32>, start: f32, otherwise: &str, drag: impl FnOnce(&'a mut f32) -> egui::DragValue<'a>) {
    ui.horizontal(|ui| {
        let mut own = value.is_some();
        if ui.checkbox(&mut own, "").changed() {
            *value = own.then_some(start);
        }
        match value {
            Some(v) => ui.add(drag(v)),
            None => ui.weak(otherwise),
        }
    });
}

fn draw_light(ui: &mut egui::Ui, data: &mut LightData, keys: &mut KeyButtons, id: u64) {
    let color_key = [EditorTarget::Light(id, LightProperty::Color)];
    let intensity_key = [EditorTarget::Light(id, LightProperty::Intensity)];
    ui.label(egui::RichText::new(data.label()).strong());
    ui.separator();

    match data {
        LightData::Sky { color, intensity, direction } => {
            egui::Grid::new("light_grid").num_columns(2).spacing([12.0, 4.0]).show(ui, |ui| {
                keys.label(ui, "Color", &color_key);
                ui.color_edit_button_rgb(color);
                ui.end_row();

                keys.label(ui, "Intensity", &intensity_key);
                ui.add(egui::DragValue::new(intensity).speed(0.05).range(0.0..=200_000.0).suffix(" lx"));
                ui.end_row();

                ui.label("Direction");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut direction[0]).speed(0.01).prefix("X "));
                    ui.add(egui::DragValue::new(&mut direction[1]).speed(0.01).prefix("Y "));
                    ui.add(egui::DragValue::new(&mut direction[2]).speed(0.01).prefix("Z "));
                });
                ui.end_row();
            });
        }

        LightData::Point { position, color, intensity, radius, source_radius } => {
            egui::Grid::new("light_grid").num_columns(2).spacing([12.0, 4.0]).show(ui, |ui| {
                ui.label("Position");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut position[0]).speed(0.1).prefix("X "));
                    ui.add(egui::DragValue::new(&mut position[1]).speed(0.1).prefix("Y "));
                    ui.add(egui::DragValue::new(&mut position[2]).speed(0.1).prefix("Z "));
                });
                ui.end_row();

                keys.label(ui, "Color", &color_key);
                ui.color_edit_button_rgb(color);
                ui.end_row();

                keys.label(ui, "Intensity", &intensity_key);
                ui.add(egui::DragValue::new(intensity).speed(0.1).range(0.0..=1_000_000.0).suffix(" cd"));
                ui.end_row();

                ui.label("Radius");
                ui.add(egui::DragValue::new(radius).speed(0.1).range(0.0..=1000.0));
                ui.end_row();

                ui.label("Source radius");
                ui.add(egui::DragValue::new(source_radius).speed(0.005).range(0.0..=10.0).suffix(" m"));
                ui.end_row();
            });
        }

        LightData::Spot { position, direction, color, intensity, radius, source_radius, inner_angle, outer_angle } => {
            egui::Grid::new("light_grid").num_columns(2).spacing([12.0, 4.0]).show(ui, |ui| {
                ui.label("Position");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut position[0]).speed(0.1).prefix("X "));
                    ui.add(egui::DragValue::new(&mut position[1]).speed(0.1).prefix("Y "));
                    ui.add(egui::DragValue::new(&mut position[2]).speed(0.1).prefix("Z "));
                });
                ui.end_row();

                ui.label("Direction");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut direction[0]).speed(0.01).prefix("X "));
                    ui.add(egui::DragValue::new(&mut direction[1]).speed(0.01).prefix("Y "));
                    ui.add(egui::DragValue::new(&mut direction[2]).speed(0.01).prefix("Z "));
                });
                ui.end_row();

                keys.label(ui, "Color", &color_key);
                ui.color_edit_button_rgb(color);
                ui.end_row();

                keys.label(ui, "Intensity", &intensity_key);
                ui.add(egui::DragValue::new(intensity).speed(0.1).range(0.0..=1_000_000.0).suffix(" cd"));
                ui.end_row();

                ui.label("Radius");
                ui.add(egui::DragValue::new(radius).speed(0.1).range(0.0..=1000.0));
                ui.end_row();

                ui.label("Source radius");
                ui.add(egui::DragValue::new(source_radius).speed(0.005).range(0.0..=10.0).suffix(" m"));
                ui.end_row();

                let mut inner_deg = inner_angle.to_degrees();
                let mut outer_deg = outer_angle.to_degrees();

                ui.label("Inner Angle");
                if ui.add(egui::DragValue::new(&mut inner_deg).speed(0.5).range(0.0..=89.0).suffix("°")).changed() {
                    *inner_angle = inner_deg.to_radians();
                }
                ui.end_row();

                ui.label("Outer Angle");
                if ui.add(egui::DragValue::new(&mut outer_deg).speed(0.5).range(0.0..=90.0).suffix("°")).changed() {
                    *outer_angle = outer_deg.to_radians();
                }
                ui.end_row();
            });
        }

        LightData::Area { position, right, up, color, intensity } => {
            egui::Grid::new("light_grid").num_columns(2).spacing([12.0, 4.0]).show(ui, |ui| {
                ui.label("Position");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut position[0]).speed(0.1).prefix("X "));
                    ui.add(egui::DragValue::new(&mut position[1]).speed(0.1).prefix("Y "));
                    ui.add(egui::DragValue::new(&mut position[2]).speed(0.1).prefix("Z "));
                });
                ui.end_row();

                ui.label("Right");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut right[0]).speed(0.01).prefix("X "));
                    ui.add(egui::DragValue::new(&mut right[1]).speed(0.01).prefix("Y "));
                    ui.add(egui::DragValue::new(&mut right[2]).speed(0.01).prefix("Z "));
                });
                ui.end_row();

                ui.label("Up");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut up[0]).speed(0.01).prefix("X "));
                    ui.add(egui::DragValue::new(&mut up[1]).speed(0.01).prefix("Y "));
                    ui.add(egui::DragValue::new(&mut up[2]).speed(0.01).prefix("Z "));
                });
                ui.end_row();

                keys.label(ui, "Color", &color_key);
                ui.color_edit_button_rgb(color);
                ui.end_row();

                keys.label(ui, "Intensity", &intensity_key);
                ui.add(egui::DragValue::new(intensity).speed(0.1).range(0.0..=1_000_000.0).suffix(" nt"));
                ui.end_row();
            });
        }
    }
}

fn draw_object(ui: &mut egui::Ui, object: &mut EditorObject, project_dir: Option<&Path>) {
    ui.add(egui::TextEdit::singleline(&mut object.data.name).hint_text(UNNAMED));
    let data = &mut object.data;
    match &mut data.kind {
        ObjectKind::Shape { shape, .. } => {
            ui.horizontal(|ui| {
                ui.label("Shape");
                egui::ComboBox::from_id_salt("shape").selected_text(shape.label()).show_ui(ui, |ui| {
                    for option in Shape::ALL {
                        ui.selectable_value(shape, option, option.label());
                    }
                });
            });
        }
        ObjectKind::Model { uri } => {
            let path = Path::new(uri.as_str());
            let shown = project_dir.and_then(|dir| path.strip_prefix(dir).ok()).unwrap_or(path);
            ui.label(egui::RichText::new(format!("Model {}", shown.display())).weak());
        }
        ObjectKind::PlayerStart => {
            ui.label(
                egui::RichText::new(format!(
                    "The player spawns here with its eyes {PLAYER_EYE_HEIGHT} m up, facing the arrow. Only the heading of the rotation is used."
                ))
                .weak(),
            );
        }
    }
    ui.separator();
    draw_transform(ui, &mut data.translation, &mut data.rotation, &mut data.scale, None);
    if let ObjectKind::Shape { material, .. } = &mut data.kind {
        draw_shape_material(ui, material);
    }
}

fn draw_particles(ui: &mut egui::Ui, data: &mut ParticleData, keys: &mut KeyButtons, node: usize) {
    let key = |p| [EditorTarget::Scene(Target::Particles(node, p))];
    egui::CollapsingHeader::new("Particles").default_open(true).show(ui, |ui| {
        egui::Grid::new("particles_grid").num_columns(2).spacing([12.0, 4.0]).show(ui, |ui| {
            ui.label("Shape");
            egui::ComboBox::from_id_salt("particle_shape")
                .selected_text(match data.shape {
                    ShapeKind::Box => "Box",
                    ShapeKind::Sphere => "Sphere",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut data.shape, ShapeKind::Box, "Box");
                    ui.selectable_value(&mut data.shape, ShapeKind::Sphere, "Sphere");
                });
            ui.end_row();

            match data.shape {
                ShapeKind::Box => {
                    ui.label("Half extents").on_hover_text("Half the box's size along the node's X, Y and Z, in meters.");
                    vec3_drag(ui, &mut data.half_extents, 0.01, 0.0..=f32::MAX, " m");
                    ui.end_row();

                    let mut slanted = data.shear_along.is_some();
                    ui.checkbox(&mut slanted, "Slant along").on_hover_text(
                        "Shears the box so its horizontal slices follow this direction, e.g. a light shaft.",
                    );
                    if slanted {
                        let direction = data.shear_along.get_or_insert([0.0, -1.0, 0.0]);
                        vec3_drag(ui, direction, 0.01, -1.0..=1.0, "");
                    } else {
                        data.shear_along = None;
                    }
                    ui.end_row();
                }
                ShapeKind::Sphere => {
                    ui.label("Radius");
                    ui.add(egui::DragValue::new(&mut data.radius).speed(0.01).range(0.0..=f32::MAX).suffix(" m"));
                    ui.end_row();
                }
            }

            ui.label("Max particles").on_hover_text("Particles alive at once. Shared budget across all emitters.");
            ui.add(egui::DragValue::new(&mut data.count).speed(10.0).range(1..=MAX_PARTICLES));
            ui.end_row();

            keys.label(ui, "Spawn rate", &key(ParticleProperty::SpawnRate));
            ui.add(egui::DragValue::new(&mut data.spawn_rate).speed(1.0).range(0.0..=f32::MAX).suffix(" /s"));
            ui.end_row();

            keys.label(ui, "Lifetime", &key(ParticleProperty::Lifetime));
            range_drag(ui, &mut data.lifetime, 0.1, 1.0, " s");
            ui.end_row();

            keys.label(ui, "Size", &key(ParticleProperty::Size)).on_hover_text("Diameter, min and max.");
            range_drag(ui, &mut data.size, 0.1, 1000.0, " mm");
            ui.end_row();

            keys.label(ui, "Velocity", &key(ParticleProperty::Velocity)).on_hover_text("World-space drift, m/s.");
            vec3_drag(ui, &mut data.velocity, 0.001, f32::MIN..=f32::MAX, "");
            ui.end_row();

            keys.label(ui, "Turbulence", &key(ParticleProperty::Turbulence)).on_hover_text("Speed of the swirling motion added to the drift.");
            ui.add(egui::DragValue::new(&mut data.turbulence).speed(0.001).range(0.0..=f32::MAX).suffix(" m/s"));
            ui.end_row();

            keys.label(ui, "Color", &key(ParticleProperty::Color)).on_hover_text("Scattering albedo when lit, emitted radiance when unlit.");
            ui.color_edit_button_rgb(&mut data.color);
            ui.end_row();

            keys.label(ui, "Opacity", &key(ParticleProperty::Opacity));
            ui.add(egui::Slider::new(&mut data.opacity, 0.0..=1.0));
            ui.end_row();

            ui.label("Lighting");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut data.lighting, Lighting::Lit, "Lit");
                ui.selectable_value(&mut data.lighting, Lighting::Unlit, "Unlit");
            });
            ui.end_row();

            ui.label("");
            ui.add_enabled(data.lighting == Lighting::Lit, egui::Checkbox::new(&mut data.visible_in_light_only, "Direct light only"))
                .on_hover_text("Ignore bounced light, so particles only show where a light reaches them (e.g. a light shaft).");
            ui.end_row();

            ui.label("Collision");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut data.collision, Collision::None, "None");
                ui.selectable_value(&mut data.collision, Collision::Settle, "Settle")
                    .on_hover_text("Particles come to rest on surfaces they fall onto. Only surfaces visible on screen count.");
                ui.selectable_value(&mut data.collision, Collision::Kill, "Kill")
                    .on_hover_text("Particles disappear on surfaces they hit, e.g. rain under awnings. Only surfaces visible on screen count.");
                ui.selectable_value(&mut data.collision, Collision::Splash, "Splash")
                    .on_hover_text("Particles turn into a small splash on surfaces they hit. Only surfaces visible on screen count.");
            });
            ui.end_row();

            ui.label("Render");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut data.render, Render::Disc, "Disc");
                ui.selectable_value(&mut data.render, Render::Streak, "Streak")
                    .on_hover_text("Smeared along the motion, like falling rain.");
                ui.selectable_value(&mut data.render, Render::Splash, "Splash")
                    .on_hover_text("A crown that grows over the particle's life.");
            });
            ui.end_row();

            if data.render == Render::Streak {
                ui.label("Stretch").on_hover_text("Seconds of motion a streak spans.");
                ui.add(egui::DragValue::new(&mut data.stretch).speed(0.001).range(0.0..=1.0).suffix(" s"));
                ui.end_row();
            }

            ui.label("");
            ui.checkbox(&mut data.follow_camera, "Follow camera")
                .on_hover_text("The volume moves with the camera horizontally, so it always surrounds the viewer.");
            ui.end_row();
        });

        let mean_life = (data.lifetime[0] + data.lifetime[1]) * 0.5;
        let steady = data.spawn_rate * mean_life;
        let text = if steady > data.count as f32 * 1.05 {
            format!("Spawning {steady:.0} per lifetime: capped at {}, so particles are recycled early.", data.count)
        } else {
            format!("≈ {steady:.0} alive once settled.")
        };
        ui.label(egui::RichText::new(text).weak());
    });
}

fn vec3_drag(ui: &mut egui::Ui, v: &mut [f32; 3], speed: f64, range: std::ops::RangeInclusive<f32>, suffix: &str) {
    ui.horizontal(|ui| {
        for (value, axis) in v.iter_mut().zip(["X ", "Y ", "Z "]) {
            ui.add(egui::DragValue::new(value).speed(speed).range(range.clone()).prefix(axis).suffix(suffix));
        }
    });
}

/// A min–max pair shown × `scale` (e.g. meters as millimeters). Min stays at or below max.
fn range_drag(ui: &mut egui::Ui, pair: &mut [f32; 2], speed: f64, scale: f32, suffix: &str) {
    let shown = pair.map(|v| v * scale);
    let [mut lo, mut hi] = shown;
    ui.horizontal(|ui| {
        ui.add(egui::DragValue::new(&mut lo).speed(speed).range(0.0..=hi).suffix(suffix));
        ui.label("–");
        ui.add(egui::DragValue::new(&mut hi).speed(speed).range(lo..=f32::MAX).suffix(suffix));
    });
    // Only write back on an edit: dividing the shown values back out can change the last bit,
    // which would read as an unsaved change.
    if [lo, hi] != shown {
        *pair = [lo / scale, hi / scale];
    }
}

fn draw_shape_material(ui: &mut egui::Ui, material: &mut ShapeMaterial) {
    ui.collapsing("Material", |ui| {
        egui::Grid::new("shape_material_grid").num_columns(2).spacing([12.0, 4.0]).show(ui, |ui| {
            ui.label("Base Color");
            ui.horizontal(|ui| {
                let color = &mut material.base_color;
                let mut rgb = [color[0], color[1], color[2]];
                ui.color_edit_button_rgb(&mut rgb);
                color[..3].copy_from_slice(&rgb);
                ui.add(egui::DragValue::new(&mut color[3]).speed(0.01).range(0.0..=1.0).prefix("A "));
            });
            ui.end_row();

            ui.label("Metallic");
            ui.add(egui::Slider::new(&mut material.metallic, 0.0..=1.0));
            ui.end_row();

            ui.label("Roughness");
            ui.add(egui::Slider::new(&mut material.roughness, 0.0..=1.0));
            ui.end_row();

            ui.label("Emissive");
            ui.horizontal(|ui| {
                ui.color_edit_button_rgb(&mut material.emissive);
                ui.add(egui::DragValue::new(&mut material.emissive_strength).speed(0.1).range(0.0..=f32::MAX).prefix("× "));
            });
            ui.end_row();
        });
    });
}

/// `keys`: the node whose fields get ◆ buttons, if the transform is a glTF node's.
fn draw_transform(
    ui: &mut egui::Ui,
    translation: &mut [f32; 3],
    rotation: &mut [f32; 4],
    scale: &mut [f32; 3],
    mut keys: Option<(&mut KeyButtons, usize)>,
) {
    let mut label = |ui: &mut egui::Ui, text: &str, target: fn(usize) -> Target| match &mut keys {
        Some((keys, node)) => {
            keys.label(ui, text, &[EditorTarget::Scene(target(*node))]);
        }
        None => {
            ui.label(text);
        }
    };
    ui.collapsing("Transform", |ui| {
        let euler = quat_to_euler(*rotation);
        let mut euler_edit = euler;

        egui::Grid::new("transform_grid")
            .num_columns(2)
            .spacing([12.0, 4.0])
            .show(ui, |ui| {
                label(ui, "Translation", Target::Translation);
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut translation[0]).speed(0.1).prefix("X "));
                    ui.add(egui::DragValue::new(&mut translation[1]).speed(0.1).prefix("Y "));
                    ui.add(egui::DragValue::new(&mut translation[2]).speed(0.1).prefix("Z "));
                });
                ui.end_row();

                label(ui, "Rotation", Target::Rotation);
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut euler_edit[0]).speed(0.5).prefix("X ").suffix("°"));
                    ui.add(egui::DragValue::new(&mut euler_edit[1]).speed(0.5).prefix("Y ").suffix("°"));
                    ui.add(egui::DragValue::new(&mut euler_edit[2]).speed(0.5).prefix("Z ").suffix("°"));
                });
                ui.end_row();

                label(ui, "Scale", Target::Scale);
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut scale[0]).speed(0.01).prefix("X "));
                    ui.add(egui::DragValue::new(&mut scale[1]).speed(0.01).prefix("Y "));
                    ui.add(egui::DragValue::new(&mut scale[2]).speed(0.01).prefix("Z "));
                });
                ui.end_row();
            });

        if euler_edit != euler {
            *rotation = euler_to_quat(euler_edit);
        }
    });
}

fn draw_material(ui: &mut egui::Ui, edit: &mut NodeEdit, keys: &mut KeyButtons, emissive_targets: &[EditorTarget]) {
    ui.collapsing("Material", |ui| {
        egui::Grid::new("material_grid")
            .num_columns(2)
            .spacing([12.0, 4.0])
            .show(ui, |ui| {
                let color = edit.base_color.get_or_insert([1.0, 1.0, 1.0, 1.0]);
                ui.label("Base Color");
                ui.horizontal(|ui| {
                    let mut rgb = [color[0], color[1], color[2]];
                    ui.color_edit_button_rgb(&mut rgb);
                    color[0] = rgb[0];
                    color[1] = rgb[1];
                    color[2] = rgb[2];
                    ui.add(egui::DragValue::new(&mut color[3]).speed(0.01).range(0.0..=1.0).prefix("A "));
                });
                ui.end_row();

                let metallic = edit.metallic_factor.get_or_insert(0.0);
                ui.label("Metallic");
                ui.add(egui::Slider::new(metallic, 0.0..=1.0));
                ui.end_row();

                let roughness = edit.roughness_factor.get_or_insert(1.0);
                ui.label("Roughness");
                ui.add(egui::Slider::new(roughness, 0.0..=1.0));
                ui.end_row();

                let emissive = edit.emissive_factor.get_or_insert([0.0; 3]);
                keys.label(ui, "Emissive", emissive_targets);
                ui.color_edit_button_rgb(emissive);
                ui.end_row();
            });
    });
}

fn draw_camera(
    ui: &mut egui::Ui,
    camera: &mut CameraEdit,
    active: &mut bool,
    project_stops: f32,
    keys: &mut KeyButtons,
    fov: &[EditorTarget],
    compensation: &[EditorTarget],
) {
    ui.collapsing("Camera", |ui| {
        ui.horizontal(|ui| {
            keys.label(ui, "", &[EditorTarget::Scene(Target::ActiveCamera)]);
            ui.checkbox(active, "Active camera").on_hover_text(
                "The camera the scene is seen through. It starts the game; the ◆ keys a cut to it at the \
                 playhead, and once the clip has cuts, checking it keys one.",
            );
        });

        egui::Grid::new("camera_grid")
            .num_columns(2)
            .spacing([12.0, 4.0])
            .show(ui, |ui| {
                keys.label(ui, "FOV Y", fov);
                ui.add(egui::DragValue::new(&mut camera.fov_y_deg).speed(0.5).range(1.0..=170.0).suffix("°"));
                ui.end_row();

                ui.label("Near");
                ui.add(egui::DragValue::new(&mut camera.near).speed(0.001).range(0.0001..=1000.0));
                ui.end_row();

                ui.label("Far");
                ui.horizontal(|ui| {
                    let mut infinite = camera.far.is_none();
                    if let Some(far) = &mut camera.far {
                        ui.add(egui::DragValue::new(far).speed(1.0).range(camera.near..=1_000_000.0));
                    }
                    if ui.checkbox(&mut infinite, "Infinite").changed() {
                        camera.far = (!infinite).then_some(DEFAULT_FAR.max(camera.near * 2.0));
                    }
                });
                ui.end_row();

                ui.label("Aspect");
                ui.horizontal(|ui| {
                    let selected = match camera.aspect {
                        None => "Viewport".to_string(),
                        Some(a) => ASPECT_PRESETS
                            .iter()
                            .find(|(_, r)| (r - a).abs() < 1e-3)
                            .map_or_else(|| "Custom".to_string(), |(name, _)| name.to_string()),
                    };
                    egui::ComboBox::from_id_salt("camera_aspect").selected_text(selected).show_ui(ui, |ui| {
                        ui.selectable_value(&mut camera.aspect, None, "Viewport");
                        for &(name, ratio) in ASPECT_PRESETS {
                            ui.selectable_value(&mut camera.aspect, Some(ratio), name);
                        }
                    });
                    if let Some(aspect) = &mut camera.aspect {
                        ui.add(egui::DragValue::new(aspect).speed(0.01).range(0.1..=10.0).max_decimals(3));
                    }
                });
                ui.end_row();
            });

        ui.add_space(4.0);
        let mut physical = camera.physical.is_some();
        if ui.checkbox(&mut physical, "Physical exposure").changed() {
            camera.physical = physical.then(PhysicalCamera::default);
        }
        match &mut camera.physical {
            Some(p) => {
                egui::Grid::new("camera_exposure_grid")
                    .num_columns(2)
                    .spacing([12.0, 4.0])
                    .show(ui, |ui| {
                        ui.checkbox(&mut p.auto_exposure, "Auto exposure").on_hover_text("Adapt the exposure to the view; aperture, shutter and ISO then only shape depth of field and motion blur.");
                        ui.end_row();

                        if p.auto_exposure {
                            keys.label(ui, "Compensation", compensation);
                            ui.add(egui::DragValue::new(&mut p.exposure_compensation).speed(0.05).range(-10.0..=10.0).suffix(" EV"));
                            ui.end_row();
                        }

                        ui.label("Aperture");
                        ui.add(egui::DragValue::new(&mut p.aperture).speed(0.05).range(0.7..=64.0).prefix("f/"));
                        ui.end_row();

                        ui.label("Shutter");
                        let mut denominator = 1.0 / p.shutter_speed;
                        let shutter = egui::DragValue::new(&mut denominator).speed(1.0).range(1.0..=8000.0).prefix("1/").suffix(" s");
                        if ui.add(shutter).changed() {
                            p.shutter_speed = 1.0 / denominator;
                        }
                        ui.end_row();

                        ui.label("ISO");
                        ui.add(egui::DragValue::new(&mut p.iso).speed(10.0).range(25.0..=102_400.0));
                        ui.end_row();

                        let mut dof = p.depth_of_field.is_some();
                        if ui.checkbox(&mut dof, "Depth of field").on_hover_text("Blur by distance from the focus, from the aperture (wider = shallower).").changed() {
                            p.depth_of_field = dof.then(FocusSettings::default);
                        }
                        ui.end_row();

                        if let Some(focus) = &mut p.depth_of_field {
                            ui.label("Focus");
                            ui.horizontal(|ui| {
                                ui.add_enabled(!focus.autofocus, egui::DragValue::new(&mut focus.focus_distance).speed(0.05).range(0.1..=1000.0).suffix(" m"));
                                ui.checkbox(&mut focus.autofocus, "Auto").on_hover_text("Focus on the nearest surface at the centre of the view, easing toward it.");
                            });
                            ui.end_row();

                            ui.label("In-focus range").on_hover_text("Depth around the focus that stays fully sharp; blur grows from its edges.");
                            ui.add(egui::DragValue::new(&mut focus.focus_range).speed(0.05).range(0.0..=1000.0).suffix(" m"));
                            ui.end_row();

                            ui.label("Near blur").on_hover_text("Strength of the blur in front of the focus (1 = the lens's).");
                            ui.add(egui::Slider::new(&mut focus.near_blur, 0.0..=2.0));
                            ui.end_row();

                            ui.label("Far blur").on_hover_text("Strength of the blur behind the focus (1 = the lens's).");
                            ui.add(egui::Slider::new(&mut focus.far_blur, 0.0..=2.0));
                            ui.end_row();

                            ui.label("Max blur").on_hover_text("Widest blur, in pixels of a 1080p image. Lower is also cheaper.");
                            ui.add(egui::Slider::new(&mut focus.max_blur, 2.0..=64.0).suffix(" px"));
                            ui.end_row();
                        }
                    });
                ui.label(egui::RichText::new(format!("EV₁₀₀ {:.1}", p.ev100())).weak());
                ui.label(egui::RichText::new("Visible through Assume Camera View and in the player.").small().weak());
            }
            None => {
                ui.label(egui::RichText::new(format!("Uses the project exposure ({project_stops:+.1} EV, Camera menu)")).weak());
            }
        }
    });
}

fn rename_node(nodes: &mut [SceneNode], idx: usize, name: &str) {
    for node in nodes {
        if node.index == idx {
            node.name = if name.is_empty() { UNNAMED.to_string() } else { name.to_string() };
            return;
        }
        rename_node(&mut node.children, idx, name);
    }
}

fn find_node(
    node: &crate::state::SceneNode,
    idx: usize,
) -> Option<&crate::state::SceneNode> {
    if node.index == idx {
        return Some(node);
    }
    node.children.iter().find_map(|c| find_node(c, idx))
}
