use std::sync::RwLock;

use egui::Ui;
use engine::rendering::camera::Camera;
use engine::rendering::debug_flags::{GBufferView, QualityTier, RenderDebugFlags};
use engine_core::world::World;

use crate::state::{CameraSettings, EditorState};

const SAVE_SHORTCUT: egui::KeyboardShortcut = egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::S);
const GRID_SHORTCUT: egui::KeyboardShortcut = egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::G);
const UNDO_SHORTCUT: egui::KeyboardShortcut = egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::Z);
const REDO_SHORTCUT: egui::KeyboardShortcut = egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::Y);
const REDO_ALT_SHORTCUT: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::COMMAND.plus(egui::Modifiers::SHIFT), egui::Key::Z);
const DELETE_SHORTCUT: egui::KeyboardShortcut = egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::Delete);

pub fn draw(root: &mut Ui, state: &mut EditorState, world: &World, debug_flags: &RwLock<RenderDebugFlags>) {
    let can_save = state.document.is_some();
    if can_save && root.ctx().input_mut(|i| i.consume_shortcut(&SAVE_SHORTCUT)) {
        state.save_requested = true;
    }
    let typing = root.ctx().egui_wants_keyboard_input();
    if !typing && root.ctx().input_mut(|i| i.consume_shortcut(&GRID_SHORTCUT)) {
        let mut flags = debug_flags.write().expect("debug_flags poisoned");
        flags.show_grid.toggle();
    }
    // While typing, these belong to the text field (its own undo, deleting characters).
    if !typing {
        // Ctrl+Shift+Z first: Ctrl+Z would also match it.
        if root.ctx().input_mut(|i| i.consume_shortcut(&REDO_ALT_SHORTCUT) || i.consume_shortcut(&REDO_SHORTCUT)) {
            state.redo();
        } else if root.ctx().input_mut(|i| i.consume_shortcut(&UNDO_SHORTCUT)) {
            state.undo();
        }
        if root.ctx().input_mut(|i| i.consume_shortcut(&DELETE_SHORTCUT)) {
            state.delete_selected();
        }
    }

    egui::Panel::top("toolbar").show(root, |ui| {
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("File", |ui| {
                if ui.button("New Project…").clicked() {
                    state.new_project_requested = true;
                    ui.close();
                }
                if ui.button("Open Project…").clicked() {
                    state.open_project_requested = true;
                    ui.close();
                }

                let recent = state.recent_projects.entries.clone();
                ui.add_enabled_ui(!recent.is_empty(), |ui| {
                    ui.menu_button("Open Recent", |ui| {
                        for entry in &recent {
                            let label = format!("{}\n{}", entry.name, entry.path.display());
                            if ui.button(&label).clicked() {
                                state.open_recent_path = Some(entry.path.clone());
                                ui.close();
                            }
                        }
                    });
                });

                ui.separator();
                let has_project = state.project.is_some();
                if ui.add_enabled(has_project, egui::Button::new("Open Scene…")).clicked() {
                    state.open_requested = true;
                    ui.close();
                }
                if ui.add_enabled(has_project, egui::Button::new("Import Scene…")).clicked() {
                    state.import_requested = true;
                    ui.close();
                }
                let save = egui::Button::new("Save Scene").shortcut_text(ui.ctx().format_shortcut(&SAVE_SHORTCUT));
                if ui.add_enabled(can_save, save).clicked() {
                    state.save_requested = true;
                    ui.close();
                }
                if ui.add_enabled(can_save, egui::Button::new("Export Scene…")).clicked() {
                    state.export_requested = true;
                    ui.close();
                }
            });

            ui.menu_button("Edit", |ui| {
                let undo = egui::Button::new("Undo").shortcut_text(ui.ctx().format_shortcut(&UNDO_SHORTCUT));
                if ui.add_enabled(state.history.can_undo(), undo).clicked() {
                    state.undo();
                    ui.close();
                }
                let redo = egui::Button::new("Redo").shortcut_text(ui.ctx().format_shortcut(&REDO_SHORTCUT));
                if ui.add_enabled(state.history.can_redo(), redo).clicked() {
                    state.redo();
                    ui.close();
                }
                ui.separator();
                let delete = egui::Button::new("Delete").shortcut_text(ui.ctx().format_shortcut(&DELETE_SHORTCUT));
                if ui.add_enabled(state.selected.is_some(), delete).clicked() {
                    state.delete_selected();
                    ui.close();
                }
            });
            ui.add_enabled_ui(state.project.is_some(), |ui| {
                ui.menu_button("Project", |ui| draw_project_menu(ui, state, debug_flags));
            });
            ui.add_enabled_ui(state.project.is_some(), |ui| {
                ui.menu_button("Build", |ui| super::build::draw_menu(ui, state));
            });
            ui.menu_button("View", |ui| draw_view_menu(ui, state, debug_flags));
            ui.menu_button("Camera", |ui| {
                draw_camera_settings(ui, &mut state.camera_settings);
                if state.view_physical().is_some() {
                    ui.label(egui::RichText::new("This view uses the scene camera's physical exposure instead").small().weak());
                }
                ui.separator();
                ui.checkbox(&mut state.preview_active_camera, "Look Through Active Camera").on_hover_text(
                    "See the scene through the active camera, following its animated cuts while a clip previews.",
                );
                ui.separator();
                let camera = state.editor_camera_key.and_then(|key| world.get_entity::<Camera>(key));
                let copy = ui.add_enabled(camera.is_some(), egui::Button::new("Copy View as Capture Args"))
                    .on_hover_text("--eye / --target / --exposure for sandbox's capture tool, to render this view headless");
                if let Some(camera) = camera
                    && copy.clicked()
                {
                    let (e, t) = (camera.eye, camera.target);
                    ui.ctx().copy_text(format!(
                        "--eye {:.3},{:.3},{:.3} --target {:.3},{:.3},{:.3} --exposure {}",
                        e.x, e.y, e.z, t.x, t.y, t.z, camera.exposure
                    ));
                    state.status = "Copied the view's capture arguments".into();
                    ui.close();
                }
            });
        });
    });

    egui::Panel::bottom("statusbar").show(root, |ui| {
        ui.horizontal(|ui| {
            if state.build.running.is_some() {
                ui.spinner();
            }
            if state.is_dirty() {
                ui.label(egui::RichText::new("● Unsaved changes").color(ui.visuals().warn_fg_color))
                    .on_hover_text("Auto-save keeps a recovery copy a minute after a change; Save (Ctrl+S) writes the scene.");
                ui.separator();
            }
            ui.label(&state.status);
        });
    });
}

fn draw_project_menu(ui: &mut Ui, state: &mut EditorState, debug_flags: &RwLock<RenderDebugFlags>) {
    let scenes = state.project_scenes.clone();
    let Some(project) = state.project.as_mut() else { return };
    ui.menu_button("Default Scene", |ui| {
        ui.radio_value(&mut project.default_scene, None, "None");
        for scene in scenes {
            let label = scene.trim_prefix("scenes/").to_string();
            ui.radio_value(&mut project.default_scene, Some(scene), label);
        }
    });
    if ui.button("Render Settings…").clicked() {
        debug_flags.write().expect("debug_flags poisoned").show_render_settings = true;
        ui.close();
    }
}

fn draw_view_menu(ui: &mut Ui, state: &mut EditorState, debug_flags: &RwLock<RenderDebugFlags>) {
    let mut flags = debug_flags.write().expect("debug_flags poisoned");
    let grid = egui::Button::selectable(flags.show_grid, "Grid").shortcut_text(ui.ctx().format_shortcut(&GRID_SHORTCUT));
    if ui.add(grid).clicked() {
        flags.show_grid.toggle();
    }
    if ui.add(egui::Button::selectable(state.view_settings.gizmos, "Gizmos")).clicked() {
        state.view_settings.gizmos.toggle();
    }
    if ui.add(egui::Button::selectable(state.timeline.show, "Animation")).clicked() {
        state.timeline.show.toggle();
    }
    if ui.add(egui::Button::selectable(state.show_gi_panel, "Global Illumination…")).clicked() {
        state.show_gi_panel.toggle();
        ui.close();
    }
    ui.menu_button(format!("Quality: {}", flags.quality.label()), |ui| {
        for tier in QualityTier::ALL {
            if ui.add(egui::Button::selectable(flags.quality == tier, tier.label())).clicked() {
                flags.set_quality(tier);
            }
        }
        ui.separator();
        if ui.button("Edit Presets…").clicked() {
            state.show_quality_panel = true;
            ui.close();
        }
    });
    ui.separator();
    if ui.add(egui::Button::selectable(flags.reflections, "Reflections")).clicked() {
        flags.reflections.toggle();
    }
    let ssr = egui::Button::selectable(flags.ssr, "Screen-space reflections");
    if ui.add_enabled(flags.reflections, ssr).clicked() {
        flags.ssr.toggle();
    }
    let traced = egui::Button::selectable(flags.traced_reflections, "Ray-traced reflections");
    if ui.add_enabled(flags.reflections, traced).clicked() {
        flags.traced_reflections.toggle();
    }
    let probe = egui::Button::selectable(flags.reflection_probe, "Reflection probe");
    if ui.add_enabled(flags.reflections, probe).clicked() {
        flags.reflection_probe.toggle();
    }
    if ui.add(egui::Button::selectable(flags.ambient_occlusion, "Ambient occlusion")).clicked() {
        flags.ambient_occlusion.toggle();
    }
    if ui.add(egui::Button::selectable(flags.contact_shadows, "Contact shadows")).clicked() {
        flags.contact_shadows.toggle();
    }
    if ui.add(egui::Button::selectable(flags.particles, "Particles")).clicked() {
        flags.particles.toggle();
    }
    ui.menu_button("G-buffer view", |ui| {
        for view in GBufferView::ALL {
            ui.radio_value(&mut flags.view, view, view.label());
        }
    });
}

fn draw_camera_settings(ui: &mut Ui, settings: &mut CameraSettings) {
    egui::Grid::new("camera_settings_grid")
        .num_columns(2)
        .spacing([12.0, 6.0])
        .show(ui, |ui| {
            ui.label("Move speed");
            ui.add(
                egui::DragValue::new(&mut settings.move_speed)
                    .speed(0.1)
                    .range(CameraSettings::MIN_SPEED..=CameraSettings::MAX_SPEED)
                    .suffix(" u/s"),
            );
            ui.end_row();

            ui.label("Shift multiplier");
            ui.add(egui::DragValue::new(&mut settings.fast_multiplier).speed(0.05).range(1.0..=20.0).prefix("×"));
            ui.end_row();

            ui.label("Auto exposure");
            ui.checkbox(&mut settings.auto_exposure, "")
                .on_hover_text("Adapt the exposure to how bright the frame is. Cameras with physical exposure keep theirs.");
            ui.end_row();

            ui.label(if settings.auto_exposure { "Compensation" } else { "Exposure" });
            ui.add(egui::DragValue::new(&mut settings.exposure_stops).speed(0.05).range(-24.0..=24.0).suffix(" EV"));
            ui.end_row();
        });
    ui.label(egui::RichText::new("Scroll while holding LMB to adjust speed").small().weak());
    if ui.button("Reset to defaults").clicked() {
        *settings = CameraSettings::default();
    }
}
