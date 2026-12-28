mod add_menu;
mod animation;
mod assets;
mod build;
mod gizmo;
mod hierarchy;
mod inspector;
mod toolbar;
mod view_settings;

use std::sync::{Arc, RwLock};

use engine_core::world::World;
use engine::rendering::debug_flags::{QualityPreset, QualityPresets, QualityTier, RenderDebugFlags};
use engine::rendering::debug_layer;
use engine::ui::UiLayer;

use crate::state::{Prompt, PromptAnswer, SharedState};

pub struct EditorUiLayer {
    state: SharedState,
    assets: assets::AssetPanel,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,
}

impl EditorUiLayer {
    pub fn new(state: SharedState, debug_flags: Arc<RwLock<RenderDebugFlags>>) -> Self {
        Self { state, assets: assets::AssetPanel::default(), debug_flags }
    }
}

impl UiLayer for EditorUiLayer {
    fn ui(&mut self, ctx: &egui::Context, world: &World) {
        let Ok(mut state) = self.state.try_lock() else { return };
        view_settings::sync(&mut state, &mut self.debug_flags.write().expect("debug_flags poisoned"));
        let (viewport, add) = ctx.root_ui(|root| {
            toolbar::draw(root, &mut state, world, &self.debug_flags);
            let add = hierarchy::draw(root, &mut state);
            inspector::draw(root, &mut state);
            self.assets.draw(root, &mut state);
            animation::draw(root, &mut state);
            (root.available_rect_before_wrap(), add)
        });
        if let Some(kind) = add {
            gizmo::place(&mut state, world, kind, viewport, Some(viewport.center()));
        }
        ctx.data_mut(|d| d.insert_temp(egui::Id::unique(engine::ui::SCENE_VIEWPORT_ID), viewport));
        gizmo::draw(ctx, &mut state, world, viewport);
        draw_gi_window(ctx, &mut state, &self.debug_flags);
        draw_quality_window(ctx, &mut state, &self.debug_flags);
        build::draw_log_window(ctx, &mut state);
        draw_camera_hints(ctx);
        draw_prompt(ctx, &mut state);
        // Not for a click, which selects or opens the Add menu.
        if state.camera_dragging && ctx.input(|i| i.pointer.is_decidedly_dragging()) {
            ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
        }

        state.close_guard.set_veto(state.is_dirty());
        if state.close_guard.take_close_request() {
            state.prompt = Some(Prompt::Exit);
        }

        // One undo step per finished interaction: nothing is committed while a button is held
        // (gizmo or slider drags) or text is being typed (a name, a value typed into a field).
        let interacting = ctx.input(|i| i.pointer.any_down()) || ctx.egui_wants_keyboard_input();
        if !interacting {
            let now = state.snapshot();
            state.history.commit(now);
        }
    }
}

/// The question in `state.prompt`, as a modal dialog. The answer goes to `prompt_answer`.
fn draw_prompt(ctx: &egui::Context, state: &mut crate::state::EditorState) {
    let Some(prompt) = state.prompt.clone() else { return };
    if state.prompt_answer.is_some() {
        return;
    }
    let scene = state
        .file_path
        .as_ref()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "the scene".to_string());
    let (title, body, yes, no, cancel) = match &prompt {
        Prompt::Exit => (
            "Unsaved changes",
            format!("Save the changes to {scene} before closing?"),
            "Save",
            "Don't Save",
            Some("Cancel"),
        ),
        Prompt::Reload => (
            "Scene changed on disk",
            format!("{scene} was changed outside the editor, but you have unsaved changes. Reloading discards them."),
            "Reload",
            "Keep My Changes",
            None,
        ),
        Prompt::Recover(_) => (
            "Recover unsaved changes",
            format!("{scene} has an auto-saved copy with changes that were never saved. Restore them?"),
            "Restore",
            "Discard",
            None,
        ),
    };
    let mut answer = None;
    egui::Modal::new(egui::Id::unique("editor_prompt")).show(ctx, |ui| {
        ui.set_max_width(360.0);
        ui.heading(title);
        ui.label(body);
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if ui.button(yes).clicked() {
                answer = Some(PromptAnswer::Yes);
            }
            if ui.button(no).clicked() {
                answer = Some(PromptAnswer::No);
            }
            if let Some(cancel) = cancel
                && ui.button(cancel).clicked()
            {
                answer = Some(PromptAnswer::Cancel);
            }
        });
    });
    if answer.is_none() && cancel_pressed(ctx) && matches!(prompt, Prompt::Exit) {
        answer = Some(PromptAnswer::Cancel);
    }
    state.prompt_answer = answer;
}

fn cancel_pressed(ctx: &egui::Context) -> bool {
    ctx.input(|i| i.key_pressed(egui::Key::Escape))
}

/// View ▸ Global Illumination: the DDGI probe settings, saved in `project.json` and used by builds.
fn draw_gi_window(ctx: &egui::Context, state: &mut crate::state::EditorState, debug_flags: &RwLock<RenderDebugFlags>) {
    let mut open = state.show_gi_panel;
    egui::Window::new("Global Illumination").open(&mut open).resizable(false).show(ctx, |ui| {
        let mut flags = debug_flags.write().expect("debug_flags poisoned");
        debug_layer::gi_controls(ui, &mut flags);
        ui.checkbox(&mut flags.show_probes, "Show probes");
        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("Reset to defaults").clicked() {
                let defaults = RenderDebugFlags::default();
                flags.ddgi_hysteresis = defaults.ddgi_hysteresis;
                flags.ddgi_normal_bias = defaults.ddgi_normal_bias;
                flags.ddgi_view_bias = defaults.ddgi_view_bias;
                flags.ddgi_probe_spacing = defaults.ddgi_probe_spacing;
                flags.ddgi_grid_anchor = defaults.ddgi_grid_anchor;
                flags.ddgi_indirect_intensity = defaults.ddgi_indirect_intensity;
                flags.ddgi_bounce = defaults.ddgi_bounce;
                flags.ddgi_update_interval = defaults.ddgi_update_interval;
            }
            ui.label(egui::RichText::new("Saved with the project; builds use them too.").small().weak());
        });
    });
    state.show_gi_panel = open;
}

/// View ▸ Quality Presets: what each tier sets, saved in `project.json` (builds use the selected
/// tier). Clicking a tier's name selects it; edits to the selected tier apply at once.
fn draw_quality_window(ctx: &egui::Context, state: &mut crate::state::EditorState, debug_flags: &RwLock<RenderDebugFlags>) {
    type Toggle = fn(&mut QualityPreset) -> &mut bool;
    type Count = fn(&mut QualityPreset) -> &mut u32;
    const TOGGLES: [(&str, Toggle); 12] = [
        ("Screen-space reflections", |p| &mut p.ssr),
        ("Ray-traced reflections", |p| &mut p.traced_reflections),
        ("Reflection probe", |p| &mut p.reflection_probe),
        ("Ambient occlusion", |p| &mut p.ambient_occlusion),
        ("Contact shadows", |p| &mut p.contact_shadows),
        ("Half-resolution shadows", |p| &mut p.shadow_mask),
        ("Temporal AA", |p| &mut p.taa),
        ("Bloom", |p| &mut p.bloom),
        ("Motion blur", |p| &mut p.motion_blur),
        ("Subsurface scattering", |p| &mut p.subsurface),
        ("Parallax relief", |p| &mut p.relief),
        ("Half-resolution water reflections", |p| &mut p.half_water_reflections),
    ];
    const COUNTS: [(&str, Count, u32, u32); 17] = [
        ("Render scale (%)", |p| &mut p.render_scale, 50, 100),
        ("Shadowed lights", |p| &mut p.max_shadowed_lights, 0, 32),
        ("Lights with soft shadows", |p| &mut p.shadow_mask_lights, 0, 4),
        ("Shadow pages per frame", |p| &mut p.shadow_page_budget, 0, 64),
        ("Emissive mesh lights", |p| &mut p.max_emissive_lights, 0, 32),
        ("GI rays per probe", |p| &mut p.ddgi_rays_per_probe, 32, 128),
        ("GI update interval (frames)", |p| &mut p.ddgi_update_interval, 1, 8),
        ("Skinned BVH triangles per frame", |p| &mut p.skin_refit_triangles, 0, 100_000),
        ("Streaming memory (MiB)", |p| &mut p.streaming_memory_mb, 256, 16_384),
        ("Optional streaming levels", |p| &mut p.streaming_optional_levels, 0, 3),
        ("Sun shadow distance (m)", |p| &mut p.shadow_distance, 50, 2000),
        ("Cloud steps", |p| &mut p.cloud_steps, 16, 256),
        ("Cloud block (1 pixel marched per N×N)", |p| &mut p.cloud_checker, 1, 4),
        ("Cloud shadow interval (frames)", |p| &mut p.cloud_shadow_interval, 1, 32),
        ("Far fog steps", |p| &mut p.far_fog_steps, 0, 32),
        ("Ray tracing simplification (%)", |p| &mut p.trace_simplification, 0, 200),
        ("Water detail", |p| &mut p.water_detail, 0, 3),
    ];

    let mut open = state.show_quality_panel;
    egui::Window::new("Quality Presets").open(&mut open).resizable(false).show(ctx, |ui| {
        let mut flags = debug_flags.write().expect("debug_flags poisoned");
        let selected = *flags.presets.get(flags.quality);
        egui::Grid::new("quality_presets").num_columns(5).striped(true).show(ui, |ui| {
            ui.label("");
            for tier in QualityTier::ALL {
                let name = egui::RichText::new(tier.label()).strong();
                if ui.selectable_label(flags.quality == tier, name).on_hover_text("Use this tier").clicked() {
                    flags.set_quality(tier);
                }
            }
            ui.end_row();
            for (label, field) in TOGGLES {
                ui.label(label);
                for tier in QualityTier::ALL {
                    ui.checkbox(field(flags.presets.get_mut(tier)), "").on_hover_text(format!("{label} ({})", tier.label()));
                }
                ui.end_row();
            }
            for (label, field, min, max) in COUNTS {
                ui.label(label);
                for tier in QualityTier::ALL {
                    ui.add(egui::DragValue::new(field(flags.presets.get_mut(tier))).range(min..=max));
                }
                ui.end_row();
            }
        });
        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("Reset to defaults").clicked() {
                flags.presets = QualityPresets::default();
            }
            ui.label(egui::RichText::new("Saved with the project; builds use the selected tier.").small().weak());
        });
        if *flags.presets.get(flags.quality) != selected {
            let tier = flags.quality;
            flags.set_quality(tier);
        }
    });
    state.show_quality_panel = open;
}

fn draw_camera_hints(ctx: &egui::Context) {
    let screen = ctx.content_rect();
    let margin = 12.0;

    egui::Area::new(egui::Id::unique("camera_hints"))
        .fixed_pos(egui::pos2(screen.right() - margin, screen.bottom() - margin))
        .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(0.0, 0.0))
        .interactable(false)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(egui::Color32::from_black_alpha(140))
                .corner_radius(4.0)
                .inner_margin(egui::Margin::symmetric(8, 6))
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    let hint_color = egui::Color32::from_gray(200);
                    let label_color = egui::Color32::from_gray(140);
                    let font = egui::TextStyle::Small.resolve(ui.style());

                    for (key, action) in [
                        ("WASD / QE", "Move / Down, Up"),
                        ("Shift",    "Move faster"),
                        ("LMB drag", "Look"),
                        ("RMB drag", "Orbit / Look when moving"),
                        ("MMB drag", "Pan"),
                        ("Scroll",   "Zoom"),
                        ("Look + Scroll", "Move speed"),
                        ("Click",    "Select"),
                        ("RMB click", "Add here"),
                        ("Del",      "Delete selected"),
                        ("Ctrl+Z / Ctrl+Y", "Undo / Redo"),
                        ("1 / 2 / 3", "Move / Rotate / Scale"),
                        ("G",        "Toggle grid"),
                    ] {
                        ui.horizontal(|ui| {
                            ui.add(egui::Label::new(
                                egui::RichText::new(key).font(font.clone()).color(hint_color),
                            ));
                            ui.add(egui::Label::new(
                                egui::RichText::new(action).font(font.clone()).color(label_color),
                            ));
                        });
                    }
                });
        });
}
