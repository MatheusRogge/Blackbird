//! Rendering dev tools: an overlay (F1) with two tabs, per-pass CPU and GPU times and memory
//! stats, and a "Render settings" window it opens (or its host, with
//! `RenderDebugFlags::show_render_settings`), with the render settings by category (quality,
//! lighting, shadows, reflections, global illumination, post-processing, debug). `gi_controls` is
//! shared with hosts that put the GI settings in their own UI. The overlay sits in the top-right of
//! the host's scene viewport (`ui::SCENE_VIEWPORT_ID`), read a frame late since this layer runs
//! first; the whole window without one.

use std::sync::{Arc, RwLock};

use engine_core::world::World;
use ui::UiLayer;

use crate::arena::texture_pool::AliasingReport;
use crate::debug_flags::{GBufferView, Look, QualityTier, RenderDebugFlags};
use crate::light::{MAX_AREA_LIGHTS, MAX_SHADOWED_LIGHTS, SHADOW_MASK_LAYERS};
use crate::profiler::FrameStats;

const LABEL_WIDTH: f32 = 64.0;
const HEADER_HEIGHT: f32 = 20.0;
const ROW_HEIGHT: f32 = 26.0;

const TOGGLE_KEY: egui::Key = egui::Key::F1;
/// Width of a pass's GPU time bar at the frame's slowest pass.
const BAR_WIDTH: f32 = 70.0;
#[derive(Copy, Clone, PartialEq, Eq)]
enum Tab {
    Timings,
    Memory,
}

/// A page of the Render settings window.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Category {
    Quality,
    Lighting,
    Shadows,
    Reflections,
    GlobalIllumination,
    PostProcessing,
    Color,
    Debug,
}

impl Category {
    const ALL: [Self; 8] = [
        Self::Quality,
        Self::Lighting,
        Self::Shadows,
        Self::Reflections,
        Self::GlobalIllumination,
        Self::PostProcessing,
        Self::Color,
        Self::Debug,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Quality => "Quality",
            Self::Lighting => "Lighting",
            Self::Shadows => "Shadows",
            Self::Reflections => "Reflections",
            Self::GlobalIllumination => "Global illumination",
            Self::PostProcessing => "Post-processing",
            Self::Color => "Color",
            Self::Debug => "Debug",
        }
    }

    fn show(self, ui: &mut egui::Ui, flags: &mut RenderDebugFlags) {
        match self {
            Self::Quality => quality_settings(ui, flags),
            Self::Lighting => lighting_settings(ui, flags),
            Self::Shadows => shadow_settings(ui, flags),
            Self::Reflections => reflection_settings(ui, flags),
            Self::GlobalIllumination => {
                gi_controls(ui, flags);
                ui.add(egui::Slider::new(&mut flags.skin_refit_triangles, 0..=100_000).step_by(1000.0).text("Skinned BVH triangles / frame"))
                    .on_hover_text("Triangles of animated characters re-posed per frame for GI and traced reflections. 0 keeps their first pose.");
                ui.add(egui::Slider::new(&mut flags.trace_simplification, 0..=200).step_by(25.0).suffix(" %").text("Ray tracing simplification"))
                    .on_hover_text("How much still meshes are simplified for GI and traced reflections, more with distance. Higher fits larger scenes; 0 traces them in full.");
            }
            Self::PostProcessing => post_processing_settings(ui, flags),
            Self::Color => color_settings(ui, flags),
            Self::Debug => debug_settings(ui, flags),
        }
    }
}

pub struct DebugLayer {
    stats: Arc<RwLock<FrameStats>>,
    debug_flags: Arc<RwLock<RenderDebugFlags>>,
    visible: bool,
    tab: Tab,
    category: Category,
}

impl DebugLayer {
    pub fn new(stats: Arc<RwLock<FrameStats>>, debug_flags: Arc<RwLock<RenderDebugFlags>>) -> Self {
        Self { stats, debug_flags, visible: false, tab: Tab::Timings, category: Category::Quality }
    }
}

impl UiLayer for DebugLayer {
    fn ui(&mut self, ctx: &egui::Context, _world: &World) {
        if !ctx.egui_wants_keyboard_input() && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, TOGGLE_KEY)) {
            self.visible.toggle();
        }
        let stats = self.stats.read().expect("frame_stats RwLock poisoned").clone();

        if self.visible {
            let viewport = ctx
                .data(|d| d.get_temp::<egui::Rect>(egui::Id::unique(ui::SCENE_VIEWPORT_ID)))
                .unwrap_or_else(|| ctx.content_rect());
            egui::Area::new(egui::Id::unique("frame_timings"))
                .order(egui::Order::Foreground)
                .pivot(egui::Align2::RIGHT_TOP)
                .fixed_pos(viewport.right_top() + egui::vec2(-10.0, 10.0))
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(egui::Color32::from_black_alpha(200))
                        .corner_radius(6.0)
                        .inner_margin(10.0)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.selectable_value(&mut self.tab, Tab::Timings, "Timings");
                                ui.selectable_value(&mut self.tab, Tab::Memory, "Memory");
                                ui.separator();
                                let mut flags = self.debug_flags.write().expect("debug_flags RwLock poisoned");
                                ui.toggle_value(&mut flags.show_render_settings, "Render settings…");
                            });
                            ui.separator();
                            ui.style_mut().override_text_style = Some(egui::TextStyle::Monospace);
                            // The minimum too: the area offers no more than its last size, so it couldn't grow.
                            let height = (viewport.bottom() - 20.0 - ui.cursor().top()).max(64.0);
                            egui::ScrollArea::vertical().max_height(height).min_scrolled_height(height).show(ui, |ui| match self.tab {
                                Tab::Timings => frame_timings(ui, &stats),
                                Tab::Memory => {
                                    memory(ui, &stats);
                                    let mut flags = self.debug_flags.write().expect("debug_flags RwLock poisoned");
                                    ui.checkbox(&mut flags.show_texture_aliasing, "Texture aliasing timeline");
                                }
                            });
                        });
                });
        }

        if self.debug_flags.read().expect("debug_flags RwLock poisoned").show_render_settings {
            let viewport = ctx
                .data(|d| d.get_temp::<egui::Rect>(egui::Id::unique(ui::SCENE_VIEWPORT_ID)))
                .unwrap_or_else(|| ctx.content_rect());
            let mut open = true;
            egui::Window::new("Render settings")
                .open(&mut open)
                .default_pos(viewport.left_top() + egui::vec2(10.0, 10.0))
                .default_width(340.0)
                .resizable(true)
                .show(ctx, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        for category in Category::ALL {
                            ui.selectable_value(&mut self.category, category, category.label());
                        }
                    });
                    ui.separator();
                    // Taller pages scroll within the window, which stays inside the viewport.
                    egui::ScrollArea::vertical().max_height((viewport.height() - 120.0).max(120.0)).show(ui, |ui| {
                        let mut flags = self.debug_flags.write().expect("debug_flags RwLock poisoned");
                        self.category.show(ui, &mut flags);
                    });
                });
            if !open {
                self.debug_flags.write().expect("debug_flags RwLock poisoned").show_render_settings = false;
            }
        }

        let mut open = self.debug_flags.read().expect("debug_flags RwLock poisoned").show_texture_aliasing;
        if open {
            egui::Window::new("Texture aliasing")
                .open(&mut open)
                .resizable(false)
                .show(ctx, |ui| aliasing_timeline(ui, &stats.memory.screen_textures));
            if !open {
                self.debug_flags.write().expect("debug_flags RwLock poisoned").show_texture_aliasing = false;
            }
        }
    }
}

/// Frame rate and time (between frames), CPU recording time, GPU total, and each pass's CPU (60-frame average) and GPU
/// time (a few frames old) with a bar scaled to the slowest pass.
fn frame_timings(ui: &mut egui::Ui, stats: &FrameStats) {
    let gpu_times: Vec<f32> = stats.passes.iter().filter_map(|p| p.gpu_ms).collect();
    let gpu = (!gpu_times.is_empty()).then(|| gpu_times.iter().sum::<f32>());
    ui.label(egui::RichText::new(format!("{:5.1} fps   {:6.2} ms frame", stats.fps, stats.frame_ms)).strong());
    ui.label(format!("1% low {:6.2} ms   0.1% low {:6.2} ms", stats.low_1_ms, stats.low_01_ms))
        .on_hover_text("Average frame time of the slowest 1 % / 0.1 % of the last 3000 frames");
    ui.horizontal(|ui| {
        ui.label(format!("cpu {:6.2} ms", stats.cpu_ms));
        match gpu {
            Some(gpu) => {
                ui.label(format!("gpu {gpu:6.2} ms"));
                // The GPU work alone fills (most of) the frame: the frame rate is the GPU's.
                if gpu > 0.85 * stats.frame_ms {
                    ui.label(egui::RichText::new("GPU-bound").color(ui.visuals().warn_fg_color));
                }
            }
            None => {
                ui.label("gpu    n/a");
            }
        }
    });
    if !stats.hitches.is_empty() {
        egui::CollapsingHeader::new(format!("{} hitches", stats.hitches.len())).id_salt("hitches").show(ui, |ui| {
            for hitch in stats.hitches.iter().rev() {
                ui.label(format!("frame {:7}  {:7.1} ms  (avg {:5.1})", hitch.frame, hitch.ms, hitch.avg_ms));
            }
        });
    }
    if stats.passes.is_empty() {
        return;
    }
    ui.separator();
    let slowest = gpu_times.iter().copied().fold(0.0f32, f32::max).max(1e-3);
    let warn = ui.visuals().warn_fg_color;
    egui::Grid::new("pass_timings").num_columns(4).spacing([10.0, 2.0]).show(ui, |ui| {
        ui.label(egui::RichText::new("pass").weak());
        ui.label(egui::RichText::new("   cpu").weak());
        ui.label(egui::RichText::new("   gpu").weak());
        ui.label("");
        ui.end_row();
        for pass in &stats.passes {
            ui.label(pass.name);
            ui.label(format!("{:6.2}", pass.avg_ms));
            match pass.gpu_ms {
                Some(gpu) => {
                    ui.label(format!("{gpu:6.2}"));
                    let (rect, _) = ui.allocate_exact_size(egui::vec2(BAR_WIDTH, 8.0), egui::Sense::hover());
                    let width = BAR_WIDTH * (gpu / slowest).min(1.0);
                    let color = if gpu >= 0.5 * slowest { warn } else { ui.visuals().widgets.inactive.fg_stroke.color };
                    ui.painter().rect_filled(
                        egui::Rect::from_min_size(rect.left_center() - egui::vec2(0.0, 3.0), egui::vec2(width, 6.0)),
                        2.0,
                        color,
                    );
                }
                None => {
                    ui.label("     -");
                    ui.label("");
                }
            }
            ui.end_row();
            scope_rows(ui, &pass.scopes);
        }
    });
    for (thread, scopes) in [("render thread", &stats.render_scopes), ("game thread", &stats.game_scopes)] {
        if scopes.is_empty() {
            continue;
        }
        ui.separator();
        ui.label(egui::RichText::new(thread).weak());
        egui::Grid::new(thread).num_columns(2).spacing([10.0, 2.0]).show(ui, |ui| scope_rows(ui, scopes));
    }
}

/// `engine_core::profiling` scopes as indented grid rows: name, 60-frame average CPU time.
fn scope_rows(ui: &mut egui::Ui, scopes: &[crate::profiler::ScopeStats]) {
    for scope in scopes {
        ui.label(egui::RichText::new(format!("  · {}", scope.name)).weak());
        ui.label(egui::RichText::new(format!("{:6.2}", scope.avg_ms)).weak());
        ui.end_row();
    }
}

fn memory(ui: &mut egui::Ui, stats: &FrameStats) {
    let mem = &stats.memory;
    let mib = |bytes: u64| bytes as f64 / (1024.0 * 1024.0);
    egui::Grid::new("arenas").striped(true).show(ui, |ui| {
        ui.label("upload arena");
        ui.label(format!("{:.2} MiB in {} page(s)", mib(mem.upload_bytes), mem.upload_pages));
        ui.end_row();
        ui.label("geometry");
        ui.label(format!(
            "{}/{} verts  {}/{} indices  (gen {})",
            mem.geometry_vertices.0, mem.geometry_vertices.1, mem.geometry_indices.0, mem.geometry_indices.1, mem.geometry_generation
        ));
        ui.end_row();
        ui.label("frame arena");
        ui.label(format!(
            "{:.1}/{:.1} KiB  (gen {})",
            mem.frame_bytes.0 as f64 / 1024.0,
            mem.frame_bytes.1 as f64 / 1024.0,
            mem.frame_generation
        ));
        ui.end_row();
        ui.label("screen textures");
        ui.label(format!("{} logical ➡ {} physical", mem.screen_textures.logical(), mem.screen_textures.physical()));
        ui.end_row();
    });
}

/// The preset and the render scale.
fn quality_settings(ui: &mut egui::Ui, flags: &mut RenderDebugFlags) {
    egui::ComboBox::from_label("Preset").selected_text(flags.quality.label()).show_ui(ui, |ui| {
        for tier in QualityTier::ALL {
            if ui.selectable_label(flags.quality == tier, tier.label()).clicked() {
                flags.set_quality(tier);
            }
        }
    })
    .response
    .on_hover_text("Applies the tier's settings across the categories; each can still be changed after.");
    ui.add(egui::Slider::new(&mut flags.render_scale, 50..=100).suffix(" %").text("Render scale"))
        .on_hover_text("Renders at this share of the output resolution; TAA rebuilds the rest (TAAU).");
    ui.add(egui::Slider::new(&mut flags.water_detail, 0..=3).text("Water detail"))
        .on_hover_text("How fine the sea's waves are, and how finely its surface follows them.");
    ui.checkbox(&mut flags.half_water_reflections, "Half-resolution water reflections")
        .on_hover_text("Traces what the sea mirrors of the scene at half resolution: cheaper and slightly softer.");
}

fn lighting_settings(ui: &mut egui::Ui, flags: &mut RenderDebugFlags) {
    ui.checkbox(&mut flags.albedo, "Albedo");
    ui.checkbox(&mut flags.direct, "Direct lights");
    ui.checkbox(&mut flags.indirect, "Indirect (GI)");
    ui.checkbox(&mut flags.specular, "Specular");
    ui.checkbox(&mut flags.ambient_occlusion, "Ambient occlusion");
    ui.checkbox(&mut flags.emissive_lights, "Emissive lights");
    ui.add_enabled(flags.emissive_lights, egui::Slider::new(&mut flags.max_emissive_lights, 0..=MAX_AREA_LIGHTS).text("Max emissive lights"))
        .on_hover_text("Flat emissive meshes (signs, screens) that light the scene as area lights, brightest first.");
    ui.checkbox(&mut flags.particles, "Particles");
    ui.checkbox(&mut flags.subsurface, "Subsurface scattering").on_hover_text("Light spreading under skin and wax (materials with blackbird_subsurface).");
    ui.checkbox(&mut flags.relief, "Parallax relief").on_hover_text("Depth in surfaces with a height map (materials with blackbird_displacement).");
    ui.checkbox(&mut flags.fog, "Fog").on_hover_text("The scene's height fog (blackbird_weather), with haze around bright lights.");
}

fn shadow_settings(ui: &mut egui::Ui, flags: &mut RenderDebugFlags) {
    ui.checkbox(&mut flags.shadows, "Shadows");
    ui.add_enabled_ui(flags.shadows, |ui| {
        ui.checkbox(&mut flags.contact_shadows, "Contact shadows");
        ui.checkbox(&mut flags.shadow_mask, "Half-resolution shadows");
        ui.add(egui::Slider::new(&mut flags.max_shadowed_lights, 0..=MAX_SHADOWED_LIGHTS).text("Shadowed lights"))
            .on_hover_text("Local lights that cast shadows, most important first.");
        ui.add(egui::Slider::new(&mut flags.shadow_mask_lights, 0..=SHADOW_MASK_LAYERS).text("Soft-shadow lights"))
            .on_hover_text("Shadowed lights with soft (PCSS) and contact shadows; the rest get cheaper filtering.");
        ui.add(egui::Slider::new(&mut flags.shadow_page_budget, 0..=64).text("Shadow pages / frame"))
            .on_hover_text("Local shadow map pages rendered per frame. Fewer leave detail missing longer after things move.");
    });
}

fn reflection_settings(ui: &mut egui::Ui, flags: &mut RenderDebugFlags) {
    ui.checkbox(&mut flags.reflections, "Reflections");
    ui.add_enabled_ui(flags.reflections, |ui| {
        ui.indent("reflections_indent", |ui| {
            ui.checkbox(&mut flags.ssr, "Screen-space");
            ui.checkbox(&mut flags.traced_reflections, "Ray-traced");
            ui.checkbox(&mut flags.reflection_probe, "Reflection probe");
        });
    });
}

/// Anti-aliasing and bloom; the bloom intensity is saved with the project.
fn post_processing_settings(ui: &mut egui::Ui, flags: &mut RenderDebugFlags) {
    ui.checkbox(&mut flags.taa, "Temporal AA");
    ui.checkbox(&mut flags.bloom, "Bloom");
    ui.add_enabled(flags.bloom, egui::Slider::new(&mut flags.bloom_intensity, 0.0..=0.3).text("Bloom intensity"))
        .on_hover_text("Share of the light scattered into the glow around bright things.");
    ui.checkbox(&mut flags.motion_blur, "Motion blur");
    ui.add_enabled_ui(flags.motion_blur, |ui| {
        ui.checkbox(&mut flags.camera_motion_blur, "Camera motion blur").on_hover_text("Blur from the camera's own movement too, not only moving objects.");
        ui.add(egui::Slider::new(&mut flags.shutter_angle, 0.0..=360.0).suffix("°").text("Shutter angle"))
            .on_hover_text("Share of each frame the shutter is open (180° is film's). Physical cameras use their shutter speed.");
    });
}

/// An R G B row of drag values.
fn rgb_row(ui: &mut egui::Ui, label: &str, hint: &str, value: &mut [f32; 3], range: std::ops::RangeInclusive<f32>) {
    ui.label(label).on_hover_text(hint);
    ui.horizontal(|ui| {
        for (channel, v) in ["R", "G", "B"].iter().zip(value.iter_mut()) {
            ui.add(egui::DragValue::new(v).speed(0.005).range(range.clone()).fixed_decimals(2).prefix(format!("{channel} ")));
        }
    });
    ui.end_row();
}

/// The grading baked into the tone-mapping LUT (`present`): white balance before AgX, the look after
/// it. Saved with the project.
fn color_settings(ui: &mut egui::Ui, flags: &mut RenderDebugFlags) {
    ui.add(egui::Slider::new(&mut flags.white_balance, 2000.0..=12000.0).suffix(" K").text("White balance"))
        .on_hover_text("Colour temperature rendered as white: lower cools the image (for warm light). 6500 K is neutral.");
    ui.add(egui::Slider::new(&mut flags.tint, -1.0..=1.0).text("Tint")).on_hover_text("Green (−) to magenta (+).");
    ui.add_space(6.0);
    let current = flags.look().map_or("Custom", Look::label);
    egui::ComboBox::from_label("Look").selected_text(current).show_ui(ui, |ui| {
        for look in Look::ALL {
            if ui.selectable_label(flags.look() == Some(look), look.label()).clicked() {
                flags.set_look(look);
            }
        }
    })
    .response
    .on_hover_text("Sets the controls below; Base is AgX as is, Punchy adds contrast and saturation, Golden warms it.");
    ui.add(egui::Slider::new(&mut flags.saturation, 0.0..=2.0).text("Saturation"));
    ui.add(egui::Slider::new(&mut flags.contrast, 0.5..=2.0).text("Contrast"));
    egui::Grid::new("color_balance").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
        rgb_row(ui, "Lift", "Added to each channel: raises (or crushes) the shadows.", &mut flags.lift, -0.2..=0.2);
        rgb_row(ui, "Gamma", "A power on each channel: mid-tones (above 1 darkens them).", &mut flags.gamma, 0.2..=3.0);
        rgb_row(ui, "Gain", "Each channel's scale: mostly the highlights.", &mut flags.gain, 0.0..=2.0);
    });
    if ui.button("Reset color").clicked() {
        flags.white_balance = 6500.0;
        flags.tint = 0.0;
        flags.set_look(Look::Base);
    }
}

fn debug_settings(ui: &mut egui::Ui, flags: &mut RenderDebugFlags) {
    egui::ComboBox::from_label("G-buffer view").selected_text(flags.view.label()).show_ui(ui, |ui| {
        for view in GBufferView::ALL {
            ui.selectable_value(&mut flags.view, view, view.label());
        }
    });
    ui.checkbox(&mut flags.show_bvh, "BVH AABBs");
    if flags.show_bvh {
        ui.indent("bvh_indent", |ui| {
            ui.checkbox(&mut flags.bvh_leaves_only, "Leaves only");
        });
    }
    ui.checkbox(&mut flags.show_probes, "GI probes");
}

/// DDGI probe settings.
pub fn gi_controls(ui: &mut egui::Ui, flags: &mut RenderDebugFlags) {
    egui::Grid::new("gi_controls").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
        ui.label("Indirect intensity").on_hover_text("Multiplier on indirect diffuse light. 1 is physically based.");
        ui.add(egui::Slider::new(&mut flags.ddgi_indirect_intensity, 0.0..=4.0));
        ui.end_row();
        ui.label("Bounce").on_hover_text("How much of the probes' own light their rays' hits reflect again. 0 = a single bounce; 1 = every bounce (physically based), so light reaches areas no light sees directly.");
        ui.add(egui::Slider::new(&mut flags.ddgi_bounce, 0.0..=1.0));
        ui.end_row();
        ui.label("Hysteresis").on_hover_text("Share of the previous probe value kept per update: higher is smoother but reacts more slowly to changes.");
        ui.add(egui::Slider::new(&mut flags.ddgi_hysteresis, 0.0..=0.995));
        ui.end_row();
        ui.label("Update interval").on_hover_text("Frames between probe updates. Each update adds a bounce and blends in new rays, so fewer frames converge faster but run the probe passes (~5 ms on a GTX 970) on more frames. Shimmer stays the same; for less, raise the hysteresis.");
        ui.add(egui::Slider::new(&mut flags.ddgi_update_interval, 1..=8).suffix(" frames"));
        ui.end_row();
        ui.label("Rays per probe").on_hover_text("Rays each probe traces per update. Fewer cost less but make indirect light noisier.");
        ui.add(egui::Slider::new(&mut flags.ddgi_rays_per_probe, 32..=128));
        ui.end_row();
        ui.label("Normal bias").on_hover_text("How far shading points move along their normal before sampling the probes, against leaks through walls.");
        ui.add(egui::Slider::new(&mut flags.ddgi_normal_bias, 0.0..=1.0).suffix(" m"));
        ui.end_row();
        ui.label("View bias").on_hover_text("How far shading points move toward the camera before sampling the probes.");
        ui.add(egui::Slider::new(&mut flags.ddgi_view_bias, 0.0..=1.0).suffix(" m"));
        ui.end_row();
        ui.label("Probe spacing").on_hover_text("Distance between probes. The grid has 12 × 6 × 12 probes, so it covers 11 × 5 × 11 spacings.");
        ui.add(egui::Slider::new(&mut flags.ddgi_probe_spacing, 0.5..=20.0).suffix(" m").logarithmic(true));
        ui.end_row();
        ui.label("Grid anchor").on_hover_text("A world point the probes are aligned to.");
        ui.horizontal(|ui| {
            for (axis, value) in ["x", "y", "z"].iter().zip(flags.ddgi_grid_anchor.iter_mut()) {
                ui.add(egui::DragValue::new(value).speed(0.05).prefix(format!("{axis} ")));
            }
        });
        ui.end_row();
    });
}

/// Passes run left to right, each row is one physical texture, and each bar is
/// a logical texture spanning the passes it is live for.
fn aliasing_timeline(ui: &mut egui::Ui, report: &AliasingReport) {
    let mib = |bytes: u64| bytes as f64 / (1024.0 * 1024.0);
    let logical = report.logical_bytes();
    let physical = report.physical_bytes();
    ui.label(format!(
        "{} logical ➡ {} physical    {:.1} MiB ➡ {:.1} MiB (saved {:.1} MiB)",
        report.logical(),
        report.physical(),
        mib(logical),
        mib(physical),
        mib(logical.saturating_sub(physical))
    ));
    if report.unaliased > 0 {
        ui.label(format!("{} screen texture(s) not aliased (read before written or unused)", report.unaliased));
    }
    ui.separator();

    if report.passes.is_empty() {
        ui.label("No passes compiled yet");
        return;
    }

    let font = egui::FontId::proportional(11.0);
    let longest = report.passes.iter().map(|p| p.len()).max().unwrap_or(0);
    let col_width = (longest as f32 * 6.5).max(56.0);
    let size = egui::vec2(
        LABEL_WIDTH + col_width * report.passes.len() as f32,
        HEADER_HEIGHT + ROW_HEIGHT * report.slots as f32,
    );

    egui::ScrollArea::horizontal().show(ui, |ui| {
        let (response, painter) = ui.allocate_painter(size, egui::Sense::hover());
        let origin = response.rect.min;
        let visuals = ui.visuals();
        let text_color = visuals.text_color();
        let grid_color = visuals.widgets.noninteractive.bg_stroke.color;

        for (i, pass) in report.passes.iter().enumerate() {
            let x = origin.x + LABEL_WIDTH + col_width * i as f32;
            painter.line_segment(
                [egui::pos2(x, origin.y), egui::pos2(x, origin.y + size.y)],
                egui::Stroke::new(1.0, grid_color),
            );
            painter.text(
                egui::pos2(x + col_width * 0.5, origin.y + HEADER_HEIGHT * 0.5),
                egui::Align2::CENTER_CENTER,
                pass,
                font.clone(),
                text_color,
            );
        }

        for slot in 0..report.slots {
            painter.text(
                egui::pos2(origin.x + 4.0, origin.y + HEADER_HEIGHT + ROW_HEIGHT * (slot as f32 + 0.5)),
                egui::Align2::LEFT_CENTER,
                format!("phys {slot}"),
                font.clone(),
                text_color,
            );
        }

        let mut hovered = None;
        for texture in &report.textures {
            let bar = egui::Rect::from_min_max(
                egui::pos2(
                    origin.x + LABEL_WIDTH + col_width * texture.first as f32,
                    origin.y + HEADER_HEIGHT + ROW_HEIGHT * texture.slot as f32,
                ),
                egui::pos2(
                    origin.x + LABEL_WIDTH + col_width * (texture.last + 1) as f32,
                    origin.y + HEADER_HEIGHT + ROW_HEIGHT * (texture.slot + 1) as f32,
                ),
            )
            .shrink(3.0);

            let hue = (texture.id as f32 * 0.618_034).fract();
            painter.rect_filled(bar, 4.0, egui::ecolor::Hsva::new(hue, 0.45, 0.65, 1.0));
            painter.with_clip_rect(bar).text(
                bar.left_center() + egui::vec2(6.0, 0.0),
                egui::Align2::LEFT_CENTER,
                format!("{} #{} {:?}", texture.writer, texture.id, texture.format),
                font.clone(),
                egui::Color32::BLACK,
            );

            if response.hover_pos().is_some_and(|p| bar.contains(p)) {
                hovered = Some(texture);
                painter.rect_stroke(bar, 4.0, egui::Stroke::new(2.0, text_color), egui::StrokeKind::Outside);
            }
        }

        if let Some(texture) = hovered {
            response.on_hover_ui_at_pointer(|ui| {
                ui.label(format!("resource #{} written by {}", texture.id, texture.writer));
                ui.label(format!("{:?}, {:.2} MiB", texture.format, mib(texture.bytes)));
                ui.label(format!(
                    "live: {} ➡ {}",
                    report.passes[texture.first], report.passes[texture.last]
                ));
                ui.label(format!("physical texture {}", texture.slot));
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiler::PassStats;

    #[test]
    fn overlay_grows_with_its_passes_but_stays_on_screen() {
        let stats = Arc::new(RwLock::new(FrameStats::default()));
        let mut layer = DebugLayer::new(Arc::clone(&stats), Arc::default());
        layer.visible = true;
        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 720.0));
        let mut height = |passes| {
            stats.write().unwrap().passes = vec![PassStats { name: "pass", last_ms: 1.0, avg_ms: 1.0, gpu_ms: Some(1.0), draws: None, scopes: Vec::new() }; passes];
            for _ in 0..4 {
                let input = egui::RawInput { screen_rect: Some(screen), ..Default::default() };
                ctx.run_ui(input, |ui| layer.ui(ui.ctx(), &World::default())).textures_delta.clear();
            }
            let rect = ctx.memory(|m| m.area_rect(egui::Id::unique("frame_timings"))).unwrap();
            assert!(screen.contains_rect(rect), "{rect:?}");
            rect.height()
        };
        let few = height(3);
        assert!(height(10) > few + 50.0);
        assert!(height(200) > 650.0);
        assert!((height(3) - few).abs() < 1.0);
    }
}
