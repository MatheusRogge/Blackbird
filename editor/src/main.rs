mod animation;
mod asset_browser;
mod camera;
mod export;
mod history;
mod import;
mod lights;
mod math;
mod plugin;
mod recent;
mod state;
mod ui;

use std::sync::{Arc, RwLock};

use engine::logging::LogConfig;
use engine::rendering::debug_flags::RenderDebugFlags;
use engine::pbr::RenderGraphPBRBuilder;
use engine::windowed::WindowedApplication;

use plugin::EditorPlugin;
use state::EditorState;
use ui::EditorUiLayer;

fn main() -> anyhow::Result<()> {
    engine::logging::init(LogConfig::default())?;

    let shared_state = EditorState::new();
    let close_guard = shared_state.lock().expect("editor state mutex poisoned").close_guard.clone();

    let debug_flags = Arc::new(RwLock::new(RenderDebugFlags {
        show_grid: true,
        ..RenderDebugFlags::default()
    }));

    let render_graph = RenderGraphPBRBuilder::new().with_debug_flags(debug_flags.clone());

    WindowedApplication::new(render_graph)
        .with_title("Blackbird Editor")
        .with_close_guard(close_guard)
        .add_plugin(EditorPlugin::new(shared_state.clone()))
        .add_ui_layer(EditorUiLayer::new(shared_state, debug_flags))
        .run()?;

    Ok(())
}
