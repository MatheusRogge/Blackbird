use std::mem;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::Instant;

use engine_core::input::{InputEvent, Key, Modifiers, MouseButton};
use rendering::renderer::{RenderGraphBuilder, Renderer};
use winit::{
    application::ApplicationHandler,
    error::EventLoopError,
    event::{ElementState, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::NamedKey,
    platform::scancode::PhysicalKeyExtScancode,
    window::{Window, WindowAttributes, WindowId},
};

use crate::application::{ApplicationError, HeadlessApplication};
use crate::plugin::Plugin;

#[cfg(feature = "ui")]
use ui::{EguiRenderer, UiLayer};

#[cfg(feature = "ui")]
struct EguiOverlay(EguiRenderer);

#[cfg(feature = "ui")]
impl rendering::renderer::OverlayPass for EguiOverlay {
    fn execute(
        &mut self,
        device: &rendering::wgpu::Device,
        queue: &rendering::wgpu::Queue,
        encoder: &mut rendering::wgpu::CommandEncoder,
        view: &rendering::wgpu::TextureView,
        size: (u32, u32),
        world: &engine_core::world::World,
    ) {
        self.0.execute(device, queue, encoder, view, size, world);
    }

    fn scene_viewport(&self) -> Option<[u32; 4]> {
        self.0.scene_viewport()
    }
}

/// Cursors egui's widgets don't use come out as the arrow.
#[cfg(feature = "ui")]
fn to_winit_cursor(icon: ui::egui::CursorIcon) -> winit::window::CursorIcon {
    use ui::egui::CursorIcon as E;
    use winit::window::CursorIcon as W;
    match icon {
        E::PointingHand => W::Pointer,
        E::Text => W::Text,
        E::Grab => W::Grab,
        E::Grabbing => W::Grabbing,
        E::NotAllowed => W::NotAllowed,
        E::ResizeHorizontal | E::ResizeEast | E::ResizeWest | E::ResizeColumn => W::EwResize,
        E::ResizeVertical | E::ResizeNorth | E::ResizeSouth | E::ResizeRow => W::NsResize,
        E::ResizeNwSe | E::ResizeNorthWest | E::ResizeSouthEast => W::NwseResize,
        E::ResizeNeSw | E::ResizeNorthEast | E::ResizeSouthWest => W::NeswResize,
        _ => W::Default,
    }
}

/// Lets an application intercept the window's close button, e.g. to ask about unsaved work.
/// Cheap to clone; every clone shares the same state, so it can live in the app's own state and
/// be used from any thread.
#[derive(Clone, Default)]
pub struct CloseGuard(Arc<CloseGuardState>);

#[derive(Default)]
struct CloseGuardState {
    veto: AtomicBool,
    requested: AtomicBool,
    exit: AtomicBool,
}

impl CloseGuard {
    /// While vetoed, the close button only records a request (`take_close_request`) instead of
    /// exiting.
    pub fn set_veto(&self, veto: bool) {
        self.0.veto.store(veto, Ordering::Relaxed);
    }

    /// Whether the close button was pressed while vetoed since the last call.
    pub fn take_close_request(&self) -> bool {
        self.0.requested.swap(false, Ordering::Relaxed)
    }

    /// Closes the application, regardless of the veto.
    pub fn exit(&self) {
        self.0.exit.store(true, Ordering::Relaxed);
    }
}

enum GameMsg {
    Tick { inputs: Vec<InputEvent> },
    Shutdown,
}

pub struct WindowedApplication<B: RenderGraphBuilder> {
    inner: Option<HeadlessApplication>,
    graph_builder: Option<B>,

    pending_inputs: Vec<InputEvent>,
    current_modifiers: Modifiers,
    game_tx: Option<mpsc::SyncSender<GameMsg>>,
    /// The latest window size the render thread hasn't applied yet.
    pending_resize: Arc<Mutex<Option<(u32, u32)>>>,
    window: Option<Arc<Window>>,
    window_title: Option<String>,
    close_guard: CloseGuard,
    game_thread: Option<thread::JoinHandle<()>>,
    render_thread: Option<thread::JoinHandle<()>>,

    #[cfg(feature = "ui")]
    pending_ui_layers: Vec<Box<dyn UiLayer>>,
}

impl<B: RenderGraphBuilder> WindowedApplication<B> {
    pub fn new(render_graph: B) -> Self {
        Self {
            inner: Some(HeadlessApplication::new()),
            graph_builder: Some(render_graph),
            pending_inputs: Vec::new(),
            current_modifiers: Modifiers::default(),
            game_tx: None,
            pending_resize: Arc::default(),
            window: None,
            window_title: None,
            close_guard: CloseGuard::default(),
            game_thread: None,
            render_thread: None,
            #[cfg(feature = "ui")]
            pending_ui_layers: Vec::new(),
        }
    }

    pub fn add_plugin(mut self, plugin: impl Plugin) -> Self {
        self.inner = self.inner.map(|inner| inner.add_plugin(plugin));
        self
    }

    /// Routes the close button through `guard` (see `CloseGuard`).
    pub fn with_close_guard(mut self, guard: CloseGuard) -> Self {
        self.close_guard = guard;
        self
    }

    fn shutdown(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(tx) = self.game_tx.take() {
            let _ = tx.send(GameMsg::Shutdown);
        }
        event_loop.exit();
    }

    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.window_title = Some(title.into());
        self
    }

    #[cfg(feature = "ui")]
    pub fn add_ui_layer(mut self, layer: impl UiLayer) -> Self {
        self.pending_ui_layers.push(Box::new(layer));
        self
    }

    pub fn run(mut self) -> Result<(), ApplicationError> {
        let event_loop =
            EventLoop::builder()
                .build()
                .map_err(|e: EventLoopError| ApplicationError {
                    message: e.to_string(),
                    source: Some(Box::new(e)),
                })?;

        // Frames are driven by the render thread's request_redraw; Poll spun a core at 100%.
        event_loop.set_control_flow(ControlFlow::Wait);

        event_loop
            .run_app(&mut self)
            .map_err(|e| ApplicationError {
                message: e.to_string(),
                source: Some(Box::new(e)),
            })?;

        // Let the game thread finish its tick and drop the plugins, so they can save on exit.
        if let Some(game_thread) = self.game_thread.take() {
            let _ = game_thread.join();
        }
        Ok(())
    }
}

fn translate_named_key(named: NamedKey, scancode: u32) -> Key {
    match named {
        NamedKey::ArrowUp => Key::ArrowUp,
        NamedKey::ArrowDown => Key::ArrowDown,
        NamedKey::ArrowLeft => Key::ArrowLeft,
        NamedKey::ArrowRight => Key::ArrowRight,
        NamedKey::Enter => Key::Enter,
        NamedKey::Escape => Key::Escape,
        NamedKey::Tab => Key::Tab,
        NamedKey::Space => Key::Space,
        NamedKey::Backspace => Key::Backspace,
        NamedKey::Delete => Key::Delete,
        NamedKey::Insert => Key::Insert,
        NamedKey::Home => Key::Home,
        NamedKey::End => Key::End,
        NamedKey::PageUp => Key::PageUp,
        NamedKey::PageDown => Key::PageDown,
        NamedKey::F1 => Key::F1,
        NamedKey::F2 => Key::F2,
        NamedKey::F3 => Key::F3,
        NamedKey::F4 => Key::F4,
        NamedKey::F5 => Key::F5,
        NamedKey::F6 => Key::F6,
        NamedKey::F7 => Key::F7,
        NamedKey::F8 => Key::F8,
        NamedKey::F9 => Key::F9,
        NamedKey::F10 => Key::F10,
        NamedKey::F11 => Key::F11,
        NamedKey::F12 => Key::F12,
        _ => Key::Scancode(scancode),
    }
}

impl<B: RenderGraphBuilder> ApplicationHandler for WindowedApplication<B> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.game_tx.is_some() {
            return;
        }

        let mut attributes = WindowAttributes::default();
        if let Some(title) = self.window_title.take() {
            attributes = attributes.with_title(title);
        }
        let window = Arc::new(event_loop.create_window(attributes).unwrap());

        let builder = self.graph_builder.take().unwrap();
        let renderer = pollster::block_on(Renderer::new(window.clone(), builder)).unwrap();

        let HeadlessApplication { mut engine, mut plugins } = self.inner.take().expect("resumed only once");
        let world_arc = engine.world_arc();
        let frame_stats_arc = engine.frame_stats_arc();
        self.pending_inputs.push(InputEvent::ScaleFactorChanged(window.scale_factor() as f32));

        #[cfg(feature = "ui")]
        let mut egui_overlay: Option<EguiOverlay> = {
            let mut layers = mem::take(&mut self.pending_ui_layers);

            #[cfg(feature = "debug")]
            layers.insert(0, Box::new(rendering::DebugLayer::new(
                Arc::clone(&frame_stats_arc),
                renderer.debug_flags_arc(),
            )));

            if layers.is_empty() {
                None
            } else {
                let (wants_ptr, wants_kbd) = engine.ui_flag_arcs();
                Some(EguiOverlay(EguiRenderer::new(
                    renderer.device(),
                    renderer.surface_format().remove_srgb_suffix(),
                    layers,
                    wants_ptr,
                    wants_kbd,
                )))
            }
        };

        let (game_tx, game_rx) = mpsc::sync_channel::<GameMsg>(1);
        // Render channel carries the frame's input events so the render thread
        // can forward them to UI systems (e.g. egui) without a separate channel.
        // The game thread sends on this after finishing its tick, preserving the
        // original game→render ordering guarantee.
        // It also carries the tick's profiling scopes, for the frame stats.
        let (render_tx, render_rx) = mpsc::sync_channel::<(Vec<InputEvent>, Vec<(&'static str, f32)>)>(1);
        let pending_resize = Arc::clone(&self.pending_resize);

        let window_clone = Arc::clone(&window);
        let render_thread = thread::Builder::new()
            .name("render".into())
            .spawn(move || {
                let mut renderer = renderer;
                #[cfg(feature = "ui")]
                let mut cursor = ui::egui::CursorIcon::Default;

                loop {
                    if let Some((w, h)) = pending_resize.lock().expect("pending_resize poisoned").take() {
                        renderer.resize(w, h);
                    }

                    match render_rx.recv() {
                        Ok((events, game_scopes)) => {
                            renderer.record_game_scopes(game_scopes);
                            #[cfg(feature = "ui")]
                            if let Some(overlay) = &mut egui_overlay {
                                overlay.0.on_events(&events);
                            }
                            #[cfg(not(feature = "ui"))]
                            drop(events);

                            let lock = engine_core::profiling::scope("world_lock");
                            let world = world_arc.read().expect("world RwLock poisoned");
                            drop(lock);

                            #[cfg(feature = "ui")]
                            let overlay = egui_overlay
                                .as_mut()
                                .map(|e| e as &mut dyn rendering::renderer::OverlayPass);
                            #[cfg(not(feature = "ui"))]
                            let overlay: Option<&mut dyn rendering::renderer::OverlayPass> = None;

                            renderer.render(&world, overlay);

                            #[cfg(feature = "ui")]
                            if let Some(icon) = egui_overlay.as_ref().map(|e| e.0.cursor_icon())
                                && icon != cursor
                            {
                                cursor = icon;
                                window_clone.set_cursor(to_winit_cursor(icon));
                            }

                            if let Ok(mut s) = frame_stats_arc.write() {
                                *s = renderer.frame_stats().clone();
                            }
                            window_clone.request_redraw();
                        }
                        Err(_) => break,
                    }
                }
            })
            .unwrap();

        let game_thread = thread::Builder::new()
            .name("game".into())
            .spawn(move || {
                let mut last_tick = Instant::now();

                while let Ok(GameMsg::Tick { inputs }) = game_rx.recv() {
                    let delta = last_tick.elapsed().as_secs_f32();
                    last_tick = Instant::now();

                    let render_events = inputs.clone();
                    // Drops events no plugin handled last tick.
                    engine.input().clear();
                    for event in inputs {
                        engine.input().push(event);
                    }

                    {
                        let lock = engine_core::profiling::scope("world_lock");
                        let mut world = engine.world();
                        drop(lock);
                        let _s = engine_core::profiling::scope("world_tick");
                        world.tick_all(delta);
                    }

                    for plugin in &mut plugins {
                        let _s = engine_core::profiling::scope(plugin.name());
                        plugin.tick(&mut engine, delta);
                    }

                    let _ = render_tx.send((render_events, engine_core::profiling::take_scopes()));
                }
            })
            .unwrap();

        window.request_redraw();

        self.game_tx = Some(game_tx);
        self.window = Some(window);
        self.game_thread = Some(game_thread);
        self.render_thread = Some(render_thread);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            // Keys already held as the window gains focus. After Alt+Tab, that Tab came without its Alt
            // and moved egui's focus onto a widget, which then took the camera's keys.
            WindowEvent::KeyboardInput { event, is_synthetic: true, .. } if event.state == ElementState::Pressed => {}
            WindowEvent::KeyboardInput { event, .. } => {
                let scancode = event.physical_key.to_scancode().unwrap_or(0);
                let key = match &event.logical_key {
                    winit::keyboard::Key::Named(named) => {
                        translate_named_key(*named, scancode)
                    }
                    _ => Key::Scancode(scancode),
                };
                let modifiers = self.current_modifiers;
                let input_event = match event.state {
                    ElementState::Pressed => InputEvent::KeyPressed { key, modifiers },
                    ElementState::Released => InputEvent::KeyReleased { key, modifiers },
                };
                self.pending_inputs.push(input_event);
                if event.state == ElementState::Pressed
                    && let Some(text) = event.text
                {
                    let s = text.to_string();
                    if !s.is_empty() && !s.chars().all(|c| c.is_control()) {
                        self.pending_inputs.push(InputEvent::TextInput { text: s });
                    }
                }
            }
            WindowEvent::ModifiersChanged(state) => {
                let m = state.state();
                self.current_modifiers = Modifiers {
                    shift: m.shift_key(),
                    ctrl: m.control_key(),
                    alt: m.alt_key(),
                    super_: m.super_key(),
                };
                self.pending_inputs
                    .push(InputEvent::ModifiersChanged(self.current_modifiers));
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let btn = match button {
                    winit::event::MouseButton::Left => MouseButton::Left,
                    winit::event::MouseButton::Right => MouseButton::Right,
                    winit::event::MouseButton::Middle => MouseButton::Middle,
                    _ => MouseButton::Other,
                };
                let modifiers = self.current_modifiers;
                let input_event = match state {
                    ElementState::Pressed => {
                        InputEvent::MouseButtonPressed { button: btn, modifiers }
                    }
                    ElementState::Released => {
                        InputEvent::MouseButtonReleased { button: btn, modifiers }
                    }
                };
                self.pending_inputs.push(input_event);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let (x, y) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => (x, y),
                    MouseScrollDelta::PixelDelta(pos) => {
                        (pos.x as f32 / 20.0, pos.y as f32 / 20.0)
                    }
                };
                self.pending_inputs.push(InputEvent::MouseScrolled { x, y });
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.pending_inputs.push(InputEvent::MouseMoved {
                    x: position.x as f32,
                    y: position.y as f32,
                });
            }
            WindowEvent::CursorLeft { .. } => {
                self.pending_inputs.push(InputEvent::CursorLeft);
            }
            WindowEvent::Focused(focused) => {
                self.pending_inputs.push(InputEvent::WindowFocused(focused));
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.pending_inputs
                    .push(InputEvent::ScaleFactorChanged(scale_factor as f32));
            }
            WindowEvent::DroppedFile(path) => {
                self.pending_inputs.push(InputEvent::FileDrop(path));
            }
            WindowEvent::Resized(size) => {
                *self.pending_resize.lock().expect("pending_resize poisoned") = Some((size.width, size.height));
            }
            WindowEvent::CloseRequested => {
                if self.close_guard.0.veto.load(Ordering::Relaxed) {
                    self.close_guard.0.requested.store(true, Ordering::Relaxed);
                } else {
                    self.shutdown(event_loop);
                }
            }
            WindowEvent::RedrawRequested => {
                if self.close_guard.0.exit.load(Ordering::Relaxed) {
                    self.shutdown(event_loop);
                    return;
                }
                if let Some(tx) = &self.game_tx {
                    let inputs = mem::take(&mut self.pending_inputs);
                    // A busy game thread skips the frame, not the input: a click's press or
                    // release lost here would never reach the game or egui.
                    if let Err(mpsc::TrySendError::Full(GameMsg::Tick { mut inputs })) =
                        tx.try_send(GameMsg::Tick { inputs })
                    {
                        inputs.append(&mut self.pending_inputs);
                        self.pending_inputs = inputs;
                    }
                }
            }
            _ => {}
        }
    }
}
