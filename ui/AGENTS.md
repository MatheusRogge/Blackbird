# ui

egui (0.37) integration on top of wgpu. Re-exports `egui`. Depends only on `engine_core`, so it knows nothing about `rendering` or `engine`.

## API

```rust
pub trait UiLayer: Send + 'static {
    fn ui(&mut self, ctx: &egui::Context, world: &World);
}

pub struct EguiRenderer;
EguiRenderer::new(device, surface_format, layers: Vec<Box<dyn UiLayer>>,
                  ui_wants_pointer: Arc<AtomicBool>, ui_wants_keyboard: Arc<AtomicBool>)
renderer.on_events(&[InputEvent])          // translate engine input → egui RawInput
renderer.execute(device, queue, encoder, view, (w, h), &World)
renderer.scene_viewport() -> Option<[u32; 4]>   // last frame's SCENE_VIEWPORT_ID rect, in pixels
pub const SCENE_VIEWPORT_ID: &str;              // egui temp data key (an egui::Rect in points)
```

## How it is wired
`engine::windowed` wraps `EguiRenderer` in an `EguiOverlay` that implements `rendering::renderer::OverlayPass`. Everything runs **on the render thread**:
1. The render thread receives the frame's `Vec<InputEvent>` from the game thread → `on_events`.
2. `Renderer::render` runs the graph, then calls the overlay with a **non-sRGB view** of the swapchain texture (egui outputs gamma-space colors) and submits it in a separate command buffer.
3. `execute` runs every layer in order, tessellates, and renders with `LoadOp::Load` on top of the frame.
4. There is no `egui-winit`, so nothing else applies egui's `PlatformOutput`: `execute` handles `OutputCommand::CopyText` itself through `arboard` (opened on the first copy, from the render thread). Paste and URL opening are not wired.
5. After the pass it stores `egui_wants_pointer_input()` / `egui_wants_keyboard_input()` into the shared atomics. The game thread reads them through `Engine::ui_wants_pointer()` / `ui_wants_keyboard()`, one frame late.

Layers get `&World` under the render thread's **read** lock. Don't mutate game state from a layer. Share an `Arc<Mutex<_>>` with a plugin instead (that is how `editor` does it), and use `try_lock` so the render thread never blocks on the game thread.

`EguiRenderer::cursor_icon` is the cursor egui asked for last frame; the render thread sets it on the window when it changes (`to_winit_cursor`). A layer picks one with `ctx.set_cursor_icon`.

## Scene viewport
A host whose UI shows the scene in only part of the window (the editor's viewport between its panels) stores that rect each frame as egui temp data under `SCENE_VIEWPORT_ID`. `EguiOverlay::scene_viewport` hands it (in physical pixels) to `Renderer::render`, which then renders the graph at that size and has `present` draw it there; without it the scene fills the window. It's read before the graph runs, so it is a frame old. The F1 overlay (`rendering::DebugLayer`) anchors to the same rect.

## Input translation notes
- Mouse positions are divided by `pixels_per_point` (set from `InputEvent::ScaleFactorChanged`).
- `Key::Scancode` is mapped to egui letter and digit keys (`scancode_to_egui_key`, PC set 1 positions, so physical rather than layout-aware). Other scancodes are dropped. Text still arrives separately as `TextInput`.
- `command` modifier = ctrl, and `mac_cmd` is always false.
- The match over `InputEvent` is exhaustive. New variants must be handled here.

## egui 0.37 gotchas
- Panels (`egui::Panel`, `CentralPanel`) only show inside a `Ui`. From a `UiLayer`, wrap them in `ctx.root_ui(|ui| …)`. Windows and `Area`s still take `&Context`.
- `egui` no longer enables `default_fonts` by default. It is turned on in this crate's `Cargo.toml`. Without it, no text renders.
- Emoji/icon glyphs (☀ 📦 🖼 🗀 ⟳ …) come from `NotoEmoji-Regular` and `emoji-icon-font`, which egui only bundles with the `monochrome_emoji_fonts` feature. That is also on here. Without it they render as empty boxes.
- Proportional text (all normal labels) uses `Ubuntu-Light` + `egui-icons` + the emoji fonts, **not** `Hack`. Many geometric symbols (● ▲ ▤ △ ◆ ▦ → ✓) exist only in Hack, or nowhere, and show as boxes. Check a new icon against those fonts' glyph outlines before using it. Mapped-but-empty glyphs happen too.
- `TexturesDelta` debug-asserts on drop if it still holds deltas, so `execute` drains it (`set` before painting, `free` after).
