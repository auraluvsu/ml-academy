//! The application window and its event loop.

use super::render::{self, Fonts, Frame};
use super::settings::{self, WindowSettings};
use super::{keys, palette};
use crate::curriculum::Course;
use crate::progress::{self, Store};
use crate::ui::{App, theme};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use std::num::NonZeroU32;
use std::rc::Rc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::ModifiersState;
use winit::window::{Fullscreen, Icon, Window, WindowId};

/// Font size in pixels at 100 % display scaling and 100 % zoom.
const BASE_PX: f32 = 17.0;
/// Margin between the window edge and the character grid, before scaling.
const PAD: f32 = 8.0;
const TICK: Duration = Duration::from_millis(50);
const DEFAULT_GRID: (u16, u16) = (120, 36);
const MIN_GRID: (u16, u16) = (80, 24);
const ZOOM_RANGE: (f32, f32) = (0.6, 2.5);

#[derive(Debug, Clone, Copy, Default)]
pub struct Options {
    /// Create the window hidden, drive a few screens, then exit. Used to
    /// check that window creation, rendering and presentation all work.
    pub smoke_test: bool,
}

type Surface = softbuffer::Surface<Rc<Window>, Rc<Window>>;

struct Gui {
    app: App,
    terminal: Terminal<TestBackend>,
    fonts: Fonts,
    window: Option<Rc<Window>>,
    surface: Option<Surface>,
    mods: ModifiersState,
    zoom: f32,
    scale: f64,
    dirty: bool,
    next_tick: Instant,
    frames: u32,
    ticks: u32,
    smoke_test: bool,
    error: Option<String>,
    /// Restored when the window opens and saved when it closes.
    settings: WindowSettings,
    settings_path: std::path::PathBuf,
    /// The pointer's position in the window (physical pixels), if inside it.
    cursor: Option<(f64, f64)>,
    /// Where the cell grid's top-left corner was last drawn.
    grid_offset: (usize, usize),
    /// Wheel movement not yet turned into whole lines.
    wheel: f64,
}

thread_local! {
    /// One clipboard for the life of the program: on Linux, text copied
    /// from a clipboard object disappears when that object is dropped.
    static CLIPBOARD: std::cell::RefCell<Option<arboard::Clipboard>> = const { std::cell::RefCell::new(None) };
}

/// Run `f` on the system clipboard, opening it the first time.
fn with_clipboard<T>(f: impl FnOnce(&mut arboard::Clipboard) -> Result<T, arboard::Error>) -> Result<T, String> {
    CLIPBOARD.with(|c| {
        let mut slot = c.borrow_mut();
        if slot.is_none() {
            *slot = Some(arboard::Clipboard::new().map_err(|e| format!("no clipboard: {e}"))?);
        }
        f(slot.as_mut().expect("just opened")).map_err(|e| e.to_string())
    })
}

fn monitor_rect(m: &winit::monitor::MonitorHandle) -> settings::Rect {
    let (pos, size) = (m.position(), m.size());
    settings::Rect { x: pos.x, y: pos.y, width: size.width, height: size.height }
}

impl Gui {
    fn pad(&self) -> usize {
        (PAD * self.scale as f32).round() as usize
    }

    fn apply_font_size(&mut self) {
        self.fonts.set_px(BASE_PX * self.scale as f32 * self.zoom);
        self.dirty = true;
    }

    /// Size the new window for the default grid, shrunk to fit small screens.
    fn initial_size(&self, window: &Window) -> PhysicalSize<u32> {
        let (mut cols, mut rows) = DEFAULT_GRID;
        if let Some(monitor) = window.current_monitor() {
            let screen = monitor.size();
            if screen.width > 0 && screen.height > 0 {
                let fit = render::grid_size(
                    &self.fonts,
                    (screen.width as f32 * 0.96) as usize,
                    (screen.height as f32 * 0.86) as usize,
                    self.pad(),
                );
                cols = cols.min(fit.0).max(MIN_GRID.0);
                rows = rows.min(fit.1).max(MIN_GRID.1);
            }
        }
        let (w, h) = render::pixel_size(&self.fonts, cols, rows, self.pad());
        PhysicalSize::new(w as u32, h as u32)
    }

    fn create_window(&mut self, event_loop: &ActiveEventLoop) -> Result<(), String> {
        let icon = Icon::from_rgba(render::icon_rgba(64), 64, 64).ok();
        let attributes = Window::default_attributes().with_title("ML Academy").with_visible(false).with_window_icon(icon);
        // The taskbar and Alt+Tab use a separate, larger icon on Windows.
        #[cfg(windows)]
        let attributes = {
            use winit::platform::windows::WindowAttributesExtWindows;
            attributes.with_taskbar_icon(Icon::from_rgba(render::icon_rgba(256), 256, 256).ok())
        };
        let window = Rc::new(event_loop.create_window(attributes).map_err(|e| format!("could not create a window: {e}"))?);
        self.scale = window.scale_factor();
        self.zoom = self.settings.zoom_within(ZOOM_RANGE);
        self.apply_font_size();
        let (min_w, min_h) = render::pixel_size(&self.fonts, MIN_GRID.0, MIN_GRID.1, self.pad());
        window.set_min_inner_size(Some(PhysicalSize::new(min_w as u32, min_h as u32)));
        self.restore_geometry(&window, (min_w as u32, min_h as u32));

        let context = softbuffer::Context::new(window.clone()).map_err(|e| format!("could not open the display: {e}"))?;
        let surface =
            softbuffer::Surface::new(&context, window.clone()).map_err(|e| format!("could not create a drawing surface: {e}"))?;
        if !self.smoke_test {
            window.set_visible(true);
        }
        window.request_redraw();
        self.surface = Some(surface);
        self.window = Some(window);
        Ok(())
    }

    /// Put the window back where it was last time, fitted to the monitors
    /// that are attached now; otherwise use the default size.
    fn restore_geometry(&self, window: &Window, min: (u32, u32)) {
        let monitor = window.current_monitor().map(|m| monitor_rect(&m));
        let size = match self.settings.size_on(self.scale, min, monitor) {
            Some((w, h)) => PhysicalSize::new(w, h),
            None => self.initial_size(window),
        };
        let _ = window.request_inner_size(size);
        let monitors: Vec<settings::Rect> = window.available_monitors().map(|m| monitor_rect(&m)).collect();
        if let Some((x, y)) = self.settings.position_on((size.width, size.height), &monitors) {
            window.set_outer_position(PhysicalPosition::new(x, y));
        }
        if self.settings.maximized {
            window.set_maximized(true);
        }
        if self.settings.fullscreen {
            window.set_fullscreen(Some(Fullscreen::Borderless(None)));
        }
    }

    /// Note the window's size and position while it is neither maximised
    /// nor full screen, so those are what get restored.
    fn remember_geometry(&mut self) {
        let Some(window) = &self.window else { return };
        if window.fullscreen().is_some() || window.is_maximized() || window.is_minimized() == Some(true) {
            return;
        }
        let size: LogicalSize<f64> = window.inner_size().to_logical(self.scale);
        if size.width > 0.0 && size.height > 0.0 {
            self.settings.size = Some((size.width, size.height));
        }
        if let Ok(pos) = window.outer_position() {
            self.settings.position = Some((pos.x, pos.y));
        }
    }

    fn save_settings(&mut self) {
        self.remember_geometry();
        if let Some(window) = &self.window {
            self.settings.fullscreen = window.fullscreen().is_some();
            self.settings.maximized = window.is_maximized();
        }
        self.settings.zoom = self.zoom;
        // (the smoke test's path is in its own temporary directory)
        if let Err(e) = self.settings.save(&self.settings_path)
            && self.smoke_test
        {
            self.error = Some(format!("could not save the window settings: {e}"));
        }
    }

    fn redraw(&mut self) -> Result<(), String> {
        let pad = self.pad();
        let Gui { app, terminal, fonts, window, surface, frames, grid_offset, .. } = self;
        let (Some(window), Some(surface)) = (window.as_ref(), surface.as_mut()) else { return Ok(()) };
        let size = window.inner_size();
        let (Some(width), Some(height)) = (NonZeroU32::new(size.width), NonZeroU32::new(size.height)) else {
            return Ok(()); // minimised
        };
        let (w, h) = (size.width as usize, size.height as usize);

        // Lay the screens out on however many character cells fit.
        let (cols, rows) = render::grid_size(fonts, w, h, pad);
        let area = terminal.backend().buffer().area;
        if (area.width, area.height) != (cols, rows) {
            terminal.backend_mut().resize(cols, rows);
        }
        terminal.draw(|f| app.draw(f)).map_err(|e| format!("drawing failed: {e}"))?;

        // Centre the grid in whatever space is left over.
        let (grid_w, grid_h) = render::pixel_size(fonts, cols, rows, 0);
        let offset = (w.saturating_sub(grid_w) / 2, h.saturating_sub(grid_h) / 2);
        *grid_offset = offset;

        surface.resize(width, height).map_err(|e| format!("could not resize the surface: {e}"))?;
        let mut buffer = surface.buffer_mut().map_err(|e| format!("could not access the frame buffer: {e}"))?;
        let plots = crate::ui::vector::take();
        render::paint(
            terminal.backend().buffer(),
            fonts,
            &mut Frame { pixels: &mut buffer, width: w, height: h },
            offset,
            &plots,
        );
        buffer.present().map_err(|e| format!("could not present the frame: {e}"))?;
        *frames += 1;
        Ok(())
    }

    /// The cell under the pointer, if it is over the grid.
    fn cell_under_cursor(&self) -> Option<(u16, u16)> {
        let area = self.terminal.backend().buffer().area;
        cell_at(self.cursor?, self.grid_offset, (self.fonts.cell_w, self.fonts.cell_h), (area.width, area.height))
    }

    fn shortcut(&mut self, shortcut: keys::Shortcut) {
        match shortcut {
            keys::Shortcut::Paste => {
                // (an empty clipboard, or one holding an image, pastes nothing)
                if let Ok(text) = with_clipboard(|c| c.get_text()) {
                    self.app.paste(&text);
                }
                self.dirty = true;
                return;
            }
            keys::Shortcut::ZoomIn => self.zoom = (self.zoom * 1.1).min(ZOOM_RANGE.1),
            keys::Shortcut::ZoomOut => self.zoom = (self.zoom / 1.1).max(ZOOM_RANGE.0),
            keys::Shortcut::ZoomReset => self.zoom = 1.0,
            keys::Shortcut::ToggleFullscreen => {
                if let Some(window) = &self.window {
                    let next = if window.fullscreen().is_some() { None } else { Some(Fullscreen::Borderless(None)) };
                    window.set_fullscreen(next);
                }
            }
        }
        self.apply_font_size();
    }

    /// In smoke-test mode, walk through a lesson, a practice problem and a
    /// lab so several different screens get rendered and presented.
    fn smoke_step(&mut self) {
        let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
        let script: &[(u32, &[KeyCode])] = &[
            (2, &[KeyCode::Enter, KeyCode::Enter]), // open the first lesson
            (4, &[KeyCode::Char('p')]),             // practise
            (6, &[KeyCode::Char('1'), KeyCode::Char('2'), KeyCode::Enter]),
            (8, &[KeyCode::Esc, KeyCode::Esc, KeyCode::Char('6')]),
            (10, &[KeyCode::Down, KeyCode::Down, KeyCode::Down, KeyCode::Down, KeyCode::Enter]), // a capstone lab
            (12, &[KeyCode::Char(' ')]),                                                         // train for a few ticks
            (22, &[KeyCode::Esc, KeyCode::Char('q')]),
        ];
        if self.ticks == 14 {
            self.shortcut(keys::Shortcut::ZoomIn);
        }
        for (at, keys) in script {
            if *at == self.ticks {
                for code in *keys {
                    self.app.on_key(key(*code));
                }
                self.dirty = true;
            }
        }
        if self.ticks > 40 {
            self.error = Some("the smoke test did not finish".into());
            self.app.quit = true;
        }
    }

    fn fail(&mut self, event_loop: &ActiveEventLoop, message: String) {
        self.error = Some(message);
        self.finish(event_loop);
    }

    fn finish(&mut self, event_loop: &ActiveEventLoop) {
        self.save_settings();
        self.app.finish();
        event_loop.exit();
    }
}

impl ApplicationHandler for Gui {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none()
            && let Err(e) = self.create_window(event_loop)
        {
            self.fail(event_loop, e);
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => self.finish(event_loop),
            WindowEvent::Resized(_) => {
                self.remember_geometry();
                self.dirty = true;
            }
            WindowEvent::Moved(_) => self.remember_geometry(),
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.scale = scale_factor;
                self.apply_font_size();
            }
            WindowEvent::ModifiersChanged(mods) => self.mods = mods.state(),
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if let Some(shortcut) = keys::shortcut(&event.logical_key, self.mods) {
                    self.shortcut(shortcut);
                } else if let Some(key) = keys::translate(&event.logical_key, event.text.as_ref().map(|t| t.as_str()), self.mods)
                {
                    self.app.on_key(key);
                    self.dirty = true;
                }
            }
            WindowEvent::CursorMoved { position, .. } => self.cursor = Some((position.x, position.y)),
            WindowEvent::CursorLeft { .. } => self.cursor = None,
            WindowEvent::MouseInput { state: ElementState::Pressed, button: winit::event::MouseButton::Left, .. } => {
                if let Some((column, row)) = self.cell_under_cursor() {
                    self.app.on_mouse(mouse(MouseEventKind::Down(MouseButton::Left), column, row));
                    self.dirty = true;
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                self.wheel += match delta {
                    winit::event::MouseScrollDelta::LineDelta(_, lines) => lines as f64,
                    winit::event::MouseScrollDelta::PixelDelta(p) => p.y / self.fonts.cell_h.max(1) as f64,
                };
                if let Some((column, row)) = self.cell_under_cursor() {
                    while self.wheel.abs() >= 1.0 {
                        let up = self.wheel > 0.0;
                        self.wheel -= self.wheel.signum();
                        let kind = if up { MouseEventKind::ScrollUp } else { MouseEventKind::ScrollDown };
                        self.app.on_mouse(mouse(kind, column, row));
                    }
                    self.dirty = true;
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = self.redraw() {
                    self.fail(event_loop, e);
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        if now >= self.next_tick {
            self.next_tick = now + TICK;
            self.ticks += 1;
            self.dirty |= self.app.tick();
            if self.smoke_test {
                self.smoke_step();
            }
        }
        if self.app.quit {
            self.finish(event_loop);
            return;
        }
        if std::mem::take(&mut self.dirty)
            && let Some(window) = &self.window
        {
            window.request_redraw();
        }
        event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_tick));
    }
}

/// Open the window and run until the learner quits. On success returns a
/// one-line report (what was rendered), which the smoke test prints.
pub fn run(options: Options) -> Result<String, String> {
    theme::set_skin(theme::Skin::Jade);
    // draw plots at full resolution rather than with Braille and half blocks
    crate::ui::vector::set_enabled(true);
    crate::ui::clipboard::set_backend(|text| with_clipboard(|c| c.set_text(text.to_string())));
    let course = Course::load().map_err(|e| format!("the embedded course failed to load: {e}"))?;
    let path = if options.smoke_test {
        // never touch real progress during a self-check
        std::env::temp_dir().join(format!("ml-academy-smoke-{}", std::process::id())).join("progress.json")
    } else {
        progress::default_path()
    };
    let settings_path = WindowSettings::path_beside(&path);
    let store = Store::load(path);
    let (cols, rows) = DEFAULT_GRID;
    // the in-memory backend can't fail
    let Ok(terminal) = Terminal::new(TestBackend::new(cols, rows));

    let mut gui = Gui {
        app: App::new(course, store),
        terminal,
        fonts: Fonts::new(BASE_PX),
        window: None,
        surface: None,
        mods: ModifiersState::empty(),
        zoom: 1.0,
        scale: 1.0,
        dirty: true,
        next_tick: Instant::now() + TICK,
        frames: 0,
        ticks: 0,
        smoke_test: options.smoke_test,
        error: None,
        // the smoke test always starts from the defaults
        settings: if options.smoke_test { WindowSettings::default() } else { WindowSettings::load(&settings_path) },
        settings_path,
        cursor: None,
        grid_offset: (0, 0),
        wheel: 0.0,
    };
    let event_loop = EventLoop::new().map_err(|e| format!("could not start the event loop: {e}"))?;
    event_loop.run_app(&mut gui).map_err(|e| format!("the event loop failed: {e}"))?;

    if options.smoke_test {
        let saved = WindowSettings::load(&gui.settings_path);
        let _ = std::fs::remove_dir_all(gui.app.store.path.parent().unwrap_or(&gui.app.store.path));
        if gui.error.is_none() && (saved.zoom <= 1.0 || saved.size.is_none()) {
            gui.error = Some(format!("the window settings were not saved as expected: {saved:?}"));
        }
    }
    if let Some(e) = gui.error.take().or_else(|| gui.app.store.last_error.take()) {
        return Err(e);
    }
    if options.smoke_test && gui.frames == 0 {
        return Err("the smoke test presented no frames".into());
    }
    let area = gui.terminal.backend().buffer().area;
    Ok(format!(
        "{} frames presented on a {}x{} grid of {}x{} px cells; background #{:06x}, accent #{:06x}",
        gui.frames,
        area.width,
        area.height,
        gui.fonts.cell_w,
        gui.fonts.cell_h,
        palette::pack(palette::CHARCOAL),
        palette::pack(palette::JADE),
    ))
}

fn mouse(kind: MouseEventKind, column: u16, row: u16) -> MouseEvent {
    MouseEvent { kind, column, row, modifiers: KeyModifiers::NONE }
}

/// The cell under a pointer at `pointer` (pixels), for a grid of `grid`
/// cells of `cell` pixels drawn from `offset`; None outside the grid.
fn cell_at(pointer: (f64, f64), offset: (usize, usize), cell: (usize, usize), grid: (u16, u16)) -> Option<(u16, u16)> {
    let (x, y) = (pointer.0 - offset.0 as f64, pointer.1 - offset.1 as f64);
    let (column, row) = ((x / cell.0.max(1) as f64).floor(), (y / cell.1.max(1) as f64).floor());
    (x >= 0.0 && y >= 0.0 && column < grid.0 as f64 && row < grid.1 as f64).then_some((column as u16, row as u16))
}

#[cfg(test)]
mod tests {
    use super::cell_at;

    #[test]
    fn pointer_positions_map_to_cells() {
        // 10 x 20 px cells, the grid drawn 8 px in from the corner
        let at = |x, y| cell_at((x, y), (8, 8), (10, 20), (80, 24));
        assert_eq!(at(8.0, 8.0), Some((0, 0)));
        assert_eq!(at(17.9, 27.9), Some((0, 0)));
        assert_eq!(at(18.0, 28.0), Some((1, 1)));
        assert_eq!(at(8.0 + 795.0, 8.0 + 475.0), Some((79, 23)));
        assert_eq!(at(7.0, 50.0), None, "in the padding");
        assert_eq!(at(8.0 + 800.0, 50.0), None, "past the last column");
        assert_eq!(at(50.0, 8.0 + 480.0), None, "below the last row");
    }
}
