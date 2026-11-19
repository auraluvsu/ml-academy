//! The terminal user interface: application state, event loop and screens.

pub mod clipboard;
pub mod exam;
pub mod finder;
pub mod hits;
pub mod home;
pub mod lesson;
pub mod markdown;
pub mod practice;
pub mod settings;
#[cfg(test)]
mod snapshots;
pub mod stats;
pub mod theme;
pub mod widgets;

use crate::curriculum::Course;
use crate::labs::{self, Lab};
use crate::progress::Store;
use ratatui::crossterm::event::{
    self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph, Wrap};
use ratatui::{DefaultTerminal, Frame};
use std::time::{Duration, Instant};

/// What a screen asks the application to do after handling a key.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    None,
    Back,
    /// Put this text on the clipboard.
    Copy(String),
    Quit,
    OpenLesson(String),
    OpenSearch,
    OpenGlossary,
    OpenBookmarks,
    OpenStats,
    OpenSettings,
    OpenPractice(String),
    OpenLab(String),
    /// The end-of-module exam for a module (an index into `course.modules`).
    OpenExam(usize),
    Help,
    ExportProgress,
    ImportProgress,
}

enum Screen {
    Lesson(lesson::LessonView),
    Practice(practice::PracticeView),
    Lab { id: &'static str, lab: Box<dyn Lab> },
    Finder(finder::FinderView),
    Stats(stats::StatsView),
    Exam(exam::ExamView),
    Settings(settings::SettingsView),
}

pub struct App {
    pub course: Course,
    pub store: Store,
    home: home::Home,
    stack: Vec<Screen>,
    toast: Option<(String, Instant)>,
    show_help: bool,
    pub quit: bool,
    total_missions: usize,
    /// The file the course map's export and import keys use.
    pub transfer_path: std::path::PathBuf,
    activity: Activity,
    /// Preferences from `settings.json`, beside the progress file.
    pub settings: crate::settings::SettingsFile,
}

/// Active time not yet written to the store.
struct Activity {
    last_key: Instant,
    unsaved: f64,
}

const TICK: Duration = Duration::from_millis(50);
/// A pause between key presses longer than this counts as being away.
const IDLE: Duration = Duration::from_secs(120);
/// Active time is written to the progress file in chunks of this many seconds.
const TIME_CHUNK: u32 = 30;
const TOAST_TIME: Duration = Duration::from_secs(4);

impl App {
    pub fn new(course: Course, mut store: Store) -> Self {
        store.upgrade(&course);
        let home = home::Home::new(&course, store.data.last_lesson.as_deref());
        let settings = crate::settings::SettingsFile::load(crate::settings::SettingsFile::path_beside(&store.path));
        theme::set_theme(settings.settings.theme);
        let toast = store.last_error.clone().or_else(|| settings.load_error.clone()).map(|e| (e, Instant::now()));
        App {
            course,
            store,
            home,
            stack: Vec::new(),
            toast,
            show_help: false,
            quit: false,
            total_missions: labs::total_missions(),
            transfer_path: crate::progress::transfer_path(),
            activity: Activity { last_key: Instant::now(), unsaved: 0.0 },
            settings,
        }
    }

    fn toast(&mut self, text: impl Into<String>) {
        self.toast = Some((text.into(), Instant::now()));
    }

    /// Text pasted into the app (from the terminal or the window's
    /// clipboard) goes to whatever is being typed into on the current screen.
    /// Whether the terminal app should capture the mouse.
    pub fn terminal_mouse(&self) -> bool {
        self.settings.settings.terminal_mouse
    }

    pub fn paste(&mut self, text: &str) {
        self.note_activity();
        match self.stack.last_mut() {
            Some(Screen::Practice(view)) => view.paste(text),
            Some(Screen::Lesson(view)) => view.paste(text),
            Some(Screen::Finder(view)) => view.paste(text),
            Some(Screen::Exam(view)) => view.paste(text),
            _ => {}
        }
    }

    /// Count the time since the previous key press as active use, unless it
    /// was a long pause, and save it every half minute.
    fn note_activity(&mut self) {
        let now = Instant::now();
        let gap = now.duration_since(self.activity.last_key);
        self.activity.last_key = now;
        if gap <= IDLE {
            self.activity.unsaved += gap.as_secs_f64();
        }
        if self.activity.unsaved >= TIME_CHUNK as f64 {
            self.flush_time();
        }
    }

    /// Write any unsaved active time to the store.
    pub fn flush_time(&mut self) {
        let whole = self.activity.unsaved.floor();
        self.store.add_time(whole as u32);
        self.activity.unsaved -= whole;
    }

    /// Save everything before the program exits.
    pub fn finish(&mut self) {
        self.flush_time();
        self.store.save();
    }

    pub fn on_key(&mut self, key: KeyEvent) {
        self.note_activity();
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            self.quit = true;
            return;
        }
        if self.show_help {
            self.show_help = false;
            return;
        }
        let action = match self.stack.last_mut() {
            None => self.home.on_key(key, &self.course),
            Some(Screen::Lesson(view)) => view.on_key(key, &self.course, &mut self.store),
            Some(Screen::Practice(view)) => view.on_key(key, &self.course, &mut self.store),
            Some(Screen::Finder(view)) => view.on_key(key, &self.course),
            Some(Screen::Stats(view)) => view.on_key(key, &self.course, &self.store),
            Some(Screen::Exam(view)) => view.on_key(key, &self.course, &mut self.store),
            Some(Screen::Settings(view)) => {
                let (action, message) = view.on_key(key, &mut self.settings);
                if let Some(m) = message {
                    self.toast(m);
                }
                action
            }
            Some(Screen::Lab { lab, .. }) => match key.code {
                KeyCode::Esc | KeyCode::Char('q') => Action::Back,
                KeyCode::Char('?') => Action::Help,
                _ => {
                    lab.on_key(key);
                    Action::None
                }
            },
        };
        self.apply(action);
        self.record_missions();
        self.take_exam_message();
    }

    /// Show a newly earned exam badge.
    fn take_exam_message(&mut self) {
        if let Some(text) = self.stack.iter_mut().find_map(|s| match s {
            Screen::Exam(view) => view.message.take(),
            _ => None,
        }) {
            self.toast(text);
        }
    }

    /// A mouse event at a cell of the screen as last drawn. A left click does
    /// what the clicked region says (see `hits`); the wheel scrolls.
    pub fn on_mouse(&mut self, event: MouseEvent) {
        let (column, row) = (event.column, event.row);
        match event.kind {
            MouseEventKind::Down(MouseButton::Left) => {
                if self.show_help {
                    self.show_help = false;
                    return;
                }
                self.note_activity();
                match hits::at(column, row) {
                    Some(hits::Click::Keys(keys)) => keys.into_iter().for_each(|k| self.on_key(k)),
                    Some(hits::Click::Control { index, keys }) => {
                        if let Some(Screen::Lab { lab, .. }) = self.stack.last_mut()
                            && let Some(params) = lab.controls()
                            && index < params.items.len()
                        {
                            params.selected = index;
                        }
                        keys.into_iter().for_each(|k| self.on_key(k));
                    }
                    Some(hits::Click::Do(action)) => {
                        self.apply(action);
                        self.record_missions();
                    }
                    Some(hits::Click::Plot { rect, xr, yr }) => {
                        if let Some(Screen::Lab { lab, .. }) = self.stack.last_mut() {
                            let (x, y) = hits::world(rect, xr, yr, column, row);
                            if lab.on_plot_click(x, y) {
                                self.record_missions();
                            }
                        }
                    }
                    None => {}
                }
            }
            MouseEventKind::ScrollUp | MouseEventKind::ScrollDown => {
                let up = event.kind == MouseEventKind::ScrollUp;
                let (key, times) = match self.stack.last() {
                    _ if self.show_help => return,
                    Some(Screen::Lesson(_)) => (if up { KeyCode::Up } else { KeyCode::Down }, 3),
                    Some(Screen::Practice(_)) => (if up { KeyCode::PageUp } else { KeyCode::PageDown }, 1),
                    Some(Screen::Exam(_)) => (if up { KeyCode::PageUp } else { KeyCode::PageDown }, 1),
                    Some(Screen::Lab { .. }) => return,
                    _ => (if up { KeyCode::Up } else { KeyCode::Down }, 1),
                };
                for _ in 0..times {
                    self.on_key(KeyEvent::from(key));
                }
            }
            _ => {}
        }
    }

    pub(crate) fn apply(&mut self, action: Action) {
        match action {
            Action::OpenSearch => self.stack.push(Screen::Finder(finder::FinderView::new(finder::Kind::Search, &self.course))),
            Action::OpenGlossary => {
                self.stack.push(Screen::Finder(finder::FinderView::new(finder::Kind::Glossary, &self.course)))
            }
            Action::OpenBookmarks => self.stack.push(Screen::Finder(finder::FinderView::bookmarks(&self.course, &self.store))),
            Action::OpenStats => {
                self.flush_time();
                self.stack.push(Screen::Stats(stats::StatsView::new()));
            }
            Action::OpenSettings => self.stack.push(Screen::Settings(settings::SettingsView::new())),
            Action::None => {}
            Action::Quit => self.quit = true,
            Action::Help => self.show_help = true,
            Action::ExportProgress => {
                let path = self.transfer_path.clone();
                match self.store.export_to(&path) {
                    Ok(()) => self.toast(format!("Progress exported to {}", path.display())),
                    Err(e) => self.toast(format!("Export failed: {e}")),
                }
            }
            Action::ImportProgress => {
                let path = self.transfer_path.clone();
                match self.store.import_from(&path, &self.course) {
                    Ok(summary) => self.toast(format!("Imported {}: {summary}", path.display())),
                    Err(e) => self.toast(format!("Import failed: {e}")),
                }
            }
            Action::Back => {
                self.stack.pop();
            }
            Action::Copy(text) => {
                let lines = text.lines().count();
                match clipboard::copy(&text) {
                    _ if text.trim().is_empty() => self.toast("Nothing to copy here"),
                    Ok(()) => self.toast(format!("Copied {lines} line{} to the clipboard", if lines == 1 { "" } else { "s" })),
                    Err(e) => self.toast(format!("Couldn't copy: {e}")),
                }
            }
            Action::OpenLesson(id) => {
                if self.course.lesson(&id).is_some() {
                    self.store.set_last_lesson(&id);
                    self.home.select_lesson(&self.course, &id);
                    // replace a lesson that is already open (next/previous)
                    if matches!(self.stack.last(), Some(Screen::Lesson(_))) {
                        self.stack.pop();
                    }
                    self.stack.push(Screen::Lesson(lesson::LessonView::new(id)));
                }
            }
            Action::OpenPractice(id) => {
                if let Some(l) = self.course.lesson(&id) {
                    if matches!(self.stack.last(), Some(Screen::Practice(_))) {
                        self.stack.pop();
                    }
                    self.stack.push(Screen::Practice(practice::PracticeView::new(l)));
                }
            }
            Action::OpenExam(module) => {
                if module < self.course.modules.len() {
                    self.stack.push(Screen::Exam(exam::ExamView::new(&self.course, module, crate::progress::now_ms())));
                }
            }
            Action::OpenLab(id) => {
                if let (Some(info), Some(lab)) = (labs::info(&id), labs::create(&id)) {
                    self.store.visit_lab(info.id);
                    self.stack.push(Screen::Lab { id: info.id, lab });
                }
            }
        }
        if let Some(e) = self.store.last_error.take() {
            self.toast(e);
        }
    }

    fn record_missions(&mut self) {
        let mut newly = Vec::new();
        if let Some(Screen::Lab { id, lab }) = self.stack.last() {
            for m in lab.missions() {
                if m.done && self.store.complete_mission(id, m.id) {
                    newly.push(m.text);
                }
            }
        }
        if let Some(text) = newly.last() {
            self.toast(format!("★ Mission complete: {text}"));
        }
    }

    /// Advance animations. Returns true if a redraw is needed.
    pub fn tick(&mut self) -> bool {
        let mut dirty = false;
        match self.stack.last_mut() {
            Some(Screen::Lab { lab, .. }) => {
                if lab.tick() {
                    dirty = true;
                    self.record_missions();
                }
            }
            Some(Screen::Exam(view)) => {
                if view.tick(&self.course, &mut self.store) {
                    dirty = true;
                    self.take_exam_message();
                }
            }
            _ => {}
        }
        if self.toast.as_ref().is_some_and(|(_, at)| at.elapsed() > TOAST_TIME) {
            self.toast = None;
            dirty = true;
        }
        dirty
    }

    pub fn draw(&mut self, f: &mut Frame) {
        hits::begin_frame();
        self.draw_screen(f);
        // light and high-contrast themes get exact colours in a terminal too
        theme::recolor(f.buffer_mut());
    }

    fn draw_screen(&mut self, f: &mut Frame) {
        let area = f.area();
        if area.width < 80 || area.height < 24 {
            let msg = format!(
                "ML Academy needs room for at least 80×24 characters.\nThis window fits {}×{}. Please enlarge it (or zoom out).\n\n(Ctrl+C to quit)",
                area.width, area.height
            );
            f.render_widget(Paragraph::new(msg).wrap(Wrap { trim: true }).style(Style::new().fg(Color::Yellow)), area);
            return;
        }
        let total_missions = self.total_missions;
        match self.stack.last_mut() {
            None => self.home.draw(f, area, &self.course, &self.store, total_missions),
            Some(Screen::Lesson(view)) => view.draw(f, area, &self.course, &mut self.store),
            Some(Screen::Practice(view)) => view.draw(f, area, &self.course, &self.store),
            Some(Screen::Finder(view)) => view.draw(f, area, &self.course),
            Some(Screen::Stats(view)) => view.draw(f, area, &self.course, &self.store),
            Some(Screen::Exam(view)) => view.draw(f, area, &self.course, &self.store),
            Some(Screen::Settings(view)) => view.draw(f, area, &self.settings),
            Some(Screen::Lab { id, lab }) => {
                let info = labs::info(id).expect("lab is registered");
                let [head, body, foot] =
                    Layout::vertical([Constraint::Length(1), Constraint::Min(5), Constraint::Length(1)]).areas(area);
                f.render_widget(
                    Paragraph::new(Line::from(vec![
                        Span::styled(format!(" ⚗ {} ", info.title), theme::selected()),
                        Span::styled(format!("  {}", info.blurb), theme::dim()),
                    ])),
                    head,
                );
                lab.draw(f, body);
                // Essential keys first, so they survive truncation on narrow terminals.
                let mut keys = String::from(" Esc back · ? guide");
                if !info.keys.is_empty() {
                    keys.push_str(" · ");
                    keys.push_str(info.keys);
                }
                f.render_widget(Paragraph::new(Span::styled(keys, theme::dim())), foot);
            }
        }
        if self.show_help {
            self.draw_help(f, area);
        }
        if let Some((text, _)) = &self.toast {
            let w = (text.chars().count() as u16 + 4).min(area.width);
            let rect = Rect::new(area.x + area.width - w, area.y, w, 1);
            f.render_widget(Clear, rect);
            f.render_widget(
                Paragraph::new(Span::styled(
                    format!(" {text} "),
                    Style::new().fg(Color::Black).bg(Color::Yellow).add_modifier(Modifier::BOLD),
                )),
                rect,
            );
        }
    }

    fn draw_help(&self, f: &mut Frame, area: Rect) {
        let (title, text) = match self.stack.last() {
            Some(Screen::Lab { id, .. }) => {
                let info = labs::info(id).expect("lab is registered");
                (
                    format!(" {} — guide ", info.title),
                    format!(
                        "{}\n\n## Keys\n- ↑/↓ choose a control, ←/→ change it (Shift = bigger steps)\n- {}\n- Esc returns to the course. Missions are saved automatically.",
                        theme::localize(info.guide),
                        if info.keys.is_empty() { "this lab has no extra keys" } else { info.keys }
                    ),
                )
            }
            _ => (
                " ML Academy — help ".to_string(),
                HELP.replace("~/.local/share/ml-academy/progress.json", &self.store.path.display().to_string()),
            ),
        };
        let w = area.width.saturating_sub(8).min(92);
        let h = area.height.saturating_sub(4);
        let rect = Rect::new(area.x + (area.width - w) / 2, area.y + (area.height - h) / 2, w, h);
        f.render_widget(Clear, rect);
        let lines = markdown::render(&text, w.saturating_sub(4) as usize);
        f.render_widget(
            Paragraph::new(lines).block(
                Block::bordered()
                    .title(title)
                    .title_bottom(" press any key to close ")
                    .border_style(Style::new().fg(theme::HEADING)),
            ),
            rect,
        );
    }
}

const HELP: &str = "\
## How the course works
ML Academy takes you from GCSE maths to neural networks in six modules. Each module has chapters; each chapter has **lessons** (read, then practise) and **labs** (interactive sandboxes).

- A lesson is marked complete once you have read it to the end and solved at least 80% of its problems.
- Every problem checks your answer instantly, offers hints, and shows a worked solution.
- Labs have missions — small goals that prove you understand what the controls do.
- Progress is saved automatically to `~/.local/share/ml-academy/progress.json`, and settings to `settings.json` beside it.

## Keys — course map
- `/` search every lesson and practice question, `g` the glossary of key terms, `m` your bookmarks (all open the lesson you pick), `s` your statistics
- `o` settings: choose a dark, light or high-contrast theme (saved in `settings.json` beside your progress)
- ↑/↓ move, →/Enter open, ← back to the module list
- `c` continue where you left off, `?` this help, `q` quit
- `x` export your progress to `ml-academy-progress.json` in your home folder (Documents on Windows); `i` merges that file back in — copy it between computers, or between the terminal and window apps

## Keys — lessons
- ↑/↓ or j/k scroll, Space/PgDn page down, PgUp page up, g/G top/bottom
- `p` practise, `n`/`b` next/previous lesson, 1–9 open a linked lab, Esc back
- `y` copies the lesson's code and diagrams; after a problem, `y` copies its worked solution
- Paste into an answer with your terminal's paste (Ctrl+Shift+V or Cmd+V), or Ctrl+V in the window app

## End-of-module exams
The last entry in each module is its exam: twelve questions drawn from all of the module's lessons, with no hints, one try each and an optional time limit (`t` before you start). Score 80% or more to pass and the module gets a ★ on the course map. Afterwards, every question is shown with your answer, the correct one and the worked solution; `o` opens its lesson and `r` draws a new exam.

## Mouse
In the window app, click a module, lesson, lab, exam or search result to open it, click a lab's controls to choose them and their ◂ ▸ to change them, and use the wheel to scroll. In the k-NN, gradient descent and tangent labs, clicking the plot moves the point. In a terminal, switch the mouse on in the settings (`o`); hold Shift to select text while it's on.

## Keys — practice
- Type your answer and press Enter. Fractions (`3/4`), decimals and sums (`2*3+1`) all work.
- Tab shows a hint (each hint costs a quarter of that problem's mark, down to a quarter), F2 reveals the worked solution (the problem then counts as unsolved), Ctrl+N skips
- PgUp/PgDn scroll the feedback, Esc leaves practice

## Typing maths
Use `^` for powers (`x^2`), `sqrt(2)`, `pi`, `e`, and `*` or nothing for multiplication (`3x`). Vectors are comma-separated, `(3, -1)`; matrices go row by row with `;` between rows, `1, 2; 3, 4`. Sets go in braces, `{2, 3}`, and intervals in brackets, `[0, 1)` (type `inf` for ∞).";

/// Run the event loop until the user quits.
pub fn run(terminal: &mut DefaultTerminal, app: &mut App) -> std::io::Result<()> {
    let mut dirty = true;
    let mut last_tick = Instant::now();
    let mut mouse = false;
    while !app.quit {
        // the mouse is opt-in in a terminal (it takes over text selection)
        if app.terminal_mouse() != mouse {
            mouse = app.terminal_mouse();
            if mouse {
                ratatui::crossterm::execute!(std::io::stdout(), event::EnableMouseCapture)?;
            } else {
                ratatui::crossterm::execute!(std::io::stdout(), event::DisableMouseCapture)?;
            }
        }
        if dirty {
            terminal.draw(|f| app.draw(f))?;
            dirty = false;
        }
        let timeout = TICK.saturating_sub(last_tick.elapsed());
        if event::poll(timeout)? {
            match event::read()? {
                Event::Key(key) if key.kind != KeyEventKind::Release => {
                    app.on_key(key);
                    dirty = true;
                }
                Event::Paste(text) => {
                    app.paste(&text);
                    dirty = true;
                }
                Event::Resize(_, _) => dirty = true,
                Event::Mouse(m)
                    if matches!(m.kind, MouseEventKind::Down(_) | MouseEventKind::ScrollUp | MouseEventKind::ScrollDown) =>
                {
                    app.on_mouse(m);
                    dirty = true;
                }
                _ => {}
            }
        }
        if last_tick.elapsed() >= TICK {
            last_tick = Instant::now();
            dirty |= app.tick();
        }
    }
    if mouse {
        ratatui::crossterm::execute!(std::io::stdout(), event::DisableMouseCapture)?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod testkit {
    use super::*;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    pub fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    pub fn temp_store(name: &str) -> Store {
        let dir = std::env::temp_dir().join(format!("ml-academy-ui-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Store::load(dir.join("progress.json"))
    }

    pub fn app(name: &str) -> App {
        App::new(Course::load().unwrap(), temp_store(name))
    }

    pub fn screen(app: &mut App, w: u16, h: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
        terminal.draw(|f| app.draw(f)).unwrap();
        let buf = terminal.backend().buffer().clone();
        let mut out = String::new();
        for y in 0..h {
            for x in 0..w {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    /// Open a screen (`lab:mlp`, `lesson:m1.c1.l1`, `practice:m1.c1.l1`,
    /// `exam:0`, or anything else for the course map) and replay a comma-separated key
    /// script such as `enter,down*3,tick*40,hello`.
    pub fn drive(app: &mut App, target: &str, keys: &str) {
        match target.split_once(':') {
            Some(("lab", id)) => app.apply(Action::OpenLab(id.into())),
            Some(("lesson", id)) => app.apply(Action::OpenLesson(id.into())),
            Some(("practice", id)) => app.apply(Action::OpenPractice(id.into())),
            // a fixed draw of questions, so the screen is the same every run
            Some(("exam", m)) => {
                let module = m.parse().expect("exam:<module index>");
                app.stack.push(Screen::Exam(exam::ExamView::new(&app.course, module, 1)));
            }
            _ => {}
        }
        for k in keys.split(',').filter(|k| !k.is_empty()) {
            let (name, times) = k.split_once('*').map(|(n, t)| (n, t.parse().unwrap_or(1))).unwrap_or((k, 1));
            for _ in 0..times {
                match name {
                    "tick" => {
                        app.tick();
                    }
                    "space" => app.on_key(key(KeyCode::Char(' '))),
                    "enter" => app.on_key(key(KeyCode::Enter)),
                    "tab" => app.on_key(key(KeyCode::Tab)),
                    "up" => app.on_key(key(KeyCode::Up)),
                    "down" => app.on_key(key(KeyCode::Down)),
                    "left" => app.on_key(key(KeyCode::Left)),
                    "right" => app.on_key(key(KeyCode::Right)),
                    "f2" => app.on_key(key(KeyCode::F(2))),
                    "pgdn" => app.on_key(key(KeyCode::PageDown)),
                    "skip" => app.on_key(KeyEvent::new(KeyCode::Char('n'), KeyModifiers::CONTROL)),
                    text => type_text(app, text),
                }
            }
        }
    }

    pub fn type_text(app: &mut App, text: &str) {
        for c in text.chars() {
            app.on_key(key(KeyCode::Char(c)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testkit::*;
    use super::*;

    #[test]
    fn home_screen_lists_all_modules() {
        let mut app = app("home");
        let s = screen(&mut app, 120, 40);
        for title in ["Foundation GCSE", "Linear Algebra", "Classical Machine Learning", "Deep Learning", "Capstone"] {
            assert!(s.contains(title), "missing '{title}' in\n{s}");
        }
        assert!(s.contains("Lessons 0/"));
    }

    #[test]
    fn small_terminals_get_a_message_instead_of_a_crash() {
        let mut app = app("small");
        assert!(screen(&mut app, 60, 12).contains("at least 80×24"));
        for (w, h) in [(1, 1), (10, 3), (79, 24), (80, 23)] {
            let _ = screen(&mut app, w, h);
        }
    }

    #[test]
    fn full_journey_lesson_practice_lab_and_persistence() {
        let mut app = app("journey");
        // open the first lesson
        app.on_key(key(KeyCode::Enter));
        app.on_key(key(KeyCode::Enter));
        let s = screen(&mut app, 120, 40);
        let first = app.course.lessons().next().unwrap().clone();
        assert!(s.contains(&first.title), "{s}");
        // scroll to the end to mark it read
        app.on_key(key(KeyCode::Char('G')));
        let _ = screen(&mut app, 120, 40);
        assert!(app.store.lesson(&first.id).unwrap().read);

        // practise: answer every part of every problem correctly (the answers
        // come from the lesson, so it must have no generated problems)
        assert!(first.problems.iter().all(|p| p.template.is_none()));
        app.on_key(key(KeyCode::Char('p')));
        assert!(screen(&mut app, 120, 40).contains("Problem 1 of"));
        for problem in &first.problems {
            for part in &problem.parts {
                let answer = part.answer.canonical_input();
                type_text(&mut app, &answer);
                app.on_key(key(KeyCode::Enter));
            }
            let s = screen(&mut app, 120, 40);
            assert!(s.contains("Correct"), "after answering: {s}");
            app.on_key(key(KeyCode::Enter)); // next problem
        }
        let s = screen(&mut app, 120, 40);
        assert!(s.contains("Session complete"), "{s}");
        let p = app.store.lesson(&first.id).unwrap();
        assert_eq!(p.best_score as usize, first.problems.len());
        assert_eq!(p.solved.len(), first.problems.len());
        assert_eq!(app.store.solved_in(&first), first.problems.len());
        assert!(app.store.lesson_complete(&first));

        // back to the lesson, then home, and the tick is shown
        app.on_key(key(KeyCode::Enter));
        app.on_key(key(KeyCode::Esc));
        let s = screen(&mut app, 120, 40);
        assert!(s.contains("✔"), "{s}");
        assert!(s.contains("Lessons 1/"));

        // progress really is on disk
        let reloaded = Store::load(app.store.path.clone());
        assert_eq!(reloaded.data.lessons, app.store.data.lessons);
        assert_eq!(reloaded.data.last_lesson.as_deref(), Some(first.id.as_str()));
        let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
    }

    #[test]
    fn course_map_exports_and_imports_progress() {
        let mut app = app("transfer");
        let dir = app.store.path.parent().unwrap().to_path_buf();
        app.transfer_path = dir.join("ml-academy-progress.json");

        app.on_key(key(KeyCode::Char('i')));
        assert!(screen(&mut app, 120, 40).contains("Import failed"), "nothing to import yet");

        let lesson = app.course.lessons().next().unwrap().clone();
        app.store.mark_solved(&lesson.id, &lesson.problems[0].id, lesson.problems.len());
        app.on_key(key(KeyCode::Char('x')));
        assert!(screen(&mut app, 160, 40).contains("Progress exported to"));
        assert!(app.transfer_path.exists());

        // a fresh install imports it
        let mut other = super::testkit::app("transfer-other");
        other.transfer_path = app.transfer_path.clone();
        other.on_key(key(KeyCode::Char('i')));
        assert!(screen(&mut other, 160, 40).contains("1 newly solved problem(s)"));
        assert!(other.store.is_solved(&lesson.id, &lesson.problems[0].id));
        for a in [&app, &other] {
            let _ = std::fs::remove_dir_all(a.store.path.parent().unwrap());
        }
    }

    #[test]
    fn answers_and_active_time_are_recorded() {
        let mut app = app("activity");
        let today = crate::progress::today();
        // a lesson whose first problem is multiple choice, so a wrong letter counts
        let lesson = app
            .course
            .lessons()
            .find(|l| matches!(l.problems[0].parts[0].answer, crate::engine::answer::Answer::Choice(_)))
            .unwrap()
            .clone();
        let right = lesson.problems[0].parts[0].answer.canonical_input();
        app.apply(Action::OpenPractice(lesson.id.clone()));
        type_text(&mut app, if right == "A" { "B" } else { "A" });
        app.on_key(key(KeyCode::Enter));
        type_text(&mut app, &right);
        app.on_key(key(KeyCode::Enter));
        let p = app.store.lesson(&lesson.id).unwrap();
        assert_eq!((p.answers, p.correct), (2, 1));
        assert_eq!(app.store.data.days[&today].answers, 2);

        // 40 s since the last key counts (and is saved, being over 30 s)...
        app.activity.last_key = Instant::now() - Duration::from_secs(40);
        app.on_key(key(KeyCode::Down));
        let seconds = |app: &App| app.store.data.days.get(&today).map_or(0, |d| d.seconds);
        assert!((40..45).contains(&seconds(&app)), "{}", seconds(&app));
        // ...a ten-minute pause doesn't
        app.activity.last_key = Instant::now() - Duration::from_secs(600);
        app.on_key(key(KeyCode::Down));
        assert!(seconds(&app) < 45);
        // leftover time is saved on the way out
        app.activity.unsaved = 12.5;
        app.finish();
        assert!((52..57).contains(&crate::progress::Store::load(app.store.path.clone()).data.days[&today].seconds));
        let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
    }

    #[test]
    fn labs_open_record_missions_and_close() {
        let mut app = app("labs");
        app.apply(Action::OpenLab("descent".into()));
        assert!(screen(&mut app, 120, 40).contains("Gradient Descent Playground"));
        // lr 0.1 -> 0.5 then one step solves the "fast" mission
        app.on_key(key(KeyCode::Down));
        app.on_key(key(KeyCode::Right));
        app.on_key(key(KeyCode::Right));
        app.on_key(key(KeyCode::Char('s')));
        assert!(app.store.mission_done("descent", "fast"));
        assert!(screen(&mut app, 120, 40).contains("Mission complete"));
        app.on_key(key(KeyCode::Char('?')));
        assert!(screen(&mut app, 120, 40).contains("guide"));
        app.on_key(key(KeyCode::Char('x'))); // closes help
        app.on_key(key(KeyCode::Esc));
        assert!(app.stack.is_empty());
        assert_eq!(app.store.data.labs["descent"].visits, 1);
        let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
    }

    #[test]
    fn every_lesson_and_practice_screen_renders() {
        let mut app = app("render-all");
        let ids: Vec<String> = app.course.lessons().map(|l| l.id.clone()).collect();
        for id in ids {
            app.apply(Action::OpenLesson(id.clone()));
            for size in [(80, 24), (140, 45)] {
                let s = screen(&mut app, size.0, size.1);
                assert!(!s.trim().is_empty());
            }
            app.on_key(key(KeyCode::PageDown));
            app.apply(Action::OpenPractice(id.clone()));
            let n = app.course.lesson(&id).unwrap().problems.len();
            for _ in 0..n {
                let _ = screen(&mut app, 80, 24);
                app.on_key(key(KeyCode::Tab)); // hint
                app.on_key(key(KeyCode::F(2))); // reveal solution
                let s = screen(&mut app, 100, 30);
                assert!(s.contains("Worked solution"), "{id}: {s}");
                app.on_key(key(KeyCode::Enter));
            }
            assert!(screen(&mut app, 100, 30).contains("Session complete"));
            app.on_key(key(KeyCode::Esc));
            app.on_key(key(KeyCode::Esc));
            assert!(app.stack.is_empty());
        }
        let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
    }

    /// Not a check: prints screens for eyeballing layouts.
    /// `SCREEN=lab:mlp KEYS="space,s,s" cargo test dump_screen -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn dump_screen() {
        let mut app = app("dump");
        drive(&mut app, &std::env::var("SCREEN").unwrap_or_default(), &std::env::var("KEYS").unwrap_or_default());
        let size = std::env::var("SIZE").unwrap_or_else(|_| "120x36".into());
        let (w, h) = size.split_once('x').map(|(w, h)| (w.parse().unwrap(), h.parse().unwrap())).unwrap();
        println!("{}", screen(&mut app, w, h));
        let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
    }

    /// Render, find `text` on screen, and left-click on its first character.
    fn click_on(app: &mut App, text: &str) {
        let s = screen(app, 120, 36);
        let (row, line) = s.lines().enumerate().find(|(_, l)| l.contains(text)).unwrap_or_else(|| panic!("no {text:?} in\n{s}"));
        let column = line[..line.find(text).unwrap()].chars().count();
        click_at(app, column as u16, row as u16);
    }

    fn click_at(app: &mut App, column: u16, row: u16) {
        app.on_mouse(MouseEvent { kind: MouseEventKind::Down(MouseButton::Left), column, row, modifiers: KeyModifiers::NONE });
    }

    fn wheel(app: &mut App, down: bool) {
        let kind = if down { MouseEventKind::ScrollDown } else { MouseEventKind::ScrollUp };
        app.on_mouse(MouseEvent { kind, column: 10, row: 10, modifiers: KeyModifiers::NONE });
    }

    #[test]
    fn clicks_open_modules_lessons_labs_and_search_results() {
        let mut app = app("mouse-map");
        click_on(&mut app, "Linear Algebra from Scratch");
        assert!(screen(&mut app, 120, 36).contains("Module 3 ·"), "a click shows the module");
        let lesson = app.course.modules[2].chapters[0].lessons[0].clone();
        click_on(&mut app, &lesson.title);
        assert!(matches!(app.stack.last(), Some(Screen::Lesson(_))), "a click opens the lesson");
        assert_eq!(app.store.data.last_lesson.as_deref(), Some(lesson.id.as_str()));

        // the wheel scrolls the lesson
        let top = screen(&mut app, 120, 36);
        wheel(&mut app, true);
        assert_ne!(screen(&mut app, 120, 36), top);
        wheel(&mut app, false);
        assert_eq!(screen(&mut app, 120, 36), top);

        // a search result
        app.stack.clear();
        app.apply(Action::OpenSearch);
        type_text(&mut app, "eigen");
        let s = screen(&mut app, 120, 36);
        let hit =
            app.course.lessons().find(|l| s.contains(&l.title) && l.title.to_lowercase().contains("eigen")).unwrap().clone();
        click_on(&mut app, &hit.title);
        assert!(matches!(app.stack.last(), Some(Screen::Lesson(_))));
        assert_eq!(app.store.data.last_lesson.as_deref(), Some(hit.id.as_str()));

        // a lab from the module list
        app.stack.clear();
        click_on(&mut app, "Capstone");
        click_on(&mut app, "Lab · Capstone 2 · Logistic Classifier");
        assert!(matches!(app.stack.last(), Some(Screen::Lab { id: "logreg", .. })));
        let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
    }

    #[test]
    fn lab_controls_and_plots_take_clicks() {
        let mut app = app("mouse-lab");
        app.apply(Action::OpenLab("knn".into()));
        // select the third control, then nudge it with its ▸
        click_on(&mut app, "query point y");
        let s = screen(&mut app, 120, 36);
        assert!(s.contains("▸ query point y"), "{s}");
        click_on(&mut app, " ▸\u{2502}"); // the arrow at the end of the selected row
        let s = screen(&mut app, 120, 36);
        assert!(s.contains("◂ 0.75 ▸"), "one step up from 0.50: {s}");

        // a click on the plot moves the query point there
        click_at(&mut app, 4, 30);
        let s = screen(&mut app, 120, 36);
        let line = s.lines().find(|l| l.contains("Query (")).unwrap();
        assert!(!line.contains("Query (0.5"), "{line}");

        // backprop shows no control as selected while the arrows step the
        // network; a click on a control still selects and nudges it
        app.stack.clear();
        app.apply(Action::OpenLab("backprop".into()));
        let before = screen(&mut app, 120, 36);
        let row = before.lines().position(|l| l.contains("learning rate")).expect("backprop has a learning rate");
        let line = before.lines().nth(row).unwrap();
        let arrow_col = line.chars().count() as u16 - 3; // the ▸ before the border
        click_at(&mut app, arrow_col, row as u16);
        let after = screen(&mut app, 120, 36);
        assert!(after.contains("▸ learning rate"), "{after}");
        assert_ne!(before.lines().nth(row), after.lines().nth(row), "and changed it");

        // descent: a click on the curve's plot restarts from that x
        app.stack.clear();
        app.apply(Action::OpenLab("descent".into()));
        click_at(&mut app, 60, 5);
        let s = screen(&mut app, 120, 36);
        assert!(s.contains("step            0"), "{s}");
        assert!(!s.contains("start x                -2.50"), "{s}");
        let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
    }

    #[test]
    fn help_closes_on_a_click_and_settings_change_on_one() {
        let mut app = app("mouse-settings");
        app.on_key(key(KeyCode::Char('?')));
        click_at(&mut app, 1, 1);
        assert!(!app.show_help);
        app.apply(Action::OpenSettings);
        assert!(!app.terminal_mouse());
        click_on(&mut app, "Mouse");
        assert!(app.terminal_mouse(), "a click toggles it");
        assert!(crate::settings::SettingsFile::load(app.settings.path.clone()).settings.terminal_mouse, "and saves it");
        click_on(&mut app, "◂ Dark ▸");
        assert_eq!(theme::theme(), theme::Theme::Light);
        theme::set_theme(theme::Theme::Dark);
        let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
    }

    #[test]
    fn quit_keys() {
        let mut a = app("quit");
        a.on_key(key(KeyCode::Char('q')));
        assert!(a.quit);
        let mut b = app("quit2");
        b.apply(Action::OpenLab("graph".into()));
        b.on_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
        assert!(b.quit);
    }
}
