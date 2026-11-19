//! The settings screen: the colour theme, with a live preview. Changes apply
//! at once and are saved to `settings.json` next to `progress.json`.

use super::{Action, theme};
use crate::settings::SettingsFile;
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Padding, Paragraph, Wrap};

/// The settings, top to bottom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Row {
    Theme,
    TerminalMouse,
}

const ROWS: [Row; 2] = [Row::Theme, Row::TerminalMouse];

pub struct SettingsView {
    selected: usize,
}

impl Default for SettingsView {
    fn default() -> Self {
        Self::new()
    }
}

/// The next (or previous) item of `all` after `current`, wrapping round.
fn cycle<T: Copy + PartialEq>(all: &[T], current: T, forward: bool) -> T {
    let i = all.iter().position(|x| *x == current).unwrap_or(0);
    let n = all.len();
    all[if forward { (i + 1) % n } else { (i + n - 1) % n }]
}

impl SettingsView {
    pub fn new() -> Self {
        SettingsView { selected: 0 }
    }

    /// Handle a key. Returns the action and, if a setting changed, a message
    /// about saving it for the caller to show.
    pub fn on_key(&mut self, key: KeyEvent, file: &mut SettingsFile) -> (Action, Option<String>) {
        let forward = match key.code {
            KeyCode::Esc | KeyCode::Char('q') => return (Action::Back, None),
            KeyCode::Char('r') => return (Action::ReloadSettings, None),
            KeyCode::Char('?') => return (Action::Help, None),
            KeyCode::Up | KeyCode::Char('k') => {
                self.selected = self.selected.saturating_sub(1);
                return (Action::None, None);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                self.selected = (self.selected + 1).min(ROWS.len() - 1);
                return (Action::None, None);
            }
            KeyCode::Right | KeyCode::Char('l') | KeyCode::Enter | KeyCode::Char(' ') => true,
            KeyCode::Left | KeyCode::Char('h') => false,
            _ => return (Action::None, None),
        };
        match ROWS[self.selected] {
            Row::TerminalMouse => file.settings.terminal_mouse = !file.settings.terminal_mouse,
            Row::Theme => {
                file.settings.theme = cycle(&theme::Theme::ALL, file.settings.theme, forward);
                theme::set_theme(file.settings.theme);
            }
        }
        let message = file.save().err().map(|e| format!("Couldn't save {}: {e}", file.path.display()));
        (Action::None, message)
    }

    pub fn draw(&self, f: &mut Frame, area: Rect, file: &SettingsFile) {
        let [head, body, foot] =
            Layout::vertical([Constraint::Length(3), Constraint::Min(10), Constraint::Length(1)]).areas(area);
        f.render_widget(
            Paragraph::new(vec![
                Line::from(vec![
                    Span::styled(" SETTINGS ", theme::selected()),
                    Span::styled("  changes apply at once and are saved for next time", theme::title()),
                ]),
                Line::from(Span::styled(" Saved in settings.json beside your progress file (? shows where)", theme::dim())),
            ])
            .block(Block::default().padding(Padding::top(1))),
            head,
        );

        let [list, preview] = Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)]).areas(body);
        let mut lines = Vec::new();
        for (i, row) in ROWS.iter().enumerate() {
            let (name, value, about) = match row {
                Row::Theme => ("Theme", file.settings.theme.name(), file.settings.theme.describe()),
                Row::TerminalMouse => (
                    "Mouse",
                    if file.settings.terminal_mouse { "On" } else { "Off" },
                    "In the terminal app: click to open and choose, scroll with the wheel. While it's on, hold Shift to select text the usual way. The window app always uses the mouse.",
                ),
            };
            let chosen = i == self.selected;
            // inside the border and padding; a click changes the setting
            let y = list.y + 2 + lines.len() as u16;
            if y < list.bottom().saturating_sub(2) {
                let mut keys = super::hits::steps(self.selected, i);
                keys.push(KeyEvent::from(KeyCode::Right));
                super::hits::add(Rect::new(list.x + 2, y, list.width.saturating_sub(4), 1), super::hits::Click::Keys(keys));
            }
            let marker = if chosen { "▸ " } else { "  " };
            let value_style = if chosen { theme::selected() } else { theme::bold() };
            lines.push(Line::from(vec![
                Span::styled(marker, theme::accent()),
                Span::styled(format!("{name:<12}"), Style::new().fg(theme::HEADING).add_modifier(Modifier::BOLD)),
                Span::styled(format!(" ◂ {value} ▸ "), value_style),
            ]));
            // the description, wrapped and indented under the setting's name
            let width = list.width.saturating_sub(10).max(20) as usize;
            for line in super::markdown::render(about, width) {
                let mut spans = vec![Span::raw("    ")];
                spans.extend(line.spans.into_iter().map(|s| s.style(theme::dim())));
                lines.push(Line::from(spans));
            }
            lines.push(Line::raw(""));
        }
        lines.extend(key_lines(file));
        f.render_widget(
            Paragraph::new(lines)
                .wrap(Wrap { trim: false })
                .block(Block::bordered().title(" Settings ").border_style(theme::accent()).padding(Padding::uniform(1))),
            list,
        );
        f.render_widget(
            Paragraph::new(sample())
                .wrap(Wrap { trim: false })
                .block(Block::bordered().title(" Preview ").border_style(theme::dim()).padding(Padding::uniform(1))),
            preview,
        );
        f.render_widget(
            Paragraph::new(Span::styled(
                " ↑/↓ choose · ←/→ change · r reload settings.json · Esc back · ? all keys",
                theme::dim(),
            )),
            foot,
        );
    }
}

/// The key remaps in force, or how to add some.
fn key_lines(file: &SettingsFile) -> Vec<Line<'static>> {
    let keymap = super::keymap::Keymap::from_settings(&file.settings.keys);
    let heading = Style::new().fg(theme::HEADING).add_modifier(Modifier::BOLD);
    let mut lines = vec![Line::from(vec![Span::styled("  Keys", heading)])];
    if keymap.is_empty() && keymap.problems.is_empty() {
        for text in [
            "    No remaps. To add some, edit settings.json, e.g.",
            r#"    "keys": { "alt+s": "f2", "ctrl+d": "pgdn" }"#,
            "    makes Alt+S act as F2 and Ctrl+D as PgDn.",
            "    Then press r here to load them.",
        ] {
            lines.push(Line::from(Span::styled(text, theme::dim())));
        }
    }
    for (from, to) in keymap.entries() {
        lines.push(Line::from(vec![
            Span::raw("    "),
            Span::styled(super::keymap::name(from), theme::bold()),
            Span::styled(" acts as ", theme::dim()),
            Span::styled(super::keymap::name(to), theme::bold()),
        ]));
    }
    for problem in keymap.problems {
        lines.push(Line::from(Span::styled(format!("    ignored: {problem}"), Style::new().fg(theme::BAD))));
    }
    lines
}

/// A little of everything the screens draw, in the current theme.
fn sample() -> Vec<Line<'static>> {
    let mut classes = vec![Span::raw("Classes   ")];
    for i in 0..6 {
        classes.push(Span::styled(format!("{} ", theme::class_marker(i, false)), Style::new().fg(theme::class_fg(i))));
    }
    let mut regions = vec![Span::raw("Regions   ")];
    for i in 0..6 {
        let (r, g, b) = theme::class_bg(i);
        regions.push(Span::styled(
            format!("{} ", theme::class_marker(i, false)),
            Style::new().fg(theme::class_fg(i)).bg(theme::rgb(r, g, b)),
        ));
    }
    vec![
        Line::from(Span::styled("## A heading", Style::new().fg(theme::HEADING).add_modifier(Modifier::BOLD))),
        Line::from(vec![
            Span::styled("Body text with ", Style::new().fg(theme::TEXT)),
            Span::styled("emphasis", Style::new().fg(Color::White).add_modifier(Modifier::BOLD)),
            Span::styled(" and ", Style::new().fg(theme::TEXT)),
            Span::styled("code", Style::new().fg(theme::CODE)),
            Span::styled(".", Style::new().fg(theme::TEXT)),
        ]),
        Line::from(Span::styled("Hints and keys are dimmed.", theme::dim())),
        Line::raw(""),
        Line::from(vec![
            Span::styled("✔ Correct", Style::new().fg(theme::GOOD)),
            Span::raw("   "),
            Span::styled("✘ Not quite", Style::new().fg(theme::BAD)),
        ]),
        Line::from(Span::styled("⚗ Lab · Gradient Descent Playground", Style::new().fg(theme::LAB))),
        Line::from(vec![
            Span::styled(" Selected ", theme::selected()),
            Span::raw("  "),
            Span::styled(" Highlighted ", Style::new().bg(Color::DarkGray)),
        ]),
        Line::raw(""),
        Line::from(classes),
        Line::from(regions),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::testkit::key;
    use theme::Theme;

    #[test]
    fn cycling_wraps_both_ways() {
        assert_eq!(cycle(&Theme::ALL, Theme::Dark, true), Theme::Light);
        assert_eq!(cycle(&Theme::ALL, Theme::HighContrast, true), Theme::Dark);
        assert_eq!(cycle(&Theme::ALL, Theme::Dark, false), Theme::HighContrast);
    }

    #[test]
    fn changing_the_theme_applies_and_saves_it() {
        let dir = std::env::temp_dir().join(format!("ml-academy-settings-view-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut file = SettingsFile::load(dir.join("settings.json"));
        let mut view = SettingsView::new();
        assert_eq!(view.on_key(key(KeyCode::Right), &mut file), (Action::None, None));
        assert_eq!((file.settings.theme, theme::theme()), (Theme::Light, Theme::Light));
        assert_eq!(SettingsFile::load(file.path.clone()).settings.theme, Theme::Light);
        view.on_key(key(KeyCode::Left), &mut file);
        view.on_key(key(KeyCode::Left), &mut file);
        assert_eq!(theme::theme(), Theme::HighContrast);
        assert_eq!(view.on_key(key(KeyCode::Esc), &mut file).0, Action::Back);
        theme::set_theme(Theme::Dark);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
