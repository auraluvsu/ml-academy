//! The lesson reader: scrollable text with links to practice and labs.

use super::{Action, markdown, theme};
use crate::curriculum::Course;
use crate::labs;
use crate::progress::Store;
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Padding, Paragraph, Wrap};

pub struct LessonView {
    id: String,
    scroll: usize,
    /// Rendered lines cached for a given width.
    cache: Option<(u16, Vec<Line<'static>>)>,
    viewport: usize,
    /// The note being edited, while the note editor is open.
    editing: Option<String>,
}

/// The most lines of a note shown above the lesson.
const NOTE_LINES: u16 = 6;

impl LessonView {
    /// Whether keys are going into the note editor.
    pub fn typing(&self) -> bool {
        self.editing.is_some()
    }

    pub fn new(id: String) -> Self {
        LessonView { id, scroll: 0, cache: None, viewport: 20, editing: None }
    }

    /// Pasted text goes into the note while it is being edited (line breaks
    /// and all).
    pub fn paste(&mut self, text: &str) {
        if let Some(note) = self.editing.as_mut() {
            note.extend(text.chars().filter(|&c| c == '\n' || !c.is_control()));
        }
    }

    /// Keys while the note editor is open: everything types into the note
    /// except Esc, which saves and closes it.
    fn edit_note(&mut self, key: KeyEvent, store: &mut Store) {
        let Some(text) = self.editing.as_mut() else { return };
        match key.code {
            KeyCode::Esc => {
                store.set_note(&self.id, text);
                self.editing = None;
            }
            KeyCode::Enter => text.push('\n'),
            KeyCode::Backspace => {
                text.pop();
            }
            KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => text.clear(),
            KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => text.push(c),
            _ => {}
        }
    }

    fn max_scroll(&self) -> usize {
        self.cache.as_ref().map(|(_, l)| l.len()).unwrap_or(0).saturating_sub(self.viewport)
    }

    pub fn on_key(&mut self, key: KeyEvent, course: &Course, store: &mut Store) -> Action {
        if self.editing.is_some() {
            self.edit_note(key, store);
            return Action::None;
        }
        let page = self.viewport.saturating_sub(2).max(1);
        match key.code {
            KeyCode::Char('m') => {
                store.toggle_bookmark(&self.id);
            }
            KeyCode::Char('e') => self.editing = Some(store.note(&self.id).to_string()),
            KeyCode::Esc | KeyCode::Char('q') | KeyCode::Left => return Action::Back,
            KeyCode::Char('?') => return Action::Help,
            KeyCode::Up | KeyCode::Char('k') => self.scroll = self.scroll.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => self.scroll += 1,
            KeyCode::PageUp | KeyCode::Char('u') => self.scroll = self.scroll.saturating_sub(page),
            KeyCode::PageDown | KeyCode::Char(' ') | KeyCode::Char('d') => self.scroll += page,
            KeyCode::Home | KeyCode::Char('g') => self.scroll = 0,
            KeyCode::End | KeyCode::Char('G') => self.scroll = usize::MAX,
            KeyCode::Char('p') | KeyCode::Enter => return Action::OpenPractice(self.id.clone()),
            KeyCode::Char('y') => return Action::Copy(course.lesson(&self.id).map(|l| code_blocks(&l.body)).unwrap_or_default()),
            KeyCode::Char('n') => {
                if let Some(next) = course.neighbour(&self.id, 1) {
                    return Action::OpenLesson(next.id.clone());
                }
            }
            KeyCode::Char('b') => {
                if let Some(prev) = course.neighbour(&self.id, -1) {
                    return Action::OpenLesson(prev.id.clone());
                }
            }
            KeyCode::Char(c @ '1'..='9') => {
                let idx = c as usize - '1' as usize;
                if let Some(lab) = course.labs_for(&self.id).get(idx) {
                    return Action::OpenLab(lab.clone());
                }
            }
            _ => {}
        }
        Action::None
    }

    pub fn draw(&mut self, f: &mut Frame, area: Rect, course: &Course, store: &mut Store) {
        let Some(lesson) = course.lesson(&self.id) else { return };
        // the note, if there is one (or it is being written), sits above the text
        let note = self.editing.clone().unwrap_or_else(|| store.note(&self.id).to_string());
        let note_height = if self.editing.is_some() {
            NOTE_LINES + 2
        } else if note.is_empty() {
            0
        } else {
            (note.lines().count() as u16).clamp(1, NOTE_LINES) + 2
        };
        let [note_area, body, foot] =
            Layout::vertical([Constraint::Length(note_height), Constraint::Min(5), Constraint::Length(2)]).areas(area);
        if note_height > 0 {
            self.draw_note(f, note_area, &note);
        }
        let block = Block::bordered()
            .title(Span::styled(format!(" {} · {} ", lesson.number, lesson.title), theme::title()))
            .border_style(theme::dim())
            .padding(Padding::horizontal(1));
        let inner = block.inner(body);
        // Keep lines to a comfortable reading width on very wide terminals.
        let text_width = inner.width.min(100);
        if self.cache.as_ref().map(|(w, _)| *w) != Some(text_width) {
            let mut lines = markdown::render(&theme::localize(&lesson.body), text_width as usize);
            lines.push(Line::default());
            lines.push(Line::from(Span::styled(
                format!("— End of lesson. Press p to practise ({} problems). —", lesson.problems.len()),
                Style::new().fg(theme::GOOD).add_modifier(Modifier::BOLD),
            )));
            self.cache = Some((text_width, lines));
        }
        self.viewport = inner.height as usize;
        self.scroll = self.scroll.min(self.max_scroll());
        let lines = &self.cache.as_ref().unwrap().1;
        let total = lines.len();
        let at_end = self.scroll >= self.max_scroll();
        if at_end {
            store.mark_read(&self.id);
        }
        let pct = if total <= self.viewport { 100 } else { (self.scroll + self.viewport) * 100 / total };
        let visible: Vec<Line> = lines.iter().skip(self.scroll).take(self.viewport).cloned().collect();
        let read = store.lesson(&self.id).is_some_and(|p| p.read);
        let marks = format!(
            " {}{pct}% {}",
            if store.is_bookmarked(&self.id) { "★ bookmarked · " } else { "" },
            if read { "· read ✔ " } else { "" }
        );
        f.render_widget(Paragraph::new(visible).block(block.title_bottom(Line::from(marks).right_aligned())), body);

        let lab_ids = course.labs_for(&self.id);
        let mut lab_spans = vec![Span::styled(" Labs: ", theme::dim())];
        for (i, id) in lab_ids.iter().enumerate() {
            let title = labs::info(id).map(|l| l.title).unwrap_or("?");
            lab_spans.push(Span::styled(format!("{} ", i + 1), Style::new().fg(theme::HEADING).add_modifier(Modifier::BOLD)));
            lab_spans.push(Span::styled(format!("{title}   "), Style::new().fg(theme::LAB)));
        }
        if lab_ids.is_empty() {
            lab_spans.push(Span::styled("none for this chapter", theme::dim()));
        }
        f.render_widget(
            Paragraph::new(vec![
                Line::from(lab_spans),
                Line::from(Span::styled(
                    " ↑↓ scroll · p practise · n/b next/prev · m bookmark · e note · Esc back · ?",
                    theme::dim(),
                )),
            ]),
            foot,
        );
    }
}

/// The contents of every ``` block in a lesson (its code and diagrams),
/// separated by blank lines.
fn code_blocks(body: &str) -> String {
    let mut blocks: Vec<Vec<&str>> = Vec::new();
    let mut current: Option<Vec<&str>> = None;
    for line in body.lines() {
        if line.trim_start().starts_with("```") {
            match current.take() {
                Some(block) => blocks.push(block),
                None => current = Some(Vec::new()),
            }
        } else if let Some(block) = current.as_mut() {
            block.push(line);
        }
    }
    blocks.iter().map(|b| b.join("\n")).collect::<Vec<_>>().join("\n\n")
}

impl LessonView {
    fn draw_note(&self, f: &mut Frame, area: Rect, note: &str) {
        let editing = self.editing.is_some();
        let mut text: Vec<Line> = note.lines().map(|l| Line::from(l.to_string())).collect();
        if note.ends_with('\n') {
            text.push(Line::default());
        }
        if editing {
            // keep the end (where the cursor is) in view
            let last = text.pop().unwrap_or_default();
            let mut spans = last.spans;
            spans.push(Span::styled("█", Style::new().fg(theme::ACCENT)));
            text.push(Line::from(spans));
            let keep = (area.height.saturating_sub(2)) as usize;
            if text.len() > keep {
                text.drain(..text.len() - keep);
            }
        }
        let title =
            if editing { " Your note — Enter new line · Ctrl+U clear · Esc save " } else { " Your note · e to edit " };
        f.render_widget(
            Paragraph::new(text).wrap(Wrap { trim: false }).style(Style::new().fg(Color::White)).block(
                Block::bordered()
                    .title(Span::styled(title, Style::new().fg(theme::HEADING)))
                    .border_style(Style::new().fg(if editing { theme::ACCENT } else { theme::HEADING }))
                    .padding(Padding::horizontal(1)),
            ),
            area,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::testkit::*;
    use super::*;

    #[test]
    fn keys_map_to_actions() {
        let course = Course::load().unwrap();
        let mut store = temp_store("lesson-keys");
        let first = course.lessons().next().unwrap().id.clone();
        let second = course.neighbour(&first, 1).unwrap().id.clone();
        let mut view = LessonView::new(first.clone());
        assert_eq!(view.on_key(key(KeyCode::Char('p')), &course, &mut store), Action::OpenPractice(first.clone()));
        assert_eq!(view.on_key(key(KeyCode::Char('n')), &course, &mut store), Action::OpenLesson(second));
        assert_eq!(view.on_key(key(KeyCode::Char('b')), &course, &mut store), Action::None, "no lesson before the first");
        assert_eq!(view.on_key(key(KeyCode::Esc), &course, &mut store), Action::Back);
        // chapter 1.3 links the Graph Explorer
        let with_lab = course.modules[0].chapters[2].lessons[0].id.clone();
        let mut view = LessonView::new(with_lab);
        assert_eq!(view.on_key(key(KeyCode::Char('1')), &course, &mut store), Action::OpenLab("graph".into()));
        assert_eq!(view.on_key(key(KeyCode::Char('9')), &course, &mut store), Action::None);
        let _ = std::fs::remove_dir_all(store.path.parent().unwrap());
    }

    #[test]
    fn bookmark_and_note_from_the_lesson() {
        let mut app = app("lesson-note");
        let first = app.course.lessons().next().unwrap().id.clone();
        app.on_key(key(KeyCode::Enter));
        app.on_key(key(KeyCode::Enter));
        app.on_key(key(KeyCode::Char('m')));
        assert!(app.store.is_bookmarked(&first));
        assert!(screen(&mut app, 100, 30).contains("★ bookmarked"));

        // while the note is open, every key types into it (even ? and q)
        app.on_key(key(KeyCode::Char('e')));
        for c in "fractions? q".chars() {
            app.on_key(key(KeyCode::Char(c)));
        }
        app.on_key(key(KeyCode::Enter));
        app.paste("see\u{1b} 1.1.2");
        let s = screen(&mut app, 100, 30);
        assert!(s.contains("Esc save") && s.contains("fractions? q") && s.contains("see 1.1.2█"), "{s}");
        assert_eq!(app.store.note(&first), "", "not saved until Esc");
        app.on_key(key(KeyCode::Esc));
        assert_eq!(app.store.note(&first), "fractions? q\nsee 1.1.2");
        let s = screen(&mut app, 100, 30);
        assert!(s.contains("Your note · e to edit") && s.contains("see 1.1.2"), "{s}");

        // Esc again leaves the lesson; un-bookmark and clear the note next time
        app.on_key(key(KeyCode::Esc));
        assert!(screen(&mut app, 100, 30).contains("ML ACADEMY"));
        app.on_key(key(KeyCode::Char('c')));
        app.on_key(key(KeyCode::Char('m')));
        app.on_key(key(KeyCode::Char('e')));
        app.on_key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL));
        app.on_key(key(KeyCode::Esc));
        assert!(!app.store.is_bookmarked(&first) && app.store.note(&first).is_empty());
        assert!(!screen(&mut app, 100, 30).contains("Your note"));
        let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
    }

    #[test]
    fn scrolling_is_clamped_and_reading_to_the_end_marks_read() {
        let mut app = app("lesson-scroll");
        let first = app.course.lessons().next().unwrap().id.clone();
        app.on_key(key(KeyCode::Enter));
        app.on_key(key(KeyCode::Enter));
        let top = screen(&mut app, 100, 30);
        assert!(!app.store.lesson(&first).is_some_and(|p| p.read), "opening alone is not reading");
        for _ in 0..500 {
            app.on_key(key(KeyCode::Char(' ')));
            let _ = screen(&mut app, 100, 30);
        }
        let bottom = screen(&mut app, 100, 30);
        assert_ne!(top, bottom);
        assert!(bottom.contains("End of lesson"));
        assert!(bottom.contains("100%"));
        assert!(app.store.lesson(&first).unwrap().read);
        app.on_key(key(KeyCode::Char('g')));
        assert_eq!(screen(&mut app, 100, 30).lines().nth(1), top.lines().nth(1));
        let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
    }

    #[test]
    fn code_blocks_are_copied() {
        let body = "Intro\n```\nfn main() {}\n```\ntext\n```\n  a diagram\n```\n";
        assert_eq!(code_blocks(body), "fn main() {}\n\n  a diagram");
        assert_eq!(code_blocks("no code"), "");

        let mut app = app("lesson-copy");
        let copied = std::rc::Rc::new(std::cell::RefCell::new(String::new()));
        let sink = copied.clone();
        crate::ui::clipboard::set_backend(move |t| {
            *sink.borrow_mut() = t.to_string();
            Ok(())
        });
        app.on_key(key(KeyCode::Enter));
        app.on_key(key(KeyCode::Enter));
        app.on_key(key(KeyCode::Char('y')));
        let first = app.course.lessons().next().unwrap();
        assert_eq!(*copied.borrow(), code_blocks(&first.body));
        assert!(screen(&mut app, 100, 30).contains("to the clipboard"));
        let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
    }
}
