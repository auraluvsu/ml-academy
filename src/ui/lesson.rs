//! The lesson reader: scrollable text with links to practice and labs.

use super::{Action, markdown, theme};
use crate::curriculum::Course;
use crate::labs;
use crate::progress::Store;
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Padding, Paragraph};

pub struct LessonView {
    id: String,
    scroll: usize,
    /// Rendered lines cached for a given width.
    cache: Option<(u16, Vec<Line<'static>>)>,
    viewport: usize,
}

impl LessonView {
    pub fn new(id: String) -> Self {
        LessonView { id, scroll: 0, cache: None, viewport: 20 }
    }

    fn max_scroll(&self) -> usize {
        self.cache.as_ref().map(|(_, l)| l.len()).unwrap_or(0).saturating_sub(self.viewport)
    }

    pub fn on_key(&mut self, key: KeyEvent, course: &Course) -> Action {
        let page = self.viewport.saturating_sub(2).max(1);
        match key.code {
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
        let [body, foot] = Layout::vertical([Constraint::Min(5), Constraint::Length(2)]).areas(area);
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
        f.render_widget(
            Paragraph::new(visible).block(block.title_bottom(Line::from(format!(" {pct}% {} ", if read { "· read ✔" } else { "" })).right_aligned())),
            body,
        );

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
                    " ↑↓ scroll · Space page · p practise · n/b next/prev · Esc back · ? help",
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

#[cfg(test)]
mod tests {
    use super::super::testkit::*;
    use super::*;

    #[test]
    fn keys_map_to_actions() {
        let course = Course::load().unwrap();
        let first = course.lessons().next().unwrap().id.clone();
        let second = course.neighbour(&first, 1).unwrap().id.clone();
        let mut view = LessonView::new(first.clone());
        assert_eq!(view.on_key(key(KeyCode::Char('p')), &course), Action::OpenPractice(first.clone()));
        assert_eq!(view.on_key(key(KeyCode::Char('n')), &course), Action::OpenLesson(second));
        assert_eq!(view.on_key(key(KeyCode::Char('b')), &course), Action::None, "no lesson before the first");
        assert_eq!(view.on_key(key(KeyCode::Esc), &course), Action::Back);
        // chapter 1.3 links the Graph Explorer
        let with_lab = course.modules[0].chapters[2].lessons[0].id.clone();
        let mut view = LessonView::new(with_lab);
        assert_eq!(view.on_key(key(KeyCode::Char('1')), &course), Action::OpenLab("graph".into()));
        assert_eq!(view.on_key(key(KeyCode::Char('9')), &course), Action::None);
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
