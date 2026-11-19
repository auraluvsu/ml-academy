//! Search, the glossary and bookmarks: a query box over a list of results,
//! each of which opens a lesson.

use super::{Action, theme};
use crate::curriculum::Course;
use crate::curriculum::glossary::{self, Term};
use crate::curriculum::search::{self, Place};
use crate::progress::Store;
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, List, ListItem, ListState, Padding, Paragraph};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Search,
    Glossary,
    Bookmarks,
}

/// One row: up to two lines of text and the lesson it opens.
struct Row {
    lines: Vec<Line<'static>>,
    lesson: String,
}

pub struct FinderView {
    pub kind: Kind,
    query: String,
    selected: usize,
    /// The glossary's terms, or why they couldn't be loaded.
    glossary: Result<Vec<Term>, String>,
    /// Bookmarked lessons (in course order) with their notes.
    bookmarks: Vec<(String, String)>,
}

impl FinderView {
    pub fn new(kind: Kind, course: &Course) -> Self {
        let glossary = if kind == Kind::Glossary { glossary::load(course) } else { Ok(Vec::new()) };
        FinderView { kind, query: String::new(), selected: 0, glossary, bookmarks: Vec::new() }
    }

    /// The bookmarked lessons as they are now.
    pub fn bookmarks(course: &Course, store: &Store) -> Self {
        let bookmarks = course
            .lessons()
            .filter(|l| store.is_bookmarked(&l.id))
            .map(|l| (l.id.clone(), store.note(&l.id).to_string()))
            .collect();
        FinderView { bookmarks, ..FinderView::new(Kind::Bookmarks, course) }
    }

    fn rows(&self, course: &Course, width: usize) -> Vec<Row> {
        let lesson_name = |id: &str| course.lesson(id).map(|l| format!("{} {}", l.number, l.title)).unwrap_or_default();
        match self.kind {
            Kind::Search => search::search(course, &self.query)
                .into_iter()
                .map(|hit| {
                    let place = match hit.place {
                        Place::Title => "in the title".to_string(),
                        Place::Text => "in the lesson".to_string(),
                        Place::Problem(i) => format!("in practice question {}", i + 1),
                    };
                    let snippet: String = hit.snippet.chars().take(width.saturating_sub(6)).collect();
                    Row {
                        lines: vec![
                            Line::from(vec![
                                Span::styled(
                                    lesson_name(&hit.lesson),
                                    Style::new().fg(theme::HEADING).add_modifier(Modifier::BOLD),
                                ),
                                Span::styled(format!("  {place}"), theme::dim()),
                            ]),
                            Line::from(Span::styled(format!("   {snippet}"), Style::new().fg(theme::TEXT))),
                        ],
                        lesson: hit.lesson,
                    }
                })
                .collect(),
            Kind::Bookmarks => {
                let q = self.query.trim().to_lowercase();
                self.bookmarks
                    .iter()
                    .filter(|(id, note)| {
                        q.is_empty() || lesson_name(id).to_lowercase().contains(&q) || note.to_lowercase().contains(&q)
                    })
                    .map(|(id, note)| {
                        let first: String = note.lines().next().unwrap_or("").chars().take(width.saturating_sub(6)).collect();
                        let more = if note.lines().count() > 1 { " …" } else { "" };
                        Row {
                            lines: vec![
                                Line::from(vec![
                                    Span::styled("★ ", Style::new().fg(theme::HEADING)),
                                    Span::styled(lesson_name(id), Style::new().fg(theme::HEADING).add_modifier(Modifier::BOLD)),
                                ]),
                                if note.is_empty() {
                                    Line::from(Span::styled("   no note — press e in the lesson to add one", theme::dim()))
                                } else {
                                    Line::from(Span::styled(format!("   {first}{more}"), Style::new().fg(theme::TEXT)))
                                },
                            ],
                            lesson: id.clone(),
                        }
                    })
                    .collect()
            }
            Kind::Glossary => {
                let q = self.query.trim().to_lowercase();
                self.glossary
                    .as_deref()
                    .unwrap_or_default()
                    .iter()
                    .filter(|t| q.is_empty() || t.term.to_lowercase().contains(&q) || t.definition.to_lowercase().contains(&q))
                    .map(|t| {
                        let definition: String = t.definition.chars().take(width.saturating_sub(6)).collect();
                        Row {
                            lines: vec![
                                Line::from(vec![
                                    Span::styled(t.term.clone(), Style::new().fg(theme::HEADING).add_modifier(Modifier::BOLD)),
                                    Span::styled(format!("  → {}", lesson_name(&t.lesson)), theme::dim()),
                                ]),
                                Line::from(Span::styled(format!("   {definition}"), Style::new().fg(theme::TEXT))),
                            ],
                            lesson: t.lesson.clone(),
                        }
                    })
                    .collect()
            }
        }
    }

    /// Pasted text becomes (part of) the query.
    pub fn paste(&mut self, text: &str) {
        self.query.push_str(&super::clipboard::single_line(text));
        self.selected = 0;
    }

    pub fn on_key(&mut self, key: KeyEvent, course: &Course) -> Action {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => return Action::Back,
            KeyCode::Enter => {
                if let Some(row) = self.rows(course, 80).into_iter().nth(self.selected) {
                    return Action::OpenLesson(row.lesson);
                }
            }
            KeyCode::Up => self.selected = self.selected.saturating_sub(1),
            KeyCode::Down => self.selected += 1,
            KeyCode::PageUp => self.selected = self.selected.saturating_sub(8),
            KeyCode::PageDown => self.selected += 8,
            KeyCode::Backspace => {
                self.query.pop();
                self.selected = 0;
            }
            KeyCode::Char('u') if ctrl => {
                self.query.clear();
                self.selected = 0;
            }
            KeyCode::Char(c) if !ctrl => {
                self.query.push(c);
                self.selected = 0;
            }
            _ => {}
        }
        Action::None
    }

    pub fn draw(&mut self, f: &mut Frame, area: Rect, course: &Course) {
        let [input, list, foot] =
            Layout::vertical([Constraint::Length(3), Constraint::Min(4), Constraint::Length(1)]).areas(area);
        let (title, empty_hint) = match self.kind {
            Kind::Search => (" Search lessons and questions ", "Type a word or two, e.g. gradient descent"),
            Kind::Glossary => (" Glossary — type to filter ", "No term or definition matches that"),
            Kind::Bookmarks => (" Bookmarks — type to filter ", "No bookmarks match that"),
        };
        f.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled("› ", Style::new().fg(theme::ACCENT)),
                Span::styled(self.query.clone(), Style::new().fg(Color::White).add_modifier(Modifier::BOLD)),
                Span::styled("█", Style::new().fg(theme::ACCENT)),
            ]))
            .block(Block::bordered().title(Span::styled(title, theme::title())).border_style(Style::new().fg(theme::ACCENT))),
            input,
        );

        let rows = self.rows(course, list.width as usize);
        if !rows.is_empty() {
            self.selected = self.selected.min(rows.len() - 1);
        }
        let count = match (self.kind, rows.len()) {
            (Kind::Search, n) if self.query.trim().is_empty() => format!(" {n} "),
            (_, 1) => " 1 result ".to_string(),
            (_, n) => format!(" {n} results "),
        };
        let block =
            Block::bordered().title(Span::styled(count, theme::dim())).border_style(theme::dim()).padding(Padding::horizontal(1));
        if rows.is_empty() {
            let hint = match (&self.glossary, self.kind) {
                (Err(e), _) => format!("The glossary couldn't be loaded: {e}"),
                (_, Kind::Search) if !self.query.trim().is_empty() => "No lesson contains all of those words".to_string(),
                (_, Kind::Bookmarks) if self.bookmarks.is_empty() => {
                    "No bookmarks yet — press m in a lesson to bookmark it".to_string()
                }
                _ => empty_hint.to_string(),
            };
            f.render_widget(Paragraph::new(Span::styled(hint, theme::dim())).block(block), list);
        } else {
            let inner = block.inner(list);
            let heights: Vec<usize> = rows.iter().map(|r| r.lines.len()).collect();
            let lessons: Vec<String> = rows.iter().map(|r| r.lesson.clone()).collect();
            let items: Vec<ListItem> = rows.into_iter().map(|r| ListItem::new(r.lines)).collect();
            let mut state = ListState::default().with_selected(Some(self.selected));
            f.render_stateful_widget(
                List::new(items).block(block).highlight_style(Style::new().bg(Color::DarkGray)).highlight_symbol("▸"),
                list,
                &mut state,
            );
            super::hits::list_rows(inner, state.offset(), heights, |i| {
                super::hits::Click::Do(Action::OpenLesson(lessons[i].clone()))
            });
        }
        f.render_widget(
            Paragraph::new(Span::styled(" type to filter · ↑↓ choose · Enter open the lesson · Esc back", theme::dim())),
            foot,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::testkit::{app, key, screen};

    fn typed(app: &mut crate::ui::App, text: &str) {
        for c in text.chars() {
            app.on_key(key(KeyCode::Char(c)));
        }
    }

    #[test]
    fn search_from_the_course_map_opens_the_lesson() {
        let mut app = app("finder-search");
        app.on_key(key(KeyCode::Char('/')));
        let s = screen(&mut app, 100, 30);
        assert!(s.contains("Search lessons") && s.contains("gradient descent"), "{s}");
        typed(&mut app, "eigenvector");
        let s = screen(&mut app, 100, 30);
        assert!(s.contains("Eigenvalues, eigenvectors") && s.contains("results"), "{s}");
        app.on_key(key(KeyCode::Enter));
        let s = screen(&mut app, 100, 30);
        assert!(s.contains("Eigenvalues, eigenvectors and dimensionality reduction"), "the lesson opened: {s}");
        // Esc returns to the search, then to the course map
        app.on_key(key(KeyCode::Esc));
        assert!(screen(&mut app, 100, 30).contains("Search lessons"));
        typed(&mut app, " zzzz");
        assert!(screen(&mut app, 100, 30).contains("No lesson contains all of those words"));
        app.on_key(key(KeyCode::Esc));
        assert!(screen(&mut app, 100, 30).contains("ML ACADEMY"));
        let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
    }

    #[test]
    fn glossary_filters_and_links_to_lessons() {
        let mut app = app("finder-glossary");
        app.on_key(key(KeyCode::Char('g')));
        let s = screen(&mut app, 100, 30);
        let terms = crate::curriculum::glossary::load(&app.course).unwrap().len();
        assert!(s.contains("Glossary") && s.contains(&format!("{terms} results")) && s.contains("activation function"), "{s}");
        typed(&mut app, "softmax");
        let s = screen(&mut app, 100, 30);
        assert!(s.contains("1 result") && s.contains("→ 5.2.2"), "{s}");
        app.on_key(key(KeyCode::Backspace));
        app.on_key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL));
        typed(&mut app, "logit");
        app.on_key(key(KeyCode::Enter));
        assert!(screen(&mut app, 100, 30).contains("The sigmoid function: from scores to probabilities"));
        let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
    }

    #[test]
    fn bookmarks_list_opens_the_lesson() {
        let mut app = app("finder-bookmarks");
        app.on_key(key(KeyCode::Char('m')));
        assert!(screen(&mut app, 100, 30).contains("No bookmarks yet"));
        app.on_key(key(KeyCode::Esc));

        let lessons: Vec<String> = app.course.lessons().map(|l| l.id.clone()).collect();
        app.store.toggle_bookmark(&lessons[5]);
        app.store.toggle_bookmark(&lessons[2]);
        app.store.set_note(&lessons[5], "come back to this\nsecond line");
        assert!(screen(&mut app, 100, 30).contains("★"), "the course map marks bookmarked lessons");
        app.on_key(key(KeyCode::Char('m')));
        let s = screen(&mut app, 100, 30);
        assert!(s.contains("2 results") && s.contains("come back to this …") && s.contains("no note"), "{s}");
        // course order, so the first is lessons[2]
        assert!(s.find(&app.course.lesson(&lessons[2]).unwrap().title).unwrap() < s.find("come back").unwrap());
        typed(&mut app, "come back");
        assert!(screen(&mut app, 100, 30).contains("1 result"));
        app.on_key(key(KeyCode::Enter));
        assert!(screen(&mut app, 100, 30).contains(&app.course.lesson(&lessons[5]).unwrap().title));
        let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
    }

    #[test]
    fn pasting_into_the_search_box() {
        let mut app = app("finder-paste");
        app.on_key(key(KeyCode::Char('/')));
        app.paste("eigen\nvector");
        assert!(screen(&mut app, 100, 30).contains("› eigen vector"));
        let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
    }
}
