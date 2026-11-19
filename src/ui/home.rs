//! The course map: modules on the left, the selected module's lessons and
//! labs on the right, overall progress along the bottom.

use super::{Action, hits, markdown, theme};
use crate::curriculum::Course;
use crate::labs;
use crate::progress::Store;
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Gauge, List, ListItem, ListState, Paragraph, Wrap};

#[derive(Debug, Clone, PartialEq)]
enum Entry {
    Chapter(String),
    Lesson(String),
    Lab(String),
    /// The module's end-of-module exam.
    Exam,
}

pub struct Home {
    module: usize,
    /// Selected entry index for each module.
    selected: Vec<usize>,
    focus_entries: bool,
}

fn entries(course: &Course, module: usize) -> Vec<Entry> {
    let mut out = Vec::new();
    for (ci, ch) in course.modules[module].chapters.iter().enumerate() {
        out.push(Entry::Chapter(format!("{}.{}  {}", module + 1, ci + 1, ch.title)));
        out.extend(ch.lessons.iter().map(|l| Entry::Lesson(l.id.clone())));
        out.extend(ch.labs.iter().map(|l| Entry::Lab(l.clone())));
    }
    if course.modules[module].chapters.iter().flat_map(|c| &c.lessons).any(|l| !l.problems.is_empty()) {
        out.push(Entry::Chapter("Exam".into()));
        out.push(Entry::Exam);
    }
    out
}

/// How many problems are due for review, on the course map.
fn review_line(course: &Course, store: &Store) -> Line<'static> {
    let today = crate::progress::day_number();
    let due = store.due_reviews(course, today).len();
    let (text, style) = match (due, store.next_review_day(today)) {
        (0, None) => (" ↻ Review: problems you practise join your review queue".to_string(), theme::dim()),
        (0, Some(day)) if day == today + 1 => (" ↻ Review: nothing due today · next tomorrow".to_string(), theme::dim()),
        (0, Some(day)) => (format!(" ↻ Review: nothing due today · next in {} days", day - today), theme::dim()),
        (1, _) => (" ↻ Review: 1 problem due today — press r".to_string(), Style::new().fg(theme::HEADING)),
        (n, _) => (format!(" ↻ Review: {n} problems due today — press r"), Style::new().fg(theme::HEADING)),
    };
    Line::from(Span::styled(text, style))
}

fn first_selectable(list: &[Entry]) -> usize {
    list.iter().position(|e| !matches!(e, Entry::Chapter(_))).unwrap_or(0)
}

impl Home {
    pub fn new(course: &Course, last_lesson: Option<&str>) -> Self {
        let selected = (0..course.modules.len()).map(|m| first_selectable(&entries(course, m))).collect();
        let mut home = Home { module: 0, selected, focus_entries: false };
        if let Some(id) = last_lesson {
            home.select_lesson(course, id);
        }
        home
    }

    /// Move the cursor onto a lesson (used for "continue" and next/previous).
    pub fn select_lesson(&mut self, course: &Course, id: &str) {
        for m in 0..course.modules.len() {
            if let Some(i) = entries(course, m).iter().position(|e| *e == Entry::Lesson(id.to_string())) {
                self.module = m;
                self.selected[m] = i;
            }
        }
    }

    fn move_entry(&mut self, course: &Course, dir: i32) {
        let list = entries(course, self.module);
        let mut i = self.selected[self.module] as i32;
        loop {
            i += dir;
            if i < 0 || i >= list.len() as i32 {
                return;
            }
            if !matches!(list[i as usize], Entry::Chapter(_)) {
                self.selected[self.module] = i as usize;
                return;
            }
        }
    }

    pub fn on_key(&mut self, key: KeyEvent, course: &Course) -> Action {
        let modules = course.modules.len();
        match key.code {
            KeyCode::Char('/') => return Action::OpenSearch,
            KeyCode::Char('m') => return Action::OpenBookmarks,
            KeyCode::Char('s') => return Action::OpenStats,
            KeyCode::Char('o') => return Action::OpenSettings,
            KeyCode::Char('r') => return Action::OpenReview,
            KeyCode::Char('g') => return Action::OpenGlossary,
            KeyCode::Char('q') => return Action::Quit,
            KeyCode::Char('?') => return Action::Help,
            KeyCode::Char('x') => return Action::ExportProgress,
            KeyCode::Char('i') => return Action::ImportProgress,
            KeyCode::Char('c') => {
                // continue: the first lesson that is not yet complete is found by the caller's store,
                // so here we simply reopen the selected lesson
                if let Some(Entry::Lesson(id)) = entries(course, self.module).get(self.selected[self.module]) {
                    return Action::OpenLesson(id.clone());
                }
            }
            KeyCode::Up | KeyCode::Char('k') => {
                if self.focus_entries {
                    self.move_entry(course, -1)
                } else {
                    self.module = (self.module + modules - 1) % modules
                }
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if self.focus_entries {
                    self.move_entry(course, 1)
                } else {
                    self.module = (self.module + 1) % modules
                }
            }
            KeyCode::Left | KeyCode::Char('h') | KeyCode::Esc => self.focus_entries = false,
            KeyCode::Tab => self.focus_entries = !self.focus_entries,
            KeyCode::Char(c @ '1'..='9') => {
                let m = c as usize - '1' as usize;
                if m < modules {
                    self.module = m;
                }
            }
            KeyCode::Right | KeyCode::Char('l') | KeyCode::Enter => {
                if !self.focus_entries {
                    self.focus_entries = true;
                } else {
                    match entries(course, self.module).get(self.selected[self.module]) {
                        Some(Entry::Lesson(id)) => return Action::OpenLesson(id.clone()),
                        Some(Entry::Lab(id)) => return Action::OpenLab(id.clone()),
                        Some(Entry::Exam) => return Action::OpenExam(self.module),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        Action::None
    }

    pub fn draw(&mut self, f: &mut Frame, area: Rect, course: &Course, store: &Store, total_missions: usize) {
        let [head, body, gauge, foot] =
            Layout::vertical([Constraint::Length(4), Constraint::Min(8), Constraint::Length(3), Constraint::Length(1)])
                .areas(area);
        f.render_widget(
            Paragraph::new(vec![
                Line::from(vec![
                    Span::styled(" ML ACADEMY ", theme::selected()),
                    Span::styled("  from GCSE maths to neural networks, built from scratch", theme::title()),
                ]),
                Line::from(Span::styled(
                    " Read, practise, experiment.   / search · g glossary · m bookmarks · s stats · o settings",
                    theme::dim(),
                )),
                review_line(course, store),
            ])
            .block(Block::default().padding(ratatui::widgets::Padding::top(1))),
            head,
        );

        let [left, right] = Layout::horizontal([Constraint::Length(44), Constraint::Min(30)]).areas(body);

        // ---- modules
        let module_items: Vec<ListItem> = course
            .modules
            .iter()
            .map(|m| {
                let lessons: Vec<_> = m.chapters.iter().flat_map(|c| &c.lessons).collect();
                let complete = lessons.iter().filter(|l| store.lesson_complete(l)).count();
                let pct = if lessons.is_empty() { 0 } else { complete * 100 / lessons.len() };
                let title: String = m.title.chars().take(30).collect();
                ListItem::new(Line::from(vec![
                    Span::styled(format!(" {} ", m.number), Style::new().fg(theme::HEADING).add_modifier(Modifier::BOLD)),
                    Span::raw(format!("{title:<31}")),
                    Span::styled(format!("{pct:>3}%"), if pct == 100 { Style::new().fg(theme::GOOD) } else { theme::dim() }),
                    // the mastery badge for a passed exam
                    if store.exam_passed(m.number) {
                        Span::styled(" ★", Style::new().fg(theme::GOOD).add_modifier(Modifier::BOLD))
                    } else {
                        Span::raw("")
                    },
                ]))
            })
            .collect();
        let mut state = ListState::default().with_selected(Some(self.module));
        let module_border = if self.focus_entries { theme::dim() } else { theme::accent() };
        let module_count = module_items.len();
        f.render_stateful_widget(
            List::new(module_items)
                .block(Block::bordered().title(" Modules ").border_style(module_border))
                .highlight_style(if self.focus_entries { theme::bold() } else { theme::selected() }),
            left,
            &mut state,
        );
        // a click on a module shows it (the digit keys do the same)
        hits::list_rows(Block::bordered().inner(left), state.offset(), vec![1; module_count], |i| {
            hits::Click::Keys(vec![KeyEvent::from(KeyCode::Char(char::from(b'1' + i as u8)))])
        });

        // ---- entries of the selected module
        let module = &course.modules[self.module];
        let list = entries(course, self.module);
        let blurb = markdown::render(module.blurb, right.width.saturating_sub(4) as usize);
        let blurb_h = blurb.len() as u16;
        let entry_border = if self.focus_entries { theme::accent() } else { theme::dim() };
        let block = Block::bordered().title(format!(" Module {} · {} ", module.number, module.title)).border_style(entry_border);
        let inner = block.inner(right);
        f.render_widget(block, right);
        let [blurb_area, list_area, detail_area] =
            Layout::vertical([Constraint::Length(blurb_h + 1), Constraint::Min(3), Constraint::Length(3)]).areas(inner);
        f.render_widget(Paragraph::new(blurb), blurb_area);

        let width = list_area.width as usize;
        let items: Vec<ListItem> = list
            .iter()
            .map(|e| match e {
                Entry::Chapter(title) => ListItem::new(Line::from(Span::styled(
                    format!("─ {title} "),
                    Style::new().fg(theme::HEADING).add_modifier(Modifier::BOLD),
                ))),
                Entry::Lesson(id) => {
                    let l = course.lesson(id).expect("entry refers to a real lesson");
                    let p = store.lesson(id);
                    let solved = store.solved_in(l);
                    let (icon, style) = if store.lesson_complete(l) {
                        ("✔", Style::new().fg(theme::GOOD))
                    } else if p.is_some_and(|p| p.read || !p.solved.is_empty()) {
                        ("◐", Style::new().fg(theme::HEADING))
                    } else {
                        ("○", theme::dim())
                    };
                    let score = format!("{solved}/{}", l.problems.len());
                    let star = if p.is_some_and(|p| p.bookmarked) { "★ " } else { "" };
                    let name = format!("{star}{} {}", l.number, l.title);
                    let name: String = name.chars().take(width.saturating_sub(score.len() + 8)).collect();
                    let pad = width.saturating_sub(name.chars().count() + score.len() + 7);
                    ListItem::new(Line::from(vec![
                        Span::styled(format!("  {icon} "), style),
                        Span::raw(name),
                        Span::raw(" ".repeat(pad)),
                        Span::styled(score, style),
                    ]))
                }
                Entry::Exam => {
                    let exam = store.exam(module.number);
                    let passed = exam.is_some_and(|e| e.passed());
                    let score = match exam {
                        Some(e) => format!("best {}%{}", e.best, if passed { " ★" } else { "" }),
                        None => "not taken".into(),
                    };
                    let name = format!("Module {} exam", module.number);
                    let pad = width.saturating_sub(name.chars().count() + score.chars().count() + 7);
                    let style = if passed { Style::new().fg(theme::GOOD) } else { Style::new().fg(theme::HEADING) };
                    ListItem::new(Line::from(vec![
                        Span::styled(if passed { "  ★ " } else { "  ◆ " }, style),
                        Span::styled(name, style),
                        Span::raw(" ".repeat(pad)),
                        Span::styled(score, style),
                    ]))
                }
                Entry::Lab(id) => {
                    let info = labs::info(id);
                    let title = info.map(|i| i.title).unwrap_or("?");
                    let total = labs::create(id).map(|l| l.missions().len()).unwrap_or(0);
                    let done = store.data.labs.get(id).map(|l| l.missions.len()).unwrap_or(0);
                    let score = format!("{done}/{total} missions");
                    let name = format!("Lab · {title}");
                    let pad = width.saturating_sub(name.chars().count() + score.len() + 7);
                    let style =
                        if done >= total && total > 0 { Style::new().fg(theme::GOOD) } else { Style::new().fg(theme::LAB) };
                    ListItem::new(Line::from(vec![
                        Span::styled("  ⚗ ", style),
                        Span::styled(name, style),
                        Span::raw(" ".repeat(pad)),
                        Span::styled(score, style),
                    ]))
                }
            })
            .collect();
        let mut entry_state = ListState::default().with_selected(Some(self.selected[self.module]));
        f.render_stateful_widget(
            List::new(items).highlight_style(if self.focus_entries { theme::selected() } else { theme::bold() }),
            list_area,
            &mut entry_state,
        );
        // a click on a lesson, lab or exam opens it
        let module_index = self.module;
        let mut opens = Vec::new();
        for e in &list {
            opens.push(match e {
                Entry::Lesson(id) => Some(Action::OpenLesson(id.clone())),
                Entry::Lab(id) => Some(Action::OpenLab(id.clone())),
                Entry::Exam => Some(Action::OpenExam(module_index)),
                Entry::Chapter(_) => None,
            });
        }
        for (i, open) in opens.into_iter().enumerate() {
            if let Some(action) = open {
                let row = i.checked_sub(entry_state.offset()).map(|r| list_area.y + r as u16);
                if let Some(y) = row.filter(|y| *y < list_area.bottom()) {
                    hits::add(Rect::new(list_area.x, y, list_area.width, 1), hits::Click::Do(action));
                }
            }
        }

        // ---- detail line for the highlighted entry
        let detail = match list.get(self.selected[self.module]) {
            Some(Entry::Lesson(id)) => {
                let l = course.lesson(id).expect("entry refers to a real lesson");
                match store.lesson(id) {
                    Some(p) => format!(
                        "{} · {} problems · best session {}/{} · {} session(s) · {} solved",
                        if p.read { "read ✔" } else { "not finished reading" },
                        l.problems.len(),
                        crate::engine::answer::fmt_num(p.best_session()),
                        l.problems.len(),
                        p.attempts,
                        store.solved_in(l)
                    ),
                    None => format!("Not started · {} practice problems with hints and worked solutions", l.problems.len()),
                }
            }
            Some(Entry::Lab(id)) => labs::info(id).map(|i| i.blurb.to_string()).unwrap_or_default(),
            Some(Entry::Exam) => {
                let about = format!(
                    "{} mixed questions from every lesson · no hints · one try each · pass mark {}%",
                    crate::ui::exam::QUESTIONS,
                    crate::progress::EXAM_PASS_MARK
                );
                match store.exam(module.number) {
                    Some(e) if e.passed() => format!("Passed ★ · best {}% after {} attempt(s) · {about}", e.best, e.attempts),
                    Some(e) => format!("Best {}% after {} attempt(s) · {about}", e.best, e.attempts),
                    None => format!("Test yourself on the whole module · {about}"),
                }
            }
            _ => String::new(),
        };
        f.render_widget(
            Paragraph::new(detail)
                .wrap(Wrap { trim: true })
                .style(theme::dim())
                .block(Block::default().borders(ratatui::widgets::Borders::TOP).border_style(theme::dim())),
            detail_area,
        );

        // ---- overall progress
        let total_lessons = course.total_lessons();
        let complete = course.lessons().filter(|l| store.lesson_complete(l)).count();
        let (solved, problems) = (store.problems_solved(course), course.total_problems());
        let missions = store.missions_done();
        let ratio = (complete + solved + missions) as f64 / (total_lessons + problems + total_missions).max(1) as f64;
        f.render_widget(
            Gauge::default()
                .block(Block::bordered().title(" Overall progress ").border_style(theme::dim()))
                .gauge_style(Style::new().fg(theme::ACCENT).bg(Color::Black))
                .ratio(ratio.clamp(0.0, 1.0))
                .label(format!(
                    "Lessons {complete}/{total_lessons} · Problems {solved}/{problems} · Missions {missions}/{total_missions}"
                )),
            gauge,
        );
        f.render_widget(
            Paragraph::new(Span::styled(
                " ↑↓ move · → open · ← back · 1-6 module · x export · i import · ? help · q quit",
                theme::dim(),
            )),
            foot,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::testkit::*;
    use super::*;

    #[test]
    fn navigation_skips_chapter_headers_and_opens_entries() {
        let course = Course::load().unwrap();
        let mut home = Home::new(&course, None);
        assert_eq!(home.on_key(key(KeyCode::Enter), &course), Action::None, "first Enter focuses the entry list");
        let first = course.lessons().next().unwrap().id.clone();
        assert_eq!(home.on_key(key(KeyCode::Enter), &course), Action::OpenLesson(first));
        // walking down never lands on a chapter header
        for _ in 0..60 {
            home.on_key(key(KeyCode::Down), &course);
            let list = entries(&course, home.module);
            assert!(!matches!(list[home.selected[home.module]], Entry::Chapter(_)));
        }
        for _ in 0..80 {
            home.on_key(key(KeyCode::Up), &course);
        }
        assert_eq!(home.selected[0], first_selectable(&entries(&course, 0)));
    }

    #[test]
    fn labs_are_reachable_from_the_map() {
        let course = Course::load().unwrap();
        let mut home = Home::new(&course, None);
        home.on_key(key(KeyCode::Char('6')), &course);
        home.on_key(key(KeyCode::Enter), &course);
        let mut opened = Vec::new();
        for _ in 0..40 {
            if let Action::OpenLab(id) = home.on_key(key(KeyCode::Enter), &course)
                && !opened.contains(&id)
            {
                opened.push(id);
            }
            home.on_key(key(KeyCode::Down), &course);
        }
        for lab in ["linreg", "logreg", "mlp"] {
            assert!(opened.iter().any(|l| l == lab), "capstone lab {lab} not reachable: {opened:?}");
        }
    }

    #[test]
    fn every_module_ends_with_its_exam_and_shows_the_badge() {
        let course = Course::load().unwrap();
        let mut home = Home::new(&course, None);
        for m in 0..course.modules.len() {
            home.on_key(key(KeyCode::Char(char::from(b'1' + m as u8))), &course);
            home.focus_entries = true;
            for _ in 0..80 {
                home.on_key(key(KeyCode::Down), &course);
            }
            assert_eq!(home.on_key(key(KeyCode::Enter), &course), Action::OpenExam(m));
            home.focus_entries = false;
        }

        let mut app = app("home-badge");
        let plain = screen(&mut app, 120, 36);
        assert!(!plain.contains("0% ★"));
        app.store.record_exam(1, 90);
        let s = screen(&mut app, 120, 36);
        assert!(s.contains("Foundation GCSE Maths Bridge     0% ★"), "{s}");
        let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
    }

    #[test]
    fn resumes_at_the_last_lesson() {
        let course = Course::load().unwrap();
        let target = course.modules[2].chapters[1].lessons[0].id.clone();
        let mut home = Home::new(&course, Some(&target));
        assert_eq!(home.module, 2);
        home.focus_entries = true;
        assert_eq!(home.on_key(key(KeyCode::Enter), &course), Action::OpenLesson(target));
        assert_eq!(home.on_key(key(KeyCode::Char('q')), &course), Action::Quit);
    }
}
