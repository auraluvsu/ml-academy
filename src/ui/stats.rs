//! The statistics screen: streak, activity over the last two weeks, time
//! spent, accuracy by module and the lessons that most need another look.

use super::{Action, theme};
use crate::curriculum::Course;
use crate::progress::{self, DayActivity, Store};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, List, ListItem, ListState, Padding, Paragraph};

/// Days shown in the activity chart.
pub const CHART_DAYS: usize = 14;
/// A lesson needs this many answers before its accuracy is judged.
pub const MIN_ANSWERS: u32 = 3;

#[derive(Debug, Clone, PartialEq)]
pub struct Weak {
    pub lesson: String,
    pub accuracy: f64,
    pub answers: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    /// Consecutive active days up to today (or up to yesterday, if nothing
    /// has happened yet today).
    pub streak: usize,
    /// Oldest first; the last entry is today.
    pub recent: Vec<(String, DayActivity)>,
    pub seconds_total: u64,
    pub seconds_week: u64,
    pub answers: u32,
    pub correct: u32,
    /// (module number, title, correct, answers) for each module.
    pub modules: Vec<(usize, &'static str, u32, u32)>,
    /// Lessons with the lowest accuracy (at least `MIN_ANSWERS` answers), worst first.
    pub weakest: Vec<Weak>,
}

pub fn summarize(course: &Course, store: &Store, now: u64) -> Summary {
    let days = &store.data.days;
    let day = |back: usize| progress::date_of(now.saturating_sub(back as u64 * 86_400));
    let active = |back: usize| days.get(&day(back)).is_some_and(DayActivity::is_active);
    let start = usize::from(!active(0));
    let streak = (start..).take_while(|&b| active(b)).count();
    let recent = (0..CHART_DAYS).rev().map(|b| (day(b), days.get(&day(b)).cloned().unwrap_or_default())).collect();
    let week: Vec<String> = (0..7).map(day).collect();
    let seconds_week = week.iter().filter_map(|d| days.get(d)).map(|d| d.seconds as u64).sum();
    let seconds_total = days.values().map(|d| d.seconds as u64).sum();

    let modules = course
        .modules
        .iter()
        .map(|m| {
            let (mut correct, mut answers) = (0, 0);
            for l in m.chapters.iter().flat_map(|c| &c.lessons) {
                if let Some(p) = store.lesson(&l.id) {
                    correct += p.correct;
                    answers += p.answers;
                }
            }
            (m.number, m.title, correct, answers)
        })
        .collect::<Vec<_>>();
    let answers = modules.iter().map(|m| m.3).sum();
    let correct = modules.iter().map(|m| m.2).sum();

    let mut weakest: Vec<Weak> = course
        .lessons()
        .filter_map(|l| store.lesson(&l.id).map(|p| (l, p)))
        .filter(|(_, p)| p.answers >= MIN_ANSWERS)
        .map(|(l, p)| Weak { lesson: l.id.clone(), accuracy: p.correct as f64 / p.answers as f64, answers: p.answers })
        .filter(|w| w.accuracy < 1.0)
        .collect();
    weakest.sort_by(|a, b| a.accuracy.total_cmp(&b.accuracy).then(b.answers.cmp(&a.answers)));
    weakest.truncate(5);

    Summary { streak, recent, seconds_total, seconds_week, answers, correct, modules, weakest }
}

/// "1 h 05 min", "12 min", "under a minute".
pub fn duration(seconds: u64) -> String {
    match seconds / 60 {
        0 => "under a minute".into(),
        m if m < 60 => format!("{m} min"),
        m => format!("{} h {:02} min", m / 60, m % 60),
    }
}

fn percent(correct: u32, answers: u32) -> String {
    if answers == 0 { "—".into() } else { format!("{:.0}%", 100.0 * correct as f64 / answers as f64) }
}

pub struct StatsView {
    selected: usize,
}

impl Default for StatsView {
    fn default() -> Self {
        Self::new()
    }
}

impl StatsView {
    pub fn new() -> Self {
        StatsView { selected: 0 }
    }

    pub fn on_key(&mut self, key: KeyEvent, course: &Course, store: &Store) -> Action {
        let weakest = summarize(course, store, progress::now()).weakest;
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') | KeyCode::Left => return Action::Back,
            KeyCode::Char('?') => return Action::Help,
            KeyCode::Up | KeyCode::Char('k') => self.selected = self.selected.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => self.selected = (self.selected + 1).min(weakest.len().saturating_sub(1)),
            KeyCode::Enter | KeyCode::Right => {
                if let Some(w) = weakest.get(self.selected) {
                    return Action::OpenLesson(w.lesson.clone());
                }
            }
            _ => {}
        }
        Action::None
    }

    pub fn draw(&mut self, f: &mut Frame, area: Rect, course: &Course, store: &Store) {
        let s = summarize(course, store, progress::now());
        let [head, chart, bottom, foot] =
            Layout::vertical([Constraint::Length(4), Constraint::Length(10), Constraint::Min(8), Constraint::Length(1)])
                .areas(area);

        let big = Style::new().fg(theme::ACCENT).add_modifier(Modifier::BOLD);
        let streak = match s.streak {
            0 => "no streak yet — practise today to start one".to_string(),
            1 => "1 day".to_string(),
            n => format!("{n} days in a row"),
        };
        f.render_widget(
            Paragraph::new(vec![
                Line::from(vec![Span::styled(" Streak  ", theme::dim()), Span::styled(streak, big)]),
                Line::from(vec![
                    Span::styled(" Time    ", theme::dim()),
                    Span::styled(duration(s.seconds_week), big),
                    Span::styled(" this week · ", theme::dim()),
                    Span::styled(duration(s.seconds_total), Style::new().fg(Color::White)),
                    Span::styled(" in all", theme::dim()),
                ]),
                Line::from(vec![
                    Span::styled(" Answers ", theme::dim()),
                    Span::styled(format!("{}", s.answers), big),
                    Span::styled(" given, ", theme::dim()),
                    Span::styled(percent(s.correct, s.answers), big),
                    Span::styled(" right", theme::dim()),
                ]),
            ])
            .block(Block::default().title(Span::styled(" Your statistics ", theme::selected()))),
            head,
        );

        // problems solved per day, as vertical bars
        let inner_h = chart.height.saturating_sub(3) as usize; // border and the date row
        let max = s.recent.iter().map(|(_, d)| d.solved).max().unwrap_or(0).max(1);
        let col = 5usize;
        let mut rows: Vec<Line> = Vec::new();
        for level in (1..=inner_h).rev() {
            let mut spans = vec![Span::raw(" ")];
            for (_, d) in &s.recent {
                let filled = (d.solved as usize * inner_h).div_ceil(max as usize);
                let cell = if d.solved > 0 && filled >= level { "███ " } else { "    " };
                spans.push(Span::styled(format!("{cell:<col$}"), Style::new().fg(theme::ACCENT)));
            }
            rows.push(Line::from(spans));
        }
        let mut labels = vec![Span::raw(" ")];
        for (date, d) in &s.recent {
            let text = if d.solved > 0 { format!("{:<col$}", d.solved) } else { format!("{:<col$}", &date[8..]) };
            labels.push(Span::styled(text, if d.solved > 0 { Style::new().fg(Color::White) } else { theme::dim() }));
        }
        rows.push(Line::from(labels));
        f.render_widget(
            Paragraph::new(rows).block(
                Block::bordered()
                    .title(Span::styled(
                        format!(" Problems solved, last {CHART_DAYS} days (count, or the day of the month) "),
                        theme::dim(),
                    ))
                    .border_style(theme::dim()),
            ),
            chart,
        );

        let [modules, weak] = Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)]).areas(bottom);
        let width = modules.width.saturating_sub(4) as usize;
        let module_lines: Vec<Line> = s
            .modules
            .iter()
            .map(|(n, title, correct, answers)| {
                let pct = percent(*correct, *answers);
                let title: String = title.chars().take(width.saturating_sub(16)).collect();
                Line::from(vec![
                    Span::styled(format!("{n} "), Style::new().fg(theme::HEADING)),
                    Span::raw(format!("{title:<w$}", w = width.saturating_sub(16))),
                    Span::styled(format!("{pct:>5}"), Style::new().fg(Color::White).add_modifier(Modifier::BOLD)),
                    Span::styled(format!(" of {answers:<4}"), theme::dim()),
                ])
            })
            .collect();
        f.render_widget(
            Paragraph::new(module_lines).block(
                Block::bordered()
                    .title(Span::styled(" Accuracy by module ", theme::dim()))
                    .border_style(theme::dim())
                    .padding(Padding::horizontal(1)),
            ),
            modules,
        );

        let block = Block::bordered()
            .title(Span::styled(" Worth another look ", theme::dim()))
            .border_style(theme::dim())
            .padding(Padding::horizontal(1));
        if s.weakest.is_empty() {
            f.render_widget(
                Paragraph::new(Span::styled(
                    format!("Nothing yet: lessons show up here once you've answered {MIN_ANSWERS} or more of their questions and missed some."),
                    theme::dim(),
                ))
                .wrap(ratatui::widgets::Wrap { trim: true })
                .block(block),
                weak,
            );
        } else {
            self.selected = self.selected.min(s.weakest.len() - 1);
            let items: Vec<ListItem> = s
                .weakest
                .iter()
                .map(|w| {
                    let l = course.lesson(&w.lesson).expect("a real lesson");
                    ListItem::new(vec![
                        Line::from(Span::styled(format!("{} {}", l.number, l.title), Style::new().fg(theme::HEADING))),
                        // (not dim: it must stay readable on the highlight)
                        Line::from(Span::styled(
                            format!("   {:.0}% right over {} answers", 100.0 * w.accuracy, w.answers),
                            Style::new().fg(theme::TEXT),
                        )),
                    ])
                })
                .collect();
            let inner = block.inner(weak);
            let lessons: Vec<String> = s.weakest.iter().map(|w| w.lesson.clone()).collect();
            let mut state = ListState::default().with_selected(Some(self.selected));
            f.render_stateful_widget(
                List::new(items).block(block).highlight_style(Style::new().bg(Color::DarkGray)).highlight_symbol("▸"),
                weak,
                &mut state,
            );
            super::hits::list_rows(inner, state.offset(), vec![2; lessons.len()], |i| {
                super::hits::Click::Do(Action::OpenLesson(lessons[i].clone()))
            });
        }
        f.render_widget(
            Paragraph::new(Span::styled(
                " ↑↓ choose a lesson · Enter open it · Esc back   (days are counted in UTC)",
                theme::dim(),
            )),
            foot,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::testkit::{app, key, screen, temp_store};

    const DAY: u64 = 86_400;
    /// 2025-01-10, noon UTC.
    const NOW: u64 = 1_736_510_400;

    #[test]
    fn streaks_time_and_weakest_lessons() {
        let course = Course::load().unwrap();
        let mut store = temp_store("stats");
        let active = DayActivity { answers: 3, correct: 2, solved: 1, seconds: 600, ..Default::default() };
        // active on the 7th, 8th and 9th, not yet today (the 10th); also the 1st
        for back in [1, 2, 3, 9] {
            store.data.days.insert(progress::date_of(NOW - back * DAY), active.clone());
        }
        let s = summarize(&course, &store, NOW);
        assert_eq!(s.streak, 3, "today hasn't broken the streak yet");
        assert_eq!(s.recent.len(), CHART_DAYS);
        assert_eq!(s.recent.last().unwrap().0, "2025-01-10");
        assert_eq!(s.seconds_week, 1800);
        assert_eq!(s.seconds_total, 2400);
        store.data.days.insert(progress::date_of(NOW), DayActivity { seconds: 30, ..Default::default() });
        assert_eq!(summarize(&course, &store, NOW).streak, 3, "half a minute isn't a day's practice");
        store.data.days.insert(progress::date_of(NOW), active);
        assert_eq!(summarize(&course, &store, NOW).streak, 4);

        let ids: Vec<String> = course.lessons().map(|l| l.id.clone()).collect();
        for (id, answers, correct) in [(&ids[0], 10, 4), (&ids[1], 4, 3), (&ids[2], 2, 0), (&ids[3], 5, 5)] {
            let p = store.data.lessons.entry(id.clone()).or_default();
            p.answers = answers;
            p.correct = correct;
        }
        let s = summarize(&course, &store, NOW);
        let weak: Vec<&str> = s.weakest.iter().map(|w| w.lesson.as_str()).collect();
        assert_eq!(weak, vec![ids[0].as_str(), ids[1].as_str()], "too few answers and perfect lessons are left out");
        assert_eq!((s.answers, s.correct), (21, 12));
        assert_eq!(s.modules[0].2, 12);
        let _ = std::fs::remove_dir_all(store.path.parent().unwrap());
    }

    #[test]
    fn durations() {
        assert_eq!(duration(5), "under a minute");
        assert_eq!(duration(12 * 60 + 30), "12 min");
        assert_eq!(duration(3900), "1 h 05 min");
    }

    #[test]
    fn the_screen_opens_from_the_course_map() {
        let mut app = app("stats-screen");
        app.on_key(key(KeyCode::Char('s')));
        let s = screen(&mut app, 100, 34);
        assert!(s.contains("Your statistics") && s.contains("no streak yet") && s.contains("Accuracy by module"), "{s}");
        assert!(s.contains("Nothing yet"), "{s}");

        let id = app.course.lessons().nth(4).unwrap().id.clone();
        let p = app.store.data.lessons.entry(id.clone()).or_default();
        p.answers = 6;
        p.correct = 2;
        let s = screen(&mut app, 100, 34);
        assert!(s.contains("33% right over 6 answers"), "{s}");
        app.on_key(key(KeyCode::Enter));
        assert!(screen(&mut app, 100, 34).contains(&app.course.lesson(&id).unwrap().title));
        let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
    }
}
