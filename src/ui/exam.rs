//! End-of-module exams: a mixed set of problems drawn from every lesson in a
//! module, answered without hints or worked solutions, one attempt each, with
//! an optional time limit. A score of `EXAM_PASS_MARK` % or more passes, and a
//! passed module gets a mastery badge on the course map.

use super::practice::question_lines;
use super::{Action, markdown, theme};
use crate::curriculum::{Course, Problem};
use crate::engine::answer::Verdict;
use crate::engine::rng::Rng;
use crate::progress::{EXAM_PASS_MARK, Store};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, List, ListItem, ListState, Padding, Paragraph, Wrap};
use std::time::{Duration, Instant};

/// Questions in an exam (fewer if the module has fewer problems).
pub const QUESTIONS: usize = 12;
/// Time allowed per question when the time limit is on.
pub const SECONDS_PER_QUESTION: u64 = 90;

/// One exam question: a problem from one of the module's lessons.
#[derive(Debug, Clone, PartialEq)]
pub struct Question {
    pub lesson: String,
    pub problem: usize,
}

/// Draw an exam for module `module` (an index into `course.modules`): one
/// problem from each lesson in turn, lessons in a random order, until there
/// are `QUESTIONS`, then shuffled so the lessons are mixed up.
pub fn pick(course: &Course, module: usize, seed: u64) -> Vec<Question> {
    let mut rng = Rng::new(seed);
    let mut pools: Vec<(String, Vec<usize>)> = course.modules[module]
        .chapters
        .iter()
        .flat_map(|c| &c.lessons)
        .filter(|l| !l.problems.is_empty())
        .map(|l| {
            let mut order: Vec<usize> = (0..l.problems.len()).collect();
            rng.shuffle(&mut order);
            (l.id.clone(), order)
        })
        .collect();
    rng.shuffle(&mut pools);
    let mut picked = Vec::new();
    while picked.len() < QUESTIONS && pools.iter().any(|(_, order)| !order.is_empty()) {
        for (lesson, order) in &mut pools {
            if picked.len() < QUESTIONS
                && let Some(problem) = order.pop()
            {
                picked.push(Question { lesson: lesson.clone(), problem });
            }
        }
    }
    rng.shuffle(&mut picked);
    picked
}

/// A whole-number percentage, rounded down so a pass is never rounded up.
pub fn percent(correct: usize, total: usize) -> u32 {
    (correct * 100).checked_div(total).unwrap_or(0) as u32
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Intro,
    Answering,
    Results,
}

pub struct ExamView {
    /// Index into `course.modules`.
    module: usize,
    questions: Vec<Question>,
    /// The problem behind each question, with fresh numbers if it's generated.
    problems: Vec<Problem>,
    phase: Phase,
    timed: bool,
    deadline: Option<Instant>,
    /// Seconds left when the screen was last drawn, to know when to redraw.
    shown_seconds: Option<u64>,
    index: usize,
    part: usize,
    input: String,
    /// What was typed for each part of each question.
    given: Vec<Vec<String>>,
    /// Whether each question was answered correctly (None: not reached).
    outcome: Vec<Option<bool>>,
    /// A note for the current question, such as input that isn't an answer.
    note: Option<String>,
    /// Esc was pressed once mid-exam; a second press abandons it.
    confirm_leave: bool,
    out_of_time: bool,
    /// The question highlighted on the results screen, and how far its
    /// detail is scrolled.
    selected: usize,
    scroll: u16,
    /// A message for the app to show, such as a newly earned badge.
    pub message: Option<String>,
}

impl ExamView {
    /// Whether keys are going into the answer box.
    pub fn typing(&self) -> bool {
        self.phase == Phase::Answering
    }

    pub fn new(course: &Course, module: usize, seed: u64) -> Self {
        let questions = pick(course, module, seed);
        let n = questions.len();
        let problems = questions
            .iter()
            .enumerate()
            .filter_map(|(i, q)| Some(course.lesson(&q.lesson)?.problems.get(q.problem)?.variant(seed.wrapping_add(i as u64))))
            .collect();
        ExamView {
            module,
            questions,
            problems,
            phase: Phase::Intro,
            timed: false,
            deadline: None,
            shown_seconds: None,
            index: 0,
            part: 0,
            input: String::new(),
            given: vec![Vec::new(); n],
            outcome: vec![None; n],
            note: None,
            confirm_leave: false,
            out_of_time: false,
            selected: 0,
            scroll: 0,
            message: None,
        }
    }

    fn problem(&self, i: usize) -> Option<&Problem> {
        self.problems.get(i)
    }

    fn correct(&self) -> usize {
        self.outcome.iter().filter(|o| **o == Some(true)).count()
    }

    fn time_allowed(&self) -> Duration {
        Duration::from_secs(SECONDS_PER_QUESTION * self.questions.len() as u64)
    }

    fn seconds_left(&self) -> Option<u64> {
        self.deadline.map(|d| d.saturating_duration_since(Instant::now()).as_secs())
    }

    pub fn paste(&mut self, text: &str) {
        if self.phase == Phase::Answering {
            let room = 80usize.saturating_sub(self.input.chars().count());
            self.input.extend(super::clipboard::single_line(text).chars().take(room));
        }
    }

    fn start(&mut self) {
        let n = self.questions.len();
        self.phase = Phase::Answering;
        self.index = 0;
        self.part = 0;
        self.input.clear();
        self.given = vec![Vec::new(); n];
        self.outcome = vec![None; n];
        self.note = None;
        self.out_of_time = false;
        self.deadline = self.timed.then(|| Instant::now() + self.time_allowed());
    }

    /// Mark the current question and move on, or finish after the last one.
    fn close_question(&mut self, correct: bool, course: &Course, store: &mut Store) {
        self.outcome[self.index] = Some(correct);
        let q = &self.questions[self.index];
        store.record_answer(&q.lesson, correct);
        // a wrong answer joins the review queue; a right one moves it along
        if let Some(problem) = self.problems.get(self.index) {
            store.review(&q.lesson, &problem.id, correct);
        }
        self.part = 0;
        self.input.clear();
        self.note = None;
        if self.index + 1 < self.questions.len() {
            self.index += 1;
        } else {
            self.finish(course, store);
        }
    }

    fn finish(&mut self, course: &Course, store: &mut Store) {
        // anything not reached (out of time) counts as wrong
        for o in &mut self.outcome {
            o.get_or_insert(false);
        }
        self.phase = Phase::Results;
        self.deadline = None;
        self.selected = 0;
        self.scroll = 0;
        let module = &course.modules[self.module];
        let pct = percent(self.correct(), self.questions.len());
        if store.record_exam(module.number, pct) {
            self.message = Some(format!("★ Module {} mastered — exam passed with {pct}%", module.number));
        }
    }

    fn submit(&mut self, course: &Course, store: &mut Store) {
        let Some(problem) = self.problem(self.index).cloned() else { return };
        let verdict = problem.parts[self.part].answer.check(&self.input);
        if let Verdict::Invalid(why) = verdict {
            // not an answer at all: say why and let them type it again
            self.note = Some(format!("… {why}"));
            return;
        }
        let parts = problem.parts.len();
        self.given[self.index].push(self.input.trim().to_string());
        self.input.clear();
        self.note = None;
        if !verdict.is_correct() {
            self.close_question(false, course, store);
        } else if self.part + 1 < parts {
            self.part += 1;
        } else {
            self.close_question(true, course, store);
        }
    }

    /// Advance the clock. Returns true if the screen needs redrawing.
    pub fn tick(&mut self, course: &Course, store: &mut Store) -> bool {
        if self.phase != Phase::Answering {
            return false;
        }
        let Some(left) = self.seconds_left() else { return false };
        if self.deadline.is_some_and(|d| Instant::now() >= d) {
            self.out_of_time = true;
            self.finish(course, store);
            return true;
        }
        let changed = self.shown_seconds != Some(left);
        self.shown_seconds = Some(left);
        changed
    }

    pub fn on_key(&mut self, key: KeyEvent, course: &Course, store: &mut Store) -> Action {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match self.phase {
            Phase::Intro => match key.code {
                KeyCode::Esc | KeyCode::Char('q') => return Action::Back,
                KeyCode::Char('?') => return Action::Help,
                KeyCode::Char('t') => self.timed = !self.timed,
                KeyCode::Enter if !self.questions.is_empty() => self.start(),
                _ => {}
            },
            Phase::Answering => {
                if key.code == KeyCode::Esc {
                    if self.confirm_leave {
                        return Action::Back;
                    }
                    self.confirm_leave = true;
                    return Action::None;
                }
                self.confirm_leave = false;
                match key.code {
                    KeyCode::Enter => self.submit(course, store),
                    KeyCode::Char('n') if ctrl => self.close_question(false, course, store),
                    KeyCode::Char('u') if ctrl => self.input.clear(),
                    KeyCode::Backspace => {
                        self.input.pop();
                    }
                    KeyCode::Char(c) if !ctrl && self.input.chars().count() < 80 => self.input.push(c),
                    _ => {}
                }
            }
            Phase::Results => match key.code {
                KeyCode::Esc | KeyCode::Char('q') => return Action::Back,
                KeyCode::Char('?') => return Action::Help,
                KeyCode::Up | KeyCode::Char('k') => {
                    self.selected = self.selected.saturating_sub(1);
                    self.scroll = 0;
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    self.selected = (self.selected + 1).min(self.questions.len().saturating_sub(1));
                    self.scroll = 0;
                }
                KeyCode::PageDown => self.scroll = self.scroll.saturating_add(5),
                KeyCode::PageUp => self.scroll = self.scroll.saturating_sub(5),
                KeyCode::Char('o') => {
                    if let Some(q) = self.questions.get(self.selected) {
                        return Action::OpenLesson(q.lesson.clone());
                    }
                }
                KeyCode::Char('r') => {
                    // a fresh draw of questions for the retake
                    let seed = crate::progress::now_ms() ^ self.questions.len() as u64;
                    let timed = self.timed;
                    *self = ExamView::new(course, self.module, seed);
                    self.timed = timed;
                }
                _ => {}
            },
        }
        Action::None
    }

    pub fn draw(&mut self, f: &mut Frame, area: Rect, course: &Course, store: &Store) {
        match self.phase {
            Phase::Intro => self.draw_intro(f, area, course, store),
            Phase::Answering => self.draw_question(f, area, course),
            Phase::Results => self.draw_results(f, area, course, store),
        }
    }

    fn draw_intro(&self, f: &mut Frame, area: Rect, course: &Course, store: &Store) {
        let module = &course.modules[self.module];
        let lessons = module.chapters.iter().flat_map(|c| &c.lessons).count();
        let n = self.questions.len();
        let on = Style::new().fg(theme::GOOD).add_modifier(Modifier::BOLD);
        let mut lines = vec![
            Line::from(Span::styled(
                format!("Module {} exam · {}", module.number, module.title),
                Style::new().fg(theme::ACCENT).add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
            )),
            Line::default(),
            Line::from(if lessons <= n {
                format!("{n} questions drawn from all {lessons} lessons of this module, in a mixed order.")
            } else {
                format!("{n} questions, each from a different one of this module's {lessons} lessons, in a mixed order.")
            }),
            Line::default(),
            Line::from(vec![
                Span::raw("• "),
                Span::styled("No hints and no worked solutions", theme::bold()),
                Span::raw(" until the end."),
            ]),
            Line::from(vec![
                Span::raw("• "),
                Span::styled("One try", theme::bold()),
                Span::raw(" per question: Enter records your answer and moves on. Ctrl+N skips."),
            ]),
            Line::from(vec![
                Span::raw("• Pass mark: "),
                Span::styled(format!("{EXAM_PASS_MARK}%"), theme::bold()),
                Span::raw(". Passing earns the module a ★ on the course map."),
            ]),
            Line::from(vec![
                Span::raw("• Time limit: "),
                if self.timed {
                    Span::styled(format!("on — {} minutes", self.time_allowed().as_secs() / 60), on)
                } else {
                    Span::styled("off", theme::bold())
                },
                Span::styled("  (t to switch)", theme::dim()),
            ]),
            Line::default(),
        ];
        match store.exam(module.number) {
            Some(e) => lines.push(Line::from(vec![
                Span::raw("Best so far: "),
                Span::styled(
                    format!("{}%", e.best),
                    Style::new().fg(if e.passed() { theme::GOOD } else { theme::HEADING }).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!(
                        " after {} attempt{}{}",
                        e.attempts,
                        if e.attempts == 1 { "" } else { "s" },
                        if e.passed() { " · passed ★" } else { "" }
                    ),
                    theme::dim(),
                ),
            ])),
            None => lines.push(Line::from(Span::styled("You haven't taken this exam yet.", theme::dim()))),
        }
        lines.push(Line::default());
        lines.push(Line::from(Span::styled(
            if n == 0 { "This module has no problems to draw from." } else { "Press Enter to start." },
            Style::new().fg(theme::HEADING).add_modifier(Modifier::BOLD),
        )));
        let [body, foot] = Layout::vertical([Constraint::Min(5), Constraint::Length(1)]).areas(area);
        f.render_widget(
            Paragraph::new(lines)
                .wrap(Wrap { trim: false })
                .block(Block::bordered().border_style(theme::accent()).padding(Padding::uniform(1))),
            body,
        );
        f.render_widget(Paragraph::new(Span::styled(" Enter start · t time limit · Esc back", theme::dim())), foot);
    }

    fn draw_question(&self, f: &mut Frame, area: Rect, course: &Course) {
        let Some(problem) = self.problem(self.index) else { return };
        let module = &course.modules[self.module];
        let [head, body, input_area, foot] =
            Layout::vertical([Constraint::Length(2), Constraint::Min(6), Constraint::Length(4), Constraint::Length(1)])
                .areas(area);

        let mut header = vec![Span::styled(
            format!(" Module {} exam   Question {} of {}   ", module.number, self.index + 1, self.questions.len()),
            theme::title(),
        )];
        for (i, o) in self.outcome.iter().enumerate() {
            // answered questions stay grey: no marking until the end
            header.push(match o {
                Some(_) => Span::styled("● ", theme::dim()),
                None if i == self.index => Span::styled("● ", Style::new().fg(theme::HEADING)),
                None => Span::styled("○ ", theme::dim()),
            });
        }
        if let Some(left) = self.seconds_left() {
            let urgent = left < 60;
            header.push(Span::styled(
                format!("  ⏱ {}:{:02} left", left / 60, left % 60),
                Style::new().fg(if urgent { theme::BAD } else { theme::HEADING }).add_modifier(Modifier::BOLD),
            ));
        }
        f.render_widget(Paragraph::new(Line::from(header)), head);

        let width = body.width.saturating_sub(4).min(100) as usize;
        let mut lines = question_lines(problem, width);
        if problem.parts.len() > 1 || !problem.parts[0].prompt.is_empty() {
            lines.push(Line::default());
            for (i, part) in problem.parts.iter().enumerate() {
                let label = if problem.parts.len() > 1 { format!("Step {}: ", i + 1) } else { String::new() };
                if i < self.part {
                    lines.push(Line::from(vec![
                        Span::styled(format!("  {label}{}  ", part.prompt), theme::dim()),
                        Span::styled(self.given[self.index][i].clone(), Style::new().fg(Color::White)),
                    ]));
                } else if i == self.part {
                    let mut prompt = markdown::render(&format!("**{label}**{}", part.prompt), width.saturating_sub(2));
                    if let Some(first) = prompt.first_mut() {
                        first.spans.insert(0, Span::styled("▸ ", Style::new().fg(theme::HEADING)));
                    }
                    lines.extend(prompt);
                } else {
                    lines.push(Line::from(Span::styled(format!("  {label}…"), theme::dim())));
                }
            }
        }
        let note = if self.confirm_leave {
            Some(
                "Leave the exam? Press Esc again to abandon it (it won't be recorded), or anything else to carry on.".to_string(),
            )
        } else {
            self.note.clone()
        };
        if let Some(note) = note {
            lines.push(Line::default());
            lines.push(Line::from(Span::styled(note, Style::new().fg(theme::HEADING).add_modifier(Modifier::BOLD))));
        }
        f.render_widget(
            Paragraph::new(lines)
                .wrap(Wrap { trim: false })
                .block(Block::bordered().border_style(theme::dim()).padding(Padding::horizontal(1))),
            body,
        );
        let part = &problem.parts[self.part.min(problem.parts.len() - 1)];
        f.render_widget(
            Paragraph::new(vec![
                Line::from(vec![
                    Span::styled("› ", Style::new().fg(theme::ACCENT)),
                    Span::styled(self.input.clone(), Style::new().fg(Color::White).add_modifier(Modifier::BOLD)),
                    Span::styled("█", Style::new().fg(theme::ACCENT)),
                ]),
                Line::from(Span::styled(format!("  expects {}", part.answer.format_hint()), theme::dim())),
            ])
            .block(Block::bordered().title(" Your answer ").border_style(theme::accent())),
            input_area,
        );
        f.render_widget(
            Paragraph::new(Span::styled(" Enter record answer · Ctrl+N skip · Esc leave the exam · F1 keys", theme::dim())),
            foot,
        );
    }

    fn draw_results(&mut self, f: &mut Frame, area: Rect, course: &Course, store: &Store) {
        let module = &course.modules[self.module];
        let n = self.questions.len();
        let correct = self.correct();
        let pct = percent(correct, n);
        let passed = pct >= EXAM_PASS_MARK;
        let colour = if passed { theme::GOOD } else { theme::HEADING };
        let [head, body, foot] = Layout::vertical([Constraint::Length(4), Constraint::Min(8), Constraint::Length(1)]).areas(area);

        let verdict = match (passed, self.out_of_time) {
            (true, _) => format!("Passed — module {} mastered ★", module.number),
            (false, true) => format!("Out of time. You need {EXAM_PASS_MARK}% to pass; unanswered questions count as wrong."),
            (false, false) => {
                format!("Not passed yet — you need {EXAM_PASS_MARK}%. Revisit the lessons below (o opens one), then press r.")
            }
        };
        let best = store.exam(module.number).map_or(pct, |e| e.best);
        f.render_widget(
            Paragraph::new(vec![
                Line::from(vec![
                    Span::styled(format!(" Module {} exam · results ", module.number), theme::selected()),
                    Span::styled(
                        format!("   {correct} / {n} correct  ({pct}%)"),
                        Style::new().fg(colour).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(format!("   best {best}%"), theme::dim()),
                ]),
                Line::from(Span::styled(format!(" {verdict}"), Style::new().fg(colour))),
            ])
            .block(Block::default().padding(Padding::top(1))),
            head,
        );

        let [list_area, detail_area] = Layout::horizontal([Constraint::Percentage(42), Constraint::Percentage(58)]).areas(body);
        let items: Vec<ListItem> = self
            .questions
            .iter()
            .enumerate()
            .map(|(i, q)| {
                let ok = self.outcome[i] == Some(true);
                let number = course.lesson(&q.lesson).map_or("?".to_string(), |l| l.number.clone());
                let first = self.problem(i).and_then(|p| p.question.lines().next()).unwrap_or("").to_string();
                let room = (list_area.width as usize).saturating_sub(16);
                let short: String = first.replace("**", "").replace('`', "").chars().take(room).collect();
                ListItem::new(Line::from(vec![
                    if ok {
                        Span::styled(" ✔ ", Style::new().fg(theme::GOOD))
                    } else {
                        Span::styled(" ✘ ", Style::new().fg(theme::BAD))
                    },
                    Span::styled(format!("{number:<7}"), theme::dim()),
                    Span::raw(short),
                ]))
            })
            .collect();
        let mut state = ListState::default().with_selected(Some(self.selected));
        f.render_stateful_widget(
            List::new(items)
                .block(Block::bordered().title(" Questions ").border_style(theme::accent()))
                .highlight_style(Style::new().bg(Color::DarkGray)),
            list_area,
            &mut state,
        );
        let selected = self.selected;
        super::hits::list_rows(Block::bordered().inner(list_area), state.offset(), vec![1; n], |i| {
            super::hits::Click::Keys(super::hits::steps(selected, i))
        });

        // the highlighted question in full, with what was given and the answer
        let width = detail_area.width.saturating_sub(4) as usize;
        let mut lines = Vec::new();
        if let Some(problem) = self.problem(self.selected) {
            let q = &self.questions[self.selected];
            if let Some(l) = course.lesson(&q.lesson) {
                lines.push(Line::from(Span::styled(format!("From {} {}", l.number, l.title), theme::dim())));
                lines.push(Line::default());
            }
            lines.extend(question_lines(problem, width));
            lines.push(Line::default());
            let given = &self.given[self.selected];
            let ok = self.outcome[self.selected] == Some(true);
            lines.push(Line::from(vec![
                Span::styled("You answered: ", theme::dim()),
                Span::styled(
                    if given.is_empty() { "— (not answered)".to_string() } else { given.join("  →  ") },
                    Style::new().fg(if ok { theme::GOOD } else { theme::BAD }).add_modifier(Modifier::BOLD),
                ),
            ]));
            let answers: Vec<String> = problem.parts.iter().map(|p| p.answer.display()).collect();
            lines.push(Line::from(vec![
                Span::styled("Answer:       ", theme::dim()),
                Span::styled(answers.join("  →  "), Style::new().fg(Color::White).add_modifier(Modifier::BOLD)),
            ]));
            lines.push(Line::default());
            lines.push(Line::from(Span::styled(
                "Worked solution",
                Style::new().fg(theme::ACCENT).add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
            )));
            lines.extend(markdown::render(&problem.solution, width));
        }
        let max_scroll = (lines.len() as u16).saturating_sub(detail_area.height.saturating_sub(2));
        self.scroll = self.scroll.min(max_scroll);
        f.render_widget(
            Paragraph::new(lines)
                .scroll((self.scroll, 0))
                .block(Block::bordered().border_style(theme::dim()).padding(Padding::horizontal(1))),
            detail_area,
        );
        f.render_widget(
            Paragraph::new(Span::styled(
                " ↑/↓ question · PgUp/PgDn scroll · o open its lesson · r retake · Esc back",
                theme::dim(),
            )),
            foot,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::testkit::{key, temp_store};

    #[test]
    fn exams_draw_from_every_lesson_without_repeats() {
        let course = Course::load().unwrap();
        for (m, module) in course.modules.iter().enumerate() {
            let lessons: Vec<_> = module.chapters.iter().flat_map(|c| &c.lessons).filter(|l| !l.problems.is_empty()).collect();
            let problems: usize = lessons.iter().map(|l| l.problems.len()).sum();
            let exam = pick(&course, m, 7);
            assert_eq!(exam.len(), QUESTIONS.min(problems), "module {}", module.number);
            let mut seen: Vec<_> = exam.iter().map(|q| (q.lesson.clone(), q.problem)).collect();
            seen.sort();
            seen.dedup();
            assert_eq!(seen.len(), exam.len(), "no question twice");
            if lessons.len() <= QUESTIONS {
                for l in &lessons {
                    assert!(exam.iter().any(|q| q.lesson == l.id), "module {}: nothing from {}", module.number, l.id);
                }
            }
            for q in &exam {
                assert!(course.lesson(&q.lesson).unwrap().problems.get(q.problem).is_some());
            }
        }
        // the same seed gives the same exam, another seed a different one
        assert_eq!(pick(&course, 0, 7), pick(&course, 0, 7));
        assert_ne!(pick(&course, 0, 7), pick(&course, 0, 8));
    }

    #[test]
    fn generated_problems_get_fresh_numbers_in_each_exam() {
        let course = Course::load().unwrap();
        let (m, lesson, index) = course
            .modules
            .iter()
            .enumerate()
            .find_map(|(m, module)| {
                module.chapters.iter().flat_map(|c| &c.lessons).find_map(|l| {
                    let i = l.problems.iter().position(|p| p.template.is_some())?;
                    Some((m, l.id.clone(), i))
                })
            })
            .expect("the course has generated problems");
        let questions: Vec<String> = (0..20)
            .map(|seed| {
                let mut view = ExamView::new(&course, m, seed);
                view.questions[0] = Question { lesson: lesson.clone(), problem: index };
                view.problems[0] = course.lesson(&lesson).unwrap().problems[index].variant(seed);
                view.problem(0).unwrap().question.clone()
            })
            .collect();
        let mut distinct = questions.clone();
        distinct.sort();
        distinct.dedup();
        assert!(distinct.len() > 1, "always the same numbers: {questions:?}");
        // and every exam's problems are the variants it marks against
        let view = ExamView::new(&course, m, 11);
        assert_eq!(view.problems.len(), view.questions.len());
    }

    #[test]
    fn percentages_round_down() {
        assert_eq!((percent(10, 12), percent(9, 12), percent(12, 12), percent(0, 0)), (83, 75, 100, 0));
        // 79.9 % does not pass
        assert!(percent(799, 1000) < EXAM_PASS_MARK);
    }

    fn type_answer(view: &mut ExamView, course: &Course, store: &mut Store, text: &str) {
        for c in text.chars() {
            view.on_key(key(KeyCode::Char(c)), course, store);
        }
        view.on_key(key(KeyCode::Enter), course, store);
    }

    /// Answer every question, getting the first `right` of them right.
    fn sit(view: &mut ExamView, course: &Course, store: &mut Store, right: usize) {
        view.on_key(key(KeyCode::Enter), course, store); // start
        for i in 0..view.questions.len() {
            let problem = view.problem(i).unwrap().clone();
            if i < right {
                for part in &problem.parts {
                    type_answer(view, course, store, &part.answer.canonical_input());
                }
            } else {
                view.on_key(KeyEvent::new(KeyCode::Char('n'), KeyModifiers::CONTROL), course, store);
            }
        }
    }

    #[test]
    fn passing_records_the_score_and_earns_the_badge_once() {
        let course = Course::load().unwrap();
        let mut store = temp_store("exam-pass");
        let mut view = ExamView::new(&course, 0, 1);
        let n = view.questions.len();
        sit(&mut view, &course, &mut store, n - 2);
        assert_eq!(view.phase, Phase::Results);
        let pct = percent(n - 2, n);
        assert!(pct >= EXAM_PASS_MARK);
        assert!(store.exam_passed(1));
        assert_eq!(store.exam(1).unwrap().best, pct);
        assert!(view.message.take().unwrap().contains("Module 1 mastered"));
        // answers count towards the statistics too
        let answers: u32 = store.data.lessons.values().map(|l| l.answers).sum();
        assert_eq!(answers as usize, n);

        // a retake that goes badly keeps the best score and says nothing new
        view.on_key(key(KeyCode::Char('r')), &course, &mut store);
        assert_eq!(view.phase, Phase::Intro);
        sit(&mut view, &course, &mut store, 0);
        assert_eq!(store.exam(1).unwrap().best, pct);
        assert_eq!(store.exam(1).unwrap().attempts, 2);
        assert!(view.message.is_none());
        let _ = std::fs::remove_dir_all(store.path.parent().unwrap());
    }

    #[test]
    fn a_wrong_step_ends_the_question_and_invalid_input_can_be_retyped() {
        use crate::engine::answer::Answer;
        let course = Course::load().unwrap();
        let mut store = temp_store("exam-steps");
        // a problem with two or more numeric steps
        let (lesson, problem) = course
            .lessons()
            .find_map(|l| {
                let i = l
                    .problems
                    .iter()
                    .position(|p| p.parts.len() >= 2 && p.parts.iter().all(|part| matches!(part.answer, Answer::Num { .. })))?;
                Some((l.id.clone(), i))
            })
            .expect("the course has multi-step numeric problems");
        let module =
            course.modules.iter().position(|m| m.chapters.iter().flat_map(|c| &c.lessons).any(|l| l.id == lesson)).unwrap();
        let mut view = ExamView::new(&course, module, 3);
        view.problems[0] = course.lesson(&lesson).unwrap().problems[problem].clone();
        view.questions[0] = Question { lesson, problem };
        view.on_key(key(KeyCode::Enter), &course, &mut store);
        let p = view.problem(0).unwrap().clone();

        // something that isn't an answer at all is not held against you
        type_answer(&mut view, &course, &mut store, "two");
        assert!(view.note.is_some());
        assert_eq!((view.index, view.part, view.given[0].len()), (0, 0, 0));
        assert_eq!(view.input, "two", "kept, to be corrected");
        view.on_key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL), &course, &mut store);

        // a right first step moves to the second; a wrong second step ends
        // the question, without saying whether it was right
        type_answer(&mut view, &course, &mut store, &p.parts[0].answer.canonical_input());
        assert_eq!((view.index, view.part), (0, 1));
        type_answer(&mut view, &course, &mut store, "123456.789");
        assert_eq!((view.index, view.part, view.outcome[0]), (1, 0, Some(false)));
        assert_eq!(view.given[0].len(), 2);
        let _ = std::fs::remove_dir_all(store.path.parent().unwrap());
    }

    #[test]
    fn running_out_of_time_finishes_the_exam() {
        let course = Course::load().unwrap();
        let mut store = temp_store("exam-time");
        let mut view = ExamView::new(&course, 0, 5);
        view.on_key(key(KeyCode::Char('t')), &course, &mut store);
        view.on_key(key(KeyCode::Enter), &course, &mut store);
        let left = view.seconds_left().unwrap();
        assert!(left > (SECONDS_PER_QUESTION * (view.questions.len() as u64 - 1)), "{left}");
        assert!(view.tick(&course, &mut store), "the first tick draws the clock");
        let first = view.problem(0).unwrap().parts[0].answer.canonical_input();
        type_answer(&mut view, &course, &mut store, &first);

        view.deadline = Some(Instant::now() - Duration::from_secs(1));
        assert!(view.tick(&course, &mut store));
        assert_eq!(view.phase, Phase::Results);
        assert!(view.out_of_time);
        assert!(view.outcome.iter().all(Option::is_some));
        assert_eq!(view.correct(), usize::from(view.problem(0).unwrap().parts.len() == 1));
        assert!(!view.tick(&course, &mut store), "nothing to tick once it's over");
        let _ = std::fs::remove_dir_all(store.path.parent().unwrap());
    }

    #[test]
    fn leaving_mid_exam_needs_a_second_esc_and_records_nothing() {
        let course = Course::load().unwrap();
        let mut store = temp_store("exam-leave");
        let mut view = ExamView::new(&course, 2, 9);
        view.on_key(key(KeyCode::Enter), &course, &mut store);
        assert_eq!(view.on_key(key(KeyCode::Esc), &course, &mut store), Action::None);
        assert!(view.confirm_leave);
        view.on_key(key(KeyCode::Char('1')), &course, &mut store);
        assert!(!view.confirm_leave, "any other key carries on");
        assert_eq!(view.input, "1");
        view.on_key(key(KeyCode::Esc), &course, &mut store);
        assert_eq!(view.on_key(key(KeyCode::Esc), &course, &mut store), Action::Back);
        assert!(store.exam(3).is_none());
        let _ = std::fs::remove_dir_all(store.path.parent().unwrap());
    }
}
