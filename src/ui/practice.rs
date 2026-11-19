//! Practice sessions: one problem at a time, instant validation, progressive
//! hints and worked solutions. A session is either one lesson's problems or
//! a spaced-repetition review mixing problems from many lessons. Either way,
//! each finished problem is scheduled for its next review (`Store::review`).

use super::{Action, markdown, theme};
use crate::curriculum::{Course, Lesson, Problem};
use crate::engine::answer::Verdict;
use crate::engine::answer::fmt_num;
use crate::progress::{self, Store};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Padding, Paragraph, Wrap};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Answering,
    /// The problem is finished (solved or revealed); the solution is on screen.
    Review,
    Summary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tone {
    Good,
    Bad,
    Neutral,
}

/// A problem's question followed by its lettered options, if it has any.
pub(super) fn question_lines(problem: &Problem, width: usize) -> Vec<Line<'static>> {
    let mut lines = markdown::render(&problem.question, width);
    if !problem.options.is_empty() {
        lines.push(Line::default());
        for (i, opt) in problem.options.iter().enumerate() {
            let letter = (b'A' + i as u8) as char;
            let mut opt_lines = markdown::render(opt, width.saturating_sub(6));
            if let Some(first) = opt_lines.first_mut() {
                first.spans.insert(
                    0,
                    Span::styled(format!("  {letter})  "), Style::new().fg(theme::HEADING).add_modifier(Modifier::BOLD)),
                );
            }
            for l in opt_lines.iter_mut().skip(1) {
                l.spans.insert(0, Span::raw("      "));
            }
            lines.extend(opt_lines);
        }
    }
    lines
}

/// What a session is practising.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Mode {
    /// One lesson's problems, in order.
    Lesson(String),
    /// The review queue: problems from any lesson that are due again.
    Review,
}

pub struct PracticeView {
    mode: Mode,
    /// The lesson each problem comes from.
    lessons: Vec<String>,
    /// Whether the current problem has had a wrong answer.
    stumbled: bool,
    index: usize,
    part: usize,
    input: String,
    phase: Phase,
    hints_shown: usize,
    wrong_attempts: usize,
    feedback: Option<(Tone, String)>,
    /// Outcome per problem: Some(true) solved, Some(false) revealed/skipped.
    results: Vec<Option<bool>>,
    /// Hints on screen when each problem was finished.
    hints_used: Vec<usize>,
    /// This session's problems: generated ones get fresh numbers each time.
    problems: Vec<Problem>,
    /// Answers accepted so far for the current problem's earlier steps.
    accepted: Vec<String>,
    scroll: u16,
    recorded: bool,
}

impl PracticeView {
    /// Whether keys are going into the answer box.
    pub fn typing(&self) -> bool {
        self.phase == Phase::Answering
    }

    pub fn new(lesson: &Lesson) -> Self {
        PracticeView {
            mode: Mode::Lesson(lesson.id.clone()),
            lessons: vec![lesson.id.clone(); lesson.problems.len()],
            stumbled: false,
            index: 0,
            part: 0,
            input: String::new(),
            phase: if lesson.problems.is_empty() { Phase::Summary } else { Phase::Answering },
            hints_shown: 0,
            wrong_attempts: 0,
            feedback: None,
            results: vec![None; lesson.problems.len()],
            hints_used: vec![0; lesson.problems.len()],
            problems: variants(lesson, crate::progress::now_ms()),
            accepted: Vec::new(),
            scroll: 0,
            recorded: false,
        }
    }

    /// A review session over `due`, (lesson id, problem id) pairs. Problems
    /// no longer in the course are left out.
    pub fn review(course: &Course, due: &[(String, String)], seed: u64) -> Self {
        let (mut lessons, mut problems) = (Vec::new(), Vec::new());
        for (i, (lesson, id)) in due.iter().enumerate() {
            if let Some(p) = course.lesson(lesson).and_then(|l| l.problems.iter().find(|p| p.id == *id)) {
                lessons.push(lesson.clone());
                problems.push(p.variant(seed.wrapping_add(i as u64)));
            }
        }
        let n = problems.len();
        PracticeView {
            mode: Mode::Review,
            lessons,
            stumbled: false,
            index: 0,
            part: 0,
            input: String::new(),
            phase: if n == 0 { Phase::Summary } else { Phase::Answering },
            hints_shown: 0,
            wrong_attempts: 0,
            feedback: None,
            results: vec![None; n],
            hints_used: vec![0; n],
            problems,
            accepted: Vec::new(),
            scroll: 0,
            recorded: false,
        }
    }

    /// The session's copy of problem `i` (generated problems have this
    /// session's numbers).
    #[cfg(test)]
    pub(crate) fn current_problem(&self, i: usize) -> &Problem {
        &self.problems[i]
    }

    #[cfg(test)]
    pub(crate) fn index(&self) -> usize {
        self.index
    }

    /// Whether this is a review session rather than one lesson's practice.
    pub fn is_review(&self) -> bool {
        self.mode == Mode::Review
    }

    /// Problems solved this session.
    fn score(&self) -> usize {
        self.results.iter().filter(|r| **r == Some(true)).count()
    }

    /// The session score with hint use counted: each solve is worth
    /// `progress::credit` of the hints it needed.
    fn credit(&self) -> f64 {
        self.results.iter().zip(&self.hints_used).filter(|(r, _)| **r == Some(true)).map(|(_, &h)| progress::credit(h)).sum()
    }

    /// Add pasted text to the answer, as one line and within the length limit.
    pub fn paste(&mut self, text: &str) {
        if self.phase == Phase::Answering {
            let room = 80usize.saturating_sub(self.input.chars().count());
            self.input.extend(super::clipboard::single_line(text).chars().take(room));
        }
    }

    fn start_problem(&mut self, index: usize) {
        self.index = index;
        self.part = 0;
        self.input.clear();
        self.hints_shown = 0;
        self.wrong_attempts = 0;
        self.feedback = None;
        self.accepted.clear();
        self.scroll = 0;
        self.stumbled = false;
        self.phase = Phase::Answering;
    }

    fn finish_problem(&mut self, solved: bool, course: &Course, store: &mut Store) {
        self.results[self.index] = Some(solved);
        self.hints_used[self.index] = self.hints_shown;
        self.phase = Phase::Review;
        self.scroll = 0;
        let (lesson, problem) = (&self.lessons[self.index], &self.problems[self.index].id);
        if solved {
            let total = course.lesson(lesson).map_or(0, |l| l.problems.len());
            store.mark_solved_with_hints(lesson, problem, self.hints_shown, total);
        }
        store.review(lesson, problem, solved && self.hints_shown == 0 && !self.stumbled);
    }

    fn next(&mut self, store: &mut Store) {
        if self.index + 1 < self.problems.len() {
            self.start_problem(self.index + 1);
        } else {
            self.phase = Phase::Summary;
            if let (Mode::Lesson(id), false) = (&self.mode, self.recorded) {
                store.record_attempt(id, self.score(), self.credit(), self.problems.len());
                self.recorded = true;
            }
        }
    }

    fn submit(&mut self, course: &Course, store: &mut Store) {
        let problem = self.problems[self.index].clone();
        let part = &problem.parts[self.part];
        let verdict = part.answer.check(&self.input);
        if !matches!(verdict, Verdict::Invalid(_)) {
            store.record_answer(&self.lessons[self.index], verdict.is_correct());
        }
        match verdict {
            Verdict::Correct => {
                self.accepted.push(self.input.trim().to_string());
                self.input.clear();
                self.wrong_attempts = 0;
                if self.part + 1 < problem.parts.len() {
                    self.part += 1;
                    self.feedback = Some((Tone::Good, "✔ Correct — on to the next step.".into()));
                } else {
                    self.feedback = Some((Tone::Good, "✔ Correct!".into()));
                    self.finish_problem(true, course, store);
                }
            }
            Verdict::Incorrect(nudge) => {
                self.wrong_attempts += 1;
                self.stumbled = true;
                // start the next attempt from an empty box
                self.input.clear();
                let mut msg = String::from("✘ Not quite.");
                if let Some(n) = nudge {
                    msg.push_str(&format!(" Hint: {n}."));
                }
                if self.hints_shown < problem.hints.len() {
                    self.hints_shown += 1;
                    msg.push_str(" A hint has been revealed below.");
                } else if self.wrong_attempts >= 2 {
                    msg.push_str(" Press F2 to see the worked solution.");
                }
                self.feedback = Some((Tone::Bad, msg));
            }
            Verdict::Invalid(why) => self.feedback = Some((Tone::Neutral, format!("… {why}"))),
        }
    }

    pub fn on_key(&mut self, key: KeyEvent, course: &Course, store: &mut Store) -> Action {
        if self.problems.is_empty() && self.phase != Phase::Summary {
            return Action::Back;
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => return Action::Back,
            KeyCode::PageDown => self.scroll = self.scroll.saturating_add(5),
            KeyCode::PageUp => self.scroll = self.scroll.saturating_sub(5),
            _ => {}
        }
        match self.phase {
            Phase::Answering => match key.code {
                KeyCode::Enter => self.submit(course, store),
                KeyCode::Tab => {
                    let hints = self.problems[self.index].hints.len();
                    if self.hints_shown < hints {
                        self.hints_shown += 1;
                        self.feedback = None;
                    } else {
                        self.feedback = Some((Tone::Neutral, "No more hints — press F2 for the worked solution.".into()));
                    }
                }
                KeyCode::F(2) => {
                    self.feedback =
                        Some((Tone::Neutral, "Solution revealed — this one won't count as solved this session.".into()));
                    self.finish_problem(false, course, store);
                }
                KeyCode::Char('s') if ctrl => {
                    self.feedback =
                        Some((Tone::Neutral, "Solution revealed — this one won't count as solved this session.".into()));
                    self.finish_problem(false, course, store);
                }
                KeyCode::Char('n') if ctrl => {
                    // skipped: due again tomorrow
                    self.results[self.index] = Some(false);
                    store.review(&self.lessons[self.index], &self.problems[self.index].id, false);
                    self.next(store);
                }
                KeyCode::Char('u') if ctrl => self.input.clear(),
                KeyCode::Backspace => {
                    self.input.pop();
                }
                KeyCode::Char(c) if !ctrl && self.input.chars().count() < 80 => {
                    self.input.push(c);
                }
                _ => {}
            },
            Phase::Review => match key.code {
                KeyCode::Enter | KeyCode::Char(' ') | KeyCode::Right => self.next(store),
                // copy the worked solution, without the markdown markers
                KeyCode::Char('y') => {
                    return Action::Copy(self.problems[self.index].solution.replace("**", "").replace('`', ""));
                }
                _ => {}
            },
            Phase::Summary => match key.code {
                KeyCode::Enter | KeyCode::Char('q') => return Action::Back,
                // a review session ends at its summary: what's due is
                // decided by the schedule, not by retrying
                KeyCode::Char('r') => {
                    if let Mode::Lesson(id) = &self.mode
                        && let Some(lesson) = course.lesson(id)
                    {
                        self.results = vec![None; lesson.problems.len()];
                        // fresh numbers for the generated problems
                        self.problems = variants(lesson, crate::progress::now_ms());
                        self.recorded = false;
                        if !lesson.problems.is_empty() {
                            self.start_problem(0);
                        }
                    }
                }
                KeyCode::Char('n') => {
                    if let Mode::Lesson(id) = &self.mode
                        && let Some(next) = course.neighbour(id, 1)
                    {
                        return Action::OpenLesson(next.id.clone());
                    }
                }
                _ => {}
            },
        }
        Action::None
    }

    pub fn draw(&mut self, f: &mut Frame, area: Rect, course: &Course, store: &Store) {
        if self.phase == Phase::Summary {
            match &self.mode {
                Mode::Lesson(id) => {
                    if let Some(lesson) = course.lesson(id) {
                        self.draw_summary(f, area, course, lesson, store);
                    }
                }
                Mode::Review => self.draw_review_summary(f, area, course, store),
            }
            return;
        }
        let Some(lesson) = course.lesson(&self.lessons[self.index]) else { return };
        let problem = self.problems[self.index].clone();
        let [head, body, input_area, foot] =
            Layout::vertical([Constraint::Length(2), Constraint::Min(6), Constraint::Length(4), Constraint::Length(1)])
                .areas(area);

        // ---- header with progress markers
        let heading = match self.mode {
            Mode::Lesson(_) => format!(" Practice · {} {}   ", lesson.number, lesson.title),
            Mode::Review => format!(" Review · from {} {}   ", lesson.number, lesson.title),
        };
        let mut markers =
            vec![Span::styled(format!("{heading}Problem {} of {}   ", self.index + 1, self.problems.len()), theme::title())];
        for (i, r) in self.results.iter().enumerate() {
            markers.push(match r {
                Some(true) => Span::styled("✔ ", Style::new().fg(theme::GOOD)),
                Some(false) => Span::styled("✘ ", Style::new().fg(theme::BAD)),
                None if i == self.index => Span::styled("● ", Style::new().fg(theme::HEADING)),
                None => Span::styled("○ ", theme::dim()),
            });
        }
        f.render_widget(Paragraph::new(Line::from(markers)), head);

        // ---- question and feedback in one scrollable pane
        let width = body.width.saturating_sub(4).min(100) as usize;
        let mut lines: Vec<Line> = question_lines(&problem, width);
        if problem.parts.len() > 1 || !problem.parts[0].prompt.is_empty() {
            lines.push(Line::default());
            for (i, part) in problem.parts.iter().enumerate() {
                let label = if problem.parts.len() > 1 { format!("Step {}: ", i + 1) } else { String::new() };
                if i < self.accepted.len() {
                    lines.push(Line::from(vec![
                        Span::styled(format!("✔ {label}{}  ", part.prompt), Style::new().fg(theme::GOOD)),
                        Span::styled(self.accepted[i].clone(), Style::new().fg(Color::White).add_modifier(Modifier::BOLD)),
                    ]));
                } else if i == self.part && self.phase == Phase::Answering {
                    let mut prompt = markdown::render(&format!("**{label}**{}", part.prompt), width.saturating_sub(2));
                    if let Some(first) = prompt.first_mut() {
                        first.spans.insert(0, Span::styled("▸ ", Style::new().fg(theme::HEADING)));
                    }
                    lines.extend(prompt);
                } else if self.phase == Phase::Answering {
                    lines.push(Line::from(Span::styled(format!("  {label}…"), theme::dim())));
                }
            }
        }
        if let Some((tone, text)) = &self.feedback {
            lines.push(Line::default());
            let color = match tone {
                Tone::Good => theme::GOOD,
                Tone::Bad => theme::BAD,
                Tone::Neutral => theme::HEADING,
            };
            lines.extend(markdown::render(text, width).into_iter().map(|l| {
                Line::from(
                    l.spans
                        .into_iter()
                        .map(|s| Span::styled(s.content, Style::new().fg(color).add_modifier(Modifier::BOLD)))
                        .collect::<Vec<_>>(),
                )
            }));
        }
        for (i, hint) in problem.hints.iter().take(self.hints_shown).enumerate() {
            if i == 0 {
                lines.push(Line::default());
            }
            lines.extend(markdown::render(&format!("> Hint {}: {hint}", i + 1), width));
        }
        if self.phase == Phase::Review {
            lines.push(Line::default());
            lines.push(Line::from(Span::styled(
                "Worked solution",
                Style::new().fg(theme::ACCENT).add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
            )));
            lines.extend(markdown::render(&problem.solution, width));
            lines.push(Line::default());
            let answers: Vec<String> = problem.parts.iter().map(|p| p.answer.display()).collect();
            lines.push(Line::from(vec![
                Span::styled("Answer: ", theme::dim()),
                Span::styled(answers.join("  →  "), Style::new().fg(Color::White).add_modifier(Modifier::BOLD)),
            ]));
        }
        let inner_h = body.height.saturating_sub(2);
        let max_scroll = (lines.len() as u16).saturating_sub(inner_h);
        // When the solution appears, keep its start in view if the page overflows.
        self.scroll = self.scroll.min(max_scroll);
        let more = if max_scroll > self.scroll { " PgDn for more ▼ " } else { "" };
        f.render_widget(
            Paragraph::new(lines).scroll((self.scroll, 0)).block(
                Block::bordered()
                    .border_style(theme::dim())
                    .padding(Padding::horizontal(1))
                    .title_bottom(Line::from(more).right_aligned()),
            ),
            body,
        );

        // ---- input
        let part = &problem.parts[self.part.min(problem.parts.len() - 1)];
        let (title, content, border) = if self.phase == Phase::Review {
            let solved = self.results[self.index] == Some(true);
            (
                " Done ".to_string(),
                Line::from(Span::styled(
                    if self.index + 1 < self.problems.len() {
                        "Press Enter for the next problem · y copies the solution"
                    } else {
                        "Press Enter to see your results · y copies the solution"
                    },
                    Style::new().fg(if solved { theme::GOOD } else { theme::HEADING }).add_modifier(Modifier::BOLD),
                )),
                if solved { theme::GOOD } else { theme::HEADING },
            )
        } else {
            (
                " Your answer ".to_string(),
                Line::from(vec![
                    Span::styled("› ", Style::new().fg(theme::ACCENT)),
                    Span::styled(self.input.clone(), Style::new().fg(Color::White).add_modifier(Modifier::BOLD)),
                    Span::styled("█", Style::new().fg(theme::ACCENT)),
                ]),
                theme::ACCENT,
            )
        };
        f.render_widget(
            Paragraph::new(vec![
                content,
                Line::from(Span::styled(format!("  expects {}", part.answer.format_hint()), theme::dim())),
            ])
            .wrap(Wrap { trim: false })
            .block(Block::bordered().title(title).border_style(Style::new().fg(border))),
            input_area,
        );
        let solved_before = store.is_solved(&lesson.id, &problem.id);
        f.render_widget(
            Paragraph::new(Span::styled(
                format!(
                    " Enter submit · Tab hint ({}/{}) · F2 solution · Ctrl+N skip · Esc leave · F1 keys{}",
                    self.hints_shown,
                    problem.hints.len(),
                    if solved_before { " · solved before ✔" } else { "" }
                ),
                theme::dim(),
            )),
            foot,
        );
    }

    fn draw_summary(&self, f: &mut Frame, area: Rect, course: &Course, lesson: &Lesson, store: &Store) {
        let total = lesson.problems.len();
        let score = self.score();
        let credit = self.credit();
        let hints: usize = self.results.iter().zip(&self.hints_used).filter(|(r, _)| **r == Some(true)).map(|(_, h)| h).sum();
        let pct = (score * 100).checked_div(total).unwrap_or(0);
        let credit_pct = if total == 0 { 0.0 } else { credit * 100.0 / total as f64 };
        let (verdict, color) = match pct {
            100 if hints == 0 => ("Perfect — every problem solved without hints or the solution.", theme::GOOD),
            100 => ("Every problem solved. Try again without hints for full marks.", theme::GOOD),
            80..=99 => ("Strong work. This lesson's practice counts as complete.", theme::GOOD),
            50..=79 => ("Good progress. Re-read the worked solutions you needed, then press r to retry.", theme::HEADING),
            _ => ("Not there yet — that's normal. Re-read the lesson, then press r to try again.", theme::HEADING),
        };
        let mut lines = vec![
            Line::from(Span::styled(
                "Session complete",
                Style::new().fg(theme::ACCENT).add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
            )),
            Line::default(),
            Line::from(vec![
                Span::raw("Score: "),
                Span::styled(
                    format!("{} / {total}  ({credit_pct:.0}%)", fmt_num(credit)),
                    Style::new().fg(color).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!(
                        "  · {score} solved{}",
                        match hints {
                            0 => String::new(),
                            1 => ", 1 hint used (each hint costs ¼)".into(),
                            n => format!(", {n} hints used (each hint costs ¼)"),
                        }
                    ),
                    theme::dim(),
                ),
            ]),
            Line::from(Span::styled(verdict, Style::new().fg(color))),
            Line::default(),
        ];
        for (i, (r, p)) in self.results.iter().zip(&self.problems).enumerate() {
            let hint_note = match self.hints_used[i] {
                n if *r != Some(true) || n == 0 => String::new(),
                1 => " (1 hint)".into(),
                n => format!(" ({n} hints)"),
            };
            let first_line = p.question.lines().next().unwrap_or("");
            let room = (area.width as usize).saturating_sub(16 + hint_note.chars().count());
            let short: String = first_line.chars().take(room).collect();
            lines.push(Line::from(vec![
                match r {
                    Some(true) => Span::styled(" ✔ ", Style::new().fg(theme::GOOD)),
                    _ => Span::styled(" ✘ ", Style::new().fg(theme::BAD)),
                },
                Span::styled(format!("{:>2}. ", i + 1), theme::dim()),
                Span::raw(short),
                Span::styled(hint_note, theme::dim()),
            ]));
        }
        lines.push(Line::default());
        if let Some(p) = store.lesson(&lesson.id) {
            lines.push(Line::from(Span::styled(
                format!(
                    "All-time: {} of {} problems solved at least once · best session {}/{} · {} session(s)",
                    store.solved_in(lesson),
                    total,
                    fmt_num(p.best_session()),
                    total,
                    p.attempts
                ),
                theme::dim(),
            )));
            if store.lesson_complete(lesson) {
                lines.push(Line::from(Span::styled(
                    "Lesson complete ✔",
                    Style::new().fg(theme::GOOD).add_modifier(Modifier::BOLD),
                )));
            } else if !p.read {
                lines.push(Line::from(Span::styled("Tip: read the lesson to the end to complete it.", theme::dim())));
            }
        }
        lines.push(Line::default());
        let next = course.neighbour(&lesson.id, 1).map(|l| format!(" · n next lesson ({})", l.title)).unwrap_or_default();
        lines.push(Line::from(Span::styled(format!("Enter back to the lesson · r retry{next}"), theme::dim())));
        f.render_widget(
            Paragraph::new(lines).wrap(Wrap { trim: false }).block(
                Block::bordered()
                    .title(Span::styled(format!(" Practice · {} {} ", lesson.number, lesson.title), theme::title()))
                    .border_style(theme::dim())
                    .padding(Padding::new(2, 2, 1, 1)),
            ),
            area,
        );
    }
}

impl PracticeView {
    fn draw_review_summary(&self, f: &mut Frame, area: Rect, course: &Course, store: &Store) {
        let total = self.problems.len();
        let remembered = self.score();
        let today = progress::day_number();
        let colour = if remembered == total { theme::GOOD } else { theme::HEADING };
        let mut lines = vec![
            Line::from(Span::styled(
                "Review complete",
                Style::new().fg(theme::ACCENT).add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
            )),
            Line::default(),
        ];
        if total == 0 {
            lines.push(Line::from("Nothing was due."));
        } else {
            lines.push(Line::from(vec![
                Span::raw("Remembered: "),
                Span::styled(format!("{remembered} of {total}"), Style::new().fg(colour).add_modifier(Modifier::BOLD)),
                Span::styled(
                    "  · solved cleanly, a problem comes back later each time; a slip brings it back tomorrow",
                    theme::dim(),
                ),
            ]));
            lines.push(Line::default());
        }
        for (i, (r, p)) in self.results.iter().zip(&self.problems).enumerate() {
            let lesson = course.lesson(&self.lessons[i]);
            let number = lesson.map_or(String::new(), |l| l.number.clone());
            let when = store
                .data
                .reviews
                .get(&format!("{}/{}", self.lessons[i], p.id))
                .map(|c| match c.due.saturating_sub(today) {
                    0 => "due again today".to_string(),
                    1 => "back tomorrow".to_string(),
                    n => format!("back in {n} days"),
                })
                .unwrap_or_default();
            let first_line = p.question.lines().next().unwrap_or("").replace("**", "").replace('`', "");
            let room = (area.width as usize).saturating_sub(30 + when.chars().count());
            let short: String = first_line.chars().take(room).collect();
            lines.push(Line::from(vec![
                match r {
                    Some(true) if self.hints_used[i] == 0 => Span::styled(" ✔ ", Style::new().fg(theme::GOOD)),
                    Some(true) => Span::styled(" ◐ ", Style::new().fg(theme::HEADING)),
                    _ => Span::styled(" ✘ ", Style::new().fg(theme::BAD)),
                },
                Span::styled(format!("{number:<7}"), theme::dim()),
                Span::raw(format!("{short}  ")),
                Span::styled(when, theme::dim()),
            ]));
        }
        lines.push(Line::default());
        let still_due = store.due_reviews(course, today).len();
        lines.push(Line::from(Span::styled(
            match (still_due, store.next_review_day(today)) {
                (0, Some(day)) if day == today + 1 => "Nothing more is due today. Next review: tomorrow.".to_string(),
                (0, Some(day)) => format!("Nothing more is due today. Next review: in {} days.", day - today),
                (0, None) => "Nothing more is due.".to_string(),
                (n, _) => format!("{n} more due today: press r on the course map to carry on."),
            },
            theme::dim(),
        )));
        lines.push(Line::default());
        lines.push(Line::from(Span::styled("Enter back to the course map", theme::dim())));
        f.render_widget(
            Paragraph::new(lines).wrap(Wrap { trim: false }).block(
                Block::bordered()
                    .title(Span::styled(" Review ", theme::title()))
                    .border_style(theme::dim())
                    .padding(Padding::new(2, 2, 1, 1)),
            ),
            area,
        );
    }
}

/// The lesson's problems for one session, generated ones drawn with `seed`./// The lesson's problems for one session, generated ones drawn with `seed`.
fn variants(lesson: &Lesson, seed: u64) -> Vec<Problem> {
    lesson.problems.iter().enumerate().map(|(i, p)| p.variant(seed.wrapping_add(i as u64))).collect()
}

#[cfg(test)]
mod tests {
    use super::super::testkit::*;
    use super::*;

    fn correct(part: &crate::curriculum::Part) -> String {
        part.answer.canonical_input()
    }

    fn typed(view: &mut PracticeView, text: &str, course: &Course, store: &mut Store) {
        for c in text.chars() {
            view.on_key(key(KeyCode::Char(c)), course, store);
        }
    }

    #[test]
    fn wrong_answers_reveal_hints_and_do_not_advance() {
        let course = Course::load().unwrap();
        let mut store = temp_store("practice-wrong");
        let lesson = course.lessons().find(|l| !l.problems[0].hints.is_empty()).unwrap();
        let mut view = PracticeView::new(lesson);
        typed(&mut view, "definitely wrong", &course, &mut store);
        view.on_key(key(KeyCode::Enter), &course, &mut store);
        // unparseable input for numeric problems is "invalid", otherwise "incorrect"; neither advances
        assert_eq!((view.index, view.part, view.phase), (0, 0, Phase::Answering));
        assert!(view.feedback.is_some());
        view.on_key(key(KeyCode::Tab), &course, &mut store);
        assert!(view.hints_shown >= 1);
        assert!(store.lesson(&lesson.id).is_none_or(|p| p.solved.is_empty()));
        // backspace and Ctrl+U edit the input
        view.on_key(key(KeyCode::Backspace), &course, &mut store);
        assert_eq!(view.input, "definitely wron");
        view.on_key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL), &course, &mut store);
        assert!(view.input.is_empty());
    }

    #[test]
    fn revealing_or_skipping_does_not_count_as_solved() {
        let course = Course::load().unwrap();
        let mut store = temp_store("practice-reveal");
        let lesson = course.lessons().next().unwrap();
        let mut view = PracticeView::new(lesson);
        view.on_key(key(KeyCode::F(2)), &course, &mut store);
        assert_eq!(view.phase, Phase::Review);
        assert_eq!(view.results[0], Some(false));
        view.on_key(key(KeyCode::Enter), &course, &mut store);
        assert_eq!(view.index, 1);
        view.on_key(KeyEvent::new(KeyCode::Char('n'), KeyModifiers::CONTROL), &course, &mut store);
        assert_eq!(view.index, 2);
        assert_eq!(view.score(), 0);
        assert!(store.lesson(&lesson.id).is_none_or(|p| p.solved.is_empty()));
        let _ = std::fs::remove_dir_all(store.path.parent().unwrap());
    }

    #[test]
    fn hints_reduce_the_session_score() {
        let course = Course::load().unwrap();
        let mut store = temp_store("practice-hints");
        let lesson = course.lessons().find(|l| l.problems.len() >= 2 && !l.problems[0].hints.is_empty()).unwrap();
        let mut view = PracticeView::new(lesson);
        // a hint on the first problem, none on the rest
        view.on_key(key(KeyCode::Tab), &course, &mut store);
        assert_eq!(view.hints_shown, 1);
        for i in 0..lesson.problems.len() {
            for part in view.problems[i].parts.clone().iter() {
                typed(&mut view, &correct(part), &course, &mut store);
                view.on_key(key(KeyCode::Enter), &course, &mut store);
            }
            view.on_key(key(KeyCode::Enter), &course, &mut store);
        }
        let total = lesson.problems.len();
        assert_eq!(view.score(), total);
        assert_eq!(view.credit(), total as f64 - 0.25);
        assert_eq!(store.fewest_hints(&lesson.id, &lesson.problems[0].id), Some(1));
        assert_eq!(store.fewest_hints(&lesson.id, &lesson.problems[1].id), Some(0));
        assert_eq!(store.lesson(&lesson.id).unwrap().best_credit, total as f64 - 0.25);

        let mut terminal = ratatui::Terminal::new(ratatui::backend::TestBackend::new(120, 50)).unwrap();
        terminal.draw(|f| view.draw(f, f.area(), &course, &store)).unwrap();
        let text: String = terminal.backend().buffer().content().iter().map(|c| c.symbol()).collect();
        assert!(text.contains(&format!("Score: {} / {total}", fmt_num(total as f64 - 0.25))), "{text}");
        assert!(text.contains("1 hint used") && text.contains("(1 hint)"), "{text}");
        assert!(text.contains("Try again without hints"), "{text}");
        let _ = std::fs::remove_dir_all(store.path.parent().unwrap());
    }

    #[test]
    fn pasting_answers_and_copying_solutions() {
        let course = Course::load().unwrap();
        let mut store = temp_store("practice-paste");
        let lesson = course.lessons().next().unwrap();
        let mut view = PracticeView::new(lesson);
        let answer = correct(&view.problems[0].parts[0]);
        view.paste(&format!("  {answer}\r\n"));
        assert_eq!(view.input, answer, "pasted as one trimmed line");
        view.paste(&"9".repeat(500));
        assert_eq!(view.input.chars().count(), 80, "within the length limit");
        view.on_key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL), &course, &mut store);
        view.paste(&answer);
        for _ in 1..lesson.problems[0].parts.len() {
            view.on_key(key(KeyCode::Enter), &course, &mut store);
            view.paste(&correct(&view.problems[0].parts[view.part].clone()));
        }
        view.on_key(key(KeyCode::Enter), &course, &mut store);
        assert_eq!(view.phase, Phase::Review);
        view.paste("ignored while reviewing");
        assert!(view.input.is_empty());
        match view.on_key(key(KeyCode::Char('y')), &course, &mut store) {
            Action::Copy(text) => {
                assert!(!text.is_empty() && !text.contains("**"));
                assert_eq!(text, view.problems[0].solution.replace("**", "").replace('`', ""));
            }
            other => panic!("expected a copy, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(store.path.parent().unwrap());
    }

    #[test]
    fn generated_problems_get_new_numbers_each_session() {
        let course = Course::load().unwrap();
        let mut store = temp_store("practice-generated");
        let lesson = course.lessons().find(|l| l.problems.iter().any(|p| p.template.is_some())).unwrap();
        let idx = lesson.problems.iter().position(|p| p.template.is_some()).unwrap();
        let questions: std::collections::BTreeSet<String> =
            (0..20).map(|seed| variants(lesson, seed)[idx].question.clone()).collect();
        assert!(questions.len() > 5, "sessions see different numbers: {questions:?}");

        // answering this session's variant counts as solving the problem
        let mut view = PracticeView::new(lesson);
        view.problems = variants(lesson, 12345);
        view.start_problem(idx);
        for part in view.problems[idx].parts.clone() {
            typed(&mut view, &correct(&part), &course, &mut store);
            view.on_key(key(KeyCode::Enter), &course, &mut store);
        }
        assert_eq!(view.results[idx], Some(true));
        assert!(store.is_solved(&lesson.id, &lesson.problems[idx].id), "the id is the same for every variant");

        // retrying draws new numbers
        let before = view.problems[idx].question.clone();
        view.phase = Phase::Summary;
        let mut changed = false;
        for _ in 0..5 {
            std::thread::sleep(std::time::Duration::from_millis(2));
            view.on_key(key(KeyCode::Char('r')), &course, &mut store);
            changed |= view.problems[idx].question != before;
            view.phase = Phase::Summary;
        }
        assert!(changed, "a retry draws a new variant");
        let _ = std::fs::remove_dir_all(store.path.parent().unwrap());
    }

    #[test]
    fn multi_step_problems_advance_one_step_at_a_time() {
        let course = Course::load().unwrap();
        let mut store = temp_store("practice-steps");
        let (lesson, idx) = course
            .lessons()
            .find_map(|l| l.problems.iter().position(|p| p.parts.len() >= 2).map(|i| (l, i)))
            .expect("the course contains multi-step problems");
        let mut view = PracticeView::new(lesson);
        view.start_problem(idx);
        let problem = &lesson.problems[idx];
        for (i, part) in problem.parts.iter().enumerate() {
            assert_eq!(view.part, i);
            assert_eq!(view.phase, Phase::Answering);
            typed(&mut view, &correct(part), &course, &mut store);
            view.on_key(key(KeyCode::Enter), &course, &mut store);
        }
        assert_eq!(view.phase, Phase::Review);
        assert_eq!(view.results[idx], Some(true));
        assert!(store.is_solved(&lesson.id, &problem.id));
        let _ = std::fs::remove_dir_all(store.path.parent().unwrap());
    }

    #[test]
    fn retry_restarts_and_attempts_are_counted_once_per_session() {
        let course = Course::load().unwrap();
        let mut store = temp_store("practice-retry");
        let lesson = course.lessons().next().unwrap();
        let mut view = PracticeView::new(lesson);
        for _ in 0..lesson.problems.len() {
            view.on_key(KeyEvent::new(KeyCode::Char('n'), KeyModifiers::CONTROL), &course, &mut store);
        }
        assert_eq!(view.phase, Phase::Summary);
        assert_eq!(store.lesson(&lesson.id).unwrap().attempts, 1);
        view.on_key(key(KeyCode::Char('r')), &course, &mut store);
        assert_eq!((view.phase, view.index), (Phase::Answering, 0));
        assert!(view.results.iter().all(|r| r.is_none()));
        let next = course.neighbour(&lesson.id, 1).unwrap().id.clone();
        for _ in 0..lesson.problems.len() {
            view.on_key(KeyEvent::new(KeyCode::Char('n'), KeyModifiers::CONTROL), &course, &mut store);
        }
        assert_eq!(store.lesson(&lesson.id).unwrap().attempts, 2);
        assert_eq!(view.on_key(key(KeyCode::Char('n')), &course, &mut store), Action::OpenLesson(next));
        let _ = std::fs::remove_dir_all(store.path.parent().unwrap());
    }
}
