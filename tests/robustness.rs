//! Random and mutated input for everything a learner can type into: the
//! expression parser, the number reader, the answer-spec parser and every
//! answer checker in the course. None of them may panic, overflow the stack
//! or take noticeably long, whatever is typed or pasted.
//!
//! This runs a fixed number of cases on every `cargo test`; set
//! `ML_ACADEMY_ROBUSTNESS_CASES` (and optionally `ML_ACADEMY_ROBUSTNESS_SEED`)
//! to run more. The cargo-fuzz targets in `fuzz/` explore the same entry
//! points with coverage guidance.

use ml_academy::curriculum::Course;
use ml_academy::engine::answer::{self, Answer};
use ml_academy::engine::expr;
use ml_academy::engine::rng::Rng;
use std::time::{Duration, Instant};

/// Fragments that exercise the tokeniser, the number reader and the answer
/// formats: digits, operators, brackets, names, unicode symbols and junk.
const PIECES: &[&str] = &[
    "0",
    "1",
    "2",
    "7",
    "9",
    "10",
    ".",
    "5",
    "e",
    "E",
    "e-",
    "1e308",
    "1e-308",
    "+",
    "-",
    "*",
    "/",
    "^",
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
    ",",
    ";",
    " ",
    "  ",
    "\n",
    "\t",
    "x",
    "y",
    "s",
    "t",
    "z",
    "sqrt",
    "sqrt(",
    "sin",
    "cos",
    "ln",
    "log",
    "max(",
    "min(",
    "sigmoid(",
    "pi",
    "inf",
    "-inf",
    "infinity",
    "oo",
    "∞",
    "∅",
    "≤",
    "≥",
    "<",
    ">",
    "<=",
    ">=",
    "=",
    "=>",
    "%",
    "£",
    "$",
    "°",
    "×",
    "÷",
    "·",
    "²",
    "³",
    "√",
    "π",
    "−",
    "–",
    "|",
    "!",
    "?",
    "~",
    "1 1/2",
    "-2 3/4",
    "3.2 x 10^5",
    "x = ",
    "[[",
    "]]",
    "],[",
    "((",
    "))",
    "é",
    "日",
    "\u{0}",
    "\u{feff}",
    "🙂",
    "NaN",
    "0/0",
    "1/0",
];

fn random_input(rng: &mut Rng) -> String {
    let n = 1 + rng.below(12);
    (0..n).map(|_| PIECES[rng.below(PIECES.len())]).collect()
}

/// Insert, delete, duplicate or replace a part of a real answer.
fn mutate(rng: &mut Rng, base: &str) -> String {
    let mut chars: Vec<char> = base.chars().collect();
    for _ in 0..1 + rng.below(3) {
        let at = rng.below(chars.len() + 1);
        match rng.below(4) {
            0 => chars.splice(at..at, PIECES[rng.below(PIECES.len())].chars()).for_each(drop),
            1 if at < chars.len() => {
                chars.remove(at);
            }
            2 if at < chars.len() => {
                let end = (at + 1 + rng.below(4)).min(chars.len());
                let copy: Vec<char> = chars[at..end].to_vec();
                chars.splice(at..at, copy).for_each(drop);
            }
            _ if at < chars.len() => chars[at] = PIECES[rng.below(PIECES.len())].chars().next().unwrap_or(' '),
            _ => {}
        }
    }
    chars.into_iter().collect()
}

/// Every answer kind; kinds this build doesn't know are simply skipped.
const KINDS: &[&str] = &["num", "mc", "text", "alg", "ineq", "list", "vec", "mat", "set", "interval"];

/// Everything that can be fed a learner's text. Panics propagate.
fn exercise(input: &str, answers: &[&Answer]) {
    if let Ok(e) = expr::parse(input) {
        let _ = expr::eval(&e, &|c| Some(c as u32 as f64 / 50.0));
        let _ = expr::variables(&e);
        let _ = answer::equivalent(&e, &e);
    }
    let _ = expr::eval_str(input);
    let _ = answer::parse_number(input);
    let _ = answer::normalize_text(input);
    for kind in KINDS {
        if let Ok(a) = Answer::parse_spec(&format!("{kind} {input}")) {
            let _ = a.check(input);
            let _ = a.check(&a.display());
            let _ = a.format_hint();
        }
    }
    for a in answers {
        let _ = a.check(input);
    }
}

#[test]
fn nothing_a_learner_types_can_crash_the_checkers() {
    let cases: usize = std::env::var("ML_ACADEMY_ROBUSTNESS_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(3000);
    let seed: u64 = std::env::var("ML_ACADEMY_ROBUSTNESS_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(31);
    let course = Course::load().expect("the course loads");
    let all: Vec<&Answer> = course.lessons().flat_map(|l| &l.problems).flat_map(|p| &p.parts).map(|p| &p.answer).collect();
    let mut rng = Rng::new(seed);

    let mut slowest = (Duration::ZERO, String::new());
    for case in 0..cases {
        // half fresh noise, half a real answer with a few things broken
        let input = if case % 2 == 0 {
            random_input(&mut rng)
        } else {
            let base = all[rng.below(all.len())].display();
            mutate(&mut rng, &base)
        };
        let answers: Vec<&Answer> = (0..6).map(|_| all[rng.below(all.len())]).collect();
        let start = Instant::now();
        exercise(&input, &answers);
        let took = start.elapsed();
        if took > slowest.0 {
            slowest = (took, input);
        }
    }
    assert!(slowest.0 < Duration::from_millis(250), "{:?} for {:?}", slowest.0, slowest.1);
}

#[test]
fn pasted_walls_of_text_are_rejected_quickly() {
    // one answer of each kind from the course
    let course = Course::load().expect("the course loads");
    let mut kinds: Vec<&Answer> = Vec::new();
    for a in course.lessons().flat_map(|l| &l.problems).flat_map(|p| &p.parts).map(|p| &p.answer) {
        if !kinds.iter().any(|k| std::mem::discriminant(*k) == std::mem::discriminant(a)) {
            kinds.push(a);
        }
    }
    for piece in ["(", "x", "1+", "-", "2^", "sqrt(", "[1],", "{1,", "9", "∞", " ", "😀"] {
        let input = piece.repeat(50_000);
        let start = Instant::now();
        exercise(&input, &kinds);
        assert!(start.elapsed() < Duration::from_secs(5), "{piece:?} x 50 000 took {:?}", start.elapsed());
    }
}
