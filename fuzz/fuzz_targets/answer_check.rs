//! Check arbitrary learner input against one answer of every kind. The first
//! byte picks the answer; the rest is what the learner typed.
#![no_main]

use libfuzzer_sys::fuzz_target;
use ml_academy::engine::answer::{self, Answer};

/// One spec per kind (kinds this build doesn't know are skipped).
const SPECS: &[&str] = &[
    "num 5/8",
    "num 3.2e5 ~100",
    "num -2.75",
    "mc B",
    "text overfitting | over-fitting",
    "alg 3x + 6",
    "alg (y - c)/m",
    "alg x^5",
    "ineq x <= -2",
    "list 3, -1",
    "vec 3, -1, 2",
    "mat 1, 2, 3; 4, 5, 6",
    "set {1, 2, 3}",
    "set {}",
    "interval [0, 1)",
    "interval (-inf, 3]",
];

fuzz_target!(|data: &[u8]| {
    let Some((&pick, rest)) = data.split_first() else { return };
    let Ok(answer) = Answer::parse_spec(SPECS[pick as usize % SPECS.len()]) else { return };
    let input = String::from_utf8_lossy(rest);
    let _ = answer.check(&input);
    let _ = answer::parse_number(&input);
});
