//! Parse and evaluate arbitrary text as an expression.
#![no_main]

use libfuzzer_sys::fuzz_target;
use ml_academy::engine::{answer, expr};

fuzz_target!(|text: &str| {
    let _ = expr::eval_str(text);
    if let Ok(e) = expr::parse(text) {
        let _ = expr::eval(&e, &|c| Some(c as u32 as f64 / 50.0));
        let _ = expr::variables(&e);
        let _ = answer::equivalent(&e, &e);
    }
});
