//! Parse arbitrary text as an answer spec (`A:` lines in the content) and,
//! when it parses, check the answer against its own display form.
#![no_main]

use libfuzzer_sys::fuzz_target;
use ml_academy::engine::answer::Answer;

fuzz_target!(|text: &str| {
    if let Ok(answer) = Answer::parse_spec(text) {
        let _ = answer.format_hint();
        let shown = answer.display();
        let _ = answer.check(&shown);
    }
});
