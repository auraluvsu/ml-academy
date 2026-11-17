//! Parse arbitrary text as a chapter file from `content/`.
#![no_main]

use libfuzzer_sys::fuzz_target;
use ml_academy::curriculum::parser;

fuzz_target!(|text: &str| {
    let _ = parser::parse_chapter(text, 1, 1);
});
