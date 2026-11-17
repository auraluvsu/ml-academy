# Fuzzing

Coverage-guided fuzz targets for everything a learner can type, and for the
chapter-file parser. They need nightly Rust and
[cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz):

```sh
rustup toolchain install nightly
cargo install cargo-fuzz
cargo +nightly fuzz list
cargo +nightly fuzz run answer_check -- -max_total_time=300
```

| Target | Feeds arbitrary input to |
| --- | --- |
| `expr` | `expr::parse`, `eval`, `variables` and `answer::equivalent` |
| `answer_check` | `Answer::check` for one answer of every kind (the first byte picks which) and `parse_number` |
| `answer_spec` | `Answer::parse_spec` (the `A:` lines in `content/`), then checks the answer against its own display |
| `chapter` | `curriculum::parser::parse_chapter` |

A crash leaves its input in `fuzz/artifacts/<target>/`. Reproduce it with
`cargo +nightly fuzz run <target> <file>`, fix it, and add the input as a
regression test next to the code it broke (see
`huge_or_deeply_nested_input_is_an_error_not_a_crash` in `src/engine/expr.rs`).

`tests/robustness.rs` runs a quicker, non-guided version of the same checks
on stable Rust as part of `cargo test`.
