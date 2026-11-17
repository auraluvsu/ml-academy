//! ML Academy as a desktop application: the same screens and keys as the
//! terminal version, in its own window, in charcoal and jade.

// A Windows GUI program: do not open a console window alongside it.
#![cfg_attr(windows, windows_subsystem = "windows")]

use ml_academy::gui::{self, Options};
use ml_academy::progress;
use std::process::ExitCode;

/// With no console to print to, problems are written to a log file beside
/// the saved progress so they can still be diagnosed.
fn log_problem(text: &str) {
    eprintln!("ml-academy: {text}");
    let path = progress::default_path().with_file_name("error.log");
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let _ = std::fs::write(path, format!("{text}\n"));
}

fn main() -> ExitCode {
    std::panic::set_hook(Box::new(|info| log_problem(&format!("unexpected error: {info}"))));
    let smoke_test = std::env::args().any(|a| a == "--smoke-test");
    match gui::run(Options { smoke_test }) {
        Ok(report) => {
            if smoke_test {
                println!("smoke test ok: {report}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            log_problem(&e);
            ExitCode::from(1)
        }
    }
}
