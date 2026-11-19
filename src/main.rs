//! ML Academy — a self-paced terminal course from GCSE maths to neural
//! networks, with every lesson, problem, dataset and model embedded in one
//! native binary.

use ml_academy::{cli, curriculum, progress, ui};
use std::io::IsTerminal;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match cli::parse(&args) {
        Ok(cli::Command::Run) => run_tui(),
        Ok(command) => cli::execute(command, &mut std::io::stdout()),
        Err(message) => {
            eprintln!("ml-academy: {message}\n\n{}", cli::USAGE);
            ExitCode::from(2)
        }
    }
}

fn run_tui() -> ExitCode {
    if !std::io::stdout().is_terminal() || !std::io::stdin().is_terminal() {
        eprintln!(
            "ml-academy is an interactive terminal application and needs a real terminal.\n\
             Run it directly in a terminal window, or try `ml-academy --help` for non-interactive commands."
        );
        return ExitCode::from(1);
    }
    let course = match curriculum::Course::load() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("ml-academy: the embedded course failed to load: {e}");
            return ExitCode::from(1);
        }
    };
    let store = progress::Store::load(progress::default_path());
    let mut app = ui::App::new(course, store);

    // `ratatui::init` enters the alternate screen, enables raw mode and
    // installs a panic hook that restores the terminal first.
    let mut terminal = ratatui::init();
    // pasted text arrives as one event rather than as a stream of key presses
    let _ = ratatui::crossterm::execute!(std::io::stdout(), ratatui::crossterm::event::EnableBracketedPaste);
    let result = ui::run(&mut terminal, &mut app);
    let _ = ratatui::crossterm::execute!(
        std::io::stdout(),
        ratatui::crossterm::event::DisableBracketedPaste,
        // in case the loop stopped early with the mouse still captured
        ratatui::crossterm::event::DisableMouseCapture
    );
    ratatui::restore();

    app.finish();
    match (result, app.store.last_error.take()) {
        (Err(e), _) => {
            eprintln!("ml-academy: terminal error: {e}");
            ExitCode::from(1)
        }
        (Ok(()), Some(e)) => {
            eprintln!("ml-academy: {e}");
            ExitCode::from(1)
        }
        (Ok(()), None) => {
            println!("Progress saved to {}. See you next time!", app.store.path.display());
            ExitCode::SUCCESS
        }
    }
}
