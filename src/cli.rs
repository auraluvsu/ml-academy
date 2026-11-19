//! Command-line handling. Running with no arguments starts the TUI; the
//! flags below are non-interactive helpers.

use crate::curriculum::Course;
use crate::engine::answer::Answer;
use crate::engine::rng::Rng;
use crate::engine::{calculus, expr, linalg, stats};
use crate::labs;
use crate::ml::data;
use crate::ml::linreg::{LinearRegression, closed_form_1d};
use crate::ml::logreg::LogisticRegression;
use crate::ml::mlp::{Activation, Mlp, OutputKind, TrainConfig};
use crate::ml::optim::OptKind;
use crate::progress::{self, Store};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

pub const USAGE: &str = "\
ML Academy — from GCSE maths to neural networks, in your terminal.

USAGE:
    ml-academy                 start the interactive course
    ml-academy --outline       print the full curriculum
    ml-academy --progress      print a summary of your saved progress
    ml-academy --selftest      train the three capstone models headlessly and check the content
    ml-academy --reset-progress
                               delete saved progress (asks nothing; a backup is kept)
    ml-academy --export-progress <file>
                               copy your progress to a file, e.g. to move it to another computer
    ml-academy --import-progress <file>
                               merge progress from such a file into yours (nothing is lost)
    ml-academy --help          show this message
    ml-academy --version       show the version

FILES:
    Progress is saved to ~/.local/share/ml-academy/progress.json
    (set ML_ACADEMY_DATA_DIR to use a different directory).";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    Run,
    Help,
    Version,
    Outline,
    Progress,
    SelfTest,
    Reset,
    Export(PathBuf),
    Import(PathBuf),
}

pub fn parse(args: &[String]) -> Result<Command, String> {
    match args {
        [] => Ok(Command::Run),
        [one] => match one.as_str() {
            "-h" | "--help" | "help" => Ok(Command::Help),
            "-V" | "--version" => Ok(Command::Version),
            "--outline" => Ok(Command::Outline),
            "--progress" => Ok(Command::Progress),
            "--selftest" => Ok(Command::SelfTest),
            "--reset-progress" => Ok(Command::Reset),
            "--export-progress" | "--import-progress" => Err(format!("{one} needs a file name")),
            other => Err(format!("unknown argument '{other}'")),
        },
        [flag, file] if flag == "--export-progress" => Ok(Command::Export(PathBuf::from(file))),
        [flag, file] if flag == "--import-progress" => Ok(Command::Import(PathBuf::from(file))),
        _ => Err("expected one option (two for --export-progress and --import-progress)".into()),
    }
}

pub fn execute(command: Command, out: &mut dyn Write) -> ExitCode {
    let result = match command {
        Command::Run => Ok(true),
        Command::Help => writeln!(out, "{USAGE}").map(|_| true),
        Command::Version => writeln!(out, "ml-academy {}", env!("CARGO_PKG_VERSION")).map(|_| true),
        Command::Outline => outline(out).map(|_| true),
        Command::Progress => show_progress(out).map(|_| true),
        Command::SelfTest => selftest(out),
        Command::Reset => reset(out).map(|_| true),
        Command::Export(file) => export(out, &progress::default_path(), &file),
        Command::Import(file) => import(out, &progress::default_path(), &file),
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("ml-academy: {e}");
            ExitCode::from(1)
        }
    }
}

fn load_course() -> std::io::Result<Course> {
    Course::load().map_err(std::io::Error::other)
}

fn outline(out: &mut dyn Write) -> std::io::Result<()> {
    let course = load_course()?;
    for m in &course.modules {
        writeln!(out, "\nMODULE {} — {}", m.number, m.title)?;
        writeln!(out, "  {}", m.blurb)?;
        for (ci, ch) in m.chapters.iter().enumerate() {
            writeln!(out, "\n  {}.{}  {}", m.number, ci + 1, ch.title)?;
            for l in &ch.lessons {
                writeln!(out, "      {:<7} {:<58} {:>2} problems", l.number, l.title, l.problems.len())?;
            }
            for lab in &ch.labs {
                if let Some(info) = labs::info(lab) {
                    writeln!(out, "      lab     {}", info.title)?;
                }
            }
        }
    }
    writeln!(
        out,
        "\n{} lessons · {} practice problems · {} labs · {} lab missions",
        course.total_lessons(),
        course.total_problems(),
        labs::LABS.len(),
        labs::total_missions()
    )
}

fn show_progress(out: &mut dyn Write) -> std::io::Result<()> {
    let course = load_course()?;
    let mut store = Store::load(progress::default_path());
    store.upgrade(&course);
    writeln!(out, "Progress file: {}", store.path.display())?;
    if let Some(e) = &store.last_error {
        writeln!(out, "warning: {e}")?;
    }
    for m in &course.modules {
        let lessons: Vec<_> = m.chapters.iter().flat_map(|c| &c.lessons).collect();
        let complete = lessons.iter().filter(|l| store.lesson_complete(l)).count();
        let solved: usize = lessons.iter().map(|l| store.solved_in(l)).sum();
        let problems: usize = lessons.iter().map(|l| l.problems.len()).sum();
        writeln!(
            out,
            "  Module {} {:<42} lessons {:>2}/{:<2}  problems {:>3}/{:<3}",
            m.number,
            m.title,
            complete,
            lessons.len(),
            solved,
            problems
        )?;
    }
    writeln!(out, "  Lab missions completed: {}/{}", store.missions_done(), labs::total_missions())?;
    let due = store.due_reviews(&course, progress::day_number()).len();
    writeln!(out, "  Review queue: {} problem(s), {due} due today", store.data.reviews.len())
}

fn reset(out: &mut dyn Write) -> std::io::Result<()> {
    let path = progress::default_path();
    if path.exists() {
        let backup = progress::backup(&path)?;
        Store::reset(&path)?;
        writeln!(out, "Progress reset. A backup was kept at {}", backup.display())
    } else {
        writeln!(out, "No saved progress at {} — nothing to reset.", path.display())
    }
}

fn export(out: &mut dyn Write, store_path: &Path, file: &Path) -> std::io::Result<bool> {
    let mut store = Store::load(store_path.to_path_buf());
    match store.export_to(file) {
        Ok(()) => writeln!(out, "Progress exported to {}", file.display()).map(|_| true),
        Err(e) => writeln!(out, "Export failed: {e}").map(|_| false),
    }
}

fn import(out: &mut dyn Write, store_path: &Path, file: &Path) -> std::io::Result<bool> {
    let course = load_course()?;
    let mut store = Store::load(store_path.to_path_buf());
    store.upgrade(&course);
    match store.import_from(file, &course) {
        Ok(summary) => writeln!(out, "Imported {}: {summary}.", file.display()).map(|_| true),
        Err(e) => writeln!(out, "Import failed: {e}").map(|_| false),
    }
}

/// Train the three capstone models without a terminal and report whether
/// each reaches its target. Returns Ok(false) if any check fails.
fn selftest(out: &mut dyn Write) -> std::io::Result<bool> {
    let mut ok = true;
    let mut check = |out: &mut dyn Write, name: &str, pass: bool, detail: String| -> std::io::Result<()> {
        ok &= pass;
        writeln!(out, "  [{}] {name}: {detail}", if pass { "PASS" } else { "FAIL" })
    };

    writeln!(out, "Course content")?;
    let course = load_course()?;
    let thin = course.lessons().filter(|l| l.problems.len() < 5).count();
    check(
        out,
        "curriculum",
        course.modules.len() == 6 && thin == 0,
        format!(
            "{} modules, {} lessons, {} problems, {} lessons with fewer than 5 problems",
            course.modules.len(),
            course.total_lessons(),
            course.total_problems(),
            thin
        ),
    )?;
    check(
        out,
        "labs",
        labs::LABS.iter().all(|l| labs::create(l.id).is_some()),
        format!("{} labs, {} missions", labs::LABS.len(), labs::total_missions()),
    )?;

    // Recompute every numeric answer that carries an independent check, and
    // make sure each stored answer is accepted by its own validator.
    let (mut recomputed, mut mismatched, mut rejected) = (0, 0, 0);
    for l in course.lessons() {
        for p in &l.problems {
            for part in &p.parts {
                let own = part.answer.canonical_input();
                if !part.answer.check(&own).is_correct() {
                    rejected += 1;
                }
                if let (Some(v), Answer::Num { value, tol }) = (&part.verify, &part.answer) {
                    recomputed += 1;
                    match expr::eval_str(v) {
                        Ok(x) if (x - value).abs() <= tol.max(1e-9) => {}
                        _ => mismatched += 1,
                    }
                }
            }
        }
    }
    check(
        out,
        "answers",
        mismatched == 0 && rejected == 0,
        format!("{recomputed} numeric answers recomputed independently, {mismatched} mismatches, {rejected} self-rejections"),
    )?;

    writeln!(out, "Maths engine")?;
    let close = |a: f64, b: f64| (a - b).abs() < 1e-6;
    let data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
    check(
        out,
        "statistics",
        close(stats::mean(&data), 5.0)
            && close(stats::median(&data), 4.5)
            && stats::modes(&data) == vec![4.0]
            && close(stats::range(&data), 7.0)
            && close(stats::variance(&data), 4.0)
            && close(stats::std_dev(&data), 2.0)
            && close(stats::sample_variance(&data), 32.0 / 7.0)
            && close(stats::z_score(130.0, 100.0, 15.0), 2.0)
            && (stats::normal_cdf(1.0, 0.0, 1.0) - stats::normal_cdf(-1.0, 0.0, 1.0) - 0.6827).abs() < 1e-3
            && (stats::normal_pdf(0.0, 0.0, 1.0) - 0.39894).abs() < 1e-4
            && (stats::bayes(0.9, 0.01, 0.05) - 0.153_846).abs() < 1e-5,
        "mean, median, mode, range, variance, sd, z-scores, normal curve, Bayes".into(),
    )?;
    let m = vec![vec![2.0, 0.0, 1.0], vec![1.0, 3.0, 2.0], vec![1.0, 1.0, 2.0]];
    let identity_ok = linalg::inverse(&m)
        .and_then(|inv| linalg::matmul(&m, &inv))
        .is_some_and(|prod| prod.iter().flatten().zip(linalg::identity(3).iter().flatten()).all(|(a, b)| close(*a, *b)));
    check(
        out,
        "linear algebra",
        identity_ok && close(linalg::det3(&m), 6.0) && linalg::transpose(&m)[0] == vec![2.0, 1.0, 1.0],
        "3×3 determinant, inverse (M·M⁻¹ = I), transpose".into(),
    )?;
    let poly = calculus::Polynomial(vec![-7.0, 5.0, -2.0, 3.0]);
    let slope = poly.differentiate().eval(2.0);
    let mut x = -4.0;
    for _ in 0..200 {
        x = calculus::descent_step(|x| 2.0 * (x - 3.0), x, 0.1);
    }
    check(
        out,
        "calculus",
        close(slope, 33.0) && (calculus::derivative(|x| poly.eval(x), 2.0) - slope).abs() < 1e-4 && close(x, 3.0),
        "power rule vs numerical derivative; gradient descent reaches the minimum".into(),
    )?;

    writeln!(out, "Capstone 1 — linear regressor (housing data, gradient descent)")?;
    let mut rng = Rng::new(11);
    let (x, y) = data::housing(80, 0.25, &mut rng);
    let xs: Vec<Vec<f64>> = x.iter().map(|v| vec![*v]).collect();
    let mut model = LinearRegression::new(1);
    for epoch in 0..=600 {
        if epoch % 150 == 0 {
            writeln!(out, "    epoch {epoch:>4}  mse {:.5}  w {:.4}  b {:.4}", model.mse(&xs, &y), model.w[0], model.b)?;
        }
        model.step(&xs, &y, 0.1);
    }
    let (w_star, b_star) = closed_form_1d(&x, &y);
    check(
        out,
        "matches least squares",
        (model.w[0] - w_star).abs() < 0.01 && (model.b - b_star).abs() < 0.01,
        format!("learned w={:.4}, b={:.4}; exact w={w_star:.4}, b={b_star:.4}; R²={:.3}", model.w[0], model.b, model.r2(&xs, &y)),
    )?;

    writeln!(out, "Capstone 2 — logistic classifier (two 2-D point clouds)")?;
    let (train, test) = data::two_blobs(100, 3.5, 0.9, &mut rng).split(0.25, &mut rng);
    let mut clf = LogisticRegression::new(2);
    for epoch in 0..=300 {
        if epoch % 100 == 0 {
            writeln!(
                out,
                "    epoch {epoch:>4}  loss {:.4}  train acc {:.1}%",
                clf.loss(&train.x, &train.y),
                100.0 * clf.accuracy(&train.x, &train.y)
            )?;
        }
        clf.step(&train.x, &train.y, 0.5);
    }
    let acc = clf.accuracy(&test.x, &test.y);
    check(out, "separates the clouds", acc >= 0.95, format!("test accuracy {:.1}%", 100.0 * acc))?;

    writeln!(out, "Capstone 3 — multi-layer perceptron (XOR, then 3×3 line patterns)")?;
    let xor = data::xor4();
    let mut net = Mlp::new(&[2, 4, 1], Activation::Tanh, OutputKind::Sigmoid, &mut rng);
    let cfg = TrainConfig { lr: 0.05, optimizer: OptKind::Adam, ..Default::default() };
    for epoch in 0..=1000 {
        if epoch % 250 == 0 {
            writeln!(
                out,
                "    epoch {epoch:>4}  loss {:.4}  acc {:.0}%",
                net.loss(&xor.x, &xor.y),
                100.0 * net.accuracy(&xor.x, &xor.y)
            )?;
        }
        net.train_epoch(&xor.x, &xor.y, &cfg, &mut rng);
    }
    check(
        out,
        "solves XOR",
        net.accuracy(&xor.x, &xor.y) == 1.0 && net.loss(&xor.x, &xor.y) < 0.05,
        format!("accuracy {:.0}%, loss {:.4}", 100.0 * net.accuracy(&xor.x, &xor.y), net.loss(&xor.x, &xor.y)),
    )?;
    let (train, test) = data::patterns(60, 0.25, &mut rng).split(0.25, &mut rng);
    let mut net = Mlp::new(&[9, 8, 4], Activation::Relu, OutputKind::Softmax, &mut rng);
    let cfg = TrainConfig { lr: 0.03, optimizer: OptKind::Adam, batch: 32, ..Default::default() };
    for _ in 0..200 {
        net.train_epoch(&train.x, &train.y, &cfg, &mut rng);
    }
    let acc = net.accuracy(&test.x, &test.y);
    check(out, "classifies line patterns", acc >= 0.95, format!("test accuracy {:.1}% over 4 classes", 100.0 * acc))?;

    writeln!(out, "{}", if ok { "\nAll self-tests passed." } else { "\nSome self-tests FAILED." })?;
    Ok(ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn argument_parsing() {
        assert_eq!(parse(&[]), Ok(Command::Run));
        assert_eq!(parse(&args(&["--help"])), Ok(Command::Help));
        assert_eq!(parse(&args(&["-V"])), Ok(Command::Version));
        assert_eq!(parse(&args(&["--outline"])), Ok(Command::Outline));
        assert_eq!(parse(&args(&["--selftest"])), Ok(Command::SelfTest));
        assert!(parse(&args(&["--bogus"])).is_err());
        assert!(parse(&args(&["--help", "--version"])).is_err());
        assert_eq!(parse(&args(&["--export-progress", "p.json"])), Ok(Command::Export("p.json".into())));
        assert_eq!(parse(&args(&["--import-progress", "p.json"])), Ok(Command::Import("p.json".into())));
        assert!(parse(&args(&["--import-progress"])).unwrap_err().contains("needs a file name"));
        assert!(parse(&args(&["--outline", "p.json"])).is_err());
    }

    #[test]
    fn export_and_import_commands() {
        let dir = std::env::temp_dir().join(format!("ml-academy-cli-transfer-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let course = Course::load().unwrap();
        let lesson = course.lessons().next().unwrap();
        let mut a = Store::load(dir.join("a").join("progress.json"));
        a.mark_solved(&lesson.id, &lesson.problems[0].id, 5);

        let file = dir.join("moved.json");
        let mut out = Vec::new();
        assert!(export(&mut out, &a.path, &file).unwrap());
        let b_path = dir.join("b").join("progress.json");
        assert!(import(&mut out, &b_path, &file).unwrap());
        assert!(!import(&mut out, &b_path, &dir.join("missing.json")).unwrap());
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("Progress exported to") && text.contains("1 newly solved problem(s)"), "{text}");
        assert!(text.contains("Import failed: could not read"), "{text}");
        assert!(Store::load(b_path).is_solved(&lesson.id, &lesson.problems[0].id));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn outline_lists_every_lesson() {
        let mut out = Vec::new();
        outline(&mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let course = Course::load().unwrap();
        for l in course.lessons() {
            assert!(text.contains(&l.title), "outline is missing '{}'", l.title);
        }
        assert!(text.contains("MODULE 6"));
    }

    #[test]
    fn selftest_passes() {
        let mut out = Vec::new();
        let ok = selftest(&mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(ok, "{text}");
        assert!(!text.contains("FAIL"));
        assert!(text.matches("[PASS]").count() >= 6);
    }
}
