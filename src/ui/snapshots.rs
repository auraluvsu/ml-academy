//! Text snapshots of every screen, in both colour skins, so a layout change
//! shows up as a readable diff in review instead of going unnoticed.
//!
//! Each screen is drawn at 120×36 and compared with
//! `tests/snapshots/<name>.txt` (trailing spaces trimmed). After an intended
//! change, rewrite them with
//!
//!     UPDATE_SNAPSHOTS=1 cargo test snapshots
//!
//! and review the changed files like any other diff. Screens that show the
//! date or a temporary path (statistics, help) are left out.

use super::testkit::{app, drive, screen};
use super::theme::{self, Skin};
use crate::labs;
use std::path::PathBuf;

const SIZE: (u16, u16) = (120, 36);

/// (name, screen to open, keys to press) — see `testkit::drive`.
const SCREENS: &[(&str, &str, &str)] = &[
    ("home", "", ""),
    ("home-module-3", "", "down*2,right"),
    ("lesson", "lesson:m1.c1.l1", ""),
    ("lesson-end", "lesson:m3.c4.l2", "pgdn*60"),
    ("practice", "practice:m1.c1.l1", ""),
    ("practice-hint", "practice:m2.c1.l2", "tab,999,enter"),
    ("practice-solution", "practice:m1.c1.l1", "f2"),
    ("search", "", "/,gradient descent"),
    ("glossary", "", "g"),
    ("bookmarks", "", "m"),
    ("exam", "exam:1", ""),
    ("exam-question", "exam:1", "enter"),
    ("exam-results", "exam:1", "enter,skip*12,down*2"),
    ("settings", "", "o"),
    ("settings-light", "", "o,right"),
];

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("snapshots")
}

fn render(target: &str, keys: &str) -> String {
    let mut app = app(&format!("snapshot-{}", target.replace(':', "-")));
    drive(&mut app, target, keys);
    let text = screen(&mut app, SIZE.0, SIZE.1);
    let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
    text.lines().map(str::trim_end).collect::<Vec<_>>().join("\n") + "\n"
}

/// The first few differing lines, for the failure message.
fn diff(expected: &str, actual: &str) -> String {
    let (e, a): (Vec<&str>, Vec<&str>) = (expected.lines().collect(), actual.lines().collect());
    let mut out = String::new();
    let mut shown = 0;
    for i in 0..e.len().max(a.len()) {
        let (x, y) = (e.get(i).copied().unwrap_or(""), a.get(i).copied().unwrap_or(""));
        if x != y && shown < 6 {
            out.push_str(&format!("  line {:>2} -{x}\n          +{y}\n", i + 1));
            shown += 1;
        }
    }
    out
}

#[test]
fn screens_match_their_snapshots() {
    let update = std::env::var_os("UPDATE_SNAPSHOTS").is_some();
    let mut cases: Vec<(String, String, String)> =
        SCREENS.iter().map(|(n, t, k)| (n.to_string(), t.to_string(), k.to_string())).collect();
    cases.extend(labs::LABS.iter().map(|l| (format!("lab-{}", l.id), format!("lab:{}", l.id), String::new())));

    let mut failures = Vec::new();
    for skin in [Skin::Classic, Skin::Jade] {
        theme::set_skin(skin);
        for (name, target, keys) in &cases {
            let name = if skin == Skin::Jade { format!("{name}-jade") } else { name.clone() };
            let path = dir().join(format!("{name}.txt"));
            let actual = render(target, keys);
            if update {
                std::fs::create_dir_all(dir()).unwrap();
                std::fs::write(&path, &actual).unwrap();
                continue;
            }
            match std::fs::read_to_string(&path) {
                Ok(expected) if expected == actual => {}
                Ok(expected) => failures.push(format!("{name} changed:\n{}", diff(&expected, &actual))),
                Err(_) => failures.push(format!("{name}: no snapshot yet")),
            }
        }
    }
    theme::set_skin(Skin::Classic);
    assert!(
        failures.is_empty(),
        "{} screen(s) differ from tests/snapshots (rerun with UPDATE_SNAPSHOTS=1 if the change is intended):\n\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn every_snapshot_file_belongs_to_a_screen() {
    // a renamed or removed screen must not leave a stale file behind
    let mut names: Vec<String> = SCREENS.iter().map(|s| s.0.to_string()).collect();
    names.extend(labs::LABS.iter().map(|l| format!("lab-{}", l.id)));
    let expected: Vec<String> = names.iter().flat_map(|n| [format!("{n}.txt"), format!("{n}-jade.txt")]).collect();
    for entry in std::fs::read_dir(dir()).expect("tests/snapshots exists") {
        let file = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(expected.contains(&file), "tests/snapshots/{file} isn't a snapshot of any screen any more");
    }
}
