//! Persistent learner progress, stored as JSON in `progress.json` in the
//! directory chosen by [`default_path`].

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LessonProgress {
    /// The lesson text has been read to the end.
    pub read: bool,
    /// Completed practice sessions.
    pub attempts: u32,
    /// Best score in a single session.
    pub best_score: u32,
    pub total: u32,
    /// Problems solved at least once (indices into the lesson's problem list).
    pub solved: BTreeSet<usize>,
    pub last_attempt_at: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LabProgress {
    pub visits: u32,
    /// Ids of completed missions.
    pub missions: BTreeSet<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Progress {
    pub version: u32,
    pub lessons: BTreeMap<String, LessonProgress>,
    pub labs: BTreeMap<String, LabProgress>,
    pub last_lesson: Option<String>,
    pub started_at: u64,
    pub updated_at: u64,
}

pub fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Where progress lives: `~/.local/share/ml-academy` on Linux and
/// `%APPDATA%\\ml-academy` on Windows. `ML_ACADEMY_DATA_DIR` overrides both
/// (useful for tests and portable installs).
pub fn default_path() -> PathBuf {
    data_dir(
        std::env::var_os("ML_ACADEMY_DATA_DIR").map(PathBuf::from),
        std::env::var_os("APPDATA").map(PathBuf::from),
        std::env::var_os("HOME").map(PathBuf::from),
        cfg!(windows),
    )
    .join("progress.json")
}

fn data_dir(overridden: Option<PathBuf>, appdata: Option<PathBuf>, home: Option<PathBuf>, windows: bool) -> PathBuf {
    if let Some(dir) = overridden {
        return dir;
    }
    if windows {
        if let Some(dir) = appdata {
            return dir.join("ml-academy");
        }
    }
    home.unwrap_or_else(|| PathBuf::from(".")).join(".local").join("share").join("ml-academy")
}

#[derive(Debug)]
pub struct Store {
    pub path: PathBuf,
    pub data: Progress,
    /// Set if the last save failed, so the UI can warn instead of crashing.
    pub last_error: Option<String>,
}

impl Store {
    /// Load progress, starting fresh if the file is missing. A corrupt file
    /// is preserved as `progress.json.bak` rather than silently overwritten.
    pub fn load(path: PathBuf) -> Store {
        let mut last_error = None;
        let data = match std::fs::read_to_string(&path) {
            Ok(text) => match serde_json::from_str::<Progress>(&text) {
                Ok(p) => p,
                Err(e) => {
                    let backup = path.with_extension("json.bak");
                    let _ = std::fs::copy(&path, &backup);
                    last_error = Some(format!(
                        "progress file was unreadable ({e}); a copy was kept at {}",
                        backup.display()
                    ));
                    Progress::default()
                }
            },
            Err(_) => Progress::default(),
        };
        let mut store = Store { path, data, last_error };
        if store.data.started_at == 0 {
            store.data.started_at = now();
        }
        store.data.version = 1;
        store
    }

    /// Write atomically: to a temporary file first, then rename over the old one.
    pub fn save(&mut self) {
        self.data.updated_at = now();
        let result = (|| -> std::io::Result<()> {
            if let Some(dir) = self.path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            let json = serde_json::to_string_pretty(&self.data).map_err(std::io::Error::other)?;
            let tmp = self.path.with_extension("json.tmp");
            std::fs::write(&tmp, json)?;
            std::fs::rename(&tmp, &self.path)
        })();
        self.last_error = result.err().map(|e| format!("could not save progress to {}: {e}", self.path.display()));
    }

    pub fn reset(path: &Path) -> std::io::Result<bool> {
        match std::fs::remove_file(path) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e),
        }
    }

    pub fn lesson(&self, id: &str) -> Option<&LessonProgress> {
        self.data.lessons.get(id)
    }

    pub fn mark_read(&mut self, id: &str) {
        let entry = self.data.lessons.entry(id.to_string()).or_default();
        if !entry.read {
            entry.read = true;
            self.save();
        }
    }

    pub fn set_last_lesson(&mut self, id: &str) {
        if self.data.last_lesson.as_deref() != Some(id) {
            self.data.last_lesson = Some(id.to_string());
            self.save();
        }
    }

    pub fn mark_solved(&mut self, id: &str, problem: usize, total: usize) {
        let entry = self.data.lessons.entry(id.to_string()).or_default();
        entry.total = total as u32;
        if entry.solved.insert(problem) {
            self.save();
        }
    }

    pub fn record_attempt(&mut self, id: &str, score: usize, total: usize) {
        let entry = self.data.lessons.entry(id.to_string()).or_default();
        entry.attempts += 1;
        entry.total = total as u32;
        entry.best_score = entry.best_score.max(score as u32);
        entry.last_attempt_at = now();
        self.save();
    }

    pub fn visit_lab(&mut self, id: &str) {
        self.data.labs.entry(id.to_string()).or_default().visits += 1;
        self.save();
    }

    /// Returns true if the mission was newly completed.
    pub fn complete_mission(&mut self, lab: &str, mission: &str) -> bool {
        let fresh = self.data.labs.entry(lab.to_string()).or_default().missions.insert(mission.to_string());
        if fresh {
            self.save();
        }
        fresh
    }

    #[cfg(test)]
    pub fn mission_done(&self, lab: &str, mission: &str) -> bool {
        self.data.labs.get(lab).is_some_and(|l| l.missions.contains(mission))
    }

    pub fn missions_done(&self) -> usize {
        self.data.labs.values().map(|l| l.missions.len()).sum()
    }

    /// A lesson counts as complete once read and at least 80 % of its
    /// problems have been solved.
    pub fn lesson_complete(&self, id: &str, problems: usize) -> bool {
        self.lesson(id).is_some_and(|p| p.read && p.solved.len() * 5 >= problems * 4)
    }

    pub fn problems_solved(&self) -> usize {
        self.data.lessons.values().map(|l| l.solved.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ml-academy-test-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir.join("nested").join("progress.json")
    }

    #[test]
    fn round_trips_through_disk() {
        let path = temp_path("roundtrip");
        let mut s = Store::load(path.clone());
        assert!(s.data.lessons.is_empty());
        s.mark_read("m1.c1.l1");
        s.mark_solved("m1.c1.l1", 0, 5);
        s.mark_solved("m1.c1.l1", 3, 5);
        s.record_attempt("m1.c1.l1", 4, 5);
        s.record_attempt("m1.c1.l1", 2, 5);
        s.visit_lab("linreg");
        assert!(s.complete_mission("linreg", "converge"));
        assert!(!s.complete_mission("linreg", "converge"));
        s.set_last_lesson("m1.c1.l1");
        assert!(s.last_error.is_none(), "{:?}", s.last_error);
        assert!(path.exists());

        let loaded = Store::load(path.clone());
        assert_eq!(loaded.data, s.data);
        let l = loaded.lesson("m1.c1.l1").unwrap();
        assert!(l.read);
        assert_eq!((l.attempts, l.best_score, l.total), (2, 4, 5));
        assert_eq!(l.solved.iter().copied().collect::<Vec<_>>(), vec![0, 3]);
        assert!(loaded.mission_done("linreg", "converge"));
        assert_eq!(loaded.missions_done(), 1);
        assert_eq!(loaded.problems_solved(), 2);
        assert_eq!(loaded.data.last_lesson.as_deref(), Some("m1.c1.l1"));

        assert!(Store::reset(&path).unwrap());
        assert!(!Store::reset(&path).unwrap());
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn data_directory_per_platform() {
        let p = |s: &str| Some(PathBuf::from(s));
        assert_eq!(data_dir(None, None, p("/home/ada"), false), PathBuf::from("/home/ada/.local/share/ml-academy"));
        assert_eq!(data_dir(None, p("C:/Users/ada/AppData/Roaming"), None, true), PathBuf::from("C:/Users/ada/AppData/Roaming/ml-academy"));
        // APPDATA is ignored off Windows, and an explicit override always wins
        assert_eq!(data_dir(None, p("/x"), p("/home/ada"), false), PathBuf::from("/home/ada/.local/share/ml-academy"));
        assert_eq!(data_dir(p("/custom"), p("/x"), p("/home/ada"), true), PathBuf::from("/custom"));
    }

    #[test]
    fn completion_rule() {
        let path = temp_path("completion");
        let mut s = Store::load(path.clone());
        for i in 0..4 {
            s.mark_solved("x", i, 5);
        }
        assert!(!s.lesson_complete("x", 5), "must also be read");
        s.mark_read("x");
        assert!(s.lesson_complete("x", 5));
        s.mark_read("y");
        s.mark_solved("y", 0, 5);
        assert!(!s.lesson_complete("y", 5));
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn corrupt_files_are_backed_up_not_lost() {
        let path = temp_path("corrupt");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "{ this is not json").unwrap();
        let s = Store::load(path.clone());
        assert!(s.data.lessons.is_empty());
        assert!(s.last_error.is_some());
        assert_eq!(std::fs::read_to_string(path.with_extension("json.bak")).unwrap(), "{ this is not json");
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn tolerates_unknown_and_missing_fields() {
        let p: Progress = serde_json::from_str(r#"{"lessons":{"a":{"read":true,"future_field":1}},"extra":[1,2]}"#).unwrap();
        assert!(p.lessons["a"].read);
        assert_eq!(p.lessons["a"].attempts, 0);
    }
}
