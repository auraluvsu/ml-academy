//! Persistent learner progress, stored as JSON in `progress.json` in the
//! directory chosen by [`default_path`].

use crate::curriculum::{Course, Lesson};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Fields this version doesn't know about, kept so they are written back
/// unchanged. A newer version may add fields (as exams and reviews were
/// added); without this, running an older binary after a newer one would
/// drop that progress the next time it saved.
pub type Extra = serde_json::Map<String, serde_json::Value>;

/// Keep the other copy's unknown fields too; ours win where both have one.
fn merge_extra(ours: &mut Extra, theirs: &Extra) {
    for (key, value) in theirs {
        ours.entry(key.clone()).or_insert_with(|| value.clone());
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LessonProgress {
    /// The lesson text has been read to the end.
    pub read: bool,
    /// Completed practice sessions.
    pub attempts: u32,
    /// Most problems solved in a single session.
    pub best_score: u32,
    /// Best session score with hint use counted (see `credit`): each
    /// problem is worth up to 1.
    pub best_credit: f64,
    pub total: u32,
    /// Ids of the problems solved at least once (see `Problem::id`).
    #[serde(deserialize_with = "problem_keys")]
    pub solved: BTreeSet<String>,
    /// The fewest hints used when solving each problem, by id.
    pub fewest_hints: BTreeMap<String, u32>,
    pub last_attempt_at: u64,
    pub bookmarked: bool,
    /// When `bookmarked` last changed (ms since 1970), so that merging keeps
    /// the latest choice — an un-bookmark must not be undone by an older copy.
    pub bookmarked_at: u64,
    /// The learner's own note on the lesson.
    pub note: String,
    /// When `note` last changed (ms since 1970).
    pub note_at: u64,
    /// Answers submitted in practice (every step, right or wrong).
    pub answers: u32,
    /// How many of those were right.
    pub correct: u32,
    #[serde(flatten)]
    pub extra: Extra,
}

/// What happened on one day (UTC).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct DayActivity {
    pub answers: u32,
    pub correct: u32,
    /// Problems solved for the first time.
    pub solved: u32,
    /// Seconds spent actively using the app.
    pub seconds: u32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl DayActivity {
    fn merge(&mut self, other: &DayActivity) {
        self.answers = self.answers.max(other.answers);
        self.correct = self.correct.max(other.correct);
        self.solved = self.solved.max(other.solved);
        self.seconds = self.seconds.max(other.seconds);
        merge_extra(&mut self.extra, &other.extra);
    }

    pub fn is_active(&self) -> bool {
        self.answers > 0 || self.solved > 0 || self.seconds >= 60
    }
}

/// The calendar date (UTC) of a time in seconds since 1970, as `YYYY-MM-DD`.
pub fn date_of(secs: u64) -> String {
    let (y, m, d) = civil_from_days((secs / 86_400) as i64);
    format!("{y:04}-{m:02}-{d:02}")
}

/// Today's date (UTC), as `YYYY-MM-DD`.
pub fn today() -> String {
    date_of(now())
}

/// Days since 1970-01-01 to (year, month, day), from Howard Hinnant's
/// `civil_from_days`.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LabProgress {
    pub visits: u32,
    /// Ids of completed missions.
    pub missions: BTreeSet<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// End-of-module exam results for one module.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct ExamProgress {
    /// Exams finished.
    pub attempts: u32,
    /// Best score, as a whole percentage.
    pub best: u32,
    /// When the exam was first passed (seconds since 1970), or 0.
    pub passed_at: u64,
    pub last_at: u64,
    #[serde(flatten)]
    pub extra: Extra,
}

impl ExamProgress {
    pub fn passed(&self) -> bool {
        self.passed_at != 0
    }

    fn merge(&mut self, other: &ExamProgress) {
        self.attempts = self.attempts.max(other.attempts);
        self.best = self.best.max(other.best);
        // the earliest pass is the one that counts
        if other.passed_at != 0 && (self.passed_at == 0 || other.passed_at < self.passed_at) {
            self.passed_at = other.passed_at;
        }
        self.last_at = self.last_at.max(other.last_at);
        merge_extra(&mut self.extra, &other.extra);
    }
}

/// One problem in the spaced-repetition review queue (Leitner boxes).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct ReviewCard {
    pub lesson: String,
    pub problem: String,
    /// The Leitner box, 1 to `REVIEW_INTERVALS.len()`: each clean solve
    /// moves the card up a box, anything else sends it back to box 1.
    pub level: u8,
    /// The day (days since 1970, UTC) it is next due.
    pub due: u32,
    /// When it was last updated (milliseconds since 1970); the newer card
    /// wins when two copies of the app merge.
    pub at: u64,
    #[serde(flatten)]
    pub extra: Extra,
}

/// Days until a card in box 1, 2, … is due again.
pub const REVIEW_INTERVALS: [u32; 5] = [1, 3, 7, 16, 35];

/// The most problems in one review session.
pub const REVIEW_SESSION: usize = 20;

/// Today as a day number (days since 1970, UTC).
pub fn day_number() -> u32 {
    (now() / 86_400) as u32
}

/// The score, as a percentage, that passes an end-of-module exam.
pub const EXAM_PASS_MARK: u32 = 80;

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Progress {
    pub version: u32,
    pub lessons: BTreeMap<String, LessonProgress>,
    pub labs: BTreeMap<String, LabProgress>,
    pub last_lesson: Option<String>,
    /// Activity per day (UTC), keyed `YYYY-MM-DD`, for the statistics screen.
    pub days: BTreeMap<String, DayActivity>,
    /// End-of-module exams, keyed by module number ("1", "2", ...).
    pub exams: BTreeMap<String, ExamProgress>,
    /// The review queue, keyed `lesson/problem`.
    pub reviews: BTreeMap<String, ReviewCard>,
    pub started_at: u64,
    pub updated_at: u64,
    #[serde(flatten)]
    pub extra: Extra,
}

/// The prefix given to a problem stored by position, as version 1 files
/// did, until `Store::upgrade` can map it to the problem's id.
const INDEX_PREFIX: char = '#';

/// Version 1 stored solved problems by position; version 2 stores their ids.
pub const FORMAT_VERSION: u32 = 2;

/// Accept problem ids (strings) and, from version 1 files, positions (numbers).
fn problem_keys<'de, D: Deserializer<'de>>(d: D) -> Result<BTreeSet<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Key {
        Id(String),
        Index(usize),
    }
    Ok(Vec::<Key>::deserialize(d)?
        .into_iter()
        .map(|k| match k {
            Key::Id(id) => id,
            Key::Index(i) => format!("{INDEX_PREFIX}{i}"),
        })
        .collect())
}

impl LessonProgress {
    /// The best session score with hints counted. Progress saved before
    /// hints were counted has no credit yet, so it falls back to the number
    /// of problems solved (any solve is worth more than 0).
    pub fn best_session(&self) -> f64 {
        if self.best_credit == 0.0 { self.best_score as f64 } else { self.best_credit }
    }

    fn merge(&mut self, other: &LessonProgress) {
        self.read |= other.read;
        self.attempts = self.attempts.max(other.attempts);
        self.best_score = self.best_score.max(other.best_score);
        self.best_credit = self.best_credit.max(other.best_credit);
        for (id, &hints) in &other.fewest_hints {
            let mine = self.fewest_hints.entry(id.clone()).or_insert(hints);
            *mine = (*mine).min(hints);
        }
        if self.total == 0 {
            self.total = other.total;
        }
        self.solved.extend(other.solved.iter().cloned());
        self.last_attempt_at = self.last_attempt_at.max(other.last_attempt_at);
        // the newer bookmark and note win; on a tie, keep ours
        if other.bookmarked_at > self.bookmarked_at {
            self.bookmarked = other.bookmarked;
            self.bookmarked_at = other.bookmarked_at;
        }
        if other.note_at > self.note_at {
            self.note = other.note.clone();
            self.note_at = other.note_at;
        }
        self.answers = self.answers.max(other.answers);
        self.correct = self.correct.max(other.correct);
        merge_extra(&mut self.extra, &other.extra);
    }
}

impl LabProgress {
    fn merge(&mut self, other: &LabProgress) {
        self.visits = self.visits.max(other.visits);
        self.missions.extend(other.missions.iter().cloned());
        merge_extra(&mut self.extra, &other.extra);
    }
}

impl Progress {
    /// Bring data written by an older version up to date against the course
    /// it was recorded with. Version 1 problem positions become ids;
    /// positions past the end of a lesson are dropped. Returns whether
    /// anything changed.
    pub fn upgrade(&mut self, course: &Course) -> bool {
        if self.version >= FORMAT_VERSION {
            return false;
        }
        for (lesson_id, entry) in &mut self.lessons {
            let problems = course.lesson(lesson_id).map_or(&[][..], |l| l.problems.as_slice());
            entry.solved = std::mem::take(&mut entry.solved)
                .into_iter()
                .filter_map(|key| match key.strip_prefix(INDEX_PREFIX).and_then(|n| n.parse::<usize>().ok()) {
                    Some(index) => problems.get(index).map(|p| p.id.clone()),
                    None => Some(key),
                })
                .collect();
        }
        self.version = FORMAT_VERSION;
        true
    }

    /// Fold in progress saved by another copy of the app. Everything a
    /// learner earns only grows, so the merge keeps the union of solved
    /// problems and missions, the larger of each count and score, the
    /// earlier start, and our own `last_lesson`.
    pub fn merge(&mut self, other: &Progress) {
        for (id, theirs) in &other.lessons {
            self.lessons.entry(id.clone()).or_default().merge(theirs);
        }
        for (id, theirs) in &other.labs {
            self.labs.entry(id.clone()).or_default().merge(theirs);
        }
        for (day, theirs) in &other.days {
            self.days.entry(day.clone()).or_default().merge(theirs);
        }
        for (module, theirs) in &other.exams {
            self.exams.entry(module.clone()).or_default().merge(theirs);
        }
        for (key, theirs) in &other.reviews {
            match self.reviews.get(key) {
                Some(ours) if ours.at >= theirs.at => {}
                _ => {
                    self.reviews.insert(key.clone(), theirs.clone());
                }
            }
        }
        if self.last_lesson.is_none() {
            self.last_lesson = other.last_lesson.clone();
        }
        if other.started_at != 0 && (self.started_at == 0 || other.started_at < self.started_at) {
            self.started_at = other.started_at;
        }
        self.updated_at = self.updated_at.max(other.updated_at);
        merge_extra(&mut self.extra, &other.extra);
    }
}

/// What solving a problem is worth after `hints` hints: each hint costs a
/// quarter, down to a quarter, so a solve always counts for something.
pub fn credit(hints: usize) -> f64 {
    (1.0 - 0.25 * hints as f64).max(0.25)
}

/// Milliseconds since 1970, for ordering edits that can be undone.
pub fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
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
    if windows && let Some(dir) = appdata {
        return dir.join("ml-academy");
    }
    home.unwrap_or_else(|| PathBuf::from(".")).join(".local").join("share").join("ml-academy")
}

/// How many backups of the progress file to keep; older ones are deleted.
pub const KEEP_BACKUPS: usize = 5;

/// Copy the file to `<name>.<unix-time>.bak` next to it, never overwriting
/// an earlier backup (a `-2`, `-3`... suffix is added within one second),
/// then delete all but the newest `KEEP_BACKUPS`. Returns the new backup.
pub fn backup(path: &Path) -> std::io::Result<PathBuf> {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let stamp = now();
    let mut target = path.with_file_name(format!("{name}.{stamp}.bak"));
    let mut n = 2;
    while target.exists() {
        target = path.with_file_name(format!("{name}.{stamp}-{n}.bak"));
        n += 1;
    }
    std::fs::copy(path, &target)?;
    prune_backups(path, KEEP_BACKUPS);
    Ok(target)
}

/// The backups of a file, oldest first.
pub fn backups(path: &Path) -> Vec<PathBuf> {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let dir = path.parent().unwrap_or(Path::new("."));
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut found: Vec<((u64, u32), PathBuf)> = entries
        .filter_map(|e| {
            let file = e.ok()?.file_name().to_string_lossy().into_owned();
            let stamp = file.strip_prefix(&name)?.strip_prefix('.')?.strip_suffix(".bak")?;
            let (secs, n) = stamp.split_once('-').unwrap_or((stamp, "1"));
            Some(((secs.parse().ok()?, n.parse().ok()?), dir.join(file)))
        })
        .collect();
    found.sort();
    found.into_iter().map(|(_, p)| p).collect()
}

fn prune_backups(path: &Path, keep: usize) {
    let all = backups(path);
    for old in &all[..all.len().saturating_sub(keep)] {
        let _ = std::fs::remove_file(old);
    }
}

/// What an import added.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImportSummary {
    pub new_problems: usize,
    pub new_missions: usize,
}

impl std::fmt::Display for ImportSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if *self == (ImportSummary { new_problems: 0, new_missions: 0 }) {
            return write!(f, "nothing new — everything in it was already here");
        }
        write!(f, "{} newly solved problem(s) and {} newly completed mission(s)", self.new_problems, self.new_missions)
    }
}

/// Where the course map's export (`x`) writes and its import (`i`) reads:
/// `ml-academy-progress.json` in the Documents folder on Windows and the
/// home directory elsewhere, so it is easy to find and copy.
pub fn transfer_path() -> PathBuf {
    let home = if cfg!(windows) {
        std::env::var_os("USERPROFILE").map(PathBuf::from).map(|h| {
            let docs = h.join("Documents");
            if docs.is_dir() { docs } else { h }
        })
    } else {
        std::env::var_os("HOME").map(PathBuf::from)
    };
    home.unwrap_or_else(|| PathBuf::from(".")).join("ml-academy-progress.json")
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
    /// is preserved with `backup` rather than silently overwritten.
    pub fn load(path: PathBuf) -> Store {
        let mut last_error = None;
        let data = match std::fs::read_to_string(&path) {
            Ok(text) => match serde_json::from_str::<Progress>(&text) {
                Ok(p) => p,
                Err(e) => {
                    last_error = Some(match backup(&path) {
                        Ok(copy) => format!("progress file was unreadable ({e}); a copy was kept at {}", copy.display()),
                        Err(b) => format!("progress file was unreadable ({e}) and could not be backed up ({b})"),
                    });
                    Progress::default()
                }
            },
            Err(_) => Progress::default(),
        };
        let mut store = Store { path, data, last_error };
        if store.data.started_at == 0 {
            store.data.started_at = now();
        }
        if store.data.lessons.is_empty() && store.data.labs.is_empty() {
            store.data.version = FORMAT_VERSION;
        }
        store
    }

    /// Bring a file written by an older version up to date against the
    /// course it was recorded with. Version 1 problem positions become ids;
    /// positions past the end of a lesson are dropped. Saves only if
    /// something changed.
    pub fn upgrade(&mut self, course: &Course) {
        if self.data.upgrade(course) {
            self.save();
        }
    }

    /// Write a copy of the progress to `path` (for moving it to another
    /// machine or to the other front-end), including anything another copy
    /// of the app has saved meanwhile.
    pub fn export_to(&mut self, path: &Path) -> Result<(), String> {
        self.merge_from_disk();
        let json = serde_json::to_string_pretty(&self.data).map_err(|e| e.to_string())?;
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(|e| format!("could not create {}: {e}", dir.display()))?;
        }
        std::fs::write(path, json).map_err(|e| format!("could not write {}: {e}", path.display()))
    }

    /// Merge progress exported elsewhere into this store and save. Nothing
    /// already here is lost: the same rules apply as when two copies of the
    /// app save at once. Files from older versions are upgraded first.
    pub fn import_from(&mut self, path: &Path, course: &Course) -> Result<ImportSummary, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("could not read {}: {e}", path.display()))?;
        let mut theirs: Progress =
            serde_json::from_str(&text).map_err(|e| format!("{} is not an ML Academy progress file ({e})", path.display()))?;
        theirs.upgrade(course);
        let before = (self.data.lessons.values().map(|l| l.solved.len()).sum::<usize>(), self.missions_done());
        self.data.merge(&theirs);
        let after = (self.data.lessons.values().map(|l| l.solved.len()).sum::<usize>(), self.missions_done());
        self.save();
        if let Some(e) = self.last_error.take() {
            return Err(e);
        }
        Ok(ImportSummary { new_problems: after.0 - before.0, new_missions: after.1 - before.1 })
    }

    /// Write atomically: to a temporary file first, then rename over the old
    /// one. Whatever is on disk is merged in first, so another copy of the
    /// app running at the same time (the terminal and window front-ends, or
    /// two terminals) doesn't lose its progress when this one saves.
    pub fn save(&mut self) {
        self.merge_from_disk();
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

    /// Merge the file's current contents into memory. A missing or
    /// unreadable file is ignored: `load` already reported and backed it up.
    fn merge_from_disk(&mut self) {
        let Ok(text) = std::fs::read_to_string(&self.path) else { return };
        let Ok(mut theirs) = serde_json::from_str::<Progress>(&text) else { return };
        if theirs.version < self.data.version {
            // positions from an older copy can't be trusted against our ids
            for lesson in theirs.lessons.values_mut() {
                lesson.solved.retain(|key| !key.starts_with(INDEX_PREFIX));
            }
        }
        self.data.merge(&theirs);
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

    /// Count an answer submitted in practice, for the accuracy statistics.
    pub fn record_answer(&mut self, id: &str, correct: bool) {
        let entry = self.data.lessons.entry(id.to_string()).or_default();
        entry.answers += 1;
        entry.correct += u32::from(correct);
        let day = self.data.days.entry(today()).or_default();
        day.answers += 1;
        day.correct += u32::from(correct);
        self.save();
    }

    /// Add active time to today's total.
    pub fn add_time(&mut self, seconds: u32) {
        if seconds > 0 {
            let day = self.data.days.entry(today()).or_default();
            day.seconds = day.seconds.saturating_add(seconds);
            self.save();
        }
    }

    /// Bookmark the lesson, or remove its bookmark. Returns the new state.
    pub fn toggle_bookmark(&mut self, id: &str) -> bool {
        let entry = self.data.lessons.entry(id.to_string()).or_default();
        entry.bookmarked = !entry.bookmarked;
        entry.bookmarked_at = now_ms().max(entry.bookmarked_at + 1);
        let state = entry.bookmarked;
        self.save();
        state
    }

    pub fn is_bookmarked(&self, id: &str) -> bool {
        self.lesson(id).is_some_and(|p| p.bookmarked)
    }

    /// Ids of the bookmarked lessons, in no particular order.
    pub fn bookmarks(&self) -> impl Iterator<Item = &str> {
        self.data.lessons.iter().filter(|(_, p)| p.bookmarked).map(|(id, _)| id.as_str())
    }

    /// Replace the lesson's note (an empty string removes it).
    pub fn set_note(&mut self, id: &str, note: &str) {
        let note = note.trim_end();
        let entry = self.data.lessons.entry(id.to_string()).or_default();
        if entry.note != note {
            entry.note = note.to_string();
            entry.note_at = now_ms().max(entry.note_at + 1);
            self.save();
        }
    }

    pub fn note(&self, id: &str) -> &str {
        self.lesson(id).map_or("", |p| p.note.as_str())
    }

    pub fn set_last_lesson(&mut self, id: &str) {
        if self.data.last_lesson.as_deref() != Some(id) {
            self.data.last_lesson = Some(id.to_string());
            self.save();
        }
    }

    pub fn mark_solved(&mut self, id: &str, problem: &str, total: usize) {
        self.record_solve(id, problem, None, total);
    }

    /// Record a solve that needed `hints` hints (keeping the fewest).
    pub fn mark_solved_with_hints(&mut self, id: &str, problem: &str, hints: usize, total: usize) {
        self.record_solve(id, problem, Some(hints as u32), total);
    }

    fn record_solve(&mut self, id: &str, problem: &str, hints: Option<u32>, total: usize) {
        let entry = self.data.lessons.entry(id.to_string()).or_default();
        entry.total = total as u32;
        let fresh = entry.solved.insert(problem.to_string());
        if fresh {
            self.data.days.entry(today()).or_default().solved += 1;
        }
        let entry = self.data.lessons.entry(id.to_string()).or_default();
        let fewer = match (hints, entry.fewest_hints.get(problem)) {
            (None, _) => false,
            (Some(h), Some(&before)) if before <= h => false,
            (Some(h), _) => {
                entry.fewest_hints.insert(problem.to_string(), h);
                true
            }
        };
        if fresh || fewer {
            self.save();
        }
    }

    /// The fewest hints ever used to solve a problem, if it has been solved.
    pub fn fewest_hints(&self, lesson: &str, problem: &str) -> Option<u32> {
        self.lesson(lesson).and_then(|p| p.fewest_hints.get(problem).copied())
    }

    pub fn is_solved(&self, lesson: &str, problem: &str) -> bool {
        self.lesson(lesson).is_some_and(|p| p.solved.contains(problem))
    }

    /// How many of the lesson's current problems have been solved. Ids of
    /// problems that have since been removed from the course don't count.
    pub fn solved_in(&self, lesson: &Lesson) -> usize {
        self.lesson(&lesson.id).map_or(0, |p| lesson.problems.iter().filter(|q| p.solved.contains(&q.id)).count())
    }

    /// Record a finished session: `score` problems solved, worth `credit`.
    pub fn record_attempt(&mut self, id: &str, score: usize, credit: f64, total: usize) {
        let entry = self.data.lessons.entry(id.to_string()).or_default();
        entry.attempts += 1;
        entry.total = total as u32;
        entry.best_score = entry.best_score.max(score as u32);
        entry.best_credit = entry.best_credit.max(credit);
        entry.last_attempt_at = now();
        self.save();
    }

    /// Schedule a problem's next review after an attempt. `clean` means
    /// solved with no wrong answers, hints or revealed solution: the card
    /// moves up a box (a new card starts in box 2). Otherwise it goes back
    /// to box 1, due tomorrow.
    pub fn review(&mut self, lesson: &str, problem: &str, clean: bool) {
        self.review_on(lesson, problem, clean, day_number());
    }

    pub fn review_on(&mut self, lesson: &str, problem: &str, clean: bool, today: u32) {
        let top = REVIEW_INTERVALS.len() as u8;
        let card = self.data.reviews.entry(format!("{lesson}/{problem}")).or_insert_with(|| ReviewCard {
            lesson: lesson.to_string(),
            problem: problem.to_string(),
            level: 1,
            ..Default::default()
        });
        let fresh = card.at == 0;
        card.level = match (clean, fresh) {
            (false, _) => 1,
            (true, true) => 2,
            (true, false) => (card.level.clamp(1, top) + 1).min(top),
        };
        card.due = today + REVIEW_INTERVALS[card.level as usize - 1];
        card.at = now_ms().max(card.at + 1);
        self.save();
    }

    /// Cards due on or before `today` whose problems are still in the
    /// course, weakest box first, then the longest overdue.
    pub fn due_reviews(&self, course: &Course, today: u32) -> Vec<&ReviewCard> {
        let mut due: Vec<&ReviewCard> = self
            .data
            .reviews
            .values()
            .filter(|c| c.due <= today)
            .filter(|c| course.lesson(&c.lesson).is_some_and(|l| l.problems.iter().any(|p| p.id == c.problem)))
            .collect();
        due.sort_by_key(|c| (c.level, c.due));
        due
    }

    /// The next day after `today` on which something is due, if any.
    pub fn next_review_day(&self, today: u32) -> Option<u32> {
        self.data.reviews.values().map(|c| c.due).filter(|d| *d > today).min()
    }

    /// Record a finished end-of-module exam. Returns true if this is the
    /// first time the module's exam has been passed.
    pub fn record_exam(&mut self, module: usize, percent: u32) -> bool {
        let at = now();
        let entry = self.data.exams.entry(module.to_string()).or_default();
        entry.attempts += 1;
        entry.best = entry.best.max(percent.min(100));
        entry.last_at = at;
        let first_pass = percent >= EXAM_PASS_MARK && !entry.passed();
        if first_pass {
            entry.passed_at = at;
        }
        self.save();
        first_pass
    }

    pub fn exam(&self, module: usize) -> Option<&ExamProgress> {
        self.data.exams.get(&module.to_string())
    }

    pub fn exam_passed(&self, module: usize) -> bool {
        self.exam(module).is_some_and(ExamProgress::passed)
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
    pub fn lesson_complete(&self, lesson: &Lesson) -> bool {
        self.lesson(&lesson.id).is_some_and(|p| p.read && self.solved_in(lesson) * 5 >= lesson.problems.len() * 4)
    }

    pub fn problems_solved(&self, course: &Course) -> usize {
        course.lessons().map(|l| self.solved_in(l)).sum()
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
        s.mark_solved("m1.c1.l1", "a", 5);
        s.mark_solved("m1.c1.l1", "d", 5);
        s.record_attempt("m1.c1.l1", 4, 4.0, 5);
        s.record_attempt("m1.c1.l1", 2, 2.0, 5);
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
        assert_eq!(l.solved.iter().map(String::as_str).collect::<Vec<_>>(), vec!["a", "d"]);
        assert!(loaded.is_solved("m1.c1.l1", "d") && !loaded.is_solved("m1.c1.l1", "b"));
        assert!(loaded.mission_done("linreg", "converge"));
        assert_eq!(loaded.missions_done(), 1);
        assert_eq!(loaded.data.last_lesson.as_deref(), Some("m1.c1.l1"));

        assert!(Store::reset(&path).unwrap());
        assert!(!Store::reset(&path).unwrap());
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn hints_reduce_credit_and_the_fewest_are_kept() {
        assert_eq!([0, 1, 2, 3, 4, 9].map(credit), [1.0, 0.75, 0.5, 0.25, 0.25, 0.25]);
        let path = temp_path("hints");
        let mut s = Store::load(path.clone());
        s.mark_solved_with_hints("a", "q1", 2, 5);
        assert_eq!(s.fewest_hints("a", "q1"), Some(2));
        s.mark_solved_with_hints("a", "q1", 3, 5);
        assert_eq!(s.fewest_hints("a", "q1"), Some(2), "a worse solve doesn't replace a better one");
        s.mark_solved_with_hints("a", "q1", 0, 5);
        assert_eq!(s.fewest_hints("a", "q1"), Some(0));
        assert_eq!(s.fewest_hints("a", "q2"), None);
        s.record_attempt("a", 3, 2.25, 5);
        s.record_attempt("a", 2, 2.0, 5);
        let reloaded = Store::load(path.clone());
        let a = reloaded.lesson("a").unwrap();
        assert_eq!((a.best_score, a.best_credit, a.best_session()), (3, 2.25, 2.25));
        let older = LessonProgress { best_score: 4, ..Default::default() };
        assert_eq!(older.best_session(), 4.0, "files from before hints counted");
        assert_eq!(reloaded.fewest_hints("a", "q1"), Some(0));

        // merging keeps the fewest hints and the best credit
        let mut other = Progress::default();
        other.lessons.insert(
            "a".into(),
            LessonProgress { best_credit: 4.5, fewest_hints: [("q2".to_string(), 1)].into(), ..Default::default() },
        );
        let mut merged = reloaded.data.clone();
        merged.merge(&other);
        assert_eq!(merged.lessons["a"].best_credit, 4.5);
        assert_eq!(merged.lessons["a"].fewest_hints.get("q2"), Some(&1));
        assert_eq!(merged.lessons["a"].fewest_hints.get("q1"), Some(&0));
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn bookmarks_and_notes_keep_the_latest_change() {
        let path = temp_path("bookmarks");
        let mut a = Store::load(path.clone());
        assert!(a.toggle_bookmark("l1"));
        a.set_note("l1", "remember the chain rule\n\n");
        assert_eq!(a.note("l1"), "remember the chain rule", "trailing blank lines are dropped");
        assert!(a.is_bookmarked("l1"));

        // another copy of the app, started after that, un-bookmarks and edits
        let mut b = Store::load(path.clone());
        assert!(!b.toggle_bookmark("l1"));
        b.set_note("l1", "chain rule: multiply the rates");
        // ...and when the first copy saves again, the later changes survive
        a.mark_read("l2");
        assert!(!a.is_bookmarked("l1"), "an older bookmark doesn't come back");
        assert_eq!(a.note("l1"), "chain rule: multiply the rates");

        let reloaded = Store::load(path.clone());
        assert!(!reloaded.is_bookmarked("l1") && reloaded.bookmarks().count() == 0);
        let mut c = reloaded;
        c.toggle_bookmark("l3");
        c.set_note("l1", "");
        assert_eq!(c.bookmarks().collect::<Vec<_>>(), vec!["l3"]);
        assert_eq!(Store::load(path.clone()).note("l1"), "");
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn calendar_dates() {
        assert_eq!(date_of(0), "1970-01-01");
        assert_eq!(date_of(951_782_400), "2000-02-29");
        assert_eq!(date_of(1_709_164_800), "2024-02-29");
        assert_eq!(date_of(1_735_689_599), "2024-12-31");
        assert_eq!(date_of(1_735_689_600), "2025-01-01");
        assert_eq!(today().len(), 10);
    }

    #[test]
    fn answers_solves_and_time_are_counted_per_day() {
        let path = temp_path("activity");
        let mut s = Store::load(path.clone());
        s.record_answer("a", false);
        s.record_answer("a", true);
        s.mark_solved("a", "q1", 5);
        s.mark_solved("a", "q1", 5); // not new: doesn't count again
        s.add_time(90);
        s.add_time(0);
        let day = Store::load(path.clone()).data.days[&today()].clone();
        assert_eq!(day, DayActivity { answers: 2, correct: 1, solved: 1, seconds: 90, ..Default::default() });
        assert!(day.is_active());
        let a = s.lesson("a").unwrap();
        assert_eq!((a.answers, a.correct), (2, 1));

        let mut other = Progress::default();
        other.days.insert(today(), DayActivity { answers: 5, correct: 0, solved: 0, seconds: 10, ..Default::default() });
        other.days.insert("2020-01-01".into(), DayActivity { seconds: 30, ..Default::default() });
        let mut merged = s.data.clone();
        merged.merge(&other);
        assert_eq!(merged.days[&today()], DayActivity { answers: 5, correct: 1, solved: 1, seconds: 90, ..Default::default() });
        assert!(!merged.days["2020-01-01"].is_active());
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn data_directory_per_platform() {
        let p = |s: &str| Some(PathBuf::from(s));
        assert_eq!(data_dir(None, None, p("/home/ada"), false), PathBuf::from("/home/ada/.local/share/ml-academy"));
        assert_eq!(
            data_dir(None, p("C:/Users/ada/AppData/Roaming"), None, true),
            PathBuf::from("C:/Users/ada/AppData/Roaming/ml-academy")
        );
        // APPDATA is ignored off Windows, and an explicit override always wins
        assert_eq!(data_dir(None, p("/x"), p("/home/ada"), false), PathBuf::from("/home/ada/.local/share/ml-academy"));
        assert_eq!(data_dir(p("/custom"), p("/x"), p("/home/ada"), true), PathBuf::from("/custom"));
    }

    /// A lesson `m1.c1.l1` whose five problems have the ids `q0`..`q4`.
    pub(crate) fn five_problem_lesson() -> Lesson {
        let mut src = String::from("%% CHAPTER: c\n%% LESSON: x\n%% PROBLEMS\n");
        for i in 0..5 {
            src.push_str(&format!("Q: question {i}\nI: q{i}\nA: num {i}\n"));
        }
        crate::curriculum::parser::parse_chapter(&src, 1, 1).unwrap().lessons.remove(0)
    }

    #[test]
    fn completion_rule() {
        let path = temp_path("completion");
        let lesson = five_problem_lesson();
        let mut s = Store::load(path.clone());
        for i in 0..4 {
            s.mark_solved(&lesson.id, &format!("q{i}"), 5);
        }
        assert!(!s.lesson_complete(&lesson), "must also be read");
        s.mark_read(&lesson.id);
        assert!(s.lesson_complete(&lesson));
        assert_eq!(s.solved_in(&lesson), 4);
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn removed_problems_do_not_count() {
        let path = temp_path("removed");
        let lesson = five_problem_lesson();
        let mut s = Store::load(path.clone());
        s.mark_read(&lesson.id);
        for id in ["q0", "q1", "gone-1", "gone-2"] {
            s.mark_solved(&lesson.id, id, 5);
        }
        assert_eq!(s.solved_in(&lesson), 2);
        assert!(!s.lesson_complete(&lesson), "four ids are stored but only two problems still exist");
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn corrupt_files_are_backed_up_not_lost() {
        let path = temp_path("corrupt");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "{ this is not json").unwrap();
        let mut s = Store::load(path.clone());
        assert!(s.data.lessons.is_empty());
        assert!(s.last_error.as_deref().is_some_and(|e| e.contains(".bak")));
        s.mark_read("a");

        // the next corruption gets its own backup instead of replacing the first
        std::fs::write(&path, "{ corrupt again").unwrap();
        Store::load(path.clone());
        let kept: Vec<String> = backups(&path).iter().map(|b| std::fs::read_to_string(b).unwrap()).collect();
        assert_eq!(kept, ["{ this is not json", "{ corrupt again"]);
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn reordering_problems_keeps_ticks_on_the_same_problems() {
        let path = temp_path("reorder");
        let lesson = crate::curriculum::parser::parse_chapter(
            "%% CHAPTER: c\n%% LESSON: x\n%% PROBLEMS\nQ: first\nA: num 1\nQ: second\nA: num 2\nQ: third\nA: num 3\n",
            1,
            1,
        )
        .unwrap()
        .lessons
        .remove(0);
        let mut s = Store::load(path.clone());
        s.mark_solved(&lesson.id, &lesson.problems[1].id, 3);

        // an author moves "third" to the top and inserts a new problem
        let edited = crate::curriculum::parser::parse_chapter(
            "%% CHAPTER: c\n%% LESSON: x\n%% PROBLEMS\nQ: third\nA: num 3\nQ: new\nA: num 0\nQ: first\nA: num 1\nQ: second\nA: num 2\n",
            1,
            1,
        )
        .unwrap()
        .lessons
        .remove(0);
        let reloaded = Store::load(path.clone());
        let solved: Vec<&str> =
            edited.problems.iter().filter(|p| reloaded.is_solved(&edited.id, &p.id)).map(|p| p.question.as_str()).collect();
        assert_eq!(solved, vec!["second"]);
        assert_eq!(reloaded.solved_in(&edited), 1);
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn version_1_positions_are_upgraded_to_ids() {
        let course = Course::load().unwrap();
        let lesson = course.lessons().next().unwrap();
        let path = temp_path("upgrade");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let v1 = format!(
            r#"{{"version":1,"lessons":{{"{}":{{"read":true,"solved":[0,2,999]}},"m9.c9.l9":{{"solved":[1]}}}}}}"#,
            lesson.id
        );
        std::fs::write(&path, v1).unwrap();

        let mut s = Store::load(path.clone());
        assert!(s.last_error.is_none(), "{:?}", s.last_error);
        assert_eq!(s.data.version, 1);
        s.upgrade(&course);
        assert_eq!(s.data.version, FORMAT_VERSION);
        let expected: BTreeSet<String> = [0, 2].iter().map(|&i| lesson.problems[i].id.clone()).collect();
        assert_eq!(s.lesson(&lesson.id).unwrap().solved, expected, "position 999 does not exist and is dropped");
        assert!(s.lesson("m9.c9.l9").unwrap().solved.is_empty(), "lessons that no longer exist keep no ticks");

        // the upgrade is written back, and running it again changes nothing
        let mut reloaded = Store::load(path.clone());
        assert_eq!(reloaded.data.version, FORMAT_VERSION);
        assert_eq!(reloaded.lesson(&lesson.id).unwrap().solved, expected);
        reloaded.upgrade(&course);
        assert_eq!(reloaded.lesson(&lesson.id).unwrap().solved, expected);
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn new_files_start_at_the_current_version() {
        let path = temp_path("fresh");
        let s = Store::load(path.clone());
        assert_eq!(s.data.version, FORMAT_VERSION);
    }

    #[test]
    fn two_stores_on_one_file_keep_both_sets_of_changes() {
        let path = temp_path("concurrent");
        let mut terminal = Store::load(path.clone());
        let mut window = Store::load(path.clone());

        terminal.mark_read("a");
        terminal.mark_solved("a", "q1", 5);
        terminal.record_attempt("a", 3, 3.0, 5);
        assert!(terminal.complete_mission("linreg", "converge"));

        // the window app started before any of that was saved
        window.mark_solved("a", "q2", 5);
        window.mark_solved("b", "q9", 5);
        window.record_attempt("a", 1, 1.0, 5);
        assert!(window.complete_mission("linreg", "overfit"));
        window.visit_lab("mlp");

        terminal.mark_solved("a", "q3", 5);
        assert!(terminal.last_error.is_none() && window.last_error.is_none());

        let merged = Store::load(path.clone());
        let a = merged.lesson("a").unwrap();
        assert!(a.read);
        assert_eq!(a.solved.iter().map(String::as_str).collect::<Vec<_>>(), vec!["q1", "q2", "q3"]);
        assert_eq!(a.best_score, 3);
        assert!(merged.is_solved("b", "q9"));
        assert!(merged.mission_done("linreg", "converge") && merged.mission_done("linreg", "overfit"));
        assert_eq!(merged.data.labs["mlp"].visits, 1);
        // the saving copy also sees the other's progress in memory
        assert!(terminal.is_solved("b", "q9"));
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn merge_keeps_the_larger_values_and_our_place() {
        let mut ours = Progress { started_at: 200, last_lesson: Some("ours".into()), ..Default::default() };
        ours.lessons.insert("a".into(), LessonProgress { attempts: 2, best_score: 4, total: 5, ..Default::default() });
        let mut theirs = Progress { started_at: 100, last_lesson: Some("theirs".into()), ..Default::default() };
        theirs.lessons.insert(
            "a".into(),
            LessonProgress { read: true, attempts: 3, best_score: 2, total: 5, last_attempt_at: 9, ..Default::default() },
        );
        ours.merge(&theirs);
        let a = &ours.lessons["a"];
        assert_eq!((a.read, a.attempts, a.best_score, a.last_attempt_at), (true, 3, 4, 9));
        assert_eq!(ours.started_at, 100);
        assert_eq!(ours.last_lesson.as_deref(), Some("ours"));
    }

    #[test]
    fn reviews_climb_the_boxes_and_fall_back_on_a_slip() {
        let course = crate::curriculum::Course::load().unwrap();
        let lesson = course.lessons().next().unwrap();
        let (l, p) = (lesson.id.as_str(), lesson.problems[0].id.as_str());
        let path = temp_path("reviews");
        let mut s = Store::load(path.clone());
        let today = 20_000;
        let card = |s: &Store| s.data.reviews[&format!("{l}/{p}")].clone();

        s.review_on(l, p, true, today);
        assert_eq!((card(&s).level, card(&s).due), (2, today + 3), "a clean first solve starts in box 2");
        s.review_on(l, p, true, today + 3);
        assert_eq!((card(&s).level, card(&s).due), (3, today + 3 + 7));
        for _ in 0..5 {
            s.review_on(l, p, true, today);
        }
        assert_eq!(card(&s).level, 5, "the top box is the last");
        s.review_on(l, p, false, today);
        assert_eq!((card(&s).level, card(&s).due), (1, today + 1), "a slip sends it back to tomorrow");

        // due today or earlier, weakest first; removed problems are skipped
        let other = lesson.problems[1].id.as_str();
        s.review_on(l, other, true, today - 10);
        s.review_on("m9.c9.l9", "gone", false, today - 10);
        let due: Vec<&str> = s.due_reviews(&course, today + 1).iter().map(|c| c.problem.as_str()).collect();
        assert_eq!(due, vec![p, other]);
        assert!(s.due_reviews(&course, today).iter().all(|c| c.problem != p), "not due until tomorrow");
        assert_eq!(s.next_review_day(today), Some(today + 1));
        assert_eq!(Store::load(path.clone()).data.reviews.len(), 3, "saved");

        // merging keeps the most recently updated card
        let mut ours = s.data.clone();
        let mut theirs = s.data.clone();
        let key = format!("{l}/{p}");
        theirs.reviews.get_mut(&key).unwrap().level = 4;
        theirs.reviews.get_mut(&key).unwrap().at += 1;
        ours.reviews.get_mut(&format!("{l}/{other}")).unwrap().at += 5;
        let mine = ours.reviews[&format!("{l}/{other}")].clone();
        ours.merge(&theirs);
        assert_eq!(ours.reviews[&key].level, 4);
        assert_eq!(ours.reviews[&format!("{l}/{other}")], mine);
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn exams_record_the_best_score_and_the_first_pass() {
        let path = temp_path("exams");
        let mut s = Store::load(path.clone());
        assert!(!s.exam_passed(1) && s.exam(1).is_none());
        assert!(!s.record_exam(1, 60), "60 % doesn't pass");
        assert!(s.record_exam(1, 85), "85 % passes for the first time");
        let first = s.exam(1).unwrap().passed_at;
        assert!(!s.record_exam(1, 100), "passing again isn't news");
        assert!(!s.record_exam(1, 40));
        let e = Store::load(path.clone()).exam(1).unwrap().clone();
        assert_eq!((e.attempts, e.best, e.passed_at), (4, 100, first));
        assert!(!s.exam_passed(2));

        // merging keeps the best score and the earliest pass
        let mut ours = Progress::default();
        ours.exams.insert("1".into(), ExamProgress { attempts: 2, best: 70, passed_at: 0, last_at: 5, ..Default::default() });
        let mut theirs = Progress::default();
        theirs.exams.insert("1".into(), ExamProgress { attempts: 1, best: 90, passed_at: 3, last_at: 3, ..Default::default() });
        theirs.exams.insert("2".into(), ExamProgress { attempts: 1, best: 85, passed_at: 4, last_at: 4, ..Default::default() });
        ours.merge(&theirs);
        assert_eq!(ours.exams["1"], ExamProgress { attempts: 2, best: 90, passed_at: 3, last_at: 5, ..Default::default() });
        assert!(ours.exams["2"].passed());
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    /// A file written by a newer version, with fields this one has never
    /// heard of, keeps them when this version saves: running an older binary
    /// after a newer one must not lose the newer one's progress.
    #[test]
    fn fields_from_a_newer_version_survive_a_save() {
        let path = temp_path("newer-fields");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let newer = serde_json::json!({
            "version": 2,
            "lessons": { "m1.c1.l1": { "read": true, "solved": ["a"], "mastery": 0.7 } },
            "labs": { "graph": { "visits": 1, "best_time": 12 } },
            "days": { "2026-11-19": { "answers": 3, "focus": { "minutes": 20 } } },
            "exams": { "1": { "attempts": 1, "best": 90, "passed_at": 5, "stars": 2 } },
            "reviews": { "m1.c1.l1/a": { "lesson": "m1.c1.l1", "problem": "a", "level": 2, "due": 9, "at": 1, "ease": 2.5 } },
            "achievements": ["first-lesson"],
            "streak_freeze": { "left": 1 }
        });
        std::fs::write(&path, newer.to_string()).unwrap();

        let mut store = Store::load(path.clone());
        assert!(store.last_error.is_none());
        assert!(store.is_solved("m1.c1.l1", "a"), "the fields this version knows still load");
        store.mark_solved("m1.c1.l1", "b", 7); // saves
        assert!(store.last_error.is_none());

        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(saved["achievements"], serde_json::json!(["first-lesson"]));
        assert_eq!(saved["streak_freeze"]["left"], 1);
        assert_eq!(saved["lessons"]["m1.c1.l1"]["mastery"], 0.7);
        assert_eq!(saved["labs"]["graph"]["best_time"], 12);
        assert_eq!(saved["days"]["2026-11-19"]["focus"]["minutes"], 20);
        assert_eq!(saved["exams"]["1"]["stars"], 2);
        assert_eq!(saved["reviews"]["m1.c1.l1/a"]["ease"], 2.5);
        // and the change this version made is there too
        let solved = &saved["lessons"]["m1.c1.l1"]["solved"];
        assert!(solved.as_array().unwrap().contains(&serde_json::json!("b")));

        // merging (another copy saved meanwhile) keeps both copies' extras; ours win a clash
        let mut ours = Progress::default();
        ours.extra.insert("shared".into(), serde_json::json!("ours"));
        let mut theirs = Progress::default();
        theirs.extra.insert("shared".into(), serde_json::json!("theirs"));
        theirs.extra.insert("only_theirs".into(), serde_json::json!(1));
        theirs.lessons.insert("x".into(), LessonProgress { read: true, ..Default::default() });
        theirs.lessons.get_mut("x").unwrap().extra.insert("mastery".into(), serde_json::json!(0.5));
        ours.merge(&theirs);
        assert_eq!(ours.extra["shared"], "ours");
        assert_eq!(ours.extra["only_theirs"], 1);
        assert_eq!(ours.lessons["x"].extra["mastery"], 0.5);
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn backups_never_overwrite_each_other() {
        let path = temp_path("backups");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut made = Vec::new();
        for i in 0..3 {
            std::fs::write(&path, format!("version {i}")).unwrap();
            made.push(backup(&path).unwrap());
        }
        assert_eq!(backups(&path), made, "listed oldest first");
        for (i, b) in made.iter().enumerate() {
            assert_eq!(std::fs::read_to_string(b).unwrap(), format!("version {i}"));
        }
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn only_the_newest_backups_are_kept() {
        let path = temp_path("prune");
        let dir = path.parent().unwrap();
        std::fs::create_dir_all(dir).unwrap();
        for stamp in [100, 300, 200, 400, 500, 600] {
            std::fs::write(dir.join(format!("progress.json.{stamp}.bak")), "old").unwrap();
        }
        std::fs::write(dir.join("progress.json.tmp"), "not a backup").unwrap();
        std::fs::write(&path, "current").unwrap();
        let newest = backup(&path).unwrap();
        let names: Vec<String> = backups(&path).iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names.len(), KEEP_BACKUPS);
        assert_eq!(
            names[..4],
            ["progress.json.300.bak", "progress.json.400.bak", "progress.json.500.bak", "progress.json.600.bak"]
        );
        assert_eq!(backups(&path).last(), Some(&newest));
        assert!(dir.join("progress.json.tmp").exists(), "other files are left alone");
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    #[test]
    fn export_then_import_merges_into_existing_progress() {
        let course = Course::load().unwrap();
        let lesson = course.lessons().next().unwrap();
        let (q0, q1) = (&lesson.problems[0].id, &lesson.problems[1].id);

        // machine A
        let a_path = temp_path("export-a");
        let mut a = Store::load(a_path.clone());
        a.mark_solved(&lesson.id, q0, lesson.problems.len());
        a.complete_mission("linreg", "converge");
        let file = a_path.parent().unwrap().join("moved").join("ml-academy-progress.json");
        a.export_to(&file).unwrap();

        // machine B already has some progress of its own
        let b_path = temp_path("export-b");
        let mut b = Store::load(b_path.clone());
        b.mark_solved(&lesson.id, q1, lesson.problems.len());
        b.set_last_lesson("m2.c1.l1");
        let summary = b.import_from(&file, &course).unwrap();
        assert_eq!(summary, ImportSummary { new_problems: 1, new_missions: 1 });
        assert!(b.is_solved(&lesson.id, q0) && b.is_solved(&lesson.id, q1));
        assert_eq!(b.data.last_lesson.as_deref(), Some("m2.c1.l1"), "importing doesn't move you");
        // saved, and importing again adds nothing
        assert!(Store::load(b_path.clone()).is_solved(&lesson.id, q0));
        assert_eq!(b.import_from(&file, &course).unwrap().to_string(), "nothing new — everything in it was already here");

        for p in [a_path, b_path] {
            let _ = std::fs::remove_dir_all(p.parent().unwrap().parent().unwrap());
        }
    }

    #[test]
    fn importing_a_version_1_file_maps_positions_to_ids() {
        let course = Course::load().unwrap();
        let lesson = course.lessons().next().unwrap();
        let path = temp_path("import-v1");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let file = path.parent().unwrap().join("old.json");
        std::fs::write(&file, format!(r#"{{"version":1,"lessons":{{"{}":{{"solved":[2]}}}}}}"#, lesson.id)).unwrap();
        let mut s = Store::load(path.clone());
        s.import_from(&file, &course).unwrap();
        assert!(s.is_solved(&lesson.id, &lesson.problems[2].id));
        assert!(!s.lesson(&lesson.id).unwrap().solved.iter().any(|k| k.starts_with(INDEX_PREFIX)));

        std::fs::write(&file, "not json").unwrap();
        assert!(s.import_from(&file, &course).unwrap_err().contains("not an ML Academy progress file"));
        assert!(s.import_from(&file.with_extension("missing"), &course).unwrap_err().contains("could not read"));
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn tolerates_unknown_and_missing_fields() {
        let p: Progress = serde_json::from_str(r#"{"lessons":{"a":{"read":true,"future_field":1}},"extra":[1,2]}"#).unwrap();
        assert!(p.lessons["a"].read);
        assert_eq!(p.lessons["a"].attempts, 0);
    }
}
