//! The learner's preferences, shared by both front-ends and saved to
//! `settings.json` next to `progress.json`.
//!
//! The file is meant to be readable and editable by hand, so a file that
//! can't be read is never silently overwritten: it is copied to
//! `settings.json.bak` before the first save replaces it.

use crate::ui::theme::Theme;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub theme: Theme,
    /// Use the mouse in the terminal app. Off by default: capturing the
    /// mouse stops the terminal's own text selection. (The window app always
    /// takes the mouse.)
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub terminal_mouse: bool,
    /// Key remaps: the key pressed → the key it acts as (see `ui::keymap`).
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub keys: BTreeMap<String, String>,
}

/// Settings together with where they live and whether reading them failed.
#[derive(Debug, Clone)]
pub struct SettingsFile {
    pub settings: Settings,
    pub path: PathBuf,
    /// Why the file on disk couldn't be read, if it couldn't. Cleared once
    /// a save has moved the unreadable file aside.
    pub load_error: Option<String>,
}

impl SettingsFile {
    /// `settings.json` in the same directory as the progress file.
    pub fn path_beside(progress: &Path) -> PathBuf {
        progress.with_file_name("settings.json")
    }

    /// Read the settings. A missing file gives the defaults; an unreadable
    /// one gives the defaults and an error to show the learner.
    pub fn load(path: PathBuf) -> SettingsFile {
        let (settings, load_error) = match std::fs::read_to_string(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (Settings::default(), None),
            Err(e) => (Settings::default(), Some(format!("couldn't read {}: {e}", path.display()))),
            Ok(text) => match serde_json::from_str(&text) {
                Ok(s) => (s, None),
                Err(e) => {
                    (Settings::default(), Some(format!("{} isn't valid settings ({e}); using the defaults", path.display())))
                }
            },
        };
        SettingsFile { settings, path, load_error }
    }

    /// Write the settings, first moving aside a file that couldn't be read
    /// so a hand edit with a typo isn't lost.
    pub fn save(&mut self) -> std::io::Result<()> {
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        if self.load_error.is_some() && self.path.exists() {
            std::fs::copy(&self.path, self.path.with_extension("json.bak"))?;
        }
        let text = serde_json::to_string_pretty(&self.settings).map_err(std::io::Error::other)? + "\n";
        let tmp = self.path.with_extension("json.tmp");
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, &self.path)?;
        self.load_error = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ml-academy-settings-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn missing_file_gives_defaults_and_saving_round_trips() {
        let d = dir("roundtrip");
        let path = SettingsFile::path_beside(&d.join("progress.json"));
        assert_eq!(path, d.join("settings.json"));
        let mut file = SettingsFile::load(path.clone());
        assert_eq!((file.settings.theme, file.load_error.is_none()), (Theme::Dark, true));

        file.settings.theme = Theme::HighContrast;
        file.save().unwrap();
        assert!(std::fs::read_to_string(&path).unwrap().contains("\"theme\": \"high-contrast\""));
        assert_eq!(SettingsFile::load(path).settings.theme, Theme::HighContrast);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn unknown_and_missing_fields_are_fine() {
        let d = dir("fields");
        std::fs::create_dir_all(&d).unwrap();
        let path = d.join("settings.json");
        std::fs::write(&path, r#"{"theme": "light", "from_the_future": 3}"#).unwrap();
        let file = SettingsFile::load(path.clone());
        assert_eq!((file.settings.theme, file.load_error), (Theme::Light, None));
        std::fs::write(&path, "{}").unwrap();
        assert_eq!(SettingsFile::load(path).settings, Settings::default());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_broken_file_is_reported_and_kept() {
        let d = dir("broken");
        std::fs::create_dir_all(&d).unwrap();
        let path = d.join("settings.json");
        std::fs::write(&path, r#"{"theme": "sepia"}"#).unwrap();
        let mut file = SettingsFile::load(path.clone());
        assert_eq!(file.settings, Settings::default());
        assert!(file.load_error.as_deref().unwrap().contains("isn't valid settings"), "{:?}", file.load_error);

        file.settings.theme = Theme::Light;
        file.save().unwrap();
        assert_eq!(std::fs::read_to_string(d.join("settings.json.bak")).unwrap(), r#"{"theme": "sepia"}"#);
        assert_eq!(SettingsFile::load(path).settings.theme, Theme::Light);
        assert!(file.load_error.is_none());
        let _ = std::fs::remove_dir_all(&d);
    }
}
