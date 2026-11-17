//! The window's own settings — zoom, size, position, maximised and full
//! screen — saved to `window.json` next to `progress.json` when the window
//! closes and restored when it next opens.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WindowSettings {
    /// Text zoom on top of the display's scaling (1.0 = 100 %).
    pub zoom: f32,
    /// Size of the window's contents when neither maximised nor full
    /// screen, in logical pixels so it survives a change of display scaling.
    pub size: Option<(f64, f64)>,
    /// Position of the window's top-left corner (physical pixels) when
    /// neither maximised nor full screen.
    pub position: Option<(i32, i32)>,
    pub maximized: bool,
    pub fullscreen: bool,
}

impl Default for WindowSettings {
    fn default() -> Self {
        WindowSettings { zoom: 1.0, size: None, position: None, maximized: false, fullscreen: false }
    }
}

/// A rectangle in physical pixels: a monitor's position and size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl WindowSettings {
    /// `window.json` in the same directory as the progress file.
    pub fn path_beside(progress: &Path) -> PathBuf {
        progress.with_file_name("window.json")
    }

    /// Read the settings, falling back to the defaults for a missing or
    /// unreadable file (losing window settings is harmless).
    pub fn load(path: &Path) -> WindowSettings {
        std::fs::read_to_string(path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(self).map_err(std::io::Error::other)?)
    }

    /// The zoom to use, kept within `range` and replacing nonsense values.
    pub fn zoom_within(&self, range: (f32, f32)) -> f32 {
        if self.zoom.is_finite() { self.zoom.clamp(range.0, range.1) } else { 1.0 }
    }

    /// The saved size in physical pixels at `scale`, no smaller than `min` and
    /// no larger than the monitor.
    pub fn size_on(&self, scale: f64, min: (u32, u32), monitor: Option<Rect>) -> Option<(u32, u32)> {
        let (w, h) = self.size.filter(|(w, h)| w.is_finite() && h.is_finite() && *w > 0.0 && *h > 0.0)?;
        let (mut w, mut h) = ((w * scale).round() as u32, (h * scale).round() as u32);
        if let Some(m) = monitor {
            w = w.min(m.width);
            h = h.min(m.height);
        }
        Some((w.max(min.0), h.max(min.1)))
    }

    /// The saved position, if a window of `size` placed there would still
    /// have its title bar on one of `monitors` (so it can be grabbed).
    /// Monitors get unplugged and rearranged, so a stale position is dropped.
    pub fn position_on(&self, size: (u32, u32), monitors: &[Rect]) -> Option<(i32, i32)> {
        let (x, y) = self.position?;
        // the middle of the top strip of the window
        let (cx, cy) = (x.saturating_add((size.0 / 2) as i32), y.saturating_add(16));
        monitors
            .iter()
            .any(|m| {
                cx >= m.x && cy >= m.y && cx < m.x.saturating_add(m.width as i32) && cy < m.y.saturating_add(m.height as i32)
            })
            .then_some((x, y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCREEN: Rect = Rect { x: 0, y: 0, width: 1920, height: 1080 };

    #[test]
    fn round_trips_and_tolerates_bad_files() {
        let dir = std::env::temp_dir().join(format!("ml-academy-window-{}", std::process::id()));
        let path = WindowSettings::path_beside(&dir.join("progress.json"));
        assert_eq!(path, dir.join("window.json"));
        assert_eq!(WindowSettings::load(&path), WindowSettings::default(), "missing file");

        let s = WindowSettings {
            zoom: 1.21,
            size: Some((1000.0, 700.0)),
            position: Some((40, 30)),
            maximized: true,
            fullscreen: false,
        };
        s.save(&path).unwrap();
        assert_eq!(WindowSettings::load(&path), s);

        std::fs::write(&path, "{ not json").unwrap();
        assert_eq!(WindowSettings::load(&path), WindowSettings::default());
        std::fs::write(&path, r#"{"zoom": 1.5, "future": true}"#).unwrap();
        assert_eq!(WindowSettings::load(&path).zoom, 1.5, "unknown fields and missing ones are fine");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn zoom_is_kept_in_range() {
        let z = |zoom| WindowSettings { zoom, ..Default::default() }.zoom_within((0.6, 2.5));
        assert_eq!(z(1.3), 1.3);
        assert_eq!(z(9.0), 2.5);
        assert_eq!(z(0.1), 0.6);
        assert_eq!(z(f32::NAN), 1.0);
    }

    #[test]
    fn size_scales_and_fits_the_monitor() {
        let s = WindowSettings { size: Some((1000.0, 700.0)), ..Default::default() };
        assert_eq!(s.size_on(1.0, (640, 400), Some(SCREEN)), Some((1000, 700)));
        assert_eq!(s.size_on(1.5, (640, 400), Some(SCREEN)), Some((1500, 1050)));
        assert_eq!(s.size_on(2.0, (640, 400), Some(SCREEN)), Some((1920, 1080)), "clamped to the monitor");
        assert_eq!(s.size_on(0.5, (640, 400), Some(SCREEN)), Some((640, 400)), "never below the minimum");
        assert_eq!(WindowSettings::default().size_on(1.0, (640, 400), Some(SCREEN)), None);
        let bad = WindowSettings { size: Some((f64::NAN, -3.0)), ..Default::default() };
        assert_eq!(bad.size_on(1.0, (640, 400), None), None);
    }

    #[test]
    fn positions_off_every_monitor_are_dropped() {
        let at = |x, y| WindowSettings { position: Some((x, y)), ..Default::default() };
        let size = (1000, 700);
        assert_eq!(at(100, 50).position_on(size, &[SCREEN]), Some((100, 50)));
        // the second monitor has been unplugged
        assert_eq!(at(2500, 100).position_on(size, &[SCREEN]), None);
        let second = Rect { x: 1920, y: 0, width: 1920, height: 1080 };
        assert_eq!(at(2500, 100).position_on(size, &[SCREEN, second]), Some((2500, 100)));
        // mostly off the left edge, but the title bar is still reachable
        assert_eq!(at(-400, 10).position_on(size, &[SCREEN]), Some((-400, 10)));
        assert_eq!(at(-900, 10).position_on(size, &[SCREEN]), None);
        assert_eq!(at(100, 1075).position_on(size, &[SCREEN]), None, "title bar below the screen");
        assert_eq!(WindowSettings::default().position_on(size, &[SCREEN]), None);
        assert_eq!(at(i32::MAX, i32::MAX).position_on(size, &[SCREEN]), None);
    }
}
