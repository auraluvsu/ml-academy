//! Colours and shared styles.

use ratatui::style::{Color, Modifier, Style};
use std::sync::OnceLock;

pub const ACCENT: Color = Color::Cyan;
pub const HEADING: Color = Color::Yellow;
pub const GOOD: Color = Color::Green;
pub const BAD: Color = Color::Red;
pub const DIM: Color = Color::DarkGray;
pub const CODE: Color = Color::LightCyan;
pub const TEXT: Color = Color::Gray;

/// Class colours for scatter points.
pub const CLASS_FG: [Color; 6] =
    [Color::LightBlue, Color::LightRed, Color::LightGreen, Color::LightYellow, Color::LightMagenta, Color::LightCyan];

/// Muted class colours for decision-region backgrounds (r, g, b).
pub const CLASS_BG: [(u8, u8, u8); 6] =
    [(28, 52, 110), (120, 40, 36), (30, 92, 48), (110, 96, 24), (92, 36, 104), (24, 92, 100)];

pub fn accent() -> Style {
    Style::new().fg(ACCENT)
}

pub fn bold() -> Style {
    Style::new().add_modifier(Modifier::BOLD)
}

pub fn dim() -> Style {
    Style::new().fg(DIM)
}

pub fn title() -> Style {
    Style::new().fg(ACCENT).add_modifier(Modifier::BOLD)
}

pub fn selected() -> Style {
    Style::new().fg(Color::Black).bg(ACCENT).add_modifier(Modifier::BOLD)
}

fn truecolor() -> bool {
    static TRUE: OnceLock<bool> = OnceLock::new();
    *TRUE.get_or_init(|| {
        std::env::var("COLORTERM").map(|v| v.contains("truecolor") || v.contains("24bit")).unwrap_or(false)
    })
}

/// An RGB colour, downgraded to the 256-colour palette on terminals that do
/// not advertise 24-bit colour support.
pub fn rgb(r: u8, g: u8, b: u8) -> Color {
    if truecolor() { Color::Rgb(r, g, b) } else { Color::Indexed(to_256(r, g, b)) }
}

pub fn to_256(r: u8, g: u8, b: u8) -> u8 {
    let (max, min) = (r.max(g).max(b), r.min(g).min(b));
    if max - min < 12 {
        // grayscale ramp 232..=255 covers 8..238
        if max < 5 {
            return 16;
        }
        return 232 + ((max.saturating_sub(8) as u16 * 23 + 115) / 230).min(23) as u8;
    }
    let q = |v: u8| ((v as u16 * 5 + 127) / 255) as u8;
    16 + 36 * q(r) + 6 * q(g) + q(b)
}

/// Blend two colours: t = 0 gives `a`, t = 1 gives `b`.
pub fn blend(a: (u8, u8, u8), b: (u8, u8, u8), t: f64) -> (u8, u8, u8) {
    let t = t.clamp(0.0, 1.0);
    let mix = |x: u8, y: u8| (x as f64 + (y as f64 - x as f64) * t).round() as u8;
    (mix(a.0, b.0), mix(a.1, b.1), mix(a.2, b.2))
}

/// Background shade for a binary classifier's probability of class 1.
/// Confident regions are saturated; the 50 % boundary shows as a pale band.
pub fn prob_shade(p: f64) -> (u8, u8, u8) {
    let p = if p.is_finite() { p.clamp(0.0, 1.0) } else { 0.5 };
    let neutral = (44, 44, 50);
    let base = if p < 0.5 {
        blend(neutral, CLASS_BG[0], (0.5 - p) * 2.0)
    } else {
        blend(neutral, CLASS_BG[1], (p - 0.5) * 2.0)
    };
    if (p - 0.5).abs() < 0.04 { blend(base, (210, 210, 210), 0.55) } else { base }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palette_mapping_stays_in_range() {
        for (r, g, b) in [(0, 0, 0), (255, 255, 255), (28, 52, 110), (120, 40, 36), (128, 128, 128), (7, 7, 7)] {
            let idx = to_256(r, g, b);
            assert!(idx >= 16, "{r},{g},{b} -> {idx}");
        }
        assert_eq!(to_256(255, 0, 0), 16 + 36 * 5);
        assert_eq!(to_256(0, 0, 255), 16 + 5);
    }

    #[test]
    fn blending_and_probability_shades() {
        assert_eq!(blend((0, 0, 0), (100, 200, 50), 0.5), (50, 100, 25));
        assert_eq!(blend((10, 10, 10), (20, 20, 20), 2.0), (20, 20, 20));
        assert_eq!(prob_shade(0.0), CLASS_BG[0]);
        assert_eq!(prob_shade(1.0), CLASS_BG[1]);
        let mid = prob_shade(0.5);
        assert!(mid.0 > 100, "boundary band should be pale: {mid:?}");
        let _ = prob_shade(f64::NAN);
    }
}
