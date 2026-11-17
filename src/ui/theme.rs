//! Colours and shared styles.

use ratatui::style::{Color, Modifier, Style};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

pub const ACCENT: Color = Color::Cyan;
/// Headings use the bright variant so a front-end can theme "heading"
/// separately from the plain yellow used for secondary data series.
pub const HEADING: Color = Color::LightYellow;
pub const GOOD: Color = Color::Green;
pub const BAD: Color = Color::Red;
pub const DIM: Color = Color::DarkGray;
pub const CODE: Color = Color::LightCyan;
pub const TEXT: Color = Color::Gray;
/// Links to labs. Palette index 13 is bright magenta in a terminal; using the
/// index (rather than `LightMagenta`) lets the windowed front-end give links
/// their own colour without changing how the terminal looks.
pub const LAB: Color = Color::Indexed(13);

/// Which colour scheme data colours are drawn from. The terminal front-end
/// uses `Classic`; the windowed front-end switches to `Jade` (charcoal
/// #0d0d0d and jade #00a86b) once at start-up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Skin {
    Classic,
    Jade,
}

static SKIN: AtomicU8 = AtomicU8::new(0);

pub fn set_skin(skin: Skin) {
    SKIN.store(skin as u8, Ordering::Relaxed);
}

pub fn skin() -> Skin {
    if SKIN.load(Ordering::Relaxed) == 1 { Skin::Jade } else { Skin::Classic }
}

/// Class colours for scatter points (classic skin).
pub const CLASS_FG: [Color; 6] =
    [Color::LightBlue, Color::LightRed, Color::LightGreen, Color::LightYellow, Color::LightMagenta, Color::LightCyan];

/// Muted class colours for decision-region backgrounds (r, g, b).
pub const CLASS_BG: [(u8, u8, u8); 6] =
    [(28, 52, 110), (120, 40, 36), (30, 92, 48), (110, 96, 24), (92, 36, 104), (24, 92, 100)];

/// Jade skin: jade first, then accents chosen to stay readable on charcoal.
pub const JADE_CLASS_FG: [(u8, u8, u8); 6] =
    [(46, 230, 160), (242, 166, 90), (230, 236, 242), (95, 200, 216), (192, 156, 224), (240, 122, 110)];

pub const JADE_CLASS_BG: [(u8, u8, u8); 6] =
    [(6, 64, 43), (66, 50, 36), (52, 58, 64), (16, 60, 70), (58, 42, 76), (84, 34, 30)];

/// Colour of a data point belonging to class `i`.
pub fn class_fg(i: usize) -> Color {
    match skin() {
        Skin::Classic => CLASS_FG[i % 6],
        Skin::Jade => {
            let (r, g, b) = JADE_CLASS_FG[i % 6];
            Color::Rgb(r, g, b)
        }
    }
}

/// Background shade of a region predicted as class `i`.
pub fn class_bg(i: usize) -> (u8, u8, u8) {
    class_bg_for(skin(), i)
}

pub fn class_bg_for(skin: Skin, i: usize) -> (u8, u8, u8) {
    match skin {
        Skin::Classic => CLASS_BG[i % 6],
        Skin::Jade => JADE_CLASS_BG[i % 6],
    }
}

/// Everyday name of the colour used for class `i` ("blue votes", ...).
pub fn class_name(i: usize) -> &'static str {
    match skin() {
        Skin::Classic => ["blue", "red", "green", "yellow", "magenta", "cyan"][i % 6],
        Skin::Jade => ["jade", "amber", "white", "teal", "lilac", "coral"][i % 6],
    }
}

/// Guides and titles are written with the classic colour names. Under the
/// jade skin the same things are drawn in different colours, so the words
/// that name them are swapped to match.
pub fn localize(text: &str) -> std::borrow::Cow<'_, str> {
    localize_for(skin(), text)
}

pub fn localize_for(skin: Skin, text: &str) -> std::borrow::Cow<'_, str> {
    const JADE_WORDS: [(&str, &str); 11] = [
        ("P(red)", "P(amber)"),
        ("blue ≈ 0", "jade ≈ 0"),
        ("red ≈ 1", "amber ≈ 1"),
        ("blue is near 0", "jade is near 0"),
        ("red is near 1", "amber is near 1"),
        ("the red class", "the amber class"),
        ("(cyan)", "(mint)"),
        ("cyan train", "mint train"),
        ("(magenta)", "(lilac)"),
        ("magenta lines", "lilac lines"),
        ("Magenta lines", "Lilac lines"),
    ];
    if skin == Skin::Classic || !JADE_WORDS.iter().any(|(from, _)| text.contains(from)) {
        return std::borrow::Cow::Borrowed(text);
    }
    let mut out = text.to_string();
    for (from, to) in JADE_WORDS {
        out = out.replace(from, to);
    }
    std::borrow::Cow::Owned(out)
}

/// The dark-to-light colour ramp used for the optimiser loss landscape.
pub fn landscape_ramp() -> ((u8, u8, u8), (u8, u8, u8)) {
    match skin() {
        Skin::Classic => ((14, 22, 40), (70, 60, 110)),
        Skin::Jade => ((13, 20, 17), (18, 96, 66)),
    }
}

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
    // The windowed front-end paints pixels itself, so it always has 24-bit colour.
    skin() == Skin::Jade
        || *TRUE.get_or_init(|| {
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
    prob_shade_for(skin(), p)
}

pub fn prob_shade_for(skin: Skin, p: f64) -> (u8, u8, u8) {
    let p = if p.is_finite() { p.clamp(0.0, 1.0) } else { 0.5 };
    let neutral = match skin {
        Skin::Classic => (44, 44, 50),
        Skin::Jade => (30, 32, 31),
    };
    let base = if p < 0.5 {
        blend(neutral, class_bg_for(skin, 0), (0.5 - p) * 2.0)
    } else {
        blend(neutral, class_bg_for(skin, 1), (p - 0.5) * 2.0)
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

    #[test]
    fn jade_skin_has_its_own_data_colours() {
        assert_eq!(class_bg_for(Skin::Jade, 0), JADE_CLASS_BG[0]);
        assert_eq!(class_bg_for(Skin::Classic, 7), CLASS_BG[1]);
        assert_eq!(prob_shade_for(Skin::Jade, 0.0), JADE_CLASS_BG[0]);
        assert_eq!(prob_shade_for(Skin::Jade, 1.0), JADE_CLASS_BG[1]);
        // class 0 regions are green-dominant in the jade skin, blue-dominant in the classic one
        let (r, g, b) = prob_shade_for(Skin::Jade, 0.1);
        assert!(g > r && g > b);
        let (_, g, b) = prob_shade_for(Skin::Classic, 0.1);
        assert!(b > g);
    }

    #[test]
    fn colour_words_follow_the_skin() {
        let guide = "a (cyan) and b (magenta). P(red): blue ≈ 0 · red ≈ 1. The red arrow.";
        assert_eq!(localize_for(Skin::Classic, guide), guide);
        assert_eq!(
            localize_for(Skin::Jade, guide),
            "a (mint) and b (lilac). P(amber): jade ≈ 0 · amber ≈ 1. The red arrow."
        );
        assert!(matches!(localize_for(Skin::Jade, "nothing to change"), std::borrow::Cow::Borrowed(_)));
    }
}
