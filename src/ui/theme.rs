//! Colours and shared styles.

use ratatui::style::{Color, Modifier, Style};
use std::sync::OnceLock;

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

thread_local! {
    // Per thread: each front-end sets it on the one thread that draws, and
    // tests in parallel threads can each use a different skin.
    static SKIN: std::cell::Cell<Skin> = const { std::cell::Cell::new(Skin::Classic) };
}

pub fn set_skin(skin: Skin) {
    SKIN.with(|s| s.set(skin));
}

pub fn skin() -> Skin {
    SKIN.with(|s| s.get())
}

/// Class colours for scatter points (classic skin), from the Okabe–Ito
/// palette, which stays distinguishable with the common colour-vision
/// deficiencies: sky blue, vermilion, yellow, reddish purple, orange, blue.
/// The first two are the furthest apart, since most labs have two classes.
/// `colour_blind_safe` in the tests checks this by simulation.
pub const CLASS_FG: [(u8, u8, u8); 6] =
    [(86, 180, 233), (213, 94, 0), (240, 228, 66), (204, 121, 167), (230, 159, 0), (0, 114, 178)];

/// Muted class colours for decision-region backgrounds: 40 % of each class
/// colour over black.
pub const CLASS_BG: [(u8, u8, u8); 6] = [(34, 72, 93), (85, 38, 0), (96, 91, 26), (82, 48, 67), (92, 64, 0), (0, 46, 71)];

/// Jade skin: jade first, then Okabe–Ito colours in the order that keeps the
/// first classes furthest apart on charcoal.
pub const JADE_CLASS_FG: [(u8, u8, u8); 6] =
    [(46, 230, 160), (240, 228, 66), (0, 114, 178), (213, 94, 0), (86, 180, 233), (204, 121, 167)];

/// 40 % of each jade-skin class colour over charcoal.
pub const JADE_CLASS_BG: [(u8, u8, u8); 6] =
    [(26, 100, 72), (104, 99, 34), (8, 53, 79), (93, 45, 8), (42, 80, 101), (89, 56, 75)];

/// Marker shapes, one per class, so classes differ in shape as well as
/// colour. Training points use the filled shapes, held-out points the
/// hollow ones.
/// (`✚` is left for centroids and query points.)
pub const CLASS_MARKERS: [char; 6] = ['●', '▲', '■', '◆', '★', '▼'];
pub const CLASS_MARKERS_HOLLOW: [char; 6] = ['○', '△', '□', '◇', '☆', '▽'];

pub fn class_fg_for(skin: Skin, i: usize) -> (u8, u8, u8) {
    match skin {
        Skin::Classic => CLASS_FG[i % 6],
        Skin::Jade => JADE_CLASS_FG[i % 6],
    }
}

/// Colour of a data point belonging to class `i`.
pub fn class_fg(i: usize) -> Color {
    let (r, g, b) = class_fg_for(skin(), i);
    rgb(r, g, b)
}

/// The marker for a point of class `i`: filled for training data, hollow
/// for held-out (validation or test) data.
pub fn class_marker(i: usize, held_out: bool) -> char {
    if held_out { CLASS_MARKERS_HOLLOW[i % 6] } else { CLASS_MARKERS[i % 6] }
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
        Skin::Classic => ["blue", "red", "yellow", "pink", "orange", "navy"][i % 6],
        Skin::Jade => ["jade", "yellow", "blue", "red", "sky", "pink"][i % 6],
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
        ("P(red)", "P(yellow)"),
        ("blue ≈ 0", "jade ≈ 0"),
        ("red ≈ 1", "yellow ≈ 1"),
        ("blue is near 0", "jade is near 0"),
        ("red is near 1", "yellow is near 1"),
        ("the red class", "the yellow class"),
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
        || *TRUE
            .get_or_init(|| std::env::var("COLORTERM").map(|v| v.contains("truecolor") || v.contains("24bit")).unwrap_or(false))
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

    /// CIELAB coordinates of an sRGB colour (D65).
    fn lab((r, g, b): (f64, f64, f64)) -> [f64; 3] {
        let (x, y, z) =
            (0.4124 * r + 0.3576 * g + 0.1805 * b, 0.2126 * r + 0.7152 * g + 0.0722 * b, 0.0193 * r + 0.1192 * g + 0.9505 * b);
        let f = |t: f64| if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 };
        let (fx, fy, fz) = (f(x / 0.95047), f(y), f(z / 1.08883));
        [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
    }

    /// How a colour looks with full protanopia, deuteranopia or tritanopia
    /// (Machado, Oliveira & Fernandes 2009, severity 1), as linear RGB.
    fn simulate((r, g, b): (u8, u8, u8), m: &[[f64; 3]; 3]) -> (f64, f64, f64) {
        let lin = |c: u8| {
            let c = c as f64 / 255.0;
            if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
        };
        let v = [lin(r), lin(g), lin(b)];
        let row = |i: usize| (m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2]).clamp(0.0, 1.0);
        (row(0), row(1), row(2))
    }

    const VISION: [(&str, [[f64; 3]; 3]); 4] = [
        ("typical", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        ("protanopia", [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
        ("deuteranopia", [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
        ("tritanopia", [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]),
    ];

    /// The smallest colour difference (CIE76 ΔE) between any two of the first
    /// `n` colours, for each kind of colour vision.
    fn closest_pair(colours: &[(u8, u8, u8)], n: usize) -> Vec<(&'static str, f64)> {
        VISION
            .iter()
            .map(|(name, m)| {
                let labs: Vec<[f64; 3]> = colours[..n].iter().map(|&c| lab(simulate(c, m))).collect();
                let mut least = f64::MAX;
                for i in 0..n {
                    for j in i + 1..n {
                        let d = (0..3).map(|k| (labs[i][k] - labs[j][k]).powi(2)).sum::<f64>().sqrt();
                        least = least.min(d);
                    }
                }
                (*name, least)
            })
            .collect()
    }

    #[test]
    fn colour_blind_safe() {
        // (palette, minimum ΔE between the first 2, the first 3, and all 6)
        type Check<'a> = (&'a str, &'a [(u8, u8, u8)], [f64; 3]);
        let checks: [Check; 4] = [
            ("classic points", &CLASS_FG, [80.0, 30.0, 15.0]),
            ("jade points", &JADE_CLASS_FG, [50.0, 40.0, 15.0]),
            ("classic regions", &CLASS_BG, [40.0, 15.0, 8.0]),
            ("jade regions", &JADE_CLASS_BG, [25.0, 18.0, 8.0]),
        ];
        for (what, palette, minimum) in checks {
            for (n, least) in [2, 3, 6].into_iter().zip(minimum) {
                for (vision, d) in closest_pair(palette, n) {
                    assert!(d >= least, "{what}: the first {n} are only ΔE {d:.1} apart with {vision}");
                }
            }
        }
        // every class also has its own shape
        for markers in [CLASS_MARKERS, CLASS_MARKERS_HOLLOW] {
            let mut unique = markers.to_vec();
            unique.dedup();
            assert_eq!(unique.len(), 6);
        }
        assert_eq!((class_marker(1, false), class_marker(1, true), class_marker(7, false)), ('▲', '△', '▲'));
    }

    #[test]
    fn colour_words_follow_the_skin() {
        let guide = "a (cyan) and b (magenta). P(red): blue ≈ 0 · red ≈ 1. The red arrow.";
        assert_eq!(localize_for(Skin::Classic, guide), guide);
        assert_eq!(localize_for(Skin::Jade, guide), "a (mint) and b (lilac). P(yellow): jade ≈ 0 · yellow ≈ 1. The red arrow.");
        assert!(matches!(localize_for(Skin::Jade, "nothing to change"), std::borrow::Cow::Borrowed(_)));
    }
}
