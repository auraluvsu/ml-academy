//! Colours and shared styles.
//!
//! The screens are written against the 16 named terminal colours plus a few
//! RGB data colours (class colours, decision regions, landscapes). What those
//! look like depends on two things:
//!
//! * the **skin** — which front-end is drawing: `Classic` in a terminal,
//!   `Jade` (charcoal #0d0d0d and jade #00a86b) in the window app, and
//! * the **theme** the learner picked in the settings: dark, light or
//!   high-contrast.
//!
//! In the dark theme a terminal shows the named colours its own way, as it
//! always has. Every other combination is a [`Scheme`]: a table giving each
//! named colour an exact RGB value. The window app resolves colours through
//! it when painting, and the terminal app runs [`recolor`] over each frame so
//! the light and high-contrast themes look the same in any terminal.

use ratatui::buffer::Buffer;
use ratatui::style::{Color, Modifier, Style};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

pub type Rgb = (u8, u8, u8);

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

/// Which front-end is drawing. The terminal front-end uses `Classic`; the
/// windowed front-end switches to `Jade` (charcoal #0d0d0d and jade #00a86b)
/// once at start-up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Skin {
    Classic,
    Jade,
}

/// The colour theme chosen on the settings screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Theme {
    #[default]
    Dark,
    Light,
    HighContrast,
}

impl Theme {
    pub const ALL: [Theme; 3] = [Theme::Dark, Theme::Light, Theme::HighContrast];

    pub fn name(self) -> &'static str {
        match self {
            Theme::Dark => "Dark",
            Theme::Light => "Light",
            Theme::HighContrast => "High contrast",
        }
    }

    pub fn describe(self) -> &'static str {
        match self {
            Theme::Dark => "Light text on a dark background. In a terminal, your terminal's own colours.",
            Theme::Light => "Dark text on a light background, for bright rooms and printed-page habits.",
            Theme::HighContrast => "White and vivid colours on pure black, with every colour at least 7:1 against it.",
        }
    }
}

thread_local! {
    // Per thread: each front-end sets these on the one thread that draws, and
    // tests in parallel threads can each use a different look.
    static SKIN: std::cell::Cell<Skin> = const { std::cell::Cell::new(Skin::Classic) };
    static THEME: std::cell::Cell<Theme> = const { std::cell::Cell::new(Theme::Dark) };
}

pub fn set_skin(skin: Skin) {
    SKIN.with(|s| s.set(skin));
}

pub fn skin() -> Skin {
    SKIN.with(|s| s.get())
}

pub fn set_theme(theme: Theme) {
    THEME.with(|t| t.set(theme));
}

pub fn theme() -> Theme {
    THEME.with(|t| t.get())
}

// ---------------------------------------------------------------- schemes

/// Whether a colour is used for text or for the cell behind it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layer {
    Foreground,
    Background,
}

/// Exact colours for the named terminal colours.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scheme {
    /// The page. `Color::Black` and the default background both mean this,
    /// so text drawn "black on the accent" is page-coloured on every theme.
    pub background: Rgb,
    /// The default text colour (`Color::Reset` as a foreground).
    pub text: Rgb,
    /// `Color::DarkGray` used as a background: the highlighted row of a list.
    pub highlight: Rgb,
    /// Palette index 13, the colour of links to labs.
    pub link: Rgb,
    /// The 16 named colours as foregrounds, in ANSI order (black, red,
    /// green, yellow, blue, magenta, cyan, gray, then the bright eight).
    pub named: [Rgb; 16],
}

/// The window app's original look: charcoal and jade.
pub const JADE_DARK: Scheme = Scheme {
    background: (0x0d, 0x0d, 0x0d),
    text: (0xd0, 0xd8, 0xd3),
    highlight: (0x62, 0x6e, 0x67),
    link: (0x66, 0xd9, 0xc2),
    named: [
        (0x0d, 0x0d, 0x0d),
        (0xe0, 0x5a, 0x5a),
        (0x00, 0xa8, 0x6b),
        (0xe6, 0xb4, 0x50),
        (0x3f, 0xb5, 0xa8),
        (0x9d, 0x8c, 0xd6),
        (0x00, 0xa8, 0x6b),
        (0xb8, 0xc1, 0xbc),
        (0x62, 0x6e, 0x67),
        (0xf0, 0x7a, 0x6e),
        (0x35, 0xe0, 0xa1),
        (0x3d, 0xe8, 0xa6),
        (0x5f, 0xc8, 0xd8),
        (0xb4, 0xa0, 0xe6),
        (0x8f, 0xe8, 0xc8),
        (0xf1, 0xf5, 0xf2),
    ],
};

/// What a typical terminal shows. Only used where something needs an exact
/// value for the classic dark look; the terminal itself draws its own.
pub const CLASSIC_DARK: Scheme = Scheme {
    background: (0x00, 0x00, 0x00),
    text: (0xcc, 0xcc, 0xcc),
    highlight: (0x76, 0x76, 0x76),
    link: (0xd6, 0x70, 0xd6),
    named: [
        (0x00, 0x00, 0x00),
        (0xcd, 0x31, 0x31),
        (0x0d, 0xbc, 0x79),
        (0xe5, 0xe5, 0x10),
        (0x24, 0x72, 0xc8),
        (0xbc, 0x3f, 0xbc),
        (0x11, 0xa8, 0xcd),
        (0xcc, 0xcc, 0xcc),
        (0x76, 0x76, 0x76),
        (0xf1, 0x4c, 0x4c),
        (0x23, 0xd1, 0x8b),
        (0xf5, 0xf5, 0x43),
        (0x3b, 0x8e, 0xea),
        (0xd6, 0x70, 0xd6),
        (0x29, 0xb8, 0xdb),
        (0xf2, 0xf2, 0xf2),
    ],
};

/// Light theme in the terminal: ink on off-white, with a teal accent.
pub const CLASSIC_LIGHT: Scheme = Scheme {
    background: (0xfb, 0xfb, 0xf8),
    text: (0x24, 0x26, 0x2b),
    highlight: (0xd9, 0xdf, 0xe8),
    link: (0x8e, 0x2d, 0x9b),
    named: [
        (0xfb, 0xfb, 0xf8),
        (0xb4, 0x23, 0x23),
        (0x1a, 0x73, 0x34),
        (0x8a, 0x5a, 0x00),
        (0x1f, 0x4f, 0xb0),
        (0x8e, 0x2d, 0x9b),
        (0x00, 0x6a, 0x85),
        (0x2e, 0x31, 0x36),
        (0x5f, 0x63, 0x6a),
        (0xb0, 0x3a, 0x1a),
        (0x2b, 0x74, 0x2b),
        (0x80, 0x50, 0x00),
        (0x1d, 0x5e, 0xb0),
        (0x9a, 0x2f, 0xa8),
        (0x00, 0x5e, 0x80),
        (0x0b, 0x0c, 0x0e),
    ],
};

/// Light theme in the window: ink on a pale green-white, with deep jade.
pub const JADE_LIGHT: Scheme = Scheme {
    background: (0xf5, 0xf8, 0xf6),
    text: (0x1c, 0x24, 0x20),
    highlight: (0xd3, 0xe6, 0xdb),
    link: (0x00, 0x72, 0x68),
    named: [
        (0xf5, 0xf8, 0xf6),
        (0xb4, 0x2b, 0x2b),
        (0x00, 0x7a, 0x4d),
        (0x87, 0x5c, 0x00),
        (0x10, 0x6b, 0x62),
        (0x6a, 0x4c, 0xb0),
        (0x00, 0x7a, 0x4d),
        (0x2a, 0x33, 0x2e),
        (0x5a, 0x66, 0x60),
        (0xa8, 0x3a, 0x2c),
        (0x0b, 0x78, 0x48),
        (0x00, 0x6a, 0x43),
        (0x15, 0x63, 0x8f),
        (0x76, 0x52, 0xbb),
        (0x00, 0x6d, 0x5b),
        (0x08, 0x10, 0x0c),
    ],
};

/// High contrast in the terminal: white and vivid colours on black.
pub const CLASSIC_HIGH_CONTRAST: Scheme = Scheme {
    background: (0x00, 0x00, 0x00),
    text: (0xf2, 0xf2, 0xf2),
    highlight: (0x33, 0x33, 0x33),
    link: (0xf4, 0xaa, 0xff),
    named: [
        (0x00, 0x00, 0x00),
        (0xff, 0x6e, 0x6e),
        (0x4c, 0xff, 0x7a),
        (0xff, 0xd7, 0x00),
        (0x7c, 0xb8, 0xff),
        (0xe6, 0x8c, 0xff),
        (0x00, 0xe5, 0xff),
        (0xf2, 0xf2, 0xf2),
        (0xbd, 0xbd, 0xbd),
        (0xff, 0x9e, 0x94),
        (0x9c, 0xff, 0xb4),
        (0xff, 0xf1, 0x5c),
        (0xa6, 0xd0, 0xff),
        (0xf4, 0xaa, 0xff),
        (0x9c, 0xf6, 0xff),
        (0xff, 0xff, 0xff),
    ],
};

/// High contrast in the window: the jade family brightened, on black.
pub const JADE_HIGH_CONTRAST: Scheme = Scheme {
    background: (0x00, 0x00, 0x00),
    text: (0xf0, 0xf8, 0xf4),
    highlight: (0x1e, 0x3a, 0x2e),
    link: (0x8c, 0xff, 0xf0),
    named: [
        (0x00, 0x00, 0x00),
        (0xff, 0x78, 0x78),
        (0x33, 0xff, 0xb0),
        (0xff, 0xd8, 0x4a),
        (0x5c, 0xe8, 0xdc),
        (0xd0, 0xb8, 0xff),
        (0x33, 0xff, 0xb0),
        (0xe6, 0xf0, 0xea),
        (0xb0, 0xc4, 0xb9),
        (0xff, 0xa0, 0x96),
        (0x8c, 0xff, 0xcf),
        (0x7d, 0xff, 0xc8),
        (0x8c, 0xe6, 0xff),
        (0xdc, 0xc8, 0xff),
        (0xb4, 0xff, 0xe6),
        (0xff, 0xff, 0xff),
    ],
};

pub fn scheme_for(skin: Skin, theme: Theme) -> &'static Scheme {
    match (skin, theme) {
        (Skin::Classic, Theme::Dark) => &CLASSIC_DARK,
        (Skin::Classic, Theme::Light) => &CLASSIC_LIGHT,
        (Skin::Classic, Theme::HighContrast) => &CLASSIC_HIGH_CONTRAST,
        (Skin::Jade, Theme::Dark) => &JADE_DARK,
        (Skin::Jade, Theme::Light) => &JADE_LIGHT,
        (Skin::Jade, Theme::HighContrast) => &JADE_HIGH_CONTRAST,
    }
}

/// The scheme of the current skin and theme.
pub fn scheme() -> &'static Scheme {
    scheme_for(skin(), theme())
}

/// The ANSI number (0–15) of a named colour.
fn ansi(color: Color) -> Option<usize> {
    Some(match color {
        Color::Black => 0,
        Color::Red => 1,
        Color::Green => 2,
        Color::Yellow => 3,
        Color::Blue => 4,
        Color::Magenta => 5,
        Color::Cyan => 6,
        Color::Gray => 7,
        Color::DarkGray => 8,
        Color::LightRed => 9,
        Color::LightGreen => 10,
        Color::LightYellow => 11,
        Color::LightBlue => 12,
        Color::LightMagenta => 13,
        Color::LightCyan => 14,
        Color::White => 15,
        _ => return None,
    })
}

impl Scheme {
    /// The RGB value a colour is drawn with.
    pub fn resolve(&self, color: Color, layer: Layer) -> Rgb {
        match color {
            Color::Reset => match layer {
                Layer::Foreground => self.text,
                Layer::Background => self.background,
            },
            Color::Rgb(r, g, b) => (r, g, b),
            Color::Black => self.background,
            Color::DarkGray if layer == Layer::Background => self.highlight,
            Color::Indexed(13) => self.link,
            Color::Indexed(i @ 0..=15) => self.named[i as usize],
            Color::Indexed(i @ 16..=231) => {
                let i = i - 16;
                let level = |v: u8| if v == 0 { 0 } else { 55 + 40 * v };
                (level(i / 36), level((i / 6) % 6), level(i % 6))
            }
            Color::Indexed(i) => {
                let v = 8 + 10 * (i - 232);
                (v, v, v)
            }
            named => self.named[ansi(named).unwrap_or(7)],
        }
    }
}

/// The RGB value a colour is drawn with in the current skin and theme.
pub fn resolve(color: Color, layer: Layer) -> Rgb {
    scheme().resolve(color, layer)
}

/// Give every cell of a finished frame exact colours from the current
/// scheme, so the light and high-contrast themes don't depend on the
/// terminal's palette. The dark theme is left to the terminal.
pub fn recolor(buf: &mut Buffer) {
    if theme() == Theme::Dark {
        return;
    }
    let scheme = scheme();
    let to = |c: Rgb| rgb(c.0, c.1, c.2);
    for cell in buf.content.iter_mut() {
        let (mut fg, bg) = (scheme.resolve(cell.fg, Layer::Foreground), scheme.resolve(cell.bg, Layer::Background));
        if cell.modifier.contains(Modifier::DIM) {
            // terminals dim towards black, which on a light page makes text
            // darker rather than fainter; fade it towards the page instead
            fg = blend(fg, bg, 0.4);
            cell.modifier.remove(Modifier::DIM);
        }
        cell.fg = to(fg);
        cell.bg = to(bg);
    }
}

// ----------------------------------------------------------- data colours

/// Class colours for scatter points (classic skin), from the Okabe–Ito
/// palette, which stays distinguishable with the common colour-vision
/// deficiencies: sky blue, vermilion, yellow, reddish purple, orange, blue.
/// The first two are the furthest apart, since most labs have two classes.
/// `colour_blind_safe` in the tests checks this by simulation.
pub const CLASS_FG: [Rgb; 6] = [(86, 180, 233), (213, 94, 0), (240, 228, 66), (204, 121, 167), (230, 159, 0), (0, 114, 178)];

/// Muted class colours for decision-region backgrounds: 40 % of each class
/// colour over black.
pub const CLASS_BG: [Rgb; 6] = [(34, 72, 93), (85, 38, 0), (96, 91, 26), (82, 48, 67), (92, 64, 0), (0, 46, 71)];

/// Jade skin: jade first, then Okabe–Ito colours in the order that keeps the
/// first classes furthest apart on charcoal.
pub const JADE_CLASS_FG: [Rgb; 6] =
    [(46, 230, 160), (240, 228, 66), (0, 114, 178), (213, 94, 0), (86, 180, 233), (204, 121, 167)];

/// 40 % of each jade-skin class colour over charcoal.
pub const JADE_CLASS_BG: [Rgb; 6] = [(26, 100, 72), (104, 99, 34), (8, 53, 79), (93, 45, 8), (42, 80, 101), (89, 56, 75)];

/// Class colours on a light page. The first two are the classic ones
/// deepened; the rest were chosen to stay apart under the same colour-vision
/// simulation, since the light Okabe–Ito yellow and orange don't read on a
/// light page. They have their own names (see `class_name`).
pub const LIGHT_CLASS_FG: [Rgb; 6] = [(0, 114, 178), (205, 80, 0), (135, 0, 255), (30, 0, 150), (210, 135, 90), (150, 0, 105)];

/// The jade-skin class colours for a light page, chosen the same way.
pub const LIGHT_JADE_CLASS_FG: [Rgb; 6] =
    [(0, 135, 90), (165, 140, 0), (0, 0, 150), (240, 90, 225), (135, 0, 255), (150, 0, 105)];

/// How much of a class colour tints a decision region on a light page.
const LIGHT_REGION_TINT: f64 = 0.32;

/// Marker shapes, one per class, so classes differ in shape as well as
/// colour. Training points use the filled shapes, held-out points the
/// hollow ones.
/// (`✚` is left for centroids and query points.)
pub const CLASS_MARKERS: [char; 6] = ['●', '▲', '■', '◆', '★', '▼'];
pub const CLASS_MARKERS_HOLLOW: [char; 6] = ['○', '△', '□', '◇', '☆', '▽'];

pub fn class_fg_for(skin: Skin, theme: Theme, i: usize) -> Rgb {
    match (skin, theme) {
        (Skin::Classic, Theme::Light) => LIGHT_CLASS_FG[i % 6],
        (Skin::Jade, Theme::Light) => LIGHT_JADE_CLASS_FG[i % 6],
        (Skin::Classic, _) => CLASS_FG[i % 6],
        (Skin::Jade, _) => JADE_CLASS_FG[i % 6],
    }
}

/// Colour of a data point belonging to class `i`.
pub fn class_fg(i: usize) -> Color {
    let (r, g, b) = class_fg_for(skin(), theme(), i);
    rgb(r, g, b)
}

/// The marker for a point of class `i`: filled for training data, hollow
/// for held-out (validation or test) data.
pub fn class_marker(i: usize, held_out: bool) -> char {
    if held_out { CLASS_MARKERS_HOLLOW[i % 6] } else { CLASS_MARKERS[i % 6] }
}

/// Background shade of a region predicted as class `i`.
pub fn class_bg(i: usize) -> Rgb {
    class_bg_for(skin(), theme(), i)
}

pub fn class_bg_for(skin: Skin, theme: Theme, i: usize) -> Rgb {
    match (skin, theme) {
        (_, Theme::Light) => blend(scheme_for(skin, theme).background, class_fg_for(skin, theme, i), LIGHT_REGION_TINT),
        (Skin::Classic, _) => CLASS_BG[i % 6],
        (Skin::Jade, _) => JADE_CLASS_BG[i % 6],
    }
}

/// Everyday name of the colour used for class `i` ("blue votes", ...).
pub fn class_name(i: usize) -> &'static str {
    match (skin(), theme()) {
        (Skin::Classic, Theme::Light) => ["blue", "red", "purple", "navy", "tan", "magenta"][i % 6],
        (Skin::Jade, Theme::Light) => ["jade", "yellow", "navy", "pink", "violet", "plum"][i % 6],
        (Skin::Classic, _) => ["blue", "red", "yellow", "pink", "orange", "navy"][i % 6],
        (Skin::Jade, _) => ["jade", "yellow", "blue", "red", "sky", "pink"][i % 6],
    }
}

/// Guides and titles are written with the classic colour names on a dark
/// page. Under the jade skin the same things are drawn in different colours,
/// and on the light theme the probability boundary is a grey band rather than
/// a pale one, so the words that name them are swapped to match.
pub fn localize(text: &str) -> std::borrow::Cow<'_, str> {
    localize_for(skin(), theme(), text)
}

pub fn localize_for(skin: Skin, theme: Theme, text: &str) -> std::borrow::Cow<'_, str> {
    const JADE_WORDS: &[(&str, &str)] = &[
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
    const LIGHT_WORDS: &[(&str, &str)] = &[("pale band", "grey band")];
    let mut lists: Vec<&[(&str, &str)]> = Vec::new();
    if skin == Skin::Jade {
        lists.push(JADE_WORDS);
    }
    if theme == Theme::Light {
        lists.push(LIGHT_WORDS);
    }
    let words = || lists.iter().flat_map(|l| l.iter());
    if !words().any(|(from, _)| text.contains(from)) {
        return std::borrow::Cow::Borrowed(text);
    }
    let mut out = text.to_string();
    for (from, to) in words() {
        out = out.replace(from, to);
    }
    std::borrow::Cow::Owned(out)
}

/// The colour ramp used for the optimiser loss landscape, from the lowest
/// loss to the highest.
pub fn landscape_ramp() -> (Rgb, Rgb) {
    match (skin(), theme()) {
        (Skin::Classic, Theme::Light) => ((246, 247, 252), (150, 160, 215)),
        (Skin::Jade, Theme::Light) => ((244, 248, 246), (125, 195, 165)),
        (Skin::Classic, _) => ((14, 22, 40), (70, 60, 110)),
        (Skin::Jade, _) => ((13, 20, 17), (18, 96, 66)),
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
pub fn blend(a: Rgb, b: Rgb, t: f64) -> Rgb {
    let t = t.clamp(0.0, 1.0);
    let mix = |x: u8, y: u8| (x as f64 + (y as f64 - x as f64) * t).round() as u8;
    (mix(a.0, b.0), mix(a.1, b.1), mix(a.2, b.2))
}

/// Background shade for a binary classifier's probability of class 1.
/// Confident regions are saturated; the 50 % boundary shows as a band that
/// stands out from both (pale on dark themes, grey on the light one).
pub fn prob_shade(p: f64) -> Rgb {
    prob_shade_for(skin(), theme(), p)
}

pub fn prob_shade_for(skin: Skin, theme: Theme, p: f64) -> Rgb {
    let p = if p.is_finite() { p.clamp(0.0, 1.0) } else { 0.5 };
    let (neutral, band) = match (skin, theme) {
        (_, Theme::Light) => ((232, 233, 234), (105, 105, 110)),
        (Skin::Classic, _) => ((44, 44, 50), (210, 210, 210)),
        (Skin::Jade, _) => ((30, 32, 31), (210, 210, 210)),
    };
    let base = if p < 0.5 {
        blend(neutral, class_bg_for(skin, theme, 0), (0.5 - p) * 2.0)
    } else {
        blend(neutral, class_bg_for(skin, theme, 1), (p - 0.5) * 2.0)
    };
    if (p - 0.5).abs() < 0.04 { blend(base, band, 0.55) } else { base }
}

/// WCAG contrast ratio between two colours (1 to 21).
pub fn contrast(a: Rgb, b: Rgb) -> f64 {
    let lum = |(r, g, b): Rgb| {
        let lin = |c: u8| {
            let c = c as f64 / 255.0;
            if c <= 0.03928 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
        };
        0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
    };
    let (x, y) = (lum(a), lum(b));
    (x.max(y) + 0.05) / (x.min(y) + 0.05)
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
        assert_eq!(class_bg_for(Skin::Jade, Theme::Dark, 0), JADE_CLASS_BG[0]);
        assert_eq!(class_bg_for(Skin::Classic, Theme::Dark, 7), CLASS_BG[1]);
        assert_eq!(prob_shade_for(Skin::Jade, Theme::Dark, 0.0), JADE_CLASS_BG[0]);
        assert_eq!(prob_shade_for(Skin::Jade, Theme::Dark, 1.0), JADE_CLASS_BG[1]);
        // class 0 regions are green-dominant in the jade skin, blue-dominant in the classic one
        let (r, g, b) = prob_shade_for(Skin::Jade, Theme::Dark, 0.1);
        assert!(g > r && g > b);
        let (_, g, b) = prob_shade_for(Skin::Classic, Theme::Dark, 0.1);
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
        let light_regions = |skin| std::array::from_fn::<Rgb, 6, _>(|i| class_bg_for(skin, Theme::Light, i));
        let checks: [Check; 8] = [
            ("classic points", &CLASS_FG, [80.0, 30.0, 15.0]),
            ("jade points", &JADE_CLASS_FG, [50.0, 40.0, 15.0]),
            ("classic regions", &CLASS_BG, [40.0, 15.0, 8.0]),
            ("jade regions", &JADE_CLASS_BG, [25.0, 18.0, 8.0]),
            ("classic points, light", &LIGHT_CLASS_FG, [80.0, 40.0, 20.0]),
            ("jade points, light", &LIGHT_JADE_CLASS_FG, [38.0, 38.0, 20.0]),
            ("classic regions, light", &light_regions(Skin::Classic), [25.0, 15.0, 8.0]),
            ("jade regions, light", &light_regions(Skin::Jade), [17.0, 15.0, 9.0]),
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
        assert_eq!(localize_for(Skin::Classic, Theme::Dark, guide), guide);
        assert_eq!(
            localize_for(Skin::Jade, Theme::Dark, guide),
            "a (mint) and b (lilac). P(yellow): jade ≈ 0 · yellow ≈ 1. The red arrow."
        );
        assert!(matches!(localize_for(Skin::Jade, Theme::Dark, "nothing to change"), std::borrow::Cow::Borrowed(_)));
        let band = "red ≈ 1 · pale band = boundary";
        assert_eq!(localize_for(Skin::Classic, Theme::HighContrast, band), band);
        assert_eq!(localize_for(Skin::Classic, Theme::Light, band), "red ≈ 1 · grey band = boundary");
        assert_eq!(localize_for(Skin::Jade, Theme::Light, band), "yellow ≈ 1 · grey band = boundary");
    }

    const SKINS: [Skin; 2] = [Skin::Classic, Skin::Jade];

    /// The text colours a screen draws on the page (everything but black,
    /// which means the page itself).
    fn text_colours(s: &Scheme) -> Vec<(String, Rgb)> {
        let mut out: Vec<(String, Rgb)> = (1..16).map(|i| (format!("named colour {i}"), s.named[i])).collect();
        out.push(("default text".into(), s.text));
        out.push(("lab links".into(), s.link));
        out
    }

    #[test]
    fn light_and_high_contrast_text_is_readable() {
        for skin in SKINS {
            for (theme, least) in [(Theme::Light, 4.5), (Theme::HighContrast, 7.0)] {
                let s = scheme_for(skin, theme);
                for (what, c) in text_colours(s) {
                    let r = contrast(c, s.background);
                    assert!(r >= least, "{skin:?} {theme:?}: {what} {c:?} is only {r:.2}:1 on the page");
                }
                // a highlighted list row, the selection bar (page colour on the
                // accent) and a toast (page colour on yellow)
                let pairs = [
                    ("body text on a highlighted row", s.named[7], s.highlight),
                    ("the selection bar", s.background, s.named[6]),
                    ("a toast", s.background, s.named[3]),
                ];
                for (what, fg, bg) in pairs {
                    let r = contrast(fg, bg);
                    assert!(r >= least, "{skin:?} {theme:?}: {what} is only {r:.2}:1");
                }
            }
            // the dark window scheme is the original one, unchanged
            assert_eq!(scheme_for(Skin::Jade, Theme::Dark).background, (13, 13, 13));
            assert_eq!(scheme_for(Skin::Jade, Theme::Dark).named[6], (0, 168, 107));
        }
    }

    #[test]
    fn schemes_resolve_every_kind_of_colour() {
        let s = &CLASSIC_LIGHT;
        assert_eq!(s.resolve(Color::Reset, Layer::Background), s.background);
        assert_eq!(s.resolve(Color::Reset, Layer::Foreground), s.text);
        assert_eq!(s.resolve(Color::Black, Layer::Foreground), s.background, "black means the page");
        assert_eq!(s.resolve(Color::DarkGray, Layer::Foreground), s.named[8]);
        assert_eq!(s.resolve(Color::DarkGray, Layer::Background), s.highlight);
        assert_eq!(s.resolve(LAB, Layer::Foreground), s.link);
        assert_eq!(s.resolve(Color::Indexed(6), Layer::Foreground), s.named[6]);
        assert_eq!(s.resolve(Color::Indexed(16), Layer::Foreground), (0, 0, 0));
        assert_eq!(s.resolve(Color::Indexed(255), Layer::Foreground), (238, 238, 238));
        assert_eq!(s.resolve(Color::Rgb(1, 2, 3), Layer::Background), (1, 2, 3));
    }

    #[test]
    fn recolor_paints_the_page_except_in_the_dark_theme() {
        use ratatui::layout::Rect;
        let draw = || {
            let mut buf = Buffer::empty(Rect::new(0, 0, 3, 1));
            buf.set_string(0, 0, "a", Style::new().fg(Color::Gray));
            buf.set_string(1, 0, "b", selected());
            buf.set_string(2, 0, "c", dim());
            buf
        };
        set_skin(Skin::Jade); // 24-bit colour, so the values can be compared exactly
        set_theme(Theme::Dark);
        let mut buf = draw();
        recolor(&mut buf);
        assert_eq!(buf, draw(), "the dark theme leaves colours to the front-end");

        set_theme(Theme::Light);
        recolor(&mut buf);
        let s = &JADE_LIGHT;
        let rgb = |c: Rgb| Color::Rgb(c.0, c.1, c.2);
        assert_eq!((buf[(0, 0)].fg, buf[(0, 0)].bg), (rgb(s.named[7]), rgb(s.background)));
        assert_eq!((buf[(1, 0)].fg, buf[(1, 0)].bg), (rgb(s.background), rgb(s.named[6])));
        assert_eq!(buf[(2, 0)].fg, rgb(s.named[8]));
        set_theme(Theme::Dark);
        set_skin(Skin::Classic);
    }

    #[test]
    fn light_data_colours_are_tints_of_the_page() {
        for skin in SKINS {
            let page = scheme_for(skin, Theme::Light).background;
            for i in 0..6 {
                let region = class_bg_for(skin, Theme::Light, i);
                assert!(contrast(region, page) < 2.5, "{skin:?} class {i} region {region:?} is too heavy");
                let point = class_fg_for(skin, Theme::Light, i);
                assert!(contrast(point, region) >= 1.8, "{skin:?} class {i} points vanish on their own region");
            }
            assert_eq!(prob_shade_for(skin, Theme::Light, 0.0), class_bg_for(skin, Theme::Light, 0));
            let band = prob_shade_for(skin, Theme::Light, 0.5);
            assert!(contrast(band, page) > 2.0, "the 50 % band should stand out on a light page: {band:?}");
        }
    }

    #[test]
    fn themes_round_trip_through_json() {
        for theme in Theme::ALL {
            let json = serde_json::to_string(&theme).unwrap();
            assert_eq!(serde_json::from_str::<Theme>(&json).unwrap(), theme);
        }
        assert_eq!(serde_json::to_string(&Theme::HighContrast).unwrap(), "\"high-contrast\"");
    }
}
