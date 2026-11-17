//! The charcoal-and-jade colour scheme of the windowed front-end.
//!
//! The screens are written against the 16 named terminal colours. A terminal
//! decides what those look like; here we decide, mapping each one onto a
//! scheme built from charcoal `#0d0d0d` and jade `#00a86b`.

use ratatui::style::Color;

pub type Rgb = (u8, u8, u8);

/// Window background.
pub const CHARCOAL: Rgb = (0x0d, 0x0d, 0x0d);
/// The accent: focus borders, selection bars, "correct" marks, primary curves.
pub const JADE: Rgb = (0x00, 0xa8, 0x6b);

/// Default text colour (a soft off-white with a hint of green).
pub const TEXT: Rgb = (0xd0, 0xd8, 0xd3);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layer {
    Foreground,
    Background,
}

/// Resolve a ratatui colour to the RGB value drawn in the window.
pub fn resolve(color: Color, layer: Layer) -> Rgb {
    match color {
        Color::Reset => match layer {
            Layer::Foreground => TEXT,
            Layer::Background => CHARCOAL,
        },
        Color::Rgb(r, g, b) => (r, g, b),
        Color::Indexed(i) => indexed(i),
        Color::Black => CHARCOAL,
        // greys: body text, dim text and borders, emphasis
        Color::Gray => (0xb8, 0xc1, 0xbc),
        Color::DarkGray => (0x62, 0x6e, 0x67),
        Color::White => (0xf1, 0xf5, 0xf2),
        // the jade family: accent, success, code and primary data series
        Color::Cyan | Color::Green => JADE,
        Color::LightGreen => (0x35, 0xe0, 0xa1),
        Color::LightCyan => (0x8f, 0xe8, 0xc8),
        Color::LightYellow => (0x3d, 0xe8, 0xa6), // headings
        Color::Blue => (0x3f, 0xb5, 0xa8),
        Color::LightBlue => (0x5f, 0xc8, 0xd8),
        // supporting accents, used sparingly: warnings and second data series
        Color::Yellow => (0xe6, 0xb4, 0x50),
        Color::Red => (0xe0, 0x5a, 0x5a),
        Color::LightRed => (0xf0, 0x7a, 0x6e),
        Color::Magenta => (0x9d, 0x8c, 0xd6),
        Color::LightMagenta => (0xb4, 0xa0, 0xe6),
    }
}

/// The 256-colour palette. Index 13 is how the screens mark links to labs
/// (bright magenta in a terminal); here it gets its own mint tone.
fn indexed(i: u8) -> Rgb {
    const BASE: [Color; 16] = [
        Color::Black,
        Color::Red,
        Color::Green,
        Color::Yellow,
        Color::Blue,
        Color::Magenta,
        Color::Cyan,
        Color::Gray,
        Color::DarkGray,
        Color::LightRed,
        Color::LightGreen,
        Color::LightYellow,
        Color::LightBlue,
        Color::LightMagenta,
        Color::LightCyan,
        Color::White,
    ];
    match i {
        13 => (0x66, 0xd9, 0xc2),
        0..=15 => resolve(BASE[i as usize], Layer::Foreground),
        16..=231 => {
            let i = i - 16;
            let level = |v: u8| if v == 0 { 0 } else { 55 + 40 * v };
            (level(i / 36), level((i / 6) % 6), level(i % 6))
        }
        232..=255 => {
            let v = 8 + 10 * (i - 232);
            (v, v, v)
        }
    }
}

/// Linear blend of two colours: `t = 0` gives `a`, `t = 255` gives `b`.
pub fn mix(a: Rgb, b: Rgb, t: u8) -> Rgb {
    let ch = |x: u8, y: u8| ((x as u32 * (255 - t as u32) + y as u32 * t as u32 + 127) / 255) as u8;
    (ch(a.0, b.0), ch(a.1, b.1), ch(a.2, b.2))
}

pub fn pack(c: Rgb) -> u32 {
    ((c.0 as u32) << 16) | ((c.1 as u32) << 8) | c.2 as u32
}

pub fn unpack(p: u32) -> Rgb {
    ((p >> 16) as u8, (p >> 8) as u8, p as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scheme_is_charcoal_and_jade() {
        assert_eq!(CHARCOAL, (13, 13, 13));
        assert_eq!(JADE, (0, 168, 107));
        assert_eq!(resolve(Color::Reset, Layer::Background), CHARCOAL);
        assert_eq!(resolve(Color::Black, Layer::Background), CHARCOAL);
        // the accent colour used by every focus border and selection bar
        assert_eq!(resolve(crate::ui::theme::ACCENT, Layer::Foreground), JADE);
        assert_eq!(resolve(crate::ui::theme::GOOD, Layer::Foreground), JADE);
    }

    #[test]
    fn every_named_colour_is_readable_on_charcoal() {
        let named = [
            Color::Red,
            Color::Green,
            Color::Yellow,
            Color::Blue,
            Color::Magenta,
            Color::Cyan,
            Color::Gray,
            Color::DarkGray,
            Color::LightRed,
            Color::LightGreen,
            Color::LightYellow,
            Color::LightBlue,
            Color::LightMagenta,
            Color::LightCyan,
            Color::White,
            Color::Reset,
        ];
        for c in named {
            let (r, g, b) = resolve(c, Layer::Foreground);
            let luminance = 0.2126 * r as f64 + 0.7152 * g as f64 + 0.0722 * b as f64;
            assert!(luminance > 85.0, "{c:?} is too dark on charcoal: {luminance}");
        }
    }

    #[test]
    fn jade_family_colours_are_green_dominant() {
        for c in [Color::Cyan, Color::Green, Color::LightGreen, Color::LightCyan, Color::LightYellow] {
            let (r, g, b) = resolve(c, Layer::Foreground);
            assert!(g > r && g > b, "{c:?}");
        }
    }

    #[test]
    fn indexed_and_rgb_colours() {
        assert_eq!(resolve(Color::Rgb(1, 2, 3), Layer::Foreground), (1, 2, 3));
        assert_eq!(resolve(Color::Indexed(16), Layer::Background), (0, 0, 0));
        assert_eq!(resolve(Color::Indexed(231), Layer::Foreground), (255, 255, 255));
        assert_eq!(resolve(Color::Indexed(232), Layer::Foreground), (8, 8, 8));
        assert_eq!(resolve(Color::Indexed(2), Layer::Foreground), JADE);
        assert_ne!(resolve(Color::Indexed(13), Layer::Foreground), resolve(Color::LightMagenta, Layer::Foreground));
    }

    #[test]
    fn mixing_and_packing() {
        assert_eq!(mix((0, 0, 0), (255, 255, 255), 0), (0, 0, 0));
        assert_eq!(mix((0, 0, 0), (255, 255, 255), 255), (255, 255, 255));
        assert_eq!(mix((10, 20, 30), (30, 40, 50), 128), (20, 30, 40));
        assert_eq!(pack(JADE), 0x00a86b);
        assert_eq!(unpack(0x0d0d0d), CHARCOAL);
    }
}
