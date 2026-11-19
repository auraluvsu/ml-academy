//! Paints a ratatui cell buffer into a pixel frame.
//!
//! Text comes from an embedded monospace font. Box-drawing characters, block
//! elements and Braille patterns are drawn geometrically instead, the way
//! terminal emulators do it, so borders join up exactly, decision-region
//! shading has no seams and Braille plots form continuous curves.

use super::palette::{self, Layer, Rgb};
use crate::ui::vector::{Mark, Plot};
use fontdue::{Font, FontSettings};
use ratatui::buffer::Buffer;
use ratatui::style::Modifier;
use std::collections::HashMap;

const REGULAR: &[u8] = include_bytes!("../../assets/fonts/AdwaitaMono-Regular.ttf");
const BOLD: &[u8] = include_bytes!("../../assets/fonts/AdwaitaMono-Bold.ttf");

/// A frame of `0x00RRGGBB` pixels, row by row.
pub struct Frame<'a> {
    pub pixels: &'a mut [u32],
    pub width: usize,
    pub height: usize,
}

impl Frame<'_> {
    /// Fill a rectangle, clipped to the frame.
    pub fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: Rgb) {
        let x0 = x.max(0) as usize;
        let y0 = y.max(0) as usize;
        let x1 = ((x + w).max(0) as usize).min(self.width);
        let y1 = ((y + h).max(0) as usize).min(self.height);
        if x0 >= x1 {
            return;
        }
        let packed = palette::pack(color);
        for row in y0..y1 {
            self.pixels[row * self.width + x0..row * self.width + x1].fill(packed);
        }
    }

    /// Blend `color` over one pixel with the given coverage (0–255).
    pub fn blend(&mut self, x: i32, y: i32, color: Rgb, alpha: u8) {
        if alpha == 0 || x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height {
            return;
        }
        let i = y as usize * self.width + x as usize;
        let under = palette::unpack(self.pixels[i]);
        self.pixels[i] = palette::pack(palette::mix(under, color, alpha));
    }
}

struct Raster {
    width: usize,
    height: usize,
    /// Offset of the bitmap's top-left corner from the cell's top-left corner.
    left: i32,
    top: i32,
    alpha: Vec<u8>,
}

/// The embedded font at one pixel size, with a cache of rasterised glyphs.
pub struct Fonts {
    regular: Font,
    bold: Font,
    px: f32,
    pub cell_w: usize,
    pub cell_h: usize,
    baseline: i32,
    cache: HashMap<(char, bool), Raster>,
}

impl Fonts {
    pub fn new(px: f32) -> Fonts {
        let load = |bytes: &'static [u8]| {
            Font::from_bytes(bytes, FontSettings::default()).expect("the embedded font is a valid TrueType file")
        };
        let mut fonts =
            Fonts { regular: load(REGULAR), bold: load(BOLD), px: 0.0, cell_w: 1, cell_h: 1, baseline: 0, cache: HashMap::new() };
        fonts.set_px(px);
        fonts
    }

    pub fn px(&self) -> f32 {
        self.px
    }

    /// Change the font size (zooming, or a change of display scale).
    pub fn set_px(&mut self, px: f32) {
        let px = px.clamp(6.0, 96.0);
        if (px - self.px).abs() < 0.01 {
            return;
        }
        self.px = px;
        self.cache.clear();
        let advance = self.regular.metrics('M', px).advance_width;
        self.cell_w = (advance.round() as usize).max(1);
        match self.regular.horizontal_line_metrics(px) {
            Some(lm) => {
                self.cell_h = (lm.new_line_size.ceil() as usize).max(1);
                let extra = self.cell_h as f32 - (lm.ascent - lm.descent);
                self.baseline = (extra / 2.0 + lm.ascent).round() as i32;
            }
            None => {
                self.cell_h = ((px * 1.25).ceil() as usize).max(1);
                self.baseline = (px * 0.95).round() as i32;
            }
        }
    }

    /// Can this character be drawn, either geometrically or from the font?
    pub fn covers(&self, ch: char) -> bool {
        is_geometric(ch) || self.regular.lookup_glyph_index(ch) != 0
    }

    fn raster(&mut self, ch: char, bold: bool) -> &Raster {
        let (px, cell_w, baseline) = (self.px, self.cell_w as f32, self.baseline);
        let font = if bold && self.bold.lookup_glyph_index(ch) != 0 { &self.bold } else { &self.regular };
        self.cache.entry((ch, bold)).or_insert_with(|| {
            let (m, alpha) = font.rasterize(ch, px);
            Raster {
                width: m.width,
                height: m.height,
                left: m.xmin + ((cell_w - m.advance_width) / 2.0).round() as i32,
                top: baseline - m.ymin - m.height as i32,
                alpha,
            }
        })
    }
}

/// Size in pixels of a grid of `cols` × `rows` cells plus padding.
pub fn pixel_size(fonts: &Fonts, cols: u16, rows: u16, pad: usize) -> (usize, usize) {
    (cols as usize * fonts.cell_w + 2 * pad, rows as usize * fonts.cell_h + 2 * pad)
}

/// How many whole cells fit in a window of the given pixel size.
pub fn grid_size(fonts: &Fonts, width: usize, height: usize, pad: usize) -> (u16, u16) {
    let cols = width.saturating_sub(2 * pad) / fonts.cell_w;
    let rows = height.saturating_sub(2 * pad) / fonts.cell_h;
    (cols.clamp(1, 1000) as u16, rows.clamp(1, 1000) as u16)
}

/// Paint the whole buffer with the grid's top-left corner at `offset`.
/// `plots` are the screen's plots at full resolution (see `ui::vector`):
/// they replace the Braille and half-block characters drawn for them.
pub fn paint(buf: &Buffer, fonts: &mut Fonts, frame: &mut Frame, offset: (usize, usize), plots: &[Plot]) {
    let page = palette::background();
    frame.pixels.fill(palette::pack(page));
    let (cw, ch) = (fonts.cell_w as i32, fonts.cell_h as i32);
    let area = buf.area;
    let origin = |x: u16, y: u16| (offset.0 as i32 + x as i32 * cw, offset.1 as i32 + y as i32 * ch);
    let colours = |x: u16, y: u16| {
        let cell = &buf[(area.x + x, area.y + y)];
        let mut fg = palette::resolve(cell.fg, Layer::Foreground);
        let mut bg = palette::resolve(cell.bg, Layer::Background);
        if cell.modifier.contains(Modifier::REVERSED) {
            std::mem::swap(&mut fg, &mut bg);
        }
        if cell.modifier.contains(Modifier::DIM) {
            fg = palette::mix(fg, bg, 110);
        }
        (fg, bg)
    };

    // Which cells the plots take over: Braille under lines and dots, and
    // the half blocks (and their backgrounds) under shaded fields.
    let cells = area.width as usize * area.height as usize;
    let (mut under_lines, mut under_field) = (vec![false; cells], vec![false; cells]);
    for plot in plots {
        let r = plot.rect().intersection(area);
        let flags = if matches!(plot, Plot::Field { .. }) { &mut under_field } else { &mut under_lines };
        for y in r.y..r.bottom() {
            for x in r.x..r.right() {
                flags[(y - area.y) as usize * area.width as usize + (x - area.x) as usize] = true;
            }
        }
    }
    let at = |x: u16, y: u16| y as usize * area.width as usize + x as usize;

    // Pass 1: backgrounds, so a glyph that overhangs its cell is not erased
    // by its neighbour's background.
    for y in 0..area.height {
        for x in 0..area.width {
            let (_, bg) = colours(x, y);
            if bg != page && !under_field[at(x, y)] {
                let (px, py) = origin(x, y);
                frame.fill_rect(px, py, cw, ch, bg);
            }
        }
    }

    // The plots, under any text and markers drawn on them.
    let stroke = stroke_width(fonts.px);
    for plot in plots {
        let r = plot.rect().intersection(area);
        let (x0, y0) = origin(r.x - area.x, r.y - area.y);
        let clip = (x0, y0, r.width as i32 * cw, r.height as i32 * ch);
        // cell coordinates to pixels
        let px = |(x, y): (f32, f32)| {
            (offset.0 as f32 + (x - area.x as f32) * cw as f32, offset.1 as f32 + (y - area.y as f32) * ch as f32)
        };
        match plot {
            Plot::Field { rect, cols, rows, samples } => {
                let (fx, fy) = px((rect.x as f32, rect.y as f32));
                let (sx, sy) = (*cols as f32 / (rect.width as f32 * cw as f32), *rows as f32 / (rect.height as f32 * ch as f32));
                paint_field(frame, clip, (fx, fy), (sx, sy), (*cols, *rows), samples);
            }
            Plot::Lines { marks, .. } => {
                let half = (fonts.px / 16.0).max(0.7);
                let radius = (cw as f32 * 0.22).max(1.5);
                for mark in marks {
                    match *mark {
                        Mark::Line { from, to, color } => {
                            segment(frame, clip, px(from), px(to), half, palette::resolve(color, Layer::Foreground))
                        }
                        Mark::Dot { at, color } => {
                            let (cx, cy) = px(at);
                            let colour = palette::resolve(color, Layer::Foreground);
                            dot_clipped(frame, clip, cx, cy, radius, colour);
                        }
                    }
                }
            }
        }
    }

    // Pass 2: characters and underlines.
    for y in 0..area.height {
        for x in 0..area.width {
            let cell = &buf[(area.x + x, area.y + y)];
            let (fg, _) = colours(x, y);
            let (px, py) = origin(x, y);
            let replaced = |c: char| {
                (under_lines[at(x, y)] && ('\u{2800}'..='\u{28ff}').contains(&c)) || (under_field[at(x, y)] && c == '▀')
            };
            if let Some(c) = cell.symbol().chars().next().filter(|c| *c != ' ' && !replaced(*c)) {
                let bold = cell.modifier.contains(Modifier::BOLD);
                if !draw_geometric(frame, c, px, py, cw, ch, stroke, fg) {
                    draw_glyph(frame, fonts, c, bold, px, py, fg);
                }
            }
            if cell.modifier.contains(Modifier::UNDERLINED) {
                frame.fill_rect(px, py + fonts.baseline + stroke + 1, cw, stroke, fg);
            }
        }
    }
}

fn draw_glyph(frame: &mut Frame, fonts: &mut Fonts, c: char, bold: bool, px: i32, py: i32, fg: Rgb) {
    let c = if fonts.regular.lookup_glyph_index(c) != 0 { c } else { '\u{fffd}' };
    let (cw, ch) = (fonts.cell_w as i32, fonts.cell_h as i32);
    let r = fonts.raster(c, bold);
    if r.width == 0 && c == '\u{fffd}' {
        // No replacement glyph either: draw a small hollow box.
        let s = stroke_width(ch as f32 * 0.8);
        frame.fill_rect(px + cw / 4, py + ch / 3, cw / 2, s, fg);
        frame.fill_rect(px + cw / 4, py + 2 * ch / 3, cw / 2 + s, s, fg);
        frame.fill_rect(px + cw / 4, py + ch / 3, s, ch / 3, fg);
        frame.fill_rect(px + 3 * cw / 4, py + ch / 3, s, ch / 3, fg);
        return;
    }
    for row in 0..r.height {
        for col in 0..r.width {
            let a = r.alpha[row * r.width + col];
            frame.blend(px + r.left + col as i32, py + r.top + row as i32, fg, a);
        }
    }
}

/// Line thickness for box drawing at a given font size.
fn stroke_width(px: f32) -> i32 {
    ((px / 13.0).round() as i32).max(1)
}

fn is_geometric(c: char) -> bool {
    matches!(c as u32, 0x2500..=0x259f | 0x2800..=0x28ff) || c == '\u{2697}'
}

/// Arms of a box-drawing character as (left, right, up, down); 1 = light, 2 = heavy.
fn box_arms(c: char) -> Option<(u8, u8, u8, u8)> {
    Some(match c {
        '─' | '┄' | '┈' | '╌' => (1, 1, 0, 0),
        '━' | '┅' | '┉' | '╍' | '═' => (2, 2, 0, 0),
        '│' | '┆' | '┊' | '╎' => (0, 0, 1, 1),
        '┃' | '┇' | '┋' | '╏' | '║' => (0, 0, 2, 2),
        '┌' | '╭' => (0, 1, 0, 1),
        '┐' | '╮' => (1, 0, 0, 1),
        '└' | '╰' => (0, 1, 1, 0),
        '┘' | '╯' => (1, 0, 1, 0),
        '├' => (0, 1, 1, 1),
        '┤' => (1, 0, 1, 1),
        '┬' => (1, 1, 0, 1),
        '┴' => (1, 1, 1, 0),
        '┼' => (1, 1, 1, 1),
        '┏' | '╔' => (0, 2, 0, 2),
        '┓' | '╗' => (2, 0, 0, 2),
        '┗' | '╚' => (0, 2, 2, 0),
        '┛' | '╝' => (2, 0, 2, 0),
        '┣' | '╠' => (0, 2, 2, 2),
        '┫' | '╣' => (2, 0, 2, 2),
        '┳' | '╦' => (2, 2, 0, 2),
        '┻' | '╩' => (2, 2, 2, 0),
        '╋' | '╬' => (2, 2, 2, 2),
        '╴' => (1, 0, 0, 0),
        '╵' => (0, 0, 1, 0),
        '╶' => (0, 1, 0, 0),
        '╷' => (0, 0, 0, 1),
        _ => return None,
    })
}

/// Draw `c` geometrically if it is a box, block, Braille or flask character.
#[allow(clippy::too_many_arguments)]
fn draw_geometric(frame: &mut Frame, c: char, x: i32, y: i32, w: i32, h: i32, stroke: i32, fg: Rgb) -> bool {
    let code = c as u32;
    if let Some((left, right, up, down)) = box_arms(c) {
        let thick = |arm: u8| if arm == 2 { stroke * 2 + 1 } else { stroke };
        let (cx, cy) = (x + w / 2, y + h / 2);
        // Each arm runs from the cell edge to just past the centre so corners close.
        let widest_v = thick(up.max(down));
        let widest_h = thick(left.max(right));
        if left > 0 {
            let t = thick(left);
            frame.fill_rect(x, cy - t / 2, cx - x + (widest_v + 1) / 2, t, fg);
        }
        if right > 0 {
            let t = thick(right);
            frame.fill_rect(cx - widest_v / 2, cy - t / 2, x + w - cx + widest_v / 2, t, fg);
        }
        if up > 0 {
            let t = thick(up);
            frame.fill_rect(cx - t / 2, y, t, cy - y + (widest_h + 1) / 2, fg);
        }
        if down > 0 {
            let t = thick(down);
            frame.fill_rect(cx - t / 2, cy - widest_h / 2, t, y + h - cy + widest_h / 2, fg);
        }
        return true;
    }
    match code {
        0x2571..=0x2573 => {
            let half = stroke as f32 * 0.5 + 0.2;
            let (l, r, t, b) = (x as f32, (x + w) as f32, y as f32, (y + h) as f32);
            if code != 0x2572 {
                line(frame, (x, y, w, h), (l, b), (r, t), half, fg); // ╱
            }
            if code != 0x2571 {
                line(frame, (x, y, w, h), (l, t), (r, b), half, fg); // ╲
            }
            true
        }
        0x2580 => fill(frame, x, y, w, h / 2, fg), // ▀ upper half
        0x2581..=0x2588 => {
            let part = (h * (code - 0x2580) as i32 + 4) / 8; // ▁ … █ lower eighths
            fill(frame, x, y + h - part, w, part, fg)
        }
        0x2589..=0x258f => {
            let part = (w * (0x2590 - code) as i32 + 4) / 8; // ▉ … ▏ left eighths
            fill(frame, x, y, part.max(1), h, fg)
        }
        0x2590 => fill(frame, x + w / 2, y, w - w / 2, h, fg), // ▐ right half
        0x2591..=0x2593 => {
            let alpha = [64u8, 128, 191][(code - 0x2591) as usize]; // ░ ▒ ▓
            for py in y..y + h {
                for px in x..x + w {
                    frame.blend(px, py, fg, alpha);
                }
            }
            true
        }
        0x2594 => fill(frame, x, y, w, (h / 8).max(1), fg),
        0x2595 => fill(frame, x + w - (w / 8).max(1), y, (w / 8).max(1), h, fg),
        0x2596..=0x259f => {
            // quadrants: bit 0 upper-left, 1 upper-right, 2 lower-left, 3 lower-right
            let mask = [4u8, 8, 1, 13, 9, 7, 11, 2, 6, 14][(code - 0x2596) as usize];
            let (hw, hh) = (w / 2, h / 2);
            for (bit, qx, qy, qw, qh) in
                [(1, x, y, hw, hh), (2, x + hw, y, w - hw, hh), (4, x, y + hh, hw, h - hh), (8, x + hw, y + hh, w - hw, h - hh)]
            {
                if mask & bit != 0 {
                    frame.fill_rect(qx, qy, qw, qh, fg);
                }
            }
            true
        }
        0x2800..=0x28ff => {
            // Braille: a 2×4 grid of dots; bits 0-2 and 6 are the left column.
            let bits = code - 0x2800;
            let radius = (w as f32 / 4.0).min(h as f32 / 8.0) * 0.95;
            for (bit, col, row) in [(0, 0, 0), (1, 0, 1), (2, 0, 2), (6, 0, 3), (3, 1, 0), (4, 1, 1), (5, 1, 2), (7, 1, 3)] {
                if bits & (1 << bit) != 0 {
                    let cx = x as f32 + w as f32 * (0.25 + 0.5 * col as f32);
                    let cy = y as f32 + h as f32 * (0.125 + 0.25 * row as f32);
                    dot(frame, cx, cy, radius, fg);
                }
            }
            true
        }
        0x2697 => {
            // ⚗ a laboratory flask: neck, shoulders, base and some liquid
            let (fx, fy, fw, fh) = (x as f32, y as f32, w as f32, h as f32);
            let p = |u: f32, v: f32| (fx + u * fw, fy + v * fh);
            let half = stroke as f32 * 0.5 + 0.15;
            let clip = (x, y, w, h);
            line(frame, clip, p(0.30, 0.22), p(0.70, 0.22), half, fg);
            line(frame, clip, p(0.38, 0.22), p(0.38, 0.44), half, fg);
            line(frame, clip, p(0.62, 0.22), p(0.62, 0.44), half, fg);
            line(frame, clip, p(0.38, 0.44), p(0.10, 0.78), half, fg);
            line(frame, clip, p(0.62, 0.44), p(0.90, 0.78), half, fg);
            line(frame, clip, p(0.10, 0.78), p(0.90, 0.78), half, fg);
            line(frame, clip, p(0.22, 0.66), p(0.78, 0.66), half, fg);
            line(frame, clip, p(0.16, 0.72), p(0.84, 0.72), half, fg);
            true
        }
        _ => false,
    }
}

fn fill(frame: &mut Frame, x: i32, y: i32, w: i32, h: i32, fg: Rgb) -> bool {
    frame.fill_rect(x, y, w, h, fg);
    true
}

/// An anti-aliased line segment, clipped to a cell.
fn line(frame: &mut Frame, clip: (i32, i32, i32, i32), a: (f32, f32), b: (f32, f32), half_width: f32, fg: Rgb) {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len2 = (dx * dx + dy * dy).max(1e-6);
    for py in clip.1..clip.1 + clip.3 {
        for px in clip.0..clip.0 + clip.2 {
            let (cx, cy) = (px as f32 + 0.5, py as f32 + 0.5);
            let t = (((cx - a.0) * dx + (cy - a.1) * dy) / len2).clamp(0.0, 1.0);
            let (qx, qy) = (a.0 + t * dx, a.1 + t * dy);
            let d = ((cx - qx).powi(2) + (cy - qy).powi(2)).sqrt();
            let coverage = (half_width + 0.5 - d).clamp(0.0, 1.0);
            frame.blend(px, py, fg, (coverage * 255.0) as u8);
        }
    }
}

/// A field sampled on a `cols` × `rows` grid, painted with bilinear
/// interpolation between the samples. `origin` is the field's top-left
/// corner in pixels and `scale` the samples per pixel.
fn paint_field(
    frame: &mut Frame,
    clip: (i32, i32, i32, i32),
    origin: (f32, f32),
    scale: (f32, f32),
    (cols, rows): (usize, usize),
    samples: &[Rgb],
) {
    if cols == 0 || rows == 0 || samples.len() < cols * rows {
        return;
    }
    let sample = |c: usize, r: usize| samples[r.min(rows - 1) * cols + c.min(cols - 1)];
    let lerp = |a: Rgb, b: Rgb, t: f32| {
        let ch = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
        (ch(a.0, b.0), ch(a.1, b.1), ch(a.2, b.2))
    };
    let y_end = (clip.1 + clip.3).min(frame.height as i32);
    let x_end = (clip.0 + clip.2).min(frame.width as i32);
    for py in clip.1.max(0)..y_end {
        let v = ((py as f32 + 0.5 - origin.1) * scale.1 - 0.5).max(0.0);
        let (r0, tv) = (v.floor() as usize, v.fract());
        for px in clip.0.max(0)..x_end {
            let u = ((px as f32 + 0.5 - origin.0) * scale.0 - 0.5).max(0.0);
            let (c0, tu) = (u.floor() as usize, u.fract());
            let top = lerp(sample(c0, r0), sample(c0 + 1, r0), tu);
            let bottom = lerp(sample(c0, r0 + 1), sample(c0 + 1, r0 + 1), tu);
            frame.pixels[py as usize * frame.width + px as usize] = palette::pack(lerp(top, bottom, tv));
        }
    }
}

/// An anti-aliased line segment of any length, clipped to a rectangle. Only
/// the pixels near the segment are visited.
fn segment(frame: &mut Frame, clip: (i32, i32, i32, i32), a: (f32, f32), b: (f32, f32), half_width: f32, fg: Rgb) {
    let reach = half_width + 1.0;
    let x0 = (a.0.min(b.0) - reach).floor().max(clip.0 as f32) as i32;
    let x1 = (a.0.max(b.0) + reach).ceil().min((clip.0 + clip.2) as f32) as i32;
    let y0 = (a.1.min(b.1) - reach).floor().max(clip.1 as f32) as i32;
    let y1 = (a.1.max(b.1) + reach).ceil().min((clip.1 + clip.3) as f32) as i32;
    if x0 >= x1 || y0 >= y1 || ![a.0, a.1, b.0, b.1].iter().all(|v| v.is_finite()) {
        return;
    }
    line(frame, (x0, y0, x1 - x0, y1 - y0), a, b, half_width, fg);
}

/// A dot, clipped to a rectangle.
fn dot_clipped(frame: &mut Frame, clip: (i32, i32, i32, i32), cx: f32, cy: f32, radius: f32, fg: Rgb) {
    let inside = |v: f32, lo: i32, len: i32| v >= lo as f32 && v <= (lo + len) as f32;
    if inside(cx, clip.0, clip.2) && inside(cy, clip.1, clip.3) {
        dot(frame, cx, cy, radius, fg);
    }
}

/// An anti-aliased filled circle.
fn dot(frame: &mut Frame, cx: f32, cy: f32, radius: f32, fg: Rgb) {
    let r = radius.max(0.6);
    for py in (cy - r - 1.0).floor() as i32..=(cy + r + 1.0).ceil() as i32 {
        for px in (cx - r - 1.0).floor() as i32..=(cx + r + 1.0).ceil() as i32 {
            let d = ((px as f32 + 0.5 - cx).powi(2) + (py as f32 + 0.5 - cy).powi(2)).sqrt();
            let coverage = (r + 0.5 - d).clamp(0.0, 1.0);
            frame.blend(px, py, fg, (coverage * 255.0) as u8);
        }
    }
}

/// Render a buffer to a fresh pixel vector (used for the icon and screenshots).
pub fn render(buf: &Buffer, fonts: &mut Fonts, pad: usize, plots: &[Plot]) -> (Vec<u32>, usize, usize) {
    let (width, height) = pixel_size(fonts, buf.area.width, buf.area.height, pad);
    let mut pixels = vec![0u32; width * height];
    paint(buf, fonts, &mut Frame { pixels: &mut pixels, width, height }, (pad, pad), plots);
    (pixels, width, height)
}

/// The window icon: a jade "M" in a jade frame on charcoal, as RGBA bytes.
pub fn icon_rgba(size: usize) -> Vec<u8> {
    let mut pixels = vec![palette::pack(palette::CHARCOAL); size * size];
    let mut frame = Frame { pixels: &mut pixels, width: size, height: size };
    let s = size as i32;
    let border = (s / 16).max(1);
    frame.fill_rect(0, 0, s, border, palette::JADE);
    frame.fill_rect(0, s - border, s, border, palette::JADE);
    frame.fill_rect(0, 0, border, s, palette::JADE);
    frame.fill_rect(s - border, 0, border, s, palette::JADE);
    let font = Font::from_bytes(BOLD, FontSettings::default()).expect("embedded font");
    let (m, alpha) = font.rasterize('M', size as f32 * 0.82);
    let (left, top) = ((s - m.width as i32) / 2, (s - m.height as i32) / 2);
    for row in 0..m.height {
        for col in 0..m.width {
            frame.blend(left + col as i32, top + row as i32, palette::JADE, alpha[row * m.width + col]);
        }
    }
    pixels.iter().flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8, 255]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::layout::Rect;
    use ratatui::style::{Color, Style};

    const JADE: u32 = 0x00a86b;
    const CHARCOAL: u32 = 0x0d0d0d;

    fn buffer(w: u16, h: u16) -> Buffer {
        Buffer::empty(Rect::new(0, 0, w, h))
    }

    fn cell_pixels(pixels: &[u32], width: usize, fonts: &Fonts, x: usize, y: usize) -> Vec<u32> {
        let mut out = Vec::new();
        for row in 0..fonts.cell_h {
            for col in 0..fonts.cell_w {
                out.push(pixels[(y * fonts.cell_h + row) * width + x * fonts.cell_w + col]);
            }
        }
        out
    }

    #[test]
    fn metrics_are_sensible_and_scale_with_size() {
        let mut fonts = Fonts::new(16.0);
        let (w16, h16) = (fonts.cell_w, fonts.cell_h);
        assert!((6..=12).contains(&w16), "cell width {w16}");
        assert!((16..=26).contains(&h16), "cell height {h16}");
        assert!(fonts.baseline > 0 && (fonts.baseline as usize) < h16);
        fonts.set_px(32.0);
        assert!(fonts.cell_w >= 2 * w16 - 2 && fonts.cell_h >= 2 * h16 - 3);
        assert_eq!(pixel_size(&fonts, 10, 4, 5), (10 * fonts.cell_w + 10, 4 * fonts.cell_h + 10));
        assert_eq!(grid_size(&fonts, 10 * fonts.cell_w + 10, 4 * fonts.cell_h + 10, 5), (10, 4));
        assert_eq!(grid_size(&fonts, 0, 0, 5), (1, 1));
    }

    #[test]
    fn an_empty_buffer_is_solid_charcoal() {
        let mut fonts = Fonts::new(16.0);
        let (pixels, w, h) = render(&buffer(12, 3), &mut fonts, 4, &[]);
        assert_eq!(pixels.len(), w * h);
        assert!(pixels.iter().all(|p| *p == CHARCOAL));
    }

    #[test]
    fn backgrounds_fill_whole_cells_and_text_uses_the_foreground() {
        let mut fonts = Fonts::new(18.0);
        let mut buf = buffer(4, 2);
        buf.set_string(1, 0, "M", Style::new().fg(Color::Black).bg(Color::Cyan));
        buf.set_string(2, 1, "x", Style::new().fg(Color::Cyan));
        let (pixels, w, _) = render(&buf, &mut fonts, 0, &[]);
        // selected cell: jade background with charcoal ink
        let sel = cell_pixels(&pixels, w, &fonts, 1, 0);
        assert!(sel.iter().filter(|p| **p == JADE).count() > sel.len() / 3);
        assert!(sel.contains(&CHARCOAL), "the letter is drawn in charcoal");
        // plain cell: charcoal background with jade ink
        let plain = cell_pixels(&pixels, w, &fonts, 2, 1);
        assert!(plain.contains(&JADE) || plain.iter().any(|p| (p >> 8) & 0xff > 120), "jade text");
        assert!(plain.iter().filter(|p| **p == CHARCOAL).count() > plain.len() / 2);
        // untouched cells stay empty
        assert!(cell_pixels(&pixels, w, &fonts, 0, 1).iter().all(|p| *p == CHARCOAL));
    }

    #[test]
    fn bold_text_is_heavier_and_underline_draws_a_rule() {
        let mut fonts = Fonts::new(20.0);
        let ink = |style: Style, fonts: &mut Fonts| {
            let mut buf = buffer(1, 1);
            buf.set_string(0, 0, "H", style.fg(Color::White));
            let (pixels, _, _) = render(&buf, fonts, 0, &[]);
            pixels.iter().map(|p| (p & 0xff) as u64).sum::<u64>()
        };
        let regular = ink(Style::new(), &mut fonts);
        let bold = ink(Style::new().add_modifier(Modifier::BOLD), &mut fonts);
        let underlined = ink(Style::new().add_modifier(Modifier::UNDERLINED), &mut fonts);
        assert!(bold > regular, "bold {bold} vs regular {regular}");
        assert!(underlined > regular);
    }

    #[test]
    fn half_blocks_split_the_cell_exactly_for_region_plots() {
        let mut fonts = Fonts::new(16.0);
        let mut buf = buffer(1, 1);
        buf.set_string(0, 0, "▀", Style::new().fg(Color::Rgb(200, 10, 10)).bg(Color::Rgb(10, 10, 200)));
        let (pixels, w, h) = render(&buf, &mut fonts, 0, &[]);
        let half = fonts.cell_h / 2;
        for y in 0..h {
            for x in 0..w {
                let expected = if y < half { 0xc80a0a } else { 0x0a0ac8 };
                assert_eq!(pixels[y * w + x], expected, "pixel ({x}, {y})");
            }
        }
        // a full block covers everything
        let mut buf = buffer(1, 1);
        buf.set_string(0, 0, "█", Style::new().fg(Color::Cyan));
        let (pixels, _, _) = render(&buf, &mut fonts, 0, &[]);
        assert!(pixels.iter().all(|p| *p == JADE));
    }

    #[test]
    fn box_drawing_lines_join_across_cells() {
        let mut fonts = Fonts::new(16.0);
        let mut buf = buffer(3, 3);
        for (y, row) in ["┌─┐", "│ │", "└─┘"].iter().enumerate() {
            buf.set_string(0, y as u16, *row, Style::new().fg(Color::Cyan));
        }
        let (pixels, w, _) = render(&buf, &mut fonts, 0, &[]);
        let at = |x: usize, y: usize| pixels[y * w + x];
        let (cw, ch) = (fonts.cell_w, fonts.cell_h);
        // the top edge is unbroken from the first corner's centre to the last
        let top = ch / 2;
        assert!((cw / 2..2 * cw + cw / 2).all(|x| at(x, top) == JADE), "top edge has a gap");
        // the left edge is unbroken between the two corners
        let left = cw / 2;
        assert!((ch / 2..2 * ch + ch / 2).all(|y| at(left, y) == JADE), "left edge has a gap");
        // and nothing leaks into the centre cell
        assert!(cell_pixels(&pixels, w, &fonts, 1, 1).iter().all(|p| *p == CHARCOAL));
        // corners do not overshoot outwards
        assert_eq!(at(0, top), CHARCOAL);
        assert_eq!(at(left, 0), CHARCOAL);
    }

    #[test]
    fn braille_dots_land_in_the_right_places() {
        let mut fonts = Fonts::new(24.0);
        let lit = |c: char, fonts: &mut Fonts| {
            let mut buf = buffer(1, 1);
            buf.set_string(0, 0, c.to_string(), Style::new().fg(Color::White));
            let (pixels, w, h) = render(&buf, fonts, 0, &[]);
            // brightness in each of the eight dot regions (2 columns × 4 rows)
            let mut regions = [0u64; 8];
            for y in 0..h {
                for x in 0..w {
                    regions[(y * 4 / h) * 2 + x * 2 / w] += (pixels[y * w + x] & 0xff) as u64;
                }
            }
            let peak = *regions.iter().max().unwrap();
            regions.map(|r| r * 2 > peak && r > 0)
        };
        assert_eq!(lit('\u{2801}', &mut fonts), [true, false, false, false, false, false, false, false]); // dot 1
        assert_eq!(lit('\u{2808}', &mut fonts), [false, true, false, false, false, false, false, false]); // dot 4
        assert_eq!(lit('\u{2840}', &mut fonts), [false, false, false, false, false, false, true, false]); // dot 7
        assert_eq!(lit('\u{28ff}', &mut fonts), [true; 8]);
        let empty = {
            let mut buf = buffer(1, 1);
            buf.set_string(0, 0, "\u{2800}", Style::new().fg(Color::White));
            render(&buf, &mut fonts, 0, &[]).0
        };
        assert!(empty.iter().all(|p| *p == CHARCOAL));
    }

    #[test]
    fn every_geometric_range_draws_something() {
        let mut fonts = Fonts::new(16.0);
        for c in ['─', '│', '┼', '╱', '╲', '▁', '▌', '▍', '▐', '░', '▚', '⚗', '┃', '╭', '╴'] {
            assert!(fonts.covers(c));
            let mut buf = buffer(1, 1);
            buf.set_string(0, 0, c.to_string(), Style::new().fg(Color::White));
            let (pixels, _, _) = render(&buf, &mut fonts, 0, &[]);
            assert!(pixels.iter().any(|p| *p != CHARCOAL), "{c} drew nothing");
        }
    }

    #[test]
    fn dim_and_reversed_modifiers() {
        let mut fonts = Fonts::new(16.0);
        let mut buf = buffer(1, 1);
        buf.set_string(0, 0, " ", Style::new().fg(Color::Cyan).add_modifier(Modifier::REVERSED));
        let (pixels, _, _) = render(&buf, &mut fonts, 0, &[]);
        assert!(pixels.iter().all(|p| *p == JADE), "reversed swaps foreground and background");
        let brightest = |style: Style, fonts: &mut Fonts| {
            let mut buf = buffer(1, 1);
            buf.set_string(0, 0, "█", style);
            render(&buf, fonts, 0, &[]).0[0] & 0xff
        };
        let normal = brightest(Style::new().fg(Color::White), &mut fonts);
        let dim = brightest(Style::new().fg(Color::White).add_modifier(Modifier::DIM), &mut fonts);
        assert!(dim < normal);
    }

    #[test]
    fn icon_is_square_rgba_in_the_scheme() {
        let rgba = icon_rgba(32);
        assert_eq!(rgba.len(), 32 * 32 * 4);
        assert_eq!(&rgba[0..4], &[0x00, 0xa8, 0x6b, 255], "jade frame");
        let mid = (16 * 32 + 3) * 4;
        assert_eq!(&rgba[mid..mid + 3], &[0x0d, 0x0d, 0x0d], "charcoal field");
        assert!(rgba.chunks(4).filter(|p| p[1] > 100).count() > 150, "a jade letter is drawn");
    }

    /// Every character any screen can show must be drawable.
    #[test]
    fn the_font_covers_every_character_the_app_uses() {
        let fonts = Fonts::new(16.0);
        let mut missing = std::collections::BTreeSet::new();
        let mut check = |text: &str| {
            for c in text.chars().filter(|c| !c.is_control() && !fonts.covers(*c)) {
                missing.insert(c);
            }
        };
        let course = crate::curriculum::Course::load().unwrap();
        for l in course.lessons() {
            check(&l.title);
            check(&l.body);
            for p in &l.problems {
                check(&p.question);
                check(&p.solution);
                p.options.iter().for_each(|o| check(o));
                p.hints.iter().for_each(|h| check(h));
                p.parts.iter().for_each(|part| check(&part.prompt));
            }
        }
        for t in crate::curriculum::glossary::load(&course).unwrap() {
            check(&t.term);
            check(&t.definition);
        }
        for lab in crate::labs::LABS {
            check(lab.title);
            check(lab.blurb);
            check(lab.guide);
            check(lab.keys);
            let mut instance = crate::labs::create(lab.id).unwrap();
            check(&crate::labs::testkit::render(instance.as_mut(), 130, 40));
            instance.missions().iter().for_each(|m| check(m.text));
        }
        check(&crate::ui::theme::CLASS_MARKERS.iter().chain(&crate::ui::theme::CLASS_MARKERS_HOLLOW).collect::<String>());
        let mut app = crate::ui::testkit::app("gui-coverage");
        check(&crate::ui::testkit::screen(&mut app, 120, 36));
        check("⏱"); // the exam clock, only shown with the time limit on
        // every screen kept as a snapshot (exams, settings, search, ...)
        let snapshots = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("snapshots");
        for entry in std::fs::read_dir(snapshots).unwrap() {
            check(&std::fs::read_to_string(entry.unwrap().path()).unwrap());
        }
        let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
        assert!(missing.is_empty(), "characters with no glyph: {missing:?}");
    }
}
