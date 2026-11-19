//! Plots at full resolution for a front-end that paints pixels.
//!
//! The screens draw plots with Braille dots and half-block characters, which
//! is the best a terminal can do. While drawing, the plotting helpers also
//! record what they drew as shapes in cell coordinates — line segments and
//! dots, and decision regions sampled several times per cell — so the window
//! app can paint smooth anti-aliased lines and shading in the same place
//! instead of the characters. Recording is off unless a front-end turns it on,
//! so the terminal pays nothing for it.
//!
//! Cell coordinates: x to the right and y downwards, in cells, so the cell
//! at column `c`, row `r` covers `c..c + 1` by `r..r + 1`.

use super::theme::Rgb;
use ratatui::layout::Rect;
use ratatui::style::Color;
use std::cell::{Cell, RefCell};

/// Field samples per cell, across and down (cells are about twice as tall
/// as they are wide).
pub const FIELD_SAMPLES: (usize, usize) = (3, 6);

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mark {
    Line { from: (f32, f32), to: (f32, f32), color: Color },
    Dot { at: (f32, f32), color: Color },
}

#[derive(Debug, Clone, PartialEq)]
pub enum Plot {
    /// Lines and dots drawn with Braille inside `rect`; the window app
    /// leaves out that rectangle's Braille characters and draws these.
    Lines { rect: Rect, marks: Vec<Mark> },
    /// A shaded field drawn with half blocks over `rect`, sampled
    /// `FIELD_SAMPLES` times per cell, row by row from the top left.
    Field { rect: Rect, cols: usize, rows: usize, samples: Vec<Rgb> },
}

impl Plot {
    pub fn rect(&self) -> Rect {
        match self {
            Plot::Lines { rect, .. } | Plot::Field { rect, .. } => *rect,
        }
    }
}

thread_local! {
    static ENABLED: Cell<bool> = const { Cell::new(false) };
    static PLOTS: RefCell<Vec<Plot>> = const { RefCell::new(Vec::new()) };
    /// Shapes recorded by a canvas being painted, in its world coordinates.
    static PENDING: RefCell<Vec<WorldMark>> = const { RefCell::new(Vec::new()) };
}

#[derive(Debug, Clone, Copy)]
enum WorldMark {
    Line((f64, f64), (f64, f64), Color),
    Dot((f64, f64), Color),
}

/// Turn recording on or off for this thread (the window app turns it on).
pub fn set_enabled(on: bool) {
    ENABLED.with(|e| e.set(on));
    if !on {
        PLOTS.with(|p| p.borrow_mut().clear());
    }
}

pub fn enabled() -> bool {
    ENABLED.with(Cell::get)
}

/// Forget the previous frame's plots.
pub fn begin_frame() {
    PLOTS.with(|p| p.borrow_mut().clear());
    PENDING.with(|p| p.borrow_mut().clear());
}

/// The plots recorded since `begin_frame`.
pub fn take() -> Vec<Plot> {
    PLOTS.with(|p| std::mem::take(&mut *p.borrow_mut()))
}

fn push(plot: Plot) {
    PLOTS.with(|p| p.borrow_mut().push(plot));
}

/// Where Braille dots land: ratatui spreads a canvas's x-range over the
/// centres of its dot columns (two per cell) and its y-range, top down, over
/// the centres of its dot rows (four per cell).
pub fn map(rect: Rect, xr: (f64, f64), yr: (f64, f64), (x, y): (f64, f64)) -> (f32, f32) {
    let fx = if xr.1 > xr.0 { (x - xr.0) / (xr.1 - xr.0) } else { 0.5 };
    let fy = if yr.1 > yr.0 { (yr.1 - y) / (yr.1 - yr.0) } else { 0.5 };
    let cx = rect.x as f64 + 0.25 + fx * (rect.width as f64 - 0.5);
    let cy = rect.y as f64 + 0.125 + fy * (rect.height as f64 - 0.25);
    (cx as f32, cy as f32)
}

/// Record a line on the canvas being painted (world coordinates).
pub fn world_line(from: (f64, f64), to: (f64, f64), color: Color) {
    if enabled() && [from.0, from.1, to.0, to.1].iter().all(|v| v.is_finite()) {
        PENDING.with(|p| p.borrow_mut().push(WorldMark::Line(from, to, color)));
    }
}

/// Record a dot on the canvas being painted (world coordinates).
pub fn world_dot(at: (f64, f64), color: Color) {
    if enabled() && at.0.is_finite() && at.1.is_finite() {
        PENDING.with(|p| p.borrow_mut().push(WorldMark::Dot(at, color)));
    }
}

/// Start recording a canvas's shapes.
pub fn canvas_begin() {
    PENDING.with(|p| p.borrow_mut().clear());
}

/// Finish a canvas painted over `rect` with the given world ranges.
pub fn canvas_end(rect: Rect, xr: (f64, f64), yr: (f64, f64)) {
    let pending = PENDING.with(|p| std::mem::take(&mut *p.borrow_mut()));
    if !enabled() || rect.width == 0 || rect.height == 0 {
        return;
    }
    let marks = pending
        .into_iter()
        .map(|m| match m {
            WorldMark::Line(a, b, color) => Mark::Line { from: map(rect, xr, yr, a), to: map(rect, xr, yr, b), color },
            WorldMark::Dot(at, color) => Mark::Dot { at: map(rect, xr, yr, at), color },
        })
        .collect();
    push(Plot::Lines { rect, marks });
}

/// How a chart series is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Series {
    Line,
    Scatter,
}

/// One series of a chart: how it's drawn, its colour and its points.
pub type ChartSeries<'a> = (Series, Color, &'a [(f64, f64)]);

/// Record a chart's series over its plotting area `rect`. Anything beyond
/// the axes is clipped to `rect` when painted, as the Braille version is.
pub fn chart(rect: Rect, xr: (f64, f64), yr: (f64, f64), series: &[ChartSeries]) {
    if !enabled() || rect.width == 0 || rect.height == 0 {
        return;
    }
    let mut marks = Vec::new();
    for (kind, color, data) in series {
        let mut prev: Option<(f32, f32)> = None;
        for &(x, y) in data.iter() {
            if !x.is_finite() || !y.is_finite() {
                prev = None;
                continue;
            }
            let p = map(rect, xr, yr, (x, y));
            match (kind, prev) {
                (Series::Scatter, _) => {
                    if (xr.0..=xr.1).contains(&x) && (yr.0..=yr.1).contains(&y) {
                        marks.push(Mark::Dot { at: p, color: *color });
                    }
                }
                (Series::Line, Some(q)) => marks.push(Mark::Line { from: q, to: p, color: *color }),
                (Series::Line, None) if data.len() == 1 => marks.push(Mark::Dot { at: p, color: *color }),
                (Series::Line, None) => {}
            }
            prev = Some(p);
        }
    }
    push(Plot::Lines { rect, marks });
}

/// Record a shaded field over `rect`, sampling `field` at world coordinates.
pub fn field(rect: Rect, xr: (f64, f64), yr: (f64, f64), field: &dyn Fn(f64, f64) -> Rgb) {
    if !enabled() || rect.width == 0 || rect.height == 0 {
        return;
    }
    let (sx, sy) = FIELD_SAMPLES;
    let (cols, rows) = (rect.width as usize * sx, rect.height as usize * sy);
    let mut samples = Vec::with_capacity(cols * rows);
    for r in 0..rows {
        let y = yr.1 - (r as f64 + 0.5) / rows as f64 * (yr.1 - yr.0);
        for c in 0..cols {
            let x = xr.0 + (c as f64 + 0.5) / cols as f64 * (xr.1 - xr.0);
            samples.push(field(x, y));
        }
    }
    push(Plot::Field { rect, cols, rows, samples });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_is_recorded_unless_enabled() {
        set_enabled(false);
        begin_frame();
        canvas_begin();
        world_line((0.0, 0.0), (1.0, 1.0), Color::Red);
        canvas_end(Rect::new(0, 0, 10, 5), (0.0, 1.0), (0.0, 1.0));
        field(Rect::new(0, 0, 4, 2), (0.0, 1.0), (0.0, 1.0), &|_, _| (1, 2, 3));
        assert!(take().is_empty());
    }

    #[test]
    fn canvas_shapes_land_on_their_braille_dots() {
        set_enabled(true);
        begin_frame();
        let rect = Rect::new(2, 1, 10, 5);
        canvas_begin();
        world_line((0.0, 0.0), (1.0, 1.0), Color::Red);
        world_dot((0.5, f64::NAN), Color::Red); // dropped
        world_dot((1.0, 0.0), Color::Blue);
        canvas_end(rect, (0.0, 1.0), (0.0, 1.0));
        let plots = take();
        let Plot::Lines { rect: r, marks } = &plots[0] else { panic!("{plots:?}") };
        assert_eq!(*r, rect);
        // bottom-left and top-right dot centres
        assert_eq!(marks[0], Mark::Line { from: (2.25, 5.875), to: (11.75, 1.125), color: Color::Red });
        assert_eq!(marks[1], Mark::Dot { at: (11.75, 5.875), color: Color::Blue });
        assert_eq!(marks.len(), 2);
        assert!(take().is_empty(), "taking empties the list");
        set_enabled(false);
    }

    #[test]
    fn charts_break_at_gaps_and_fields_are_sampled_top_down() {
        set_enabled(true);
        begin_frame();
        let data = [(0.0, 0.0), (1.0, 1.0), (2.0, f64::NAN), (3.0, 1.0), (4.0, 99.0)];
        let points = [(1.0, 0.5), (9.0, 0.5)];
        chart(
            Rect::new(0, 0, 8, 4),
            (0.0, 4.0),
            (0.0, 1.0),
            &[(Series::Line, Color::Cyan, &data), (Series::Scatter, Color::Red, &points)],
        );
        field(Rect::new(0, 0, 2, 1), (0.0, 1.0), (0.0, 1.0), &|x, y| ((x * 100.0) as u8, (y * 100.0) as u8, 0));
        let plots = take();
        let Plot::Lines { marks, .. } = &plots[0] else { panic!() };
        assert_eq!(marks.len(), 3, "0→1 and 3→4, nothing across the gap, and one point in range");
        let Mark::Line { to, .. } = marks[1] else { panic!() };
        assert!(to.1 < 0.0, "off the top, to be clipped when painted");
        assert!(matches!(marks[2], Mark::Dot { color: Color::Red, .. }));
        let Plot::Field { cols, rows, samples, .. } = &plots[1] else { panic!() };
        assert_eq!((*cols, *rows), (6, 6));
        assert!(samples[0].1 > samples[samples.len() - 1].1, "the first row is the top");
        assert!(samples[0].0 < samples[5].0, "left to right");
        set_enabled(false);
    }

    /// Distance from a point to a mark, in cells.
    fn distance(p: (f32, f32), mark: &Mark) -> f32 {
        let (a, b) = match *mark {
            Mark::Line { from, to, .. } => (from, to),
            Mark::Dot { at, .. } => (at, at),
        };
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let len2 = dx * dx + dy * dy;
        let t = if len2 > 0.0 { (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
        ((p.0 - a.0 - t * dx).powi(2) + (p.1 - a.1 - t * dy).powi(2)).sqrt()
    }

    /// Every Braille cell inside a recorded plot has a recorded mark running
    /// through it, so nothing a lab draws goes missing in the window app.
    #[test]
    fn every_braille_dot_of_every_lab_is_recorded() {
        use crate::ui::testkit::{app, drive};
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        // labs after a few steps, so the curves and trails have something in them
        let mut screens: Vec<(String, &str)> =
            crate::labs::LABS.iter().map(|l| (format!("lab:{}", l.id), "space,tick*30,s,s,s")).collect();
        screens.push(("lab:optimizers".into(), "space,tick*60"));
        set_enabled(true);
        let mut checked = 0;
        for (target, keys) in &screens {
            let mut app = app("vector-labs");
            drive(&mut app, target, keys);
            let mut terminal = Terminal::new(TestBackend::new(120, 36)).unwrap();
            terminal.draw(|f| app.draw(f)).unwrap();
            let plots = take();
            let buf = terminal.backend().buffer();
            for plot in &plots {
                let Plot::Lines { rect, marks } = plot else { continue };
                for y in rect.y..rect.bottom() {
                    for x in rect.x..rect.right() {
                        let c = buf[(x, y)].symbol().chars().next().unwrap_or(' ');
                        if ('\u{2801}'..='\u{28ff}').contains(&c) {
                            let centre = (x as f32 + 0.5, y as f32 + 0.5);
                            // the cell shows the colour of the last shape drawn in it
                            let fg = buf[(x, y)].fg;
                            let colour = |m: &&Mark| match m {
                                Mark::Line { color, .. } | Mark::Dot { color, .. } => *color == fg,
                            };
                            let near = marks.iter().filter(colour).map(|m| distance(centre, m)).fold(f32::INFINITY, f32::min);
                            assert!(
                                near <= 1.0,
                                "{target}: Braille at ({x}, {y}) in {fg:?} has no recorded mark of that colour nearby ({near:.2} cells)"
                            );
                            checked += 1;
                        }
                    }
                }
            }
            // and every Braille cell on screen belongs to some recorded plot
            for y in 0..36 {
                for x in 0..120 {
                    let c = buf[(x, y)].symbol().chars().next().unwrap_or(' ');
                    if ('\u{2801}'..='\u{28ff}').contains(&c) {
                        let inside = plots.iter().any(|p| matches!(p, Plot::Lines { .. }) && p.rect().contains((x, y).into()));
                        assert!(inside, "{target}: Braille at ({x}, {y}) is outside every recorded plot");
                    }
                }
            }
            let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
        }
        set_enabled(false);
        assert!(checked > 500, "only {checked} Braille cells checked");
    }

    /// Recording changes nothing a terminal sees.
    #[test]
    fn recording_leaves_the_text_screen_alone() {
        use crate::ui::testkit::{app, drive, screen};
        for target in ["lab:logreg", "lab:knn", "lab:descent", "lab:linreg"] {
            let mut plain = app("vector-plain");
            drive(&mut plain, target, "space,tick*10");
            let before = screen(&mut plain, 120, 36);
            set_enabled(true);
            let mut recorded = app("vector-recorded");
            drive(&mut recorded, target, "space,tick*10");
            let after = screen(&mut recorded, 120, 36);
            set_enabled(false);
            assert_eq!(before, after, "{target}");
            for a in [plain, recorded] {
                let _ = std::fs::remove_dir_all(a.store.path.parent().unwrap());
            }
        }
    }
}
