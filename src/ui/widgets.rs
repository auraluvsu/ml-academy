//! Reusable drawing helpers: the tweakable-parameter panel, decision-region
//! plots, line charts and Braille canvas helpers.

use super::theme;
use ratatui::Frame;
use ratatui::buffer::Buffer;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::symbols::Marker;
use ratatui::text::{Line, Span};
use ratatui::widgets::canvas::{Context, Line as CanvasLine};
use ratatui::widgets::{Axis, Block, Chart, Dataset, GraphType, Paragraph, Wrap};

// ---------------------------------------------------------------- parameters

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    Float {
        step: f64,
        decimals: usize,
    },
    Int,
    /// Moves along the ladder 1, 2, 5, 10, 20, 50, ... (good for learning rates).
    Log,
    Choice(&'static [&'static str]),
}

#[derive(Debug, Clone)]
pub struct Param {
    pub key: &'static str,
    pub label: String,
    pub value: f64,
    pub min: f64,
    pub max: f64,
    pub kind: Kind,
}

impl Param {
    pub fn float(key: &'static str, label: &str, value: f64, min: f64, max: f64, step: f64, decimals: usize) -> Self {
        Param { key, label: label.into(), value, min, max, kind: Kind::Float { step, decimals } }
    }

    pub fn int(key: &'static str, label: &str, value: usize, min: usize, max: usize) -> Self {
        Param { key, label: label.into(), value: value as f64, min: min as f64, max: max as f64, kind: Kind::Int }
    }

    pub fn log(key: &'static str, label: &str, value: f64, min: f64, max: f64) -> Self {
        Param { key, label: label.into(), value, min, max, kind: Kind::Log }
    }

    pub fn choice(key: &'static str, label: &str, value: usize, options: &'static [&'static str]) -> Self {
        Param {
            key,
            label: label.into(),
            value: value as f64,
            min: 0.0,
            max: options.len().saturating_sub(1) as f64,
            kind: Kind::Choice(options),
        }
    }

    /// Move the value one notch (`dir` = ±1). `big` multiplies float/int steps by 10.
    pub fn adjust(&mut self, dir: i32, big: bool) -> bool {
        let old = self.value;
        let mult = if big { 10.0 } else { 1.0 };
        self.value = match self.kind {
            Kind::Float { step, .. } => {
                let v = self.value + dir as f64 * step * mult;
                // snap to the step grid to avoid 0.30000000000000004
                (v / step).round() * step
            }
            Kind::Int => self.value + dir as f64 * mult,
            Kind::Log => ladder(self.value, dir),
            Kind::Choice(opts) => {
                let n = opts.len() as i32;
                ((self.value as i32 + dir).rem_euclid(n.max(1))) as f64
            }
        };
        self.value = self.value.clamp(self.min, self.max);
        (self.value - old).abs() > 1e-12
    }

    pub fn display(&self) -> String {
        match self.kind {
            Kind::Float { decimals, .. } => format!("{:.*}", decimals, self.value),
            Kind::Int => format!("{}", self.value as i64),
            Kind::Log => crate::engine::answer::fmt_num(self.value),
            Kind::Choice(opts) => opts.get(self.value as usize).copied().unwrap_or("?").to_string(),
        }
    }
}

/// Next value on the 1-2-5 ladder above (`dir > 0`) or below `v`.
fn ladder(v: f64, dir: i32) -> f64 {
    if v <= 0.0 {
        return v;
    }
    let mut exp = v.log10().floor() as i32;
    let steps = [1.0, 2.0, 5.0];
    let mut candidates = Vec::new();
    exp -= 1;
    for e in exp..exp + 3 {
        for s in steps {
            candidates.push(s * 10f64.powi(e));
        }
    }
    if dir > 0 {
        candidates.into_iter().find(|c| *c > v * (1.0 + 1e-9)).unwrap_or(v)
    } else {
        candidates.into_iter().rev().find(|c| *c < v * (1.0 - 1e-9)).unwrap_or(v)
    }
}

#[derive(Debug, Clone, Default)]
pub struct Params {
    pub items: Vec<Param>,
    pub selected: usize,
}

impl Params {
    pub fn new(items: Vec<Param>) -> Self {
        Params { items, selected: 0 }
    }

    pub fn get(&self, key: &str) -> f64 {
        self.items.iter().find(|p| p.key == key).map(|p| p.value).unwrap_or(0.0)
    }

    pub fn geti(&self, key: &str) -> usize {
        self.get(key).round().max(0.0) as usize
    }

    pub fn set(&mut self, key: &str, value: f64) {
        if let Some(p) = self.items.iter_mut().find(|p| p.key == key) {
            p.value = value.clamp(p.min, p.max);
        }
    }

    /// Set a parameter from a pointer position: snapped to its step (or a
    /// whole number) and kept in range. Returns whether it changed.
    pub fn set_snapped(&mut self, key: &str, value: f64) -> bool {
        let Some(p) = self.items.iter_mut().find(|p| p.key == key) else { return false };
        if !value.is_finite() {
            return false;
        }
        let snapped = match p.kind {
            Kind::Float { step, .. } => (value / step).round() * step,
            Kind::Int | Kind::Choice(_) => value.round(),
            Kind::Log => value,
        }
        .clamp(p.min, p.max);
        let changed = (snapped - p.value).abs() > 1e-12;
        p.value = snapped;
        changed
    }

    /// Handle ↑/↓ (select) and ←/→ (adjust). Returns the key of a changed parameter.
    pub fn handle_key(&mut self, key: KeyEvent) -> Option<&'static str> {
        if self.items.is_empty() {
            return None;
        }
        let big = key.modifiers.contains(KeyModifiers::SHIFT);
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                self.selected = (self.selected + self.items.len() - 1) % self.items.len();
                None
            }
            KeyCode::Down | KeyCode::Char('j') => {
                self.selected = (self.selected + 1) % self.items.len();
                None
            }
            KeyCode::Left | KeyCode::Char('h') | KeyCode::Char('H') => {
                let p = &mut self.items[self.selected];
                p.adjust(-1, big || key.code == KeyCode::Char('H')).then_some(p.key)
            }
            KeyCode::Right | KeyCode::Char('l') | KeyCode::Char('L') => {
                let p = &mut self.items[self.selected];
                p.adjust(1, big || key.code == KeyCode::Char('L')).then_some(p.key)
            }
            _ => None,
        }
    }

    pub fn height(&self) -> u16 {
        self.items.len() as u16 + 2
    }

    pub fn render(&self, f: &mut Frame, area: Rect) {
        let inner_w = area.width.saturating_sub(2) as usize;
        let lines: Vec<Line> = self
            .items
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let sel = i == self.selected;
                let value = p.display();
                let label_w = inner_w.saturating_sub(value.chars().count() + 7);
                let label: String = p.label.chars().take(label_w).collect();
                let pad = " ".repeat(label_w.saturating_sub(label.chars().count()));
                if sel {
                    Line::from(vec![
                        Span::styled(format!("▸ {label}{pad}"), Style::new().fg(theme::ACCENT).add_modifier(Modifier::BOLD)),
                        Span::styled(" ◂ ", theme::dim()),
                        Span::styled(value, Style::new().fg(Color::White).add_modifier(Modifier::BOLD)),
                        Span::styled(" ▸", theme::dim()),
                    ])
                } else {
                    Line::from(vec![
                        Span::styled(format!("  {label}{pad}   "), Style::new().fg(theme::TEXT)),
                        Span::styled(value, Style::new().fg(theme::TEXT)),
                    ])
                }
            })
            .collect();
        let block = Block::bordered().title(" Controls  ↑↓ select · ←→ change ").border_style(theme::dim());
        let inner = block.inner(area);
        f.render_widget(Paragraph::new(lines).block(block), area);
        // click a control to select it, and its ◂ ▸ to change it
        use super::hits::{self, Click};
        for (i, p) in self.items.iter().enumerate() {
            let y = inner.y + i as u16;
            if y >= inner.bottom() {
                break;
            }
            hits::add(Rect::new(inner.x, y, inner.width, 1), Click::Control { index: i, keys: Vec::new() });
            let label_w = inner_w.saturating_sub(p.display().chars().count() + 7) as u16;
            let value_w = p.display().chars().count() as u16;
            let left = inner.x + 2 + label_w;
            let right = left + 3 + value_w;
            for (x, w, code) in [(left, 3, KeyCode::Left), (right, 2, KeyCode::Right)] {
                let keys = vec![KeyEvent::from(code)];
                hits::add(Rect::new(x, y, w, 1).intersection(inner), Click::Control { index: i, keys });
            }
        }
    }
}

// ------------------------------------------------------------ lab side panel

/// Standard lab layout: visualisation on the left, a 42-column panel on the right.
pub fn lab_split(area: Rect) -> (Rect, Rect) {
    let side = 44.min(area.width / 2);
    let [main, panel] = Layout::horizontal([Constraint::Min(10), Constraint::Length(side)]).areas(area);
    (main, panel)
}

/// Draw the right-hand panel: controls, readouts, then missions.
pub fn side_panel(f: &mut Frame, area: Rect, params: &Params, info: Vec<Line<'static>>, missions: &[crate::labs::Mission]) {
    // Two lines per mission when there is room; one (truncated) line each on short terminals.
    let roomy = area.height >= params.height() + missions.len() as u16 * 2 + 2 + 9;
    let mission_h = if missions.is_empty() {
        0
    } else if roomy {
        missions.len() as u16 * 2 + 2
    } else {
        (missions.len() as u16 + 2).min(area.height / 3)
    };
    let [top, mid, bottom] =
        Layout::vertical([Constraint::Length(params.height()), Constraint::Min(3), Constraint::Length(mission_h)]).areas(area);
    params.render(f, top);
    f.render_widget(
        Paragraph::new(info).wrap(Wrap { trim: false }).block(Block::bordered().title(" Readout ").border_style(theme::dim())),
        mid,
    );
    if mission_h > 0 {
        let lines: Vec<Line> = missions
            .iter()
            .map(|m| {
                if m.done {
                    Line::from(vec![
                        Span::styled("✔ ", Style::new().fg(theme::GOOD).add_modifier(Modifier::BOLD)),
                        Span::styled(m.text, Style::new().fg(theme::GOOD)),
                    ])
                } else {
                    Line::from(vec![Span::styled("☐ ", theme::dim()), Span::styled(m.text, Style::new().fg(theme::TEXT))])
                }
            })
            .collect();
        f.render_widget(
            if roomy { Paragraph::new(lines).wrap(Wrap { trim: false }) } else { Paragraph::new(lines) }
                .block(Block::bordered().title(" Missions ").border_style(Style::new().fg(theme::HEADING))),
            bottom,
        );
    }
}

/// A `label  value` readout line.
pub fn kv(label: &str, value: impl Into<String>) -> Line<'static> {
    Line::from(vec![
        Span::styled(format!("{label:<16}"), theme::dim()),
        Span::styled(value.into(), Style::new().fg(Color::White)),
    ])
}

pub fn kv_colored(label: &str, value: impl Into<String>, color: Color) -> Line<'static> {
    Line::from(vec![
        Span::styled(format!("{label:<16}"), theme::dim()),
        Span::styled(value.into(), Style::new().fg(color).add_modifier(Modifier::BOLD)),
    ])
}

pub fn note(text: impl Into<String>) -> Line<'static> {
    Line::from(Span::styled(text.into(), Style::new().fg(theme::HEADING)))
}

// --------------------------------------------------------------- region plot

#[derive(Debug, Clone, Copy)]
pub struct Point {
    pub x: f64,
    pub y: f64,
    pub symbol: char,
    pub color: Color,
}

/// Paint a 2-D field (for example a classifier's decision regions) using
/// half-block characters for double vertical resolution, then overlay points.
pub fn region_plot(
    buf: &mut Buffer,
    area: Rect,
    xr: (f64, f64),
    yr: (f64, f64),
    field: &dyn Fn(f64, f64) -> (u8, u8, u8),
    points: &[Point],
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    super::vector::field(area, xr, yr, field);
    let (w, h) = (area.width as usize, area.height as usize);
    let x_at = |cx: usize| xr.0 + (cx as f64 + 0.5) / w as f64 * (xr.1 - xr.0);
    let y_at = |half: usize| yr.1 - (half as f64 + 0.5) / (2 * h) as f64 * (yr.1 - yr.0);
    for cy in 0..h {
        for cx in 0..w {
            let x = x_at(cx);
            let top = field(x, y_at(2 * cy));
            let bottom = field(x, y_at(2 * cy + 1));
            if let Some(cell) = buf.cell_mut((area.x + cx as u16, area.y + cy as u16)) {
                cell.set_char('▀');
                cell.set_fg(theme::rgb(top.0, top.1, top.2));
                cell.set_bg(theme::rgb(bottom.0, bottom.1, bottom.2));
            }
        }
    }
    for p in points {
        if !p.x.is_finite() || !p.y.is_finite() {
            continue;
        }
        let fx = (p.x - xr.0) / (xr.1 - xr.0);
        let fy = (yr.1 - p.y) / (yr.1 - yr.0);
        if !(0.0..1.0).contains(&fx) || !(0.0..1.0).contains(&fy) {
            continue;
        }
        let (cx, cy) = ((fx * w as f64) as usize, (fy * h as f64) as usize);
        let bg = field(x_at(cx), yr.1 - (cy as f64 + 0.5) / h as f64 * (yr.1 - yr.0));
        if let Some(cell) = buf.cell_mut((area.x + cx as u16, area.y + cy as u16)) {
            cell.set_char(p.symbol);
            cell.set_fg(p.color);
            cell.set_bg(theme::rgb(bg.0, bg.1, bg.2));
            cell.set_style(Style::new().fg(p.color).bg(theme::rgb(bg.0, bg.1, bg.2)).add_modifier(Modifier::BOLD));
        }
    }
}

/// Bounds that contain all the points, with a margin.
pub fn bounds_of(points: impl Iterator<Item = (f64, f64)>, margin: f64) -> ((f64, f64), (f64, f64)) {
    let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for (x, y) in points {
        if x.is_finite() && y.is_finite() {
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
    }
    if !x0.is_finite() || !y0.is_finite() {
        return ((-1.0, 1.0), (-1.0, 1.0));
    }
    let mx = ((x1 - x0) * margin).max(0.25);
    let my = ((y1 - y0) * margin).max(0.25);
    ((x0 - mx, x1 + mx), (y0 - my, y1 + my))
}

// -------------------------------------------------------------------- charts

pub struct Series<'a> {
    pub name: &'a str,
    pub color: Color,
    pub data: &'a [(f64, f64)],
}

/// A line chart with automatic axis ranges (used for loss/accuracy curves).
pub fn line_chart(f: &mut Frame, area: Rect, title: &str, series: &[Series], y_floor: Option<f64>, y_ceil: Option<f64>) {
    let finite = || series.iter().flat_map(|s| s.data.iter()).filter(|p| p.1.is_finite());
    let x_max = finite().map(|p| p.0).fold(1.0, f64::max);
    let mut y_min = finite().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let mut y_max = finite().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
    if !y_min.is_finite() || !y_max.is_finite() {
        (y_min, y_max) = (0.0, 1.0);
    }
    if let Some(floor) = y_floor {
        y_min = y_min.min(floor);
    }
    if let Some(ceil) = y_ceil {
        y_max = y_max.min(ceil).max(y_min);
    }
    if y_max - y_min < 1e-9 {
        y_max = y_min + 1.0;
    }
    let pad = (y_max - y_min) * 0.05;
    let (y0, y1) = (if y_floor.is_some() { y_min } else { y_min - pad }, y_max + pad);
    let datasets: Vec<Dataset> = series
        .iter()
        .map(|s| {
            Dataset::default()
                .name(s.name.to_string())
                .marker(Marker::Braille)
                .graph_type(GraphType::Line)
                .style(Style::new().fg(s.color))
                .data(s.data)
        })
        .collect();
    let fmt = |v: f64| {
        if v.abs() >= 1000.0 || (v != 0.0 && v.abs() < 0.01) { format!("{v:.1e}") } else { format!("{v:.2}") }
    };
    let chart = Chart::new(datasets)
        .block(Block::bordered().title(format!(" {title} ")).border_style(theme::dim()))
        .x_axis(Axis::default().style(theme::dim()).bounds([0.0, x_max]).labels(["0".to_string(), format!("{x_max:.0}")]))
        .y_axis(Axis::default().style(theme::dim()).bounds([y0, y1]).labels([fmt(y0), fmt((y0 + y1) / 2.0), fmt(y1)]));
    f.render_widget(chart, area);
    if super::vector::enabled()
        && let Some(graph) = chart_graph_area(f.buffer_mut(), Block::bordered().inner(area))
    {
        let lines: Vec<_> = series.iter().map(|s| (super::vector::Series::Line, s.color, s.data)).collect();
        super::vector::chart(graph, (0.0, x_max), (y0, y1), &lines);
    }
}

/// Where a chart drew its data: right of the y-axis and above the x-axis,
/// whose corner `└` it draws. None if the chart was too small for axes.
pub fn chart_graph_area(buf: &Buffer, inner: Rect) -> Option<Rect> {
    for y in (inner.y..inner.bottom()).rev() {
        for x in inner.x..inner.right() {
            if buf.cell((x, y)).is_some_and(|c| c.symbol() == "└") {
                let graph = Rect::new(x + 1, inner.y, inner.right().saturating_sub(x + 1), y - inner.y);
                return (graph.width > 0 && graph.height > 0).then_some(graph);
            }
        }
    }
    None
}

// -------------------------------------------------------------------- canvas

/// A "nice" tick spacing giving at most about eight ticks over the span.
pub fn tick_step(span: f64) -> f64 {
    let raw = span / 8.0;
    if raw <= 0.0 || !raw.is_finite() {
        return 1.0;
    }
    let mag = 10f64.powf(raw.log10().floor());
    let norm = raw / mag;
    (if norm <= 1.0 {
        1.0
    } else if norm <= 2.0 {
        2.0
    } else if norm <= 5.0 {
        5.0
    } else {
        10.0
    }) * mag
}

/// A line on a canvas, also recorded for front-ends that draw it smoothly.
pub fn line(ctx: &mut Context, from: (f64, f64), to: (f64, f64), color: Color) {
    ctx.draw(&CanvasLine { x1: from.0, y1: from.1, x2: to.0, y2: to.1, color });
    super::vector::world_line(from, to, color);
}

/// Dots on a canvas, also recorded for front-ends that draw them smoothly.
pub fn dots(ctx: &mut Context, coords: &[(f64, f64)], color: Color) {
    ctx.draw(&ratatui::widgets::canvas::Points { coords, color });
    for &at in coords {
        super::vector::world_dot(at, color);
    }
}

/// Draw x/y axes through the origin (or the nearest edge) with tick labels.
pub fn draw_axes(ctx: &mut Context, xr: (f64, f64), yr: (f64, f64)) {
    let ax = 0f64.clamp(xr.0, xr.1);
    let ay = 0f64.clamp(yr.0, yr.1);
    let grey = Color::DarkGray;
    line(ctx, (xr.0, ay), (xr.1, ay), grey);
    line(ctx, (ax, yr.0), (ax, yr.1), grey);
    let label = |v: f64, step: f64| if step < 1.0 { format!("{v:.1}") } else { format!("{v:.0}") };
    let sx = tick_step(xr.1 - xr.0);
    let mut x = (xr.0 / sx).ceil() * sx;
    while x <= xr.1 {
        if x.abs() > sx * 0.01 {
            ctx.print(x, ay, Span::styled(label(x, sx), Style::new().fg(grey)));
        }
        x += sx;
    }
    let sy = tick_step(yr.1 - yr.0);
    let mut y = (yr.0 / sy).ceil() * sy;
    while y <= yr.1 {
        if y.abs() > sy * 0.01 {
            ctx.print(ax, y, Span::styled(label(y, sy), Style::new().fg(grey)));
        }
        y += sy;
    }
}

/// Plot y = f(x) across the x-range as short line segments.
pub fn plot_fn(ctx: &mut Context, f: &dyn Fn(f64) -> f64, xr: (f64, f64), yr: (f64, f64), color: Color) {
    let n = 240;
    let margin = (yr.1 - yr.0) * 2.0;
    let mut prev: Option<(f64, f64)> = None;
    for i in 0..=n {
        let x = xr.0 + (xr.1 - xr.0) * i as f64 / n as f64;
        let y = f(x);
        let ok = y.is_finite() && y > yr.0 - margin && y < yr.1 + margin;
        if let (Some((px, py)), true) = (prev, ok) {
            line(ctx, (px, py), (x, y), color);
        }
        prev = if ok { Some((x, y)) } else { None };
    }
}

/// Draw an arrow from the origin-style tail to the head (a line plus a label).
pub fn arrow(ctx: &mut Context, from: (f64, f64), to: (f64, f64), color: Color, label: &str) {
    line(ctx, from, to, color);
    let (dx, dy) = (to.0 - from.0, to.1 - from.1);
    let len = (dx * dx + dy * dy).sqrt();
    if len > 1e-9 {
        // arrow head: two short strokes angled back from the tip
        let (ux, uy) = (dx / len, dy / len);
        let size = (len * 0.18).min(0.35);
        for sign in [-1.0, 1.0] {
            let (bx, by) = (-ux * size + sign * -uy * size * 0.5, -uy * size + sign * ux * size * 0.5);
            line(ctx, to, (to.0 + bx, to.1 + by), color);
        }
    }
    if !label.is_empty() {
        ctx.print(to.0, to.1, Span::styled(label.to_string(), Style::new().fg(color).add_modifier(Modifier::BOLD)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_params_step_and_clamp() {
        let mut p = Param::float("w", "weight", 0.1, 0.0, 0.3, 0.1, 1);
        assert!(p.adjust(1, false));
        assert!((p.value - 0.2).abs() < 1e-12);
        assert!(p.adjust(1, false));
        assert_eq!(p.display(), "0.3");
        assert!(!p.adjust(1, false), "clamped at max");
        assert!(p.adjust(-1, true));
        assert_eq!(p.value, 0.0);
    }

    #[test]
    fn log_params_follow_the_1_2_5_ladder() {
        let mut p = Param::log("lr", "learning rate", 0.01, 0.0001, 10.0);
        let mut seen = vec![];
        for _ in 0..5 {
            p.adjust(1, false);
            seen.push(p.display());
        }
        assert_eq!(seen, vec!["0.02", "0.05", "0.1", "0.2", "0.5"]);
        for _ in 0..6 {
            p.adjust(-1, false);
        }
        assert_eq!(p.display(), "0.005");
        // off-ladder values snap onto it
        assert!((ladder(0.03, 1) - 0.05).abs() < 1e-12);
        assert!((ladder(0.03, -1) - 0.02).abs() < 1e-12);
    }

    #[test]
    fn choice_and_int_params() {
        let mut c = Param::choice("f", "function", 0, &["a", "b", "c"]);
        c.adjust(-1, false);
        assert_eq!(c.display(), "c");
        c.adjust(1, false);
        assert_eq!(c.display(), "a");
        let mut k = Param::int("k", "k", 3, 1, 5);
        k.adjust(1, true);
        assert_eq!(k.value, 5.0);
    }

    #[test]
    fn params_lookup_and_keys() {
        let mut ps = Params::new(vec![Param::int("k", "k", 3, 1, 9), Param::float("x", "x", 0.0, -1.0, 1.0, 0.5, 1)]);
        assert_eq!(ps.geti("k"), 3);
        let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
        assert_eq!(ps.handle_key(key(KeyCode::Right)), Some("k"));
        assert_eq!(ps.geti("k"), 4);
        assert_eq!(ps.handle_key(key(KeyCode::Down)), None);
        assert_eq!(ps.handle_key(key(KeyCode::Left)), Some("x"));
        assert_eq!(ps.get("x"), -0.5);
        ps.set("x", 99.0);
        assert_eq!(ps.get("x"), 1.0);
        assert_eq!(ps.get("missing"), 0.0);
    }

    #[test]
    fn region_plot_fills_and_stays_in_bounds() {
        let area = Rect::new(2, 1, 10, 5);
        let mut buf = Buffer::empty(Rect::new(0, 0, 14, 8));
        let pts = [
            Point { x: 0.0, y: 0.0, symbol: '●', color: Color::White },
            Point { x: 99.0, y: 99.0, symbol: 'X', color: Color::White },
            Point { x: f64::NAN, y: 0.0, symbol: 'N', color: Color::White },
        ];
        region_plot(&mut buf, area, (-1.0, 1.0), (-1.0, 1.0), &|x, _| if x < 0.0 { (10, 10, 200) } else { (200, 10, 10) }, &pts);
        assert_eq!(buf[(2, 1)].symbol(), "▀");
        assert_eq!(buf[(0, 0)].symbol(), " ");
        assert_eq!(buf[(12, 6)].symbol(), " ");
        let drawn: String = (0..14).flat_map(|x| (0..8).map(move |y| (x, y))).map(|p| buf[p].symbol().to_string()).collect();
        assert!(drawn.contains('●') && !drawn.contains('X') && !drawn.contains('N'));
        // zero-sized areas are ignored
        region_plot(&mut buf, Rect::new(0, 0, 0, 0), (0.0, 1.0), (0.0, 1.0), &|_, _| (0, 0, 0), &[]);
    }

    #[test]
    fn helpers() {
        assert_eq!(tick_step(8.0), 1.0);
        assert_eq!(tick_step(20.0), 5.0);
        assert!((tick_step(1.0) - 0.2).abs() < 1e-12);
        let (xr, yr) = bounds_of([(0.0, 0.0), (4.0, 2.0)].into_iter(), 0.1);
        assert!(xr.0 < 0.0 && xr.1 > 4.0 && yr.0 < 0.0 && yr.1 > 2.0);
        assert_eq!(bounds_of(std::iter::empty(), 0.1), ((-1.0, 1.0), (-1.0, 1.0)));
    }
}
