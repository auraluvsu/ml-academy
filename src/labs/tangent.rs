//! Tangent & Derivative Lab: a secant line becomes a tangent as h shrinks.

use super::{Lab, Mission, canvas};
use crate::engine::calculus::secant_slope;
use crate::ml::sigmoid;
use crate::ui::widgets::{self, Param, Params, kv, kv_colored, note};
use ratatui::Frame;
use ratatui::crossterm::event::KeyEvent;
use ratatui::layout::Rect;
use ratatui::style::Color;
use ratatui::text::Line;
use ratatui::widgets::canvas::Points;

const FUNCS: &[&str] = &["x²", "x³ − 3x", "sin(x)", "eˣ", "sigmoid(x)"];
const DERIVS: &[&str] = &["2x", "3x² − 3", "cos(x)", "eˣ", "σ(x)(1 − σ(x))"];

fn f(which: usize, x: f64) -> f64 {
    match which {
        0 => x * x,
        1 => x * x * x - 3.0 * x,
        2 => x.sin(),
        3 => x.exp(),
        _ => sigmoid(x),
    }
}

fn df(which: usize, x: f64) -> f64 {
    match which {
        0 => 2.0 * x,
        1 => 3.0 * x * x - 3.0,
        2 => x.cos(),
        3 => x.exp(),
        _ => sigmoid(x) * (1.0 - sigmoid(x)),
    }
}

pub struct TangentLab {
    params: Params,
    done: [bool; 2],
}

impl TangentLab {
    pub fn new() -> Self {
        TangentLab {
            params: Params::new(vec![
                Param::choice("f", "function f(x)", 0, FUNCS),
                Param::float("x", "x0  (point on curve)", 1.0, -3.0, 3.0, 0.1, 1),
                Param::log("h", "h  (gap to 2nd point)", 1.0, 0.001, 2.0),
            ]),
            done: [false; 2],
        }
    }

    fn state(&self) -> (usize, f64, f64) {
        (self.params.geti("f"), self.params.get("x"), self.params.get("h"))
    }
}

impl Lab for TangentLab {
    fn controls(&mut self) -> Option<&mut crate::ui::widgets::Params> {
        Some(&mut self.params)
    }

    fn on_key(&mut self, key: KeyEvent) {
        self.params.handle_key(key);
        let (which, x, h) = self.state();
        let secant = secant_slope(|x| f(which, x), x, h);
        self.done[0] |= h <= 0.01 && (secant - df(which, x)).abs() < 0.05;
        self.done[1] |= df(which, x).abs() < 1e-9;
    }

    fn draw(&mut self, frame: &mut Frame, area: Rect) {
        let (main, side) = widgets::lab_split(area);
        let (which, x, h) = self.state();
        let (y, y2) = (f(which, x), f(which, x + h));
        let secant = (y2 - y) / h;
        let exact = df(which, x);
        let xr = (-4.0, 4.0);
        let yr = match which {
            2 => (-2.0, 2.0),
            4 => (-0.5, 1.5),
            3 => (-2.0, 10.0),
            _ => (-5.0, 9.0),
        };
        let c = canvas(format!(" f(x) = {} ", FUNCS[which]), xr, yr, |ctx| {
            widgets::draw_axes(ctx, xr, yr);
            widgets::plot_fn(ctx, &|t| f(which, t), xr, yr, Color::LightCyan);
            ctx.layer();
            widgets::plot_fn(ctx, &|t| y + exact * (t - x), xr, yr, Color::Green);
            widgets::plot_fn(ctx, &|t| y + secant * (t - x), xr, yr, Color::Yellow);
            ctx.layer();
            ctx.draw(&Points { coords: &[(x, y), (x + h, y2)], color: Color::White });
            ctx.print(x, y, "P");
            if h >= 0.2 {
                ctx.print(x + h, y2, "Q");
            }
        });
        frame.render_widget(c, main);
        // click on the plot to move the point P there
        let plot = ratatui::widgets::Block::bordered().inner(main);
        crate::ui::hits::add(plot, crate::ui::hits::Click::Plot { rect: plot, xr, yr });

        let info: Vec<Line> = vec![
            note("Secant slope = rise ÷ run"),
            kv("P", format!("({x:.2}, {y:.4})")),
            kv("Q", format!("({:.3}, {y2:.4})", x + h)),
            kv("rise", format!("{:.5}", y2 - y)),
            kv("run (h)", format!("{h}")),
            kv_colored("secant slope", format!("{secant:.5}"), Color::Yellow),
            Line::default(),
            note(format!("Derivative f'(x) = {}", DERIVS[which])),
            kv_colored("tangent slope", format!("{exact:.5}"), Color::Green),
            kv("difference", format!("{:.5}", (secant - exact).abs())),
            Line::default(),
            kv(
                "curve here is",
                if exact.abs() < 1e-9 {
                    "flat: a stationary point"
                } else if exact > 0.0 {
                    "rising (gradient > 0)"
                } else {
                    "falling (gradient < 0)"
                },
            ),
        ];
        widgets::side_panel(frame, side, &self.params, info, &self.missions());
    }

    fn on_plot_click(&mut self, x: f64, _y: f64) -> bool {
        self.params.set_snapped("x", x)
    }

    fn missions(&self) -> Vec<Mission> {
        vec![
            Mission { id: "limit", text: "Shrink h to 0.01 or less: secant ≈ tangent", done: self.done[0] },
            Mission { id: "flat", text: "Find a point where the gradient is exactly 0", done: self.done[1] },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::super::testkit::*;
    use super::*;
    use crate::engine::calculus::derivative;
    use ratatui::crossterm::event::KeyCode;

    #[test]
    fn stated_derivatives_are_correct() {
        for which in 0..FUNCS.len() {
            for x in [-2.0, -0.5, 0.0, 1.0, 2.5] {
                let numeric = derivative(|t| f(which, t), x);
                assert!((numeric - df(which, x)).abs() < 1e-5, "{} at {x}", FUNCS[which]);
            }
        }
    }

    #[test]
    fn missions() {
        let mut lab = TangentLab::new();
        nudge(&mut lab, 2, KeyCode::Left, 6); // h: 1 -> 0.5, 0.2, 0.1, 0.05, 0.02, 0.01
        assert!(done(&lab, "limit"));
        assert!(!done(&lab, "flat"));
        lab.on_key(key(KeyCode::Up));
        for _ in 0..10 {
            lab.on_key(key(KeyCode::Left)); // x0: 1.0 -> 0.0 where d/dx x² = 0
        }
        assert!(done(&lab, "flat"));
        assert!(render(&mut lab, 100, 30).contains("stationary"));
    }
}
