//! Graph Explorer: tweak the numbers in a formula and watch the curve respond.

use super::{Lab, Mission, canvas};
use crate::ml::sigmoid;
use crate::ui::widgets::{self, Param, Params, kv, note};
use ratatui::Frame;
use ratatui::crossterm::event::KeyEvent;
use ratatui::layout::Rect;
use ratatui::style::Color;
use ratatui::text::Line;
use ratatui::widgets::canvas::Points;

const FAMILIES: &[&str] = &["Line", "Quadratic", "Exponential", "Logarithm", "Sine wave", "Sigmoid", "Tanh", "ReLU"];

pub struct GraphLab {
    params: Params,
    done: [bool; 3],
}

fn params_for(family: usize, view: f64) -> Params {
    let mut items = vec![Param::choice("family", "function family", family, FAMILIES)];
    match family {
        0 => {
            items.push(Param::float("a", "m  (gradient)", 1.0, -5.0, 5.0, 0.25, 2));
            items.push(Param::float("b", "c  (y-intercept)", 0.0, -10.0, 10.0, 0.5, 1));
        }
        1 => {
            items.push(Param::float("a", "a  (x² coefficient)", 1.0, -3.0, 3.0, 0.25, 2));
            items.push(Param::float("b", "b  (x coefficient)", 0.0, -10.0, 10.0, 0.5, 1));
            items.push(Param::float("c", "c  (constant)", 0.0, -10.0, 10.0, 0.5, 1));
        }
        2 => {
            items.push(Param::float("a", "a  (start value)", 1.0, -5.0, 5.0, 0.5, 1));
            items.push(Param::float("b", "b  (base)", 2.0, 0.1, 4.0, 0.1, 1));
        }
        3 => {
            items.push(Param::float("a", "a  (stretch)", 1.0, -5.0, 5.0, 0.5, 1));
            items.push(Param::float("b", "c  (shift up)", 0.0, -5.0, 5.0, 0.5, 1));
        }
        4 => {
            items.push(Param::float("a", "A  (amplitude)", 1.0, 0.0, 5.0, 0.25, 2));
            items.push(Param::float("b", "k  (frequency)", 1.0, 0.25, 5.0, 0.25, 2));
            items.push(Param::float("c", "p  (phase shift)", 0.0, -3.25, 3.25, 0.25, 2));
        }
        _ => {
            items.push(Param::float("a", "w  (weight)", 1.0, -5.0, 5.0, 0.25, 2));
            items.push(Param::float("b", "b  (bias)", 0.0, -5.0, 5.0, 0.25, 2));
        }
    }
    items.push(Param::float("view", "zoom (half-width)", view, 2.0, 20.0, 1.0, 0));
    Params::new(items)
}

impl GraphLab {
    pub fn new() -> Self {
        GraphLab { params: params_for(0, 6.0), done: [false; 3] }
    }

    fn family(&self) -> usize {
        self.params.geti("family")
    }

    fn eval(&self, x: f64) -> f64 {
        let (a, b, c) = (self.params.get("a"), self.params.get("b"), self.params.get("c"));
        match self.family() {
            0 => a * x + b,
            1 => a * x * x + b * x + c,
            2 => a * b.powf(x),
            3 => {
                if x > 0.0 {
                    a * x.ln() + b
                } else {
                    f64::NAN
                }
            }
            4 => a * (b * x + c).sin(),
            5 => sigmoid(a * x + b),
            6 => (a * x + b).tanh(),
            _ => (a * x + b).max(0.0),
        }
    }

    fn check_missions(&mut self) {
        let (a, b, c) = (self.params.get("a"), self.params.get("b"), self.params.get("c"));
        match self.family() {
            0 => self.done[0] |= (a - 2.0).abs() < 1e-9 && (b - 1.0).abs() < 1e-9,
            1 => self.done[1] |= a.abs() > 1e-9 && (a + b + c).abs() < 1e-9 && (9.0 * a + 3.0 * b + c).abs() < 1e-9,
            5 => self.done[2] |= a.abs() > 1e-9 && (-b / a - 2.0).abs() < 1e-9,
            _ => {}
        }
    }

    fn readout(&self) -> Vec<Line<'static>> {
        let (a, b, c) = (self.params.get("a"), self.params.get("b"), self.params.get("c"));
        let mut out = Vec::new();
        match self.family() {
            0 => {
                out.push(note(format!("y = {a}x + {b}")));
                out.push(kv("gradient m", format!("{a}  (up {a} for every 1 across)")));
                out.push(kv("y-intercept", format!("(0, {b})")));
                out.push(kv(
                    "x-intercept",
                    if a != 0.0 { format!("({:.2}, 0)", -b / a + 0.0) } else { "none (flat line)".into() },
                ));
                out.push(kv(
                    "direction",
                    if a > 0.0 {
                        "uphill ↗"
                    } else if a < 0.0 {
                        "downhill ↘"
                    } else {
                        "flat →"
                    },
                ));
            }
            1 => {
                out.push(note(format!("y = {a}x² + {b}x + {c}")));
                if a == 0.0 {
                    out.push(kv("shape", "a = 0: just a straight line"));
                } else {
                    let vx = -b / (2.0 * a) + 0.0; // "+ 0.0" avoids printing -0.00
                    out.push(kv("shape", if a > 0.0 { "valley ∪ (has a minimum)" } else { "hill ∩ (has a maximum)" }));
                    out.push(kv("vertex", format!("({:.2}, {:.2})", vx, self.eval(vx) + 0.0)));
                    let disc = b * b - 4.0 * a * c;
                    out.push(kv("discriminant", format!("b² − 4ac = {disc:.2}")));
                    out.push(kv(
                        "roots",
                        if disc > 1e-12 {
                            let r = disc.sqrt();
                            let (r1, r2) = ((-b - r) / (2.0 * a), (-b + r) / (2.0 * a));
                            format!("x = {:.2} and {:.2}", r1.min(r2) + 0.0, r1.max(r2) + 0.0)
                        } else if disc.abs() <= 1e-12 {
                            format!("x = {:.2} (touches once)", vx)
                        } else {
                            "none (never crosses y = 0)".into()
                        },
                    ));
                }
            }
            2 => {
                out.push(note(format!("y = {a} × {b}^x")));
                out.push(kv("at x = 0", format!("y = {a}")));
                out.push(kv("each +1 in x", format!("multiplies y by {b}")));
                out.push(kv(
                    "behaviour",
                    if (b - 1.0).abs() < 1e-9 {
                        "constant".to_string()
                    } else if b > 1.0 {
                        format!("growth; doubles every {:.2}", 2f64.ln() / b.ln())
                    } else {
                        format!("decay; halves every {:.2}", 0.5f64.ln() / b.ln())
                    },
                ));
            }
            3 => {
                out.push(note(format!("y = {a}·ln(x) + {b}")));
                out.push(kv("defined for", "x > 0 only"));
                out.push(kv("at x = 1", format!("y = {b}  (ln 1 = 0)")));
                out.push(kv("at x = e ≈ 2.72", format!("y = {:.2}", a + b)));
                out.push(kv("behaviour", "grows ever more slowly"));
                out.push(note("ln undoes eˣ: ln(eˣ) = x"));
            }
            4 => {
                out.push(note(format!("y = {a}·sin({b}x + {c})")));
                out.push(kv("amplitude", format!("{a}  (peak height)")));
                out.push(kv("period", format!("{:.2}  (2π / k)", 2.0 * std::f64::consts::PI / b)));
                out.push(kv("range", format!("{} to {}", -a, a)));
                out.push(kv("shifted left by", format!("{:.2}", c / b)));
            }
            5 => {
                out.push(note(format!("y = σ({a}x + {b})   σ(z) = 1/(1+e⁻ᶻ)")));
                out.push(kv("output range", "0 to 1 (a probability)"));
                out.push(kv("y at x = 0", format!("{:.3}", self.eval(0.0))));
                out.push(kv(
                    "crosses 0.5 at",
                    if a != 0.0 { format!("x = {:.2}  (−b/w)", -b / a + 0.0) } else { "nowhere".into() },
                ));
                out.push(kv("steepness", format!("slope {:.2} at the midpoint", a / 4.0)));
            }
            6 => {
                out.push(note(format!("y = tanh({a}x + {b})")));
                out.push(kv("output range", "−1 to 1 (zero-centred)"));
                out.push(kv("crosses 0 at", if a != 0.0 { format!("x = {:.2}", -b / a + 0.0) } else { "nowhere".into() }));
                out.push(kv("y at x = 0", format!("{:.3}", self.eval(0.0))));
            }
            _ => {
                out.push(note(format!("y = max(0, {a}x + {b})")));
                out.push(kv("output range", "0 upwards"));
                out.push(kv("kink at", if a != 0.0 { format!("x = {:.2}  (−b/w)", -b / a + 0.0) } else { "nowhere".into() }));
                out.push(kv("slope", format!("0 on one side, {a} on the other")));
            }
        }
        out
    }
}

impl Lab for GraphLab {
    fn controls(&mut self) -> Option<&mut crate::ui::widgets::Params> {
        Some(&mut self.params)
    }

    fn on_key(&mut self, key: KeyEvent) {
        if self.params.handle_key(key) == Some("family") {
            let selected = self.params.selected;
            self.params = params_for(self.family(), self.params.get("view"));
            self.params.selected = selected.min(self.params.items.len() - 1);
        }
        self.check_missions();
    }

    fn draw(&mut self, f: &mut Frame, area: Rect) {
        let (main, side) = widgets::lab_split(area);
        let view = self.params.get("view");
        let xr = (-view, view);
        let yr = match self.family() {
            5 => (-0.25, 1.25),
            6 => (-1.5, 1.5),
            _ => (-view, view),
        };
        let family = self.family();
        let this = &*self;
        let c = canvas(format!(" {} ", FAMILIES[family]), xr, yr, |ctx| {
            widgets::draw_axes(ctx, xr, yr);
            if family == 0 && !this.done[0] {
                ctx.draw(&Points { coords: &[(0.0, 1.0), (2.0, 5.0)], color: Color::LightRed });
                ctx.print(2.0, 5.0, " target");
            }
            widgets::plot_fn(ctx, &|x| this.eval(x), xr, yr, Color::LightCyan);
        });
        f.render_widget(c, main);
        widgets::side_panel(f, side, &self.params, self.readout(), &self.missions());
    }

    fn missions(&self) -> Vec<Mission> {
        vec![
            Mission { id: "line", text: "Line: pass through (0, 1) and (2, 5)", done: self.done[0] },
            Mission { id: "roots", text: "Quadratic: put the roots at x = 1 and x = 3", done: self.done[1] },
            Mission { id: "sigmoid", text: "Sigmoid: make it cross 0.5 at x = 2", done: self.done[2] },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::super::testkit::*;
    use super::*;
    use ratatui::crossterm::event::KeyCode;

    #[test]
    fn line_mission() {
        let mut lab = GraphLab::new();
        assert!(render(&mut lab, 100, 30).contains("target"));
        nudge(&mut lab, 1, KeyCode::Right, 4); // m: 1 -> 2
        assert!(!done(&lab, "line"));
        nudge(&mut lab, 1, KeyCode::Right, 2); // c: 0 -> 1
        assert!(done(&lab, "line"));
        assert!((lab.eval(2.0) - 5.0).abs() < 1e-12);
    }

    #[test]
    fn quadratic_and_sigmoid_missions() {
        let mut lab = GraphLab::new();
        lab.on_key(key(KeyCode::Right)); // family -> Quadratic
        assert_eq!(lab.family(), 1);
        nudge(&mut lab, 2, KeyCode::Left, 8); // b: 0 -> -4
        nudge(&mut lab, 1, KeyCode::Right, 6); // c: 0 -> 3
        assert!(done(&lab, "roots"));
        let screen = render(&mut lab, 110, 34);
        assert!(screen.contains("x = 1.00 and 3.00"), "{screen}");

        lab.on_key(key(KeyCode::Up));
        lab.on_key(key(KeyCode::Up));
        lab.on_key(key(KeyCode::Up)); // back to family
        for _ in 0..4 {
            lab.on_key(key(KeyCode::Right));
        }
        assert_eq!(lab.family(), 5);
        nudge(&mut lab, 2, KeyCode::Left, 8); // b: 0 -> -2, with w = 1 => midpoint x = 2
        assert!(done(&lab, "sigmoid"));
    }

    #[test]
    fn every_family_evaluates() {
        let mut lab = GraphLab::new();
        for i in 0..FAMILIES.len() {
            assert_eq!(lab.family(), i);
            assert!(lab.eval(1.0).is_finite());
            assert!(!lab.readout().is_empty());
            lab.on_key(key(KeyCode::Right));
        }
        assert_eq!(lab.family(), 0, "wraps around");
    }
}
