//! Gradient Descent Playground: one variable, one ball, one rule.

use super::{Lab, Mission, canvas};
use crate::ui::widgets::{self, Param, Params, Series, kv, kv_colored, note};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Color;
use ratatui::text::Line;
use ratatui::widgets::canvas::Points;

const FUNCS: &[&str] = &["Bowl  x²", "Shifted bowl  (x−2)² + 1", "Double well  x⁴ − 4x² + x", "Bumpy  x² + 2·sin(4x)"];

pub(crate) fn f(which: usize, x: f64) -> f64 {
    match which {
        0 => x * x,
        1 => (x - 2.0).powi(2) + 1.0,
        2 => x.powi(4) - 4.0 * x * x + x,
        _ => x * x + 2.0 * (4.0 * x).sin(),
    }
}

pub(crate) fn df(which: usize, x: f64) -> f64 {
    match which {
        0 => 2.0 * x,
        1 => 2.0 * (x - 2.0),
        2 => 4.0 * x.powi(3) - 8.0 * x + 1.0,
        _ => 2.0 * x + 8.0 * (4.0 * x).cos(),
    }
}

pub struct DescentLab {
    params: Params,
    x: f64,
    steps: usize,
    trail: Vec<(f64, f64)>,
    losses: Vec<(f64, f64)>,
    last_update: String,
    running: bool,
    frame: u32,
    done: [bool; 3],
}

impl DescentLab {
    pub fn new() -> Self {
        let mut lab = DescentLab {
            params: Params::new(vec![
                Param::choice("f", "landscape", 0, FUNCS),
                Param::log("lr", "learning rate", 0.1, 0.001, 2.0),
                Param::float("start", "start x", -2.5, -3.0, 3.0, 0.25, 2),
            ]),
            x: 0.0,
            steps: 0,
            trail: vec![],
            losses: vec![],
            last_update: String::new(),
            running: false,
            frame: 0,
            done: [false; 3],
        };
        lab.reset();
        lab
    }

    fn which(&self) -> usize {
        self.params.geti("f")
    }

    fn reset(&mut self) {
        self.x = self.params.get("start");
        self.steps = 0;
        self.running = false;
        self.trail = vec![(self.x, f(self.which(), self.x))];
        self.losses = vec![(0.0, f(self.which(), self.x))];
        self.last_update = "press s to take a step".into();
    }

    fn diverged(&self) -> bool {
        !self.x.is_finite() || self.x.abs() > 1e3
    }

    fn step(&mut self) {
        if self.diverged() {
            self.running = false;
            return;
        }
        let (which, lr) = (self.which(), self.params.get("lr"));
        let g = df(which, self.x);
        let next = self.x - lr * g;
        self.last_update = format!("{:.4} − {lr}×({g:.4}) = {next:.4}", self.x);
        self.x = next;
        self.steps += 1;
        let y = f(which, self.x);
        self.trail.push((self.x, y));
        self.losses.push((self.steps as f64, y.min(1e6)));
        if self.trail.len() > 400 {
            self.trail.remove(0);
        }
        let settled = df(which, self.x).abs() < 1e-3;
        self.done[0] |= which == 0 && self.x.abs() < 1e-3 && self.steps <= 15;
        self.done[1] |= self.diverged();
        self.done[2] |= which == 2 && settled && self.x > 0.0;
        if settled || self.diverged() {
            self.running = false;
        }
    }
}

impl Lab for DescentLab {
    fn controls(&mut self) -> Option<&mut crate::ui::widgets::Params> {
        Some(&mut self.params)
    }

    fn on_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Char(' ') => self.running = !self.running && !self.diverged(),
            KeyCode::Char('s') => self.step(),
            KeyCode::Char('r') => self.reset(),
            _ => {
                if let Some(changed) = self.params.handle_key(key)
                    && changed != "lr"
                {
                    self.reset();
                }
            }
        }
    }

    fn tick(&mut self) -> bool {
        if !self.running {
            return false;
        }
        self.frame += 1;
        if self.frame.is_multiple_of(3) {
            self.step();
            return true;
        }
        false
    }

    fn draw(&mut self, frame: &mut Frame, area: Rect) {
        let (main, side) = widgets::lab_split(area);
        let [top, bottom] = Layout::vertical([Constraint::Percentage(62), Constraint::Percentage(38)]).areas(main);
        let which = self.which();
        let xr = (-3.5, 3.5);
        let yr = match which {
            0 => (-1.0, 12.0),
            1 => (-1.0, 14.0),
            2 => (-7.0, 12.0),
            _ => (-3.0, 12.0),
        };
        let (x, y) = (self.x, f(which, self.x));
        let trail = &self.trail;
        let c = canvas(format!(" f(x) = {} ", FUNCS[which]), xr, yr, |ctx| {
            widgets::draw_axes(ctx, xr, yr);
            widgets::plot_fn(ctx, &|t| f(which, t), xr, yr, Color::LightCyan);
            ctx.layer();
            ctx.draw(&Points { coords: trail, color: Color::Yellow });
            if x.is_finite() && y.is_finite() {
                ctx.print(x, y.clamp(yr.0, yr.1), "●");
            }
        });
        frame.render_widget(c, top);
        // click on the curve's plot to start from that x
        let plot = ratatui::widgets::Block::bordered().inner(top);
        crate::ui::hits::add(plot, crate::ui::hits::Click::Plot { rect: plot, xr, yr });
        widgets::line_chart(
            frame,
            bottom,
            "f(x) after each step",
            &[Series { name: "f(x)", color: Color::Yellow, data: &self.losses }],
            None,
            Some(50.0),
        );

        let g = df(which, self.x);
        let status = if self.diverged() {
            ("DIVERGED — steps too big", Color::Red)
        } else if g.abs() < 1e-3 {
            ("converged (gradient ≈ 0)", Color::Green)
        } else if self.running {
            ("running…", Color::Yellow)
        } else {
            ("paused", Color::Gray)
        };
        let info: Vec<Line> = vec![
            note("x ← x − lr × f'(x)"),
            kv("step", format!("{}", self.steps)),
            kv("x", format!("{:.5}", self.x)),
            kv("f(x)", format!("{:.5}", y)),
            kv("gradient f'(x)", format!("{g:.5}")),
            kv("last update", self.last_update.clone()),
            kv_colored("status", status.0, status.1),
            Line::default(),
            kv("gradient sign", if g > 0.0 { "positive → move left" } else { "negative → move right" }),
        ];
        widgets::side_panel(frame, side, &self.params, info, &self.missions());
    }

    fn on_plot_click(&mut self, x: f64, _y: f64) -> bool {
        // start again from the clicked x
        let moved = self.params.set_snapped("start", x);
        self.reset();
        moved
    }

    fn missions(&self) -> Vec<Mission> {
        vec![
            Mission { id: "fast", text: "Bowl: reach |x| < 0.001 in 15 steps or fewer", done: self.done[0] },
            Mission { id: "diverge", text: "Pick a learning rate so big that it diverges", done: self.done[1] },
            Mission { id: "local", text: "Double well: get stuck in the shallow right valley", done: self.done[2] },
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
    fn stated_gradients_are_correct() {
        for which in 0..FUNCS.len() {
            for x in [-2.0, -0.3, 0.7, 2.2] {
                assert!((derivative(|t| f(which, t), x) - df(which, x)).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn a_good_learning_rate_converges_quickly() {
        let mut lab = DescentLab::new();
        nudge(&mut lab, 1, KeyCode::Right, 2); // lr 0.1 -> 0.2 -> 0.5: lands on the minimum in one step
        assert_eq!(lab.params.get("lr"), 0.5);
        lab.on_key(ch('s'));
        assert!(lab.x.abs() < 1e-12);
        assert!(done(&lab, "fast"));
        assert!(render(&mut lab, 100, 30).contains("converged"));
    }

    #[test]
    fn too_large_a_learning_rate_diverges() {
        let mut lab = DescentLab::new();
        nudge(&mut lab, 1, KeyCode::Right, 4); // lr -> 2: x flips sign and triples each step
        lab.on_key(ch(' '));
        for _ in 0..200 {
            lab.tick();
        }
        assert!(done(&lab, "diverge"));
        assert!(!lab.running);
        assert!(render(&mut lab, 100, 30).contains("DIVERGED"));
        lab.on_key(ch('r'));
        assert_eq!(lab.steps, 0);
    }

    #[test]
    fn the_start_point_decides_the_valley() {
        let mut lab = DescentLab::new();
        lab.on_key(key(KeyCode::Right));
        lab.on_key(key(KeyCode::Right)); // Double well
        nudge(&mut lab, 1, KeyCode::Left, 2); // lr 0.1 -> 0.02
        let run = |lab: &mut DescentLab| {
            for _ in 0..3000 {
                lab.step();
            }
            lab.x
        };
        let left = run(&mut lab);
        assert!(left < 0.0, "from x = -2.5 we fall into the deep left valley, got {left}");
        assert!(!done(&lab, "local"));
        nudge(&mut lab, 1, KeyCode::Right, 20); // start x -> 2.5
        let right = run(&mut lab);
        assert!(right > 0.0);
        assert!(f(2, right) > f(2, left), "the right valley is shallower");
        assert!(done(&lab, "local"));
    }
}
