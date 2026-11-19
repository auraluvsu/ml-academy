//! Optimizer Race: SGD, Momentum and Adam on the same 2-D loss landscape.

use super::{Lab, Mission};
use crate::ml::optim::{OptKind, OptState};
use crate::ui::theme;
use crate::ui::widgets::{self, Param, Params, Point, kv_colored, note};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::Rect;
use ratatui::style::Color;
use ratatui::text::Line;
use ratatui::widgets::Block;

const LANDSCAPES: &[&str] = &["Ravine  ½(x² + 20y²)", "Round bowl  ½(x² + y²)", "Banana  (1−x)² + 5(y−x²)²"];
const COLORS: [Color; 3] = [Color::LightRed, Color::Yellow, Color::LightGreen];
/// Loss below which an optimiser counts as having arrived.
const ARRIVED: f64 = 0.01;

pub(crate) fn loss(which: usize, p: [f64; 2]) -> f64 {
    let (x, y) = (p[0], p[1]);
    match which {
        0 => 0.5 * (x * x + 20.0 * y * y),
        1 => 0.5 * (x * x + y * y),
        _ => (1.0 - x).powi(2) + 5.0 * (y - x * x).powi(2),
    }
}

pub(crate) fn grad(which: usize, p: [f64; 2]) -> [f64; 2] {
    let (x, y) = (p[0], p[1]);
    match which {
        0 => [x, 20.0 * y],
        1 => [x, y],
        _ => [-2.0 * (1.0 - x) - 20.0 * x * (y - x * x), 10.0 * (y - x * x)],
    }
}

fn start(which: usize) -> [f64; 2] {
    match which {
        2 => [-1.5, 1.8],
        _ => [-4.0, 1.5],
    }
}

struct Runner {
    kind: OptKind,
    pos: [f64; 2],
    state: OptState,
    trail: Vec<[f64; 2]>,
    arrived_at: Option<usize>,
    diverged: bool,
}

pub struct OptimizerLab {
    params: Params,
    runners: Vec<Runner>,
    steps: usize,
    running: bool,
    done: [bool; 3],
}

impl OptimizerLab {
    pub fn new() -> Self {
        let mut lab = OptimizerLab {
            params: Params::new(vec![
                Param::choice("f", "landscape", 0, LANDSCAPES),
                Param::log("lr", "learning rate", 0.02, 0.0005, 2.0),
                Param::float("beta", "β  (momentum memory)", 0.9, 0.0, 0.99, 0.01, 2),
            ]),
            runners: vec![],
            steps: 0,
            running: false,
            done: [false; 3],
        };
        lab.reset();
        lab
    }

    fn which(&self) -> usize {
        self.params.geti("f")
    }

    fn reset(&mut self) {
        let s = start(self.which());
        self.runners = OptKind::ALL
            .iter()
            .map(|k| Runner { kind: *k, pos: s, state: OptState::new(2), trail: vec![s], arrived_at: None, diverged: false })
            .collect();
        self.steps = 0;
        self.running = false;
    }

    fn step(&mut self) {
        let (which, lr, beta) = (self.which(), self.params.get("lr"), self.params.get("beta"));
        self.steps += 1;
        for r in &mut self.runners {
            if r.diverged {
                continue;
            }
            let g = grad(which, r.pos);
            r.state.step(r.kind, &mut r.pos, &g, lr, beta);
            if !r.pos.iter().all(|v| v.is_finite()) || r.pos.iter().any(|v| v.abs() > 1e6) {
                r.diverged = true;
                continue;
            }
            r.trail.push(r.pos);
            if r.trail.len() > 1500 {
                r.trail.remove(0);
            }
            if r.arrived_at.is_none() && loss(which, r.pos) < ARRIVED {
                r.arrived_at = Some(self.steps);
            }
        }
        let arrived = |k: usize| self.runners[k].arrived_at.is_some();
        self.done[0] |= which == 0 && (0..3).all(arrived);
        self.done[1] |= self.runners[0].diverged && arrived(2);
        self.done[2] |= which == 2 && (arrived(1) || arrived(2));
        if self.runners.iter().all(|r| r.diverged || r.arrived_at.is_some()) || self.steps >= 5000 {
            self.running = false;
        }
    }
}

impl Lab for OptimizerLab {
    fn controls(&mut self) -> Option<&mut crate::ui::widgets::Params> {
        Some(&mut self.params)
    }

    fn on_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Char(' ') => self.running = !self.running,
            KeyCode::Char('s') => self.step(),
            KeyCode::Char('r') => self.reset(),
            _ => {
                if self.params.handle_key(key).is_some() {
                    self.reset();
                }
            }
        }
    }

    fn tick(&mut self) -> bool {
        if !self.running {
            return false;
        }
        for _ in 0..3 {
            self.step();
        }
        true
    }

    fn draw(&mut self, f: &mut Frame, area: Rect) {
        let (main, side) = widgets::lab_split(area);
        let which = self.which();
        let block = Block::bordered().title(" loss landscape (bands = contour levels) · ★ minimum ").border_style(theme::dim());
        let inner = block.inner(main);
        f.render_widget(block, main);
        let (xr, yr) = if which == 2 { ((-2.2, 2.2), (-1.0, 3.0)) } else { ((-5.0, 5.0), (-2.5, 2.5)) };
        let field = |x: f64, y: f64| {
            let l = loss(which, [x, y]);
            // logarithmic contour bands, alternating shade
            let level = (l + 0.02).ln() * 1.6;
            let band = level.floor();
            let t = ((level + 5.0) / 12.0).clamp(0.0, 1.0);
            let (low, high) = theme::landscape_ramp();
            let base = theme::blend(low, high, t);
            if (band as i64).rem_euclid(2) == 0 { base } else { theme::blend(base, (0, 0, 0), 0.25) }
        };
        let mut points: Vec<Point> = Vec::new();
        for (r, color) in self.runners.iter().zip(COLORS) {
            for p in &r.trail {
                points.push(Point { x: p[0], y: p[1], symbol: '·', color });
            }
        }
        let minimum = if which == 2 { (1.0, 1.0) } else { (0.0, 0.0) };
        points.push(Point { x: minimum.0, y: minimum.1, symbol: '★', color: Color::White });
        for (r, color) in self.runners.iter().zip(COLORS) {
            points.push(Point { x: r.pos[0], y: r.pos[1], symbol: '●', color });
        }
        widgets::region_plot(f.buffer_mut(), inner, xr, yr, &field, &points);

        let mut info: Vec<Line> = vec![note(format!("step {}", self.steps))];
        for (r, color) in self.runners.iter().zip(COLORS) {
            let l = loss(which, r.pos);
            let text = if r.diverged {
                "DIVERGED".to_string()
            } else if let Some(at) = r.arrived_at {
                format!("arrived at step {at}")
            } else {
                format!("loss {l:.4}")
            };
            info.push(kv_colored(r.kind.name(), text, color));
        }
        info.push(Line::default());
        info.push(note("SGD:      θ ← θ − lr·g"));
        info.push(note("Momentum: v ← βv + g;  θ ← θ − lr·v"));
        info.push(note("Adam:     per-parameter step sizes"));
        info.push(note("          from running averages of g, g²"));
        if which == 0 {
            info.push(Line::default());
            info.push(Line::from("Ravine: SGD is only stable while lr < 2/20 = 0.1"));
        }
        widgets::side_panel(f, side, &self.params, info, &self.missions());
    }

    fn missions(&self) -> Vec<Mission> {
        vec![
            Mission { id: "all", text: "Ravine: get all three optimisers to the minimum", done: self.done[0] },
            Mission { id: "sgdfail", text: "Find a learning rate where SGD diverges but Adam arrives", done: self.done[1] },
            Mission { id: "banana", text: "Banana valley: get Momentum or Adam to the ★", done: self.done[2] },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::super::testkit::*;
    use super::*;

    #[test]
    fn stated_gradients_are_correct() {
        for which in 0..LANDSCAPES.len() {
            for p in [[-1.3, 0.7], [0.4, -0.2], [1.1, 1.6]] {
                let g = grad(which, p);
                let h = 1e-6;
                let gx = (loss(which, [p[0] + h, p[1]]) - loss(which, [p[0] - h, p[1]])) / (2.0 * h);
                let gy = (loss(which, [p[0], p[1] + h]) - loss(which, [p[0], p[1] - h])) / (2.0 * h);
                assert!((gx - g[0]).abs() < 1e-5 && (gy - g[1]).abs() < 1e-5, "landscape {which} at {p:?}");
            }
        }
    }

    fn run(lab: &mut OptimizerLab, steps: usize) {
        for _ in 0..steps {
            lab.step();
        }
    }

    #[test]
    fn everyone_reaches_the_bottom_of_the_ravine_and_momentum_is_faster_than_sgd() {
        let mut lab = OptimizerLab::new();
        run(&mut lab, 3000);
        assert!(done(&lab, "all"), "{:?}", lab.runners.iter().map(|r| r.arrived_at).collect::<Vec<_>>());
        let (sgd, momentum) = (lab.runners[0].arrived_at.unwrap(), lab.runners[1].arrived_at.unwrap());
        assert!(momentum < sgd, "momentum {momentum} vs sgd {sgd}");
        let screen = render(&mut lab, 120, 36);
        assert!(screen.contains("arrived at step") && screen.contains('★'));
    }

    #[test]
    fn sgd_diverges_past_the_stability_limit_while_adam_survives() {
        let mut lab = OptimizerLab::new();
        nudge(&mut lab, 1, KeyCode::Right, 3); // lr: 0.02 -> 0.05 -> 0.1 -> 0.2
        assert_eq!(lab.params.get("lr"), 0.2);
        run(&mut lab, 3000);
        assert!(lab.runners[0].diverged, "SGD must diverge at lr = 0.2 (limit 0.1)");
        assert!(lab.runners[2].arrived_at.is_some(), "Adam should still arrive");
        assert!(done(&lab, "sgdfail"));
    }

    #[test]
    fn banana_valley() {
        let mut lab = OptimizerLab::new();
        lab.on_key(key(KeyCode::Left)); // wraps to Banana
        assert_eq!(lab.which(), 2);
        run(&mut lab, 5000);
        assert!(done(&lab, "banana"), "{:?}", lab.runners.iter().map(|r| (r.arrived_at, r.diverged)).collect::<Vec<_>>());
    }

    #[test]
    fn auto_run_stops() {
        let mut lab = OptimizerLab::new();
        lab.on_key(ch(' '));
        for _ in 0..3000 {
            lab.tick();
        }
        assert!(!lab.running);
    }
}
