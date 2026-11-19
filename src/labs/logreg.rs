//! Capstone 2: a logistic classifier separating two 2-D point clouds.

use super::{Lab, Mission};
use crate::engine::rng::Rng;
use crate::ml::data::{self, Labeled};
use crate::ml::logreg::LogisticRegression;
use crate::ui::theme;
use crate::ui::widgets::{self, Param, Params, Point, Series, kv, kv_colored, note};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Color;
use ratatui::text::Line;
use ratatui::widgets::Block;

const SPEEDS: &[&str] = &["1 epoch / tick", "5 epochs / tick", "25 epochs / tick"];
const XR: (f64, f64) = (-5.0, 5.0);
const YR: (f64, f64) = (-5.0, 5.0);

pub struct LogRegLab {
    params: Params,
    model: LogisticRegression,
    train: Labeled,
    test: Labeled,
    epoch: usize,
    loss_hist: Vec<(f64, f64)>,
    acc_hist: Vec<(f64, f64)>,
    running: bool,
    manual_only: bool,
    l2_epochs: usize,
    seed: u64,
    done: [bool; 3],
}

impl LogRegLab {
    pub fn new() -> Self {
        let mut lab = LogRegLab {
            params: Params::new(vec![
                Param::log("lr", "learning rate", 0.5, 0.01, 10.0),
                Param::choice("speed", "training speed", 0, SPEEDS),
                Param::float("sep", "separation of clouds", 3.5, 0.5, 6.0, 0.25, 2),
                Param::float("spread", "spread of each cloud", 0.9, 0.3, 2.0, 0.1, 1),
                Param::float("l2", "L2 penalty λ", 0.0, 0.0, 1.0, 0.01, 2),
                Param::float("w1", "w1  (by hand)", 0.0, -8.0, 8.0, 0.1, 1),
                Param::float("w2", "w2  (by hand)", 0.0, -8.0, 8.0, 0.1, 1),
                Param::float("b", "b   (by hand)", 0.0, -8.0, 8.0, 0.1, 1),
            ]),
            model: LogisticRegression::new(2),
            train: Labeled::default(),
            test: Labeled::default(),
            epoch: 0,
            loss_hist: vec![],
            acc_hist: vec![],
            running: false,
            manual_only: true,
            l2_epochs: 0,
            seed: 21,
            done: [false; 3],
        };
        lab.generate();
        lab
    }

    fn generate(&mut self) {
        let mut rng = Rng::new(self.seed);
        let d = data::two_blobs(100, self.params.get("sep"), self.params.get("spread"), &mut rng);
        (self.train, self.test) = d.split(0.25, &mut rng);
        self.reset_history();
    }

    fn reset_history(&mut self) {
        self.epoch = 0;
        self.loss_hist = vec![(0.0, self.model.loss(&self.train.x, &self.train.y))];
        self.acc_hist = vec![(0.0, self.model.accuracy(&self.test.x, &self.test.y))];
    }

    fn reset_model(&mut self) {
        self.model = LogisticRegression::new(2);
        self.running = false;
        self.manual_only = true;
        self.l2_epochs = 0;
        self.sync_params();
        self.reset_history();
    }

    fn sync_params(&mut self) {
        self.params.set("w1", self.model.w[0]);
        self.params.set("w2", self.model.w[1]);
        self.params.set("b", self.model.b);
    }

    fn epoch_step(&mut self) {
        self.model.l2 = self.params.get("l2");
        self.model.step(&self.train.x, &self.train.y, self.params.get("lr"));
        if !self.model.w.iter().all(|w| w.is_finite()) || !self.model.b.is_finite() {
            self.reset_model();
            return;
        }
        self.epoch += 1;
        self.manual_only = false;
        if self.model.l2 >= 0.1 {
            self.l2_epochs += 1;
        }
        self.loss_hist.push((self.epoch as f64, self.model.loss(&self.train.x, &self.train.y)));
        self.acc_hist.push((self.epoch as f64, self.model.accuracy(&self.test.x, &self.test.y)));
        if self.loss_hist.len() > 2000 {
            self.loss_hist.remove(0);
            self.acc_hist.remove(0);
        }
        self.check();
    }

    fn check(&mut self) {
        let test_acc = self.model.accuracy(&self.test.x, &self.test.y);
        let train_acc = self.model.accuracy(&self.train.x, &self.train.y);
        self.done[0] |= !self.manual_only && test_acc >= 0.95;
        self.done[1] |= self.manual_only && train_acc >= 0.90;
        self.done[2] |= self.l2_epochs >= 100;
    }
}

impl Lab for LogRegLab {
    fn controls(&mut self) -> Option<&mut crate::ui::widgets::Params> {
        Some(&mut self.params)
    }

    fn on_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Char(' ') => self.running = !self.running,
            KeyCode::Char('s') => self.epoch_step(),
            KeyCode::Char('r') => self.reset_model(),
            KeyCode::Char('n') => {
                self.seed = self.seed.wrapping_mul(19).wrapping_add(5);
                self.generate();
            }
            _ => match self.params.handle_key(key) {
                Some("w1") | Some("w2") | Some("b") => {
                    self.model.w = vec![self.params.get("w1"), self.params.get("w2")];
                    self.model.b = self.params.get("b");
                    self.reset_history();
                    self.check();
                }
                Some("sep") | Some("spread") => self.generate(),
                _ => {}
            },
        }
    }

    fn tick(&mut self) -> bool {
        if !self.running {
            return false;
        }
        for _ in 0..[1, 5, 25][self.params.geti("speed").min(2)] {
            self.epoch_step();
        }
        self.sync_params();
        true
    }

    fn draw(&mut self, f: &mut Frame, area: Rect) {
        let (main, side) = widgets::lab_split(area);
        let [top, bottom] = Layout::vertical([Constraint::Percentage(64), Constraint::Percentage(36)]).areas(main);
        let block = Block::bordered()
            .title(theme::localize(" P(red): blue ≈ 0 · red ≈ 1 · pale band = boundary   ● train ○ test ").into_owned())
            .border_style(theme::dim());
        let inner = block.inner(top);
        f.render_widget(block, top);
        let model = &self.model;
        let mut points: Vec<Point> = Vec::new();
        for (x, y) in self.test.x.iter().zip(&self.test.y) {
            points.push(Point { x: x[0], y: x[1], symbol: theme::class_marker(*y, true), color: theme::class_fg(*y) });
        }
        for (x, y) in self.train.x.iter().zip(&self.train.y) {
            points.push(Point { x: x[0], y: x[1], symbol: theme::class_marker(*y, false), color: theme::class_fg(*y) });
        }
        widgets::region_plot(f.buffer_mut(), inner, XR, YR, &|x, y| theme::prob_shade(model.predict_proba(&[x, y])), &points);

        let [left, right] = Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)]).areas(bottom);
        widgets::line_chart(
            f,
            left,
            "cross-entropy loss",
            &[Series { name: "loss", color: Color::LightCyan, data: &self.loss_hist }],
            Some(0.0),
            None,
        );
        widgets::line_chart(
            f,
            right,
            "test accuracy",
            &[Series { name: "acc", color: Color::LightGreen, data: &self.acc_hist }],
            Some(0.0),
            Some(1.0),
        );

        let (w1, w2, b) = (self.model.w[0], self.model.w[1], self.model.b);
        let (gw, gb) = self.model.gradients(&self.train.x, &self.train.y);
        let boundary = if w2.abs() > 1e-9 {
            format!("y = {:.2}x + {:.2}", -w1 / w2, -b / w2)
        } else if w1.abs() > 1e-9 {
            format!("x = {:.2}", -b / w1)
        } else {
            "undefined (all weights 0)".into()
        };
        let info: Vec<Line> = vec![
            note(theme::localize("P(red) = σ(w1·x + w2·y + b)")),
            kv("epoch", format!("{}", self.epoch)),
            kv("w1, w2, b", format!("{w1:.3}, {w2:.3}, {b:.3}")),
            kv("boundary (z=0)", boundary),
            kv_colored("loss (BCE)", format!("{:.4}", self.model.loss(&self.train.x, &self.train.y)), Color::LightCyan),
            kv("train accuracy", format!("{:.1}%", 100.0 * self.model.accuracy(&self.train.x, &self.train.y))),
            kv_colored(
                "test accuracy",
                format!("{:.1}%", 100.0 * self.model.accuracy(&self.test.x, &self.test.y)),
                Color::LightGreen,
            ),
            kv("gradients", format!("{:.3}, {:.3}, {:.3}", gw[0], gw[1], gb)),
            kv("‖w‖", format!("{:.3}  (confidence)", (w1 * w1 + w2 * w2).sqrt())),
            kv("status", if self.running { "training…" } else { "paused" }),
        ];
        widgets::side_panel(f, side, &self.params, info, &self.missions());
    }

    fn missions(&self) -> Vec<Mission> {
        vec![
            Mission { id: "acc95", text: "Train to at least 95% test accuracy", done: self.done[0] },
            Mission {
                id: "manual", text: "After a reset, place the boundary by hand: ≥ 90% train accuracy", done: self.done[1]
            },
            Mission { id: "l2", text: "Train 100 epochs with L2 ≥ 0.1 and watch ‖w‖ shrink", done: self.done[2] },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::super::testkit::*;
    use super::*;

    #[test]
    fn training_separates_the_clouds() {
        let mut lab = LogRegLab::new();
        let start = lab.model.loss(&lab.train.x, &lab.train.y);
        assert!((start - std::f64::consts::LN_2).abs() < 1e-9);
        lab.on_key(ch(' '));
        for _ in 0..300 {
            lab.tick();
        }
        assert!(lab.model.loss(&lab.train.x, &lab.train.y) < 0.2);
        assert!(done(&lab, "acc95"));
        assert!(!done(&lab, "manual"));
        // blobs sit on the diagonal, so both weights should be positive
        assert!(lab.model.w[0] > 0.0 && lab.model.w[1] > 0.0);
        let screen = render(&mut lab, 120, 36);
        assert!(screen.contains("boundary") && screen.contains('▀'));
    }

    #[test]
    fn manual_boundary_and_l2() {
        let mut lab = LogRegLab::new();
        nudge(&mut lab, 5, KeyCode::Right, 10); // w1 = 1
        nudge(&mut lab, 1, KeyCode::Right, 10); // w2 = 1
        assert!(done(&lab, "manual"));

        let mut free = LogRegLab::new();
        let mut reg = LogRegLab::new();
        reg.params.set("l2", 0.2);
        for _ in 0..200 {
            free.epoch_step();
            reg.epoch_step();
        }
        let norm = |l: &LogRegLab| (l.model.w[0].powi(2) + l.model.w[1].powi(2)).sqrt();
        assert!(norm(&reg) < norm(&free));
        assert!(done(&reg, "l2") && !done(&free, "l2"));
    }

    #[test]
    fn overlapping_clouds_cap_the_accuracy() {
        let mut lab = LogRegLab::new();
        lab.params.set("sep", 0.5);
        lab.params.set("spread", 1.5);
        lab.generate();
        for _ in 0..500 {
            lab.epoch_step();
        }
        assert!(lab.model.accuracy(&lab.train.x, &lab.train.y) < 0.85);
        assert!(lab.model.loss(&lab.train.x, &lab.train.y) > 0.4);
    }
}
