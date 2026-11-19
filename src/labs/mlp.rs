//! Capstone 3: a multi-layer perceptron trained live on XOR, point clouds
//! and 3×3 pixel patterns.

use super::{Lab, Mission};
use crate::engine::rng::Rng;
use crate::ml::data::{self, Labeled, PATTERN_NAMES};
use crate::ml::mlp::{Activation, Mlp, OutputKind, TrainConfig};
use crate::ml::optim::OptKind;
use crate::ui::theme;
use crate::ui::widgets::{self, Param, Params, Point, Series, kv, kv_colored, note};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph};

const DATASETS: &[&str] = &["XOR (4 points)", "XOR clouds", "Circles", "Moons", "Line patterns 3×3"];
const ACTIVATIONS: &[&str] = &["tanh", "ReLU", "sigmoid", "linear (none)"];
const OPTIMIZERS: &[&str] = &["SGD", "Momentum", "Adam"];
const SPEEDS: &[&str] = &["1 epoch / tick", "5 epochs / tick", "20 epochs / tick", "100 epochs / tick"];

pub struct MlpLab {
    params: Params,
    net: Mlp,
    train: Labeled,
    test: Labeled,
    epoch: usize,
    loss_hist: Vec<(f64, f64)>,
    train_acc_hist: Vec<(f64, f64)>,
    test_acc_hist: Vec<(f64, f64)>,
    log: Vec<String>,
    running: bool,
    rng: Rng,
    data_seed: u64,
    weight_seed: u64,
    done: [bool; 4],
}

impl MlpLab {
    pub fn new() -> Self {
        let mut rng = Rng::new(0);
        let mut lab = MlpLab {
            params: Params::new(vec![
                Param::choice("data", "dataset", 0, DATASETS),
                Param::int("hidden", "hidden units per layer", 4, 1, 16),
                Param::int("layers", "hidden layers", 1, 1, 2),
                Param::choice("act", "activation", 0, ACTIVATIONS),
                Param::choice("opt", "optimizer", 2, OPTIMIZERS),
                Param::log("lr", "learning rate", 0.05, 0.0001, 5.0),
                Param::float("l2", "L2 weight decay", 0.0, 0.0, 0.1, 0.001, 3),
                Param::float("dropout", "dropout rate", 0.0, 0.0, 0.8, 0.1, 1),
                Param::choice("speed", "training speed", 1, SPEEDS),
            ]),
            net: Mlp::new(&[2, 1], Activation::Tanh, OutputKind::Sigmoid, &mut rng),
            train: Labeled::default(),
            test: Labeled::default(),
            epoch: 0,
            loss_hist: vec![],
            train_acc_hist: vec![],
            test_acc_hist: vec![],
            log: vec![],
            running: false,
            rng,
            data_seed: 4,
            weight_seed: 21,
            done: [false; 4],
        };
        lab.generate();
        lab
    }

    fn dataset(&self) -> usize {
        self.params.geti("data")
    }

    fn generate(&mut self) {
        let mut rng = Rng::new(self.data_seed);
        match self.dataset() {
            0 => {
                self.train = data::xor4();
                self.test = data::xor4();
            }
            1 => (self.train, self.test) = data::xor_cloud(240, 0.16, &mut rng).split(0.25, &mut rng),
            2 => (self.train, self.test) = data::circles(280, 0.07, &mut rng).split(0.25, &mut rng),
            3 => (self.train, self.test) = data::moons(280, 0.1, &mut rng).split(0.25, &mut rng),
            _ => (self.train, self.test) = data::patterns(60, 0.25, &mut rng).split(0.25, &mut rng),
        }
        self.rebuild();
    }

    fn rebuild(&mut self) {
        let mut rng = Rng::new(self.weight_seed);
        let inputs = self.train.x.first().map(|x| x.len()).unwrap_or(2);
        let (outputs, kind) =
            if self.train.classes > 2 { (self.train.classes, OutputKind::Softmax) } else { (1, OutputKind::Sigmoid) };
        let mut sizes = vec![inputs];
        sizes.extend(std::iter::repeat_n(self.params.geti("hidden"), self.params.geti("layers")));
        sizes.push(outputs);
        let act = [Activation::Tanh, Activation::Relu, Activation::Sigmoid, Activation::Linear][self.params.geti("act").min(3)];
        self.net = Mlp::new(&sizes, act, kind, &mut rng);
        self.epoch = 0;
        self.running = false;
        self.log.clear();
        let (loss, tr, te) = self.metrics();
        self.loss_hist = vec![(0.0, loss)];
        self.train_acc_hist = vec![(0.0, tr)];
        self.test_acc_hist = vec![(0.0, te)];
    }

    fn metrics(&self) -> (f64, f64, f64) {
        (
            self.net.loss(&self.train.x, &self.train.y),
            self.net.accuracy(&self.train.x, &self.train.y),
            self.net.accuracy(&self.test.x, &self.test.y),
        )
    }

    fn config(&self) -> TrainConfig {
        TrainConfig {
            lr: self.params.get("lr"),
            l2: self.params.get("l2"),
            dropout: self.params.get("dropout"),
            optimizer: OptKind::ALL[self.params.geti("opt").min(2)],
            beta: 0.9,
            batch: if self.dataset() == 0 { 0 } else { 32 },
        }
    }

    fn architecture(&self) -> String {
        let mut sizes = vec![self.net.layers[0].inputs.to_string()];
        sizes.extend(self.net.layers.iter().map(|l| l.outputs.to_string()));
        format!("{}  ({} parameters)", sizes.join(" → "), self.net.parameter_count())
    }

    fn activation_name(&self) -> &'static str {
        self.net.layers[0].act.name()
    }

    fn epoch_step(&mut self) {
        if self.net.diverged() {
            self.running = false;
            return;
        }
        let cfg = self.config();
        self.net.train_epoch(&self.train.x, &self.train.y, &cfg, &mut self.rng);
        self.epoch += 1;
        let (loss, tr, te) = self.metrics();
        let e = self.epoch as f64;
        self.loss_hist.push((e, if loss.is_finite() { loss.min(50.0) } else { 50.0 }));
        self.train_acc_hist.push((e, tr));
        self.test_acc_hist.push((e, te));
        if self.loss_hist.len() > 3000 {
            self.loss_hist.remove(0);
            self.train_acc_hist.remove(0);
            self.test_acc_hist.remove(0);
        }
        let every = if self.epoch < 20 {
            1
        } else if self.epoch < 200 {
            10
        } else {
            50
        };
        if self.epoch.is_multiple_of(every) {
            self.log.push(format!("epoch {:>5}  loss {loss:.4}  acc {:>3.0}%", self.epoch, 100.0 * tr));
            if self.log.len() > 50 {
                self.log.remove(0);
            }
        }
        let linear = self.params.geti("act") == 3;
        match self.dataset() {
            0 => {
                self.done[0] |= tr == 1.0 && loss < 0.05;
                self.done[1] |= linear && self.epoch >= 300 && tr < 1.0;
            }
            2 => self.done[2] |= te >= 0.95,
            4 => self.done[3] |= te >= 0.95,
            _ => {}
        }
    }

    fn draw_patterns(&self, f: &mut Frame, area: Rect) {
        let block = Block::bordered().title(" test images → network's guess ").border_style(theme::dim());
        let inner = block.inner(area);
        f.render_widget(block, area);
        let per_row = (inner.width / 19).max(1) as usize;
        let rows = (inner.height / 5).max(1) as usize;
        let mut lines: Vec<Line> = Vec::new();
        for r in 0..rows {
            let samples: Vec<usize> = (0..per_row).map(|c| r * per_row + c).filter(|i| *i < self.test.x.len()).collect();
            if samples.is_empty() {
                break;
            }
            for py in 0..3 {
                let mut spans = Vec::new();
                for i in &samples {
                    for px in 0..3 {
                        let v = self.test.x[*i][py * 3 + px].clamp(0.0, 1.0);
                        let g = (30.0 + v * 215.0) as u8;
                        spans.push(Span::styled("██", Style::new().fg(theme::rgb(g, g, g))));
                    }
                    spans.push(Span::raw(" ".repeat(13)));
                }
                lines.push(Line::from(spans));
            }
            let mut spans = Vec::new();
            for i in &samples {
                let probs = self.net.forward(&self.test.x[*i]);
                let guess = crate::ml::argmax(&probs);
                let ok = guess == self.test.y[*i];
                let text = format!("{} {} {:.0}%", if ok { "✔" } else { "✘" }, PATTERN_NAMES[guess % 4], 100.0 * probs[guess]);
                let text: String = text.chars().take(18).collect();
                spans.push(Span::styled(
                    format!("{text:<19}"),
                    Style::new().fg(if ok { theme::GOOD } else { theme::BAD }).add_modifier(Modifier::BOLD),
                ));
            }
            lines.push(Line::from(spans));
            lines.push(Line::default());
        }
        f.render_widget(Paragraph::new(lines), inner);
    }
}

impl Lab for MlpLab {
    fn controls(&mut self) -> Option<&mut crate::ui::widgets::Params> {
        Some(&mut self.params)
    }

    fn on_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Char(' ') => self.running = !self.running && !self.net.diverged(),
            KeyCode::Char('s') => self.epoch_step(),
            KeyCode::Char('r') => {
                self.weight_seed = self.weight_seed.wrapping_mul(7).wrapping_add(13);
                self.rebuild();
            }
            KeyCode::Char('n') => {
                self.data_seed = self.data_seed.wrapping_mul(23).wrapping_add(9);
                self.generate();
            }
            _ => match self.params.handle_key(key) {
                Some("data") => self.generate(),
                Some("hidden") | Some("layers") | Some("act") => self.rebuild(),
                _ => {}
            },
        }
    }

    fn tick(&mut self) -> bool {
        if !self.running {
            return false;
        }
        for _ in 0..[1, 5, 20, 100][self.params.geti("speed").min(3)] {
            self.epoch_step();
        }
        true
    }

    fn draw(&mut self, f: &mut Frame, area: Rect) {
        let (main, side) = widgets::lab_split(area);
        let [top, bottom] = Layout::vertical([Constraint::Percentage(62), Constraint::Percentage(38)]).areas(main);

        if self.dataset() == 4 {
            self.draw_patterns(f, top);
        } else {
            let block = Block::bordered()
                .title(
                    theme::localize(&format!(" {} — P(red) learned by the network   ● train ○ test ", DATASETS[self.dataset()]))
                        .into_owned(),
                )
                .border_style(theme::dim());
            let inner = block.inner(top);
            f.render_widget(block, top);
            let all = self.train.x.iter().chain(&self.test.x).map(|p| (p[0], p[1]));
            let (xr, yr) = widgets::bounds_of(all, 0.25);
            let mut points: Vec<Point> = Vec::new();
            for (x, y) in self.test.x.iter().zip(&self.test.y) {
                points.push(Point { x: x[0], y: x[1], symbol: theme::class_marker(*y, true), color: theme::class_fg(*y) });
            }
            for (x, y) in self.train.x.iter().zip(&self.train.y) {
                points.push(Point { x: x[0], y: x[1], symbol: theme::class_marker(*y, false), color: theme::class_fg(*y) });
            }
            let net = &self.net;
            widgets::region_plot(f.buffer_mut(), inner, xr, yr, &|x, y| theme::prob_shade(net.prob_of(&[x, y], 1)), &points);
        }

        let [left, right] = Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)]).areas(bottom);
        widgets::line_chart(
            f,
            left,
            "loss per epoch",
            &[Series { name: "loss", color: Color::LightCyan, data: &self.loss_hist }],
            Some(0.0),
            None,
        );
        widgets::line_chart(
            f,
            right,
            "accuracy (green train · yellow test)",
            &[
                Series { name: "train", color: Color::LightGreen, data: &self.train_acc_hist },
                Series { name: "test", color: Color::Yellow, data: &self.test_acc_hist },
            ],
            Some(0.0),
            Some(1.0),
        );

        let (loss, tr, te) = self.metrics();
        let status = if self.net.diverged() {
            ("DIVERGED: lower lr, press r", Color::Red)
        } else if self.running {
            ("training…", Color::Yellow)
        } else {
            ("paused", Color::Gray)
        };
        let mut info: Vec<Line> = vec![
            kv_colored("epoch", format!("{}  ({})", self.epoch, status.0), status.1),
            kv_colored("loss", format!("{loss:.4}"), Color::LightCyan),
            kv_colored("train accuracy", format!("{:.1}%", 100.0 * tr), Color::LightGreen),
            kv_colored("test accuracy", format!("{:.1}%", 100.0 * te), Color::Yellow),
            kv("network", self.architecture()),
            kv("activation", self.activation_name()),
        ];
        if self.dataset() == 0 {
            info.push(note("XOR truth table → network output:"));
            for (x, y) in self.train.x.iter().zip(&self.train.y) {
                let p = self.net.prob_of(x, 1);
                let ok = (p >= 0.5) as usize == *y;
                info.push(Line::from(Span::styled(
                    format!("  ({}, {}) → want {y}  got {p:.3} {}", x[0], x[1], if ok { "✔" } else { "✘" }),
                    Style::new().fg(if ok { theme::GOOD } else { theme::BAD }),
                )));
            }
        } else {
            info.push(note("Training log:"));
            info.extend(self.log.iter().rev().take(5).rev().map(|l| Line::from(l.clone())));
        }
        widgets::side_panel(f, side, &self.params, info, &self.missions());
    }

    fn missions(&self) -> Vec<Mission> {
        vec![
            Mission { id: "xor", text: "Solve XOR: 100% accuracy with loss below 0.05", done: self.done[0] },
            Mission { id: "linear", text: "XOR with activation = linear for 300+ epochs: it cannot learn", done: self.done[1] },
            Mission { id: "circles", text: "Circles: reach ≥ 95% test accuracy", done: self.done[2] },
            Mission { id: "patterns", text: "Line patterns: reach ≥ 95% test accuracy", done: self.done[3] },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::super::testkit::*;
    use super::*;

    fn train(lab: &mut MlpLab, epochs: usize) {
        for _ in 0..epochs {
            lab.epoch_step();
        }
    }

    #[test]
    fn default_setup_solves_xor() {
        let mut lab = MlpLab::new();
        assert_eq!(lab.architecture(), "2 → 4 → 1  (17 parameters)");
        let (start_loss, _, _) = lab.metrics();
        lab.on_key(ch(' '));
        for _ in 0..400 {
            lab.tick(); // 5 epochs per tick
        }
        let (loss, acc, _) = lab.metrics();
        assert!(loss < start_loss);
        assert_eq!(acc, 1.0, "XOR accuracy after 2000 epochs, loss {loss}");
        assert!(done(&lab, "xor"));
        let screen = render(&mut lab, 130, 40);
        assert!(screen.contains("XOR truth table") && screen.contains("✔"));
        // loss history was recorded epoch by epoch
        assert_eq!(lab.loss_hist.len(), lab.epoch + 1);
    }

    #[test]
    fn linear_activation_fails_on_xor() {
        let mut lab = MlpLab::new();
        nudge(&mut lab, 3, KeyCode::Left, 1); // activation: tanh -> linear (wraps)
        assert_eq!(lab.params.geti("act"), 3);
        train(&mut lab, 400);
        assert!(done(&lab, "linear"));
        assert!(!done(&lab, "xor"));
    }

    #[test]
    fn circles_and_patterns_missions() {
        let mut lab = MlpLab::new();
        lab.on_key(key(KeyCode::Right));
        lab.on_key(key(KeyCode::Right));
        assert_eq!(lab.dataset(), 2);
        lab.params.set("hidden", 8.0);
        lab.rebuild();
        train(&mut lab, 400);
        assert!(done(&lab, "circles"), "circles test acc {}", lab.metrics().2);
        let _ = render(&mut lab, 130, 40);

        lab.on_key(key(KeyCode::Right));
        lab.on_key(key(KeyCode::Right));
        assert_eq!(lab.dataset(), 4);
        assert_eq!(lab.net.output, OutputKind::Softmax);
        assert_eq!(lab.net.layers[0].inputs, 9);
        train(&mut lab, 300);
        assert!(done(&lab, "patterns"), "patterns test acc {}", lab.metrics().2);
        let screen = render(&mut lab, 130, 40);
        assert!(screen.contains("██") && PATTERN_NAMES.iter().any(|n| screen.contains(n)), "{screen}");
    }

    #[test]
    fn rebuilding_resets_training_state() {
        let mut lab = MlpLab::new();
        train(&mut lab, 30);
        assert_eq!(lab.epoch, 30);
        lab.on_key(ch('r'));
        assert_eq!(lab.epoch, 0);
        assert_eq!(lab.loss_hist.len(), 1);
        nudge(&mut lab, 2, KeyCode::Right, 1); // two hidden layers
        assert_eq!(lab.net.layers.len(), 3);
        assert_eq!(lab.architecture(), "2 → 4 → 4 → 1  (37 parameters)");
    }
}
