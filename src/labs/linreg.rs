//! Capstone 1: a linear regressor trained by gradient descent on synthetic
//! housing data (floor area → price).

use super::{Lab, Mission};
use crate::engine::rng::Rng;
use crate::ml::data;
use crate::ml::linreg::{LinearRegression, closed_form_1d};
use crate::ui::widgets::{self, Param, Params, Series, kv, kv_colored, note};
use crate::ui::{theme, vector};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Style};
use ratatui::symbols::Marker;
use ratatui::text::Line;
use ratatui::widgets::{Axis, Block, Chart, Dataset, GraphType};

const BATCHES: &[&str] = &["full batch", "mini-batch of 16", "one point (SGD)"];
const SPEEDS: &[&str] = &["1 epoch / tick", "5 epochs / tick", "25 epochs / tick"];

pub struct LinRegLab {
    params: Params,
    model: LinearRegression,
    train_x: Vec<Vec<f64>>,
    train_y: Vec<f64>,
    test_x: Vec<Vec<f64>>,
    test_y: Vec<f64>,
    best: (f64, f64, f64),
    epoch: usize,
    history_train: Vec<(f64, f64)>,
    history_test: Vec<(f64, f64)>,
    running: bool,
    /// No gradient step has been taken since the last reset.
    manual_only: bool,
    rng: Rng,
    seed: u64,
    done: [bool; 3],
}

impl LinRegLab {
    pub fn new() -> Self {
        let mut lab = LinRegLab {
            params: Params::new(vec![
                Param::log("lr", "learning rate", 0.1, 0.001, 5.0),
                Param::choice("batch", "batch size", 0, BATCHES),
                Param::choice("speed", "training speed", 0, SPEEDS),
                Param::float("noise", "noise in the data", 0.25, 0.0, 1.0, 0.05, 2),
                Param::float("n", "number of houses", 60.0, 10.0, 200.0, 10.0, 0),
                Param::float("w", "w  (weight, by hand)", 0.0, -3.0, 5.0, 0.05, 2),
                Param::float("b", "b  (bias, by hand)", 0.0, -3.0, 5.0, 0.05, 2),
            ]),
            model: LinearRegression::new(1),
            train_x: vec![],
            train_y: vec![],
            test_x: vec![],
            test_y: vec![],
            best: (0.0, 0.0, 0.0),
            epoch: 0,
            history_train: vec![],
            history_test: vec![],
            running: false,
            manual_only: true,
            rng: Rng::new(1),
            seed: 11,
            done: [false; 3],
        };
        lab.generate();
        lab
    }

    fn generate(&mut self) {
        let mut rng = Rng::new(self.seed);
        let n = self.params.geti("n");
        let (x, y) = data::housing(n, self.params.get("noise"), &mut rng);
        let n_test = (n / 5).max(2);
        self.test_x = x[..n_test].iter().map(|v| vec![*v]).collect();
        self.test_y = y[..n_test].to_vec();
        self.train_x = x[n_test..].iter().map(|v| vec![*v]).collect();
        self.train_y = y[n_test..].to_vec();
        let flat: Vec<f64> = self.train_x.iter().map(|v| v[0]).collect();
        let (w, b) = closed_form_1d(&flat, &self.train_y);
        let optimum = LinearRegression { w: vec![w], b };
        self.best = (w, b, optimum.mse(&self.train_x, &self.train_y));
        self.reset_history();
    }

    fn reset_history(&mut self) {
        self.epoch = 0;
        self.history_train = vec![(0.0, self.train_mse().min(1e6))];
        self.history_test = vec![(0.0, self.test_mse().min(1e6))];
    }

    fn reset_model(&mut self) {
        self.model = LinearRegression::new(1);
        self.running = false;
        self.manual_only = true;
        self.sync_params();
        self.reset_history();
    }

    fn sync_params(&mut self) {
        if self.model.w[0].is_finite() && self.model.b.is_finite() {
            self.params.set("w", self.model.w[0]);
            self.params.set("b", self.model.b);
        }
    }

    fn train_mse(&self) -> f64 {
        self.model.mse(&self.train_x, &self.train_y)
    }

    fn test_mse(&self) -> f64 {
        self.model.mse(&self.test_x, &self.test_y)
    }

    fn diverged(&self) -> bool {
        let m = self.train_mse();
        !m.is_finite() || m > 1e9
    }

    fn epoch_step(&mut self) {
        if self.diverged() {
            self.running = false;
            return;
        }
        let lr = self.params.get("lr");
        let n = self.train_x.len();
        let batch = match self.params.geti("batch") {
            0 => n,
            1 => 16.min(n),
            _ => 1,
        };
        let mut order: Vec<usize> = (0..n).collect();
        if batch < n {
            self.rng.shuffle(&mut order);
        }
        for chunk in order.chunks(batch.max(1)) {
            let bx: Vec<Vec<f64>> = chunk.iter().map(|i| self.train_x[*i].clone()).collect();
            let by: Vec<f64> = chunk.iter().map(|i| self.train_y[*i]).collect();
            self.model.step(&bx, &by, lr);
        }
        self.epoch += 1;
        self.manual_only = false;
        let (tr, te) = (self.train_mse(), self.test_mse());
        self.history_train.push((self.epoch as f64, if tr.is_finite() { tr.min(1e6) } else { 1e6 }));
        self.history_test.push((self.epoch as f64, if te.is_finite() { te.min(1e6) } else { 1e6 }));
        if self.history_train.len() > 2000 {
            self.history_train.remove(0);
            self.history_test.remove(0);
        }
        self.check();
    }

    fn check(&mut self) {
        let mse = self.train_mse();
        let best = self.best.2.max(1e-9);
        self.done[0] |= !self.manual_only && mse.is_finite() && mse <= best * 1.01;
        self.done[1] |= self.manual_only && mse <= best * 1.10 && self.best.2 > 0.0;
        self.done[2] |= !mse.is_finite() || mse > 1000.0;
    }
}

impl Lab for LinRegLab {
    fn controls(&mut self) -> Option<&mut crate::ui::widgets::Params> {
        Some(&mut self.params)
    }

    fn on_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Char(' ') => self.running = !self.running && !self.diverged(),
            KeyCode::Char('s') => self.epoch_step(),
            KeyCode::Char('r') => self.reset_model(),
            KeyCode::Char('n') => {
                self.seed = self.seed.wrapping_mul(17).wrapping_add(3);
                self.generate();
            }
            _ => match self.params.handle_key(key) {
                Some("w") | Some("b") => {
                    self.model.w[0] = self.params.get("w");
                    self.model.b = self.params.get("b");
                    self.reset_history();
                    self.check();
                }
                Some("noise") | Some("n") => self.generate(),
                _ => {}
            },
        }
    }

    fn tick(&mut self) -> bool {
        if !self.running {
            return false;
        }
        let epochs = [1, 5, 25][self.params.geti("speed").min(2)];
        for _ in 0..epochs {
            self.epoch_step();
        }
        self.sync_params();
        true
    }

    fn draw(&mut self, f: &mut Frame, area: Rect) {
        let (main, side) = widgets::lab_split(area);
        let [top, bottom] = Layout::vertical([Constraint::Percentage(60), Constraint::Percentage(40)]).areas(main);

        let train: Vec<(f64, f64)> = self.train_x.iter().zip(&self.train_y).map(|(x, y)| (x[0], *y)).collect();
        let test: Vec<(f64, f64)> = self.test_x.iter().zip(&self.test_y).map(|(x, y)| (x[0], *y)).collect();
        let (x0, x1) = (0.0, 2.2);
        let clampy = |v: f64| if v.is_finite() { v.clamp(-50.0, 50.0) } else { 0.0 };
        let fit = [(x0, clampy(self.model.predict(&[x0]))), (x1, clampy(self.model.predict(&[x1])))];
        let ideal = [(x0, self.best.1 + self.best.0 * x0), (x1, self.best.1 + self.best.0 * x1)];
        let datasets = vec![
            Dataset::default()
                .name("best possible fit")
                .marker(Marker::Braille)
                .graph_type(GraphType::Line)
                .style(theme::dim())
                .data(&ideal),
            Dataset::default()
                .name("train")
                .marker(Marker::Braille)
                .graph_type(GraphType::Scatter)
                .style(Style::new().fg(Color::LightCyan))
                .data(&train),
            Dataset::default()
                .name("test")
                .marker(Marker::Braille)
                .graph_type(GraphType::Scatter)
                .style(Style::new().fg(Color::Yellow))
                .data(&test),
            Dataset::default()
                .name("model")
                .marker(Marker::Braille)
                .graph_type(GraphType::Line)
                .style(Style::new().fg(Color::White))
                .data(&fit),
        ];
        let chart = Chart::new(datasets)
            .block(Block::bordered().title(" price (£100k) against floor area (100 m²) ").border_style(theme::dim()))
            .x_axis(Axis::default().style(theme::dim()).bounds([x0, x1]).labels(["0", "1.1", "2.2"]))
            .y_axis(Axis::default().style(theme::dim()).bounds([0.0, 5.0]).labels(["0", "2.5", "5"]));
        f.render_widget(chart, top);
        if vector::enabled()
            && let Some(graph) = widgets::chart_graph_area(f.buffer_mut(), Block::bordered().inner(top))
        {
            use vector::Series::{Line, Scatter};
            vector::chart(
                graph,
                (x0, x1),
                (0.0, 5.0),
                &[
                    (Line, theme::DIM, &ideal),
                    (Scatter, Color::LightCyan, &train),
                    (Scatter, Color::Yellow, &test),
                    (Line, Color::White, &fit),
                ],
            );
        }

        widgets::line_chart(
            f,
            bottom,
            &theme::localize("MSE per epoch (cyan train · yellow test)"),
            &[
                Series { name: "train", color: Color::LightCyan, data: &self.history_train },
                Series { name: "test", color: Color::Yellow, data: &self.history_test },
            ],
            Some(0.0),
            Some(8.0),
        );

        let (gw, gb) = self.model.gradients(&self.train_x, &self.train_y);
        let (w, b) = (self.model.w[0], self.model.b);
        let status = if self.diverged() {
            ("DIVERGED — lower the learning rate, press r", Color::Red)
        } else if self.running {
            ("training…", Color::Yellow)
        } else {
            ("paused", Color::Gray)
        };
        let info: Vec<Line> = vec![
            note("price = w × area + b"),
            kv("epoch", format!("{}", self.epoch)),
            kv("w, b", format!("{w:.4}, {b:.4}")),
            kv("in plain terms", format!("£{:.0}k + £{:.2}k per m²", b * 100.0, w)),
            kv_colored("train MSE", format!("{:.5}", self.train_mse()), Color::LightCyan),
            kv_colored("test MSE", format!("{:.5}", self.test_mse()), Color::Yellow),
            kv("R² (train)", format!("{:.3}", self.model.r2(&self.train_x, &self.train_y))),
            kv("∂MSE/∂w", format!("{gw:.4}", gw = gw[0])),
            kv("∂MSE/∂b", format!("{gb:.4}")),
            Line::default(),
            note("Exact least-squares answer:"),
            kv("w*, b*", format!("{:.4}, {:.4}", self.best.0, self.best.1)),
            kv("best MSE", format!("{:.5}", self.best.2)),
            kv_colored("status", status.0, status.1),
        ];
        widgets::side_panel(f, side, &self.params, info, &self.missions());
    }

    fn missions(&self) -> Vec<Mission> {
        vec![
            Mission { id: "fit", text: "Train until MSE is within 1% of the best possible", done: self.done[0] },
            Mission { id: "manual", text: "After a reset, fit by hand (w, b only) to within 10% of best", done: self.done[1] },
            Mission { id: "diverge", text: "Raise the learning rate until training blows up", done: self.done[2] },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::super::testkit::*;
    use super::*;

    #[test]
    fn training_reaches_the_closed_form_optimum() {
        let mut lab = LinRegLab::new();
        assert!(lab.train_mse() > 1.0, "untrained model should be poor");
        lab.on_key(ch(' '));
        for _ in 0..3000 {
            lab.tick();
        }
        assert!((lab.model.w[0] - lab.best.0).abs() < 0.02, "{} vs {}", lab.model.w[0], lab.best.0);
        assert!((lab.model.b - lab.best.1).abs() < 0.02);
        assert!(done(&lab, "fit"));
        assert!(!done(&lab, "manual"));
        // loss history is monotone for full-batch descent at lr = 0.1
        assert!(lab.history_train.windows(2).all(|w| w[1].1 <= w[0].1 + 1e-9));
        // the learned line is close to the true generating line
        assert!((lab.model.w[0] - data::HOUSING_TRUE_W).abs() < 0.3);
        let screen = render(&mut lab, 120, 36);
        assert!(screen.contains("train MSE") && screen.contains("epoch"));
    }

    #[test]
    fn fitting_by_hand_counts_only_without_training() {
        let mut lab = LinRegLab::new();
        let (w, b) = (lab.best.0, lab.best.1);
        nudge(&mut lab, 5, KeyCode::Right, ((w / 0.05).round()) as usize);
        nudge(&mut lab, 1, KeyCode::Right, ((b / 0.05).round()) as usize);
        assert!((lab.model.w[0] - w).abs() <= 0.026 && (lab.model.b - b).abs() <= 0.026);
        assert!(done(&lab, "manual"), "mse {} vs best {}", lab.train_mse(), lab.best.2);
        assert!(!done(&lab, "fit"));
    }

    #[test]
    fn huge_learning_rate_diverges_and_reset_recovers() {
        let mut lab = LinRegLab::new();
        for _ in 0..5 {
            lab.on_key(key(KeyCode::Right)); // lr: 0.1 -> 5
        }
        lab.on_key(ch(' '));
        for _ in 0..400 {
            lab.tick();
        }
        assert!(done(&lab, "diverge"));
        assert!(!lab.running, "training stops itself after diverging");
        let _ = render(&mut lab, 120, 36);
        lab.on_key(ch('r'));
        assert_eq!((lab.model.w[0], lab.model.b, lab.epoch), (0.0, 0.0, 0));
    }

    #[test]
    fn sgd_and_minibatch_also_learn() {
        for batch in [1, 2] {
            let mut lab = LinRegLab::new();
            lab.params.set("batch", batch as f64);
            lab.params.set("lr", 0.02);
            for _ in 0..300 {
                lab.epoch_step();
            }
            assert!(lab.train_mse() < lab.best.2 * 1.3, "batch mode {batch}: {}", lab.train_mse());
        }
    }
}
