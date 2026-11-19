//! Backpropagation Stepper: one forward pass, one backward pass and one
//! weight update of a 2-2-1 sigmoid network, shown number by number.

use super::{Lab, Mission};
use crate::ml::sigmoid;
use crate::ui::theme;
use crate::ui::widgets::{self, Param, Params, kv, kv_colored, note};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph, Wrap};

const SAMPLES: [([f64; 2], f64); 4] = [([0.0, 0.0], 0.0), ([0.0, 1.0], 1.0), ([1.0, 0.0], 1.0), ([1.0, 1.0], 0.0)];
const SAMPLE_NAMES: &[&str] = &["(0, 0) → 0", "(0, 1) → 1", "(1, 0) → 1", "(1, 1) → 0"];
const LAST_STEP: usize = 15;

/// The nine parameters of the network.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Net {
    /// `w[j][i]`: weight from input i to hidden neuron j.
    pub w: [[f64; 2]; 2],
    pub b: [f64; 2],
    /// `v[j]`: weight from hidden neuron j to the output.
    pub v: [f64; 2],
    pub c: f64,
}

/// Every intermediate value of one forward and backward pass.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Pass {
    pub zh: [f64; 2],
    pub h: [f64; 2],
    pub zo: f64,
    pub out: f64,
    pub loss: f64,
    pub dl_dout: f64,
    pub delta_o: f64,
    pub delta_h: [f64; 2],
    pub grad: Net,
}

impl Net {
    pub fn initial() -> Net {
        Net { w: [[0.5, -0.6], [-0.4, 0.7]], b: [0.1, -0.1], v: [0.8, -0.5], c: 0.2 }
    }

    pub fn forward(&self, x: [f64; 2]) -> f64 {
        let h0 = sigmoid(self.w[0][0] * x[0] + self.w[0][1] * x[1] + self.b[0]);
        let h1 = sigmoid(self.w[1][0] * x[0] + self.w[1][1] * x[1] + self.b[1]);
        sigmoid(self.v[0] * h0 + self.v[1] * h1 + self.c)
    }

    /// Loss for one sample: L = ½(ŷ − y)².
    pub fn loss(&self, x: [f64; 2], y: f64) -> f64 {
        0.5 * (self.forward(x) - y).powi(2)
    }

    pub fn pass(&self, x: [f64; 2], y: f64) -> Pass {
        let zh = [self.w[0][0] * x[0] + self.w[0][1] * x[1] + self.b[0], self.w[1][0] * x[0] + self.w[1][1] * x[1] + self.b[1]];
        let h = [sigmoid(zh[0]), sigmoid(zh[1])];
        let zo = self.v[0] * h[0] + self.v[1] * h[1] + self.c;
        let out = sigmoid(zo);
        let loss = 0.5 * (out - y).powi(2);
        // backward pass — the chain rule, one link at a time
        let dl_dout = out - y;
        let delta_o = dl_dout * out * (1.0 - out);
        let delta_h = [delta_o * self.v[0] * h[0] * (1.0 - h[0]), delta_o * self.v[1] * h[1] * (1.0 - h[1])];
        let grad = Net {
            w: [[delta_h[0] * x[0], delta_h[0] * x[1]], [delta_h[1] * x[0], delta_h[1] * x[1]]],
            b: delta_h,
            v: [delta_o * h[0], delta_o * h[1]],
            c: delta_o,
        };
        Pass { zh, h, zo, out, loss, dl_dout, delta_o, delta_h, grad }
    }

    /// Gradient-descent update: every parameter moves against its gradient.
    pub fn updated(&self, g: &Net, lr: f64) -> Net {
        Net {
            w: [
                [self.w[0][0] - lr * g.w[0][0], self.w[0][1] - lr * g.w[0][1]],
                [self.w[1][0] - lr * g.w[1][0], self.w[1][1] - lr * g.w[1][1]],
            ],
            b: [self.b[0] - lr * g.b[0], self.b[1] - lr * g.b[1]],
            v: [self.v[0] - lr * g.v[0], self.v[1] - lr * g.v[1]],
            c: self.c - lr * g.c,
        }
    }

    pub fn total_loss(&self) -> f64 {
        SAMPLES.iter().map(|(x, y)| self.loss(*x, *y)).sum()
    }

    pub fn solves_xor(&self) -> bool {
        SAMPLES.iter().all(|(x, y)| (self.forward(*x) >= 0.5) == (*y == 1.0))
    }
}

pub struct BackpropLab {
    params: Params,
    net: Net,
    step: usize,
    epochs: usize,
    done: [bool; 2],
}

impl BackpropLab {
    pub fn new() -> Self {
        BackpropLab {
            params: Params::new(vec![
                Param::choice("sample", "training sample", 2, SAMPLE_NAMES),
                Param::log("lr", "learning rate", 0.5, 0.05, 5.0),
            ]),
            net: Net::initial(),
            step: 0,
            epochs: 0,
            done: [false; 2],
        }
        .stepper_mode()
    }

    /// Start with the arrow keys driving the stepper rather than a control.
    fn stepper_mode(mut self) -> Self {
        self.params.selected = 2;
        self
    }

    fn sample(&self) -> ([f64; 2], f64) {
        SAMPLES[self.params.geti("sample").min(3)]
    }

    fn advance(&mut self) {
        if self.step < LAST_STEP {
            self.step += 1;
            if self.step == LAST_STEP {
                self.done[0] = true;
            }
        } else {
            // commit the update and move to the next training sample
            let (x, y) = self.sample();
            let p = self.net.pass(x, y);
            self.net = self.net.updated(&p.grad, self.params.get("lr"));
            self.params.set("sample", ((self.params.geti("sample") + 1) % 4) as f64);
            self.step = 0;
            self.done[1] |= self.net.solves_xor();
        }
    }

    fn train(&mut self, epochs: usize) {
        let lr = self.params.get("lr");
        for _ in 0..epochs {
            for (x, y) in SAMPLES {
                let p = self.net.pass(x, y);
                self.net = self.net.updated(&p.grad, lr);
            }
        }
        self.epochs += epochs;
        self.step = 0;
        self.done[1] |= self.net.solves_xor();
    }

    /// Title and explanation for the current step.
    fn explain(&self) -> (String, Vec<String>) {
        let (x, y) = self.sample();
        let n = &self.net;
        let p = n.pass(x, y);
        let lr = self.params.get("lr");
        let after = n.updated(&p.grad, lr);
        match self.step {
            0 => (
                "Ready".into(),
                vec![
                    format!("Inputs x1 = {}, x2 = {}. Target y = {}.", x[0], x[1], y),
                    "Press → to push the inputs forward through the network, one calculation at a time.".into(),
                    "Every neuron does the same two things: a weighted sum z, then an activation a = σ(z).".into(),
                ],
            ),
            1 | 3 => {
                let j = (self.step - 1) / 2;
                (
                    format!("Forward 1/2 · weighted sum into hidden neuron h{}", j + 1),
                    vec![
                        format!("z = w{0}1·x1 + w{0}2·x2 + b{0}", j + 1),
                        format!("  = {:.3}×{} + {:.3}×{} + {:.3}", n.w[j][0], x[0], n.w[j][1], x[1], n.b[j]),
                        format!("  = {:.4}", p.zh[j]),
                    ],
                )
            }
            2 | 4 => {
                let j = (self.step - 2) / 2;
                (
                    format!("Forward 2/2 · activation of hidden neuron h{}", j + 1),
                    vec![
                        format!("h{} = σ(z) = 1 / (1 + e^(−{:.4}))", j + 1, p.zh[j]),
                        format!("   = {:.4}", p.h[j]),
                        "The sigmoid squashes any number into the range 0 to 1.".into(),
                    ],
                )
            }
            5 => (
                "Forward · weighted sum into the output neuron".into(),
                vec![
                    "z_out = v1·h1 + v2·h2 + c".into(),
                    format!("      = {:.3}×{:.4} + {:.3}×{:.4} + {:.3}", n.v[0], p.h[0], n.v[1], p.h[1], n.c),
                    format!("      = {:.4}", p.zo),
                ],
            ),
            6 => (
                "Forward · the prediction".into(),
                vec![format!("ŷ = σ(z_out) = σ({:.4}) = {:.4}", p.zo, p.out), format!("We wanted y = {y}. How wrong are we?")],
            ),
            7 => (
                "Loss · measure the error".into(),
                vec![
                    "L = ½(ŷ − y)²".into(),
                    format!("  = ½({:.4} − {})² = {:.5}", p.out, y, p.loss),
                    "Now the backward pass: how does L change if we nudge each weight?".into(),
                ],
            ),
            8 => (
                "Backward · loss with respect to the prediction".into(),
                vec![
                    "∂L/∂ŷ = ŷ − y        (power rule on ½(ŷ − y)²)".into(),
                    format!("      = {:.4} − {} = {:.4}", p.out, y, p.dl_dout),
                ],
            ),
            9 => (
                "Backward · through the output sigmoid".into(),
                vec![
                    "σ'(z) = σ(z)(1 − σ(z)) = ŷ(1 − ŷ)".into(),
                    "δ_out = ∂L/∂z_out = ∂L/∂ŷ × ŷ(1 − ŷ)       (chain rule)".into(),
                    format!("      = {:.4} × {:.4} × {:.4} = {:.5}", p.dl_dout, p.out, 1.0 - p.out, p.delta_o),
                ],
            ),
            10 => (
                "Backward · gradients of the output weights".into(),
                vec![
                    "z_out = v1·h1 + v2·h2 + c, so ∂z_out/∂v1 = h1, etc.".into(),
                    format!("∂L/∂v1 = δ_out × h1 = {:.5} × {:.4} = {:.5}", p.delta_o, p.h[0], p.grad.v[0]),
                    format!("∂L/∂v2 = δ_out × h2 = {:.5} × {:.4} = {:.5}", p.delta_o, p.h[1], p.grad.v[1]),
                    format!("∂L/∂c  = δ_out × 1  = {:.5}", p.grad.c),
                ],
            ),
            11 | 12 => {
                let j = self.step - 11;
                (
                    format!("Backward · blame passed back to hidden neuron h{}", j + 1),
                    vec![
                        format!("δ_h{0} = δ_out × v{0} × h{0}(1 − h{0})", j + 1),
                        format!("     = {:.5} × {:.3} × {:.4} × {:.4}", p.delta_o, n.v[j], p.h[j], 1.0 - p.h[j]),
                        format!("     = {:.6}", p.delta_h[j]),
                        "The error flows backwards along the same wire the signal came forward on.".into(),
                    ],
                )
            }
            13 => (
                "Backward · gradients of the hidden weights".into(),
                vec![
                    "∂L/∂w_ji = δ_hj × x_i      ∂L/∂b_j = δ_hj".into(),
                    // "+ 0.0" turns a negative zero into a plain 0
                    format!("∂L/∂w11 = {:.5}  ∂L/∂w12 = {:.5}  ∂L/∂b1 = {:.5}", p.grad.w[0][0] + 0.0, p.grad.w[0][1] + 0.0, p.grad.b[0]),
                    format!("∂L/∂w21 = {:.5}  ∂L/∂w22 = {:.5}  ∂L/∂b2 = {:.5}", p.grad.w[1][0] + 0.0, p.grad.w[1][1] + 0.0, p.grad.b[1]),
                    "An input of 0 gives a gradient of 0: that weight had no effect, so it gets no blame.".into(),
                ],
            ),
            14 => (
                "Update · every parameter steps downhill".into(),
                vec![
                    format!("new = old − lr × gradient        (lr = {lr})"),
                    format!("v1: {:.4} → {:.4}    v2: {:.4} → {:.4}    c: {:.4} → {:.4}", n.v[0], after.v[0], n.v[1], after.v[1], n.c, after.c),
                    format!("w11: {:.4} → {:.4}   w12: {:.4} → {:.4}   b1: {:.4} → {:.4}", n.w[0][0], after.w[0][0], n.w[0][1], after.w[0][1], n.b[0], after.b[0]),
                    format!("w21: {:.4} → {:.4}   w22: {:.4} → {:.4}   b2: {:.4} → {:.4}", n.w[1][0], after.w[1][0], n.w[1][1], after.w[1][1], n.b[1], after.b[1]),
                ],
            ),
            _ => (
                "Check · did the loss go down?".into(),
                vec![
                    format!("Loss on this sample before: {:.6}", p.loss),
                    format!("Loss on this sample after:  {:.6}", after.loss(x, y)),
                    format!("Prediction moved from {:.4} to {:.4} (target {y}).", p.out, after.forward(x)),
                    "Press → to commit the update and repeat with the next sample. Thousands of these tiny steps are what 'training' means.".into(),
                ],
            ),
        }
    }

    fn diagram(&self) -> Vec<Line<'static>> {
        let (x, y) = self.sample();
        let n = &self.net;
        let p = n.pass(x, y);
        let s = self.step;
        let show = |at: usize, v: f64| if s >= at { format!("{v:.3}") } else { "  ?  ".to_string() };
        let (h1, h2, out) = (show(2, p.h[0]), show(4, p.h[1]), show(6, p.out));
        let delta = |at: usize, name: &str, v: f64| if s >= at { format!("{name}={v:+.4} ") } else { String::new() };
        let code = Style::new().fg(theme::CODE);
        let hot = Style::new().fg(Color::Yellow).add_modifier(Modifier::BOLD);
        let phase = match s {
            0 => "",
            1..=6 => "signal flows forward  ──▶",
            7 => "compare with the target",
            8..=13 => "◀──  error flows backward",
            _ => "weights updated",
        };
        // Compact enough for an 80-column terminal; every row is padded to
        // the same column so the right-hand bracket lines up.
        let text = vec![
            format!("          w11={:+.2}", n.w[0][0]),
            format!(" x1={} ──────▶ (h1={h1}) ─┐v1={:+.2}", x[0], n.v[0]),
            format!("{:<26}│", format!("    ╲w21={:+.2}╱ b1={:+.2}", n.w[1][0], n.b[0])),
            format!("{:<26}├▶ (ŷ={out})", "     ╲       ╱"),
            format!("{:<26}│  c={:+.2}", "     ╱       ╲", n.c),
            format!("{:<26}│", format!("    ╱w12={:+.2}╲ b2={:+.2}", n.w[0][1], n.b[1])),
            format!(" x2={} ──────▶ (h2={h2}) ─┘v2={:+.2}", x[1], n.v[1]),
            format!("          w22={:+.2}", n.w[1][1]),
            format!(" target y={y}  {}", delta(9, "δ_out", p.delta_o)),
            format!(" {}{}", delta(11, "δ_h1", p.delta_h[0]), delta(12, "δ_h2", p.delta_h[1])),
        ];
        let mut lines: Vec<Line> = text.into_iter().map(|t| Line::from(Span::styled(t, code))).collect();
        lines.push(Line::from(Span::styled(format!(" {phase}"), hot)));
        lines
    }
}

impl Lab for BackpropLab {
    fn controls(&mut self) -> Option<&mut crate::ui::widgets::Params> {
        Some(&mut self.params)
    }

    fn on_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Char(' ') | KeyCode::Enter | KeyCode::Char('s') => self.advance(),
            KeyCode::Char('t') => self.train(500),
            KeyCode::Char('r') => {
                self.net = Net::initial();
                self.step = 0;
                self.epochs = 0;
            }
            KeyCode::Tab => self.params.selected = (self.params.selected + 1) % 3,
            KeyCode::Right if self.step_keys() => self.advance(),
            KeyCode::Left if self.step_keys() => self.step = self.step.saturating_sub(1),
            KeyCode::Up if self.step_keys() => self.params.selected = 1,
            KeyCode::Down if self.step_keys() => self.params.selected = 0,
            _ => {
                if !self.step_keys() && self.params.handle_key(key) == Some("sample") {
                    self.step = 0;
                }
            }
        }
    }

    fn draw(&mut self, f: &mut Frame, area: Rect) {
        let (main, side) = widgets::lab_split(area);
        let [top, bottom] = Layout::vertical([Constraint::Length(13), Constraint::Min(5)]).areas(main);
        f.render_widget(
            Paragraph::new(self.diagram()).block(Block::bordered().title(" the network ").border_style(theme::dim())),
            top,
        );
        let (title, body) = self.explain();
        let mut lines = vec![
            Line::from(Span::styled(
                format!("Step {}/{LAST_STEP} — {title}", self.step),
                Style::new().fg(theme::HEADING).add_modifier(Modifier::BOLD),
            )),
            Line::default(),
        ];
        lines.extend(body.into_iter().map(|l| {
            let is_math = l.contains('=') && !l.ends_with('.');
            Line::from(Span::styled(l, Style::new().fg(if is_math { Color::White } else { theme::TEXT })))
        }));
        f.render_widget(
            Paragraph::new(lines)
                .wrap(Wrap { trim: false })
                .block(Block::bordered().title(" what is being calculated ").border_style(Style::new().fg(theme::ACCENT))),
            bottom,
        );

        let mut info: Vec<Line> = vec![
            kv("←/→ now", if self.step_keys() { "step the maths" } else { "change a control" }),
            kv("Tab", "switch what ←/→ do"),
            kv("epochs trained", format!("{}", self.epochs)),
            kv("total loss", format!("{:.5}", self.net.total_loss())),
            kv_colored(
                "XOR solved?",
                if self.net.solves_xor() { "yes — all four correct" } else { "not yet" },
                if self.net.solves_xor() { Color::Green } else { Color::Yellow },
            ),
            note("Current outputs:"),
        ];
        for (x, y) in SAMPLES {
            let out = self.net.forward(x);
            let ok = (out >= 0.5) == (y == 1.0);
            info.push(Line::from(Span::styled(
                format!("  ({}, {}) → want {y}  got {out:.3} {}", x[0], x[1], if ok { "✔" } else { "✘" }),
                Style::new().fg(if ok { theme::GOOD } else { theme::BAD }),
            )));
        }
        // When the arrows drive the stepper, show no control as selected.
        let mut shown = self.params.clone();
        if self.step_keys() {
            shown.selected = usize::MAX;
        }
        widgets::side_panel(f, side, &shown, info, &self.missions());
    }

    fn missions(&self) -> Vec<Mission> {
        vec![
            Mission { id: "walk", text: "Step through a complete forward and backward pass", done: self.done[0] },
            Mission { id: "solve", text: "Train until all four XOR outputs are correct", done: self.done[1] },
        ]
    }
}

impl BackpropLab {
    /// `selected == 2` means the arrow keys drive the stepper, not a control.
    fn step_keys(&self) -> bool {
        self.params.selected >= 2
    }
}

#[cfg(test)]
mod tests {
    use super::super::testkit::*;
    use super::*;

    fn params_of(n: &Net) -> [f64; 9] {
        [n.w[0][0], n.w[0][1], n.w[1][0], n.w[1][1], n.b[0], n.b[1], n.v[0], n.v[1], n.c]
    }

    fn from_params(p: [f64; 9]) -> Net {
        Net { w: [[p[0], p[1]], [p[2], p[3]]], b: [p[4], p[5]], v: [p[6], p[7]], c: p[8] }
    }

    #[test]
    fn hand_derived_gradients_match_numerical_differentiation() {
        let net = Net::initial();
        for (x, y) in SAMPLES {
            let analytic = params_of(&net.pass(x, y).grad);
            let base = params_of(&net);
            for i in 0..9 {
                let h = 1e-6;
                let (mut up, mut down) = (base, base);
                up[i] += h;
                down[i] -= h;
                let numeric = (from_params(up).loss(x, y) - from_params(down).loss(x, y)) / (2.0 * h);
                assert!((numeric - analytic[i]).abs() < 1e-8, "param {i} for {x:?}: {numeric} vs {}", analytic[i]);
            }
        }
    }

    #[test]
    fn one_update_reduces_the_loss_on_that_sample() {
        let net = Net::initial();
        for (x, y) in SAMPLES {
            let p = net.pass(x, y);
            assert!(net.updated(&p.grad, 0.5).loss(x, y) < p.loss);
        }
    }

    #[test]
    fn stepping_walks_all_stages_and_commits_the_update() {
        let mut lab = BackpropLab::new();
        let before = lab.net;
        for expected in 1..=LAST_STEP {
            lab.on_key(ch(' '));
            assert_eq!(lab.step, expected);
            let (title, body) = lab.explain();
            assert!(!title.is_empty() && !body.is_empty());
            let screen = render(&mut lab, 130, 40);
            assert!(screen.contains(&format!("Step {expected}/{LAST_STEP}")));
        }
        assert!(done(&lab, "walk"));
        assert_eq!(lab.net, before, "weights only change when the update is committed");
        lab.on_key(ch(' '));
        assert_eq!(lab.step, 0);
        assert_ne!(lab.net, before);
        assert_eq!(lab.params.geti("sample"), 3, "moves on to the next sample");
    }

    #[test]
    fn arrow_keys_step_only_in_stepper_mode() {
        let mut lab = BackpropLab::new();
        assert!(lab.step_keys(), "starts in stepper mode");
        lab.on_key(key(KeyCode::Right));
        lab.on_key(key(KeyCode::Right));
        lab.on_key(key(KeyCode::Left));
        assert_eq!(lab.step, 1);
        lab.on_key(key(KeyCode::Tab)); // now the first control is selected
        assert!(!lab.step_keys());
        lab.on_key(key(KeyCode::Right));
        assert_eq!(lab.params.geti("sample"), 3);
        assert_eq!(lab.step, 0, "changing the sample restarts the walkthrough");
        lab.on_key(key(KeyCode::Tab));
        lab.on_key(key(KeyCode::Tab));
        assert!(lab.step_keys());
        lab.on_key(key(KeyCode::Up));
        assert_eq!(lab.params.selected, 1);
        let _ = render(&mut lab, 100, 30);
    }

    #[test]
    fn training_solves_xor() {
        let mut lab = BackpropLab::new();
        let start = lab.net.total_loss();
        let mut presses = 0;
        while !lab.net.solves_xor() && presses < 40 {
            lab.on_key(ch('t'));
            presses += 1;
        }
        assert!(lab.net.solves_xor(), "not solved after {presses} × 500 epochs, loss {}", lab.net.total_loss());
        assert!(lab.net.total_loss() < start);
        assert!(done(&lab, "solve"));
        lab.on_key(ch('r'));
        assert_eq!(lab.net, Net::initial());
    }
}
