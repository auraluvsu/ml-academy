//! A multi-layer perceptron with hand-written backpropagation.
//!
//! Layers are fully connected. Hidden layers use a chosen activation; the
//! final layer produces raw scores ("logits") that go through a sigmoid
//! (binary problems, cross-entropy loss) or a softmax (multi-class problems,
//! categorical cross-entropy loss). In both cases the error signal at the
//! output simplifies to `prediction − target`, which is where backprop starts.

use super::optim::{OptKind, OptState};
use super::{argmax, sigmoid, softmax};
use crate::engine::rng::Rng;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Sigmoid,
    Tanh,
    Relu,
    /// No activation (identity). A network using only this is still linear.
    Linear,
}

impl Activation {
    pub fn name(self) -> &'static str {
        match self {
            Activation::Sigmoid => "sigmoid",
            Activation::Tanh => "tanh",
            Activation::Relu => "ReLU",
            Activation::Linear => "linear",
        }
    }

    pub fn apply(self, z: f64) -> f64 {
        match self {
            Activation::Sigmoid => sigmoid(z),
            Activation::Tanh => z.tanh(),
            Activation::Relu => z.max(0.0),
            Activation::Linear => z,
        }
    }

    /// Derivative, expressed using the pre-activation `z` and output `a`.
    pub fn derivative(self, z: f64, a: f64) -> f64 {
        match self {
            Activation::Sigmoid => a * (1.0 - a),
            Activation::Tanh => 1.0 - a * a,
            Activation::Relu => (z > 0.0) as u8 as f64,
            Activation::Linear => 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputKind {
    /// One output unit, sigmoid + binary cross-entropy.
    Sigmoid,
    /// One output unit per class, softmax + categorical cross-entropy.
    Softmax,
}

#[derive(Debug, Clone)]
pub struct Layer {
    pub inputs: usize,
    pub outputs: usize,
    /// Weights in row-major order: `w[o * inputs + i]` connects input i to output o.
    pub w: Vec<f64>,
    pub b: Vec<f64>,
    pub act: Activation,
    opt_w: OptState,
    opt_b: OptState,
}

/// Everything computed during a forward pass, kept for backpropagation.
#[derive(Debug, Clone)]
pub struct Trace {
    /// Pre-activations of each layer.
    pub z: Vec<Vec<f64>>,
    /// `a[0]` is the input; `a[l + 1]` is the output of layer `l`.
    pub a: Vec<Vec<f64>>,
    /// Final probabilities.
    pub out: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct Grads {
    pub w: Vec<Vec<f64>>,
    pub b: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Copy)]
pub struct TrainConfig {
    pub lr: f64,
    pub l2: f64,
    /// Probability of dropping each hidden unit during training (0 = off).
    pub dropout: f64,
    pub optimizer: OptKind,
    pub beta: f64,
    /// Mini-batch size; 0 means use the whole dataset per update.
    pub batch: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig { lr: 0.1, l2: 0.0, dropout: 0.0, optimizer: OptKind::Sgd, beta: 0.9, batch: 0 }
    }
}

#[derive(Debug, Clone)]
pub struct Mlp {
    pub layers: Vec<Layer>,
    pub output: OutputKind,
}

const EPS: f64 = 1e-12;

impl Mlp {
    /// Build a network with the given layer sizes, e.g. `[2, 4, 1]`.
    pub fn new(sizes: &[usize], hidden: Activation, output: OutputKind, rng: &mut Rng) -> Self {
        let mut layers = Vec::new();
        for (l, pair) in sizes.windows(2).enumerate() {
            let (inputs, outputs) = (pair[0], pair[1]);
            let last = l == sizes.len() - 2;
            // Xavier/Glorot initialisation (He-style scaling for ReLU).
            let r = if hidden == Activation::Relu && !last {
                (6.0 / inputs as f64).sqrt()
            } else {
                (6.0 / (inputs + outputs) as f64).sqrt()
            };
            layers.push(Layer {
                inputs,
                outputs,
                w: (0..inputs * outputs).map(|_| rng.range(-r, r)).collect(),
                b: vec![0.0; outputs],
                act: if last { Activation::Linear } else { hidden },
                opt_w: OptState::new(inputs * outputs),
                opt_b: OptState::new(outputs),
            });
        }
        Mlp { layers, output }
    }

    pub fn parameter_count(&self) -> usize {
        self.layers.iter().map(|l| l.w.len() + l.b.len()).sum()
    }

    fn squash(&self, logits: &[f64]) -> Vec<f64> {
        match self.output {
            OutputKind::Sigmoid => logits.iter().map(|z| sigmoid(*z)).collect(),
            OutputKind::Softmax => softmax(logits),
        }
    }

    /// Forward pass keeping every intermediate value. `masks` optionally
    /// supplies a dropout mask (already scaled by 1/keep) per hidden layer.
    pub fn forward_trace(&self, x: &[f64], masks: Option<&[Vec<f64>]>) -> Trace {
        let mut a = vec![x.to_vec()];
        let mut z = Vec::with_capacity(self.layers.len());
        for (l, layer) in self.layers.iter().enumerate() {
            let prev = &a[l];
            let zl: Vec<f64> = (0..layer.outputs)
                .map(|o| {
                    let row = &layer.w[o * layer.inputs..(o + 1) * layer.inputs];
                    row.iter().zip(prev).map(|(w, x)| w * x).sum::<f64>() + layer.b[o]
                })
                .collect();
            let mut al: Vec<f64> = zl.iter().map(|v| layer.act.apply(*v)).collect();
            if let Some(m) = masks.and_then(|m| m.get(l)) {
                al.iter_mut().zip(m).for_each(|(a, m)| *a *= m);
            }
            z.push(zl);
            a.push(al);
        }
        let out = self.squash(a.last().unwrap());
        Trace { z, a, out }
    }

    /// Class probabilities for one input.
    pub fn forward(&self, x: &[f64]) -> Vec<f64> {
        self.forward_trace(x, None).out
    }

    /// Probability of class 1 (binary networks) or of the given class.
    pub fn prob_of(&self, x: &[f64], class: usize) -> f64 {
        let out = self.forward(x);
        match self.output {
            OutputKind::Sigmoid => {
                if class == 1 {
                    out[0]
                } else {
                    1.0 - out[0]
                }
            }
            OutputKind::Softmax => out[class],
        }
    }

    pub fn predict(&self, x: &[f64]) -> usize {
        let out = self.forward(x);
        match self.output {
            OutputKind::Sigmoid => (out[0] >= 0.5) as usize,
            OutputKind::Softmax => argmax(&out),
        }
    }

    fn target(&self, y: usize) -> Vec<f64> {
        match self.output {
            OutputKind::Sigmoid => vec![y as f64],
            OutputKind::Softmax => {
                let n = self.layers.last().map(|l| l.outputs).unwrap_or(1);
                (0..n).map(|c| (c == y) as u8 as f64).collect()
            }
        }
    }

    fn sample_loss(&self, out: &[f64], y: usize) -> f64 {
        match self.output {
            OutputKind::Sigmoid => {
                let p = out[0].clamp(EPS, 1.0 - EPS);
                if y == 1 { -p.ln() } else { -(1.0 - p).ln() }
            }
            OutputKind::Softmax => -out[y].clamp(EPS, 1.0).ln(),
        }
    }

    /// Mean cross-entropy loss over a dataset (without the L2 penalty).
    pub fn loss(&self, xs: &[Vec<f64>], ys: &[usize]) -> f64 {
        if xs.is_empty() {
            return 0.0;
        }
        xs.iter().zip(ys).map(|(x, y)| self.sample_loss(&self.forward(x), *y)).sum::<f64>() / xs.len() as f64
    }

    pub fn accuracy(&self, xs: &[Vec<f64>], ys: &[usize]) -> f64 {
        if xs.is_empty() {
            return 0.0;
        }
        xs.iter().zip(ys).filter(|(x, y)| self.predict(x) == **y).count() as f64 / xs.len() as f64
    }

    fn zero_grads(&self) -> Grads {
        Grads {
            w: self.layers.iter().map(|l| vec![0.0; l.w.len()]).collect(),
            b: self.layers.iter().map(|l| vec![0.0; l.b.len()]).collect(),
        }
    }

    /// Backpropagate one sample, adding `scale ×` its gradients into `grads`.
    fn backprop_into(&self, trace: &Trace, y: usize, masks: Option<&[Vec<f64>]>, scale: f64, grads: &mut Grads) {
        // Output error: for sigmoid+BCE and softmax+CE, δ = prediction − target.
        let target = self.target(y);
        let mut delta: Vec<f64> = trace.out.iter().zip(&target).map(|(p, t)| p - t).collect();
        for l in (0..self.layers.len()).rev() {
            let layer = &self.layers[l];
            let input = &trace.a[l];
            for o in 0..layer.outputs {
                grads.b[l][o] += scale * delta[o];
                let row = &mut grads.w[l][o * layer.inputs..(o + 1) * layer.inputs];
                for (g, x) in row.iter_mut().zip(input) {
                    *g += scale * delta[o] * x;
                }
            }
            if l > 0 {
                // Chain rule: push the error back through the weights, then
                // through the previous layer's activation function.
                let prev = &self.layers[l - 1];
                let mut next = vec![0.0; layer.inputs];
                for (i, n) in next.iter_mut().enumerate() {
                    let back: f64 = (0..layer.outputs).map(|o| layer.w[o * layer.inputs + i] * delta[o]).sum();
                    let mask = masks.and_then(|m| m.get(l - 1)).map(|m| m[i]).unwrap_or(1.0);
                    let raw_a = prev.act.apply(trace.z[l - 1][i]);
                    *n = back * prev.act.derivative(trace.z[l - 1][i], raw_a) * mask;
                }
                delta = next;
            }
        }
    }

    fn dropout_masks(&self, p: f64, rng: &mut Rng) -> Option<Vec<Vec<f64>>> {
        if p <= 0.0 || self.layers.len() < 2 {
            return None;
        }
        let keep = (1.0 - p).max(0.05);
        Some(
            self.layers[..self.layers.len() - 1]
                .iter()
                .map(|l| (0..l.outputs).map(|_| if rng.uniform() < keep { 1.0 / keep } else { 0.0 }).collect())
                .collect(),
        )
    }

    /// Mean gradients of the loss over a batch (plus L2 weight decay).
    pub fn gradients(&self, xs: &[Vec<f64>], ys: &[usize], l2: f64, dropout: f64, rng: &mut Rng) -> Grads {
        let mut grads = self.zero_grads();
        let scale = 1.0 / xs.len().max(1) as f64;
        for (x, y) in xs.iter().zip(ys) {
            let masks = self.dropout_masks(dropout, rng);
            let trace = self.forward_trace(x, masks.as_deref());
            self.backprop_into(&trace, *y, masks.as_deref(), scale, &mut grads);
        }
        if l2 > 0.0 {
            for (g, layer) in grads.w.iter_mut().zip(&self.layers) {
                g.iter_mut().zip(&layer.w).for_each(|(g, w)| *g += l2 * w);
            }
        }
        grads
    }

    /// Apply one optimiser step using precomputed gradients.
    pub fn apply(&mut self, grads: &Grads, cfg: &TrainConfig) {
        for (l, layer) in self.layers.iter_mut().enumerate() {
            layer.opt_w.step(cfg.optimizer, &mut layer.w, &grads.w[l], cfg.lr, cfg.beta);
            layer.opt_b.step(cfg.optimizer, &mut layer.b, &grads.b[l], cfg.lr, cfg.beta);
        }
    }

    /// One pass over the data in shuffled mini-batches.
    pub fn train_epoch(&mut self, xs: &[Vec<f64>], ys: &[usize], cfg: &TrainConfig, rng: &mut Rng) {
        let n = xs.len();
        if n == 0 {
            return;
        }
        let batch = if cfg.batch == 0 { n } else { cfg.batch.min(n) };
        let mut order: Vec<usize> = (0..n).collect();
        if batch < n {
            rng.shuffle(&mut order);
        }
        for chunk in order.chunks(batch) {
            let bx: Vec<Vec<f64>> = chunk.iter().map(|i| xs[*i].clone()).collect();
            let by: Vec<usize> = chunk.iter().map(|i| ys[*i]).collect();
            let grads = self.gradients(&bx, &by, cfg.l2, cfg.dropout, rng);
            self.apply(&grads, cfg);
        }
    }

    /// True if any parameter has become NaN or infinite (training blew up).
    pub fn diverged(&self) -> bool {
        self.layers.iter().any(|l| l.w.iter().chain(&l.b).any(|v| !v.is_finite()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::data;

    #[test]
    fn activation_derivatives_match_numerical() {
        for act in [Activation::Sigmoid, Activation::Tanh, Activation::Relu, Activation::Linear] {
            for z in [-2.0, -0.5, 0.3, 1.7] {
                let h = 1e-6;
                let numeric = (act.apply(z + h) - act.apply(z - h)) / (2.0 * h);
                let analytic = act.derivative(z, act.apply(z));
                assert!((numeric - analytic).abs() < 1e-6, "{act:?} at {z}");
            }
        }
    }

    #[test]
    fn forward_pass_by_hand() {
        let mut rng = Rng::new(1);
        let mut net = Mlp::new(&[2, 2, 1], Activation::Sigmoid, OutputKind::Sigmoid, &mut rng);
        net.layers[0].w = vec![0.5, -0.5, 1.0, 1.0];
        net.layers[0].b = vec![0.0, -1.0];
        net.layers[1].w = vec![2.0, -1.0];
        net.layers[1].b = vec![0.5];
        let t = net.forward_trace(&[1.0, 0.0], None);
        let (h1, h2) = (sigmoid(0.5), sigmoid(0.0));
        assert!((t.a[1][0] - h1).abs() < 1e-12 && (t.a[1][1] - h2).abs() < 1e-12);
        let z_out = 2.0 * h1 - h2 + 0.5;
        assert!((t.z[1][0] - z_out).abs() < 1e-12);
        assert!((t.out[0] - sigmoid(z_out)).abs() < 1e-12);
        assert_eq!(net.parameter_count(), 9);
    }

    fn numeric_gradient_check(net: &Mlp, xs: &[Vec<f64>], ys: &[usize]) {
        let mut rng = Rng::new(0);
        let grads = net.gradients(xs, ys, 0.0, 0.0, &mut rng);
        let h = 1e-6;
        for l in 0..net.layers.len() {
            for k in 0..net.layers[l].w.len() {
                let (mut up, mut down) = (net.clone(), net.clone());
                up.layers[l].w[k] += h;
                down.layers[l].w[k] -= h;
                let numeric = (up.loss(xs, ys) - down.loss(xs, ys)) / (2.0 * h);
                assert!((numeric - grads.w[l][k]).abs() < 1e-6, "layer {l} w[{k}]: {numeric} vs {}", grads.w[l][k]);
            }
            for k in 0..net.layers[l].b.len() {
                let (mut up, mut down) = (net.clone(), net.clone());
                up.layers[l].b[k] += h;
                down.layers[l].b[k] -= h;
                let numeric = (up.loss(xs, ys) - down.loss(xs, ys)) / (2.0 * h);
                assert!((numeric - grads.b[l][k]).abs() < 1e-6, "layer {l} b[{k}]");
            }
        }
    }

    #[test]
    fn backprop_matches_numerical_gradients_binary() {
        let mut rng = Rng::new(11);
        let d = data::circles(12, 0.05, &mut rng);
        for act in [Activation::Tanh, Activation::Sigmoid, Activation::Relu] {
            let mut net = Mlp::new(&[2, 5, 3, 1], act, OutputKind::Sigmoid, &mut rng);
            // non-zero biases keep ReLU units away from the kink at z = 0
            net.layers.iter_mut().for_each(|l| l.b.iter_mut().for_each(|b| *b = 0.1));
            numeric_gradient_check(&net, &d.x, &d.y);
        }
    }

    #[test]
    fn backprop_matches_numerical_gradients_softmax() {
        let mut rng = Rng::new(12);
        let d = data::patterns(3, 0.2, &mut rng);
        let net = Mlp::new(&[9, 6, 4], Activation::Tanh, OutputKind::Softmax, &mut rng);
        numeric_gradient_check(&net, &d.x, &d.y);
    }

    #[test]
    fn l2_adds_lambda_times_weight() {
        let mut rng = Rng::new(13);
        let d = data::xor4();
        let net = Mlp::new(&[2, 3, 1], Activation::Tanh, OutputKind::Sigmoid, &mut rng);
        let plain = net.gradients(&d.x, &d.y, 0.0, 0.0, &mut rng);
        let decayed = net.gradients(&d.x, &d.y, 0.1, 0.0, &mut rng);
        for l in 0..2 {
            for k in 0..net.layers[l].w.len() {
                assert!((decayed.w[l][k] - plain.w[l][k] - 0.1 * net.layers[l].w[k]).abs() < 1e-12);
            }
            assert_eq!(plain.b[l], decayed.b[l]);
        }
    }

    fn train_xor(optimizer: OptKind, lr: f64, epochs: usize, seed: u64) -> (f64, f64) {
        let mut rng = Rng::new(seed);
        let d = data::xor4();
        let mut net = Mlp::new(&[2, 4, 1], Activation::Tanh, OutputKind::Sigmoid, &mut rng);
        let cfg = TrainConfig { lr, optimizer, ..Default::default() };
        for _ in 0..epochs {
            net.train_epoch(&d.x, &d.y, &cfg, &mut rng);
        }
        (net.loss(&d.x, &d.y), net.accuracy(&d.x, &d.y))
    }

    #[test]
    fn solves_xor_with_every_optimiser() {
        for (opt, lr, epochs) in [(OptKind::Sgd, 0.5, 4000), (OptKind::Momentum, 0.1, 2000), (OptKind::Adam, 0.05, 1000)] {
            let (loss, acc) = train_xor(opt, lr, epochs, 21);
            assert_eq!(acc, 1.0, "{opt:?} accuracy");
            assert!(loss < 0.05, "{opt:?} loss {loss}");
        }
    }

    #[test]
    fn a_linear_network_cannot_solve_xor() {
        let mut rng = Rng::new(22);
        let d = data::xor4();
        let mut net = Mlp::new(&[2, 4, 1], Activation::Linear, OutputKind::Sigmoid, &mut rng);
        let cfg = TrainConfig { lr: 0.05, optimizer: OptKind::Adam, ..Default::default() };
        for _ in 0..1500 {
            net.train_epoch(&d.x, &d.y, &cfg, &mut rng);
        }
        assert!(net.accuracy(&d.x, &d.y) < 1.0);
        assert!(net.loss(&d.x, &d.y) > 0.6);
    }

    #[test]
    fn classifies_circles_and_patterns() {
        let mut rng = Rng::new(23);
        let (train, test) = data::circles(240, 0.06, &mut rng).split(0.25, &mut rng);
        let mut net = Mlp::new(&[2, 8, 1], Activation::Tanh, OutputKind::Sigmoid, &mut rng);
        let cfg = TrainConfig { lr: 0.03, optimizer: OptKind::Adam, batch: 32, ..Default::default() };
        for _ in 0..300 {
            net.train_epoch(&train.x, &train.y, &cfg, &mut rng);
        }
        assert!(net.accuracy(&test.x, &test.y) >= 0.95, "circles {}", net.accuracy(&test.x, &test.y));

        let (train, test) = data::patterns(60, 0.2, &mut rng).split(0.25, &mut rng);
        let mut net = Mlp::new(&[9, 8, 4], Activation::Relu, OutputKind::Softmax, &mut rng);
        for _ in 0..200 {
            net.train_epoch(&train.x, &train.y, &cfg, &mut rng);
        }
        assert!(net.accuracy(&test.x, &test.y) >= 0.95, "patterns {}", net.accuracy(&test.x, &test.y));
        let probs = net.forward(&test.x[0]);
        assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn dropout_masks_are_scaled_and_training_still_learns() {
        let mut rng = Rng::new(24);
        let net = Mlp::new(&[2, 50, 1], Activation::Tanh, OutputKind::Sigmoid, &mut rng);
        let masks = net.dropout_masks(0.5, &mut rng).unwrap();
        assert_eq!(masks.len(), 1);
        assert!(masks[0].iter().all(|m| *m == 0.0 || (*m - 2.0).abs() < 1e-12));
        let kept = masks[0].iter().filter(|m| **m > 0.0).count();
        assert!((10..=40).contains(&kept));
        assert!(net.dropout_masks(0.0, &mut rng).is_none());

        let (train, _) = data::two_blobs(60, 4.0, 0.7, &mut rng).split(0.0, &mut rng);
        let mut net = Mlp::new(&[2, 8, 1], Activation::Tanh, OutputKind::Sigmoid, &mut rng);
        let cfg = TrainConfig { lr: 0.05, optimizer: OptKind::Adam, dropout: 0.3, ..Default::default() };
        for _ in 0..200 {
            net.train_epoch(&train.x, &train.y, &cfg, &mut rng);
        }
        assert!(net.accuracy(&train.x, &train.y) > 0.95);
        assert!(!net.diverged());
    }
}
