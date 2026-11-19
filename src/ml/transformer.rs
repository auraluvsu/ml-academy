//! A minimal transformer block, written out by hand and trained from
//! scratch on a toy task (reversing a short sequence of tokens).
//!
//! ```text
//!   tokens ──► embedding + position ──► H0
//!   H0 ──► single-head self-attention ──► + H0 ──► H1          (residual)
//!   H1 ──► ReLU MLP, position by position ──► + H1 ──► H2      (residual)
//!   H2 ──► linear readout ──► softmax over the vocabulary, per position
//! ```
//!
//! Attention: Q = H0·Wq, K = H0·Wk, V = H0·Wv, A = softmax(Q·Kᵀ/√d) row by
//! row, output (A·V)·Wo. A real block also has layer normalisation and
//! several heads; they are left out to keep the backward pass readable.
//! Every gradient is checked against numerical differentiation in the tests.

use crate::engine::rng::Rng;

/// Shapes of the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dims {
    /// Tokens in the vocabulary.
    pub vocab: usize,
    /// Positions in a sequence.
    pub len: usize,
    /// Width of each token's vector.
    pub d: usize,
    /// Width of the MLP's hidden layer.
    pub hidden: usize,
}

/// Where each parameter block lives in the flat parameter vector.
#[derive(Debug, Clone, Copy)]
struct Layout {
    emb: usize,
    pos: usize,
    wq: usize,
    wk: usize,
    wv: usize,
    wo: usize,
    w1: usize,
    b1: usize,
    w2: usize,
    b2: usize,
    wout: usize,
    bout: usize,
    total: usize,
}

impl Layout {
    fn of(m: Dims) -> Layout {
        let mut at = 0;
        let mut take = |n: usize| {
            let start = at;
            at += n;
            start
        };
        let (v, n, d, h) = (m.vocab, m.len, m.d, m.hidden);
        let emb = take(v * d);
        let pos = take(n * d);
        let (wq, wk, wv, wo) = (take(d * d), take(d * d), take(d * d), take(d * d));
        let (w1, b1, w2, b2) = (take(d * h), take(h), take(h * d), take(d));
        let (wout, bout) = (take(d * v), take(v));
        Layout { emb, pos, wq, wk, wv, wo, w1, b1, w2, b2, wout, bout, total: at }
    }
}

/// `a` (r × k) times `b` (k × c), all row-major.
fn matmul(a: &[f64], b: &[f64], r: usize, k: usize, c: usize) -> Vec<f64> {
    let mut out = vec![0.0; r * c];
    for i in 0..r {
        for t in 0..k {
            let x = a[i * k + t];
            if x != 0.0 {
                for j in 0..c {
                    out[i * c + j] += x * b[t * c + j];
                }
            }
        }
    }
    out
}

fn transpose(a: &[f64], r: usize, c: usize) -> Vec<f64> {
    let mut out = vec![0.0; r * c];
    for i in 0..r {
        for j in 0..c {
            out[j * r + i] = a[i * c + j];
        }
    }
    out
}

fn add_into(acc: &mut [f64], x: &[f64]) {
    for (a, b) in acc.iter_mut().zip(x) {
        *a += b;
    }
}

fn softmax_rows(s: &[f64], r: usize, c: usize) -> Vec<f64> {
    s.chunks(c).take(r).flat_map(super::softmax).collect()
}

/// Everything the forward pass computes, kept for the backward pass.
#[derive(Debug, Clone)]
pub struct Trace {
    h0: Vec<f64>,
    q: Vec<f64>,
    k: Vec<f64>,
    v: Vec<f64>,
    /// Attention weights: row i says how much position i attends to each position.
    pub attention: Vec<f64>,
    z: Vec<f64>,
    h1: Vec<f64>,
    pre: Vec<f64>,
    m1: Vec<f64>,
    h2: Vec<f64>,
    /// Probabilities over the vocabulary, one row per position.
    pub probs: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct Transformer {
    pub dims: Dims,
    pub params: Vec<f64>,
    layout: Layout,
    // Adam state
    m: Vec<f64>,
    v: Vec<f64>,
    step: u32,
}

impl Transformer {
    pub fn new(dims: Dims, rng: &mut Rng) -> Transformer {
        let layout = Layout::of(dims);
        let mut params = vec![0.0; layout.total];
        // each weight matrix scaled by 1/sqrt(fan-in), so signals keep their size
        let mut fill = |start: usize, len: usize, fan_in: usize| {
            let scale = 1.0 / (fan_in as f64).sqrt();
            for p in &mut params[start..start + len] {
                *p = rng.normal() * scale;
            }
        };
        let Dims { vocab: v, len: n, d, hidden: h } = dims;
        fill(layout.emb, v * d, 1);
        fill(layout.pos, n * d, 1);
        for w in [layout.wq, layout.wk, layout.wv, layout.wo] {
            fill(w, d * d, d);
        }
        fill(layout.w1, d * h, d);
        fill(layout.w2, h * d, h);
        fill(layout.wout, d * v, d);
        let total = layout.total;
        Transformer { dims, params, layout, m: vec![0.0; total], v: vec![0.0; total], step: 0 }
    }

    pub fn parameter_count(&self) -> usize {
        self.layout.total
    }

    fn block(&self, start: usize, len: usize) -> &[f64] {
        &self.params[start..start + len]
    }

    pub fn forward(&self, tokens: &[usize]) -> Trace {
        let Dims { len: n, d, hidden: h, vocab } = self.dims;
        let l = self.layout;
        let mut h0 = vec![0.0; n * d];
        for (i, &t) in tokens.iter().enumerate().take(n) {
            for j in 0..d {
                h0[i * d + j] = self.params[l.emb + t * d + j] + self.params[l.pos + i * d + j];
            }
        }
        let q = matmul(&h0, self.block(l.wq, d * d), n, d, d);
        let k = matmul(&h0, self.block(l.wk, d * d), n, d, d);
        let v = matmul(&h0, self.block(l.wv, d * d), n, d, d);
        let scale = 1.0 / (d as f64).sqrt();
        let scores: Vec<f64> = matmul(&q, &transpose(&k, n, d), n, d, n).iter().map(|s| s * scale).collect();
        let attention = softmax_rows(&scores, n, n);
        let z = matmul(&attention, &v, n, n, d);
        let mut h1 = matmul(&z, self.block(l.wo, d * d), n, d, d);
        add_into(&mut h1, &h0);
        let mut pre = matmul(&h1, self.block(l.w1, d * h), n, d, h);
        for (i, p) in pre.iter_mut().enumerate() {
            *p += self.params[l.b1 + i % h];
        }
        let m1: Vec<f64> = pre.iter().map(|p| p.max(0.0)).collect();
        let mut h2 = matmul(&m1, self.block(l.w2, h * d), n, h, d);
        for (i, x) in h2.iter_mut().enumerate() {
            *x += self.params[l.b2 + i % d] + h1[i];
        }
        let mut logits = matmul(&h2, self.block(l.wout, d * vocab), n, d, vocab);
        for (i, x) in logits.iter_mut().enumerate() {
            *x += self.params[l.bout + i % vocab];
        }
        let probs = softmax_rows(&logits, n, vocab);
        Trace { h0, q, k, v, attention, z, h1, pre, m1, h2, probs }
    }

    /// The most likely token at each position.
    pub fn predict(&self, tokens: &[usize]) -> Vec<usize> {
        self.forward(tokens).probs.chunks(self.dims.vocab).map(super::argmax).collect()
    }

    /// Mean cross-entropy over the positions of a batch.
    pub fn loss(&self, batch: &[(Vec<usize>, Vec<usize>)]) -> f64 {
        let (n, v) = (self.dims.len, self.dims.vocab);
        let total: f64 = batch
            .iter()
            .map(|(x, y)| {
                let t = self.forward(x);
                (0..n).map(|i| -t.probs[i * v + y[i]].max(1e-300).ln()).sum::<f64>()
            })
            .sum();
        total / (batch.len() * n).max(1) as f64
    }

    /// The gradient of `loss` with respect to every parameter.
    pub fn gradient(&self, batch: &[(Vec<usize>, Vec<usize>)]) -> Vec<f64> {
        let Dims { vocab, len: n, d, hidden: h } = self.dims;
        let l = self.layout;
        let mut g = vec![0.0; l.total];
        let norm = (batch.len() * n).max(1) as f64;
        let scale = 1.0 / (d as f64).sqrt();
        for (x, y) in batch {
            let t = self.forward(x);
            // softmax with cross-entropy: probabilities minus the one-hot target
            let mut dlogits = t.probs.clone();
            for i in 0..n {
                dlogits[i * vocab + y[i]] -= 1.0;
            }
            dlogits.iter_mut().for_each(|v| *v /= norm);
            add_into(&mut g[l.wout..l.wout + d * vocab], &matmul(&transpose(&t.h2, n, d), &dlogits, d, n, vocab));
            for (i, dv) in dlogits.iter().enumerate() {
                g[l.bout + i % vocab] += dv;
            }
            let dh2 = matmul(&dlogits, &transpose(self.block(l.wout, d * vocab), d, vocab), n, vocab, d);
            // MLP with its residual
            add_into(&mut g[l.w2..l.w2 + h * d], &matmul(&transpose(&t.m1, n, h), &dh2, h, n, d));
            for (i, dv) in dh2.iter().enumerate() {
                g[l.b2 + i % d] += dv;
            }
            let dm1 = matmul(&dh2, &transpose(self.block(l.w2, h * d), h, d), n, d, h);
            let dpre: Vec<f64> = dm1.iter().zip(&t.pre).map(|(g, p)| if *p > 0.0 { *g } else { 0.0 }).collect();
            add_into(&mut g[l.w1..l.w1 + d * h], &matmul(&transpose(&t.h1, n, d), &dpre, d, n, h));
            for (i, dv) in dpre.iter().enumerate() {
                g[l.b1 + i % h] += dv;
            }
            let mut dh1 = dh2.clone();
            add_into(&mut dh1, &matmul(&dpre, &transpose(self.block(l.w1, d * h), d, h), n, h, d));
            // attention with its residual
            add_into(&mut g[l.wo..l.wo + d * d], &matmul(&transpose(&t.z, n, d), &dh1, d, n, d));
            let dz = matmul(&dh1, &transpose(self.block(l.wo, d * d), d, d), n, d, d);
            let da = matmul(&dz, &transpose(&t.v, n, d), n, d, n);
            let dv = matmul(&transpose(&t.attention, n, n), &dz, n, n, d);
            // softmax, row by row: dS = A ⊙ (dA − rowsum(dA ⊙ A))
            let mut ds = vec![0.0; n * n];
            for i in 0..n {
                let row = i * n..(i + 1) * n;
                let dot: f64 = t.attention[row.clone()].iter().zip(&da[row.clone()]).map(|(a, g)| a * g).sum();
                for j in row {
                    ds[j] = t.attention[j] * (da[j] - dot) * scale;
                }
            }
            let dq = matmul(&ds, &t.k, n, n, d);
            let dk = matmul(&transpose(&ds, n, n), &t.q, n, n, d);
            let h0t = transpose(&t.h0, n, d);
            add_into(&mut g[l.wq..l.wq + d * d], &matmul(&h0t, &dq, d, n, d));
            add_into(&mut g[l.wk..l.wk + d * d], &matmul(&h0t, &dk, d, n, d));
            add_into(&mut g[l.wv..l.wv + d * d], &matmul(&h0t, &dv, d, n, d));
            let mut dh0 = dh1;
            for (dpart, w) in [(&dq, l.wq), (&dk, l.wk), (&dv, l.wv)] {
                add_into(&mut dh0, &matmul(dpart, &transpose(self.block(w, d * d), d, d), n, d, d));
            }
            // into the embeddings
            for (i, &tok) in x.iter().enumerate().take(n) {
                for j in 0..d {
                    g[l.emb + tok * d + j] += dh0[i * d + j];
                    g[l.pos + i * d + j] += dh0[i * d + j];
                }
            }
        }
        g
    }

    /// One Adam step on a batch. Returns the batch's loss before the step.
    pub fn train_step(&mut self, batch: &[(Vec<usize>, Vec<usize>)], rate: f64) -> f64 {
        let loss = self.loss(batch);
        let g = self.gradient(batch);
        let (b1, b2, eps): (f64, f64, f64) = (0.9, 0.999, 1e-8);
        self.step += 1;
        let (c1, c2) = (1.0 - b1.powi(self.step as i32), 1.0 - b2.powi(self.step as i32));
        for i in 0..self.params.len() {
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g[i];
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g[i] * g[i];
            self.params[i] -= rate * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + eps);
        }
        loss
    }
}

/// A batch of the toy task: random sequences and the same sequences reversed.
pub fn reversal_batch(dims: Dims, size: usize, rng: &mut Rng) -> Vec<(Vec<usize>, Vec<usize>)> {
    (0..size)
        .map(|_| {
            let x: Vec<usize> = (0..dims.len).map(|_| rng.below(dims.vocab)).collect();
            let y = x.iter().rev().copied().collect();
            (x, y)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_gradient_matches_numerical_differentiation() {
        let dims = Dims { vocab: 3, len: 3, d: 4, hidden: 5 };
        let mut rng = Rng::new(11);
        let mut model = Transformer::new(dims, &mut rng);
        // non-zero biases, so their gradients are exercised too
        for p in model.params.iter_mut() {
            *p += 0.05 * rng.normal();
        }
        let batch = reversal_batch(dims, 3, &mut rng);
        let analytic = model.gradient(&batch);
        let h = 1e-6;
        let mut worst: f64 = 0.0;
        for i in 0..model.params.len() {
            let keep = model.params[i];
            model.params[i] = keep + h;
            let up = model.loss(&batch);
            model.params[i] = keep - h;
            let down = model.loss(&batch);
            model.params[i] = keep;
            let numeric = (up - down) / (2.0 * h);
            let err = (numeric - analytic[i]).abs() / (numeric.abs() + analytic[i].abs()).max(1e-6);
            worst = worst.max(err);
            assert!(err < 1e-4, "parameter {i}: numeric {numeric:e} analytic {:e}", analytic[i]);
        }
        assert!(worst < 1e-4);
        assert_eq!(model.parameter_count(), 3 * 4 + 3 * 4 + 4 * 16 + 4 * 5 + 5 + 5 * 4 + 4 + 4 * 3 + 3);
    }

    #[test]
    fn attention_rows_are_probability_distributions() {
        let dims = Dims { vocab: 5, len: 4, d: 8, hidden: 16 };
        let model = Transformer::new(dims, &mut Rng::new(2));
        let t = model.forward(&[0, 3, 1, 4]);
        for row in t.attention.chunks(4) {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(row.iter().all(|a| *a >= 0.0));
        }
        for row in t.probs.chunks(5) {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn learns_to_reverse_sequences_by_attending_to_the_mirror_position() {
        let dims = Dims { vocab: 5, len: 4, d: 8, hidden: 16 };
        let mut rng = Rng::new(7);
        let mut model = Transformer::new(dims, &mut rng);
        let first = model.loss(&reversal_batch(dims, 64, &mut Rng::new(99)));
        for _ in 0..500 {
            let batch = reversal_batch(dims, 16, &mut rng);
            model.train_step(&batch, 0.02);
        }
        let test = reversal_batch(dims, 200, &mut Rng::new(1234));
        assert!(model.loss(&test) < first / 10.0, "loss {} from {first}", model.loss(&test));
        let right = test.iter().filter(|(x, y)| model.predict(x) == *y).count();
        assert!(right as f64 / 200.0 > 0.95, "{right}/200 sequences reversed");
        // position i looks mostly at position 3 - i
        let t = model.forward(&[1, 2, 3, 4]);
        for i in 0..4 {
            let row = &t.attention[i * 4..(i + 1) * 4];
            assert_eq!(super::super::argmax(row), 3 - i, "position {i} attends to {row:?}");
        }
    }
}
