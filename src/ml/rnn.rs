//! A recurrent neural network and backpropagation through time.
//!
//! ```text
//!   h_t = tanh(W·h_{t-1} + U·x_t + b)          one step, the same weights every time
//!   y   = V·h_T + c                            read out after the last step
//! ```
//!
//! Gradients flow backwards through every step, multiplied each time by
//! W and the tanh slope. Over long sequences that product usually shrinks
//! towards zero (vanishing gradients) or, with large weights, explodes,
//! which is why plain RNNs struggle to learn long-range dependencies.

use crate::engine::rng::Rng;

#[derive(Debug, Clone, PartialEq)]
pub struct Rnn {
    /// hidden x hidden
    pub w: Vec<Vec<f64>>,
    /// hidden x input
    pub u: Vec<Vec<f64>>,
    pub b: Vec<f64>,
    /// output weights (one output)
    pub v: Vec<f64>,
    pub c: f64,
}

fn matvec(m: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    m.iter().map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

/// Gradients of the loss with respect to every weight.
#[derive(Debug, Clone)]
pub struct RnnGrads {
    pub w: Vec<Vec<f64>>,
    pub u: Vec<Vec<f64>>,
    pub b: Vec<f64>,
    pub v: Vec<f64>,
    pub c: f64,
    /// |dL/dh_t| for each step t, oldest first: how much signal reaches
    /// each step from the loss.
    pub hidden_norms: Vec<f64>,
}

impl Rnn {
    pub fn new(input: usize, hidden: usize, scale: f64, rng: &mut Rng) -> Rnn {
        let mut m = |r: usize, c: usize| -> Vec<Vec<f64>> {
            (0..r).map(|_| (0..c).map(|_| rng.normal() * scale / (c as f64).sqrt()).collect()).collect()
        };
        let (w, u) = (m(hidden, hidden), m(hidden, input));
        let v = m(1, hidden).remove(0);
        Rnn { w, u, b: vec![0.0; hidden], v, c: 0.0 }
    }

    /// The hidden states h_0 (zeros) to h_T.
    pub fn states(&self, xs: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let mut hs = vec![vec![0.0; self.b.len()]];
        for x in xs {
            let prev = hs.last().unwrap();
            let pre = matvec(&self.w, prev)
                .iter()
                .zip(matvec(&self.u, x))
                .zip(&self.b)
                .map(|((a, b), c)| a + b + c)
                .collect::<Vec<f64>>();
            hs.push(pre.iter().map(|p| p.tanh()).collect());
        }
        hs
    }

    pub fn predict(&self, xs: &[Vec<f64>]) -> f64 {
        let hs = self.states(xs);
        self.v.iter().zip(hs.last().unwrap()).map(|(a, b)| a * b).sum::<f64>() + self.c
    }

    /// Squared error against `target`.
    pub fn loss(&self, xs: &[Vec<f64>], target: f64) -> f64 {
        (self.predict(xs) - target).powi(2)
    }

    /// Backpropagation through time.
    pub fn gradients(&self, xs: &[Vec<f64>], target: f64) -> RnnGrads {
        let hs = self.states(xs);
        let n = self.b.len();
        let last = hs.last().unwrap();
        let dy = 2.0 * (self.predict(xs) - target);
        let mut g = RnnGrads {
            w: vec![vec![0.0; n]; n],
            u: vec![vec![0.0; self.u[0].len()]; n],
            b: vec![0.0; n],
            v: last.iter().map(|h| dy * h).collect(),
            c: dy,
            hidden_norms: vec![0.0; xs.len()],
        };
        let mut dh: Vec<f64> = self.v.iter().map(|v| dy * v).collect();
        for t in (0..xs.len()).rev() {
            g.hidden_norms[t] = dh.iter().map(|d| d * d).sum::<f64>().sqrt();
            // through tanh: h = tanh(pre), dh/dpre = 1 - h^2
            let dpre: Vec<f64> = dh.iter().zip(&hs[t + 1]).map(|(d, h)| d * (1.0 - h * h)).collect();
            for i in 0..n {
                g.b[i] += dpre[i];
                for j in 0..n {
                    g.w[i][j] += dpre[i] * hs[t][j];
                }
                for (j, x) in xs[t].iter().enumerate() {
                    g.u[i][j] += dpre[i] * x;
                }
            }
            // to the previous hidden state: multiplied by W transposed
            dh = (0..n).map(|j| (0..n).map(|i| self.w[i][j] * dpre[i]).sum()).collect();
        }
        g
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sequence(len: usize, rng: &mut Rng) -> Vec<Vec<f64>> {
        (0..len).map(|_| vec![rng.normal(), rng.normal()]).collect()
    }

    #[test]
    fn backpropagation_through_time_matches_numerical_differentiation() {
        let mut rng = Rng::new(21);
        let rnn = Rnn::new(2, 3, 1.0, &mut rng);
        let rnn = Rnn { b: vec![0.1, -0.2, 0.05], c: 0.3, ..rnn };
        let xs = sequence(6, &mut rng);
        let target = 0.7;
        let g = rnn.gradients(&xs, target);
        let h = 1e-6;
        let check = |numeric: f64, analytic: f64, what: &str| {
            assert!((numeric - analytic).abs() < 1e-6 * (1.0 + analytic.abs()), "{what}: {numeric} vs {analytic}");
        };
        for i in 0..3 {
            for j in 0..3 {
                let (mut up, mut down) = (rnn.clone(), rnn.clone());
                up.w[i][j] += h;
                down.w[i][j] -= h;
                check((up.loss(&xs, target) - down.loss(&xs, target)) / (2.0 * h), g.w[i][j], "W");
            }
            for j in 0..2 {
                let (mut up, mut down) = (rnn.clone(), rnn.clone());
                up.u[i][j] += h;
                down.u[i][j] -= h;
                check((up.loss(&xs, target) - down.loss(&xs, target)) / (2.0 * h), g.u[i][j], "U");
            }
            let (mut up, mut down) = (rnn.clone(), rnn.clone());
            up.b[i] += h;
            down.b[i] -= h;
            check((up.loss(&xs, target) - down.loss(&xs, target)) / (2.0 * h), g.b[i], "b");
            let (mut up, mut down) = (rnn.clone(), rnn.clone());
            up.v[i] += h;
            down.v[i] -= h;
            check((up.loss(&xs, target) - down.loss(&xs, target)) / (2.0 * h), g.v[i], "V");
        }
    }

    #[test]
    fn gradients_vanish_over_long_sequences() {
        let mut rng = Rng::new(5);
        let rnn = Rnn::new(2, 8, 0.8, &mut rng);
        let xs = sequence(40, &mut rng);
        let norms = rnn.gradients(&xs, 1.0).hidden_norms;
        let (first, last) = (norms[0], norms[39]);
        assert!(first < last * 1e-3, "the signal reaching step 1 ({first:e}) is a tiny fraction of that at step 40 ({last:e})");
    }

    #[test]
    fn large_recurrent_weights_make_gradients_explode() {
        let mut rng = Rng::new(5);
        // big weights keep tanh saturated in some units and amplify in others; use small inputs
        let rnn = Rnn::new(2, 8, 4.0, &mut rng);
        let xs: Vec<Vec<f64>> = (0..15).map(|_| vec![1e-4, -1e-4]).collect();
        let norms = rnn.gradients(&xs, 1.0).hidden_norms;
        assert!(norms[0] > norms[14] * 10.0, "earlier steps get a larger gradient: {:?}", (norms[0], norms[14]));
    }
}
