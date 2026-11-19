//! Weight initialisation, and batch normalisation.
//!
//! Start a deep network with weights that are too big and the signal grows
//! layer by layer until it overflows; too small and it fades to nothing.
//! Scaling the random weights by the layer's fan-in keeps the signal's size
//! steady. Batch normalisation goes further and re-centres and re-scales
//! each feature inside the network, batch by batch.

use crate::engine::rng::Rng;

/// How to scale random initial weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Init {
    /// Standard normal, unscaled: too big for wide layers.
    Unscaled,
    /// Xavier/Glorot: variance 1/fan_in, for tanh and sigmoid layers.
    Xavier,
    /// He: variance 2/fan_in, for ReLU layers (which zero half their inputs).
    He,
}

impl Init {
    pub fn std(self, fan_in: usize) -> f64 {
        match self {
            Init::Unscaled => 1.0,
            Init::Xavier => (1.0 / fan_in as f64).sqrt(),
            Init::He => (2.0 / fan_in as f64).sqrt(),
        }
    }

    /// A `rows` x `cols` weight matrix (row-major), fan-in `cols`.
    pub fn matrix(self, rows: usize, cols: usize, rng: &mut Rng) -> Vec<Vec<f64>> {
        let s = self.std(cols);
        (0..rows).map(|_| (0..cols).map(|_| rng.normal() * s).collect()).collect()
    }
}

/// The root-mean-square of the activations after each of `layers` ReLU
/// layers of width `width`, for a standard-normal input.
pub fn signal_through_relu_layers(init: Init, layers: usize, width: usize, rng: &mut Rng) -> Vec<f64> {
    let mut x: Vec<f64> = (0..width).map(|_| rng.normal()).collect();
    let mut sizes = Vec::new();
    for _ in 0..layers {
        let w = init.matrix(width, width, rng);
        x = w.iter().map(|row| row.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>().max(0.0)).collect();
        sizes.push((x.iter().map(|v| v * v).sum::<f64>() / width as f64).sqrt());
    }
    sizes
}

/// Batch normalisation of one feature across a batch, with a learned scale
/// `gamma` and shift `beta`.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchNorm {
    pub gamma: f64,
    pub beta: f64,
    pub eps: f64,
}

/// What the forward pass keeps for the backward pass.
#[derive(Debug, Clone)]
pub struct BnTrace {
    pub normalised: Vec<f64>,
    pub std: f64,
}

impl BatchNorm {
    pub fn new() -> BatchNorm {
        BatchNorm { gamma: 1.0, beta: 0.0, eps: 1e-5 }
    }

    /// y = gamma * (x - mean) / sqrt(var + eps) + beta, over the batch.
    pub fn forward(&self, x: &[f64]) -> (Vec<f64>, BnTrace) {
        let n = x.len().max(1) as f64;
        let mean = x.iter().sum::<f64>() / n;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        let std = (var + self.eps).sqrt();
        let normalised: Vec<f64> = x.iter().map(|v| (v - mean) / std).collect();
        let y = normalised.iter().map(|z| self.gamma * z + self.beta).collect();
        (y, BnTrace { normalised, std })
    }

    /// Gradients (dL/dx, dL/dgamma, dL/dbeta) from dL/dy. Every x affects
    /// the batch mean and variance, so each dL/dx involves the whole batch.
    pub fn backward(&self, dy: &[f64], trace: &BnTrace) -> (Vec<f64>, f64, f64) {
        let n = dy.len().max(1) as f64;
        let dbeta: f64 = dy.iter().sum();
        let dgamma: f64 = dy.iter().zip(&trace.normalised).map(|(g, z)| g * z).sum();
        let dz: Vec<f64> = dy.iter().map(|g| g * self.gamma).collect();
        let sum_dz: f64 = dz.iter().sum();
        let sum_dz_z: f64 = dz.iter().zip(&trace.normalised).map(|(g, z)| g * z).sum();
        let dx = dz.iter().zip(&trace.normalised).map(|(g, z)| (g - sum_dz / n - z * sum_dz_z / n) / trace.std).collect();
        (dx, dgamma, dbeta)
    }
}

impl Default for BatchNorm {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn he_initialisation_keeps_the_signal_steady_through_relu_layers() {
        let last = |init| *signal_through_relu_layers(init, 30, 200, &mut Rng::new(3)).last().unwrap();
        let he = last(Init::He);
        assert!((0.3..3.0).contains(&he), "He keeps the size of the signal: {he}");
        assert!(last(Init::Xavier) < 1e-3, "Xavier halves the signal's variance at every ReLU layer");
        assert!(last(Init::Unscaled) > 1e20, "unscaled weights blow it up");
        assert!((Init::He.std(50) - 0.2).abs() < 1e-12 && (Init::Xavier.std(100) - 0.1).abs() < 1e-12);
    }

    #[test]
    fn batch_norm_gives_mean_0_and_variance_1_then_scales() {
        let bn = BatchNorm { gamma: 2.0, beta: 3.0, eps: 0.0 };
        let (y, t) = bn.forward(&[1.0, 2.0, 3.0, 6.0]);
        let mean_z = t.normalised.iter().sum::<f64>() / 4.0;
        let var_z = t.normalised.iter().map(|z| z * z).sum::<f64>() / 4.0;
        assert!(mean_z.abs() < 1e-12 && (var_z - 1.0).abs() < 1e-12);
        let mean_y = y.iter().sum::<f64>() / 4.0;
        assert!((mean_y - 3.0).abs() < 1e-12, "beta sets the new mean");
        // x = 6 is (6 - 3) / sqrt(3.5) standard deviations above the mean
        assert!((y[3] - (2.0 * 3.0 / 3.5f64.sqrt() + 3.0)).abs() < 1e-12);
    }

    #[test]
    fn batch_norm_gradients_match_numerical_differentiation() {
        let bn = BatchNorm { gamma: 1.7, beta: -0.4, eps: 1e-5 };
        let x = [0.3, -1.2, 2.5, 0.9, -0.1];
        let weights = [0.5, -1.0, 2.0, 0.25, 1.5]; // L = sum of weights * y
        let loss = |bn: &BatchNorm, x: &[f64]| bn.forward(x).0.iter().zip(&weights).map(|(y, w)| y * w).sum::<f64>();
        let (_, trace) = bn.forward(&x);
        let (dx, dgamma, dbeta) = bn.backward(&weights, &trace);
        let h = 1e-6;
        for i in 0..x.len() {
            let (mut up, mut down) = (x, x);
            up[i] += h;
            down[i] -= h;
            let numeric = (loss(&bn, &up) - loss(&bn, &down)) / (2.0 * h);
            assert!((numeric - dx[i]).abs() < 1e-5, "x{i}: {numeric} vs {}", dx[i]);
        }
        let shifted = |dg: f64, db: f64| BatchNorm { gamma: bn.gamma + dg, beta: bn.beta + db, eps: bn.eps };
        assert!(((loss(&shifted(h, 0.0), &x) - loss(&shifted(-h, 0.0), &x)) / (2.0 * h) - dgamma).abs() < 1e-5);
        assert!(((loss(&shifted(0.0, h), &x) - loss(&shifted(0.0, -h), &x)) / (2.0 * h) - dbeta).abs() < 1e-5);
    }
}
