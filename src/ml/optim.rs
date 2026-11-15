//! Optimisers: plain SGD, SGD with momentum, and Adam. Each works on a flat
//! slice of parameters so the same code drives the MLP and the 2-D
//! "optimizer race" lab.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptKind {
    Sgd,
    Momentum,
    Adam,
}

impl OptKind {
    pub const ALL: [OptKind; 3] = [OptKind::Sgd, OptKind::Momentum, OptKind::Adam];

    pub fn name(self) -> &'static str {
        match self {
            OptKind::Sgd => "SGD",
            OptKind::Momentum => "Momentum",
            OptKind::Adam => "Adam",
        }
    }
}

const ADAM_BETA2: f64 = 0.999;
const ADAM_EPS: f64 = 1e-8;

/// Per-parameter optimiser memory.
#[derive(Debug, Clone)]
pub struct OptState {
    /// Momentum velocity, or Adam's first-moment estimate.
    m: Vec<f64>,
    /// Adam's second-moment estimate.
    v: Vec<f64>,
    t: u32,
}

impl OptState {
    pub fn new(n: usize) -> Self {
        OptState { m: vec![0.0; n], v: vec![0.0; n], t: 0 }
    }

    /// Apply one update in place.
    ///
    /// * SGD:       θ ← θ − lr·g
    /// * Momentum:  v ← β·v + g;  θ ← θ − lr·v
    /// * Adam:      m ← β·m + (1−β)·g;  s ← β₂·s + (1−β₂)·g²;
    ///   θ ← θ − lr·m̂ / (√ŝ + ε)   with bias-corrected m̂, ŝ
    pub fn step(&mut self, kind: OptKind, params: &mut [f64], grads: &[f64], lr: f64, beta: f64) {
        self.t += 1;
        match kind {
            OptKind::Sgd => {
                for (p, g) in params.iter_mut().zip(grads) {
                    *p -= lr * g;
                }
            }
            OptKind::Momentum => {
                for ((p, g), m) in params.iter_mut().zip(grads).zip(self.m.iter_mut()) {
                    *m = beta * *m + g;
                    *p -= lr * *m;
                }
            }
            OptKind::Adam => {
                let c1 = 1.0 - beta.powi(self.t as i32);
                let c2 = 1.0 - ADAM_BETA2.powi(self.t as i32);
                for (((p, g), m), v) in
                    params.iter_mut().zip(grads).zip(self.m.iter_mut()).zip(self.v.iter_mut())
                {
                    *m = beta * *m + (1.0 - beta) * g;
                    *v = ADAM_BETA2 * *v + (1.0 - ADAM_BETA2) * g * g;
                    let m_hat = *m / c1.max(1e-12);
                    let v_hat = *v / c2;
                    *p -= lr * m_hat / (v_hat.sqrt() + ADAM_EPS);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// f(x, y) = ½(x² + 20y²): a narrow ravine.
    fn grad(p: &[f64]) -> Vec<f64> {
        vec![p[0], 20.0 * p[1]]
    }

    fn run(kind: OptKind, lr: f64, steps: usize) -> Vec<f64> {
        let mut p = vec![-4.0, 1.5];
        let mut s = OptState::new(2);
        for _ in 0..steps {
            let g = grad(&p);
            s.step(kind, &mut p, &g, lr, 0.9);
        }
        p
    }

    fn loss(p: &[f64]) -> f64 {
        0.5 * (p[0] * p[0] + 20.0 * p[1] * p[1])
    }

    #[test]
    fn sgd_single_step_by_hand() {
        let mut p = vec![1.0, -2.0];
        OptState::new(2).step(OptKind::Sgd, &mut p, &[0.5, -1.0], 0.1, 0.9);
        assert!((p[0] - 0.95).abs() < 1e-12 && (p[1] + 1.9).abs() < 1e-12);
    }

    #[test]
    fn momentum_accumulates_velocity() {
        let mut p = vec![0.0];
        let mut s = OptState::new(1);
        s.step(OptKind::Momentum, &mut p, &[1.0], 0.1, 0.9); // v = 1
        assert!((p[0] + 0.1).abs() < 1e-12);
        s.step(OptKind::Momentum, &mut p, &[1.0], 0.1, 0.9); // v = 1.9
        assert!((p[0] + 0.29).abs() < 1e-12);
    }

    #[test]
    fn adam_first_step_has_size_lr() {
        // After bias correction the very first Adam step is ±lr regardless of gradient scale.
        for g in [0.001, 1.0, 500.0] {
            let mut p = vec![0.0];
            OptState::new(1).step(OptKind::Adam, &mut p, &[g], 0.01, 0.9);
            assert!((p[0] + 0.01).abs() < 1e-6, "g = {g}: {}", p[0]);
        }
    }

    #[test]
    fn all_optimisers_descend_the_ravine() {
        assert!(loss(&run(OptKind::Sgd, 0.05, 400)) < 1e-6);
        assert!(loss(&run(OptKind::Momentum, 0.01, 400)) < 1e-6);
        assert!(loss(&run(OptKind::Adam, 0.1, 400)) < 1e-3);
    }

    #[test]
    fn momentum_beats_sgd_at_the_same_small_learning_rate() {
        let sgd = loss(&run(OptKind::Sgd, 0.01, 100));
        let mom = loss(&run(OptKind::Momentum, 0.01, 100));
        assert!(mom < sgd, "momentum {mom} vs sgd {sgd}");
    }

    #[test]
    fn sgd_diverges_when_lr_exceeds_the_stability_limit() {
        // For curvature 20 the limit is lr < 2/20 = 0.1.
        assert!(loss(&run(OptKind::Sgd, 0.11, 200)) > 1e3);
    }
}
