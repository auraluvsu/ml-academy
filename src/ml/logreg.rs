//! Logistic regression: a linear score squashed by the sigmoid, trained by
//! gradient descent on the binary cross-entropy loss.

use super::sigmoid;

#[derive(Debug, Clone, PartialEq)]
pub struct LogisticRegression {
    pub w: Vec<f64>,
    pub b: f64,
    /// L2 regularisation strength λ (adds (λ/2)·‖w‖² to the loss).
    pub l2: f64,
}

/// Clamp probabilities away from 0 and 1 so ln() never sees zero.
const EPS: f64 = 1e-12;

impl LogisticRegression {
    pub fn new(features: usize) -> Self {
        LogisticRegression { w: vec![0.0; features], b: 0.0, l2: 0.0 }
    }

    /// The raw score z = w·x + b (also called the logit).
    pub fn score(&self, x: &[f64]) -> f64 {
        self.w.iter().zip(x).map(|(w, x)| w * x).sum::<f64>() + self.b
    }

    /// P(class = 1 | x) = σ(w·x + b)
    pub fn predict_proba(&self, x: &[f64]) -> f64 {
        sigmoid(self.score(x))
    }

    pub fn predict(&self, x: &[f64]) -> usize {
        (self.predict_proba(x) >= 0.5) as usize
    }

    /// Binary cross-entropy: −(1/n) Σ [y·ln p + (1−y)·ln(1−p)]  (+ L2 penalty)
    pub fn loss(&self, xs: &[Vec<f64>], ys: &[usize]) -> f64 {
        if xs.is_empty() {
            return 0.0;
        }
        let bce: f64 = xs
            .iter()
            .zip(ys)
            .map(|(x, y)| {
                let p = self.predict_proba(x).clamp(EPS, 1.0 - EPS);
                if *y == 1 { -p.ln() } else { -(1.0 - p).ln() }
            })
            .sum::<f64>()
            / xs.len() as f64;
        bce + 0.5 * self.l2 * self.w.iter().map(|w| w * w).sum::<f64>()
    }

    /// Gradients: ∂L/∂wⱼ = (1/n) Σ (pᵢ − yᵢ)·xᵢⱼ + λ·wⱼ,  ∂L/∂b = (1/n) Σ (pᵢ − yᵢ)
    pub fn gradients(&self, xs: &[Vec<f64>], ys: &[usize]) -> (Vec<f64>, f64) {
        let n = xs.len().max(1) as f64;
        let mut gw = vec![0.0; self.w.len()];
        let mut gb = 0.0;
        for (x, y) in xs.iter().zip(ys) {
            let err = self.predict_proba(x) - *y as f64;
            for (g, xj) in gw.iter_mut().zip(x) {
                *g += err * xj / n;
            }
            gb += err / n;
        }
        for (g, w) in gw.iter_mut().zip(&self.w) {
            *g += self.l2 * w;
        }
        (gw, gb)
    }

    pub fn step(&mut self, xs: &[Vec<f64>], ys: &[usize], lr: f64) {
        let (gw, gb) = self.gradients(xs, ys);
        for (w, g) in self.w.iter_mut().zip(&gw) {
            *w -= lr * g;
        }
        self.b -= lr * gb;
    }

    pub fn accuracy(&self, xs: &[Vec<f64>], ys: &[usize]) -> f64 {
        if xs.is_empty() {
            return 0.0;
        }
        xs.iter().zip(ys).filter(|(x, y)| self.predict(x) == **y).count() as f64 / xs.len() as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::rng::Rng;
    use crate::ml::data;

    #[test]
    fn loss_of_an_untrained_model_is_ln_2() {
        let m = LogisticRegression::new(2);
        let d = data::xor4();
        assert!((m.loss(&d.x, &d.y) - std::f64::consts::LN_2).abs() < 1e-12);
    }

    #[test]
    fn loss_by_hand() {
        // one point, p = sigmoid(0) = 0.5 -> loss ln 2; confident & right -> small
        let m = LogisticRegression { w: vec![2.0], b: 0.0, l2: 0.0 };
        let p = sigmoid(4.0);
        assert!((m.loss(&[vec![2.0]], &[1]) - (-p.ln())).abs() < 1e-12);
        assert!((m.loss(&[vec![2.0]], &[0]) - (-(1.0 - p).ln())).abs() < 1e-12);
        assert!(m.loss(&[vec![2.0]], &[0]) > m.loss(&[vec![2.0]], &[1]));
    }

    #[test]
    fn gradients_match_numerical_differentiation() {
        let mut rng = Rng::new(8);
        let d = data::two_blobs(30, 2.0, 0.8, &mut rng);
        let m = LogisticRegression { w: vec![0.4, -0.2], b: 0.1, l2: 0.05 };
        let (gw, gb) = m.gradients(&d.x, &d.y);
        let h = 1e-6;
        for j in 0..2 {
            let (mut up, mut down) = (m.clone(), m.clone());
            up.w[j] += h;
            down.w[j] -= h;
            let numeric = (up.loss(&d.x, &d.y) - down.loss(&d.x, &d.y)) / (2.0 * h);
            assert!((numeric - gw[j]).abs() < 1e-6, "w{j}: {numeric} vs {}", gw[j]);
        }
        let (mut up, mut down) = (m.clone(), m.clone());
        up.b += h;
        down.b -= h;
        assert!(((up.loss(&d.x, &d.y) - down.loss(&d.x, &d.y)) / (2.0 * h) - gb).abs() < 1e-6);
    }

    #[test]
    fn separates_two_blobs() {
        let mut rng = Rng::new(9);
        let (train, test) = data::two_blobs(100, 4.0, 0.8, &mut rng).split(0.25, &mut rng);
        let mut m = LogisticRegression::new(2);
        let start = m.loss(&train.x, &train.y);
        for _ in 0..500 {
            m.step(&train.x, &train.y, 0.5);
        }
        assert!(m.loss(&train.x, &train.y) < start * 0.3);
        assert!(m.accuracy(&train.x, &train.y) > 0.95);
        assert!(m.accuracy(&test.x, &test.y) > 0.9);
    }

    #[test]
    fn cannot_solve_xor() {
        // No straight line separates XOR: accuracy can never reach 100 %.
        let d = data::xor4();
        let mut m = LogisticRegression::new(2);
        for _ in 0..5000 {
            m.step(&d.x, &d.y, 0.5);
        }
        assert!(m.accuracy(&d.x, &d.y) < 1.0);
    }

    #[test]
    fn l2_shrinks_the_weights() {
        let mut rng = Rng::new(10);
        let d = data::two_blobs(60, 4.0, 0.6, &mut rng);
        let mut free = LogisticRegression::new(2);
        let mut reg = LogisticRegression { l2: 0.5, ..LogisticRegression::new(2) };
        for _ in 0..1000 {
            free.step(&d.x, &d.y, 0.5);
            reg.step(&d.x, &d.y, 0.5);
        }
        let norm = |m: &LogisticRegression| m.w.iter().map(|w| w * w).sum::<f64>().sqrt();
        assert!(norm(&reg) < norm(&free));
    }
}
