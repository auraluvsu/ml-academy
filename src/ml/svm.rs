//! A linear support vector machine, trained by sub-gradient descent on the
//! regularised hinge loss:
//!
//! ```text
//!   L(w, b) = (λ/2)·|w|²  +  (1/n)·Σ max(0, 1 − yᵢ(w·xᵢ + b))      yᵢ ∈ {−1, +1}
//! ```
//!
//! Points beyond the margin (yᵢ(w·xᵢ + b) ≥ 1) cost nothing; the rest push
//! the boundary away. Shrinking |w| widens the margin, which is 2/|w|.

use crate::engine::rng::Rng;

#[derive(Debug, Clone, PartialEq)]
pub struct LinearSvm {
    pub w: Vec<f64>,
    pub b: f64,
    pub lambda: f64,
}

/// Classes 0 and 1 as the −1 and +1 the hinge loss expects.
fn sign(y: usize) -> f64 {
    if y == 1 { 1.0 } else { -1.0 }
}

impl LinearSvm {
    pub fn new(features: usize, lambda: f64) -> LinearSvm {
        LinearSvm { w: vec![0.0; features], b: 0.0, lambda }
    }

    /// The signed score w·x + b; its sign is the prediction.
    pub fn score(&self, x: &[f64]) -> f64 {
        self.w.iter().zip(x).map(|(w, x)| w * x).sum::<f64>() + self.b
    }

    pub fn predict(&self, x: &[f64]) -> usize {
        usize::from(self.score(x) >= 0.0)
    }

    pub fn loss(&self, xs: &[Vec<f64>], ys: &[usize]) -> f64 {
        let hinge: f64 = xs.iter().zip(ys).map(|(x, y)| (1.0 - sign(*y) * self.score(x)).max(0.0)).sum();
        0.5 * self.lambda * self.w.iter().map(|w| w * w).sum::<f64>() + hinge / xs.len().max(1) as f64
    }

    /// A sub-gradient of the loss: (dL/dw, dL/db).
    pub fn subgradient(&self, xs: &[Vec<f64>], ys: &[usize]) -> (Vec<f64>, f64) {
        let n = xs.len().max(1) as f64;
        let mut gw: Vec<f64> = self.w.iter().map(|w| self.lambda * w).collect();
        let mut gb = 0.0;
        for (x, y) in xs.iter().zip(ys) {
            let s = sign(*y);
            if s * self.score(x) < 1.0 {
                for (g, xj) in gw.iter_mut().zip(x) {
                    *g -= s * xj / n;
                }
                gb -= s / n;
            }
        }
        (gw, gb)
    }

    /// Train with mini-batch sub-gradient descent and a 1/t learning rate
    /// (the Pegasos schedule).
    pub fn fit(&mut self, xs: &[Vec<f64>], ys: &[usize], epochs: usize, rng: &mut Rng) {
        let mut order: Vec<usize> = (0..xs.len()).collect();
        let batch = 16.min(xs.len().max(1));
        let mut t = 1.0;
        for _ in 0..epochs {
            rng.shuffle(&mut order);
            for chunk in order.chunks(batch) {
                let bx: Vec<Vec<f64>> = chunk.iter().map(|i| xs[*i].clone()).collect();
                let by: Vec<usize> = chunk.iter().map(|i| ys[*i]).collect();
                let (gw, gb) = self.subgradient(&bx, &by);
                let rate = 1.0 / (self.lambda * t + 1.0);
                for (w, g) in self.w.iter_mut().zip(&gw) {
                    *w -= rate * g;
                }
                self.b -= rate * gb;
                t += 1.0;
            }
        }
    }

    /// The width of the margin, 2/|w|.
    pub fn margin(&self) -> f64 {
        let norm = self.w.iter().map(|w| w * w).sum::<f64>().sqrt();
        if norm > 0.0 { 2.0 / norm } else { f64::INFINITY }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::data;

    #[test]
    fn subgradient_matches_numerical_differentiation_away_from_kinks() {
        let mut rng = Rng::new(9);
        let d = data::two_blobs(15, 2.0, 1.0, &mut rng);
        let svm = LinearSvm { w: vec![0.37, -0.21], b: 0.13, lambda: 0.1 };
        let (gw, gb) = svm.subgradient(&d.x, &d.y);
        let h = 1e-6;
        for j in 0..2 {
            let (mut up, mut down) = (svm.clone(), svm.clone());
            up.w[j] += h;
            down.w[j] -= h;
            let numeric = (up.loss(&d.x, &d.y) - down.loss(&d.x, &d.y)) / (2.0 * h);
            assert!((numeric - gw[j]).abs() < 1e-4, "w{j}: {numeric} vs {}", gw[j]);
        }
        let (mut up, mut down) = (svm.clone(), svm.clone());
        up.b += h;
        down.b -= h;
        assert!(((up.loss(&d.x, &d.y) - down.loss(&d.x, &d.y)) / (2.0 * h) - gb).abs() < 1e-4);
    }

    #[test]
    fn separates_blobs_with_a_margin() {
        let mut rng = Rng::new(2);
        let (train, test) = data::two_blobs(80, 4.0, 0.8, &mut rng).split(0.25, &mut rng);
        let mut svm = LinearSvm::new(2, 0.01);
        let before = svm.loss(&train.x, &train.y);
        svm.fit(&train.x, &train.y, 60, &mut rng);
        assert!(svm.loss(&train.x, &train.y) < before / 4.0);
        let right = test.x.iter().zip(&test.y).filter(|(x, y)| svm.predict(x) == **y).count();
        assert!(right as f64 / test.len() as f64 > 0.95, "{right}/{}", test.len());
        // most training points sit on or beyond their side of the margin
        let outside = train.x.iter().zip(&train.y).filter(|(x, y)| sign(**y) * svm.score(x) >= 0.9).count();
        assert!(outside as f64 / train.len() as f64 > 0.9);
        assert!(svm.margin().is_finite() && svm.margin() > 0.0);
    }

    #[test]
    fn stronger_regularisation_widens_the_margin() {
        let mut rng = Rng::new(4);
        let d = data::two_blobs(60, 3.0, 1.0, &mut rng);
        let margin = |lambda: f64| {
            let mut svm = LinearSvm::new(2, lambda);
            svm.fit(&d.x, &d.y, 80, &mut Rng::new(7));
            svm.margin()
        };
        assert!(margin(1.0) > margin(0.001));
    }
}
