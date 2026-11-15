//! Linear regression trained by gradient descent on the mean squared error.

#[derive(Debug, Clone, PartialEq)]
pub struct LinearRegression {
    pub w: Vec<f64>,
    pub b: f64,
}

impl LinearRegression {
    pub fn new(features: usize) -> Self {
        LinearRegression { w: vec![0.0; features], b: 0.0 }
    }

    /// ŷ = w·x + b
    pub fn predict(&self, x: &[f64]) -> f64 {
        self.w.iter().zip(x).map(|(w, x)| w * x).sum::<f64>() + self.b
    }

    /// MSE = (1/n) Σ (ŷᵢ − yᵢ)²
    pub fn mse(&self, xs: &[Vec<f64>], ys: &[f64]) -> f64 {
        if xs.is_empty() {
            return 0.0;
        }
        xs.iter().zip(ys).map(|(x, y)| (self.predict(x) - y).powi(2)).sum::<f64>() / xs.len() as f64
    }

    /// Gradients of the MSE:
    ///   ∂L/∂wⱼ = (2/n) Σ (ŷᵢ − yᵢ)·xᵢⱼ      ∂L/∂b = (2/n) Σ (ŷᵢ − yᵢ)
    pub fn gradients(&self, xs: &[Vec<f64>], ys: &[f64]) -> (Vec<f64>, f64) {
        let n = xs.len().max(1) as f64;
        let mut gw = vec![0.0; self.w.len()];
        let mut gb = 0.0;
        for (x, y) in xs.iter().zip(ys) {
            let err = self.predict(x) - y;
            for (g, xj) in gw.iter_mut().zip(x) {
                *g += 2.0 * err * xj / n;
            }
            gb += 2.0 * err / n;
        }
        (gw, gb)
    }

    /// One gradient-descent update: parameter ← parameter − lr · gradient.
    pub fn step(&mut self, xs: &[Vec<f64>], ys: &[f64], lr: f64) {
        let (gw, gb) = self.gradients(xs, ys);
        for (w, g) in self.w.iter_mut().zip(&gw) {
            *w -= lr * g;
        }
        self.b -= lr * gb;
    }

    /// Coefficient of determination: 1 − SS_res / SS_tot.
    pub fn r2(&self, xs: &[Vec<f64>], ys: &[f64]) -> f64 {
        let mean = ys.iter().sum::<f64>() / ys.len().max(1) as f64;
        let ss_tot: f64 = ys.iter().map(|y| (y - mean).powi(2)).sum();
        let ss_res: f64 = xs.iter().zip(ys).map(|(x, y)| (self.predict(x) - y).powi(2)).sum();
        if ss_tot == 0.0 { 0.0 } else { 1.0 - ss_res / ss_tot }
    }
}

/// The exact least-squares line for one feature:
///   w = cov(x, y) / var(x),  b = ȳ − w·x̄
pub fn closed_form_1d(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    let n = xs.len().max(1) as f64;
    let (mx, my) = (xs.iter().sum::<f64>() / n, ys.iter().sum::<f64>() / n);
    let cov: f64 = xs.iter().zip(ys).map(|(x, y)| (x - mx) * (y - my)).sum();
    let var: f64 = xs.iter().map(|x| (x - mx).powi(2)).sum();
    let w = if var == 0.0 { 0.0 } else { cov / var };
    (w, my - w * mx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::rng::Rng;
    use crate::ml::data;

    fn rows(xs: &[f64]) -> Vec<Vec<f64>> {
        xs.iter().map(|x| vec![*x]).collect()
    }

    #[test]
    fn mse_by_hand() {
        // points (1,3), (2,5), (3,7) with the line y = 2x: errors -1, -1, -1.
        let m = LinearRegression { w: vec![2.0], b: 0.0 };
        let xs = rows(&[1.0, 2.0, 3.0]);
        let ys = [3.0, 5.0, 7.0];
        assert!((m.mse(&xs, &ys) - 1.0).abs() < 1e-12);
        let (gw, gb) = m.gradients(&xs, &ys);
        assert!((gw[0] - (2.0 / 3.0) * (-1.0 - 2.0 - 3.0)).abs() < 1e-12);
        assert!((gb - (-2.0)).abs() < 1e-12);
    }

    #[test]
    fn gradients_match_numerical_differentiation() {
        let mut rng = Rng::new(5);
        let (x, y) = data::housing(30, 0.2, &mut rng);
        let xs = rows(&x);
        let m = LinearRegression { w: vec![0.7], b: -0.3 };
        let (gw, gb) = m.gradients(&xs, &y);
        let h = 1e-6;
        let mut up = m.clone();
        up.w[0] += h;
        let mut down = m.clone();
        down.w[0] -= h;
        assert!(((up.mse(&xs, &y) - down.mse(&xs, &y)) / (2.0 * h) - gw[0]).abs() < 1e-6);
        let mut up = m.clone();
        up.b += h;
        let mut down = m.clone();
        down.b -= h;
        assert!(((up.mse(&xs, &y) - down.mse(&xs, &y)) / (2.0 * h) - gb).abs() < 1e-6);
    }

    #[test]
    fn gradient_descent_converges_to_the_closed_form_solution() {
        let mut rng = Rng::new(6);
        let (x, y) = data::housing(80, 0.15, &mut rng);
        let xs = rows(&x);
        let (w_star, b_star) = closed_form_1d(&x, &y);
        let mut m = LinearRegression::new(1);
        let mut last = f64::INFINITY;
        for _ in 0..3000 {
            m.step(&xs, &y, 0.1);
            let loss = m.mse(&xs, &y);
            assert!(loss <= last + 1e-12, "loss must not increase at lr = 0.1");
            last = loss;
        }
        assert!((m.w[0] - w_star).abs() < 1e-4, "{} vs {w_star}", m.w[0]);
        assert!((m.b - b_star).abs() < 1e-4);
        assert!((w_star - data::HOUSING_TRUE_W).abs() < 0.15);
        assert!(m.r2(&xs, &y) > 0.9);
    }

    #[test]
    fn too_large_a_learning_rate_diverges() {
        let mut rng = Rng::new(7);
        let (x, y) = data::housing(40, 0.1, &mut rng);
        let xs = rows(&x);
        let mut m = LinearRegression::new(1);
        let start = m.mse(&xs, &y);
        for _ in 0..50 {
            m.step(&xs, &y, 1.5);
        }
        assert!(m.mse(&xs, &y) > start * 100.0);
    }

    #[test]
    fn multiple_features() {
        // y = 3a − 2b + 1 exactly
        let xs = vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0], vec![2.0, 1.0]];
        let ys: Vec<f64> = xs.iter().map(|x| 3.0 * x[0] - 2.0 * x[1] + 1.0).collect();
        let mut m = LinearRegression::new(2);
        for _ in 0..5000 {
            m.step(&xs, &ys, 0.1);
        }
        assert!((m.w[0] - 3.0).abs() < 1e-3 && (m.w[1] + 2.0).abs() < 1e-3 && (m.b - 1.0).abs() < 1e-3);
    }
}
