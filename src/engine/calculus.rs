//! Numerical calculus helpers and a small polynomial type that
//! differentiates symbolically using the power rule.

/// Central-difference estimate of f'(x).
pub fn derivative(f: impl Fn(f64) -> f64, x: f64) -> f64 {
    let h = 1e-5 * x.abs().max(1.0);
    (f(x + h) - f(x - h)) / (2.0 * h)
}

/// Slope of the secant line through (x, f(x)) and (x+h, f(x+h)).
pub fn secant_slope(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (f(x + h) - f(x)) / h
}

/// A polynomial stored as coefficients from the constant term upwards:
/// `[c0, c1, c2]` means c0 + c1·x + c2·x².
#[derive(Debug, Clone, PartialEq)]
pub struct Polynomial(pub Vec<f64>);

impl Polynomial {
    pub fn eval(&self, x: f64) -> f64 {
        self.0.iter().rev().fold(0.0, |acc, c| acc * x + c)
    }

    /// Power rule term by term: d/dx (c·xⁿ) = n·c·xⁿ⁻¹.
    pub fn differentiate(&self) -> Polynomial {
        if self.0.len() <= 1 {
            return Polynomial(vec![0.0]);
        }
        Polynomial(self.0.iter().enumerate().skip(1).map(|(n, c)| n as f64 * c).collect())
    }
}

/// One step of gradient descent on a 1-D function.
pub fn descent_step(grad: impl Fn(f64) -> f64, x: f64, lr: f64) -> f64 {
    x - lr * grad(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeric_derivatives_match_known_results() {
        assert!((derivative(|x| x * x, 3.0) - 6.0).abs() < 1e-6);
        assert!((derivative(f64::sin, 0.0) - 1.0).abs() < 1e-6);
        assert!((derivative(f64::exp, 1.0) - std::f64::consts::E).abs() < 1e-6);
        // the secant slope approaches the derivative as h shrinks
        let coarse = (secant_slope(|x| x * x, 3.0, 1.0) - 6.0).abs();
        let fine = (secant_slope(|x| x * x, 3.0, 0.001) - 6.0).abs();
        assert!(fine < coarse && fine < 0.01);
    }

    #[test]
    fn power_rule() {
        // 3x^3 - 2x^2 + 5x - 7  ->  9x^2 - 4x + 5
        let p = Polynomial(vec![-7.0, 5.0, -2.0, 3.0]);
        assert_eq!(p.differentiate(), Polynomial(vec![5.0, -4.0, 9.0]));
        assert!((p.eval(2.0) - (24.0 - 8.0 + 10.0 - 7.0)).abs() < 1e-12);
        assert!((p.differentiate().eval(2.0) - derivative(|x| p.eval(x), 2.0)).abs() < 1e-5);
        assert_eq!(Polynomial(vec![4.0]).differentiate(), Polynomial(vec![0.0]));
    }

    #[test]
    fn gradient_descent_finds_the_minimum() {
        // f(x) = (x - 3)^2 has its minimum at x = 3.
        let mut x = -4.0;
        for _ in 0..200 {
            x = descent_step(|x| 2.0 * (x - 3.0), x, 0.1);
        }
        assert!((x - 3.0).abs() < 1e-6);
    }
}
