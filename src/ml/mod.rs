//! Machine-learning models implemented from scratch in pure Rust.
//! No external ML crates: every gradient here is written out by hand and
//! verified against numerical differentiation in the unit tests.

pub mod boosting;
pub mod conv;
pub mod data;
pub mod forest;
pub mod init;
pub mod kmeans;
pub mod knn;
pub mod linreg;
pub mod logreg;
pub mod metrics;
pub mod mlp;
pub mod naive_bayes;
pub mod optim;
pub mod rnn;
pub mod scale;
pub mod svm;
pub mod tokenize;
pub mod transformer;
pub mod tree;

/// The logistic sigmoid, written to avoid overflow for large |z|.
pub fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// Softmax with the max subtracted first for numerical stability.
pub fn softmax(z: &[f64]) -> Vec<f64> {
    let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = z.iter().map(|v| (v - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

/// Index of the largest value.
pub fn argmax(v: &[f64]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_properties() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-12);
        assert!((sigmoid(2.0) + sigmoid(-2.0) - 1.0).abs() < 1e-12);
        assert!(sigmoid(800.0) <= 1.0 && sigmoid(-800.0) >= 0.0);
        assert!(sigmoid(-800.0).is_finite() && sigmoid(800.0).is_finite());
    }

    #[test]
    fn softmax_properties() {
        let p = softmax(&[1.0, 2.0, 3.0]);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(p[2] > p[1] && p[1] > p[0]);
        assert!((p[2] - 0.665_240_955).abs() < 1e-6);
        let big = softmax(&[1000.0, 1001.0]);
        assert!(big.iter().all(|v| v.is_finite()));
        assert_eq!(argmax(&p), 2);
    }
}
