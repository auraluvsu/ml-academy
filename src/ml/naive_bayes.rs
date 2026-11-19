//! Gaussian naive Bayes: each class is a product of independent normal
//! distributions, one per feature, and prediction is Bayes' theorem.

/// A fitted Gaussian naive Bayes classifier.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianNb {
    /// ln P(class)
    pub log_prior: Vec<f64>,
    /// mean[class][feature]
    pub mean: Vec<Vec<f64>>,
    /// var[class][feature], with a small floor so no variance is zero
    pub var: Vec<Vec<f64>>,
}

/// Added to every variance, relative to the largest feature variance, so a
/// feature that is constant within a class doesn't make the density blow up.
const VAR_SMOOTHING: f64 = 1e-9;

impl GaussianNb {
    pub fn fit(xs: &[Vec<f64>], ys: &[usize], classes: usize) -> GaussianNb {
        let d = xs.first().map_or(0, Vec::len);
        let n = xs.len().max(1) as f64;
        let overall_var = (0..d)
            .map(|j| {
                let m = xs.iter().map(|r| r[j]).sum::<f64>() / n;
                xs.iter().map(|r| (r[j] - m).powi(2)).sum::<f64>() / n
            })
            .fold(0.0, f64::max);
        let floor = VAR_SMOOTHING * overall_var.max(1e-12);
        let mut log_prior = Vec::new();
        let (mut mean, mut var) = (Vec::new(), Vec::new());
        for c in 0..classes {
            let rows: Vec<&Vec<f64>> = xs.iter().zip(ys).filter(|(_, y)| **y == c).map(|(x, _)| x).collect();
            let nc = rows.len().max(1) as f64;
            // an empty class keeps a tiny prior instead of ln 0
            log_prior.push((rows.len().max(1) as f64 / n).ln());
            let m: Vec<f64> = (0..d).map(|j| rows.iter().map(|r| r[j]).sum::<f64>() / nc).collect();
            let v = (0..d).map(|j| rows.iter().map(|r| (r[j] - m[j]).powi(2)).sum::<f64>() / nc + floor).collect();
            mean.push(m);
            var.push(v);
        }
        GaussianNb { log_prior, mean, var }
    }

    /// ln P(class) + sum of ln N(x_j; mean, var) for each class: the
    /// posterior up to a shared constant.
    pub fn log_scores(&self, x: &[f64]) -> Vec<f64> {
        (0..self.log_prior.len())
            .map(|c| {
                self.log_prior[c]
                    + x.iter()
                        .enumerate()
                        .map(|(j, v)| {
                            let var = self.var[c][j];
                            -0.5 * (2.0 * std::f64::consts::PI * var).ln() - (v - self.mean[c][j]).powi(2) / (2.0 * var)
                        })
                        .sum::<f64>()
            })
            .collect()
    }

    /// P(class | x) for each class.
    pub fn predict_proba(&self, x: &[f64]) -> Vec<f64> {
        super::softmax(&self.log_scores(x))
    }

    pub fn predict(&self, x: &[f64]) -> usize {
        super::argmax(&self.log_scores(x))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::rng::Rng;
    use crate::ml::data;

    #[test]
    fn fits_means_variances_and_priors() {
        let xs = vec![vec![1.0], vec![3.0], vec![10.0], vec![12.0], vec![14.0]];
        let ys = vec![0, 0, 1, 1, 1];
        let nb = GaussianNb::fit(&xs, &ys, 2);
        assert!((nb.log_prior[0] - (0.4f64).ln()).abs() < 1e-12);
        assert_eq!((nb.mean[0][0], nb.mean[1][0]), (2.0, 12.0));
        assert!((nb.var[0][0] - 1.0).abs() < 1e-6 && (nb.var[1][0] - 8.0 / 3.0).abs() < 1e-6);
        assert_eq!(nb.predict(&[2.5]), 0);
        assert_eq!(nb.predict(&[11.0]), 1);
        let p = nb.predict_proba(&[7.0]);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn the_posterior_is_bayes_theorem_with_normal_likelihoods() {
        let nb = GaussianNb {
            log_prior: vec![0.3f64.ln(), 0.7f64.ln()],
            mean: vec![vec![0.0], vec![2.0]],
            var: vec![vec![1.0], vec![1.0]],
        };
        let normal = |x: f64, m: f64| (-(x - m).powi(2) / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt();
        let x = 0.8;
        let expected = 0.3 * normal(x, 0.0) / (0.3 * normal(x, 0.0) + 0.7 * normal(x, 2.0));
        assert!((nb.predict_proba(&[x])[0] - expected).abs() < 1e-12);
    }

    #[test]
    fn classifies_separated_blobs() {
        let mut rng = Rng::new(5);
        let (train, test) = data::blobs(&[(-2.0, 0.0), (2.0, 0.0), (0.0, 3.0)], 60, 0.7, &mut rng).split(0.3, &mut rng);
        let nb = GaussianNb::fit(&train.x, &train.y, 3);
        let right = test.x.iter().zip(&test.y).filter(|(x, y)| nb.predict(x) == **y).count();
        assert!(right as f64 / test.len() as f64 > 0.9, "{right}/{}", test.len());
        // a constant feature doesn't break it
        let xs = vec![vec![1.0, 5.0], vec![2.0, 5.0], vec![8.0, 5.0], vec![9.0, 5.0]];
        let nb = GaussianNb::fit(&xs, &[0, 0, 1, 1], 2);
        assert!(nb.log_scores(&[1.5, 5.0]).iter().all(|s| s.is_finite()));
        assert_eq!(nb.predict(&[1.5, 5.0]), 0);
    }
}
