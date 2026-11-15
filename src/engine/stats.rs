//! Descriptive statistics and the normal distribution.

pub fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() { 0.0 } else { xs.iter().sum::<f64>() / xs.len() as f64 }
}

pub fn median(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// All values that occur most often (sorted). Empty if every value is unique.
pub fn modes(xs: &[f64]) -> Vec<f64> {
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let mut counts: Vec<(f64, usize)> = Vec::new();
    for x in v {
        match counts.last_mut() {
            Some((val, n)) if *val == x => *n += 1,
            _ => counts.push((x, 1)),
        }
    }
    let best = counts.iter().map(|c| c.1).max().unwrap_or(0);
    if best <= 1 {
        return vec![];
    }
    counts.into_iter().filter(|c| c.1 == best).map(|c| c.0).collect()
}

pub fn range(xs: &[f64]) -> f64 {
    let lo = xs.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if xs.is_empty() { 0.0 } else { hi - lo }
}

/// Population variance: the mean squared distance from the mean.
pub fn variance(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let m = mean(xs);
    xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / xs.len() as f64
}

/// Sample variance (divides by n - 1).
pub fn sample_variance(xs: &[f64]) -> f64 {
    if xs.len() < 2 {
        return 0.0;
    }
    let m = mean(xs);
    xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (xs.len() - 1) as f64
}

pub fn std_dev(xs: &[f64]) -> f64 {
    variance(xs).sqrt()
}

pub fn z_score(x: f64, mu: f64, sigma: f64) -> f64 {
    (x - mu) / sigma
}

/// Probability density of the normal distribution N(mu, sigma^2).
pub fn normal_pdf(x: f64, mu: f64, sigma: f64) -> f64 {
    let z = (x - mu) / sigma;
    (-0.5 * z * z).exp() / (sigma * (2.0 * std::f64::consts::PI).sqrt())
}

/// Error function (Abramowitz & Stegun 7.1.26, max error about 1.5e-7).
pub fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t * (0.254_829_592 + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    sign * (1.0 - poly * (-x * x).exp())
}

/// P(X <= x) for X ~ N(mu, sigma^2).
pub fn normal_cdf(x: f64, mu: f64, sigma: f64) -> f64 {
    0.5 * (1.0 + erf((x - mu) / (sigma * std::f64::consts::SQRT_2)))
}

/// Bayes' theorem: P(A|B) from P(B|A), P(A) and P(B|not A).
pub fn bayes(p_b_given_a: f64, p_a: f64, p_b_given_not_a: f64) -> f64 {
    let evidence = p_b_given_a * p_a + p_b_given_not_a * (1.0 - p_a);
    if evidence == 0.0 { 0.0 } else { p_b_given_a * p_a / evidence }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() < tol
    }

    #[test]
    fn averages() {
        let xs = [3.0, 7.0, 7.0, 2.0, 9.0, 8.0];
        assert!(close(mean(&xs), 6.0, 1e-12));
        assert!(close(median(&xs), 7.0, 1e-12));
        assert_eq!(modes(&xs), vec![7.0]);
        assert!(close(range(&xs), 7.0, 1e-12));
        assert!(close(median(&[5.0, 1.0, 3.0]), 3.0, 1e-12));
        assert!(modes(&[1.0, 2.0, 3.0]).is_empty());
        assert_eq!(modes(&[1.0, 1.0, 2.0, 2.0, 3.0]), vec![1.0, 2.0]);
    }

    #[test]
    fn spread() {
        let xs = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        assert!(close(variance(&xs), 4.0, 1e-12));
        assert!(close(std_dev(&xs), 2.0, 1e-12));
        assert!(close(sample_variance(&xs), 32.0 / 7.0, 1e-12));
        assert!(close(z_score(130.0, 100.0, 15.0), 2.0, 1e-12));
    }

    #[test]
    fn normal_distribution() {
        assert!(close(normal_pdf(0.0, 0.0, 1.0), 0.398_942_28, 1e-7));
        assert!(close(normal_cdf(0.0, 0.0, 1.0), 0.5, 1e-7));
        // the 68–95–99.7 rule
        assert!(close(normal_cdf(1.0, 0.0, 1.0) - normal_cdf(-1.0, 0.0, 1.0), 0.6827, 1e-3));
        assert!(close(normal_cdf(2.0, 0.0, 1.0) - normal_cdf(-2.0, 0.0, 1.0), 0.9545, 1e-3));
        assert!(close(normal_cdf(3.0, 0.0, 1.0) - normal_cdf(-3.0, 0.0, 1.0), 0.9973, 1e-3));
        assert!(close(normal_cdf(115.0, 100.0, 15.0), 0.8413, 1e-3));
    }

    #[test]
    fn bayes_theorem() {
        // 1% prevalence, 90% sensitivity, 5% false-positive rate.
        assert!(close(bayes(0.9, 0.01, 0.05), 0.009 / (0.009 + 0.0495), 1e-12));
    }
}
