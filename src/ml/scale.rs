//! Feature scaling. Both scalers are fitted on the training data only and
//! then applied unchanged to validation and test data, so nothing about
//! those sets leaks into training.

/// Standardisation: each feature shifted to mean 0 and scaled to standard
/// deviation 1 (z-scores).
#[derive(Debug, Clone, PartialEq)]
pub struct Standardizer {
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
}

impl Standardizer {
    pub fn fit(xs: &[Vec<f64>]) -> Standardizer {
        let d = xs.first().map_or(0, Vec::len);
        let n = xs.len().max(1) as f64;
        let mean: Vec<f64> = (0..d).map(|j| xs.iter().map(|r| r[j]).sum::<f64>() / n).collect();
        let std = (0..d)
            .map(|j| {
                let var = xs.iter().map(|r| (r[j] - mean[j]).powi(2)).sum::<f64>() / n;
                // a constant feature is left unscaled rather than divided by zero
                if var > 1e-24 { var.sqrt() } else { 1.0 }
            })
            .collect();
        Standardizer { mean, std }
    }

    pub fn transform(&self, x: &[f64]) -> Vec<f64> {
        x.iter().zip(self.mean.iter().zip(&self.std)).map(|(v, (m, s))| (v - m) / s).collect()
    }
}

/// Min-max scaling: each feature mapped linearly so the training data spans
/// 0 to 1.
#[derive(Debug, Clone, PartialEq)]
pub struct MinMax {
    pub min: Vec<f64>,
    pub max: Vec<f64>,
}

impl MinMax {
    pub fn fit(xs: &[Vec<f64>]) -> MinMax {
        let d = xs.first().map_or(0, Vec::len);
        let min = (0..d).map(|j| xs.iter().map(|r| r[j]).fold(f64::INFINITY, f64::min)).collect();
        let max = (0..d).map(|j| xs.iter().map(|r| r[j]).fold(f64::NEG_INFINITY, f64::max)).collect();
        MinMax { min, max }
    }

    pub fn transform(&self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .zip(self.min.iter().zip(&self.max))
            .map(|(v, (lo, hi))| if hi - lo > 1e-12 { (v - lo) / (hi - lo) } else { 0.0 })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standardised_features_have_mean_0_and_sd_1() {
        let xs = vec![vec![2.0, 100.0, 7.0], vec![4.0, 300.0, 7.0], vec![6.0, 200.0, 7.0], vec![8.0, 400.0, 7.0]];
        let s = Standardizer::fit(&xs);
        assert_eq!(s.mean, vec![5.0, 250.0, 7.0]);
        let z: Vec<Vec<f64>> = xs.iter().map(|r| s.transform(r)).collect();
        for j in 0..2 {
            let mean = z.iter().map(|r| r[j]).sum::<f64>() / 4.0;
            let var = z.iter().map(|r| r[j].powi(2)).sum::<f64>() / 4.0;
            assert!(mean.abs() < 1e-12 && (var - 1.0).abs() < 1e-12, "feature {j}");
        }
        assert!(z.iter().all(|r| r[2] == 0.0), "a constant feature becomes 0, not NaN");
        // z-score of 2 for feature 0: (2 - 5) / sqrt(5)
        assert!((z[0][0] + 3.0 / 5f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn min_max_maps_the_training_range_to_0_1() {
        let xs = vec![vec![10.0, -1.0], vec![20.0, 1.0], vec![15.0, 0.0]];
        let m = MinMax::fit(&xs);
        assert_eq!(m.transform(&[10.0, -1.0]), vec![0.0, 0.0]);
        assert_eq!(m.transform(&[20.0, 1.0]), vec![1.0, 1.0]);
        assert_eq!(m.transform(&[15.0, 0.0]), vec![0.5, 0.5]);
        // new data can fall outside 0..1
        assert_eq!(m.transform(&[25.0, 3.0]), vec![1.5, 2.0]);
        assert_eq!(MinMax::fit(&[vec![4.0], vec![4.0]]).transform(&[4.0]), vec![0.0]);
    }
}
