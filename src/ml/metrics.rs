//! Measuring a classifier: confusion matrices, precision, recall and F1,
//! ROC curves and the area under them, and k-fold cross-validation splits.

use crate::engine::rng::Rng;

/// Counts of (true class, predicted class): `m[actual][predicted]`.
pub fn confusion(actual: &[usize], predicted: &[usize], classes: usize) -> Vec<Vec<usize>> {
    let mut m = vec![vec![0; classes]; classes];
    for (a, p) in actual.iter().zip(predicted) {
        if *a < classes && *p < classes {
            m[*a][*p] += 1;
        }
    }
    m
}

/// The four counts of a binary classifier, class 1 being "positive".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Counts {
    pub tp: usize,
    pub fp: usize,
    pub tn: usize,
    pub r#fn: usize,
}

impl Counts {
    pub fn of(actual: &[usize], predicted: &[usize]) -> Counts {
        let mut c = Counts::default();
        for (a, p) in actual.iter().zip(predicted) {
            match (*a == 1, *p == 1) {
                (true, true) => c.tp += 1,
                (false, true) => c.fp += 1,
                (false, false) => c.tn += 1,
                (true, false) => c.r#fn += 1,
            }
        }
        c
    }

    fn ratio(a: usize, b: usize) -> f64 {
        if b == 0 { 0.0 } else { a as f64 / b as f64 }
    }

    pub fn accuracy(&self) -> f64 {
        Self::ratio(self.tp + self.tn, self.tp + self.tn + self.fp + self.r#fn)
    }

    /// Of the examples predicted positive, the fraction that are.
    pub fn precision(&self) -> f64 {
        Self::ratio(self.tp, self.tp + self.fp)
    }

    /// Of the positive examples, the fraction found (the true-positive rate).
    pub fn recall(&self) -> f64 {
        Self::ratio(self.tp, self.tp + self.r#fn)
    }

    /// Of the negative examples, the fraction wrongly flagged.
    pub fn false_positive_rate(&self) -> f64 {
        Self::ratio(self.fp, self.fp + self.tn)
    }

    /// The harmonic mean of precision and recall.
    pub fn f1(&self) -> f64 {
        let (p, r) = (self.precision(), self.recall());
        if p + r == 0.0 { 0.0 } else { 2.0 * p * r / (p + r) }
    }
}

/// The ROC curve of scores for a binary problem: (false-positive rate,
/// true-positive rate) as the threshold falls from above the highest score
/// to below the lowest. Tied scores move together, giving a diagonal step.
pub fn roc_curve(actual: &[usize], scores: &[f64]) -> Vec<(f64, f64)> {
    let positives = actual.iter().filter(|a| **a == 1).count();
    let negatives = actual.len() - positives;
    let mut order: Vec<usize> = (0..scores.len().min(actual.len())).collect();
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
    let mut points = vec![(0.0, 0.0)];
    let (mut tp, mut fp) = (0usize, 0usize);
    let mut i = 0;
    while i < order.len() {
        let score = scores[order[i]];
        while i < order.len() && scores[order[i]] == score {
            if actual[order[i]] == 1 {
                tp += 1
            } else {
                fp += 1
            }
            i += 1;
        }
        points.push((Counts::ratio(fp, negatives), Counts::ratio(tp, positives)));
    }
    points
}

/// The area under a ROC curve, by the trapezium rule. It equals the chance
/// that a random positive example scores higher than a random negative one
/// (ties counting half).
pub fn auc(actual: &[usize], scores: &[f64]) -> f64 {
    roc_curve(actual, scores).windows(2).map(|w| (w[1].0 - w[0].0) * (w[1].1 + w[0].1) / 2.0).sum()
}

/// Row indices for k-fold cross-validation: k (train, validation) pairs in
/// which every row is used for validation exactly once.
pub fn k_folds(n: usize, k: usize, rng: &mut Rng) -> Vec<(Vec<usize>, Vec<usize>)> {
    let k = k.clamp(1, n.max(1));
    let mut idx: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut idx);
    (0..k)
        .map(|f| {
            let (lo, hi) = (f * n / k, (f + 1) * n / k);
            let validation = idx[lo..hi].to_vec();
            let train = idx[..lo].iter().chain(&idx[hi..]).copied().collect();
            (train, validation)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_and_scores_match_a_worked_example() {
        // 6 positives, 4 negatives; the model finds 4 positives and wrongly flags 1 negative
        let actual = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0];
        let predicted = [1, 1, 1, 1, 0, 0, 1, 0, 0, 0];
        let c = Counts::of(&actual, &predicted);
        assert_eq!(c, Counts { tp: 4, fp: 1, tn: 3, r#fn: 2 });
        assert!((c.accuracy() - 0.7).abs() < 1e-12);
        assert!((c.precision() - 0.8).abs() < 1e-12);
        assert!((c.recall() - 4.0 / 6.0).abs() < 1e-12);
        assert!((c.f1() - 2.0 * 0.8 * (4.0 / 6.0) / (0.8 + 4.0 / 6.0)).abs() < 1e-12);
        assert!((c.false_positive_rate() - 0.25).abs() < 1e-12);
        assert_eq!(confusion(&actual, &predicted, 2), vec![vec![3, 1], vec![2, 4]]);
        // nothing predicted positive: no division by zero
        assert_eq!(Counts::of(&[1, 0], &[0, 0]).precision(), 0.0);
        assert_eq!(Counts::of(&[1, 0], &[0, 0]).f1(), 0.0);
    }

    #[test]
    fn roc_and_auc() {
        // a perfect ranking, a reversed one and a useless one
        assert_eq!(auc(&[0, 0, 1, 1], &[0.1, 0.2, 0.8, 0.9]), 1.0);
        assert_eq!(auc(&[1, 1, 0, 0], &[0.1, 0.2, 0.8, 0.9]), 0.0);
        assert_eq!(auc(&[0, 1, 0, 1], &[0.5, 0.5, 0.5, 0.5]), 0.5);
        let curve = roc_curve(&[0, 0, 1, 1], &[0.1, 0.4, 0.35, 0.8]);
        assert_eq!(curve, vec![(0.0, 0.0), (0.0, 0.5), (0.5, 0.5), (0.5, 1.0), (1.0, 1.0)]);
        assert_eq!(auc(&[0, 0, 1, 1], &[0.1, 0.4, 0.35, 0.8]), 0.75);
    }

    #[test]
    fn auc_is_the_chance_a_positive_outranks_a_negative() {
        let mut rng = Rng::new(3);
        for _ in 0..20 {
            let actual: Vec<usize> = (0..40).map(|_| rng.below(2)).collect();
            // coarse scores, so there are ties
            let scores: Vec<f64> = actual.iter().map(|a| (*a as f64 + rng.normal()).round() / 2.0).collect();
            let (mut wins, mut pairs) = (0.0, 0.0);
            for i in 0..actual.len() {
                for j in 0..actual.len() {
                    if actual[i] == 1 && actual[j] == 0 {
                        pairs += 1.0;
                        wins += if scores[i] > scores[j] {
                            1.0
                        } else if scores[i] == scores[j] {
                            0.5
                        } else {
                            0.0
                        };
                    }
                }
            }
            if pairs > 0.0 {
                assert!((auc(&actual, &scores) - wins / pairs).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn k_folds_use_every_row_for_validation_once() {
        let mut rng = Rng::new(1);
        let folds = k_folds(23, 5, &mut rng);
        assert_eq!(folds.len(), 5);
        let mut seen = [0; 23];
        for (train, validation) in &folds {
            assert_eq!(train.len() + validation.len(), 23);
            assert!((4..=5).contains(&validation.len()));
            for v in validation {
                seen[*v] += 1;
                assert!(!train.contains(v));
            }
        }
        assert!(seen.iter().all(|s| *s == 1));
        assert_eq!(k_folds(3, 10, &mut rng).len(), 3, "no more folds than rows");
    }
}
