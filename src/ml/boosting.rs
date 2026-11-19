//! Gradient boosting with small regression trees.
//!
//! The model is a sum: a constant, then many shallow trees, each fitted to
//! the **negative gradient of the loss** with respect to the current
//! prediction and added with a small learning rate. For squared error the
//! negative gradient is the residual y − F(x), so each tree fixes what the
//! ones before it got wrong. For binary log-loss it is y − p.

use super::sigmoid;

/// A regression tree: each leaf holds a number.
#[derive(Debug, Clone, PartialEq)]
pub enum RegTree {
    Leaf(f64),
    Split { feature: usize, threshold: f64, left: Box<RegTree>, right: Box<RegTree> },
}

impl RegTree {
    pub fn predict(&self, x: &[f64]) -> f64 {
        match self {
            RegTree::Leaf(v) => *v,
            RegTree::Split { feature, threshold, left, right } => {
                if x[*feature] <= *threshold {
                    left.predict(x)
                } else {
                    right.predict(x)
                }
            }
        }
    }
}

/// The split of `rows` that most reduces the squared error of `targets`, as
/// (feature, threshold, reduction).
fn best_split(xs: &[Vec<f64>], targets: &[f64], rows: &[usize], min_leaf: usize) -> Option<(usize, f64, f64)> {
    let n = rows.len();
    let total: f64 = rows.iter().map(|r| targets[*r]).sum();
    let mut best: Option<(usize, f64, f64)> = None;
    for f in 0..xs.first().map_or(0, Vec::len) {
        let mut sorted = rows.to_vec();
        sorted.sort_by(|a, b| xs[*a][f].total_cmp(&xs[*b][f]));
        let mut left = 0.0;
        for i in 0..n.saturating_sub(1) {
            left += targets[sorted[i]];
            let (a, b) = (xs[sorted[i]][f], xs[sorted[i + 1]][f]);
            if a == b || i + 1 < min_leaf || n - i - 1 < min_leaf {
                continue;
            }
            let (nl, nr) = ((i + 1) as f64, (n - i - 1) as f64);
            // squared error falls by sum_l^2/n_l + sum_r^2/n_r - sum^2/n
            let gain = left * left / nl + (total - left).powi(2) / nr - total * total / n as f64;
            if best.is_none_or(|b| gain > b.2 + 1e-12) {
                best = Some((f, (a + b) / 2.0, gain));
            }
        }
    }
    best
}

/// Grow a regression tree on `targets`; `leaf` gives the value of a leaf
/// holding the given rows.
pub fn grow(
    xs: &[Vec<f64>],
    targets: &[f64],
    rows: &[usize],
    depth: usize,
    min_leaf: usize,
    leaf: &dyn Fn(&[usize]) -> f64,
) -> RegTree {
    if depth == 0 || rows.len() < 2 * min_leaf.max(1) {
        return RegTree::Leaf(leaf(rows));
    }
    match best_split(xs, targets, rows, min_leaf.max(1)) {
        Some((feature, threshold, gain)) if gain > 1e-12 => {
            let (l, r): (Vec<usize>, Vec<usize>) = rows.iter().partition(|i| xs[**i][feature] <= threshold);
            RegTree::Split {
                feature,
                threshold,
                left: Box::new(grow(xs, targets, &l, depth - 1, min_leaf, leaf)),
                right: Box::new(grow(xs, targets, &r, depth - 1, min_leaf, leaf)),
            }
        }
        _ => RegTree::Leaf(leaf(rows)),
    }
}

/// What a boosted model predicts, and how it is trained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Loss {
    /// Regression with squared error.
    Squared,
    /// Binary classification (labels 0 and 1) with log-loss; the model's
    /// output is the log-odds of class 1.
    Logistic,
}

#[derive(Debug, Clone)]
pub struct Boosted {
    pub loss: Loss,
    pub base: f64,
    pub learning_rate: f64,
    pub trees: Vec<RegTree>,
}

impl Boosted {
    /// F(x): the base value plus every tree, scaled by the learning rate.
    pub fn raw(&self, x: &[f64]) -> f64 {
        self.base + self.learning_rate * self.trees.iter().map(|t| t.predict(x)).sum::<f64>()
    }

    /// The prediction: F(x) for regression, P(class 1) for classification.
    pub fn predict(&self, x: &[f64]) -> f64 {
        match self.loss {
            Loss::Squared => self.raw(x),
            Loss::Logistic => sigmoid(self.raw(x)),
        }
    }

    /// Fit `rounds` trees of at most `depth` levels. `ys` are the targets
    /// (0 or 1 for `Loss::Logistic`).
    pub fn fit(xs: &[Vec<f64>], ys: &[f64], loss: Loss, rounds: usize, depth: usize, learning_rate: f64) -> Boosted {
        let n = xs.len().max(1) as f64;
        let mean = ys.iter().sum::<f64>() / n;
        let base = match loss {
            Loss::Squared => mean,
            Loss::Logistic => {
                let p = mean.clamp(1e-6, 1.0 - 1e-6);
                (p / (1.0 - p)).ln()
            }
        };
        let mut model = Boosted { loss, base, learning_rate, trees: Vec::new() };
        let rows: Vec<usize> = (0..xs.len()).collect();
        let mut raw: Vec<f64> = vec![base; xs.len()];
        for _ in 0..rounds {
            // the negative gradient of the loss at the current predictions
            let p: Vec<f64> = raw.iter().map(|f| if loss == Loss::Logistic { sigmoid(*f) } else { *f }).collect();
            let residual: Vec<f64> = ys.iter().zip(&p).map(|(y, p)| y - p).collect();
            let tree = match loss {
                Loss::Squared => grow(xs, &residual, &rows, depth, 1, &|leaf: &[usize]| {
                    leaf.iter().map(|r| residual[*r]).sum::<f64>() / leaf.len().max(1) as f64
                }),
                // a Newton step for each leaf: sum of (y - p) / sum of p(1 - p)
                Loss::Logistic => grow(xs, &residual, &rows, depth, 1, &|leaf: &[usize]| {
                    let num: f64 = leaf.iter().map(|r| residual[*r]).sum();
                    let den: f64 = leaf.iter().map(|r| p[*r] * (1.0 - p[*r])).sum();
                    if den > 1e-12 { num / den } else { 0.0 }
                }),
            };
            for (i, x) in xs.iter().enumerate() {
                raw[i] += learning_rate * tree.predict(x);
            }
            model.trees.push(tree);
        }
        model
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::rng::Rng;
    use crate::ml::data;

    fn mse(model: &Boosted, xs: &[Vec<f64>], ys: &[f64]) -> f64 {
        xs.iter().zip(ys).map(|(x, y)| (model.predict(x) - y).powi(2)).sum::<f64>() / xs.len() as f64
    }

    #[test]
    fn a_regression_tree_splits_where_the_error_falls_most() {
        let xs: Vec<Vec<f64>> = [1.0, 2.0, 3.0, 10.0, 11.0, 12.0].iter().map(|v| vec![*v]).collect();
        let ys = [1.0, 1.0, 1.0, 5.0, 5.0, 5.0];
        let rows: Vec<usize> = (0..6).collect();
        let mean = |r: &[usize]| r.iter().map(|i| ys[*i]).sum::<f64>() / r.len() as f64;
        let tree = grow(&xs, &ys, &rows, 1, 1, &mean);
        assert_eq!(
            tree,
            RegTree::Split {
                feature: 0,
                threshold: 6.5,
                left: Box::new(RegTree::Leaf(1.0)),
                right: Box::new(RegTree::Leaf(5.0))
            }
        );
    }

    #[test]
    fn boosting_regression_keeps_reducing_the_training_error() {
        let mut rng = Rng::new(8);
        let xs: Vec<Vec<f64>> = (0..120).map(|_| vec![rng.range(0.0, 6.0)]).collect();
        let ys: Vec<f64> = xs.iter().map(|x| x[0].sin() + 0.1 * rng.normal()).collect();
        let none = Boosted::fit(&xs, &ys, Loss::Squared, 0, 2, 0.3);
        let mean = ys.iter().sum::<f64>() / ys.len() as f64;
        assert!((none.predict(&[1.0]) - mean).abs() < 1e-12, "no trees: predicts the mean");
        let mut previous = mse(&none, &xs, &ys);
        for rounds in [5, 20, 60] {
            let m = Boosted::fit(&xs, &ys, Loss::Squared, rounds, 2, 0.3);
            let e = mse(&m, &xs, &ys);
            assert!(e < previous, "{rounds} rounds: {e} vs {previous}");
            previous = e;
        }
        assert!(previous < 0.03, "fits sin(x) closely: {previous}");
    }

    #[test]
    fn boosting_classifies_curved_classes() {
        let mut rng = Rng::new(12);
        let (train, test) = data::circles(400, 0.08, &mut rng).split(0.3, &mut rng);
        let ys: Vec<f64> = train.y.iter().map(|y| *y as f64).collect();
        let model = Boosted::fit(&train.x, &ys, Loss::Logistic, 60, 3, 0.3);
        let right = test.x.iter().zip(&test.y).filter(|(x, y)| usize::from(model.predict(x) >= 0.5) == **y).count();
        assert!(right as f64 / test.len() as f64 > 0.9, "{right}/{}", test.len());
        // the starting point is the log-odds of the class balance
        let p = ys.iter().sum::<f64>() / ys.len() as f64;
        assert!((model.base - (p / (1.0 - p)).ln()).abs() < 1e-12);
        assert!(train.x.iter().all(|x| (0.0..=1.0).contains(&model.predict(x))));
    }
}
