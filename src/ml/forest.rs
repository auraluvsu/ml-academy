//! A random forest: many decision trees, each grown on a bootstrap sample of
//! the rows and choosing each split from a random subset of the features,
//! then voting. The randomness makes the trees' mistakes differ, so the vote
//! is steadier than any one tree.

use super::tree::{Node, best_split_among, class_counts, gini, majority};
use crate::engine::rng::Rng;

#[derive(Debug, Clone)]
pub struct Forest {
    pub trees: Vec<Node>,
    pub classes: usize,
}

/// Settings for growing a forest.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    pub trees: usize,
    pub max_depth: usize,
    pub min_leaf: usize,
    /// Features tried at each split; `None` means sqrt(features), rounded up.
    pub max_features: Option<usize>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { trees: 25, max_depth: 8, min_leaf: 1, max_features: None }
    }
}

/// Draw `n` row indices with replacement.
pub fn bootstrap(n: usize, rng: &mut Rng) -> Vec<usize> {
    (0..n).map(|_| rng.below(n)).collect()
}

#[allow(clippy::too_many_arguments)]
fn grow(
    xs: &[Vec<f64>],
    ys: &[usize],
    rows: &[usize],
    classes: usize,
    depth: usize,
    min_leaf: usize,
    max_features: usize,
    rng: &mut Rng,
) -> Node {
    let counts = class_counts(ys, rows, classes);
    let leaf = Node::Leaf { class: majority(&counts), counts: counts.clone() };
    if depth == 0 || gini(&counts) == 0.0 || rows.len() < 2 * min_leaf.max(1) {
        return leaf;
    }
    let mut features: Vec<usize> = (0..xs[0].len()).collect();
    rng.shuffle(&mut features);
    features.truncate(max_features.max(1));
    match best_split_among(xs, ys, rows, classes, min_leaf.max(1), &features) {
        None => leaf,
        Some((feature, threshold, _)) => {
            let (l, r): (Vec<usize>, Vec<usize>) = rows.iter().partition(|i| xs[**i][feature] <= threshold);
            Node::Split {
                feature,
                threshold,
                counts,
                left: Box::new(grow(xs, ys, &l, classes, depth - 1, min_leaf, max_features, rng)),
                right: Box::new(grow(xs, ys, &r, classes, depth - 1, min_leaf, max_features, rng)),
            }
        }
    }
}

impl Forest {
    pub fn fit(xs: &[Vec<f64>], ys: &[usize], classes: usize, settings: Settings, rng: &mut Rng) -> Forest {
        let features = xs.first().map_or(0, Vec::len);
        let max_features = settings.max_features.unwrap_or_else(|| (features as f64).sqrt().ceil() as usize);
        let trees = (0..settings.trees)
            .map(|_| {
                let rows = bootstrap(xs.len(), rng);
                grow(xs, ys, &rows, classes, settings.max_depth, settings.min_leaf, max_features, rng)
            })
            .collect();
        Forest { trees, classes }
    }

    /// The fraction of trees voting for each class.
    pub fn votes(&self, x: &[f64]) -> Vec<f64> {
        let mut v = vec![0.0; self.classes];
        for t in &self.trees {
            v[t.predict(x)] += 1.0;
        }
        let n = self.trees.len().max(1) as f64;
        v.into_iter().map(|c| c / n).collect()
    }

    pub fn predict(&self, x: &[f64]) -> usize {
        super::argmax(&self.votes(x))
    }

    pub fn accuracy(&self, xs: &[Vec<f64>], ys: &[usize]) -> f64 {
        xs.iter().zip(ys).filter(|(x, y)| self.predict(x) == **y).count() as f64 / xs.len().max(1) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::{data, tree};

    #[test]
    fn bootstrap_samples_with_replacement() {
        let mut rng = Rng::new(1);
        let rows = bootstrap(1000, &mut rng);
        assert_eq!(rows.len(), 1000);
        let mut unique = rows.clone();
        unique.sort();
        unique.dedup();
        // on average 1 - 1/e = 63% of rows appear at least once
        assert!((550..720).contains(&unique.len()), "{}", unique.len());
    }

    #[test]
    fn a_forest_beats_a_single_deep_tree_on_noisy_data() {
        let mut total = (0.0, 0.0);
        for seed in 0..5 {
            let mut rng = Rng::new(100 + seed);
            let (train, test) = data::moons(300, 0.35, &mut rng).split(0.4, &mut rng);
            let single = tree::build(&train.x, &train.y, 2, 12, 1);
            let forest =
                Forest::fit(&train.x, &train.y, 2, Settings { trees: 40, max_features: Some(1), ..Default::default() }, &mut rng);
            total.0 += single.accuracy(&test.x, &test.y);
            total.1 += forest.accuracy(&test.x, &test.y);
        }
        assert!(total.1 > total.0, "forest {:.3} vs tree {:.3} (summed over 5 runs)", total.1, total.0);
        assert!(total.1 / 5.0 > 0.8);
    }

    #[test]
    fn votes_are_fractions_of_the_trees() {
        let mut rng = Rng::new(3);
        let d = data::two_blobs(30, 4.0, 0.5, &mut rng);
        let forest = Forest::fit(&d.x, &d.y, 2, Settings { trees: 10, ..Default::default() }, &mut rng);
        let v = forest.votes(&d.x[0]);
        assert!((v.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(v.iter().all(|f| (f * 10.0 - (f * 10.0).round()).abs() < 1e-9));
        assert!(forest.accuracy(&d.x, &d.y) > 0.95);
    }
}
