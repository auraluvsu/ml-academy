//! A decision-tree classifier grown greedily with the Gini impurity.

#[derive(Debug, Clone, PartialEq)]
pub enum Node {
    Leaf {
        class: usize,
        counts: Vec<usize>,
    },
    Split {
        feature: usize,
        threshold: f64,
        counts: Vec<usize>,
        /// Rows with `x[feature] <= threshold`.
        left: Box<Node>,
        right: Box<Node>,
    },
}

/// Gini impurity: 1 − Σ pₖ². Zero when a node is pure.
pub fn gini(counts: &[usize]) -> f64 {
    let n: usize = counts.iter().sum();
    if n == 0 {
        return 0.0;
    }
    1.0 - counts.iter().map(|c| (*c as f64 / n as f64).powi(2)).sum::<f64>()
}

pub(crate) fn class_counts(ys: &[usize], rows: &[usize], classes: usize) -> Vec<usize> {
    let mut counts = vec![0; classes];
    for r in rows {
        counts[ys[*r]] += 1;
    }
    counts
}

pub(crate) fn majority(counts: &[usize]) -> usize {
    counts.iter().enumerate().max_by_key(|(i, c)| (**c, usize::MAX - *i)).map(|(i, _)| i).unwrap_or(0)
}

/// The best (feature, threshold) for a set of rows, with its weighted Gini.
pub fn best_split(xs: &[Vec<f64>], ys: &[usize], rows: &[usize], classes: usize, min_leaf: usize) -> Option<(usize, f64, f64)> {
    let features: Vec<usize> = (0..xs.first().map(|r| r.len()).unwrap_or(0)).collect();
    best_split_among(xs, ys, rows, classes, min_leaf, &features)
}

/// The best split using only the given features (a random forest tries a
/// random few at each node).
pub fn best_split_among(
    xs: &[Vec<f64>],
    ys: &[usize],
    rows: &[usize],
    classes: usize,
    min_leaf: usize,
    features: &[usize],
) -> Option<(usize, f64, f64)> {
    let n = rows.len();
    let mut best: Option<(usize, f64, f64)> = None;
    for &f in features {
        let mut sorted: Vec<usize> = rows.to_vec();
        sorted.sort_by(|a, b| xs[*a][f].total_cmp(&xs[*b][f]));
        let mut left = vec![0usize; classes];
        let mut right = class_counts(ys, rows, classes);
        for i in 0..n.saturating_sub(1) {
            let r = sorted[i];
            left[ys[r]] += 1;
            right[ys[r]] -= 1;
            let (a, b) = (xs[r][f], xs[sorted[i + 1]][f]);
            if a == b || i + 1 < min_leaf || n - i - 1 < min_leaf {
                continue;
            }
            let nl = (i + 1) as f64;
            let nr = (n - i - 1) as f64;
            let weighted = (nl * gini(&left) + nr * gini(&right)) / n as f64;
            if best.is_none_or(|b| weighted < b.2 - 1e-12) {
                best = Some((f, (a + b) / 2.0, weighted));
            }
        }
    }
    best
}

fn grow(xs: &[Vec<f64>], ys: &[usize], rows: &[usize], classes: usize, depth: usize, min_leaf: usize) -> Node {
    let counts = class_counts(ys, rows, classes);
    let leaf = Node::Leaf { class: majority(&counts), counts: counts.clone() };
    if depth == 0 || gini(&counts) == 0.0 || rows.len() < 2 * min_leaf.max(1) {
        return leaf;
    }
    match best_split(xs, ys, rows, classes, min_leaf.max(1)) {
        None => leaf,
        Some((feature, threshold, _)) => {
            let (l, r): (Vec<usize>, Vec<usize>) = rows.iter().partition(|i| xs[**i][feature] <= threshold);
            Node::Split {
                feature,
                threshold,
                counts,
                left: Box::new(grow(xs, ys, &l, classes, depth - 1, min_leaf)),
                right: Box::new(grow(xs, ys, &r, classes, depth - 1, min_leaf)),
            }
        }
    }
}

/// Grow a tree to at most `max_depth` levels of splits.
pub fn build(xs: &[Vec<f64>], ys: &[usize], classes: usize, max_depth: usize, min_leaf: usize) -> Node {
    let rows: Vec<usize> = (0..xs.len()).collect();
    grow(xs, ys, &rows, classes, max_depth, min_leaf)
}

impl Node {
    pub fn predict(&self, x: &[f64]) -> usize {
        match self {
            Node::Leaf { class, .. } => *class,
            Node::Split { feature, threshold, left, right, .. } => {
                if x[*feature] <= *threshold {
                    left.predict(x)
                } else {
                    right.predict(x)
                }
            }
        }
    }

    pub fn depth(&self) -> usize {
        match self {
            Node::Leaf { .. } => 0,
            Node::Split { left, right, .. } => 1 + left.depth().max(right.depth()),
        }
    }

    pub fn leaves(&self) -> usize {
        match self {
            Node::Leaf { .. } => 1,
            Node::Split { left, right, .. } => left.leaves() + right.leaves(),
        }
    }

    pub fn accuracy(&self, xs: &[Vec<f64>], ys: &[usize]) -> f64 {
        if xs.is_empty() {
            return 0.0;
        }
        xs.iter().zip(ys).filter(|(x, y)| self.predict(x) == **y).count() as f64 / xs.len() as f64
    }

    /// An indented text rendering, e.g. for display in a terminal.
    pub fn describe(&self, feature_names: &[&str]) -> Vec<String> {
        fn walk(node: &Node, names: &[&str], prefix: &str, label: &str, out: &mut Vec<String>) {
            match node {
                Node::Leaf { class, counts } => {
                    out.push(format!("{prefix}{label}-> class {class}  {counts:?}"));
                }
                Node::Split { feature, threshold, counts, left, right } => {
                    let name = names.get(*feature).copied().unwrap_or("x");
                    out.push(format!("{prefix}{label}{name} <= {threshold:.2}?  gini {:.2}", gini(counts)));
                    let deeper = format!("{prefix}  ");
                    walk(left, names, &deeper, "yes: ", out);
                    walk(right, names, &deeper, "no:  ", out);
                }
            }
        }
        let mut out = Vec::new();
        walk(self, feature_names, "", "", &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::rng::Rng;
    use crate::ml::data;

    #[test]
    fn gini_by_hand() {
        assert_eq!(gini(&[5, 0]), 0.0);
        assert!((gini(&[5, 5]) - 0.5).abs() < 1e-12);
        assert!((gini(&[3, 1]) - 0.375).abs() < 1e-12);
        assert!((gini(&[2, 2, 2]) - 2.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn finds_the_obvious_split() {
        let xs = vec![vec![1.0, 9.0], vec![2.0, 3.0], vec![3.0, 7.0], vec![7.0, 4.0], vec![8.0, 8.0], vec![9.0, 1.0]];
        let ys = vec![0, 0, 0, 1, 1, 1];
        let rows: Vec<usize> = (0..6).collect();
        let (feature, threshold, weighted) = best_split(&xs, &ys, &rows, 2, 1).unwrap();
        assert_eq!(feature, 0);
        assert!((threshold - 5.0).abs() < 1e-12);
        assert_eq!(weighted, 0.0);
        let tree = build(&xs, &ys, 2, 3, 1);
        assert_eq!(tree.depth(), 1);
        assert_eq!(tree.leaves(), 2);
        assert_eq!(tree.accuracy(&xs, &ys), 1.0);
        assert!(tree.describe(&["x", "y"])[0].starts_with("x <= 5.00?"));
    }

    #[test]
    fn depth_zero_is_a_majority_vote() {
        let xs = vec![vec![0.0], vec![1.0], vec![2.0]];
        let ys = vec![1, 1, 0];
        assert_eq!(build(&xs, &ys, 2, 0, 1), Node::Leaf { class: 1, counts: vec![1, 2] });
    }

    #[test]
    fn greedy_splitting_needs_extra_depth_for_xor() {
        // No single axis-aligned cut helps on XOR, so the greedy first splits
        // are poor; a few more levels are needed before the pattern emerges.
        let mut rng = Rng::new(51);
        let d = data::xor_cloud(200, 0.12, &mut rng);
        let shallow = build(&d.x, &d.y, 2, 1, 1);
        let deep = build(&d.x, &d.y, 2, 6, 1);
        assert!(shallow.accuracy(&d.x, &d.y) < 0.8);
        assert!(deep.accuracy(&d.x, &d.y) > 0.95);
    }

    #[test]
    fn deep_trees_memorise_noisy_data() {
        let mut rng = Rng::new(52);
        let (train, test) = data::two_blobs(80, 1.6, 1.0, &mut rng).split(0.3, &mut rng);
        let deep = build(&train.x, &train.y, 2, 20, 1);
        assert_eq!(deep.accuracy(&train.x, &train.y), 1.0);
        assert!(deep.accuracy(&test.x, &test.y) < 1.0);
        let pruned = build(&train.x, &train.y, 2, 20, 10);
        assert!(pruned.leaves() < deep.leaves());
    }
}
