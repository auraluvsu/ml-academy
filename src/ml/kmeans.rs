//! k-means clustering (Lloyd's algorithm): alternate between assigning each
//! point to its nearest centroid and moving each centroid to the mean of its
//! points. No labels are used — this is unsupervised learning.

use crate::engine::linalg::distance;
use crate::engine::rng::Rng;

#[derive(Debug, Clone)]
pub struct KMeans {
    pub centroids: Vec<Vec<f64>>,
    pub assignment: Vec<usize>,
}

impl KMeans {
    /// Start with `k` distinct data points chosen at random as centroids.
    pub fn init(points: &[Vec<f64>], k: usize, rng: &mut Rng) -> Self {
        let mut idx: Vec<usize> = (0..points.len()).collect();
        rng.shuffle(&mut idx);
        let centroids = idx.into_iter().take(k.max(1)).map(|i| points[i].clone()).collect();
        let mut km = KMeans { centroids, assignment: vec![0; points.len()] };
        km.assign(points);
        km
    }

    fn nearest(&self, p: &[f64]) -> usize {
        self.centroids
            .iter()
            .enumerate()
            .min_by(|a, b| distance(a.1, p).total_cmp(&distance(b.1, p)))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    /// Assignment step. Returns how many points changed cluster.
    pub fn assign(&mut self, points: &[Vec<f64>]) -> usize {
        let mut changed = 0;
        for (i, p) in points.iter().enumerate() {
            let c = self.nearest(p);
            if self.assignment[i] != c {
                self.assignment[i] = c;
                changed += 1;
            }
        }
        changed
    }

    /// Update step. Returns the largest distance any centroid moved.
    pub fn update(&mut self, points: &[Vec<f64>]) -> f64 {
        let mut moved: f64 = 0.0;
        for c in 0..self.centroids.len() {
            let members: Vec<&Vec<f64>> =
                points.iter().zip(&self.assignment).filter(|(_, a)| **a == c).map(|(p, _)| p).collect();
            if members.is_empty() {
                continue; // an empty cluster keeps its centroid
            }
            let dims = self.centroids[c].len();
            let mean: Vec<f64> =
                (0..dims).map(|d| members.iter().map(|p| p[d]).sum::<f64>() / members.len() as f64).collect();
            moved = moved.max(distance(&mean, &self.centroids[c]));
            self.centroids[c] = mean;
        }
        moved
    }

    /// Within-cluster sum of squared distances — the quantity k-means minimises.
    pub fn inertia(&self, points: &[Vec<f64>]) -> f64 {
        points.iter().zip(&self.assignment).map(|(p, a)| distance(p, &self.centroids[*a]).powi(2)).sum()
    }

    /// Run to convergence; returns the number of iterations used.
    pub fn fit(&mut self, points: &[Vec<f64>], max_iter: usize) -> usize {
        for it in 1..=max_iter {
            let moved = self.update(points);
            let changed = self.assign(points);
            if changed == 0 && moved < 1e-9 {
                return it;
            }
        }
        max_iter
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::data;

    #[test]
    fn one_iteration_by_hand() {
        let pts = vec![vec![0.0, 0.0], vec![0.0, 2.0], vec![10.0, 0.0], vec![10.0, 2.0]];
        let mut km = KMeans { centroids: vec![vec![1.0, 1.0], vec![8.0, 1.0]], assignment: vec![0; 4] };
        km.assign(&pts);
        assert_eq!(km.assignment, vec![0, 0, 1, 1]);
        km.update(&pts);
        assert_eq!(km.centroids, vec![vec![0.0, 1.0], vec![10.0, 1.0]]);
        assert!((km.inertia(&pts) - 4.0).abs() < 1e-12);
    }

    #[test]
    fn inertia_never_increases_and_clusters_are_recovered() {
        let mut rng = Rng::new(41);
        let d = data::blobs(&[(0.0, 0.0), (6.0, 0.0), (3.0, 6.0)], 40, 0.6, &mut rng);
        // A random start can stall in a poor local optimum, so (as in
        // practice) keep the best of several restarts.
        let mut best: Option<KMeans> = None;
        for _ in 0..5 {
            let mut km = KMeans::init(&d.x, 3, &mut rng);
            let mut last = km.inertia(&d.x);
            for _ in 0..50 {
                km.update(&d.x);
                km.assign(&d.x);
                let now = km.inertia(&d.x);
                assert!(now <= last + 1e-9);
                last = now;
            }
            if best.as_ref().is_none_or(|b| last < b.inertia(&d.x)) {
                best = Some(km);
            }
        }
        let km = best.unwrap();
        // every true blob should map onto exactly one cluster
        for class in 0..3 {
            let ids: Vec<usize> =
                d.y.iter().zip(&km.assignment).filter(|(y, _)| **y == class).map(|(_, a)| *a).collect();
            let first = ids[0];
            let agree = ids.iter().filter(|a| **a == first).count();
            assert!(agree as f64 / ids.len() as f64 > 0.95);
        }
    }

    #[test]
    fn more_clusters_means_lower_inertia() {
        let mut rng = Rng::new(42);
        let d = data::blobs(&[(0.0, 0.0), (6.0, 0.0), (3.0, 6.0)], 30, 0.6, &mut rng);
        let fit = |k: usize, rng: &mut Rng| {
            (0..6)
                .map(|_| {
                    let mut km = KMeans::init(&d.x, k, rng);
                    km.fit(&d.x, 100);
                    km.inertia(&d.x)
                })
                .fold(f64::INFINITY, f64::min)
        };
        let (i1, i3, i5) = (fit(1, &mut rng), fit(3, &mut rng), fit(5, &mut rng));
        assert!(i1 > i3 && i3 > i5);
        // the "elbow": going 1 -> 3 helps far more than 3 -> 5
        assert!((i1 - i3) > 5.0 * (i3 - i5));
    }
}
