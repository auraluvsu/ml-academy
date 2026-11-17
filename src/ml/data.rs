//! Synthetic datasets, all generated in-process so the binary needs no files.

use crate::engine::rng::Rng;

/// A labelled dataset: feature rows plus an integer class per row.
#[derive(Debug, Clone, Default)]
pub struct Labeled {
    pub x: Vec<Vec<f64>>,
    pub y: Vec<usize>,
    pub classes: usize,
}

impl Labeled {
    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    fn push(&mut self, x: Vec<f64>, y: usize) {
        self.x.push(x);
        self.y.push(y);
    }

    /// Shuffle, then split off `test_fraction` of the rows as a test set.
    pub fn split(mut self, test_fraction: f64, rng: &mut Rng) -> (Labeled, Labeled) {
        let mut idx: Vec<usize> = (0..self.len()).collect();
        rng.shuffle(&mut idx);
        let n_test = ((self.len() as f64) * test_fraction).round() as usize;
        let mut train = Labeled { classes: self.classes, ..Default::default() };
        let mut test = Labeled { classes: self.classes, ..Default::default() };
        for (k, i) in idx.into_iter().enumerate() {
            let row = std::mem::take(&mut self.x[i]);
            if k < n_test { test.push(row, self.y[i]) } else { train.push(row, self.y[i]) }
        }
        (train, test)
    }
}

/// Synthetic housing data. `x` is floor area in units of 100 m², `y` is the
/// price in units of £100k. The true relationship is price = 0.5 + 1.6·area.
pub const HOUSING_TRUE_W: f64 = 1.6;
pub const HOUSING_TRUE_B: f64 = 0.5;

pub fn housing(n: usize, noise: f64, rng: &mut Rng) -> (Vec<f64>, Vec<f64>) {
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for _ in 0..n {
        let x = rng.range(0.3, 2.0);
        xs.push(x);
        ys.push(HOUSING_TRUE_B + HOUSING_TRUE_W * x + noise * rng.normal());
    }
    (xs, ys)
}

/// Gaussian blobs around the given centres; class = centre index.
pub fn blobs(centres: &[(f64, f64)], n_per: usize, spread: f64, rng: &mut Rng) -> Labeled {
    let mut d = Labeled { classes: centres.len(), ..Default::default() };
    for (c, (cx, cy)) in centres.iter().enumerate() {
        for _ in 0..n_per {
            d.push(vec![cx + spread * rng.normal(), cy + spread * rng.normal()], c);
        }
    }
    d
}

/// Two blobs placed symmetrically, `separation` apart along a diagonal.
pub fn two_blobs(n_per: usize, separation: f64, spread: f64, rng: &mut Rng) -> Labeled {
    let h = separation / 2.0 * std::f64::consts::FRAC_1_SQRT_2;
    blobs(&[(-h, -h), (h, h)], n_per, spread, rng)
}

/// The four XOR points: output 1 when exactly one input is 1.
pub fn xor4() -> Labeled {
    Labeled { x: vec![vec![0.0, 0.0], vec![0.0, 1.0], vec![1.0, 0.0], vec![1.0, 1.0]], y: vec![0, 1, 1, 0], classes: 2 }
}

/// XOR as point clouds: opposite quadrants share a class.
pub fn xor_cloud(n: usize, noise: f64, rng: &mut Rng) -> Labeled {
    let mut d = Labeled { classes: 2, ..Default::default() };
    for i in 0..n {
        let (qx, qy) = (i % 2, (i / 2) % 2);
        let x = qx as f64 + noise * rng.normal();
        let y = qy as f64 + noise * rng.normal();
        d.push(vec![x, y], qx ^ qy);
    }
    d
}

/// An inner disc (class 0) surrounded by a ring (class 1).
pub fn circles(n: usize, noise: f64, rng: &mut Rng) -> Labeled {
    let mut d = Labeled { classes: 2, ..Default::default() };
    for i in 0..n {
        let class = i % 2;
        let radius = if class == 0 { 0.35 * rng.uniform().sqrt() } else { 1.0 };
        let angle = rng.range(0.0, 2.0 * std::f64::consts::PI);
        d.push(vec![radius * angle.cos() + noise * rng.normal(), radius * angle.sin() + noise * rng.normal()], class);
    }
    d
}

/// Two interleaving half-moons.
pub fn moons(n: usize, noise: f64, rng: &mut Rng) -> Labeled {
    let mut d = Labeled { classes: 2, ..Default::default() };
    for i in 0..n {
        let class = i % 2;
        let t = rng.range(0.0, std::f64::consts::PI);
        let (x, y) = if class == 0 { (t.cos(), t.sin()) } else { (1.0 - t.cos(), 0.5 - t.sin()) };
        d.push(vec![x - 0.5 + noise * rng.normal(), y - 0.25 + noise * rng.normal()], class);
    }
    d
}

pub const PATTERN_NAMES: [&str; 4] = ["horizontal", "vertical", "diagonal \\", "diagonal /"];

/// 3x3 "images" of straight lines with pixel noise: horizontal bars,
/// vertical bars and the two diagonals. Nine features, four classes.
pub fn patterns(n_per_class: usize, noise: f64, rng: &mut Rng) -> Labeled {
    let mut d = Labeled { classes: 4, ..Default::default() };
    for class in 0..4 {
        for _ in 0..n_per_class {
            let mut img = [0.0f64; 9];
            let k = rng.below(3);
            for j in 0..3 {
                let cell = match class {
                    0 => k * 3 + j,       // row k
                    1 => j * 3 + k,       // column k
                    2 => j * 3 + j,       // main diagonal
                    _ => j * 3 + (2 - j), // anti-diagonal
                };
                img[cell] = 1.0;
            }
            let row: Vec<f64> = img.iter().map(|p| (p + noise * rng.normal()).clamp(-0.5, 1.5)).collect();
            d.push(row, class);
        }
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn housing_follows_the_true_line_without_noise() {
        let mut rng = Rng::new(1);
        let (x, y) = housing(50, 0.0, &mut rng);
        for (x, y) in x.iter().zip(&y) {
            assert!((y - (HOUSING_TRUE_B + HOUSING_TRUE_W * x)).abs() < 1e-12);
            assert!((0.3..2.0).contains(x));
        }
    }

    #[test]
    fn split_keeps_every_row_once() {
        let mut rng = Rng::new(2);
        let d = two_blobs(50, 3.0, 0.5, &mut rng);
        let (train, test) = d.split(0.2, &mut rng);
        assert_eq!(train.len(), 80);
        assert_eq!(test.len(), 20);
        assert_eq!(train.classes, 2);
        assert!(train.x.iter().all(|r| r.len() == 2));
    }

    #[test]
    fn xor_labels() {
        let d = xor4();
        for (x, y) in d.x.iter().zip(&d.y) {
            assert_eq!(*y, ((x[0] as usize) ^ (x[1] as usize)));
        }
        let mut rng = Rng::new(3);
        let c = xor_cloud(40, 0.05, &mut rng);
        for (x, y) in c.x.iter().zip(&c.y) {
            assert_eq!(*y, ((x[0].round() as usize) ^ (x[1].round() as usize)));
        }
    }

    #[test]
    fn generators_have_balanced_classes() {
        let mut rng = Rng::new(4);
        for d in [circles(100, 0.05, &mut rng), moons(100, 0.05, &mut rng)] {
            assert_eq!(d.y.iter().filter(|c| **c == 0).count(), 50);
        }
        let p = patterns(10, 0.1, &mut rng);
        assert_eq!(p.len(), 40);
        assert!(p.x.iter().all(|r| r.len() == 9));
        for c in 0..4 {
            assert_eq!(p.y.iter().filter(|y| **y == c).count(), 10);
        }
    }
}
