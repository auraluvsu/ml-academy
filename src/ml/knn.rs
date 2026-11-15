//! k-nearest neighbours: classify a point by a vote among its closest
//! training examples. There is no training step at all.

use crate::engine::linalg::distance;

#[derive(Debug, Clone, PartialEq)]
pub struct Vote {
    pub class: usize,
    /// Votes received by each class.
    pub votes: Vec<usize>,
    /// Indices of the k nearest training points, closest first.
    pub neighbours: Vec<usize>,
}

pub fn classify(xs: &[Vec<f64>], ys: &[usize], classes: usize, query: &[f64], k: usize) -> Vote {
    let mut order: Vec<(f64, usize)> = xs.iter().enumerate().map(|(i, x)| (distance(x, query), i)).collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0));
    let neighbours: Vec<usize> = order.iter().take(k.max(1)).map(|p| p.1).collect();
    let mut votes = vec![0; classes.max(1)];
    for i in &neighbours {
        votes[ys[*i]] += 1;
    }
    // Ties go to the class of the nearest neighbour among the tied classes.
    let best = *votes.iter().max().unwrap_or(&0);
    let class = neighbours.iter().map(|i| ys[*i]).find(|c| votes[*c] == best).unwrap_or(0);
    Vote { class, votes, neighbours }
}

pub fn accuracy(train_x: &[Vec<f64>], train_y: &[usize], classes: usize, xs: &[Vec<f64>], ys: &[usize], k: usize) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.iter().zip(ys).filter(|(x, y)| classify(train_x, train_y, classes, x, k).class == **y).count() as f64
        / xs.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::rng::Rng;
    use crate::ml::data;

    #[test]
    fn votes_by_hand() {
        let xs = vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0], vec![5.0, 5.0], vec![6.0, 5.0]];
        let ys = vec![0, 0, 1, 1, 1];
        let v = classify(&xs, &ys, 2, &[0.2, 0.1], 3);
        assert_eq!(v.neighbours, vec![0, 1, 2]);
        assert_eq!(v.votes, vec![2, 1]);
        assert_eq!(v.class, 0);
        // with k = 5 the far-away majority wins
        assert_eq!(classify(&xs, &ys, 2, &[0.2, 0.1], 5).class, 1);
        // k = 1 copies the single nearest point
        assert_eq!(classify(&xs, &ys, 2, &[5.4, 5.0], 1).class, 1);
    }

    #[test]
    fn k_of_one_memorises_the_training_set() {
        let mut rng = Rng::new(31);
        let d = data::blobs(&[(0.0, 0.0), (2.0, 2.0), (0.0, 3.0)], 30, 0.9, &mut rng);
        assert_eq!(accuracy(&d.x, &d.y, 3, &d.x, &d.y, 1), 1.0);
    }

    #[test]
    fn generalises_on_separated_blobs() {
        let mut rng = Rng::new(32);
        let (train, test) = data::blobs(&[(0.0, 0.0), (4.0, 4.0), (0.0, 5.0)], 40, 0.7, &mut rng).split(0.25, &mut rng);
        assert!(accuracy(&train.x, &train.y, 3, &test.x, &test.y, 5) > 0.9);
    }
}
