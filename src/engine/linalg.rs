//! Linear algebra from scratch: vectors as slices, matrices as `Vec<Vec<f64>>`.

pub type Matrix = Vec<Vec<f64>>;

pub fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

pub fn sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

pub fn scale(k: f64, a: &[f64]) -> Vec<f64> {
    a.iter().map(|x| k * x).collect()
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// L1 ("Manhattan") norm: sum of absolute values.
pub fn norm_l1(a: &[f64]) -> f64 {
    a.iter().map(|x| x.abs()).sum()
}

/// L2 ("Euclidean") norm: straight-line length.
pub fn norm_l2(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

pub fn distance(a: &[f64], b: &[f64]) -> f64 {
    norm_l2(&sub(a, b))
}

/// Cosine of the angle between two vectors (0 if either has zero length).
pub fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    let (na, nb) = (norm_l2(a), norm_l2(b));
    if na == 0.0 || nb == 0.0 { 0.0 } else { (dot(a, b) / (na * nb)).clamp(-1.0, 1.0) }
}

pub fn identity(n: usize) -> Matrix {
    (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect()
}

pub fn transpose(m: &Matrix) -> Matrix {
    if m.is_empty() {
        return vec![];
    }
    (0..m[0].len()).map(|j| m.iter().map(|row| row[j]).collect()).collect()
}

/// Matrix product; `None` if the inner dimensions do not agree.
pub fn matmul(a: &Matrix, b: &Matrix) -> Option<Matrix> {
    if a.is_empty() || b.is_empty() || a[0].len() != b.len() {
        return None;
    }
    let bt = transpose(b);
    Some(a.iter().map(|row| bt.iter().map(|col| dot(row, col)).collect()).collect())
}

pub fn matvec(m: &Matrix, v: &[f64]) -> Vec<f64> {
    m.iter().map(|row| dot(row, v)).collect()
}

pub fn det2(m: &Matrix) -> f64 {
    m[0][0] * m[1][1] - m[0][1] * m[1][0]
}

/// 3x3 determinant by cofactor expansion along the first row.
pub fn det3(m: &Matrix) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

pub fn inverse2(m: &Matrix) -> Option<Matrix> {
    let d = det2(m);
    if d.abs() < 1e-12 {
        return None;
    }
    Some(vec![vec![m[1][1] / d, -m[0][1] / d], vec![-m[1][0] / d, m[0][0] / d]])
}

/// General inverse by Gauss–Jordan elimination with partial pivoting.
pub fn inverse(m: &Matrix) -> Option<Matrix> {
    let n = m.len();
    if n == 0 || m.iter().any(|r| r.len() != n) {
        return None;
    }
    let mut a: Matrix = m
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut r = row.clone();
            r.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
            r
        })
        .collect();
    for col in 0..n {
        let pivot = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[pivot][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        let p = a[col][col];
        a[col].iter_mut().for_each(|x| *x /= p);
        for row in 0..n {
            if row != col {
                let factor = a[row][col];
                if factor != 0.0 {
                    let pivot_row = a[col].clone();
                    a[row].iter_mut().zip(&pivot_row).for_each(|(x, p)| *x -= factor * p);
                }
            }
        }
    }
    Some(a.into_iter().map(|r| r[n..].to_vec()).collect())
}

/// Eigen-decomposition of a real 2x2 matrix.
#[derive(Debug, Clone, PartialEq)]
pub enum Eigen2 {
    /// Two real eigenvalues (largest first) with unit eigenvectors.
    Real { values: [f64; 2], vectors: [[f64; 2]; 2] },
    /// A complex-conjugate pair `re ± im·i` — the matrix rotates, so no real
    /// direction is left unchanged.
    Complex { re: f64, im: f64 },
}

pub fn eigen2(m: &Matrix) -> Eigen2 {
    let (a, b, c, d) = (m[0][0], m[0][1], m[1][0], m[1][1]);
    let trace = a + d;
    let det = a * d - b * c;
    let disc = trace * trace - 4.0 * det;
    if disc < -1e-12 {
        return Eigen2::Complex { re: trace / 2.0, im: (-disc).sqrt() / 2.0 };
    }
    let root = disc.max(0.0).sqrt();
    let values = [(trace + root) / 2.0, (trace - root) / 2.0];
    let vector_for = |l: f64, fallback: [f64; 2]| -> [f64; 2] {
        // (A - lI)v = 0: solve using whichever row is not (near) zero.
        let len = |v: [f64; 2]| (v[0] * v[0] + v[1] * v[1]).sqrt();
        let (r1, r2) = ([b, l - a], [l - d, c]);
        let v = if len(r1) > 1e-9 {
            r1
        } else if len(r2) > 1e-9 {
            r2
        } else {
            return fallback;
        };
        // Normalise, with the first non-zero component positive.
        let n = len(v);
        let sign = if v[0] < -1e-12 || (v[0].abs() <= 1e-12 && v[1] < 0.0) { -1.0 } else { 1.0 };
        [sign * v[0] / n + 0.0, sign * v[1] / n + 0.0]
    };
    // For a diagonal matrix the eigenvectors are the axes, ordered to match.
    let (f0, f1) = if a >= d { ([1.0, 0.0], [0.0, 1.0]) } else { ([0.0, 1.0], [1.0, 0.0]) };
    Eigen2::Real { values, vectors: [vector_for(values[0], f0), vector_for(values[1], f1)] }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn vector_basics() {
        assert_eq!(add(&[1.0, 2.0], &[3.0, -1.0]), vec![4.0, 1.0]);
        assert_eq!(sub(&[1.0, 2.0], &[3.0, -1.0]), vec![-2.0, 3.0]);
        assert_eq!(scale(3.0, &[1.0, -2.0]), vec![3.0, -6.0]);
        assert!(close(dot(&[1.0, 2.0, 3.0], &[4.0, -5.0, 6.0]), 12.0));
        assert!(close(norm_l2(&[3.0, 4.0]), 5.0));
        assert!(close(norm_l1(&[3.0, -4.0]), 7.0));
        assert!(close(distance(&[1.0, 1.0], &[4.0, 5.0]), 5.0));
    }

    #[test]
    fn cosine_and_orthogonality() {
        assert!(close(cosine_similarity(&[1.0, 0.0], &[0.0, 5.0]), 0.0));
        assert!(close(cosine_similarity(&[2.0, 2.0], &[5.0, 5.0]), 1.0));
        assert!(close(cosine_similarity(&[1.0, 2.0], &[-1.0, -2.0]), -1.0));
        assert!(close(cosine_similarity(&[0.0, 0.0], &[1.0, 2.0]), 0.0));
    }

    #[test]
    fn matrix_products() {
        let a = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let b = vec![vec![5.0, 6.0], vec![7.0, 8.0]];
        assert_eq!(matmul(&a, &b).unwrap(), vec![vec![19.0, 22.0], vec![43.0, 50.0]]);
        assert_eq!(matmul(&a, &identity(2)).unwrap(), a);
        assert_eq!(transpose(&vec![vec![1.0, 2.0, 3.0]]), vec![vec![1.0], vec![2.0], vec![3.0]]);
        assert!(matmul(&a, &vec![vec![1.0, 2.0, 3.0]]).is_none());
        assert_eq!(matvec(&a, &[1.0, 1.0]), vec![3.0, 7.0]);
    }

    #[test]
    fn determinants_and_inverses() {
        let a = vec![vec![4.0, 7.0], vec![2.0, 6.0]];
        assert!(close(det2(&a), 10.0));
        let inv = inverse2(&a).unwrap();
        let prod = matmul(&a, &inv).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!(close(prod[i][j], if i == j { 1.0 } else { 0.0 }));
            }
        }
        assert!(inverse2(&vec![vec![1.0, 2.0], vec![2.0, 4.0]]).is_none());

        let m3 = vec![vec![2.0, 0.0, 1.0], vec![1.0, 3.0, 2.0], vec![1.0, 1.0, 2.0]];
        assert!(close(det3(&m3), 6.0));
        let inv3 = inverse(&m3).unwrap();
        let prod3 = matmul(&m3, &inv3).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert!((prod3[i][j] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-9);
            }
        }
        assert!(inverse(&vec![vec![1.0, 2.0, 3.0], vec![2.0, 4.0, 6.0], vec![1.0, 0.0, 1.0]]).is_none());
    }

    #[test]
    fn eigen_decomposition() {
        // [[2,1],[1,2]] has eigenvalues 3 and 1 with vectors (1,1) and (1,-1).
        let m = vec![vec![2.0, 1.0], vec![1.0, 2.0]];
        match eigen2(&m) {
            Eigen2::Real { values, vectors } => {
                assert!(close(values[0], 3.0) && close(values[1], 1.0));
                for (l, v) in values.iter().zip(vectors.iter()) {
                    let mv = matvec(&m, v);
                    assert!(close(mv[0], l * v[0]) && close(mv[1], l * v[1]));
                }
            }
            other => panic!("expected real eigenvalues, got {other:?}"),
        }
        // Diagonal matrix: axes are eigenvectors.
        match eigen2(&vec![vec![1.0, 0.0], vec![0.0, 4.0]]) {
            Eigen2::Real { values, vectors } => {
                assert!(close(values[0], 4.0) && close(values[1], 1.0));
                assert_eq!(vectors[0], [0.0, 1.0]);
                assert_eq!(vectors[1], [1.0, 0.0]);
            }
            other => panic!("{other:?}"),
        }
        // 90-degree rotation has no real eigenvectors.
        assert!(matches!(eigen2(&vec![vec![0.0, -1.0], vec![1.0, 0.0]]), Eigen2::Complex { .. }));
        // Triangular (shear-like) matrix.
        let t = vec![vec![2.0, 0.0], vec![1.0, 3.0]];
        if let Eigen2::Real { values, vectors } = eigen2(&t) {
            for (l, v) in values.iter().zip(vectors.iter()) {
                let mv = matvec(&t, v);
                assert!(close(mv[0], l * v[0]) && close(mv[1], l * v[1]), "{l} {v:?}");
            }
        } else {
            panic!("expected real");
        }
    }
}
