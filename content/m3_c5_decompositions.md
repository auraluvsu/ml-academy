%% CHAPTER: Matrix decompositions: PCA and the SVD
%% LABS: transform
%% LESSON: Covariance and principal component analysis
# Covariance and principal component analysis

Real data has many features, and they are rarely independent: height and weight rise together, neighbouring pixels have similar brightness. **Principal component analysis** (PCA) finds the directions along which the data varies most, so you can describe it with fewer numbers while losing as little as possible. It is the eigenvector idea of lesson 3.4.2 put to work on data.

## Centring and variance

First subtract each feature's mean, so the data is **centred** on the origin. The **variance** of a feature is then the average of its squared values. (This lesson divides by `n`; many libraries divide by `n - 1`, which matters only for small samples.)

## Covariance: do two features move together?

The **covariance** of two features is the average product of their centred values:

```
  cov(x, y) = average of  (x - x_mean)(y - y_mean)

  positive:  big x tends to come with big y
  negative:  big x tends to come with small y
  zero:      no linear relationship
```

### Worked example

Four points: `(2, 1), (3, 3), (4, 2), (5, 4)`. The means are `3.5` and `2.5`.

```
  centred x:   -1.5   -0.5    0.5    1.5
  centred y:   -1.5    0.5   -0.5    1.5
  product:     2.25  -0.25  -0.25   2.25

  var(x) = (2.25 + 0.25 + 0.25 + 2.25) / 4 = 1.25
  var(y) = 1.25           cov(x, y) = (2.25 - 0.25 - 0.25 + 2.25) / 4 = 1.0
```

## The covariance matrix

Put the variances on the diagonal and the covariances off it. For centred data in an `n x d` matrix `X` (one row per example), it is `C = (1/n) X^T X`:

```
        | var(x)     cov(x, y) |   | 1.25  1.00 |
  C  =  |                      | = |            |
        | cov(y, x)  var(y)    |   | 1.00  1.25 |
```

`C` is symmetric, so its eigenvectors are perpendicular to each other.

## Principal components are eigenvectors

The variance of the data along a unit direction `u` is `u^T C u`. The direction that maximises it is the eigenvector of `C` with the largest eigenvalue, and that eigenvalue **is** the variance along it.

```
  C = | 1.25  1.00 |     eigenvalues:   2.25 and 0.25
      | 1.00  1.25 |     eigenvectors:  (1, 1)/sqrt(2) and (1, -1)/sqrt(2)

         y                       PC1 = (1, 1)/sqrt(2)
         |          o   .        variance 2.25
         |      o   .
         |  ----.---------- x
         |  .   o
         .  o                    PC2 = (1, -1)/sqrt(2)
                                 variance 0.25
```

- The **principal components** are the eigenvectors, sorted by eigenvalue.
- The **explained variance ratio** of a component is its eigenvalue divided by the total: here `2.25 / 2.5 = 0.9`. The first component alone keeps 90% of the variance.

## Reducing dimensions

To keep `k` dimensions, project each centred point onto the top `k` components with dot products. The point `(5, 4)` is `(1.5, 1.5)` after centring:

```
  coordinate along PC1 = (1.5, 1.5) · (1, 1)/sqrt(2) = 3/sqrt(2) = 2.12
```

One number now stands in for two, and almost nothing is lost. With images of thousands of pixels, a few dozen components often keep most of the variance.

## Standardise first

PCA chases variance, so a feature measured in larger units dominates: income in pounds would swamp age in years. Unless the features share units, divide each by its standard deviation before PCA.

> Typing answers: give the eigenvalues as a list, largest first, such as `4, 2`.
%% PROBLEMS
Q: A feature takes the values 1, 2, 3 and 6.
P: What is its mean?
A: num 3
V: (1 + 2 + 3 + 6) / 4
P: What is its variance? (Divide by n.)
A: num 3.5
V: ((1-3)^2 + (2-3)^2 + (3-3)^2 + (6-3)^2) / 4
H: Centre the values, square them, then average.
S: Mean = 12 / 4 = **3**.
S: Centred values -2, -1, 0, 3; squares 4, 1, 0, 9; variance = 14 / 4 = **3.5**.

Q: x = (1, 2, 3) and y = (2, 4, 6). Find cov(x, y), dividing by n.
A: num 4/3 ~0.001
V: ((1-2)*(2-4) + (2-2)*(4-4) + (3-2)*(6-4)) / 3
H: The means are 2 and 4. Average the products of the centred values.
S: Centred x: -1, 0, 1. Centred y: -2, 0, 2. Products: 2, 0, 2.
S: cov(x, y) = 4 / 3 = **4/3**. Positive: y rises with x (here exactly y = 2x).

Q: A covariance matrix is C = [[3, 1], [1, 3]].
P: Give its eigenvalues, largest first.
A: list 4, 2
P: What fraction of the variance does the first principal component explain?
A: num 2/3 ~0.001
V: 4 / (4 + 2)
H: For [[a, b], [b, a]] the eigenvalues are a + b and a - b.
S: Eigenvalues **4 and 2**, with eigenvectors (1, 1)/sqrt(2) and (1, -1)/sqrt(2).
S: Explained variance ratio = 4 / (4 + 2) = **2/3**.

Q: A dataset's covariance matrix has eigenvalues 6, 3 and 1. What fraction of the variance do the first two principal components keep?
A: num 0.9
V: (6 + 3) / (6 + 3 + 1)
H: Add the kept eigenvalues and divide by the total.
S: (6 + 3) / 10 = **0.9**: two dimensions keep 90% of the variance.

Q: A centred point is (2, 0) and the first principal component is the unit vector (0.6, 0.8). What is the point's coordinate along that component?
A: num 1.2
V: 2*0.6 + 0*0.8
H: Project with the dot product.
S: (2, 0) · (0.6, 0.8) = **1.2**.

Q: A covariance matrix is C = [[4, 0], [0, 1]]. Give the first principal component as a unit vector with a positive x-component.
A: vec 1, 0
H: For a diagonal matrix the eigenvectors are the axes, and the eigenvalues are the diagonal entries.
S: The variance is 4 along x and 1 along y, so the first principal component is **(1, 0)**: the features are uncorrelated and PCA just picks the more spread-out one.

Q: Why should features usually be standardised before PCA?
O: Because PCA only works on whole numbers
O: Because a feature measured in larger units would dominate the variance
O: Because standardising makes the covariance matrix diagonal
O: Because eigenvectors cannot be found otherwise
A: mc B
S: PCA maximises variance, and variance depends on units: measuring a length in millimetres instead of metres multiplies its variance by a million (B). Standardising puts every feature on the same footing.

%% LESSON: The singular value decomposition
# The singular value decomposition

Eigenvectors only exist for square matrices, and only symmetric ones are guaranteed to give a tidy, perpendicular set. The **singular value decomposition** (SVD) works for **every** matrix, of any shape. It says that any linear map is a rotation, then a stretch along the axes, then another rotation, and it underlies PCA, image compression, recommender systems and least squares.

## The decomposition

Every `m x n` matrix `A` can be written

```
  A  =  U  Σ  V^T

  V^T :  rotate (or reflect) the input        n x n, orthogonal
  Σ   :  stretch along the axes               m x n, diagonal, entries >= 0
  U   :  rotate (or reflect) into the output  m x m, orthogonal
```

The diagonal entries of `Σ` are the **singular values** `σ1 >= σ2 >= ... >= 0`. A unit circle goes in, and an ellipse comes out whose semi-axes are the singular values:

```
          V^T              Σ                 U
    o   ------->   o   -------->   ( )   -------->   / /
  circle         circle          ellipse          tilted ellipse
                (turned)       axes σ1, σ2
```

## Finding the singular values

The columns of `V` are eigenvectors of the symmetric matrix `A^T A`, and its eigenvalues are the **squares** of the singular values:

```
  σ_i = sqrt( eigenvalue_i of A^T A )
```

### Worked example

```
  A = | 3  0 |        A^T A = | 3  4 | | 3  0 | = | 25  20 |
      | 4  5 |                | 0  5 | | 4  5 |   | 20  25 |

  eigenvalues of A^T A:  25 + 20 = 45  and  25 - 20 = 5
  singular values:       σ1 = sqrt(45) = 6.708    σ2 = sqrt(5) = 2.236
```

A check: the product of the singular values is the area scale factor, `|det A|`. Here `6.708 x 2.236 = 15` and `det A = 3(5) - 0(4) = 15`.

## What the singular values tell you

- **Rank**: the number of non-zero singular values is the rank of `A`, the number of independent directions it keeps.
- **Size**: `σ1` is the most `A` can stretch any vector.
- **Importance**: `A` is a sum of rank-1 layers, `A = σ1 u1 v1^T + σ2 u2 v2^T + ...`, in order of importance.

## Low-rank approximation

Keep only the first `k` layers and you have the best possible rank-`k` approximation of `A` (the Eckart-Young theorem). The share of the matrix's "energy" kept is

```
  (σ1^2 + ... + σk^2) / (σ1^2 + σ2^2 + ... )
```

### Worked example: compressing an image

A greyscale image is a `100 x 80` matrix: 8,000 numbers. Its rank-10 approximation needs `U` (100 x 10), ten singular values, and `V` (80 x 10):

```
  stored = 10 x (100 + 80 + 1) = 1,810 numbers      about 23% of the original
```

Natural images have fast-falling singular values, so a rank-10 picture is often recognisable.

## SVD and PCA

For a centred data matrix `X` (`n` rows), `X^T X = n C`, so the right singular vectors of `X` are the **principal components** and the variances along them are `σ^2 / n`. Libraries usually compute PCA this way: the SVD of `X` is more accurate than forming `C` and finding its eigenvectors.

> Typing answers: lists of singular values go largest first, such as `3, 2`.
%% PROBLEMS
Q: What are the singular values of the diagonal matrix [[3, 0], [0, -2]]? Give them largest first.
A: list 3, 2
H: Singular values are never negative: a reflection is part of a rotation, not of the stretch.
S: The map stretches by 3 along x and by 2 (with a flip) along y, so the singular values are **3 and 2**.

Q: A = [[3, 0], [4, 5]].
P: Compute A^T A.
A: mat 25, 20; 20, 25
P: Its eigenvalues are 45 and 5. What is the largest singular value of A, to 2 d.p.?
A: num 6.71 ~0.01
V: sqrt(45)
H: A^T A has entry (i, j) equal to the dot product of columns i and j of A.
H: Singular values are the square roots of the eigenvalues of A^T A.
S: Columns of A: (3, 4) and (0, 5). Dot products: 25, 20, 20, 25, so A^T A = **[[25, 20], [20, 25]]**.
S: σ1 = sqrt(45) = **6.71**.

Q: A 2 x 2 matrix has singular values 4 and 0.5. What is the absolute value of its determinant?
A: num 2
V: 4 * 0.5
H: |det A| is the product of the singular values.
S: |det A| = 4 x 0.5 = **2**.

Q: A matrix has singular values 5, 2 and 0. What is its rank?
A: num 2
H: Count the non-zero singular values.
S: Two singular values are non-zero, so the rank is **2**.

Q: A 100 x 80 image is stored as its rank-10 SVD approximation (U with 10 columns, 10 singular values, V with 10 columns). How many numbers are stored?
A: num 1810
V: 10 * (100 + 80 + 1)
H: U is 100 x 10, there are 10 singular values, and V is 80 x 10.
S: 1,000 + 10 + 800 = **1,810** numbers, instead of 8,000.

Q: A matrix has singular values 4, 2 and 1. What fraction of its energy does the rank-1 approximation keep? (Give 3 d.p.)
A: num 16/21 ~0.001
V: 4^2 / (4^2 + 2^2 + 1^2)
H: Energy is measured by the squares of the singular values.
S: 16 / (16 + 4 + 1) = **16/21**, about 0.762.

Q: A centred data matrix with 5 rows has largest singular value 10. What is the variance of the data along the first principal component?
A: num 20
V: 10^2 / 5
H: The variance along a principal component is σ^2 / n.
S: X^T X = n C, so each eigenvalue of C is σ^2 / n: 10^2 / 5 = **20**.

Q: In A = U Σ V^T, which matrix holds the singular values?
O: U
O: Σ
O: V^T
O: None of them; they must be computed separately
A: mc B
S: **Σ** (B) is diagonal with the singular values on the diagonal, largest first; U and V are the rotations either side.
