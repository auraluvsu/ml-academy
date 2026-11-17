%% CHAPTER: Transformations, eigenvalues and eigenvectors
%% LABS: transform
%% LESSON: Matrices as transformations
# Matrices as transformations

So far a matrix has been a grid of numbers with a multiplication rule. Now for the idea that makes the rule make sense: **a matrix is a machine that moves space**. Feed it a vector and it returns a new vector. Feed it every point of the plane and the whole plane stretches, turns, flips or shears — but always in an orderly, "linear" way.

## A matrix moves points

Multiplying the vector `(x, y)` by a 2 x 2 matrix gives a new point:

```
  [ a b ] [ x ]     [ ax + by ]
  [ c d ] [ y ]  =  [ cx + dy ]
```

## The columns tell the whole story

Watch what happens to the two unit vectors `i = (1, 0)` and `j = (0, 1)`:

```
  [ a b ] [ 1 ]   [ a ]            [ a b ] [ 0 ]   [ b ]
  [ c d ] [ 0 ] = [ c ]            [ c d ] [ 1 ] = [ d ]

   i lands on the FIRST column      j lands on the SECOND column
```

**The columns of a matrix are where the unit vectors land.** And since every vector is a combination of `i` and `j` — `(x, y) = x i + y j` — knowing where `i` and `j` go tells you where everything goes. This turns matrix-reading into a visual skill: look at the columns, picture the two arrows, and you can see the transformation.

It also lets you **build** a matrix for any transformation: work out where `(1, 0)` and `(0, 1)` should end up and write those as the columns.

## A gallery of transformations

```
  scale by 2            stretch x by 3          reflect in the x-axis
  [ 2 0 ]               [ 3 0 ]                 [ 1  0 ]
  [ 0 2 ]               [ 0 1 ]                 [ 0 -1 ]

  rotate 90° anti-      shear                   project onto the x-axis
  clockwise             (lean to the right)     (squash flat)
  [ 0 -1 ]              [ 1 1 ]                 [ 1 0 ]
  [ 1  0 ]              [ 0 1 ]                 [ 0 0 ]
```

**Worked example — rotation.** For a 90° anticlockwise turn, `i = (1, 0)` swings up to `(0, 1)`, and `j = (0, 1)` swings round to `(-1, 0)`. Write those as columns: `[ 0 -1 ; 1 0 ]`. Test it on the point `(2, 1)`:

```
  [ 0 -1 ] [ 2 ]   [ 0x2 + (-1)x1 ]   [ -1 ]
  [ 1  0 ] [ 1 ] = [ 1x2 +   0x1  ] = [  2 ]

        y                              (2, 1) has turned a quarter
      2 |  . (-1, 2)                   of a circle anticlockwise
      1 |          . (2, 1)            to reach (-1, 2)
    ----+-------------- x
```

**Worked example — shear.** `[ 1 1 ; 0 1 ]` leaves `i` alone but tips `j` over to `(1, 1)`. A square becomes a leaning parallelogram with the same base and height — and so the same area, which matches `det = 1x1 - 1x0 = 1`.

## What "linear" means

Linear transformations obey two rules: the origin stays fixed, and straight, evenly spaced grid lines stay straight and evenly spaced. Space can be stretched and slanted but never bent or curled.

```
     before                    after a shear
   +---+---+---+             +---+---+---+
   |   |   |   |            /   /   /   /
   +---+---+---+           +---+---+---+
   |   |   |   |          /   /   /   /
   +---+---+---+         +---+---+---+
```

This limitation is profound for machine learning. A model built only from matrix multiplications can only ever stretch and slant space — it can never bend a boundary around a curved cluster of data. That is why neural networks insert a **non-linear** activation function between layers, as you will see in Module 5.

## Composition: one transformation after another

Applying transformation `B` and then transformation `A` is the same as applying the single matrix `AB`. (Read right to left: the matrix nearest the vector acts first.)

**Worked example.** Rotate by 90°, then stretch x by 3:

```
  stretch   rotate
  [ 3 0 ] [ 0 -1 ]   [ 0 -3 ]
  [ 0 1 ] [ 1  0 ] = [ 1  0 ]
```

This is the true meaning of matrix multiplication — and why the order matters. Rotating then stretching is not the same as stretching then rotating.

Determinants multiply along with the matrices: `det(AB) = det(A) x det(B)`. Stretching areas by 3 after a rotation (which leaves areas alone, `det = 1`) scales areas by 3 overall.

## Undoing a transformation

The inverse matrix is the transformation run backwards: the inverse of "rotate 90° anticlockwise" is "rotate 90° clockwise"; the inverse of "scale by 2" is "scale by a half". A projection, which squashes the plane flat, cannot be reversed — you cannot un-flatten a pancake — and correspondingly its determinant is 0.

## Transformations in neural networks

Each layer of a network applies a matrix (a linear transformation), adds a bias (a shift), and then applies a non-linear squashing function. Layer by layer the network reshapes the space the data lives in, until classes that started hopelessly tangled can be separated by a simple straight boundary.

> Try it: press 1 for the Matrix Transformation Lab and step through the presets with `p`. Before each one, look at the columns and predict where the red and green arrows will land.
%% PROBLEMS
Q: Apply the matrix to the vector and give the resulting point:
```
  [ 2 0 ] [ 3 ]
  [ 0 2 ] [ 4 ]
```
A: vec 6, 8
H: Dot each row with the vector — or notice that this matrix doubles everything.
S: (2x3 + 0x4, 0x3 + 2x4) = **(6, 8)**. The matrix scales every vector by 2.

Q: Where does the matrix [ 3 1 ; 2 5 ] send the unit vector i = (1, 0)?
A: vec 3, 2
H: i lands on the first column of the matrix.
S: Multiplying by (1, 0) picks out the first column: **(3, 2)**.

Q: A transformation sends (1, 0) to (0, 1) and sends (0, 1) to (1, 0) — it swaps the axes. Write its matrix row by row (separate rows with ;).
A: mat 0, 1; 1, 0
H: The images of (1, 0) and (0, 1) are the first and second columns.
S: First column (0, 1), second column (1, 0):
S: Matrix = **[ 0 1 ; 1 0 ]**. This is reflection in the line y = x.

Q: Apply the 90° anticlockwise rotation matrix [ 0 -1 ; 1 0 ] to the point (3, 2).
A: vec -2, 3
H: Top: 0x3 + (-1)x2. Bottom: 1x3 + 0x2.
S: (0x3 - 1x2, 1x3 + 0x2) = **(-2, 3)**.

Q: The shear matrix [ 1 2 ; 0 1 ] is applied to the unit square. What is the area of the resulting parallelogram?
A: num 1
V: 1*1 - 2*0
H: The area scale factor is the determinant.
S: det = 1x1 - 2x0 = 1, so the area stays **1**. A shear slants shapes without changing their area.

Q: Transformation B = [ 0 -1 ; 1 0 ] (rotate 90°) is applied first, then A = [ 2 0 ; 0 1 ] (stretch x by 2). Find the single matrix AB that does both. Type the entries row by row.
P: Top row of AB: (2x0 + 0x1, 2x(-1) + 0x0). Type these two entries.
A: list 0, -2
P: Now type the whole of AB, row by row (separate rows with ;).
A: mat 0, -2; 1, 0
H: Bottom row: (0x0 + 1x1, 0x(-1) + 1x0).
S: Top row: (0, -2). Bottom row: (1, 0).
S: AB = **[ 0 -2 ; 1 0 ]**.
S: Check with i = (1, 0): rotation sends it to (0, 1); the stretch leaves that alone, giving (0, 1) — the first column. Correct.

Q: Matrix A has determinant 2 and matrix B has determinant -3. What is the determinant of AB?
A: num -6
V: 2 * (-3)
H: det(AB) = det(A) x det(B).
S: det(AB) = 2 x (-3) = **-6**: areas are multiplied by 6 and the plane is flipped.

Q: Why can a network made only of matrix multiplications (no activation functions) never separate data that needs a curved boundary?
O: Because matrices are too slow
O: Because a chain of linear transformations is itself just one linear transformation, which keeps straight lines straight
O: Because matrices cannot be multiplied in sequence
A: mc B
H: What single thing is the product of several matrices?
S: Multiplying matrices together gives one matrix — one linear transformation. Linear transformations keep straight lines straight, so **stacking them can never produce a bend**.
%% LESSON: Eigenvalues, eigenvectors and dimensionality reduction
# Eigenvalues, eigenvectors and dimensionality reduction

When a matrix transforms the plane, most arrows get knocked off their original line — they are turned as well as stretched. But for most matrices a few special directions survive: arrows along them are only stretched or shrunk, never turned. These are the **eigenvectors**, and they reveal what a transformation is "really doing". They are also the key to compressing high-dimensional data.

## The definition

A non-zero vector `v` is an **eigenvector** of the matrix `A` if multiplying by `A` just scales it:

```
  A v = lambda v
```

The scale factor `lambda` (the Greek letter, pronounced "lam-da") is the **eigenvalue** that belongs to `v`. "Eigen" is German for "own" or "characteristic".

## Seeing it

Take `A = [ 2 1 ; 1 2 ]` and try a few vectors:

```
  A (1, 0)  = (2, 1)       turned — not an eigenvector
  A (1, 1)  = (3, 3)       = 3 x (1, 1)    eigenvector, eigenvalue 3
  A (1, -1) = (1, -1)      = 1 x (1, -1)   eigenvector, eigenvalue 1

                  y
                  |      /  the line y = x: stretched by 3
           \      |    /
             \    |  /
               \  |/
          -------+--------- x
               /  |\
             /    |  \
                  |    \  the line y = -x: left unchanged (x 1)
```

So this matrix stretches the plane by 3 along one diagonal and leaves the other diagonal alone. That one-sentence description is far more illuminating than the four numbers `2, 1, 1, 2` — and it came from the eigenvectors.

Any scaled copy of an eigenvector is also an eigenvector with the same eigenvalue (`(2, 2)` works as well as `(1, 1)`), so what matters is the **direction**.

## Reading eigenvalues

```
  lambda > 1          stretched along that direction
  0 < lambda < 1      shrunk
  lambda = 1          unchanged
  lambda = 0          squashed to nothing (the matrix is singular)
  lambda < 0          flipped to point the other way
```

## Finding eigenvalues of a 2 x 2 matrix

Rewriting `A v = lambda v` as `(A - lambda I) v = 0`, a non-zero `v` can only exist if the matrix `A - lambda I` squashes something flat — that is, if its determinant is zero. For `A = [ a b ; c d ]` this gives the **characteristic equation**:

```
  lambda^2 - (a + d) lambda + (ad - bc) = 0

  lambda^2 - (trace) lambda + (determinant) = 0
```

The **trace** is the sum of the diagonal entries.

**Worked example.** Find the eigenvalues and eigenvectors of `A = [ 4 1 ; 2 3 ]`.

```
  trace = 4 + 3 = 7        determinant = 4x3 - 1x2 = 10

  lambda^2 - 7 lambda + 10 = 0
  (lambda - 5)(lambda - 2) = 0
  lambda = 5  or  lambda = 2
```

For each eigenvalue, find a vector that works. With `lambda = 5`, we need `A v = 5v`. The top row says `4x + y = 5x`, so `y = x`: the eigenvector is `(1, 1)`.

```
  check:  [ 4 1 ] [ 1 ]   [ 5 ]
          [ 2 3 ] [ 1 ] = [ 5 ]  =  5 x (1, 1)      correct
```

With `lambda = 2`: the top row gives `4x + y = 2x`, so `y = -2x`: the eigenvector is `(1, -2)`.

## Two useful checks

```
  sum of the eigenvalues      = trace         5 + 2 = 7
  product of the eigenvalues  = determinant   5 x 2 = 10
```

The second makes sense: the area scale factor is the product of the stretches in the two special directions.

## Matrices with no real eigenvectors

A rotation by 90° turns **every** arrow off its line, so no real direction survives. Its characteristic equation, `lambda^2 + 1 = 0`, has no real solutions. (The solutions are complex numbers, which is a signal that the matrix rotates.)

## Why eigenvectors matter: dimensionality reduction

Real datasets have many features, and those features are often correlated. Height and arm span rise together; so do a house's floor area and its number of rooms. The cloud of data points is stretched out along some directions and thin along others.

```
       y                         the data varies a lot along PC1
       |            . .  .       and hardly at all along PC2
       |         . .: . .
       |      . :.. . .              PC1  /
       |    . .: ..                     /
       |  . .. .                PC2  \/
       | . .                         /\
       +------------------ x
```

**Principal component analysis (PCA)** finds those directions:

1. Compute the **covariance matrix** of the data — a symmetric matrix describing how each pair of features varies together.
2. Find its eigenvectors. They are the **principal components**: the natural axes of the data cloud, always at right angles to one another.
3. Each eigenvalue is the **variance** of the data along its eigenvector. A big eigenvalue marks an important direction; a tiny one marks a direction where almost nothing happens.
4. Keep the few directions with the largest eigenvalues and discard the rest.

**Worked example.** Suppose the covariance matrix of a 2-feature dataset has eigenvalues 9 and 1. The total variance is `9 + 1 = 10`. The first principal component alone captures `9 / 10 = 90%` of it. Replacing each 2-D point by its single coordinate along that direction halves the storage while keeping 90% of the information.

Applied to real data the savings are dramatic: a 784-pixel image of a handwritten digit can often be described well by a few dozen numbers. Fewer dimensions means faster training, less noise, and data you can actually plot.

## Where else eigenvalues appear in ML

- **How hard a loss surface is to optimise** depends on the eigenvalues of its curvature. If one is much larger than another, the surface is a long narrow ravine — and gradient descent zig-zags across it. You will see exactly this in the Optimizer Race lab.
- **Google's original PageRank** ranks web pages using the leading eigenvector of the web's link matrix.

> Try it: in the Matrix Transformation Lab, the magenta lines are the eigenvector directions. Load the "symmetric stretch" preset — it is the matrix `[ 2 1 ; 1 2 ]` from this lesson — and see the two diagonals.
%% PROBLEMS
Q: Multiply A = [ 3 0 ; 0 2 ] by the vector (1, 0). Is (1, 0) an eigenvector, and if so what is its eigenvalue?
P: What is A times (1, 0)?
A: list 3, 0
P: That is a multiple of (1, 0). What is the eigenvalue?
A: num 3
H: The result is 3 x (1, 0).
S: A(1, 0) = (3, 0) = 3 x (1, 0).
S: The vector was scaled but not turned, so it is an eigenvector with eigenvalue **3**.

Q: For A = [ 2 1 ; 1 2 ], calculate A times (1, 1). Give the resulting vector.
A: list 3, 3
H: Top: 2x1 + 1x1. Bottom: 1x1 + 2x1.
S: A(1, 1) = (2 + 1, 1 + 2) = **(3, 3)** = 3 x (1, 1). So (1, 1) is an eigenvector with eigenvalue 3.

Q: Is (1, 2) an eigenvector of A = [ 2 1 ; 1 2 ]?
O: Yes, with eigenvalue 4
O: Yes, with eigenvalue 5
O: No — the result (4, 5) is not a multiple of (1, 2)
A: mc C
H: Compute A(1, 2) and check whether both components were scaled by the same factor.
S: A(1, 2) = (2 + 2, 1 + 4) = (4, 5). The first component was multiplied by 4 but the second by 2.5, so the vector has been turned: **not an eigenvector**.

Q: Find the eigenvalues of A = [ 4 1 ; 2 3 ]. Give them separated by a comma, smaller first.
P: What is the trace (sum of the diagonal)?
A: num 7
P: What is the determinant?
A: num 10
V: 4*3 - 1*2
P: Solve lambda^2 - 7 lambda + 10 = 0. Type the two eigenvalues, smaller first.
A: list 2, 5
H: Find two numbers that add to 7 and multiply to 10.
S: Trace = 7, determinant = 10.
S: lambda^2 - 7 lambda + 10 = (lambda - 2)(lambda - 5) = 0.
S: Eigenvalues: **2 and 5**.

Q: Find the eigenvalues of A = [ 5 0 ; 0 -1 ]. Give them separated by a comma, smaller first.
A: list -1, 5
H: For a diagonal matrix, the unit vectors are the eigenvectors. How is each scaled?
S: A diagonal matrix scales (1, 0) by 5 and (0, 1) by -1.
S: Its eigenvalues are simply the diagonal entries: **-1 and 5**.

Q: A 2 x 2 matrix has eigenvalues 4 and 0.5. What is its determinant?
A: num 2
V: 4 * 0.5
H: The determinant equals the product of the eigenvalues.
S: det = 4 x 0.5 = **2**.

Q: A matrix has an eigenvalue of 0. What does that tell you?
O: The matrix is the identity
O: The matrix is singular: it squashes some direction flat and has no inverse
O: The matrix is a rotation
A: mc B
H: The determinant is the product of the eigenvalues.
S: An eigenvalue of 0 means some direction is squashed to nothing, so the determinant is 0: **the matrix is singular**.

Q: PCA on a dataset gives a covariance matrix with eigenvalues 8, 1.5 and 0.5. What percentage of the total variance is captured by the first principal component alone?
A: num 80
V: 8 / (8 + 1.5 + 0.5) * 100
H: Divide the largest eigenvalue by the sum of all of them.
S: Total variance = 8 + 1.5 + 0.5 = 10.
S: First component: 8 / 10 = **80%**.
S: Keeping one number per data point instead of three retains 80% of the variation.
