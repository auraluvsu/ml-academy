%% CHAPTER: Matrices: multiplication, determinants and inverses
%% LABS: transform
%% LESSON: Matrices, multiplication, transposes and the identity
# Matrices, multiplication, transposes and the identity

A vector is a list of numbers; a **matrix** is a grid of them. Matrices hold whole datasets, whole images and — most importantly — all the weights of a neural-network layer. One matrix multiplication can compute every neuron in a layer at once, which is why modern AI runs on hardware built to multiply matrices fast.

## Rows, columns and shape

```
           column 1  column 2  column 3
  row 1  [    1         2         3    ]
  row 2  [    4         5         6    ]          a 2 x 3 matrix
```

The **shape** is always given as rows x columns — "2 by 3" here. The entry in row `i` and column `j` is written `a_ij`; above, `a_12 = 2` and `a_21 = 4`. A matrix with the same number of rows and columns is **square**.

A dataset is a matrix: one row per example, one column per feature. A greyscale image is a matrix of pixel brightnesses.

## Adding and scaling

These work exactly as for vectors — entry by entry. Matrices must have the same shape to be added.

```
  [ 1 2 ]   [ 5 0 ]   [ 6 2 ]            [ 1 2 ]   [ 3  6 ]
  [ 3 4 ] + [ 1 2 ] = [ 4 6 ]        3 x [ 3 4 ] = [ 9 12 ]
```

## Matrix times vector

To multiply a matrix by a vector, take the **dot product of each row with the vector**. Each row produces one number of the answer.

**Worked example.**

```
  [ 1 2 ] [ 5 ]     [ 1x5 + 2x6 ]     [ 17 ]
  [ 3 4 ] [ 6 ]  =  [ 3x5 + 4x6 ]  =  [ 39 ]
```

This is a layer of a neural network in miniature. If each row holds the weights of one neuron and the vector holds the inputs, then the result holds every neuron's weighted sum — all computed in one operation.

## Matrix times matrix

The rule extends naturally: the entry in **row i, column j** of the product is the dot product of **row i of the first** matrix with **column j of the second**.

**Worked example.**

```
      A         B
  [ 1 2 ]   [ 5 6 ]     [ 1x5+2x7   1x6+2x8 ]     [ 19 22 ]
  [ 3 4 ] x [ 7 8 ]  =  [ 3x5+4x7   3x6+4x8 ]  =  [ 43 50 ]
```

To get the top-right entry (22), run along the top row of A — `1, 2` — and down the right column of B — `6, 8` — multiplying pairs and adding: `1x6 + 2x8 = 22`.

## Shapes must match

Rows of the first are dotted with columns of the second, so the first matrix's row length must equal the second's column length:

```
  (m x n) times (n x p)  gives  (m x p)
       ^---------^
     these inner numbers must be equal

  (2 x 3) times (3 x 4)  ->  2 x 4        allowed
  (2 x 3) times (2 x 3)  ->  not allowed (3 is not 2)
```

Checking shapes is the first thing to do when debugging any machine-learning code.

## Order matters

Unlike ordinary numbers, **AB is usually not equal to BA**.

```
  [ 1 2 ] [ 0 1 ]   [ 2 1 ]          [ 0 1 ] [ 1 2 ]   [ 3 4 ]
  [ 3 4 ] [ 1 0 ] = [ 4 3 ]   but    [ 1 0 ] [ 3 4 ] = [ 1 2 ]
```

Matrix multiplication represents doing one transformation after another, and — just like putting on socks and shoes — the order changes the result.

## The identity matrix

The **identity matrix** `I` has 1s on the main diagonal and 0s elsewhere. It is the matrix version of the number 1: multiplying by it changes nothing.

```
      [ 1 0 ]            [ 1 0 0 ]
  I = [ 0 1 ]        I = [ 0 1 0 ]            A I = I A = A
                         [ 0 0 1 ]
```

## The transpose

The **transpose** `A^T` flips a matrix over its main diagonal: rows become columns.

```
      [ 1 2 3 ]                [ 1 4 ]
  A = [ 4 5 6 ]         A^T =  [ 2 5 ]
                               [ 3 6 ]
     (2 x 3)                   (3 x 2)
```

The entry in row `i`, column `j` moves to row `j`, column `i`. A matrix equal to its own transpose is called **symmetric**.

The transpose links back to the dot product: writing vectors as columns, `a . b` is the matrix product `a^T b`. You will see `w^T x + b` in almost every machine-learning paper — it is just the neuron's weighted sum.

## A layer as one equation

Putting it together, an entire neural-network layer is

```
  z = W x + b

  W: one row of weights per neuron      x: the input vector
  b: one bias per neuron                z: one output per neuron
```

During backpropagation the error is sent backwards through the layer using the **transpose** `W^T`. Both ideas return in Module 5.

> Typing answers: enter a matrix row by row, separating the rows with a semicolon, e.g. `19, 22; 43, 50`. Nested brackets work too: `[[19, 22], [43, 50]]`.
%% PROBLEMS
Q: What is the shape of this matrix? Give rows then columns, separated by a comma.
```
  [ 7 0 2 1 ]
  [ 3 5 9 4 ]
  [ 6 8 1 2 ]
```
A: list 3, 4
H: Count rows (across) first, then columns (down).
S: There are 3 rows and 4 columns: a **3 x 4** matrix.

Q: Multiply the matrix by the vector:
```
  [ 2 1 ] [ 3 ]
  [ 0 4 ] [ 5 ]
```
Give the two entries of the result, top first.
A: list 11, 20
H: Dot each row of the matrix with the vector.
S: Top: 2x3 + 1x5 = 11. Bottom: 0x3 + 4x5 = 20.
S: Result: **(11, 20)**.

Q: Calculate the matrix product:
```
  [ 1 2 ]   [ 2 0 ]
  [ 3 4 ] x [ 1 5 ]
```
P: Top-left entry: row 1 of the first with column 1 of the second.
A: num 4
V: 1*2 + 2*1
P: Top-right entry: row 1 with column 2.
A: num 10
V: 1*0 + 2*5
P: Now type the whole matrix, row by row (separate rows with ;).
A: mat 4, 10; 10, 20
H: Bottom row: (3x2 + 4x1) and (3x0 + 4x5).
S: Top-left: 1x2 + 2x1 = 4. Top-right: 1x0 + 2x5 = 10.
S: Bottom-left: 3x2 + 4x1 = 10. Bottom-right: 3x0 + 4x5 = 20.
S: Product: **[ 4 10 ; 10 20 ]**.

Q: A is a 3 x 2 matrix and B is a 2 x 5 matrix. What is the shape of AB? Give rows then columns, separated by a comma.
A: list 3, 5
H: (m x n) times (n x p) gives (m x p).
S: The inner numbers match (2 and 2), so the product exists and has the outer numbers as its shape: **3 x 5**.

Q: A is a 2 x 3 matrix and B is a 2 x 3 matrix. Can the product AB be calculated?
O: Yes, and the result is 2 x 3
O: Yes, and the result is 3 x 2
O: No, because the inner dimensions (3 and 2) do not match
A: mc C
H: The number of columns of A must equal the number of rows of B.
S: A has 3 columns but B has 2 rows. The inner dimensions differ, so **the product is not defined**.

Q: Find the transpose of
```
  [ 1 2 ]
  [ 3 4 ]
  [ 5 6 ]
```
Type the transpose row by row (separate rows with ;).
A: mat 1, 3, 5; 2, 4, 6
H: The rows become columns. The result is a 2 x 3 matrix.
S: The first column (1, 3, 5) becomes the first row; the second column (2, 4, 6) becomes the second row.
S: Transpose: **[ 1 3 5 ; 2 4 6 ]**.

Q: A layer has weight matrix W and bias b:
```
  W = [ 1 -1 ]      b = [ 0.5 ]
      [ 2  0 ]          [ -1  ]
```
For the input x = (3, 1), calculate z = Wx + b. Give the two entries.
P: First compute Wx.
A: vec 2, 6
P: Now add the bias vector.
A: vec 2.5, 5
H: Wx: top is 1x3 + (-1)x1; bottom is 2x3 + 0x1.
S: Wx = (3 - 1, 6 + 0) = (2, 6).
S: z = (2 + 0.5, 6 - 1) = **(2.5, 5)**.
S: Two neurons' weighted sums, computed with one matrix multiplication.
%% LESSON: Determinants and inverses
# Determinants and inverses

With ordinary numbers, the equation `3x = 12` is solved by dividing by 3 — that is, multiplying by `1/3`, the **inverse** of 3. Matrices have inverses too, and they solve whole systems of equations at once. But not every matrix has one, and a single number — the **determinant** — tells you whether it does.

## The determinant of a 2 x 2 matrix

```
      [ a b ]
  A = [ c d ]          det(A) = ad - bc
```

Multiply down the main diagonal, then subtract the product of the other diagonal.

**Worked example.**

```
      [ 4 7 ]
  A = [ 2 6 ]          det(A) = 4x6 - 7x2 = 24 - 14 = 10
```

## What the determinant means

A 2 x 2 matrix transforms the plane: it moves every point `(x, y)` to a new position. The unit square (area 1) becomes a parallelogram, and **the determinant is the area of that parallelogram** — the factor by which the matrix scales all areas.

```
     before                       after applying [ 2 0 ; 0 3 ]
                                    +------+
                                    |      |
    +--+                            |      |      area = 2 x 3 = 6
    |  |  area 1                    |      |      det  = 2x3 - 0x0 = 6
    +--+                            +------+
```

- `det = 6`: areas become six times larger.
- `det = 0.5`: areas are halved.
- `det < 0`: the plane has also been flipped over, like a mirror image.
- `det = 0`: the square has been **squashed completely flat** into a line or a point. Area zero.

## The singular case: det = 0

```
      [ 1 2 ]
  A = [ 2 4 ]          det(A) = 1x4 - 2x2 = 0
```

Look at the rows: the second is exactly twice the first. The columns are multiples of each other too, so both point along the same line, and the whole plane is flattened onto that line. Information has been destroyed — many different inputs land on the same output — so the transformation **cannot be undone**. A matrix with determinant zero is called **singular** and has no inverse.

## The inverse matrix

The inverse of `A`, written `A^-1`, is the matrix that undoes `A`:

```
  A A^-1 = A^-1 A = I
```

For a 2 x 2 matrix there is a formula: **swap** the diagonal entries, **change the sign** of the other two, and **divide by the determinant**.

```
      [ a b ]                    1      [  d  -b ]
  A = [ c d ]         A^-1 = --------- [ -c   a ]
                              ad - bc
```

The division by `ad - bc` shows exactly why a zero determinant is fatal: you cannot divide by zero.

**Worked example.** Find the inverse of `A = [ 4 7 ; 2 6 ]`.

```
  det = 10

            1   [  6 -7 ]     [  0.6  -0.7 ]
  A^-1 =  ---- [ -2  4 ]  =  [ -0.2   0.4 ]
           10

  check the top-left entry of A A^-1:
  4x0.6 + 7x(-0.2) = 2.4 - 1.4 = 1      correct
```

## Solving simultaneous equations

The pair of equations

```
  4x + 7y = 26
  2x + 6y = 18
```

can be written as one matrix equation `A v = b`, where `v = (x, y)` and `b = (26, 18)`. Multiply both sides by the inverse: `v = A^-1 b`.

```
  [ x ]   [  0.6  -0.7 ] [ 26 ]   [ 15.6 - 12.6 ]   [ 3 ]
  [ y ] = [ -0.2   0.4 ] [ 18 ] = [ -5.2 +  7.2 ] = [ 2 ]

  so x = 3 and y = 2.     check: 4(3) + 7(2) = 26  and  2(3) + 6(2) = 18
```

## The 3 x 3 determinant

For a 3 x 3 matrix the determinant is the **volume** scaling factor: the unit cube becomes a slanted box (a parallelepiped) and the determinant is its volume. It is computed by expanding along the top row, with alternating signs, using the 2 x 2 determinant left when you cross out each entry's row and column:

```
      [ a b c ]
  det [ d e f ]  =  a(ei - fh)  -  b(di - fg)  +  c(dh - eg)
      [ g h i ]
```

**Worked example.**

```
      [ 2 0 1 ]
  det [ 1 3 2 ]  =  2(3x2 - 2x1)  -  0(1x2 - 2x1)  +  1(1x1 - 3x1)
      [ 1 1 2 ]
                 =  2(4) - 0 + 1(-2)  =  6
```

The meaning is unchanged: a zero determinant means the cube is flattened into a plane or a line, and no inverse exists. Inverses of larger matrices are found by systematic elimination rather than by formula — a job for a computer.

## Why this matters for ML

- Linear regression has an exact solution, the "normal equation", which involves a matrix inverse. It fails precisely when that matrix is singular — for example when two features are copies of each other and so carry no separate information.
- A determinant near zero warns of **numerical instability**: tiny changes in the data cause huge changes in the answer.
- In practice, inverting very large matrices is slow, which is one reason gradient descent is preferred for big models.

> Try it: in the Matrix Transformation Lab, watch the yellow parallelogram's area follow the determinant, then complete the mission "squash the plane flat".
%% PROBLEMS
Q: Find the determinant of
```
  [ 3 5 ]
  [ 1 4 ]
```
A: num 7
V: 3*4 - 5*1
H: det = ad - bc.
S: det = 3x4 - 5x1 = 12 - 5 = **7**.

Q: Find the determinant of
```
  [ 2 -3 ]
  [ 4  1 ]
```
A: num 14
V: 2*1 - (-3)*4
H: Careful with the sign: subtracting a negative product.
S: det = 2x1 - (-3)x4 = 2 + 12 = **14**.

Q: A matrix has determinant 3. A shape with area 5 is transformed by the matrix. What is the area of the transformed shape?
A: num 15
V: 3 * 5
H: The determinant is the area scale factor.
S: New area = determinant x old area = 3 x 5 = **15**.

Q: Which of these matrices is singular (has no inverse)?
O: [ 1 2 ; 3 4 ]
O: [ 2 0 ; 0 2 ]
O: [ 3 6 ; 1 2 ]
O: [ 0 1 ; 1 0 ]
A: mc C
H: Find the one whose determinant is zero.
S: For [ 3 6 ; 1 2 ]: det = 3x2 - 6x1 = 0, so it is **singular**. (Its first row is three times its second.)
S: The others have determinants -2, 4 and -1.

Q: Find the inverse of
```
  [ 2 1 ]
  [ 5 3 ]
```
P: First find the determinant.
A: num 1
V: 2*3 - 1*5
P: Swap the diagonal entries, change the signs of the other two, and divide by the determinant. Type the inverse row by row (separate rows with ;).
A: mat 3, -1; -5, 2
H: With determinant 1, no division is needed: [ d -b ; -c a ].
S: det = 2x3 - 1x5 = 1.
S: Swap 2 and 3; negate 1 and 5: [ 3 -1 ; -5 2 ]. Dividing by 1 changes nothing.
S: Inverse: **[ 3 -1 ; -5 2 ]**. Check top-left of the product: 2x3 + 1x(-5) = 1.

Q: Find the inverse of
```
  [ 4 0 ]
  [ 0 2 ]
```
Type the inverse row by row (separate rows with ;).
A: mat 0.25, 0; 0, 0.5
H: This matrix stretches x by 4 and y by 2. What undoes that?
S: det = 8. Inverse = (1/8) x [ 2 0 ; 0 4 ] = **[ 0.25 0 ; 0 0.5 ]**.
S: It makes sense: to undo "stretch x by 4 and y by 2", shrink x by 4 and y by 2.

Q: Find the determinant of the 3 x 3 matrix
```
  [ 1 2 0 ]
  [ 0 1 3 ]
  [ 2 0 1 ]
```
P: The first term is 1 x (1x1 - 3x0). What is it?
A: num 1
P: The second term is -2 x (0x1 - 3x2). What is it?
A: num 12
V: -2 * (0*1 - 3*2)
P: The third term is 0 x (anything) = 0. What is the determinant?
A: num 13
V: 1*(1*1 - 3*0) - 2*(0*1 - 3*2) + 0*(0*0 - 1*2)
H: Add the three terms.
S: Term 1: 1 x (1 - 0) = 1.
S: Term 2: -2 x (0 - 6) = +12.
S: Term 3: 0.
S: Determinant = 1 + 12 + 0 = **13**.

Q: Solve the simultaneous equations 2x + y = 7 and 5x + 3y = 19 using the inverse matrix [ 3 -1 ; -5 2 ] found earlier. Give x then y.
A: list 2, 3
H: Multiply the inverse by the vector (7, 19): x = 3x7 - 1x19, y = -5x7 + 2x19.
S: x = 3(7) + (-1)(19) = 21 - 19 = 2.
S: y = (-5)(7) + 2(19) = -35 + 38 = 3.
S: So **x = 2, y = 3**. Check: 2(2) + 3 = 7 and 5(2) + 3(3) = 19.
