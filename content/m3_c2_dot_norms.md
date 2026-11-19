%% CHAPTER: Dot products, norms and similarity
%% LABS: vectors
%% LESSON: The dot product and vector norms
# The dot product and vector norms

Two operations turn vectors back into single numbers. The **dot product** combines two vectors into one number, and it is the calculation at the centre of every neuron. A **norm** measures the size of one vector, and it is how we measure distances, errors and — when a model's weights grow too large — complexity.

## The dot product

Multiply matching components, then add up the results.

```
  a . b = a1 b1 + a2 b2 + ... + an bn
```

**Worked example.** `a = (2, 3, 1)` and `b = (4, -1, 5)`.

```
  a . b = (2)(4) + (3)(-1) + (1)(5)
        =   8    +   -3    +   5
        = 10
```

Three things to notice:

- The answer is a **scalar**, not a vector. (Another name is the "scalar product".)
- The vectors must have the same dimension.
- Order does not matter: `a . b = b . a`.

## The dot product as a weighted sum

Think of one vector as **quantities** and the other as **weights** (or prices). A shopping basket has `(2, 3, 1)` items priced at `(4, 1, 5)` pounds each. The total bill is the dot product: `2x4 + 3x1 + 1x5 = 16`.

This is precisely what a neuron computes. With inputs `x` and weights `w`:

```
  z = w . x + b = w1 x1 + w2 x2 + ... + wn xn + b

     x1 ---w1---\
     x2 ---w2----( sum )---> z
     x3 ---w3---/
               + b
```

A large positive weight means "this input pushes the output up strongly"; a negative weight means "this input pushes it down"; a weight near zero means "ignore this input".

## The dot product measures alignment

Geometrically, the dot product tells you how much two arrows point the same way:

```
  a . b > 0      pointing in broadly the same direction
  a . b = 0      at right angles
  a . b < 0      pointing in broadly opposite directions
```

The next lesson makes this precise with cosine similarity.

## Norms: the size of a vector

A **norm** is a rule for measuring how big a vector is. Two norms matter most.

**The L2 norm (Euclidean length)** is the straight-line length of the arrow, by Pythagoras:

```
  ||v||2 = sqrt( v1^2 + v2^2 + ... + vn^2 )

  v = (3, 4):    ||v||2 = sqrt(9 + 16) = sqrt(25) = 5
```

**The L1 norm (Manhattan length)** adds up the absolute values — the distance walking along grid lines:

```
  ||v||1 = |v1| + |v2| + ... + |vn|

  v = (3, -4):   ||v||1 = 3 + 4 = 7
```

```
      y
    4 |           . (3, 4)
      |         .'|
      |    L2 .'  |          L2 = 5  (the diagonal)
      |     .'    |          L1 = 7  (along, then up)
      |   .'      |
      | .'        |
    --+-----------+--- x
      0           3
```

The L1 norm is never smaller than the L2 norm. When someone writes `||v||` without a subscript they mean L2.

## The link between dot products and length

Dot a vector with itself and you get the square of its length:

```
  v . v = v1^2 + v2^2 + ... = ||v||^2

  (3, 4) . (3, 4) = 9 + 16 = 25 = 5^2
```

## Distance is the norm of a difference

The distance between two points is the length of the vector joining them:

```
  distance(a, b) = ||a - b||

  a = (5, 7), b = (2, 3):   a - b = (3, 4),   distance = 5
```

Use the L2 norm for straight-line (Euclidean) distance, or the L1 norm for Manhattan distance.

## Unit vectors and normalising

A **unit vector** has length 1. Any non-zero vector can be turned into a unit vector pointing the same way by dividing it by its own length — this is called **normalising**:

```
  v = (3, 4),  ||v|| = 5        v / ||v|| = (3/5, 4/5) = (0.6, 0.8)

  check: sqrt(0.36 + 0.64) = sqrt(1) = 1
```

Normalising keeps the direction and throws away the size.

## Norms in machine learning

- **Loss functions.** Mean squared error is built from the squared L2 norm of the error vector; mean absolute error from the L1 norm.
- **Regularisation.** To stop a model's weights growing wildly, we add a penalty based on the norm of the weight vector. An L2 penalty ("weight decay") shrinks all weights smoothly; an L1 penalty pushes many weights to exactly zero. You will use L2 regularisation in Module 5.
- **k-nearest neighbours** and **k-means** both rely on `||a - b||`.
%% PROBLEMS
Q: Calculate the dot product of a = (1, 2, 3) and b = (4, -5, 6).
P: Multiply matching components. Type the three products separated by commas.
A: list 4, -10, 18
P: Add them up.
A: num 12
V: 1*4 + 2*(-5) + 3*6
H: a . b = a1 b1 + a2 b2 + a3 b3.
S: Products: 1x4 = 4, 2x(-5) = -10, 3x6 = 18.
S: Sum: 4 - 10 + 18 = **12**.

Q: Calculate (3, -2) . (2, 3).
A: num 0
V: 3*2 + (-2)*3
H: 3x2 + (-2)x3.
S: 6 + (-6) = **0**. A dot product of zero means the vectors are at right angles.

Q: A neuron has weights w = (0.5, -1, 2), inputs x = (4, 3, 1) and bias b = 0.5. Calculate z = w . x + b.
A: num 1.5
V: 0.5*4 + (-1)*3 + 2*1 + 0.5
H: Compute the dot product first, then add the bias.
S: w . x = 0.5x4 + (-1)x3 + 2x1 = 2 - 3 + 2 = 1.
S: z = 1 + 0.5 = **1.5**.

Q: Find the L2 norm of v = (6, 8).
A: num 10
V: sqrt(6^2 + 8^2)
H: Square the components, add, take the square root.
S: ||v||2 = sqrt(36 + 64) = sqrt(100) = **10**.

Q: Find the L1 norm of v = (6, -8).
A: num 14
V: abs(6) + abs(-8)
H: Add the absolute values of the components.
S: ||v||1 = |6| + |-8| = 6 + 8 = **14**.

Q: Find the L2 norm of v = (1, 2, 2).
A: num 3
V: sqrt(1^2 + 2^2 + 2^2)
H: The same formula works in three dimensions.
S: ||v||2 = sqrt(1 + 4 + 4) = sqrt(9) = **3**.

Q: Normalise the vector v = (6, 8): find the unit vector pointing in the same direction.
A: vec 0.6, 0.8
H: Divide each component by the vector's length, which is 10.
S: ||v|| = 10, so v / ||v|| = (6/10, 8/10) = **(0.6, 0.8)**.
S: Check: sqrt(0.36 + 0.64) = 1.

Q: Find the Euclidean distance between a = (1, 1) and b = (4, 5) by computing ||a - b||.
A: num 5
V: sqrt((1 - 4)^2 + (1 - 5)^2)
H: a - b = (-3, -4). Now find its L2 norm.
S: a - b = (-3, -4), and ||a - b|| = sqrt(9 + 16) = **5**.

Q: Calculate the dot product of a = ({p}, {q}, {r}) and b = ({u}, {v}, {w}).
G: p = int(-5, 5); q = int(-5, 5); r = int(-5, 5); u = int(-5, 5); v = int(-5, 5); w = int(-5, 5)
A: num {= p*u + q*v + r*w}
V: ({p})*({u}) + ({q})*({v}) + ({r})*({w})
H: Multiply matching components, then add the three products.
S: ({p})({u}) + ({q})({v}) + ({r})({w})
S: = {= p*u} + {= q*v} + {= r*w} = **{= p*u + q*v + r*w}**
%% LESSON: Cosine similarity and orthogonality
# Cosine similarity and orthogonality

Are two documents about the same topic? Do two customers have similar taste? Is this photo the same face as that one? Machine learning answers all of these by turning the items into vectors and asking: **do the arrows point the same way?** The measure of that is cosine similarity.

## The geometric meaning of the dot product

There is a second formula for the dot product, involving the angle `t` between the two arrows:

```
  a . b = ||a|| ||b|| cos(t)
```

The dot product is the product of the two lengths, scaled by how well aligned the arrows are. Rearranging gives the angle from the components alone:

```
               a . b
  cos(t) = -------------
            ||a|| ||b||
```

This quantity is the **cosine similarity** of `a` and `b`.

## Reading cosine similarity

Recall from the trigonometry lesson that `cos(0°) = 1`, `cos(90°) = 0` and `cos(180°) = -1`.

```
   same direction        right angle         opposite

      b ^   ^ a            b ^                 a ---->
        |  /                 |                 <---- b
        | /                  |
        |/                   +-----> a

    cos = +1               cos = 0             cos = -1
   "very similar"        "unrelated"         "opposites"
```

The value always lies between -1 and 1. Crucially it depends only on **direction**, not length: `(1, 2)` and `(10, 20)` have cosine similarity exactly 1.

## Worked example

Find the cosine similarity of `a = (3, 4)` and `b = (4, 3)`.

```
  a . b   = 3x4 + 4x3 = 24
  ||a||   = sqrt(9 + 16) = 5
  ||b||   = sqrt(16 + 9) = 5

  cos(t)  = 24 / (5 x 5) = 0.96
```

Very similar directions — the angle is about 16°.

## Why ignore length?

Suppose documents are represented by word counts: `(times "goal" appears, times "election" appears)`. A short football report might be `(3, 0)` and a long one `(30, 1)`. Their Euclidean distance is large simply because one is ten times longer, yet they are clearly about the same subject. Cosine similarity sees past the length: both arrows point almost exactly along the "goal" axis.

```
   election
      |
      |  . politics article (1, 20)
      |
      |                           . long football report (30, 1)
      |   . short report (3, 0)
      +------------------------------ goal
```

## Orthogonality

Two vectors are **orthogonal** when they are at right angles. Since `cos(90°) = 0`, the test is simple:

```
  a and b are orthogonal   <=>   a . b = 0
```

**Worked example.** Are `(2, 3)` and `(-3, 2)` orthogonal?

```
  (2)(-3) + (3)(2) = -6 + 6 = 0        yes
```

A quick way to build a perpendicular vector in 2-D: swap the components and change one sign. `(a, b)` is always orthogonal to `(-b, a)`.

Orthogonal means "sharing nothing": moving along one vector makes no progress at all along the other. The axes `(1, 0)` and `(0, 1)` are the standard example. In data terms, orthogonal features carry completely separate information.

## Projection: the shadow of one vector on another

How much of `a` lies along the direction of `b`? Drop a perpendicular from the tip of `a` onto the line through `b`; the length of the shadow is the **scalar projection**:

```
                 . a
               .'|
             .'  |
           .'    |
         .'______|________> b
         |<----->|
          shadow = (a . b) / ||b||
```

For `a = (3, 4)` and `b = (1, 0)` the shadow is `3 / 1 = 3` — simply the x-component, as you would expect. Projection is how "principal component analysis" squashes data onto its most informative directions, which you will meet in the eigenvector lesson.

## Decision boundaries are orthogonality in action

A linear classifier computes `z = w . x + b` and decides by the sign of `z`. The boundary between its two answers is where `w . x + b = 0`. Consider the simplest case with `b = 0`: the boundary is all the `x` with `w . x = 0` — every point **orthogonal** to the weight vector. So the weight vector always points at right angles to the decision boundary, towards the positive side. You will see this picture in the logistic regression capstone.

> Try it: in the Vector Lab, complete the missions "make a and b orthogonal" and "make cosine similarity exactly -1".
%% PROBLEMS
Q: Find the cosine similarity of a = (1, 0) and b = (0, 5).
A: num 0
V: (1*0 + 0*5) / (sqrt(1^2 + 0^2) * sqrt(0^2 + 5^2))
H: Compute the dot product first.
S: a . b = 1x0 + 0x5 = 0, so the cosine similarity is **0**.
S: The vectors lie along the two axes: they are at right angles.

Q: Find the cosine similarity of a = (3, 4) and b = (6, 8).
P: What is a . b?
A: num 50
V: 3*6 + 4*8
P: The lengths are ||a|| = 5 and ||b|| = 10. What is the cosine similarity?
A: num 1
V: (3*6 + 4*8) / (sqrt(3^2 + 4^2) * sqrt(6^2 + 8^2))
H: cos = (a . b) ÷ (||a|| x ||b||).
S: a . b = 18 + 32 = 50. ||a|| = 5, ||b|| = 10.
S: cos = 50 / (5 x 10) = **1**.
S: b is exactly 2a: same direction, so the similarity is perfect even though the lengths differ.

Q: Find the cosine similarity of a = (1, 2) and b = (-2, -4).
A: num -1
V: (1*(-2) + 2*(-4)) / (sqrt(1^2 + 2^2) * sqrt((-2)^2 + (-4)^2))
H: Notice that b = -2a. What does that say about its direction?
S: a . b = -2 - 8 = -10. ||a|| = sqrt(5), ||b|| = sqrt(20), and sqrt(5) x sqrt(20) = sqrt(100) = 10.
S: cos = -10 / 10 = **-1**: the vectors point in exactly opposite directions.

Q: Find the cosine similarity of a = (1, 1) and b = (1, 0). Give your answer to 2 decimal places.
A: num 0.71 ~0.006
V: (1*1 + 1*0) / (sqrt(1^2 + 1^2) * sqrt(1^2 + 0^2))
H: a . b = 1, ||a|| = sqrt(2), ||b|| = 1.
S: cos = 1 / (sqrt(2) x 1) = 0.7071..., which is **0.71** to 2 d.p.
S: That is cos(45°): the diagonal makes a 45° angle with the x-axis.

Q: Which vector is orthogonal to (4, 2)?
O: (2, 4)
O: (4, -2)
O: (-1, 2)
O: (8, 4)
A: mc C
H: Test each one: orthogonal means the dot product is 0.
S: (4)(-1) + (2)(2) = -4 + 4 = 0, so **(-1, 2)** is orthogonal to (4, 2).
S: The others give 16, 12 and 40.

Q: Find the value of k that makes (k, 3) orthogonal to (2, -4).
A: num 6
V: 12 / 2
H: Set the dot product equal to zero: 2k + 3(-4) = 0.
S: (k)(2) + (3)(-4) = 0 gives 2k - 12 = 0, so k = **6**.

Q: Two document vectors are (30, 1) and (3, 0) (counts of the words "goal" and "election"). Which statement is correct?
O: Their Euclidean distance is small and their cosine similarity is small
O: Their Euclidean distance is large but their cosine similarity is close to 1
O: Their Euclidean distance is large and their cosine similarity is close to 0
A: mc B
H: Distance depends on length; cosine similarity only on direction.
S: The distance is about 27 (large, because one document is ten times longer).
S: But both arrows point almost exactly along the "goal" axis, so the cosine similarity is nearly 1.
S: **Large distance, cosine close to 1** — which is why cosine similarity is preferred for comparing documents.

Q: Find the scalar projection of a = (5, 5) onto b = (3, 4), i.e. (a . b) / ||b||.
A: num 7
V: (5*3 + 5*4) / sqrt(3^2 + 4^2)
H: a . b = 35 and ||b|| = 5.
S: a . b = 15 + 20 = 35 and ||b|| = 5.
S: Projection = 35 / 5 = **7**.
