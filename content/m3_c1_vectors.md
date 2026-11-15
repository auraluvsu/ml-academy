%% CHAPTER: Scalars, vectors and their geometry
%% LABS: vectors
%% LESSON: Scalars, vectors, addition and scalar multiplication
# Scalars, vectors, addition and scalar multiplication

To a machine-learning model, everything is a list of numbers. A house is `(size, bedrooms, age)`. A greyscale image is a list of pixel brightnesses. A word is a list of several hundred numbers that capture its meaning. These lists are called **vectors**, and linear algebra is the set of rules for working with them.

## Scalars and vectors

A **scalar** is a single number: `5`, `-2.7`, a temperature, a price.

A **vector** is an ordered list of numbers. Each number is a **component** (or element), and the number of components is the vector's **dimension**.

```
  a scalar:            7

  a 2-D vector:        v = (3, 4)

  a 3-D vector:        h = (120, 3, 15)  a house: 120 m^2, 3 beds, age 15

  written as a column:      [ 120 ]
                        h = [   3 ]
                            [  15 ]
```

Order matters: `(3, 4)` and `(4, 3)` are different vectors. Vectors are often printed in bold or with an arrow on top; in this course we simply use letters such as `a`, `b`, `v` and say that they are vectors.

## Vectors as data

A table of data is a stack of vectors — one per row.

```
           size   beds   age
  house 1   80     2      30      -> the vector (80, 2, 30)
  house 2  120     3      15      -> the vector (120, 3, 15)
  house 3   65     1       5      -> the vector (65, 1, 5)
```

Each row is a point in "feature space". Houses with similar vectors are similar houses. That simple idea powers recommendation systems, search engines and face recognition.

## Vector addition

To add two vectors, add the matching components. The vectors must have the same dimension.

```
  (a1, a2) + (b1, b2) = (a1 + b1, a2 + b2)
```

**Worked example.** `a = (3, 1)` and `b = (1, 2)`.

```
  a + b = (3 + 1, 1 + 2) = (4, 3)
```

Subtraction works the same way, component by component: `a - b = (3 - 1, 1 - 2) = (2, -1)`.

Addition does not care about order: `a + b = b + a`.

## Scalar multiplication

To multiply a vector by a scalar, multiply **every** component by that number.

```
  k (a1, a2) = (k a1, k a2)
```

**Worked example.** With `a = (3, 1)`:

```
  2a   = (6, 2)         twice as long, same direction
  0.5a = (1.5, 0.5)     half as long, same direction
  -1a  = (-3, -1)       same length, opposite direction
  0a   = (0, 0)         the zero vector
```

This is where the word "scalar" comes from: it **scales** the vector.

## Combining the two operations

Addition and scalar multiplication can be mixed freely, and the ordinary rules of algebra apply.

**Worked example.** With `a = (3, 1)` and `b = (1, 2)`, find `2a - 3b`.

```
  2a      = (6, 2)
  3b      = (3, 6)
  2a - 3b = (6 - 3, 2 - 6) = (3, -4)
```

An expression like `2a - 3b` — scale some vectors, then add them — is called a **linear combination**. It is the single most important operation in linear algebra, and you will see in a moment that a neural network's neuron computes exactly this.

## The zero vector and unit vectors

The **zero vector** `(0, 0)` has every component zero; adding it changes nothing. The **standard unit vectors** point one step along each axis:

```
  i = (1, 0)        j = (0, 1)
```

Every 2-D vector is a linear combination of these two: `(3, 4) = 3i + 4j`. "Go 3 along, then 4 up."

## Where you will meet this in ML

- A model's **weights** form a vector, and so do its inputs.
- Gradient descent's update rule is a vector equation: `weights_new = weights_old - lr x gradient`. That is one scalar multiplication and one vector subtraction.
- Averaging a set of data points — as k-means does to find a cluster centre — is adding the vectors and scaling by `1/n`.

> Typing answers: enter a vector as numbers separated by commas, e.g. `4, 3`. Brackets are optional.
%% PROBLEMS
Q: What is the dimension of the vector (5, -2, 0, 8)?
A: num 4
H: Count the components.
S: The vector has four components, so its dimension is **4**.

Q: Calculate (2, 5) + (4, -3).
A: list 6, 2
H: Add the first components together, then the second components.
S: (2 + 4, 5 + (-3)) = **(6, 2)**.

Q: Calculate (7, 1, 4) - (2, 3, 4).
A: list 5, -2, 0
H: Subtract component by component.
S: (7 - 2, 1 - 3, 4 - 4) = **(5, -2, 0)**.

Q: Calculate 3 x (2, -1).
A: list 6, -3
H: Multiply every component by 3.
S: 3(2, -1) = (3 x 2, 3 x -1) = **(6, -3)**.

Q: Given a = (3, 1) and b = (1, 2), calculate 2a + b.
P: First find 2a.
A: list 6, 2
P: Now add b = (1, 2).
A: list 7, 4
H: Scale first, then add component by component.
S: 2a = (6, 2).
S: 2a + b = (6 + 1, 2 + 2) = **(7, 4)**.

Q: Given a = (4, 2) and b = (1, 3), calculate a - 2b.
A: list 2, -4
H: 2b = (2, 6). Now subtract from a.
S: 2b = (2, 6).
S: a - 2b = (4 - 2, 2 - 6) = **(2, -4)**.

Q: A weight vector is w = (0.5, -1.0) and its gradient is g = (2, -4). One step of gradient descent computes w - 0.1 x g. What is the new weight vector?
P: First compute 0.1 x g.
A: list 0.2, -0.4
P: Now subtract that from w.
A: list 0.3, -0.6
H: Subtracting a negative component adds: -1.0 - (-0.4) = -0.6.
S: 0.1 x g = (0.2, -0.4).
S: w - 0.1g = (0.5 - 0.2, -1.0 - (-0.4)) = **(0.3, -0.6)**.
S: Every training step of every model in this course is this one vector calculation.
%% LESSON: Geometric intuition: arrows, directions and linear combinations
# Geometric intuition: arrows, directions and linear combinations

A vector is a list of numbers — but it is also an **arrow**. Holding both pictures in your head at once is the key to linear algebra: the lists are how computers calculate, and the arrows are how humans understand what the calculation means.

## A vector is an arrow

The vector `(3, 2)` can be drawn as an arrow from the origin to the point `(3, 2)`: go 3 along and 2 up.

```
      y
    3 |
    2 |           . tip (3, 2)
    1 |      . '
      |  . '
    --+-------------- x
      0   1   2   3
```

An arrow has two properties: a **length** (magnitude) and a **direction**. Where you draw it does not matter — `(3, 2)` means "3 right, 2 up" wherever you start. A vector describes a **movement** (a displacement), not a location.

## Addition: tip to tail

To add `a + b` geometrically, walk along `a`, then from where you finish walk along `b`. The sum is the arrow from your starting point straight to your final position.

```
      y
    3 |              . a + b = (4, 3)
      |            .'^
    2 |          .'  |  b = (1, 2)
      |        .'    |
    1 |      .'  ___-'  a = (3, 1)
      |   _.-'''
    --+------------------ x
      0   1   2   3   4
```

Walking along `b` first and then `a` reaches the same point — the two routes form a parallelogram, which is why `a + b = b + a`.

## Subtraction: the arrow between two points

`a - b` is the arrow that takes you **from the tip of b to the tip of a**. This makes subtraction the natural way to compare two things:

```
  b = (1, 2),  a = (4, 6)
  a - b = (3, 4)      "to get from b to a, go 3 right and 4 up"
```

The distance between two data points is the length of their difference vector — exactly the Euclidean distance from Module 2. For the example above that length is `sqrt(3^2 + 4^2) = 5`.

## Scaling: stretch, shrink, flip

Multiplying by a scalar changes the length but keeps the arrow on the same line through the origin.

```
        -a          0          a                  2a
   <-----------*----.----*---------->  ---------->
                       same line, different lengths
```

- `k > 1` stretches, `0 < k < 1` shrinks.
- `k < 0` flips the arrow to point the opposite way.
- All the multiples of one vector together make a straight **line** through the origin.

## Linear combinations: reaching anywhere

Take two vectors pointing in different directions, say `a = (1, 0)` and `b = (0, 1)`. By choosing scalars `s` and `t`, the linear combination `s a + t b` can reach **any** point of the plane: `s` controls how far to go along `a`, and `t` how far along `b`.

**Worked example.** Reach the point `(5, 4)` using `a = (1, 1)` and `b = (1, -1)`.

```
  we need  s(1, 1) + t(1, -1) = (5, 4)

  first components:    s + t = 5
  second components:   s - t = 4

  add the equations:   2s = 9   ->   s = 4.5,   so t = 0.5

  check: 4.5(1, 1) + 0.5(1, -1) = (4.5 + 0.5, 4.5 - 0.5) = (5, 4)
```

The set of all points you can reach is called the **span** of the vectors. Two vectors that point along the same line (such as `(1, 2)` and `(2, 4)`) only span that line — the second adds no new direction. Such vectors are called **linearly dependent**.

## High dimensions: trust the algebra

We cannot draw a 300-dimensional arrow. But every rule above — tip-to-tail addition, scaling, difference vectors, lengths — works identically in any number of dimensions. So we build intuition in 2-D and 3-D, then let the algebra carry it upwards.

A famous illustration: when words are turned into vectors by a language model, directions carry meaning. The arrow from "man" to "woman" is nearly the same as the arrow from "king" to "queen", so

```
  king - man + woman   lands very close to   queen
```

That is vector subtraction and addition, in a few hundred dimensions, capturing an analogy.

## The neuron as a linear combination

A single artificial neuron takes inputs `x1, x2, x3`, multiplies each by a weight and adds the results:

```
  z = w1 x1 + w2 x2 + w3 x3 + b
```

Each weight says how much attention to pay to each input. In the next chapter you will see this written far more compactly as a **dot product**.

> Try it: open the Vector Lab (press 1). Change the components of `a` and `b` and watch the green sum arrow complete the parallelogram.
%% PROBLEMS
Q: The vector v = (4, -3) is drawn as an arrow from the origin. Which way does it point?
O: 4 right and 3 up
O: 4 right and 3 down
O: 4 left and 3 down
O: 3 right and 4 down
A: mc B
H: The first component is the horizontal movement, the second the vertical. Negative means down.
S: 4 is the x-component (right) and -3 is the y-component (down): **4 right and 3 down**.

Q: You walk along a = (2, 3) and then along b = (4, -1). Where do you end up relative to your start?
A: list 6, 2
H: Tip-to-tail addition: add the components.
S: a + b = (2 + 4, 3 + (-1)) = **(6, 2)**.

Q: Point P is at (1, 2) and point Q is at (6, 5). What vector takes you from P to Q?
A: list 5, 3
H: Subtract the starting position from the finishing position: Q - P.
S: Q - P = (6 - 1, 5 - 2) = **(5, 3)**: go 5 right and 3 up.

Q: Two data points are a = (7, 5) and b = (4, 1). Find the distance between them.
P: Find the difference vector a - b.
A: list 3, 4
P: Find the length of that vector using Pythagoras.
A: num 5
V: sqrt((7 - 4)^2 + (5 - 1)^2)
H: Length = sqrt(3^2 + 4^2).
S: a - b = (3, 4).
S: Its length is sqrt(3^2 + 4^2) = sqrt(25) = **5**.

Q: The vector a = (2, 1) is multiplied by -3. Which statement describes the result?
O: Same direction, three times as long
O: Opposite direction, three times as long
O: Opposite direction, same length
O: Perpendicular, three times as long
A: mc B
H: The size of the scalar changes the length; its sign decides whether the arrow flips.
S: -3a = (-6, -3). The factor 3 triples the length and the minus sign reverses it: **opposite direction, three times as long**.

Q: Find the scalars s and t such that s(1, 0) + t(0, 1) = (7, -2). Give s then t, separated by a comma.
A: list 7, -2
H: (1, 0) only affects the first component; (0, 1) only affects the second.
S: s(1, 0) + t(0, 1) = (s, t). To equal (7, -2) we need **s = 7 and t = -2**.
S: Every 2-D vector is a combination of the unit vectors in exactly this way.

Q: Find s and t such that s(1, 1) + t(1, -1) = (6, 2). Give s then t, separated by a comma.
P: The first components give s + t = 6 and the second give s - t = 2. Add the two equations: what is s?
A: num 4
V: (6 + 2) / 2
P: Now give both s and t.
A: list 4, 2
H: Once you know s, use s + t = 6 to find t.
S: Adding the equations: 2s = 8, so s = 4. Then t = 6 - 4 = 2.
S: Check: 4(1, 1) + 2(1, -1) = (4 + 2, 4 - 2) = (6, 2). So **s = 4, t = 2**.

Q: Which pair of vectors can only reach points on a single line (that is, they are linearly dependent)?
O: (1, 0) and (0, 1)
O: (1, 2) and (2, 4)
O: (1, 1) and (1, -1)
O: (3, 0) and (1, 5)
A: mc B
H: Look for a pair where one is just a scaled copy of the other.
S: (2, 4) = 2 x (1, 2): both point along the same line, so combinations of them never leave it. **(1, 2) and (2, 4)** are linearly dependent.
