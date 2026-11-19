%% CHAPTER: Calculus in several variables
%% LABS: descent, optimizers
%% LESSON: Partial derivatives and the gradient
# Partial derivatives and the gradient

A model has many weights, and its loss depends on all of them at once. To train it we need to know how the loss changes when each weight moves, and which way to move them all together to go downhill fastest. That is what partial derivatives and the gradient tell us.

## Functions of several variables

A function such as `f(x, y) = x^2 + 3y^2` takes two inputs and gives one output. You can picture it as a landscape: `x` and `y` say where you stand, `f` is the height. A **contour diagram** draws lines of equal height, like a map:

```
   y
   |      .  -  -  -  .
   |   .   .  -  -  .   .        each ring is one height;
   |  .   .   .--.   .   .       the rings are squashed because
   |  .   .   .  .   .   .       f rises 3 times faster in y
   |   .   .  -  -  .   .
   |      .  -  -  -  .
   +---------------------------- x
              minimum at (0, 0)
```

## Partial derivatives

The **partial derivative** `∂f/∂x` is the rate of change of `f` when only `x` moves. To find it, differentiate with respect to `x` and treat every other variable as a constant:

```
  f(x, y) = x^2 y + 3y

  ∂f/∂x = 2xy            (y is a constant, so x^2 y -> 2x y and 3y -> 0)
  ∂f/∂y = x^2 + 3        (x is a constant, so x^2 y -> x^2 and 3y -> 3)

  at (2, 1):   ∂f/∂x = 2(2)(1) = 4      ∂f/∂y = 2^2 + 3 = 7
```

At `(2, 1)`, nudging `y` changes `f` almost twice as fast as nudging `x`.

## The gradient

Collect all the partial derivatives into one vector and you have the **gradient**:

```
  ∇f = ( ∂f/∂x , ∂f/∂y )
```

It has a geometric meaning that makes it the centre of machine learning:

- The gradient **points in the direction of steepest increase** of `f`.
- Its **length is the slope** in that direction.
- It is **perpendicular to the contour** through the point.
- At a minimum or maximum it is the **zero vector**: a stationary point, as in lesson 2.3.3.

### Worked example: one step of gradient descent

Let the loss be `L(w1, w2) = w1^2 + 3 w2^2`, starting from `w = (1, 1)` with learning rate 0.1:

```
  ∇L = (2 w1, 6 w2) = (2, 6)                       at (1, 1)

  w_new = w - 0.1 ∇L = (1, 1) - (0.2, 0.6) = (0.8, 0.4)

  L before: 1 + 3 = 4        L after: 0.64 + 3(0.16) = 1.12
```

Every weight moves in proportion to its own partial derivative. `w2`, which the loss is more sensitive to, moves three times as far. With millions of weights the rule is exactly the same: `w <- w - η ∇L`.

## Slope in any direction

The rate of change in the direction of a unit vector `u` is the dot product of the gradient with `u`, the **directional derivative**:

```
  slope along u = ∇f · u

  ∇f = (3, 4), u = (0.6, 0.8):   slope = 1.8 + 3.2 = 5
  ∇f = (3, 4), u = (0.8, -0.6):  slope = 2.4 - 2.4 = 0      (along the contour)
```

The dot product is largest when `u` points the same way as `∇f`, which is why the gradient is the direction of steepest ascent, and its negative the direction of steepest descent.

> Typing answers: give a gradient as a vector, such as `(6, 8)`.
%% PROBLEMS
Q: f(x, y) = 3x^2 + 2xy.
P: Find ∂f/∂x at (1, 2).
A: num 10
V: 6*1 + 2*2
P: Find ∂f/∂y at (1, 2).
A: num 2
V: 2*1
H: For ∂f/∂x treat y as a constant: 3x^2 -> 6x and 2xy -> 2y.
H: For ∂f/∂y treat x as a constant: 3x^2 -> 0 and 2xy -> 2x.
S: ∂f/∂x = 6x + 2y = 6 + 4 = **10**.
S: ∂f/∂y = 2x = **2**.

Q: Find ∂/∂x of x^2 y^3.
A: alg 2x y^3
H: y^3 is a constant as far as x is concerned.
S: ∂/∂x (x^2 y^3) = **2x y^3**.

Q: Find the gradient of f(x, y) = x^2 + y^2 at the point (3, 4).
A: vec 6, 8
H: ∇f = (2x, 2y).
S: ∇f = (2 x 3, 2 x 4) = **(6, 8)**, pointing straight away from the minimum at the origin.

Q: The loss is L(w1, w2) = w1^2 + 3 w2^2. Take one gradient descent step from (1, 1) with learning rate 0.1.
P: What is the gradient at (1, 1)?
A: vec 2, 6
P: What is the new point?
A: vec 0.8, 0.4
H: ∇L = (2 w1, 6 w2).
H: w_new = w - 0.1 ∇L.
S: ∇L = (2, 6).
S: w_new = (1, 1) - 0.1 (2, 6) = **(0.8, 0.4)**.

Q: At a point, ∇f = (3, 4). What is the rate of change of f in the direction of the unit vector u = (0.6, 0.8)?
A: num 5
V: 3*0.6 + 4*0.8
H: The directional derivative is ∇f · u.
S: ∇f · u = 3(0.6) + 4(0.8) = **5**. This u points the same way as the gradient, so 5 is the steepest slope, the length of (3, 4).

Q: Find the stationary point of f(x, y) = x^2 - 4x + y^2 + 2y.
A: vec 2, -1
H: Set both partial derivatives to zero: 2x - 4 = 0 and 2y + 2 = 0.
S: ∂f/∂x = 2x - 4 = 0 gives x = 2; ∂f/∂y = 2y + 2 = 0 gives y = -1.
S: The stationary point is **(2, -1)** (a minimum: the landscape is a bowl).

Q: Which direction does the gradient of a function point in?
O: The direction of steepest increase
O: The direction of steepest decrease
O: Along the contour, where the function stays the same
O: Always towards the origin
A: mc A
S: The gradient points **uphill** (A), as steeply as possible. Gradient descent therefore steps in the opposite direction, -∇L.

%% LESSON: The multivariable chain rule and Jacobians
# The multivariable chain rule and Jacobians

In a neural network a weight affects a neuron, which affects the next layer, and so on to the loss. Lesson 2.3.2 had the chain rule for one chain of functions. Here it grows to handle many paths and many variables at once. This is the mathematics that backpropagation (lesson 5.3.2) runs.

## Many paths: add them up

Let `z = f(x, y)`, where `x` and `y` both depend on `t`. A small change in `t` reaches `z` along two paths, and the effects add:

```
            t
           / \
     dx/dt    dy/dt
         /     \
        x       y
         \     /
     ∂z/∂x    ∂z/∂y
           \ /
            z

  dz/dt = ∂z/∂x · dx/dt  +  ∂z/∂y · dy/dt
```

**Multiply along each path, then add over the paths.** This one sentence is backpropagation.

### Worked example

`z = x^2 y` with `x = t` and `y = t^2`. Find `dz/dt` at `t = 1`.

```
  at t = 1:   x = 1, y = 1

  ∂z/∂x = 2xy = 2      dx/dt = 1
  ∂z/∂y = x^2 = 1      dy/dt = 2t = 2

  dz/dt = 2(1) + 1(2) = 4
```

Check: substituting gives `z = t^4`, so `dz/dt = 4t^3 = 4` at `t = 1`.

## The Jacobian

When a function has several inputs **and** several outputs, its derivative is a matrix. The **Jacobian** of `f: R^n -> R^m` has one row per output and one column per input:

```
  J[i][j] = ∂f_i / ∂x_j               shape: m x n

  f(x, y) = ( x^2 y , x + 3y )

        | ∂f1/∂x  ∂f1/∂y |   | 2xy   x^2 |                   | 4  1 |
  J  =  |                | = |           |    at (1, 2):  =  |      |
        | ∂f2/∂x  ∂f2/∂y |   |  1     3  |                   | 1  3 |
```

The Jacobian is the best **linear approximation** of `f` near a point: a small step `d` in the inputs changes the outputs by about `J d`. For a linear map `f(x) = A x` the approximation is exact, so the Jacobian is `A` itself.

## The chain rule for Jacobians

Composing functions multiplies their Jacobians, in the same order as the functions are applied from the outside in:

```
  h(x) = g(f(x))      ->      J_h = J_g J_f
```

A network layer is a linear map followed by an activation, and a network is a stack of layers, so its derivative is a product of Jacobians. Backpropagation multiplies them from the loss end, one vector at a time, which is far cheaper than forming the full matrices.

### Worked example: one neuron

A neuron computes `z = w x + b` and the loss is `L = z^2`. With `w = 2, x = 3, b = -5`:

```
  z = 2(3) - 5 = 1

  dL/dw = dL/dz · dz/dw = (2z)(x) = 2(1)(3) = 6
```

The path from `w` to `L` goes through `z`: the derivative of the loss with respect to `z`, times how `z` responds to `w`, which is the input `x`.

> Typing answers: a matrix goes row by row with `;` between rows, such as `4, 1; 1, 3`.
%% PROBLEMS
Q: z = x^2 + y^2, where x = 2t and y = 3t. Find dz/dt at t = 1.
A: num 26
V: 2*2*2 + 2*3*3
H: At t = 1, x = 2 and y = 3. ∂z/∂x = 2x and ∂z/∂y = 2y.
H: dz/dt = ∂z/∂x · dx/dt + ∂z/∂y · dy/dt, with dx/dt = 2 and dy/dt = 3.
S: dz/dt = (2 x 2)(2) + (2 x 3)(3) = 8 + 18 = **26**.
S: Check: z = 4t^2 + 9t^2 = 13t^2, so dz/dt = 26t = 26 at t = 1.

Q: z = xy, where x = 3t and y = t + 1. Find dz/dt at t = 2.
A: num 15
V: 3*3 + 6*1
H: At t = 2, x = 6 and y = 3. ∂z/∂x = y and ∂z/∂y = x.
S: dz/dt = y · 3 + x · 1 = 3(3) + 6(1) = **15**.

Q: Find the Jacobian of f(x, y) = (x^2 y, x + 3y) at the point (1, 2).
A: mat 4, 1; 1, 3
H: Row 1 holds the partial derivatives of x^2 y: (2xy, x^2). Row 2 those of x + 3y: (1, 3).
S: J = [[2xy, x^2], [1, 3]] = **[[4, 1], [1, 3]]** at (1, 2).

Q: f(v) = A v with A = [[2, 1], [0, 3]]. What is the Jacobian of f?
A: mat 2, 1; 0, 3
H: A linear map is its own best linear approximation.
S: f(x, y) = (2x + y, 3y), whose partial derivatives give **[[2, 1], [0, 3]]**, the matrix A itself.

Q: g and f have Jacobians J_g = [[1, 2], [0, 1]] and J_f = [[3, 0], [1, 1]] at the relevant points. Find the Jacobian of h(x) = g(f(x)).
A: mat 5, 2; 1, 1
H: J_h = J_g J_f: multiply the matrices in that order.
S: J_g J_f = [[1(3) + 2(1), 1(0) + 2(1)], [0(3) + 1(1), 0(0) + 1(1)]] = **[[5, 2], [1, 1]]**.

Q: A neuron computes z = w x + b and the loss is L = z^2, with w = 2, x = 3 and b = -5.
P: Find z.
A: num 1
V: 2*3 - 5
P: Find dL/dw.
A: num 6
V: 2*1*3
H: dL/dw = dL/dz · dz/dw, with dL/dz = 2z and dz/dw = x.
S: z = 6 - 5 = **1**.
S: dL/dw = 2z · x = 2(1)(3) = **6**.

Q: A function takes 3 inputs and produces 2 outputs. What shape is its Jacobian?
O: 3 x 2 (3 rows, 2 columns)
O: 2 x 3 (2 rows, 3 columns)
O: 3 x 3
O: 2 x 2
A: mc B
S: One **row per output** and one column per input: **2 x 3** (B).
