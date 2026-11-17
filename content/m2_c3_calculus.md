%% CHAPTER: Introductory calculus: rates of change and optimisation
%% LABS: tangent, descent
%% LESSON: Rates of change and tangents
# Rates of change and tangents

Calculus answers one question: **how fast is something changing right now?** For machine learning the "something" is the model's error and the question becomes "if I nudge this weight a little, does the error go up or down, and by how much?" Answer that for every weight and you know how to improve the model. That is the whole of training.

## Average rate of change

For a straight line the gradient is the same everywhere. For a curve it is not — a hill is gentle in some places and steep in others. We can still measure an **average** steepness between two points by joining them with a straight line, called a **secant** (or chord).

```
      y = x^2
       |                     . Q (3, 9)
       |                   .'
       |                 .'      secant PQ
       |               .'        gradient = (9 - 1)/(3 - 1) = 4
       |            ..'
       |       ..-''
       |  P.-''
       +---(1, 1)------------------- x
```

Between `x = 1` and `x = 3` the curve `y = x^2` climbs from 1 to 9, an average rate of `8 / 2 = 4`.

In everyday terms: if you drive 120 miles in 2 hours, your average speed is 60 mph. But your speedometer did not read 60 the whole time.

## Instantaneous rate of change

The speedometer shows your speed **at an instant**. On a graph, the instantaneous rate of change at a point is the gradient of the **tangent** — the straight line that just touches the curve there, pointing exactly the way the curve is heading.

```
       |                  /
       |                 /     tangent at P: touches the curve
       |               ./      at one point and has the same
       |             .'/       direction as the curve there
       |          ..' /
       |      P.-'   /
       |   ..-' /
       +-------/-------------------- x
```

## From secant to tangent: shrink the gap

How do we find the tangent's gradient when it only touches at one point and gradient needs two? Take a second point very close by, and let it slide towards the first.

**Worked example.** Estimate the gradient of `y = x^2` at `x = 1`. Let the second point be at `x = 1 + h`.

```
    h      second point        secant gradient = rise / run
  ------  ----------------    ------------------------------
   1      (2, 4)              (4 - 1) / 1          = 3
   0.5    (1.5, 2.25)         (2.25 - 1) / 0.5     = 2.5
   0.1    (1.1, 1.21)         (1.21 - 1) / 0.1     = 2.1
   0.01   (1.01, 1.0201)      (1.0201 - 1) / 0.01  = 2.01
   0.001  (1.001, 1.002001)   0.002001 / 0.001     = 2.001
```

As `h` shrinks, the secant gradient homes in on **2**. That limiting value is the gradient of the tangent, and we call it the **derivative** of the function at `x = 1`.

## Doing it with algebra

We can see why the answer is exactly 2. The secant gradient between `x` and `x + h` is

```
   (x + h)^2 - x^2       x^2 + 2xh + h^2 - x^2       2xh + h^2
  -----------------  =  -----------------------  =  -----------  =  2x + h
          h                        h                      h
```

As `h` shrinks to nothing, `2x + h` becomes `2x`. So the gradient of `y = x^2` at any point `x` is `2x`: at `x = 1` it is 2, at `x = 3` it is 6, at `x = -2` it is -4, and at `x = 0` it is 0 (the flat bottom of the bowl).

## Notation

The derivative is a new function that gives the gradient at every point. It is written in several equivalent ways:

```
  f'(x)     read "f dashed of x" or "f prime of x"
  dy/dx     read "dee y by dee x": a tiny change in y per tiny change in x
```

So for `f(x) = x^2` we have `f'(x) = 2x`.

## Reading the sign of the gradient

```
  f'(x) > 0   the curve is rising   /  increase x -> f increases
  f'(x) < 0   the curve is falling  \  increase x -> f decreases
  f'(x) = 0   the curve is flat     _  top of a hill or bottom of a valley
```

This is exactly the information a learning algorithm needs. If the error's gradient with respect to a weight is positive, increasing the weight makes the error worse — so decrease it. If negative, increase it. **Always step against the gradient.**

## Estimating gradients numerically

Computers can estimate any derivative using the secant idea with a very small `h`:

```
  f'(x) is approximately ( f(x + h) - f(x) ) / h      for small h
```

This is called a **finite difference**. This course's own test-suite uses it to double-check every hand-derived gradient in the machine-learning code.

> Try it: open the Tangent & Derivative Lab (press 1). Shrink `h` and watch the yellow secant swing onto the green tangent.
%% PROBLEMS
Q: A car travels 150 miles in 3 hours. What is its average speed in mph?
A: num 50
V: 150 / 3
H: Average rate = change in distance ÷ change in time.
S: 150 ÷ 3 = **50 mph**. This is an average rate of change — the gradient of a secant on the distance-time graph.

Q: For y = x^2, find the gradient of the secant joining the points where x = 1 and x = 3.
A: num 4
V: (3^2 - 1^2) / (3 - 1)
H: Find the two y-values, then use rise ÷ run.
S: At x = 1, y = 1. At x = 3, y = 9.
S: Gradient = (9 - 1) / (3 - 1) = 8 / 2 = **4**.

Q: For y = x^2, find the gradient of the secant from x = 2 to x = 2.1.
P: What is y when x = 2.1?
A: num 4.41
V: 2.1^2
P: Now compute (4.41 - 4) / 0.1.
A: num 4.1
V: (2.1^2 - 2^2) / 0.1
H: Rise = 4.41 - 4 = 0.41, run = 0.1.
S: At x = 2, y = 4. At x = 2.1, y = 4.41.
S: Secant gradient = 0.41 / 0.1 = **4.1**.
S: This is close to the true tangent gradient at x = 2, which is 2x = 4.

Q: The derivative of f(x) = x^2 is f'(x) = 2x. What is the gradient of the curve at x = -3?
A: num -6
V: 2 * (-3)
H: Substitute x = -3 into the derivative.
S: f'(-3) = 2(-3) = **-6**. The curve is falling steeply there.

Q: At a certain point, f'(x) = -2.5. What is the curve doing at that point?
O: Rising
O: Falling
O: Flat
A: mc B
H: Look at the sign of the gradient.
S: A negative gradient means the function decreases as x increases: the curve is **falling**.

Q: A model's error E depends on a weight w. At the current weight, the gradient dE/dw is positive. To reduce the error, should the weight be increased or decreased?
O: Increased
O: Decreased
O: Left alone
A: mc B
H: A positive gradient means "increasing w increases E". We want E to go down.
S: Positive gradient: raising w raises the error. So we should **decrease** w.
S: This "step against the gradient" rule is the core of gradient descent.

Q: Use the finite-difference formula (f(x + h) - f(x)) / h with h = 0.01 to estimate the gradient of f(x) = x^3 at x = 1. Give your answer to 2 decimal places.
A: num 3.03 ~0.006
V: (1.01^3 - 1^3) / 0.01
H: 1.01^3 = 1.030301.
S: f(1.01) = 1.030301 and f(1) = 1.
S: Estimate = 0.030301 / 0.01 = **3.03**.
S: The exact gradient is 3 (you will see why in the next lesson): the estimate is close, and gets closer as h shrinks.
%% LESSON: Differentiation rules: the power rule and the chain rule
# Differentiation rules: the power rule and the chain rule

Shrinking secants works, but it is slow. Fortunately a handful of rules let you write down a derivative at sight. Two of them — the **power rule** and the **chain rule** — are enough to derive everything needed to train a neural network.

## The power rule

To differentiate a power of x: **multiply by the power, then reduce the power by one**.

```
  if  y = x^n   then   dy/dx = n x^(n-1)

  x^2  ->  2x          x^3  ->  3x^2          x^5  ->  5x^4
```

We proved the first of these in the last lesson. Two special cases:

```
  y = x       (that is x^1)   ->   dy/dx = 1     a line with gradient 1
  y = 7       (a constant)    ->   dy/dx = 0     a flat line never changes
```

## Constants multiply through; sums split

A number in front stays in front, and you differentiate a sum one term at a time.

**Worked example.** Differentiate `y = 3x^2 + 5x - 7`.

```
  3x^2  ->  3 x 2x  =  6x
  5x    ->  5
  -7    ->  0

  dy/dx = 6x + 5
```

At `x = 2` the gradient is `6(2) + 5 = 17`.

Negative and fractional powers obey the same rule. Since `1/x = x^-1`, its derivative is `-1 x^-2 = -1/x^2`.

## Three derivatives to memorise

```
  function        derivative
  e^x             e^x              (it is its own derivative)
  ln(x)           1/x
  sin(x)          cos(x)
```

## The chain rule: derivatives of composite functions

What about `y = (3x + 1)^2`? This is a function inside a function: an **inner** function `u = 3x + 1` fed into an **outer** function `y = u^2`.

```
   x  --->  [ u = 3x + 1 ]  --->  [ y = u^2 ]  --->  y
```

Think of gears. If turning `x` by one notch turns `u` by 3 notches, and turning `u` by one notch turns `y` by `2u` notches, then turning `x` by one notch turns `y` by `2u x 3` notches. **Rates of change multiply along the chain:**

```
   dy     dy     du
  ---- = ---- x ----
   dx     du     dx
```

In words: **differentiate the outside (leaving the inside alone), then multiply by the derivative of the inside.**

**Worked example.** Differentiate `y = (3x + 1)^2`.

```
  outer:  y = u^2        dy/du = 2u
  inner:  u = 3x + 1     du/dx = 3

  dy/dx = 2u x 3 = 6(3x + 1) = 18x + 6

  check by expanding first: (3x + 1)^2 = 9x^2 + 6x + 1 -> 18x + 6  same!
```

**Second example.** Differentiate `y = e^(2x)`.

```
  outer: e^u -> e^u        inner: 2x -> 2
  dy/dx = e^(2x) x 2 = 2e^(2x)
```

## Longer chains

With three functions nested, `y = f(g(h(x)))`, the pattern simply continues — one factor per link:

```
  dy/dx = f'(...) x g'(...) x h'(x)
```

A neural network is exactly such a chain: the loss depends on the output, which depends on a hidden layer, which depends on an earlier layer, which depends on a weight. **Backpropagation** is nothing but the chain rule applied link by link, from the loss backwards to each weight. You will step through it number by number in Module 5.

## A derivative you will need: the squared error

The error of a simple model for one data point is `E = (wx - y)^2`, where `x` and `y` are fixed data and `w` is the weight we can change. Differentiate with respect to `w` using the chain rule:

```
  outer:  u^2  ->  2u            inner:  u = wx - y  ->  du/dw = x

  dE/dw = 2(wx - y) x x
```

"Twice the error, times the input." This one line is the engine of linear regression in Module 4.

## Partial derivatives

When a function has several inputs, such as `f(w, b) = w^2 + 3b`, we can ask how it changes with each input separately, **holding the others fixed**. These are **partial derivatives**, written with a curly d:

```
  df/dw = 2w        (treat b as a constant)
  df/db = 3         (treat w as a constant)
```

The list of all partial derivatives is called the **gradient** of the function.

> Typing answers: type derivatives as expressions, e.g. `6x + 5`.
%% PROBLEMS
Q: Differentiate y = x^4.
A: alg 4x^3
H: Multiply by the power, then reduce the power by one.
S: Power rule: bring down the 4 and reduce the power to 3. dy/dx = **4x^3**.

Q: Differentiate y = 3x^2 + 5x - 7.
A: alg 6x + 5
H: Differentiate term by term. A constant differentiates to 0.
S: 3x^2 gives 6x; 5x gives 5; -7 gives 0.
S: dy/dx = **6x + 5**.

Q: Find the gradient of the curve y = x^3 - 2x at the point where x = 2.
P: First differentiate. What is dy/dx?
A: alg 3x^2 - 2
P: Now substitute x = 2. What is the gradient?
A: num 10
V: 3*2^2 - 2
H: Differentiate first, then substitute.
S: dy/dx = 3x^2 - 2.
S: At x = 2: 3(4) - 2 = **10**.

Q: Use the chain rule to differentiate y = (2x + 5)^3.
P: Let u = 2x + 5, so y = u^3. What is du/dx?
A: num 2
P: dy/du = 3u^2. Multiply the two and write the answer in terms of x.
A: alg 6(2x + 5)^2
H: dy/dx = dy/du x du/dx = 3u^2 x 2.
S: Outer: u^3 differentiates to 3u^2. Inner: 2x + 5 differentiates to 2.
S: dy/dx = 3(2x + 5)^2 x 2 = **6(2x + 5)^2**.

Q: Differentiate y = e^(3x).
A: alg 3e^(3x)
H: The derivative of e^u is e^u; then multiply by the derivative of the inside.
S: Outer: e^u stays e^u. Inner: 3x differentiates to 3.
S: dy/dx = **3e^(3x)**.

Q: The squared error for one data point is E = (wx - y)^2. With x = 2, y = 10 and current weight w = 3, find dE/dw.
P: The formula is dE/dw = 2(wx - y) times x. First, what is the error term wx - y?
A: num -4
V: 3*2 - 10
P: Now compute 2 times (-4) times x.
A: num -16
V: 2 * (3*2 - 10) * 2
H: Substitute the numbers into dE/dw = 2(wx - y)x.
S: wx - y = 3(2) - 10 = -4 (the prediction is 4 too low).
S: dE/dw = 2 x (-4) x 2 = **-16**.
S: The gradient is negative, so increasing w will reduce the error — which makes sense, as the prediction is too low.

Q: For f(w, b) = w^2 + 3wb, find the partial derivative with respect to w (treat b as a constant).
A: alg 2w + 3b
H: Differentiate each term with respect to w. In 3wb, the 3b is just a constant multiplier.
S: w^2 differentiates to 2w.
S: 3wb = (3b)w differentiates to 3b.
S: df/dw = **2w + 3b**.

Q: f(x) = {a}x^{n}. Find f'({k}).
G: a = int(2, 9); n = int(2, 5); k = int(1, 3)
A: num {= a*n*k^(n - 1)}
V: {a} * {n} * {k}^({n} - 1)
H: The power rule: bring the power down and reduce it by one.
S: f'(x) = {a} × {n} x^{= n - 1} = {= a*n}x^{= n - 1}
S: f'({k}) = {= a*n} × {k}^{= n - 1} = **{= a*n*k^(n - 1)}**
%% LESSON: Finding minima and maxima
# Finding minima and maxima

"Training a model" means **minimising** a function: the loss, which measures how wrong the model is. So the question "where is this function smallest?" is the central question of machine learning. Calculus gives two answers — an exact one for simple functions, and a step-by-step one (gradient descent) that works even when the function has billions of inputs.

## Stationary points

At the bottom of a valley or the top of a hill, a curve is momentarily flat: the tangent is horizontal and the gradient is zero.

```
     maximum                      f'(x) = 0 at each marked point
        _._
      .'   '.                 .'
    .'       '.             .'
   /           '.         .'
                 '._   _.'
                    '.'
                  minimum
```

Points where `f'(x) = 0` are called **stationary points**. To find them: differentiate, set the derivative equal to zero, and solve.

**Worked example.** Find the minimum of `f(x) = x^2 - 6x + 11`.

```
  f'(x) = 2x - 6
  set f'(x) = 0:    2x - 6 = 0    ->    x = 3
  the value there:  f(3) = 9 - 18 + 11 = 2

  the minimum is 2, at x = 3
```

(This matches the vertex formula from the quadratics lesson — calculus gives the same answer by a method that generalises.)

## Minimum or maximum? The second derivative

A zero gradient alone does not say whether you are at the bottom or the top. Differentiate again. The **second derivative** `f''(x)` measures how the gradient itself is changing — the curvature.

```
  f''(x) > 0    curves upward like a cup     U    ->  minimum
  f''(x) < 0    curves downward like a cap   n    ->  maximum
```

**Worked example.** Find and classify the stationary points of `f(x) = x^3 - 3x`.

```
  f'(x)  = 3x^2 - 3 = 0    ->    x^2 = 1    ->    x = 1  or  x = -1
  f''(x) = 6x

  at x =  1:  f'' =  6 > 0   minimum,   f(1)  = 1 - 3  = -2
  at x = -1:  f'' = -6 < 0   maximum,   f(-1) = -1 + 3 =  2
```

## Local versus global

A **local** minimum is lower than everything nearby. The **global** minimum is the lowest point of all. A function can have several local minima of different depths.

```
    \                              /
     \        _                   /
      \      / \                 /
       \_   /   \               /
         \_/     \             /
       local      \           /
      minimum      \_       _/
                     \_____/
                  global minimum
```

Setting the derivative to zero finds all the flat points, but cannot tell you which valley is deepest without checking each.

## When algebra runs out: gradient descent

For a neural network the loss depends on millions of weights, and "set the derivative to zero and solve" is hopeless. Instead we walk downhill:

```
  1. start somewhere
  2. compute the gradient at your current position
  3. take a small step in the downhill direction
  4. repeat until the gradient is (nearly) zero
```

As a formula, with step size `lr` (the **learning rate**):

```
  x_new = x_old - lr x f'(x_old)
```

The minus sign is the "step against the gradient" rule: if the slope is positive, move left; if negative, move right.

**Worked example.** Minimise `f(x) = x^2` starting at `x = 4` with `lr = 0.25`. Here `f'(x) = 2x`.

```
  step   x      f'(x) = 2x    x_new = x - 0.25 x f'(x)
   1     4         8           4 - 2    = 2
   2     2         4           2 - 1    = 1
   3     1         2           1 - 0.5  = 0.5
   4     0.5       1           0.5 - 0.25 = 0.25
```

Each step halves the distance to the minimum at `x = 0`. Notice the steps shrink on their own as the slope flattens.

## The learning rate matters

```
  too small:    safe, but painfully slow — thousands of tiny steps
  just right:   quick, steady progress to the bottom
  too large:    overshoots the valley; can bounce further away every step
```

For `f(x) = x^2`, a learning rate of 1 makes `x` jump from 4 to -4 to 4 forever; anything bigger and the jumps grow without limit — the method **diverges**. And because gradient descent only feels the local slope, it settles in whichever valley is downhill from its starting point, which may be a local minimum rather than the global one.

> Try it: the Gradient Descent Playground (press 2) lets you take these steps yourself. Reproduce the table above, then find a learning rate that diverges.
%% PROBLEMS
Q: Find the x-coordinate of the stationary point of f(x) = x^2 - 8x + 3.
P: Differentiate. What is f'(x)?
A: alg 2x - 8
P: Solve f'(x) = 0. What is x?
A: num 4
V: 8 / 2
H: Set 2x - 8 = 0.
S: f'(x) = 2x - 8.
S: 2x - 8 = 0 gives x = **4**.

Q: What is the minimum value of f(x) = x^2 - 8x + 3?
A: num -13
V: 4^2 - 8*4 + 3
H: Substitute the x-value of the stationary point (x = 4) into f.
S: f(4) = 16 - 32 + 3 = **-13**.

Q: For f(x) = x^3 - 12x, the stationary points are where 3x^2 - 12 = 0. Give both x-values.
A: set {-2, 2}
H: 3x^2 = 12, so x^2 = 4.
S: 3x^2 - 12 = 0 gives x^2 = 4, so x = **-2 or 2**.

Q: For f(x) = x^3 - 12x, the second derivative is f''(x) = 6x. What kind of stationary point is at x = 2?
O: A maximum, because f''(2) > 0
O: A minimum, because f''(2) > 0
O: A maximum, because f''(2) < 0
O: A minimum, because f''(2) < 0
A: mc B
H: Evaluate f''(2). Positive curvature is cup-shaped.
S: f''(2) = 12, which is positive: the curve is cup-shaped there, so it is a **minimum**.
S: (At x = -2, f'' = -12, so that one is a maximum.)

Q: Gradient descent on f(x) = x^2 uses the update x_new = x - lr x 2x. Starting at x = 5 with lr = 0.1, what is x after one step?
A: num 4
V: 5 - 0.1 * 2 * 5
H: The gradient at x = 5 is 2 x 5 = 10.
S: Gradient = 2(5) = 10.
S: x_new = 5 - 0.1 x 10 = **4**.

Q: Continue from the previous question (f(x) = x^2, lr = 0.1). What is x after the second step, starting from x = 4?
A: num 3.2
V: 4 - 0.1 * 2 * 4
H: The gradient is now 2 x 4 = 8.
S: Gradient = 2(4) = 8.
S: x_new = 4 - 0.1 x 8 = **3.2**.
S: Each step multiplies x by 0.8, so it creeps steadily towards 0.

Q: Gradient descent on f(x) = x^2 starts at x = 2 with learning rate lr = 1.5. What is x after one step, and what does this tell you?
P: Compute x_new = 2 - 1.5 x (2 x 2).
A: num -4
V: 2 - 1.5 * 2 * 2
P: Is the new point closer to or further from the minimum at x = 0? Type closer or further.
A: text further
H: Compare |-4| with |2|.
S: Gradient = 4, so x_new = 2 - 1.5 x 4 = **-4**.
S: The step overshot the minimum and landed twice as far away on the other side. Repeating this, the distance doubles every step: the learning rate is too large and the method **diverges**.

Q: Gradient descent stops moving when the gradient is zero. On a function with several valleys, where is it guaranteed to end up?
O: Always at the global minimum
O: At a stationary point downhill from where it started, which may only be a local minimum
O: At the maximum
A: mc B
H: The algorithm only ever "feels" the slope where it currently stands.
S: Gradient descent follows the local slope downhill, so it finds **a stationary point near its start — possibly only a local minimum**.
S: Different starting points can lead to different valleys.
