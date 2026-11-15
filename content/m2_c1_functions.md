%% CHAPTER: Functions and non-linear graphs
%% LABS: graph
%% LESSON: Functions, notation and composite functions
# Functions, notation and composite functions

A machine-learning model **is** a function: something goes in (an image, a sentence, a house's size) and something comes out (a label, a translation, a price). A deep neural network is many simple functions chained together. This lesson gives you the notation to talk about both ideas precisely.

## A function is a machine

A function takes an input, applies a fixed rule, and produces exactly one output.

```
              +-----------------+
   input  --> |   f: double it, | -->  output
     x        |   then add 3    |       f(x)
              +-----------------+

   f(x) = 2x + 3
```

The notation `f(x)` is read "f of x". It does **not** mean f times x. It names the output of the machine `f` when the input is `x`.

## Evaluating a function

To find `f(4)`, replace every `x` in the rule with 4:

```
  f(x) = 2x + 3
  f(4) = 2(4) + 3 = 11
  f(-1) = 2(-1) + 3 = 1
  f(0) = 3
```

The letter is only a placeholder. `f(t) = 2t + 3` is the same machine. You can even feed in an expression: `f(a + 1) = 2(a + 1) + 3 = 2a + 5`.

## Working backwards

If `f(x) = 2x + 3` and you are told `f(x) = 15`, you are being asked "which input gives output 15?" — that is solving an equation:

```
  2x + 3 = 15    ->    2x = 12    ->    x = 6
```

## Domain and range

The **domain** is the set of inputs a function accepts; the **range** is the set of outputs it can produce. For `g(x) = x^2` any number can go in, but only numbers `>= 0` come out, because a square is never negative. For `h(x) = 1/x`, the input 0 is not allowed.

## Composite functions: machines in a chain

Feed the output of one function straight into another and you get a **composite function**.

```
   x --> [  g  ] --> g(x) --> [  f  ] --> f(g(x))
```

`f(g(x))` — also written `fg(x)` — means "do g first, then do f to the result". **The function nearest the x acts first.** Read it from the inside out.

**Worked example.** Let `f(x) = 2x + 3` and `g(x) = x^2`. Find `f(g(4))` and `g(f(4))`.

```
  f(g(4)):  g(4) = 16,   then f(16) = 2(16) + 3 = 35
  g(f(4)):  f(4) = 11,   then g(11) = 121
```

The order matters: 35 is not 121. Squaring then doubling is different from doubling then squaring.

To find a formula for the composite, substitute one whole rule into the other:

```
  f(g(x)) = f(x^2)     = 2x^2 + 3
  g(f(x)) = g(2x + 3)  = (2x + 3)^2
```

## Inverse functions

The **inverse** `f^-1` undoes `f`: it runs the machine backwards. If `f` doubles then adds 3, the inverse subtracts 3 then halves:

```
  f(x) = 2x + 3        f^-1(x) = (x - 3)/2
  check: f(4) = 11  and  f^-1(11) = (11 - 3)/2 = 4
```

## Why this is the heart of deep learning

A neural network with three layers computes

```
  output = f3( f2( f1(input) ) )
```

Each layer is a function; the network is their composition. When we later ask "how does the output change if I nudge a weight deep inside?", the answer comes from the **chain rule** — the rule for differentiating composite functions. Getting comfortable with `f(g(x))` now makes that step natural.

> Typing answers: where a question asks for a formula, type the expression, e.g. `2x^2 + 3`.
%% PROBLEMS
Q: Given f(x) = 3x - 4, find f(5).
A: num 11
V: 3*5 - 4
H: Replace x with 5 in the rule.
S: f(5) = 3(5) - 4 = 15 - 4 = **11**.

Q: Given g(x) = x^2 + 1, find g(-3).
A: num 10
V: (-3)^2 + 1
H: Square the -3 first. A negative squared is positive.
S: g(-3) = (-3)^2 + 1 = 9 + 1 = **10**.

Q: Given f(x) = 2x + 3, solve f(x) = 15.
A: num 6
V: (15 - 3) / 2
H: Set 2x + 3 equal to 15 and solve for x.
S: 2x + 3 = 15, so 2x = 12, so x = **6**.
S: Check: f(6) = 2(6) + 3 = 15.

Q: Let f(x) = 2x + 3 and g(x) = x^2. Find f(g(3)).
P: Work from the inside. What is g(3)?
A: num 9
P: Now apply f to that result. What is f(g(3))?
A: num 21
V: 2*(3^2) + 3
H: Do g first (the function nearest the input), then apply f to the result.
S: g(3) = 3^2 = 9.
S: f(9) = 2(9) + 3 = **21**.

Q: With the same functions f(x) = 2x + 3 and g(x) = x^2, find g(f(3)).
A: num 81
V: (2*3 + 3)^2
H: This time f acts first.
S: f(3) = 2(3) + 3 = 9.
S: g(9) = 9^2 = **81**.
S: Compare with the previous answer, 21: the order of composition matters.

Q: Let f(x) = 2x + 3 and g(x) = x^2. Find a formula for f(g(x)).
A: alg 2x^2 + 3
H: Replace the x in f's rule with the whole of g(x), which is x^2.
S: f(g(x)) = f(x^2) = 2(x^2) + 3 = **2x^2 + 3**.

Q: The function f(x) = 4x - 1. Find the inverse function. Type the right-hand side of f^-1(x) = ...
A: alg (x + 1)/4
H: f multiplies by 4 then subtracts 1. Undo these in reverse order.
S: Write y = 4x - 1 and solve for x: y + 1 = 4x, so x = (y + 1)/4.
S: So f^-1(x) = **(x + 1)/4**.
S: Check: f(2) = 7 and f^-1(7) = (7 + 1)/4 = 2.
%% LESSON: Quadratic functions
# Quadratic functions

Straight lines have the same gradient everywhere. The simplest function whose steepness **changes** is the quadratic, and its graph — a smooth bowl with a single lowest point — is the shape of the "loss landscape" for the simplest machine-learning models. Finding the bottom of a bowl is what training means.

## The shape: a parabola

A quadratic function has an `x^2` term as its highest power:

```
  f(x) = ax^2 + bx + c        (a is not zero)
```

Start with the simplest, `y = x^2`:

```
   x  | -3  -2  -1   0   1   2   3
  ----+----------------------------
   y  |  9   4   1   0   1   4   9

      y
    9 | .                       .
      |
    4 |     .               .
      |
    1 |         .       .
    0 +-------------.------------ x
       -3  -2  -1   0   1   2   3
```

The curve is called a **parabola**. It is symmetric, and it has a turning point called the **vertex**.

## What a, b and c do

- If `a > 0` the parabola opens upwards like a valley and has a **minimum**. If `a < 0` it opens downwards like a hill and has a **maximum**.
- Larger `|a|` makes it narrower and steeper.
- `c` is the y-intercept, because `f(0) = c`.

## Roots: where the curve crosses the x-axis

The **roots** are the x-values where `f(x) = 0`. A quadratic can have two, one or no roots.

**Solving by factorising.** Find two numbers that multiply to give `c` and add to give `b`.

**Worked example.** Solve `x^2 - 5x + 6 = 0`.

```
  need two numbers that multiply to +6 and add to -5:   -2 and -3
  x^2 - 5x + 6 = (x - 2)(x - 3) = 0
  so x - 2 = 0  or  x - 3 = 0
  x = 2  or  x = 3
```

If two things multiply to give zero, one of them must be zero — that is why each bracket gives a root.

**The quadratic formula** works for every quadratic, even when factorising is awkward:

```
        -b ± sqrt(b^2 - 4ac)
  x =  ----------------------
                2a
```

The quantity under the square root, `b^2 - 4ac`, is the **discriminant**. Positive: two roots. Zero: exactly one root (the curve just touches the axis). Negative: no real roots (the curve never reaches the axis).

## The vertex: the minimum or maximum

By symmetry the vertex sits midway between the roots. In general its x-coordinate is

```
  x = -b / (2a)
```

**Worked example.** Find the minimum of `f(x) = x^2 - 4x + 7`.

```
  a = 1, b = -4:    x = -(-4) / (2 x 1) = 2
  f(2) = 4 - 8 + 7 = 3
  the minimum value is 3, at x = 2

  completed-square form shows it too:
  x^2 - 4x + 7 = (x - 2)^2 + 3      a square is never negative,
                                    so the least value is 0 + 3
```

## Why quadratics matter for ML

To measure how wrong a prediction is, we usually **square** the error: `(prediction - truth)^2`. Squaring makes every error positive and punishes big errors heavily. Plot that squared error against a model's weight and you get a parabola — a valley whose lowest point is the best weight.

```
   error
     |  \                     /
     |   \                   /
     |    \                 /
     |      \_           _/
     |         \___.___/          <- the best weight is at the bottom
     +---------------------------- weight
```

Training a model is rolling downhill to the vertex. In the next chapters you will learn to find that bottom with calculus rather than a formula.

> Try it: in the Graph Explorer, switch to the Quadratic family. Flip the sign of `a`, then solve the mission "roots at x = 1 and x = 3".
%% PROBLEMS
Q: For f(x) = x^2 - 3x + 2, find f(4).
A: num 6
V: 4^2 - 3*4 + 2
H: Substitute x = 4; do the power first.
S: f(4) = 16 - 12 + 2 = **6**.

Q: Does the parabola y = -2x^2 + 3x + 1 have a maximum or a minimum?
O: A minimum, because c is positive
O: A maximum, because a is negative
O: A minimum, because b is positive
O: Neither
A: mc B
H: Look at the sign of the x^2 coefficient.
S: a = -2 is negative, so the parabola opens downwards like a hill and has a **maximum**.

Q: Solve x^2 - 5x + 6 = 0. Give the two roots separated by a comma, smaller first.
A: list 2, 3
H: Find two numbers that multiply to 6 and add to -5.
S: -2 and -3 multiply to +6 and add to -5.
S: x^2 - 5x + 6 = (x - 2)(x - 3) = 0, so x = **2 or 3**.

Q: Solve x^2 + 2x - 15 = 0. Give the two roots separated by a comma, smaller first.
P: Find two numbers that multiply to -15 and add to +2. Type the larger of the two numbers.
A: num 5
P: So the factorised form is (x + 5)(x - 3) = 0. Type the two roots, smaller first.
A: list -5, 3
H: The numbers are +5 and -3. Each bracket set to zero gives a root — watch the signs.
S: +5 and -3 multiply to -15 and add to +2.
S: (x + 5)(x - 3) = 0 gives x + 5 = 0 or x - 3 = 0.
S: Roots: **x = -5 and x = 3**.

Q: Calculate the discriminant b^2 - 4ac of x^2 + 4x + 5. How many real roots does the quadratic have?
P: What is the value of the discriminant?
A: num -4
V: 4^2 - 4*1*5
P: How many real roots are there?
A: num 0
H: A negative discriminant means the square root in the formula is impossible.
S: b^2 - 4ac = 16 - 20 = -4.
S: The discriminant is negative, so there are **no real roots**: the parabola stays above the x-axis.

Q: Find the x-coordinate of the vertex of f(x) = x^2 - 6x + 11.
A: num 3
V: -(-6) / (2*1)
H: Use x = -b / (2a).
S: a = 1 and b = -6, so x = -(-6) / 2 = **3**.

Q: What is the minimum value of f(x) = x^2 - 6x + 11?
A: num 2
V: 3^2 - 6*3 + 11
H: The minimum occurs at the vertex, x = 3. Substitute it in.
S: f(3) = 9 - 18 + 11 = **2**.
S: In completed-square form, f(x) = (x - 3)^2 + 2, which is smallest when the bracket is zero.
%% LESSON: Exponentials and logarithms
# Exponentials and logarithms

Two functions appear in almost every machine-learning formula: the **exponential** and its inverse, the **logarithm**. The exponential turns any number into a positive one and powers the sigmoid and softmax functions that produce probabilities. The logarithm is used to measure how surprised a model is by the truth — the "log loss".

## Exponential growth: repeated multiplication

A linear function adds the same amount each step. An exponential function **multiplies** by the same amount each step.

```
   x    |  0   1   2   3    4    5
  ------+--------------------------
   2x   |  0   2   4   6    8   10      linear: +2 each step
   2^x  |  1   2   4   8   16   32      exponential: x2 each step
```

The general form is `y = a x b^x`, where `a` is the starting value (at `x = 0`) and `b` is the multiplier (the **base**).

```
      y
   32 |                          .
      |
   16 |                     .
    8 |                .
    4 |           .
    1 | .    .                        y = 2^x
      +---------------------------- x
        0    1    2    3    4    5
```

Key facts about `y = b^x` when `b > 1`: it passes through `(0, 1)` because anything to the power 0 is 1; it is always positive; it grows faster and faster. When the base is between 0 and 1 the function **decays** instead: `0.5^x` halves each step.

**Worked example.** A population of 100 bacteria doubles every hour. After `t` hours there are `100 x 2^t`. After 5 hours: `100 x 2^5 = 100 x 32 = 3200`.

## The number e

One base is special: `e = 2.71828...`. The function `e^x` (also written `exp(x)`) has a remarkable property — its gradient at every point equals its own value. This makes calculus with it effortless, so `e` is the base used throughout machine learning.

## Logarithms: asking for the power

A logarithm answers the question "**what power** do I need?"

```
  2^3 = 8        <->      log2(8) = 3
  10^2 = 100     <->      log10(100) = 2
  e^x = y        <->      ln(y) = x
```

`log2(8)` asks "2 to the power of what gives 8?" The answer is 3. The logarithm with base `e` is the **natural logarithm**, written `ln`.

Exponentials and logarithms are inverses — each undoes the other:

```
  ln(e^x) = x          e^(ln x) = x
```

Values worth knowing: `ln(1) = 0` (because `e^0 = 1`), `ln(e) = 1`, and `ln` of a number between 0 and 1 is **negative**. The logarithm of zero or a negative number does not exist.

```
      y
    2 |                          ____....----
    1 |              __..--'''
    0 +---------.-'--------------------------- x
   -1 |      .'  1       e
   -2 |    .'                    y = ln(x)
      |   :
```

It grows without limit, but ever more slowly.

## The laws of logarithms

Because logs are powers, they obey the laws of indices in disguise:

```
  ln(a x b) = ln(a) + ln(b)       logs turn multiplication into addition
  ln(a / b) = ln(a) - ln(b)
  ln(a^n)   = n x ln(a)           logs bring powers down
```

The first law is why ML uses logs: the probability of many independent events is a product of many small numbers, which quickly becomes too tiny for a computer to store. Taking logs turns that product into a manageable sum.

## Solving exponential equations

Take logs of both sides to bring the unknown down from the power.

**Worked example.** Solve `2^x = 20`.

```
  ln(2^x) = ln(20)
  x ln(2) = ln(20)
  x = ln(20) / ln(2) = 4.32  (to 2 d.p.)
```

Sense check: `2^4 = 16` and `2^5 = 32`, so the answer should be between 4 and 5.

## Log loss in one picture

If a model gives probability `p` to the thing that actually happened, its penalty is `-ln(p)`:

```
   p      |  1.0    0.9    0.5    0.1    0.01
  --------+------------------------------------
  -ln(p)  |  0      0.11   0.69   2.30   4.61
```

Confident and right costs almost nothing; confident and wrong is punished severely. You will build a classifier on this idea in Module 4.

> Typing answers: you can type `ln(20)/ln(2)` directly and the course will evaluate it.
%% PROBLEMS
Q: Evaluate 3^4.
A: num 81
V: 3^4
H: 3 x 3 x 3 x 3.
S: 3^4 = 3 x 3 x 3 x 3 = **81**.

Q: A sum of £200 grows by a factor of 1.5 every year. Its value after t years is 200 x 1.5^t. What is it worth after 2 years?
A: num 450
V: 200 * 1.5^2
H: Substitute t = 2. Work out 1.5^2 first.
S: 1.5^2 = 2.25, and 200 x 2.25 = **£450**.

Q: Evaluate log2(32).
A: num 5
V: log2(32)
H: 2 to the power of what gives 32?
S: 2^5 = 32, so log2(32) = **5**.

Q: Evaluate log10(0.001).
A: num -3
V: log(0.001)
H: 0.001 is 1/1000. What power of 10 is that?
S: 0.001 = 10^-3, so log10(0.001) = **-3**.
S: Logs of numbers between 0 and 1 are negative.

Q: Simplify ln(e^7).
A: num 7
V: ln(e^7)
H: ln and e^ are inverse functions.
S: ln undoes e^, so ln(e^7) = **7**.

Q: Solve 2^x = 20, giving x to 2 decimal places.
P: Taking logs gives x ln(2) = ln(20). ln(20) is about 2.996 and ln(2) is about 0.693. What is x to 2 d.p.?
A: num 4.32 ~0.006
V: ln(20) / ln(2)
H: x = ln(20) ÷ ln(2).
S: Take logs: ln(2^x) = ln(20), so x ln(2) = ln(20).
S: x = ln(20) / ln(2) = 2.996 / 0.693 = **4.32**.
S: Check: 2^4 = 16 and 2^5 = 32, so between 4 and 5 is sensible.

Q: A model assigns probability 0.5 to the correct answer. Its log loss is -ln(0.5). Evaluate this to 2 decimal places.
A: num 0.69 ~0.006
V: -ln(0.5)
H: ln(0.5) is negative, so the minus sign makes the loss positive.
S: ln(0.5) = -0.693, so -ln(0.5) = **0.69**.
S: This value, ln 2, is the loss of a model that is just guessing between two options.

Q: Which is larger: the loss when a model gives the truth probability 0.9, or when it gives the truth probability 0.1?
O: Probability 0.9 gives the larger loss
O: Probability 0.1 gives the larger loss
O: They are equal
A: mc B
H: Loss = -ln(p). Compare -ln(0.9) with -ln(0.1).
S: -ln(0.9) = 0.11 but -ln(0.1) = 2.30.
S: Giving low probability to what actually happened is punished heavily: **0.1 gives the larger loss**.
