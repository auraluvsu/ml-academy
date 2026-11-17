%% CHAPTER: Linear regression from scratch
%% LABS: linreg, descent
%% LESSON: The linear model and the mean squared error
# The linear model and the mean squared error

Linear regression is the "hello world" of machine learning: fit a straight line through data so that you can predict a number. It is simple enough to do by hand, yet it contains every ingredient of deep learning — a model with parameters, a loss function, and gradient-based optimisation. Master it here and neural networks become a matter of scale, not of new ideas.

## The model

With one input feature, the model is the straight line from Module 1, in machine-learning notation:

```
  y_hat = w x + b

  x      the input feature           (e.g. floor area)
  y_hat  the prediction, "y hat"     (e.g. predicted price)
  w      the weight   (the gradient of the line)
  b      the bias     (the y-intercept)
```

The hat distinguishes the model's **prediction** `y_hat` from the **true** label `y`. With several features the model becomes `y_hat = w . x + b`, a dot product — the same idea in more dimensions.

`w` and `b` are the parameters. Different values give different lines, and the question is: **which line is best?**

## Residuals: how wrong is each prediction?

For each data point, the **residual** (or error) is the gap between prediction and truth:

```
  error = y_hat - y

    y
    |                         . (3, 7)
    |                         |  error
    |               ..--''''''   <- the line's prediction
    |     ..--''''''
    |--'''     |  error
    |          . (2, 4)
    +------------------------------ x
```

A good line makes these gaps small. But we need a single number that sums up all of them at once — a **loss function**.

## Building the mean squared error

Simply adding up the errors does not work: a prediction 5 too high and another 5 too low would cancel to zero, suggesting a perfect model. So we **square** each error first (just as we did for variance), then take the **mean**:

```
              1
  MSE  =  --------  x  sum of ( y_hat - y )^2
              n
```

**Worked example.** The data is `(1, 3)`, `(2, 5)`, `(3, 7)`. Try the line `y_hat = 2x` (that is, `w = 2`, `b = 0`).

```
    x     y     y_hat = 2x     error = y_hat - y     error^2
    1     3         2                -1                 1
    2     5         4                -1                 1
    3     7         6                -1                 1
                                                      -----
                                              total     3

  MSE = 3 / 3 = 1
```

Now try `y_hat = x + 1` (`w = 1`, `b = 1`): the predictions are 2, 3, 4; the errors are -1, -2, -3; the squares are 1, 4, 9; so `MSE = 14 / 3 = 4.67`. This line is worse. And `y_hat = 2x + 1` predicts 3, 5, 7 exactly: `MSE = 0`, a perfect fit.

The MSE turns "how good is this line?" into a number we can compare — and minimise.

## Why squaring is a good choice

- Every term is positive, so errors cannot cancel.
- **Large errors are punished heavily.** An error of 10 contributes 100; ten errors of 1 contribute only 10 between them. The model works hardest to avoid big mistakes.
- The result is smooth and bowl-shaped, which makes calculus easy — as the next lesson shows.

The flip side of the second point: MSE is **sensitive to outliers**. One wildly wrong data point can drag the whole line towards itself.

## Units and the RMSE

If prices are in thousands of pounds, the MSE is in "thousands of pounds squared", which is hard to interpret. Taking the square root gives the **root mean squared error**:

```
  RMSE = sqrt(MSE)
```

An RMSE of 12 means the predictions are typically off by about £12,000 — back in the original units.

## The loss landscape

Here is the key shift in viewpoint. The data is fixed. So the MSE depends only on the parameters — it is a **function of w and b**. Each choice of `(w, b)` gives one line and one MSE value.

Plot MSE against `w` (holding `b` fixed) for the example data and you get a parabola:

```
   MSE
     |  \                           /
     |   \                         /
     |    \                       /
     |     '.                   .'
     |       '.               .'
     |         ' . _     _ . '
     |               ' '
     +----------------+---------------- w
                    best w
```

With both parameters free, the surface is a smooth bowl in three dimensions. **Training means finding the bottom of this bowl** — the `(w, b)` with the smallest loss. The line that achieves it is called the **least-squares** line or line of best fit.

## Judging a fit: R-squared

A useful companion statistic is `R^2`, the fraction of the variation in `y` that the model explains: `R^2 = 1` means a perfect fit, and `R^2 = 0` means the model is no better than always predicting the mean of `y`. The capstone lab reports it alongside the MSE.

> Try it: open the Linear Regressor lab (press 1). Before training anything, select `w` and `b` and adjust them by hand, watching the MSE. You are walking around the loss landscape yourself.
%% PROBLEMS
Q: A model is y_hat = 2x + 1. What does it predict for x = 4, and what is the error (y_hat - y) if the true value is y = 10?
P: What is the prediction y_hat?
A: num 9
V: 2*4 + 1
P: What is the error y_hat - y?
A: num -1
V: (2*4 + 1) - 10
H: Substitute x = 4, then subtract the true value from the prediction.
S: y_hat = 2(4) + 1 = 9.
S: error = 9 - 10 = **-1**: the prediction is 1 too low.

Q: A model's predictions are 3, 5 and 8. The true values are 2, 5 and 10. Calculate the mean squared error, to 2 decimal places.
P: The errors (y_hat - y) are 1, 0 and -2. What is the sum of their squares?
A: num 5
V: 1^2 + 0^2 + (-2)^2
P: Divide by the number of points. What is the MSE to 2 d.p.?
A: num 1.67 ~0.006
V: (1^2 + 0^2 + (-2)^2) / 3
H: MSE = sum of squared errors ÷ n.
S: Squared errors: 1, 0, 4. Sum = 5.
S: MSE = 5 / 3 = **1.67**.

Q: The data is (1, 2) and (2, 7). Calculate the MSE of the model y_hat = 3x.
A: num 1
V: ((3*1 - 2)^2 + (3*2 - 7)^2) / 2
H: Predictions are 3 and 6. Find each error, square, and average.
S: Predictions: 3 and 6. Errors: 3 - 2 = 1 and 6 - 7 = -1.
S: Squared errors: 1 and 1. MSE = (1 + 1) / 2 = **1**.

Q: Why are the errors squared before being averaged?
O: To make the calculation faster
O: So that positive and negative errors cannot cancel, and large errors count for more
O: Because the errors are always negative
A: mc B
H: What would happen to errors of +5 and -5 if you just added them?
S: Unsquared, +5 and -5 sum to zero and hide the mistakes. Squaring makes every error positive **and** penalises big errors disproportionately.

Q: Model A makes errors of 1, 1, 1 and 1 on four points. Model B makes errors of 0, 0, 0 and 3. Which model has the lower MSE?
P: What is model A's MSE?
A: num 1
V: (1 + 1 + 1 + 1) / 4
P: What is model B's MSE?
A: num 2.25
V: (0 + 0 + 0 + 3^2) / 4
P: Which model has the lower MSE? Type A or B.
A: text A
H: Square each error before averaging.
S: Model A: (1 + 1 + 1 + 1) / 4 = 1.
S: Model B: (0 + 0 + 0 + 9) / 4 = 2.25.
S: **A** wins, even though B is perfect on three points: a single large error is punished heavily by squaring.

Q: A house-price model has an MSE of 144 (in thousands of pounds, squared). What is its RMSE, in thousands of pounds?
A: num 12
V: sqrt(144)
H: RMSE is the square root of the MSE.
S: RMSE = sqrt(144) = **12**. The predictions are typically off by about £12,000.

Q: When we say the MSE is a "loss landscape", what are the axes we move along when searching for the lowest point?
O: The input features x
O: The true labels y
O: The model's parameters w and b
A: mc C
H: During training, which numbers are we free to change?
S: The data (x and y) is fixed. Only **the parameters w and b** can change, and each choice of them gives a different loss.

Q: A model predicts {p} and {q} for two examples whose targets are {u} and {v}. What is the mean squared error?
G: u = int(1, 9); v = int(1, 9); s = nz(-3, 3); t = int(-3, 3); p = u + s; q = v + t
A: num {= (s^2 + t^2)/2}
V: (({p} - {u})^2 + ({q} - {v})^2) / 2
H: Square each error (prediction − target), then take the mean.
S: The errors are {p} − {u} = {s} and {q} − {v} = {t}.
S: MSE = ({s}² + {t}²) / 2 = {= s^2 + t^2} / 2 = **{= (s^2 + t^2)/2}**
%% LESSON: Gradient descent, step by step
# Gradient descent, step by step

We have a bowl-shaped loss surface and we want its lowest point. In Module 2 you learned the method: compute the gradient and step downhill. Now we apply it to a real model with two parameters, by hand, and watch a machine learn.

## The plan

```
  1. start with any w and b       (say, both zero)
  2. measure the slope of the loss with respect to w and to b
  3. move each parameter a small step in the downhill direction
  4. repeat
```

## Finding the gradients

The loss is

```
  L = (1/n) x sum of ( w x + b - y )^2
```

We need two partial derivatives: how does `L` change when `w` changes, and when `b` changes? Take one term, `(wx + b - y)^2`, and use the **chain rule** from Module 2 — differentiate the outside (the square), then multiply by the derivative of the inside:

```
  with respect to w:   2(wx + b - y) x x    (the inside's derivative is x)
  with respect to b:   2(wx + b - y) x 1    (the inside's derivative is 1)
```

Averaging over all the data points, and writing `error = y_hat - y`:

```
  dL/dw = (2/n) x sum of ( error x x )
  dL/db = (2/n) x sum of ( error )
```

Read them in words. The gradient for `b` is twice the **average error**: if predictions are too high on average, lower the line. The gradient for `w` weights each error by its input `x`: points far from zero have more leverage over the tilt of the line.

## The update rule

```
  w  <-  w - lr x dL/dw
  b  <-  b - lr x dL/db
```

`lr` is the **learning rate**. The minus signs make every step go **against** the gradient — downhill. Both parameters are updated together, using gradients computed from the same current values.

## One full step by hand

**Worked example.** Data: `(1, 3)`, `(2, 5)`, `(3, 7)`. Start at `w = 0`, `b = 0`, with `lr = 0.1`.

```
  FORWARD: predictions and errors
     x     y     y_hat = 0x + 0     error = y_hat - y     error x x
     1     3          0                  -3                 -3
     2     5          0                  -5                -10
     3     7          0                  -7                -21
                                        -----             -----
                                totals   -15                -34

  current loss:  MSE = (9 + 25 + 49) / 3 = 27.67

  GRADIENTS
     dL/dw = (2/3) x (-34) = -22.67
     dL/db = (2/3) x (-15) = -10

  UPDATE
     w = 0 - 0.1 x (-22.67) = 2.267
     b = 0 - 0.1 x (-10)    = 1.0

  new loss:  MSE = 0.33
```

Both gradients were negative, meaning "increasing this parameter reduces the loss" — so both parameters went up. In a single step the loss fell from 27.67 to 0.33, and the line moved from flat along the x-axis to something close to the true pattern `y = 2x + 1`.

Repeat, and each step refines the fit:

```
  step      w        b        MSE
    0     0.000    0.000    27.667
    1     2.267    1.000     0.332
    2     2.018    0.893     0.005
    3     2.044    0.908     0.001
   ...
  many    2.000    1.000     0.000
```

The first step overshot slightly (w went past 2), so the second step came back: the gradient changed sign. The steps naturally get smaller as the bottom approaches, because the gradients shrink towards zero there.

## Epochs and batches

One pass through the whole training set is called an **epoch**. There are three ways to use the data within an epoch:

```
  batch gradient descent     use ALL points for each update
                             -> smooth, accurate steps; slow on huge data

  stochastic (SGD)           use ONE random point for each update
                             -> fast, noisy steps; many updates per epoch

  mini-batch                 use a small random group (e.g. 16 or 32)
                             -> the standard compromise
```

With 1,000 examples and a batch size of 100, one epoch contains `1000 / 100 = 10` updates. The noise of small batches is not purely a nuisance — it can jolt the parameters out of poor local minima.

## Choosing the learning rate

```
  too small        the loss creeps down; training takes forever
  about right      the loss falls quickly and levels off
  too large        the loss bounces around or explodes to infinity
```

If the loss ever goes **up** from one step to the next under full-batch descent, the learning rate is too high. Finding a good value by trial is a normal part of the job.

## Feature scaling

If a feature has large values — floor area in the hundreds — its gradient is enormous compared with the bias's, and no single learning rate suits both. The loss surface becomes a long, narrow ravine. The fix is to rescale features to a similar modest range (for example by standardising to z-scores) before training. The capstone lab measures area in units of 100 square metres for exactly this reason.

## Is there a shortcut?

For linear regression, yes: because the loss is an exact bowl, calculus can solve for the bottom directly. For one feature:

```
  w = covariance(x, y) / variance(x)          b = mean(y) - w x mean(x)
```

So why bother with gradient descent? Because the shortcut exists **only** for linear models. Gradient descent works for anything with a gradient — logistic regression, neural networks with billions of weights. Learning it on a problem where we can check the answer is the ideal preparation.

> Try it: in the Linear Regressor lab, press r then space and watch gradient descent find the line. The readout shows both gradients shrinking towards zero, and the exact least-squares answer to compare against. Then find a learning rate that diverges.
%% PROBLEMS
Q: A weight is currently w = 1. Its gradient is dL/dw = 4 and the learning rate is 0.1. What is w after one update?
A: num 0.6
V: 1 - 0.1 * 4
H: w_new = w - lr x gradient.
S: w = 1 - 0.1 x 4 = **0.6**. The gradient was positive, so the weight decreased.

Q: Consider the simple model y_hat = w x (no bias) on the data (1, 2) and (2, 4). Start with w = 0 and take one gradient-descent step with lr = 0.1.
P: Both predictions are 0. The errors (y_hat - y) are -2 and -4. Compute the sum of (error x x).
A: num -10
V: (-2)*1 + (-4)*2
P: The gradient is (2/n) times that sum, with n = 2. What is dL/dw?
A: num -10
V: (2/2) * ((-2)*1 + (-4)*2)
P: Update: w = 0 - 0.1 x gradient. What is the new w?
A: num 1
V: 0 - 0.1 * (-10)
H: error x x gives -2 and -8.
S: Errors: -2 and -4. Multiply by x: -2 and -8. Sum = -10.
S: dL/dw = (2/2) x (-10) = -10.
S: w = 0 - 0.1 x (-10) = **1**.
S: The true relationship is y = 2x, so the weight has moved halfway there in one step.

Q: Continue the previous problem (y_hat = w x on (1, 2) and (2, 4), lr = 0.1). Starting now from w = 1, take a second step.
P: The predictions are 1 and 2, so the errors are -1 and -2. What is dL/dw?
A: num -5
V: (2/2) * ((1*1 - 2)*1 + (1*2 - 4)*2)
P: What is the new w?
A: num 1.5
V: 1 - 0.1 * (-5)
H: Sum of (error x x) = -1 + -4 = -5, and 2/n = 1.
S: Sum of (error x x) = (-1)(1) + (-2)(2) = -5, so dL/dw = -5.
S: w = 1 - 0.1 x (-5) = **1.5**.
S: The step was smaller this time (0.5 rather than 1): the gradient shrinks as w approaches the best value, 2.

Q: A model's errors (y_hat - y) on three data points are 2, -1 and 2. What is the gradient of the MSE with respect to the bias b?
A: num 2
V: (2/3) * (2 + (-1) + 2)
H: dL/db = (2/n) x sum of the errors.
S: Sum of errors = 2 - 1 + 2 = 3.
S: dL/db = (2/3) x 3 = **2**.
S: It is positive — predictions are too high on average — so gradient descent will lower b.

Q: During training, both gradients dL/dw and dL/db become (almost exactly) zero. What does this mean?
O: The learning rate is too large
O: The parameters have reached the bottom of the loss bowl and will stop changing
O: The model has diverged
A: mc B
H: What is the slope at the very bottom of a valley?
S: A zero gradient means the surface is flat: **the parameters are at the minimum**, so the updates (lr x gradient) become zero.

Q: A training set has 2,000 examples and the mini-batch size is 50. How many parameter updates happen in one epoch?
A: num 40
V: 2000 / 50
H: One epoch is one pass through all the data; each batch gives one update.
S: 2,000 / 50 = **40** updates per epoch.

Q: With full-batch gradient descent, the loss goes 4.1, 6.8, 15.2, 61.0 over successive steps. What should you do?
O: Increase the learning rate
O: Decrease the learning rate
O: Train for more epochs with the same settings
A: mc B
H: Is the loss going downhill?
S: The loss is growing every step: each update overshoots the valley and lands higher up the other side. **Decrease the learning rate.**
