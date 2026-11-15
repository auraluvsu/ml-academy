%% CHAPTER: Capstone: build, train and evaluate three models
%% LABS: linreg, logreg, mlp
%% LESSON: Capstone briefing: the workflow and the lab
# Capstone briefing: the workflow and the lab

You have reached the point of the whole course. In this module you will build, train and evaluate three working machine-learning models: a **linear regressor**, a **logistic classifier** and a **neural network**. Each is implemented from scratch in Rust inside this program — no machine-learning library, no hidden magic. Every number you see on screen comes from the formulas you have studied.

## The three models

```
  1. Linear regressor     predicts a number    house price from floor area
  2. Logistic classifier  predicts one of two  which cloud does a point
                          classes              belong to?
  3. Multi-layer          learns curved        XOR, circles, moons and
     perceptron           boundaries           3x3 pixel patterns
```

They form a ladder. The regressor is `w . x + b`. The classifier is the same thing with a sigmoid on the end. The network is several of those stacked, with non-linear activations in between. Nothing else is added.

## The workflow you will follow each time

```
   +-----------+     +-----------+     +-----------+     +------------+
   |   DATA    | --> |   MODEL   | --> |   TRAIN   | --> |  EVALUATE  |
   +-----------+     +-----------+     +-----------+     +------------+
    generate and      choose the        gradient          measure on
    split into        architecture      descent on        data the model
    train / test      and settings      the loss          has never seen
                           ^                                    |
                           +------------------------------------+
                                  adjust and try again
```

This loop — try, measure, adjust — is what practitioners spend their days doing. The labs let you go round it in seconds.

## The data is synthetic, and that is deliberate

Each lab generates its own data from a known rule plus random noise. For the housing data:

```
  price = 0.5 + 1.6 x area + noise

  area   is in units of 100 square metres (0.3 to 2.0, i.e. 30 to 200 m^2)
  price  is in units of 100,000 pounds
  noise  is drawn from a normal distribution; you control its spread
```

Because we know the true rule, we can check whether the model has recovered it — a luxury real data never offers. **Worked example:** an 80 square metre house has area 0.8, so its noise-free price is `0.5 + 1.6 x 0.8 = 1.78`, or £178,000.

Two consequences are worth noticing:

- Noise sets a floor on the loss. Even the perfect line cannot predict the random part, so the best achievable MSE is roughly the variance of the noise — not zero.
- The units were chosen so that inputs are of modest size (around 1, not around 100). That is feature scaling, and it is why a learning rate near 0.1 works.

## Train and test

Every lab holds some data back. In the plots, training points are drawn as filled dots and test points as hollow dots or in a second colour. The model's parameters are only ever updated using the training points; the test points exist purely to answer "does this generalise?"

## How the labs work

Every lab has the same layout:

```
   +--------------------------------------+----------------------+
   |                                      |  Controls            |
   |   the model and the data,            |    hyperparameters   |
   |   redrawn live                       |    you can change    |
   |                                      +----------------------+
   +--------------------------------------+  Readout             |
   |   loss / accuracy curves,            |    current numbers   |
   |   one point per epoch                +----------------------+
   |                                      |  Missions            |
   +--------------------------------------+----------------------+
```

- Up/Down selects a control; Left/Right changes it (hold Shift for bigger steps).
- Space starts and pauses training; `s` runs a single epoch; `r` resets the model; `n` generates fresh data.
- `?` shows a guide to the lab; Esc returns here.

## Missions

Each lab sets you missions, saved to your progress file as you complete them. They are designed to make you **cause** each phenomenon from the course rather than just read about it:

```
   fit by hand            feel the loss landscape with your own fingers
   train to the optimum   watch gradient descent find the same answer
   make it diverge        meet a learning rate that is too large
   beat a target          tune hyperparameters with a purpose
   prove a limitation     watch a linear model fail on XOR
```

## How to get the most from it

Before pressing a key, **predict** what will happen. Then look. When you are surprised, you have found something to learn — go back to the relevant lesson.

The next three lessons walk through the actual Rust code of each model, a few lines at a time, so that when you watch a loss curve fall you know exactly which lines are making it happen.

> Start with Lab 1 (press 1 from this lesson). The mission order is deliberate: fit by hand first.
%% PROBLEMS
Q: In the housing data, area is measured in units of 100 square metres and price in units of £100,000, with the true rule price = 0.5 + 1.6 x area. What is the noise-free price, in pounds, of a 150 square metre house?
P: What is the area in the lab's units?
A: num 1.5
V: 150 / 100
P: What is the price in the lab's units?
A: num 2.9
V: 0.5 + 1.6 * 1.5
P: What is that in pounds?
A: num 290000
V: (0.5 + 1.6 * 1.5) * 100000
H: Convert to units of 100 m^2, apply the rule, then multiply by 100,000.
S: Area = 150 / 100 = 1.5.
S: Price = 0.5 + 1.6 x 1.5 = 2.9 units.
S: 2.9 x £100,000 = **£290,000**.

Q: The regressor lab generates 60 houses and holds back one fifth of them as a test set. How many houses are used for training?
A: num 48
V: 60 - 60 / 5
H: Work out the size of the test set first.
S: Test set = 60 / 5 = 12 houses. Training set = 60 - 12 = **48** houses.

Q: The housing data is generated as a true line plus random noise. With the noise set above zero, can any straight line achieve a training MSE of exactly 0?
O: Yes, the true line always gives an MSE of 0
O: No: the noise is random scatter around the line, which no line can predict, so the best MSE is about the variance of the noise
O: Yes, if the learning rate is small enough
A: mc B
H: What part of each price is unpredictable from the area?
S: The noise is unpredictable from the area, so even the best line misses each point by its noise. **The lowest achievable MSE is roughly the noise variance, not zero.**

Q: Why does the lab measure area in units of 100 square metres rather than in square metres?
O: To make the numbers look smaller on screen
O: So that the inputs are of modest size, which keeps the gradients balanced and lets a learning rate around 0.1 work
O: Because Rust cannot handle large numbers
A: mc B
H: Recall the feature-scaling discussion in the gradient descent lesson.
S: Inputs in the hundreds would make the weight's gradient enormous compared with the bias's, forcing a tiny learning rate. **Rescaling the feature keeps training well-behaved.**

Q: Which data is used to update a model's weights during training in the labs?
O: Training points only
O: Test points only
O: Both training and test points
A: mc A
H: What is the test set for?
S: Only the **training points** drive the gradient updates. The test points are held back to measure how well the model generalises.

Q: What do the three capstone models have in common at their core?
O: They are all decision trees
O: They are all built from the weighted sum w . x + b, with the classifier adding a sigmoid and the network stacking several such units with non-linear activations
O: They all use the step function
A: mc B
H: Think of the ladder described in the lesson.
S: Each model is built from **the same weighted sum**: alone for regression, with a sigmoid for classification, and stacked with activations for the network.
%% LESSON: Model 1: the linear regressor in Rust
# Model 1: the linear regressor in Rust

The first capstone model is the linear regression of Module 4, written out in Rust. This lesson reads the real code that runs when you press space in the lab. If you have never seen Rust, do not worry: the code is short and each line maps directly onto a formula you already know.

## The model is two numbers

```rust
pub struct LinearRegression {
    pub w: Vec<f64>,   // one weight per feature
    pub b: f64,        // the bias
}
```

`f64` is a 64-bit decimal number and `Vec<f64>` is a list of them. With one feature (floor area), `w` holds a single weight. That is the entire model.

## Prediction: the dot product

```rust
pub fn predict(&self, x: &[f64]) -> f64 {
    self.w.iter().zip(x).map(|(w, x)| w * x).sum::<f64>() + self.b
}
```

Read it left to right: pair each weight with its feature (`zip`), multiply each pair (`map`), add up the products (`sum`), and add the bias. It is `y_hat = w . x + b` — the dot product from Module 3 — and nothing else.

**Worked example.** With `w = [1.5]`, `b = 0.6` and `x = [1.2]`: `1.5 x 1.2 + 0.6 = 2.4`.

## The loss: mean squared error

```rust
pub fn mse(&self, xs: &[Vec<f64>], ys: &[f64]) -> f64 {
    xs.iter().zip(ys)
        .map(|(x, y)| (self.predict(x) - y).powi(2))
        .sum::<f64>() / xs.len() as f64
}
```

For each data point: predict, subtract the truth, square (`powi(2)`). Sum, then divide by the number of points. Exactly `MSE = (1/n) x sum of (y_hat - y)^2`.

## The gradients

```rust
pub fn gradients(&self, xs: &[Vec<f64>], ys: &[f64]) -> (Vec<f64>, f64) {
    let n = xs.len() as f64;
    let mut gw = vec![0.0; self.w.len()];
    let mut gb = 0.0;
    for (x, y) in xs.iter().zip(ys) {
        let err = self.predict(x) - y;          // y_hat - y
        for (g, xj) in gw.iter_mut().zip(x) {
            *g += 2.0 * err * xj / n;       // dL/dw = (2/n) sum(err * x)
        }
        gb += 2.0 * err / n;                    // dL/db = (2/n) sum(err)
    }
    (gw, gb)
}
```

The loop visits every data point, computes its error, and accumulates the two formulas derived in Lesson 4.2.2 with the chain rule: "error times input" for the weight and "error" for the bias, each scaled by `2/n`.

## One step of gradient descent

```rust
pub fn step(&mut self, xs: &[Vec<f64>], ys: &[f64], lr: f64) {
    let (gw, gb) = self.gradients(xs, ys);
    for (w, g) in self.w.iter_mut().zip(&gw) {
        *w -= lr * g;                            // w <- w - lr * dL/dw
    }
    self.b -= lr * gb;                           // b <- b - lr * dL/db
}
```

Three lines of real work: get the gradients, then move each parameter against its gradient. The lab's training loop is simply this function called once per epoch (or once per mini-batch), followed by a call to `mse` so the loss curve can be drawn.

**Worked example.** One data point `x = 2`, `y = 5`; current `w = 1`, `b = 0`; `lr = 0.1`.

```
   predict:   y_hat = 1 x 2 + 0 = 2          err = 2 - 5 = -3
   gradients: gw = 2 x (-3) x 2 / 1 = -12    gb = 2 x (-3) / 1 = -6
   step:      w = 1 - 0.1 x (-12) = 2.2      b = 0 - 0.1 x (-6) = 0.6
   check:     new y_hat = 2.2 x 2 + 0.6 = 5.0    (the error has vanished)
```

## The exact answer, for comparison

Linear regression is the one model in this course with a formula for the best parameters:

```rust
pub fn closed_form_1d(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    // w = cov(x, y) / var(x),   b = mean(y) - w * mean(x)
}
```

The lab computes this once for each dataset and shows it in the readout as `w*, b*` and "best MSE", and draws it as the grey line. Gradient descent knows nothing about this formula — yet it converges on the same answer. Watching the white line settle onto the grey one is watching two completely different methods agree.

## How well does it fit? R squared

```
  R^2 = 1 - SS_res / SS_tot

  SS_res = sum of squared residuals (y - y_hat)^2
  SS_tot = sum of squared deviations of y from its mean
```

`R^2 = 1` is a perfect fit; `R^2 = 0` is no better than always predicting the average price. With moderate noise the lab's model reaches about 0.9.

## How this code is verified

The program's own test-suite checks this model in four independent ways: the MSE of a tiny example is compared with a hand calculation; the gradients are compared with finite-difference estimates (Module 2); gradient descent is confirmed to reach the closed-form solution to four decimal places; and a learning rate of 1.5 is confirmed to diverge. You can run a short version yourself from the command line with `ml-academy --selftest`.

## Your missions

```
  1. After a reset, fit by hand: move w and b until the MSE is
     within 10% of the best.
  2. Train with gradient descent until the MSE is within 1% of the best.
  3. Raise the learning rate until training blows up.
```

For mission 1, use what you know: `b` is where the line crosses the left edge and `w` is its slope. Try the batch-size control too: "one point (SGD)" makes the loss curve visibly noisy, exactly as the theory predicts.

> Press 1 to open the Linear Regressor lab.
%% PROBLEMS
Q: Trace the predict function. With w = [1.5], b = 0.6 and x = [1.2], what does it return?
A: num 2.4
V: 1.5 * 1.2 + 0.6
H: It computes w . x + b.
S: 1.5 x 1.2 + 0.6 = 1.8 + 0.6 = **2.4**.

Q: Trace the gradients function for a dataset containing one point, x = 2 and y = 5, when the model has w = 1 and b = 0.
P: What is err = predict(x) - y?
A: num -3
V: 1*2 + 0 - 5
P: What is gw = 2 x err x x / n?
A: num -12
V: 2 * (1*2 + 0 - 5) * 2 / 1
P: What is gb = 2 x err / n?
A: num -6
V: 2 * (1*2 + 0 - 5) / 1
H: n = 1 because there is a single data point.
S: err = 2 - 5 = -3.
S: gw = 2 x (-3) x 2 / 1 = **-12**.
S: gb = 2 x (-3) / 1 = **-6**.

Q: Continue the trace: with gw = -12, gb = -6 and lr = 0.1, what are w and b after step()? Type w then b.
A: list 2.2, 0.6
H: Each parameter moves by -lr x gradient.
S: w = 1 - 0.1 x (-12) = 2.2 and b = 0 - 0.1 x (-6) = 0.6: **(2.2, 0.6)**.
S: The new prediction is 2.2 x 2 + 0.6 = 5, exactly the target.

Q: Use the closed-form formula w = cov(x, y) / var(x), b = mean(y) - w x mean(x) on the data (1, 2), (2, 4), (3, 6).
P: The mean of x is 2 and the mean of y is 4. Compute the sum of (x - 2)(y - 4) over the three points.
A: num 4
V: (1-2)*(2-4) + (2-2)*(4-4) + (3-2)*(6-4)
P: Compute the sum of (x - 2)^2.
A: num 2
V: (1-2)^2 + (2-2)^2 + (3-2)^2
P: Divide to find w.
A: num 2
V: 4 / 2
P: Now find b = mean(y) - w x mean(x).
A: num 0
V: 4 - 2 * 2
H: The 1/n factors in the covariance and variance cancel, so you can divide the sums directly.
S: Sum of products = (-1)(-2) + 0 + (1)(2) = 4. Sum of squares = 1 + 0 + 1 = 2.
S: w = 4 / 2 = 2 and b = 4 - 2 x 2 = 0.
S: The best line is y = 2x, which indeed passes through all three points.

Q: A model's sum of squared residuals is 2 and the sum of squared deviations of y from its mean is 10. What is R squared?
A: num 0.8
V: 1 - 2 / 10
H: R^2 = 1 - SS_res / SS_tot.
S: R^2 = 1 - 2 / 10 = **0.8**: the model explains 80% of the variation in y.

Q: In the lab, the white line (gradient descent) ends up on top of the grey line (the closed-form solution). What does this demonstrate?
O: That the lab draws the same line twice
O: That iterative gradient descent converges to the same least-squares answer that the exact formula gives
O: That the learning rate has no effect
A: mc B
H: The two lines are computed by entirely different methods.
S: The grey line comes from a formula; the white one from repeated small steps downhill. **Their agreement shows gradient descent really does find the minimum of the loss.**

Q: With full-batch gradient descent and a small enough learning rate, the program's tests assert that the loss never increases from one epoch to the next. Why should that be true?
O: Because the loss is random
O: Because each step moves a short distance directly downhill on a smooth bowl-shaped surface
O: Because the test data is used for training
A: mc B
H: Picture a ball taking small steps down the inside of a bowl.
S: The MSE surface is a smooth bowl; a sufficiently small step against the gradient always goes downhill, so **the loss can only fall**. If it rises, the step was too big.
%% LESSON: Model 2: the logistic classifier in Rust
# Model 2: the logistic classifier in Rust

The second capstone model separates two clouds of points in the plane. It is the logistic regression of Module 4: the same weighted sum as the regressor, passed through a sigmoid and trained with cross-entropy instead of squared error. Reading its code beside the regressor's shows how little changes.

## The sigmoid, written carefully

```rust
pub fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}
```

Why two branches for one formula? Both compute `1 / (1 + e^(-z))`, but for a large negative `z` such as -800, `e^(-z)` is `e^800`, which is too big for a computer to store — it overflows to infinity. The second branch multiplies top and bottom by `e^z` to get the equivalent form `e^z / (1 + e^z)`, which only ever involves small numbers. This kind of care is called **numerical stability**, and it is a large part of what separates working machine-learning code from a formula on a page.

## The model

```rust
pub struct LogisticRegression {
    pub w: Vec<f64>,
    pub b: f64,
    pub l2: f64,       // L2 regularisation strength (lambda)
}

pub fn predict_proba(&self, x: &[f64]) -> f64 {
    sigmoid(self.score(x))          // score(x) = w . x + b
}

pub fn predict(&self, x: &[f64]) -> usize {
    (self.predict_proba(x) >= 0.5) as usize     // class 1 or class 0
}
```

`predict_proba` is `P(class 1 | x) = sigma(w . x + b)`. `predict` applies the 0.5 threshold.

**Worked example.** With `w = (1.2, 0.8)`, `b = -0.5` and `x = (1, -1)`: the score is `1.2 - 0.8 - 0.5 = -0.1`. That is negative, so the probability is below 0.5 and the prediction is class 0.

## The loss: binary cross-entropy

```rust
let p = self.predict_proba(x).clamp(EPS, 1.0 - EPS);
if *y == 1 { -p.ln() } else { -(1.0 - p).ln() }
```

For each point: minus the log of the probability given to the true class — the formula from Lesson 4.3.2. The `clamp` keeps `p` a hair away from exactly 0 or 1, because `ln(0)` is minus infinity and would wreck the average. The losses are then averaged, and the L2 penalty `(lambda / 2) x sum of w^2` is added.

## The gradients

```rust
for (x, y) in xs.iter().zip(ys) {
    let err = self.predict_proba(x) - *y as f64;  // p - y
    for (g, xj) in gw.iter_mut().zip(x) {
        *g += err * xj / n;                  // dL/dw = mean((p - y) * x)
    }
    gb += err / n;                                // dL/db = mean(p - y)
}
for (g, w) in gw.iter_mut().zip(&self.w) {
    *g += self.l2 * w;                       // weight decay: + lambda * w
}
```

Put this next to the regressor's `gradients` function. The structure is identical: compute an error, multiply by the input, average. The only differences are that the error is now `p - y` (a probability minus a label) and that the factor of 2 has gone. The last loop adds the L2 term `lambda x w` from Lesson 5.4.2. The `step` function is unchanged from the regressor.

**Worked example.** One point `x = (2, -1)` with label `y = 0`, for which the model predicts `p = 0.8` (confidently wrong).

```
   err = 0.8 - 0 = 0.8
   gw  = (0.8 x 2, 0.8 x (-1)) = (1.6, -0.8)
   gb  = 0.8
```

The update will subtract a multiple of `(1.6, -0.8)` from the weights: lowering `w1` and raising `w2`, both of which reduce the score for this point, as they should.

## What you see in the lab

```
  background colour  P(red) everywhere: blue is near 0, red is near 1
  pale band          the decision boundary: P = 0.5, i.e. w . x + b = 0
  filled dots        training data
  hollow dots        test data
```

The readout gives the boundary as an equation. From `w1 x + w2 y + b = 0`, making `y` the subject gives `y = -(w1 / w2) x - b / w2`.

As training proceeds, watch three things:

- The boundary **rotates and slides** into the gap between the clouds.
- The size of the weight vector grows. Bigger weights make the sigmoid steeper, so the coloured regions become more saturated: the model becomes more **confident**.
- With clouds that do not overlap, the loss keeps creeping down for ever, because the model can always become a little more confident. Turning on L2 stops this: the penalty on large weights balances the gain in confidence.

## Things to try

- Lower the **separation** until the clouds overlap. No straight line can be perfect, so accuracy levels off below 100% and the loss stops falling well above zero. That is not a failure of training: it is the best a linear boundary can do.
- Raise the **spread** for the same effect.
- Set **L2** to 0.2 and train. The weights stay small and the probability fades gently across the boundary.

## Your missions

```
  1. Train to at least 95% test accuracy.
  2. After a reset, place the boundary by hand with w1, w2 and b:
     at least 90% train accuracy.
  3. Train 100 epochs with L2 of at least 0.1 and watch the weight
     norm shrink.
```

For mission 2, remember that `w` points **towards the red class**, at right angles to the boundary.

## How this code is verified

The tests confirm that an untrained model has loss exactly `ln 2`; that the gradients match finite differences (with the L2 term on); that training reaches over 95% accuracy on separated clouds; that the model **cannot** solve XOR; and that L2 really does shrink the weights.

> Press 2 to open the Logistic Classifier lab.
%% PROBLEMS
Q: Why does the sigmoid function in the code use two different formulas depending on the sign of z?
O: Because the sigmoid is a different function for negative inputs
O: To avoid computing e to a huge positive power, which would overflow
O: To make the function run faster
A: mc B
H: What is e^(-z) when z = -800?
S: For large negative z, e^(-z) is astronomically large and overflows. The alternative form e^z / (1 + e^z) is mathematically identical but **only involves small numbers**.

Q: A classifier has w = (1.2, 0.8) and b = -0.5. For the point x = (1, -1), find the score and the predicted class.
P: What is the score z = w . x + b?
A: num -0.1
V: 1.2*1 + 0.8*(-1) - 0.5
P: What class does predict() return? Type 0 or 1.
A: num 0
H: A negative score means a probability below 0.5.
S: z = 1.2 - 0.8 - 0.5 = -0.1.
S: sigma(-0.1) is just below 0.5, so the prediction is class **0**.

Q: Trace the gradient code for a single training point x = (2, -1) with label y = 0, where the model predicts p = 0.8. Type the two weight gradients (n = 1, no L2).
A: list 1.6, -0.8
H: err = p - y, and each weight gradient is err times that weight's input.
S: err = 0.8 - 0 = 0.8.
S: gw = (0.8 x 2, 0.8 x (-1)) = **(1.6, -0.8)**.

Q: A weight has data gradient 0.1 and current value w = 0.4. With L2 strength 0.5, what is the gradient after the weight-decay line `*g += self.l2 * w` has run?
A: num 0.3
V: 0.1 + 0.5 * 0.4
H: Add lambda x w to the data gradient.
S: 0.1 + 0.5 x 0.4 = 0.1 + 0.2 = **0.3**.

Q: The lab reports weights w1 = 1, w2 = 1 and b = 0. What is the gradient (slope) of the decision boundary, drawn as y against x?
A: num -1
V: -1 / 1
H: The boundary is w1 x + w2 y + b = 0. Make y the subject.
S: x + y = 0 gives y = -x, a line with gradient **-1**.
S: The weight vector (1, 1) is perpendicular to it, pointing towards the red class.

Q: On a test set of 75 points the classifier gets 72 right. What is its test accuracy as a percentage?
A: num 96
V: 72 / 75 * 100
H: Accuracy = correct ÷ total.
S: 72 / 75 = 0.96 = **96%**.

Q: Why does the loss code clamp the probability p to stay slightly away from 0 and 1?
O: To make the model less accurate
O: Because ln(0) is minus infinity, which would make the loss infinite
O: Because probabilities above 1 are common
A: mc B
H: What happens to -ln(p) as p approaches 0?
S: If the model ever gave the true class a probability of exactly 0, the loss would be -ln(0) = infinity. **Clamping keeps the loss finite** and the training stable.

Q: The two clouds are made to overlap heavily and the model is trained for a long time. Test accuracy settles at 78%. What is the best explanation?
O: The learning rate is too high
O: Training has not run for long enough
O: The classes genuinely overlap, so no straight boundary can do much better
A: mc C
H: Could you draw a straight line that separates two overlapping clouds perfectly?
S: When the classes overlap, some points lie on the "wrong" side of any straight line. **The accuracy ceiling is a property of the data and the linear model**, not a training failure.
%% LESSON: Model 3: the multi-layer perceptron in Rust
# Model 3: the multi-layer perceptron in Rust

The final model is a neural network: fully connected layers, a choice of activation, a sigmoid or softmax output, backpropagation, three optimizers, L2 weight decay and dropout — everything from Module 5, in a few hundred lines of Rust. This lesson walks through its core.

## A layer is a matrix and a vector

```rust
pub struct Layer {
    pub inputs: usize,
    pub outputs: usize,
    pub w: Vec<f64>,      // weights, row by row: w[o * inputs + i]
    pub b: Vec<f64>,      // one bias per neuron
    pub act: Activation,  // Sigmoid, Tanh, Relu or Linear
}
```

The weight matrix `W` is stored as one flat list, row after row. The weight connecting input `i` to neuron `o` lives at position `o * inputs + i`. A network is a list of layers plus a note of which kind of output it has.

**Worked example.** In a layer with 3 inputs, the weight from input 1 to neuron 2 (counting from zero) is at index `2 x 3 + 1 = 7`.

## Initialisation

Weights start as small random numbers — they must not all be equal, or every neuron in a layer would compute the same thing and receive the same gradient for ever. The code uses the **Xavier** rule: draw each weight uniformly between `-r` and `r`, with

```
   r = sqrt( 6 / (inputs + outputs) )
```

so that signals neither blow up nor die out as they pass through the layers. Biases start at zero. Because the start is random, two runs can behave differently: in the lab, `r` gives you a fresh set of weights.

## The forward pass

```rust
for (l, layer) in self.layers.iter().enumerate() {
    let prev = &a[l];
    let zl: Vec<f64> = (0..layer.outputs)
        .map(|o| {
            let row = &layer.w[o * layer.inputs..(o + 1) * layer.inputs];
            let dot: f64 = row.iter().zip(prev).map(|(w, x)| w * x).sum();
            dot + layer.b[o]
        })
        .collect();                                      // z = W a + b
    let al: Vec<f64> =
        zl.iter().map(|v| layer.act.apply(*v)).collect();    // a = act(z)
    z.push(zl);
    a.push(al);
}
```

For each layer: take each row of weights, dot it with the previous layer's output, add the bias; then apply the activation. Both `z` and `a` are stored in lists — the cache that backpropagation will need. The final layer's raw scores go through a sigmoid (two classes) or a softmax (many classes) to become probabilities.

## The backward pass

```rust
// Output error: for sigmoid+BCE and softmax+CE,
// delta = prediction - target.
let mut delta: Vec<f64> =
    trace.out.iter().zip(&target).map(|(p, t)| p - t).collect();

for l in (0..self.layers.len()).rev() {                // last layer first
    let layer = &self.layers[l];
    let input = &trace.a[l];
    for o in 0..layer.outputs {
        grads.b[l][o] += scale * delta[o];             // dL/db = delta
        for (g, x) in row_of(&mut grads.w[l], o).zip(input) {
            *g += scale * delta[o] * x;          // dL/dW = delta * input
        }
    }
    if l > 0 {
        // push the error back through the weights, then through the
        // previous layer's activation slope
        next[i] = sum over o of ( layer.w[o * inputs + i] * delta[o] )
                  * prev.act.derivative(z, a);
        delta = next;
    }
}
```

(The inner loops are abbreviated here for reading.) This is the four-step algorithm of Lesson 5.3.2:

1. Start with `delta = p - y` at the output — the simplification that cross-entropy gives.
2. Walk the layers in reverse (`.rev()`).
3. At each layer, the weight gradient is `delta x input` and the bias gradient is `delta`.
4. To reach the previous layer, send `delta` back through the weights — each hidden neuron collects the deltas of the neurons it feeds, weighted by the connecting weights — and multiply by the activation's slope.

## Training

One epoch shuffles the data, cuts it into mini-batches, and for each batch computes the averaged gradients, adds the L2 term `lambda x w`, and hands them to the optimizer:

```rust
layer.opt_w.step(
    cfg.optimizer, &mut layer.w, &grads.w[l], cfg.lr, cfg.beta,
);
```

`step` is SGD, Momentum or Adam — the same three update rules as Lesson 5.4.1, and the very same code that drives the Optimizer Race lab. When dropout is on, each hidden activation is zeroed with probability `p` and the survivors are scaled by `1 / (1 - p)` during training only.

## The datasets

```
  XOR (4 points)     the classic: needs a hidden layer
  XOR clouds         the same pattern with noise, and a test set
  Circles            a disc inside a ring: needs a closed, curved boundary
  Moons              two interlocking crescents
  Line patterns 3x3  nine pixel inputs, four classes, softmax output
```

For the two-dimensional datasets the background shows the network's probability at every position, so you can watch the decision boundary **bend** as training proceeds — something no linear model can do. For the pixel patterns, the lab shows test images with the predicted class and its softmax confidence.

## What to look for

- **XOR with the default settings** (2-4-1, tanh, Adam): the loss sits on a plateau near `ln 2 = 0.693`, then drops as the hidden neurons find useful features. The live readout shows all four outputs moving to the right side of 0.5.
- **Activation = linear**: the loss never gets below about 0.693 on XOR. The network has collapsed into a single linear layer, exactly as Lesson 5.2.2 predicted.
- **One hidden unit**: one neuron gives one bend, which is not enough for XOR.
- **SGD versus Adam** at the same learning rate: Adam typically gets off the plateau far sooner.
- **Too high a learning rate**: the loss curve becomes jagged or the network diverges.

## Your missions

```
  1. Solve XOR: 100% accuracy with loss below 0.05.
  2. XOR with activation = linear for 300+ epochs: it cannot learn.
  3. Circles: at least 95% test accuracy.
  4. Line patterns: at least 95% test accuracy.
```

## How this code is verified

The tests compare every backpropagated gradient with a finite-difference estimate, for tanh, sigmoid and ReLU hidden layers and for both output types; confirm that XOR is solved with each of the three optimizers; confirm that a linear network cannot solve it; and check that circles and line patterns reach 95% test accuracy.

## Where you stand

You started with fractions. You can now read, line by line, a program that learns from data by itself — and you know why each line is there. Everything beyond this point (convolutional networks for images, transformers for language) is built from these same parts: weighted sums, non-linearities, a loss, the chain rule and gradient descent.

> Press 3 to open the Neural Network lab.
%% PROBLEMS
Q: How many parameters does the 9-8-4 network used for the line patterns have (9 pixel inputs, 8 hidden neurons, 4 output classes)?
P: How many in the hidden layer?
A: num 80
V: 9*8 + 8
P: How many in the output layer?
A: num 36
V: 8*4 + 4
P: What is the total?
A: num 116
V: (9*8 + 8) + (8*4 + 4)
H: Each layer has inputs x outputs weights plus one bias per output.
S: Hidden: 9x8 + 8 = 80. Output: 8x4 + 4 = 36.
S: Total = **116** parameters.

Q: How many parameters does a 2-4-4-1 network have (two hidden layers of 4)?
A: num 37
V: (2*4 + 4) + (4*4 + 4) + (4*1 + 1)
H: Three layers: 2 to 4, 4 to 4, and 4 to 1.
S: 12 + 20 + 5 = **37**. (Set "hidden layers" to 2 in the lab and the readout shows the same number.)

Q: Weights are stored flat, with the weight from input i to neuron o at index o x inputs + i. In a layer with 4 inputs, what is the index of the weight from input 3 to neuron 2 (counting from zero)?
A: num 11
V: 2*4 + 3
H: Substitute o = 2, inputs = 4 and i = 3.
S: Neuron 2's row starts at index 2 x 4 = 8, and input 3 is three places along it.
S: Index = 2 x 4 + 3 = **11**.

Q: A softmax network outputs p = (0.1, 0.2, 0.6, 0.1) for an image whose true class is the third (one-hot target (0, 0, 1, 0)). What is the output error delta = p - target? Type the four entries.
A: list 0.1, 0.2, -0.4, 0.1
H: Subtract the target from the probabilities, entry by entry.
S: (0.1 - 0, 0.2 - 0, 0.6 - 1, 0.1 - 0) = **(0.1, 0.2, -0.4, 0.1)**.
S: This vector is where backpropagation begins.

Q: Using the Xavier rule r = sqrt(6 / (inputs + outputs)), what is r for the first layer of a 2-4-1 network?
A: num 1
V: sqrt(6 / (2 + 4))
H: The first layer has 2 inputs and 4 outputs.
S: r = sqrt(6 / 6) = **1**: the weights start uniformly between -1 and 1.

Q: With a dropout rate of 0.2, by what factor are the surviving activations multiplied during training?
A: num 1.25
V: 1 / (1 - 0.2)
H: The factor is 1 / (1 - p).
S: 1 / (1 - 0.2) = 1 / 0.8 = **1.25**.

Q: A training set of 210 examples is processed in mini-batches of 32. How many weight updates happen in one epoch? (The last batch is smaller.)
A: num 7
H: 6 full batches use 192 examples. What about the rest?
S: 210 / 32 = 6.56, so there are 6 full batches (192 examples) and one final batch of 18: **7** updates.

Q: In the lab, XOR is trained with the activation set to "linear" and the loss stays near 0.693. Why?
O: The learning rate is too small
O: Without a non-linear activation the network is equivalent to a single linear layer, which cannot separate XOR, so it can do no better than guessing
O: The network has too many parameters
A: mc B
H: 0.693 is ln 2 — the loss of a model that outputs 0.5 for everything.
S: A stack of linear layers is one linear layer, and no straight boundary separates XOR. **The best it can do is predict 0.5 everywhere, giving a loss of ln 2.**
