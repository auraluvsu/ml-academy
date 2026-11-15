%% CHAPTER: Logistic regression and classification
%% LABS: logreg
%% LESSON: The sigmoid function: from scores to probabilities
# The sigmoid function: from scores to probabilities

Linear regression predicts a number. But many of the most useful questions have yes-or-no answers: is this email spam? Is this tumour malignant? Will this customer leave? This is **binary classification**, and the standard first tool for it is **logistic regression** — which, despite the name, is a classifier.

## Why not just use a straight line?

Label the two classes 0 and 1 and try fitting a line `y_hat = wx + b`. Two things go wrong:

```
   y
   1 |              x  x  x  x              the line shoots above 1
     |           /                          and below 0: what would
     |        /                             a "probability" of 1.7
     |     /                                or -0.4 mean?
   0 | o o o o
     +--/------------------------- x
```

The output should be a **probability** — a number between 0 and 1 — and a straight line cannot be confined to that range. We need a function that takes any number, however large or small, and squashes it into the interval from 0 to 1.

## The sigmoid function

```
                    1
  sigma(z) =  -------------
               1 + e^(-z)
```

Its graph is a smooth S-shaped curve:

```
   sigma(z)
     1.0 |                          ___.....------
         |                    _.-''
         |                  .'
     0.5 |- - - - - - - - .'- - - - - - - - - -
         |              .'
         |          _.-'
     0.0 |------''''
         +----+----+----+----+----+----+----+----  z
             -6   -4   -2    0    2    4    6
```

Check the three key behaviours from the formula:

- **z = 0:** `e^0 = 1`, so `sigma(0) = 1 / (1 + 1) = 0.5`. Completely undecided.
- **z large and positive:** `e^(-z)` is nearly 0, so `sigma(z)` is nearly `1 / 1 = 1`.
- **z large and negative:** `e^(-z)` is enormous, so `sigma(z)` is nearly 0.

Some values to get a feel for it:

```
    z      |  -4      -2      -1      0      1      2      4
  ---------+---------------------------------------------------
  sigma(z) | 0.018   0.119   0.269   0.5   0.731  0.881  0.982
```

Notice the **symmetry**: `sigma(-z) = 1 - sigma(z)`. For instance `sigma(-2) = 0.119 = 1 - 0.881`.

## The logistic regression model

Logistic regression is linear regression with a sigmoid on the end — a composite function, in the language of Module 2:

```
  features x --> [ z = w . x + b ] --> [ p = sigma(z) ] --> probability

                     a linear score           squashed to 0..1
```

- The **score** `z` (also called the **logit**) can be any number. Positive means "leaning towards class 1"; negative means "leaning towards class 0"; the size says how strongly.
- The output `p` is read as the **probability that the example belongs to class 1**: `p = P(y = 1 | x)`. The probability of class 0 is `1 - p`.

**Worked example.** A spam model uses two features — the number of exclamation marks `x1` and the number of links `x2` — with weights `w = (0.8, 0.5)` and bias `b = -3`. An email has 2 exclamation marks and 4 links.

```
  z = 0.8 x 2 + 0.5 x 4 - 3 = 1.6 + 2.0 - 3 = 0.6
  p = sigma(0.6) = 1 / (1 + e^(-0.6)) = 1 / (1 + 0.549) = 0.646
```

The model says: 64.6% likely to be spam.

## From probability to decision

To make a yes/no decision, compare the probability with a **threshold**, usually 0.5:

```
  if p >= 0.5   predict class 1
  if p <  0.5   predict class 0
```

Because `sigma(0) = 0.5`, this is the same as checking the sign of the score: predict class 1 exactly when `z >= 0`. The threshold can be moved. A cancer-screening model might flag anything above 0.1, accepting more false alarms in order to miss fewer real cases.

## What the score means: log-odds

The **odds** of an event are `p / (1 - p)`: a probability of 0.8 means odds of `0.8 / 0.2 = 4` — "four to one on". Rearranging the sigmoid formula shows that the score is the logarithm of the odds:

```
  z = ln( p / (1 - p) )
```

So each weight has a clear meaning: increasing a feature by 1 adds its weight to the log-odds. Logistic regression is a linear model **of the log-odds**.

## The sigmoid's derivative

One more fact, needed for training. The sigmoid has a remarkably tidy derivative:

```
  sigma'(z) = sigma(z) x ( 1 - sigma(z) )
```

At `z = 0` the slope is `0.5 x 0.5 = 0.25`, its steepest. Far from zero the curve is almost flat, so the slope is nearly zero. Keep that flatness in mind — it causes trouble for deep networks in Module 5.

> Try it: in the Graph Explorer, choose the Sigmoid family. `w` controls how sharply the curve switches from 0 to 1, and `b` slides the switching point left and right.
%% PROBLEMS
Q: What is sigma(0)?
A: num 0.5
V: sigmoid(0)
H: Substitute z = 0 into 1 / (1 + e^(-z)). What is e^0?
S: e^0 = 1, so sigma(0) = 1 / (1 + 1) = **0.5**.

Q: A logistic regression model has weights w = (2, -1) and bias b = -1. For the input x = (1.5, 1), find the predicted probability of class 1.
P: First compute the score z = w . x + b.
A: num 1
V: 2*1.5 + (-1)*1 - 1
P: Now apply the sigmoid. sigma(1) = 1 / (1 + e^(-1)). Give the probability to 2 decimal places.
A: num 0.73 ~0.006
V: sigmoid(2*1.5 + (-1)*1 - 1)
H: e^(-1) is about 0.368.
S: z = 2(1.5) + (-1)(1) - 1 = 3 - 1 - 1 = 1.
S: p = 1 / (1 + 0.368) = **0.73**.

Q: Given that sigma(2) = 0.88 (to 2 d.p.), what is sigma(-2)?
A: num 0.12 ~0.006
V: sigmoid(-2)
H: Use the symmetry sigma(-z) = 1 - sigma(z).
S: sigma(-2) = 1 - sigma(2) = 1 - 0.88 = **0.12**.

Q: What are the smallest and largest values the sigmoid function can approach?
O: -1 and 1
O: 0 and 1
O: 0 and infinity
O: -infinity and infinity
A: mc B
H: Look at the graph: where does the S-curve flatten out?
S: The sigmoid is squeezed between **0 and 1**, which is exactly what makes its output usable as a probability.

Q: A model outputs p = 0.3 for an email, where p is the probability of spam. Using a threshold of 0.5, what class is predicted? Type 1 for spam or 0 for not spam.
A: num 0
H: Is 0.3 at least 0.5?
S: 0.3 is below the 0.5 threshold, so the prediction is class **0** (not spam).

Q: A model gives a probability of 0.8. What are the log-odds, ln(p / (1 - p))? Give your answer to 2 decimal places.
P: First find the odds p / (1 - p).
A: num 4
V: 0.8 / (1 - 0.8)
P: Now take the natural logarithm, to 2 d.p.
A: num 1.39 ~0.006
V: ln(0.8 / 0.2)
H: ln(4) is about 1.386.
S: Odds = 0.8 / 0.2 = 4.
S: Log-odds = ln(4) = **1.39**. This is the score z that the linear part of the model must have produced.

Q: A logistic regression model produces a score of z = -3 for an example. Which statement is correct?
O: The model predicts class 1 with high confidence
O: The model predicts class 0 with fairly high confidence
O: The model is undecided
A: mc B
H: A negative score gives a probability below 0.5. How far below?
S: sigma(-3) is about 0.047, so the model gives class 1 only a 5% chance: it **predicts class 0 fairly confidently**.
%% LESSON: Cross-entropy loss and decision boundaries
# Cross-entropy loss and decision boundaries

A logistic model outputs probabilities. To train it we need a loss function that rewards good probabilities and punishes bad ones. The mean squared error is the wrong tool here; the right one is **binary cross-entropy**, also called **log loss**. Then we will look at the shape of the boundary the model draws between its two classes.

## What should the loss reward?

Suppose the true label is 1 (it really is spam). Compare three predictions:

```
  p = 0.99     confident and right       -> tiny loss
  p = 0.60     hesitant but right        -> moderate loss
  p = 0.01     confident and WRONG       -> huge loss
```

A function with exactly this behaviour was met in Module 2: `-ln(p)`. It is 0 when `p = 1` and grows without limit as `p` approaches 0.

```
   loss = -ln(p)
     |
   4 | .
     | .
   3 |  .
   2 |   .
     |     .
   1 |        ' .
     |             ' ' . . _ _
   0 +---------------------------''--  p (probability given to the truth)
     0        0.25       0.5      1
```

## Binary cross-entropy

The loss for one example depends on which class is the true one:

```
  if y = 1:    loss = -ln(p)            want p close to 1
  if y = 0:    loss = -ln(1 - p)        want p close to 0
```

In both cases the rule is the same: **take minus the log of the probability the model gave to the correct answer**. The two cases can be written as one formula:

```
  loss = -[ y ln(p) + (1 - y) ln(1 - p) ]
```

When `y = 1` the second term vanishes; when `y = 0` the first does. The loss for a whole dataset is the mean of the individual losses.

**Worked example.** Three emails with true labels 1, 0 and 1 receive predictions 0.9, 0.2 and 0.4.

```
    y     p     probability given to the truth      -ln(that)
    1    0.9              0.9                         0.105
    0    0.2          1 - 0.2 = 0.8                   0.223
    1    0.4              0.4                         0.916
                                                     -------
                                          total       1.244

  mean loss = 1.244 / 3 = 0.415
```

The third example dominates: the model gave only 40% to the correct answer.

A useful reference point: a model that knows nothing outputs `p = 0.5` for everything and scores `-ln(0.5) = 0.693`. Any trained model should beat that.

## Why not squared error?

For classification, squared error has two flaws. Its worst possible penalty is only 1, even for a confidently wrong answer, so it does not push hard enough. And combined with the flat tails of the sigmoid, its gradient nearly vanishes exactly when the model is most wrong, so learning stalls. Cross-entropy cancels the sigmoid's flatness perfectly — as the gradient shows.

## The gradient: beautifully simple

Apply the chain rule through the loss, the sigmoid and the linear score, and almost everything cancels. The result:

```
  dL/dz = p - y                     (prediction minus truth)

  dL/dw = (p - y) x x               for each weight, times its input
  dL/db = (p - y)
```

This is the **same form** as linear regression: error times input. Averaged over the data, the update rule is the familiar one:

```
  w  <-  w - lr x mean of (p - y) x
  b  <-  b - lr x mean of (p - y)
```

**Worked example.** One training example has `x = 2`, `y = 1`. The current weight is `w = 0.5`, with `b = 0`, and `lr = 1`.

```
  z = 0.5 x 2 = 1        p = sigma(1) = 0.731
  dL/dw = (0.731 - 1) x 2 = -0.538
  w = 0.5 - 1 x (-0.538) = 1.038
```

The prediction was too low, the gradient was negative, and the weight increased — making `p` larger next time.

## The decision boundary

The model predicts class 1 when `p >= 0.5`, which is when `z >= 0`. So the frontier between the two classes is the set of points where the score is exactly zero:

```
  w . x + b = 0
```

With two features this is `w1 x1 + w2 x2 + b = 0` — the equation of a **straight line**.

```
     x2
      |  o    o          /   x    x
      |    o     o      /      x      x
      |  o    o        /    x     x
      |     o    o    /   x     x
      |   o     o    /       x
      +-------------/---------------- x1
                   /
         z < 0    /    z > 0
        class 0  /    class 1
```

**Worked example.** With `w = (1, 1)` and `b = -3`, the boundary is `x1 + x2 - 3 = 0`, or `x2 = 3 - x1`. The point `(2, 2)` gives `z = 2 + 2 - 3 = 1 > 0`: class 1. The point `(1, 1)` gives `z = -1 < 0`: class 0.

Three facts about the boundary:

- The weight vector `w` is **perpendicular** to it and points towards the class-1 side (the orthogonality idea from Module 3).
- The bias `b` slides the boundary without rotating it.
- The **size** of the weights sets how quickly the probability changes as you cross it: large weights mean a sharp, confident switch; small weights mean a gradual fade.

## The fundamental limitation

The boundary of logistic regression is **always straight** (a line in 2-D, a flat plane in higher dimensions). Data that needs a curved or broken boundary cannot be separated. The simplest example is XOR:

```
     x2
    1 |  x        o          no single straight line puts both
      |                      x's on one side and both o's
    0 |  o        x          on the other
      +-------------- x1
         0        1
```

Overcoming this limitation is precisely what neural networks are for.

> Try it: in the Logistic Classifier lab, the background colour shows the probability and the pale band is the decision boundary. Complete the mission of placing the boundary by hand before letting gradient descent do it.
%% PROBLEMS
Q: The true label is y = 1 and the model predicts p = 0.9. What is the cross-entropy loss, to 2 decimal places?
A: num 0.11 ~0.006
V: -ln(0.9)
H: When y = 1 the loss is -ln(p).
S: loss = -ln(0.9) = **0.11** (0.105 to 3 d.p.). Confident and correct: a small loss.

Q: The true label is y = 0 and the model predicts p = 0.9. What is the cross-entropy loss, to 2 decimal places?
A: num 2.30 ~0.006
V: -ln(1 - 0.9)
H: When y = 0 the loss is -ln(1 - p). The model gave the truth a probability of only 0.1.
S: loss = -ln(1 - 0.9) = -ln(0.1) = **2.30**.
S: Confident and wrong: more than twenty times the loss of the previous question.

Q: Two examples: (y = 1, p = 0.8) and (y = 0, p = 0.4). Find the mean cross-entropy loss, to 2 decimal places.
P: For the first example the truth was given probability 0.8, and -ln(0.8) = 0.223. For the second, what probability did the model give to the truth?
A: num 0.6
V: 1 - 0.4
P: -ln(0.6) = 0.511. What is the mean of the two losses, to 2 d.p.?
A: num 0.37 ~0.006
V: (-ln(0.8) - ln(0.6)) / 2
H: Mean = (0.223 + 0.511) / 2.
S: First loss: -ln(0.8) = 0.223. Second: the truth (class 0) got 1 - 0.4 = 0.6, so -ln(0.6) = 0.511.
S: Mean = (0.223 + 0.511) / 2 = **0.37**.

Q: An untrained logistic model has all weights and the bias equal to zero, so it outputs p = 0.5 for every example. What is its cross-entropy loss, to 2 decimal places?
A: num 0.69 ~0.006
V: -ln(0.5)
H: Whatever the true label, the probability given to the truth is 0.5.
S: Every example contributes -ln(0.5) = **0.69**, so that is the mean as well. This value, ln 2, is the baseline any useful model must beat.

Q: For one training example, x = 2 and y = 1, and the model currently predicts p = 0.7. Take one gradient-descent step on the weight w = 1 with learning rate 0.5.
P: The gradient with respect to the score is dL/dz = p - y. What is it?
A: num -0.3
V: 0.7 - 1
P: The gradient with respect to the weight is (p - y) times x. What is it?
A: num -0.6
V: (0.7 - 1) * 2
P: Update: w = 1 - 0.5 x gradient. What is the new weight?
A: num 1.3
V: 1 - 0.5 * (0.7 - 1) * 2
H: Subtracting a negative gradient increases the weight.
S: dL/dz = 0.7 - 1 = -0.3.
S: dL/dw = -0.3 x 2 = -0.6.
S: w = 1 - 0.5 x (-0.6) = **1.3**. The weight rises, pushing p closer to the true label 1.

Q: A classifier has w = (2, 1) and b = -4. Which class does it predict for the point (1, 1), and for the point (2, 3)?
P: Compute the score z for (1, 1).
A: num -1
V: 2*1 + 1*1 - 4
P: Compute the score z for (2, 3).
A: num 3
V: 2*2 + 1*3 - 4
P: Type the two predicted classes separated by a comma: first for (1, 1), then for (2, 3).
A: list 0, 1
H: A negative score means class 0; a positive score means class 1.
S: For (1, 1): z = 2 + 1 - 4 = -1, negative, so class 0.
S: For (2, 3): z = 4 + 3 - 4 = 3, positive, so class 1.
S: Answer: **0, 1**. The two points lie on opposite sides of the boundary 2 x1 + x2 = 4.

Q: The decision boundary of a classifier is 2 x1 + x2 - 4 = 0. Rearranged as x2 = m x1 + c, what is the gradient m of the boundary line?
A: num -2
H: Make x2 the subject.
S: x2 = -2 x1 + 4, so the gradient is **-2** (and the line crosses the x2-axis at 4).

Q: Why can logistic regression not learn the XOR pattern?
O: Because XOR has too few data points
O: Because its decision boundary is always a straight line, and no straight line separates XOR
O: Because the sigmoid cannot output exactly 0 or 1
A: mc B
H: Sketch the four XOR points and try to draw one line between the classes.
S: The boundary w . x + b = 0 is **always straight**, but the two XOR classes sit on opposite diagonals of a square — no single straight line can split them.
