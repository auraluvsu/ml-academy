%% CHAPTER: More classic models
%% LABS: tree, knn
%% LESSON: Gaussian naive Bayes
# Gaussian naive Bayes

Lesson 2.5.2 built a naive Bayes spam filter from word counts. When the features are measurements (heights, temperatures, pixel brightnesses) we need a likelihood for a number rather than for a word. **Gaussian naive Bayes** uses a normal distribution for each feature in each class. It trains in one pass over the data, needs very little of it, and is a strong baseline.

## The model

For each class, and for each feature separately, estimate a mean and a variance from the training examples of that class. Then, for a new example:

```
  score(class) = P(class) x N(x1; mean, var) x N(x2; mean, var) x ...

  N(x; m, v) = exp( -(x - m)^2 / (2v) ) / sqrt(2 pi v)       the normal density

  P(class | x) = score(class) / sum of all the scores
```

The **naive** assumption is that, once the class is known, the features are independent, so the likelihoods simply multiply.

## Worked example: fitting

Petal lengths for two flower species:

```
  species A:  2, 4, 6        mean 4     variance ((2-4)^2 + 0 + (6-4)^2) / 3 = 8/3
  species B:  9, 11, 13      mean 11    variance 8/3
```

## Worked example: predicting

Two classes, equally likely, with one feature: class A is `N(0, 1)` and class B is `N(2, 1)`. A new example has `x = 0.8`.

```
  ln score(A) = ln 0.5 - 0.8^2 / 2 - ln sqrt(2 pi) = ln 0.5 - 0.32 - ...
  ln score(B) = ln 0.5 - 1.2^2 / 2 - ln sqrt(2 pi) = ln 0.5 - 0.72 - ...

  difference = 0.4      P(A | x) = 1 / (1 + e^(-0.4)) = 0.599

        A                     B
     .-'''-.               .-'''-.
   .'       '.    |      .'       '.
  -------------------------------------- x
         0       0.8 1          2
                     ^ boundary at the midpoint
```

With equal priors and equal variances the boundary is halfway between the means. Unequal priors shift it towards the rarer class, and unequal variances curve it.

## Strengths and weaknesses

- Fast, and needs few examples: only a mean and a variance per feature per class.
- Gives probabilities, though they are often over-confident, because correlated features are counted as if they were independent evidence.
- Works in log space in practice, like every naive Bayes, to avoid underflow.

> Typing answers: fractions such as `8/3` are fine.
%% PROBLEMS
Q: A class's training examples have feature values 2, 4 and 6.
P: What is the class mean for this feature?
A: num 4
V: (2 + 4 + 6) / 3
P: What is its variance? (Divide by n.)
A: num 8/3 ~0.001
V: ((2-4)^2 + (4-4)^2 + (6-4)^2) / 3
H: Average the values, then average the squared distances from that mean.
S: Mean = 12 / 3 = **4**.
S: Variance = (4 + 0 + 4) / 3 = **8/3**.

Q: What is the value of the normal density N(x; 0, 1) at x = 0, to 3 d.p.?
A: num 0.399 ~0.001
V: 1 / sqrt(2*pi)
H: N(x; m, v) = exp(-(x - m)^2 / (2v)) / sqrt(2 pi v).
S: At the mean the exponential is 1, so the density is 1 / sqrt(2 pi) = **0.399**.

Q: Two equally likely classes have one feature each: class A is N(0, 1) and class B is N(2, 1). Find P(A | x = 0.8) to 3 d.p.
A: num 0.599 ~0.001
V: 1 / (1 + exp(-0.4))
H: The priors and the constants cancel; compare -x^2/2 with -(x - 2)^2/2.
H: -0.32 - (-0.72) = 0.4, and P(A | x) = 1 / (1 + e^(-0.4)).
S: The log-scores differ by 0.4 in A's favour.
S: P(A | x) = 1 / (1 + e^(-0.4)) = **0.599**.

Q: Two equally likely classes have one feature with equal variances and means 0 and 2. At what value of the feature is the decision boundary?
A: num 1
H: With equal priors and equal variances, the boundary is where the two densities are equal.
S: Halfway between the means: **1**.

Q: A Gaussian naive Bayes model has 3 classes and 4 features. How many means and variances does it estimate in total?
A: num 24
V: 3 * 4 * 2
H: One mean and one variance per feature per class.
S: 3 classes x 4 features x 2 = **24** (plus the class priors).

Q: What does the "naive" in naive Bayes refer to?
O: It ignores the prior
O: It assumes the features are independent once the class is known
O: It assumes every feature is normally distributed
O: It only works with two classes
A: mc B
S: The likelihoods of the features are multiplied as if they were **independent given the class** (B). The normal distribution is the "Gaussian" part.

%% LESSON: Linear support vector machines
# Linear support vector machines

Logistic regression finds **a** line that separates two classes. Often many lines separate the training data perfectly, and some are much better bets for new data than others. A **support vector machine** (SVM) picks the line that stays as far as possible from both classes: the one with the widest **margin**.

## The margin

Use labels `y = +1` and `y = -1`. The classifier computes a score `s = w · x + b` and predicts the sign. It aims for a score of at least 1 on the right side for every training example:

```
  y (w · x + b) >= 1

        o   o                       the boundary:  w · x + b = 0
     o    o   :   |   :             the margin edges: w · x + b = +1 and -1
       o    o :   |   :   x
              :   |   :  x   x
           o  :   |   : x  x
              :   |   :    x   x
              <--margin-->
              width 2 / |w|
```

The points on the edges of the margin are the **support vectors**: only they decide where the boundary goes. The margin's width is `2 / |w|`, so a wider margin means a smaller `|w|`.

## The hinge loss

Points comfortably on the right side cost nothing; the rest pay in proportion to how far they fall short:

```
  hinge loss = max(0, 1 - y s)

  y = +1, s = 1.5   ->  max(0, 1 - 1.5) = 0       beyond the margin: no cost
  y = +1, s = 0.4   ->  max(0, 1 - 0.4) = 0.6     right side, inside the margin
  y = -1, s = 0.2   ->  max(0, 1 + 0.2) = 1.2     wrong side
```

Training minimises the average hinge loss plus a penalty on `|w|^2`:

```
  L(w, b) = (lambda / 2) |w|^2 + average hinge loss
```

A larger `lambda` buys a wider margin at the price of letting more points inside it. (Many libraries use `C`, which works the other way round: a large `C` means little regularisation.)

## Worked example

`w = (3, 4)`, `b = -2`. The margin's width is `2 / |w| = 2 / 5 = 0.4`. For `x = (1, 0)`: `s = 3 - 2 = 1`, so it sits exactly on the margin edge, a support vector, with hinge loss 0.

## Compared with logistic regression

Both draw a straight boundary. Logistic regression's loss never quite reaches zero, so every point pulls a little and it gives probabilities; the SVM ignores points beyond the margin and gives only a side. Curved boundaries come from adding features (lesson 4.5.5) or from the "kernel trick", which computes with such features implicitly.

> Typing answers: decimals such as `0.6` are fine.
%% PROBLEMS
Q: A positive example (y = +1) has score s = 0.4. What is its hinge loss?
A: num 0.6
V: max(0, 1 - 0.4)
H: Hinge loss = max(0, 1 - y s).
S: max(0, 1 - 0.4) = **0.6**: it is on the right side but inside the margin.

Q: A negative example (y = -1) has score s = 0.2. What is its hinge loss?
A: num 1.2
V: max(0, 1 - (-1)*0.2)
H: With y = -1, the loss is max(0, 1 + s).
S: max(0, 1 + 0.2) = **1.2**: it is on the wrong side of the boundary.

Q: An SVM has weights w = (3, 4). How wide is its margin?
A: num 0.4
V: 2 / sqrt(3^2 + 4^2)
H: The margin's width is 2 / |w|.
S: |w| = sqrt(9 + 16) = 5, so the margin is 2/5 = **0.4**.

Q: An SVM has w = (2, -1) and b = 0.5. What is the score of x = (1, 2)?
A: num 0.5
V: 2*1 + (-1)*2 + 0.5
H: s = w · x + b.
S: s = 2(1) - 1(2) + 0.5 = **0.5**, so it is classified positive, but inside the margin.

Q: Which training points are support vectors?
O: Every training point
O: The points on the edge of the margin or inside it
O: The points furthest from the boundary
O: Only the points that are misclassified
A: mc B
S: The points **on or inside the margin** (B) are the only ones with a non-zero hinge loss, so only they push on the boundary. Moving any other point (without crossing the margin) changes nothing.

Q: What happens as the regularisation strength lambda is increased?
O: The margin narrows and fewer points are allowed inside it
O: The margin widens and more points may fall inside it
O: The boundary becomes curved
O: Nothing: lambda only affects the training speed
A: mc B
S: A larger lambda penalises |w| more, and the margin 2/|w| **widens**, at the cost of more points inside it (B).

%% LESSON: Random forests
# Random forests

A single deep decision tree (lesson 4.4.1) has low bias but high variance: change a few training examples and it grows a different tree. A **random forest** grows many trees on randomly altered versions of the data and lets them vote. Their mistakes partly cancel, so the forest keeps the trees' flexibility with far less variance.

## Bagging: bootstrap samples

Each tree trains on a **bootstrap sample**: `n` rows drawn from the `n` training rows **with replacement**. Some rows appear twice or more, and some not at all:

```
  training rows:     1  2  3  4  5  6  7  8
  bootstrap 1:       2  2  5  7  1  8  8  3      (4 and 6 left out)
  bootstrap 2:       6  1  1  4  4  7  2  5      (3 and 8 left out)
```

A given row is missed by all `n` draws with probability `(1 - 1/n)^n`, which approaches `1/e = 0.368` for large `n`. So each tree sees about 63% of the distinct rows. Averaging models trained on bootstrap samples is called **bagging** (bootstrap aggregating).

## Random features at each split

Bagging alone gives trees that look alike, because they all split on the same strong feature first. A random forest also lets each split consider only a random subset of the features, typically `sqrt(d)` of the `d` features. This **decorrelates** the trees, and averaging works best on models whose errors are independent.

## Voting

```
       tree 1    tree 2    tree 3   ...   tree 25
         A         B         A               A
          \        |         |              /
           +------ vote: 14 A, 11 B ------+
                         -> A   (with 14/25 = 0.56 of the vote)
```

The vote fraction is a rough measure of confidence. For regression, the forest averages the trees' predictions.

## Why averaging helps

If `n` models each have variance `v` and their errors are **independent**, their average has variance `v / n`. Real trees are correlated, so the gain is smaller, which is why the random feature subsets matter.

## In practice

- Little tuning needed: more trees never hurts accuracy, only time.
- No scaling needed, and mixed feature types are fine.
- Each tree's left-out rows give a free validation estimate (the **out-of-bag** error).

> Typing answers: decimals such as `0.56` are fine.
%% PROBLEMS
Q: A bootstrap sample of 10 rows is drawn from 10 rows. What is the probability that a particular row is never drawn? (Give 3 d.p.)
A: num 0.349 ~0.001
V: (1 - 1/10)^10
H: Each draw misses that row with probability 9/10, and the 10 draws are independent.
S: (9/10)^10 = **0.349**.

Q: For a very large training set, what fraction of the rows does a bootstrap sample leave out, on average? (Give 3 d.p.)
A: num 0.368 ~0.001
V: 1 / e
H: (1 - 1/n)^n approaches 1/e as n grows.
S: 1/e = **0.368**: each tree misses about 37% of the rows.

Q: A dataset has 16 features. How many features does a random forest typically consider at each split?
A: num 4
V: sqrt(16)
H: The usual choice is the square root of the number of features.
S: sqrt(16) = **4** features, a different random 4 at every split.

Q: In a forest of 25 trees, 14 vote for class A and 11 for class B. What fraction of the vote does the winning class get?
A: num 0.56
V: 14 / 25
S: Class A wins with 14/25 = **0.56** of the vote.

Q: Each of 20 models has prediction variance 0.2, and their errors are independent. What is the variance of their average?
A: num 0.01
V: 0.2 / 20
H: Averaging n independent models divides the variance by n.
S: 0.2 / 20 = **0.01**. Real trees are correlated, so a forest gains less than this.

Q: Why does a random forest choose each split from a random subset of the features?
O: To make each tree faster to train, at some cost in accuracy
O: To make the trees less alike, so that their errors cancel when they vote
O: Because decision trees cannot use all the features at once
O: To reduce the bias of each tree
A: mc B
S: Without it, every tree would split on the same strong features and make the same mistakes. Random subsets **decorrelate the trees** (B), so averaging cancels more of their errors.

%% LESSON: Gradient boosting
# Gradient boosting

A random forest builds many independent trees and averages them. **Gradient boosting** builds trees one after another, each one trained to fix the mistakes of all the trees before it. Small trees added this way make some of the most accurate models for table-shaped data.

## The idea: fit the residuals

Start with a constant prediction. Then repeatedly:

1. Compute what the current model gets wrong: the **residuals** `y - F(x)`.
2. Fit a small tree to predict those residuals.
3. Add a fraction of that tree to the model: `F <- F + learning rate x tree`.

```
  F0 = mean of y
  F1 = F0 + 0.1 x tree1           tree1 fitted to y - F0
  F2 = F1 + 0.1 x tree2           tree2 fitted to y - F1
  ...

  prediction
    |          ____                        the steps get finer as
    |     ____|    |___      ___           trees are added, and the
    |____|             |____|              model follows the data
    +-------------------------------- x
```

### Worked example

Targets 3, 5 and 10, learning rate 0.1:

```
  F0 = (3 + 5 + 10) / 3 = 6
  residuals:   3 - 6 = -3     5 - 6 = -1     10 - 6 = 4

  if tree1 predicts the residuals exactly:
  F1 for the first example = 6 + 0.1 x (-3) = 5.7
```

Each round moves every prediction a tenth of the way towards its target. Many small steps generalise better than a few big ones.

## Why "gradient"?

For squared error, the residual `y - F` is exactly the **negative gradient** of the loss with respect to the prediction `F`. So each tree takes a step of gradient descent, in the space of functions rather than of weights. Any loss with a gradient works the same way. For classification with log-loss, `F` is the log-odds, the model starts at the log-odds of the class balance, and the trees fit `y - p`:

```
  30 positives out of 100:   F0 = ln(0.3 / 0.7) = -0.847
  an example with y = 1 and p = 0.8:   residual = 1 - 0.8 = 0.2
```

## The settings

- **Learning rate**: smaller steps need more trees but usually generalise better.
- **Number of trees**: too many overfits, unlike a random forest. Choose it by watching the validation error.
- **Tree depth**: shallow trees (1 to 6 levels) are typical; each only needs to capture a little.

## Boosting versus a forest

```
  random forest                      gradient boosting
  deep trees, built independently    shallow trees, built in sequence
  reduces variance by averaging      reduces bias by correcting
  hard to overfit by adding trees    overfits if run too long
```

> Typing answers: give residuals as a list in order, such as `-3, -1, 4`.
%% PROBLEMS
Q: Gradient boosting for regression starts from a constant. If the targets are 3, 5 and 10, what is it?
A: num 6
V: (3 + 5 + 10) / 3
H: For squared error, the best constant is the mean.
S: (3 + 5 + 10) / 3 = **6**.

Q: The current prediction is 6 for every example and the targets are 3, 5 and 10. What are the residuals the first tree is fitted to?
A: list -3, -1, 4
H: Residual = target - prediction.
S: 3 - 6, 5 - 6, 10 - 6 = **-3, -1, 4**.

Q: An example's current prediction is 6 and the next tree predicts its residual as -3. With a learning rate of 0.1, what is the new prediction?
A: num 5.7
V: 6 + 0.1 * (-3)
H: F <- F + learning rate x tree.
S: 6 + 0.1 x (-3) = **5.7**: a tenth of the way towards the target 3.

Q: A boosted classifier is trained on 100 examples, 30 of them positive. Its starting value is the log-odds of the positive class. What is it, to 3 d.p.?
A: num -0.847 ~0.001
V: ln(0.3 / 0.7)
H: log-odds = ln(p / (1 - p)) with p = 0.3.
S: ln(0.3 / 0.7) = **-0.847**.

Q: For log-loss, the trees are fitted to y - p. What is this residual for an example with y = 1 whose current predicted probability is 0.8?
A: num 0.2
V: 1 - 0.8
S: 1 - 0.8 = **0.2**: the next tree nudges this example's log-odds up.

Q: How does gradient boosting differ from a random forest?
O: Boosting builds its trees in sequence, each correcting the errors of the trees before it
O: Boosting uses deeper trees and averages them
O: Boosting cannot overfit, however many trees it adds
O: Boosting only works for regression
A: mc A
S: A forest averages independent trees to cut variance; boosting builds shallow trees **in sequence**, each fitted to the remaining errors (A). Unlike a forest, it can overfit if run for too long.

Q: You halve the learning rate of a gradient-boosted model. What usually needs to change?
O: Nothing
O: It needs about twice as many trees to fit as well
O: It needs half as many trees
O: The trees must be deeper
A: mc B
S: Each tree now moves the predictions half as far, so it takes about **twice as many trees** (B), often with a slightly better result.
