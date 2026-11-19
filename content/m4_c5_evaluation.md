%% CHAPTER: Evaluating models
%% LABS: logreg, knn
%% LESSON: Cross-validation and honest evaluation
# Cross-validation and honest evaluation

Lesson 4.1.2 split data into training, validation and test sets. With a small dataset that split is wasteful and noisy: a validation set of 50 examples can make a good model look bad by luck. This lesson shows how to use every example for both training and validation, and how evaluation quietly goes wrong.

## k-fold cross-validation

Split the data into `k` equal **folds**. Train `k` times, each time holding out a different fold for validation and training on the other `k - 1`. Average the `k` validation scores.

```
  5-fold cross-validation (each row is one training run)

  run 1:  [VAL ] [train] [train] [train] [train]
  run 2:  [train] [VAL ] [train] [train] [train]
  run 3:  [train] [train] [VAL ] [train] [train]
  run 4:  [train] [train] [train] [VAL ] [train]
  run 5:  [train] [train] [train] [train] [VAL ]

  every example is used for validation exactly once
```

### Worked example

1,000 examples, 5 folds: each run trains on 800 and validates on 200. The five validation accuracies are 0.82, 0.85, 0.80, 0.87 and 0.86:

```
  mean = (0.82 + 0.85 + 0.80 + 0.87 + 0.86) / 5 = 0.84
  spread: from 0.80 to 0.87, so differences under a few points mean little
```

The spread of the fold scores is as useful as their mean: it tells you how much the score depends on which examples happened to be held out.

## Choosing settings with cross-validation

To choose a hyperparameter (say `k` for k-nearest neighbours), run the whole cross-validation once per candidate value and keep the best mean score. Trying 3 values with 10 folds trains 30 models. Then retrain on all the training data with the chosen value.

## Stratified folds

If only 10% of examples are positive, an unlucky fold might hold almost none. **Stratified** folds keep the class proportions the same in every fold: with 500 examples, 50 positive, and 5 folds, each fold gets 10 positives and 90 negatives.

## Data leakage

**Data leakage** is any way information from the validation or test data reaches training. It makes scores look better than the model really is. Common causes:

- Fitting a scaler (lesson 4.5.5) or filling in missing values using **all** the data before splitting. Fit them on the training part only.
- The same person, photo or document appearing in both training and test data.
- A feature that is only known after the event you are predicting.

## The test set is used once

Every time you look at a score and change something, that data influences the model. Use cross-validation on the training data for all your choices, and touch the test set **once**, at the very end, to report the final score.

> Typing answers: decimals such as `0.84` are fine.
%% PROBLEMS
Q: A dataset of 1,000 examples is used for 5-fold cross-validation.
P: How many examples are in each validation fold?
A: num 200
V: 1000 / 5
P: How many examples is each model trained on?
A: num 800
V: 1000 - 200
H: The data is split into 5 equal folds, and each run holds one of them out.
S: Each fold has 1000 / 5 = **200** examples, and each run trains on the other 4 folds: **800**.

Q: Five-fold cross-validation gives validation accuracies 0.82, 0.85, 0.80, 0.87 and 0.86. What is the cross-validated accuracy?
A: num 0.84
V: (0.82 + 0.85 + 0.80 + 0.87 + 0.86) / 5
H: Average the fold scores.
S: (0.82 + 0.85 + 0.80 + 0.87 + 0.86) / 5 = 4.2 / 5 = **0.84**.

Q: You compare 3 values of a hyperparameter using 10-fold cross-validation. How many models are trained?
A: num 30
V: 3 * 10
H: The whole cross-validation runs once for each candidate value.
S: 3 values x 10 folds = **30** models (plus one final model on all the training data).

Q: 500 examples, 50 of them positive, are split into 5 stratified folds. How many positives are in each fold?
A: num 10
V: 50 / 5
H: Stratified folds keep the same proportion of each class in every fold.
S: 50 / 5 = **10** positives (and 90 negatives) per fold.

Q: Which of these causes data leakage?
O: Using 10 folds instead of 5
O: Standardising the features using the mean and standard deviation of the whole dataset before splitting it
O: Shuffling the data before splitting it
O: Reporting the test score once at the end
A: mc B
S: Statistics from the whole dataset include the validation and test rows, so information from them reaches training (B). Fit the scaler on the training data only and apply it to the rest.

Q: When should the test set be used?
O: After every change to the model, to check progress
O: To choose hyperparameters
O: Once, at the end, to report the final score
O: Never; cross-validation replaces it
A: mc C
S: Any data you use to make choices is no longer an unbiased judge. Make every choice with cross-validation on the training data and use the test set **once, at the end** (C).

%% LESSON: The confusion matrix, precision, recall and F1
# The confusion matrix, precision, recall and F1

Accuracy, the fraction of predictions that are right, hides what kind of mistakes a model makes. A cancer screen that misses tumours and one that raises false alarms can have the same accuracy and very different consequences. These measures separate the two kinds of error.

## The confusion matrix

For a yes/no problem, call the class you are looking for **positive**. Every prediction lands in one of four cells:

```
                       predicted positive    predicted negative
  actually positive    TP  true positive     FN  false negative
  actually negative    FP  false positive    TN  true negative
```

### Worked example

A spam filter is tested on 200 emails, 60 of them spam:

```
                  predicted spam    predicted not spam
  spam                 40                  20             60
  not spam             10                 130            140

  accuracy  = (40 + 130) / 200 = 0.85
```

## Precision and recall

```
  precision = TP / (TP + FP)      of the emails flagged as spam, how many were?
            = 40 / 50 = 0.80

  recall    = TP / (TP + FN)      of the spam, how much was caught?
            = 40 / 60 = 0.667
```

Recall is also called the **true-positive rate** or **sensitivity**. The two pull against each other: flag more emails and recall rises while precision usually falls.

## F1: one number for both

The **F1 score** is the harmonic mean of precision and recall. It is high only when both are:

```
  F1 = 2 x precision x recall / (precision + recall)  =  2TP / (2TP + FP + FN)

     = 2(0.8)(0.667) / (0.8 + 0.667) = 80 / 110 = 0.727
```

## Why accuracy misleads on rare classes

If 1% of transactions are fraud, a model that **always** says "not fraud" is 99% accurate and catches nothing: its recall is 0. With rare classes, report precision, recall and F1 for the rare class.

## Which matters more?

- **Recall** when missing a positive is costly: screening for a disease, detecting fraud.
- **Precision** when a false alarm is costly: a spam filter that deletes real email, flagging people for investigation.

The threshold on the model's probability (lesson 4.5.3) moves you between them.

> Typing answers: fractions such as `2/3` are fine.
%% PROBLEMS
Q: A model has TP = 40, FN = 20, FP = 10 and TN = 130. What is its accuracy?
A: num 0.85
V: (40 + 130) / (40 + 20 + 10 + 130)
H: Accuracy = (TP + TN) / total.
S: (40 + 130) / 200 = **0.85**.

Q: With TP = 40, FN = 20, FP = 10 and TN = 130, find the precision.
A: num 0.8
V: 40 / (40 + 10)
H: Precision = TP / (TP + FP): of everything predicted positive, how much was?
S: 50 emails were flagged and 40 of them were spam: 40 / 50 = **0.8**.

Q: With TP = 40, FN = 20, FP = 10 and TN = 130, find the recall.
A: num 2/3 ~0.001
V: 40 / (40 + 20)
H: Recall = TP / (TP + FN): of all the positives, how many were found?
S: 40 / 60 = **2/3**, about 0.667.

Q: With TP = 40, FN = 20 and FP = 10, find the F1 score.
A: num 8/11 ~0.001
V: 2*40 / (2*40 + 10 + 20)
H: F1 = 2TP / (2TP + FP + FN).
S: F1 = 80 / (80 + 10 + 20) = 80/110 = **8/11**, about 0.727.

Q: 1,000 transactions include 10 frauds. A model predicts "not fraud" every time.
P: What is its accuracy?
A: num 0.99
V: 990 / 1000
P: What is its recall for the fraud class?
A: num 0
H: It is right about all 990 genuine transactions and catches no fraud.
S: Accuracy = 990 / 1000 = **0.99**.
S: Recall = 0 / 10 = **0**: a useless detector with an impressive accuracy.

Q: A spam filter moves flagged emails to a folder that nobody checks, so a real email flagged as spam is lost. Which measure matters most?
O: Recall
O: Precision
O: Accuracy
O: The number of true negatives
A: mc B
S: A false positive (a real email flagged) is the costly mistake, so **precision** (B), the fraction of flagged emails that really are spam, matters most.

%% LESSON: ROC curves and AUC
# ROC curves and AUC

A classifier such as logistic regression outputs a probability, and you choose the **threshold** above which to say "positive". Each threshold gives a different confusion matrix. The ROC curve shows them all at once, and the area under it scores the model without choosing a threshold at all.

## Two rates

```
  true-positive rate   TPR = TP / (TP + FN)      the recall
  false-positive rate  FPR = FP / (FP + TN)      the fraction of negatives flagged
```

Lowering the threshold flags more examples, so both rates rise (or stay the same).

## Worked example: rates at one threshold

Scores from a model on 8 examples:

```
  positives:  0.9   0.8   0.6   0.3
  negatives:  0.7   0.4   0.2   0.1

  threshold 0.5:   TP = 3 (0.9, 0.8, 0.6)    FP = 1 (0.7)
                   TPR = 3/4 = 0.75          FPR = 1/4 = 0.25
```

## The ROC curve

Sweep the threshold from above the highest score to below the lowest and plot `(FPR, TPR)` each time:

```
  TPR      (the curve for the scores above)
  1.0 |           *-----------------*
      |           |
  0.75|     *-----*
      |     |
  0.5 *-----*                   .
      |                   .         dotted: the diagonal,
  0.25|             .               random guessing
      |       .
  0.0 *-----------------------------
      0    0.25  0.5   0.75   1.0    FPR
```

- The curve runs from `(0, 0)` (flag nothing) to `(1, 1)` (flag everything).
- The **diagonal** is a classifier that guesses at random.
- The ideal point is the top-left corner, `(0, 1)`: every positive found and no false alarms.

## AUC: area under the curve

The **AUC** summarises the whole curve in one number between 0 and 1. It has a neat meaning: **the probability that a random positive example scores higher than a random negative one.**

```
  count the (positive, negative) pairs in which the positive scores higher:

  0.9 beats 4 negatives    0.8 beats 4    0.6 beats 3    0.3 beats 2

  AUC = 13 / 16 = 0.8125
```

- `AUC = 1`: the scores separate the classes perfectly.
- `AUC = 0.5`: no better than random ordering.
- `AUC < 0.5`: worse than random, so flipping the predictions gives `1 - AUC`.

## When to use it

AUC only cares about how the scores are ordered, so it is a good way to compare models before choosing a threshold. To pick the threshold itself, decide which point on the curve balances the two kinds of error for your problem (lesson 4.5.2).

> Typing answers: fractions such as `13/16` are fine.
%% PROBLEMS
Q: A model scores four positives 0.9, 0.8, 0.6, 0.3 and four negatives 0.7, 0.4, 0.2, 0.1. At a threshold of 0.5 (scores of 0.5 or more count as positive):
P: What is the true-positive rate?
A: num 0.75
V: 3 / 4
P: What is the false-positive rate?
A: num 0.25
V: 1 / 4
H: Count the positives at or above 0.5, and the negatives at or above 0.5.
S: Positives flagged: 0.9, 0.8, 0.6, so TPR = **3/4 = 0.75**.
S: Negatives flagged: 0.7, so FPR = **1/4 = 0.25**.

Q: With the same scores (positives 0.9, 0.8, 0.6, 0.3; negatives 0.7, 0.4, 0.2, 0.1), find the AUC.
A: num 13/16 ~0.001
V: (4 + 4 + 3 + 2) / 16
H: Count the positive-negative pairs (16 of them) in which the positive scores higher.
S: 0.9 beats 4 negatives, 0.8 beats 4, 0.6 beats 3, 0.3 beats 2: 13 of 16 pairs.
S: AUC = **13/16 = 0.8125**.

Q: What is the AUC of a classifier whose scores are random?
A: num 0.5
H: A random positive is equally likely to score above or below a random negative.
S: **0.5**: its ROC curve lies along the diagonal.

Q: A model's AUC is 0.3. What would the AUC be if every prediction were reversed?
A: num 0.7
V: 1 - 0.3
H: Reversing the scores turns every winning pair into a losing pair.
S: 1 - 0.3 = **0.7**. An AUC below 0.5 usually means the labels have been swapped somewhere.

Q: What does the point (0, 1) on a ROC curve represent?
O: A threshold that flags nothing
O: Every positive found with no false positives
O: A classifier that guesses at random
O: Every negative wrongly flagged
A: mc B
S: FPR = 0 and TPR = 1: **every positive found and no false alarms** (B), the perfect corner.

Q: As the threshold is lowered, what happens to the true-positive rate?
O: It rises or stays the same
O: It falls or stays the same
O: It can go either way
O: It stays exactly the same
A: mc A
S: A lower threshold flags at least everything it flagged before, so TP can only grow: TPR **rises or stays the same** (A). So does FPR.

%% LESSON: The bias-variance trade-off and learning curves
# The bias-variance trade-off and learning curves

Why does a model fail? Either it is too simple to capture the pattern, or it is so flexible that it memorises noise. Lesson 4.1.2 called these underfitting and overfitting. This lesson puts numbers on them, and shows how to tell from the curves which one you have and what will fix it.

## Three sources of error

Imagine training the same kind of model many times on different random training sets, and looking at its predictions at one input `x`:

- **Bias**: how far the average prediction is from the truth. A straight line fitted to a curve is wrong in the same way every time.
- **Variance**: how much the predictions scatter from one training set to the next. A wiggly high-degree polynomial changes completely with each sample.
- **Noise**: randomness in the data itself, which no model can remove.

For squared error, they add up:

```
  expected test error  =  bias^2  +  variance  +  noise
```

### Worked example

Four models trained on four samples predict 2, 3, 4 and 3 at a point whose true value is 2.5:

```
  average prediction = (2 + 3 + 4 + 3) / 4 = 3
  bias     = 3 - 2.5 = 0.5             bias^2 = 0.25
  variance = ((2-3)^2 + 0 + (4-3)^2 + 0) / 4 = 0.5
```

## The trade-off

Making a model more flexible (a higher polynomial degree, a deeper tree, a smaller `k` in k-NN) lowers bias but raises variance:

```
  error
    |  \                                 /   total test error
    |   \     bias^2            variance/
    |    \.                          ./
    |      `-.        __..--''    .-'
    |         `-._ .-'      _.--''
    |          .-'`-._  _.-'
    |    __.--'       ``
    +---------------------------------------- flexibility
       underfitting      best       overfitting
```

The best model is in the middle, where the total is lowest. Regularisation (lesson 5.4.2) is a dial for exactly this.

## Diagnosing from the errors

```
  training error   validation error    diagnosis
  high             high, close         high bias: underfitting
  low              much higher         high variance: overfitting
  low              low, close          good
```

## Learning curves

A **learning curve** plots training and validation error against the size of the training set:

```
  high bias                          high variance
  error                              error
   |  ``---.____ validation          |`-.
   |  _____.----'''' training        |   `-._        validation
   |  both level off high, close     |       ```---.______
   +-------------- examples          |  __.---''''''''  training
                                     +-------------------- examples
                                        a gap that slowly closes
```

- High bias: both curves level off at a high error. **More data will not help**; use a more flexible model or better features.
- High variance: a large gap that narrows as data grows. **More data helps**, and so do regularisation and simpler models.

> Typing answers: decimals such as `0.14` are fine.
%% PROBLEMS
Q: At some input, a model's bias^2 is 0.04, its variance is 0.09 and the noise is 0.01. What is the expected squared test error there?
A: num 0.14
V: 0.04 + 0.09 + 0.01
H: Expected error = bias^2 + variance + noise.
S: 0.04 + 0.09 + 0.01 = **0.14**.

Q: Four models trained on different samples predict 2, 3, 4 and 3 at a point whose true value is 2.5.
P: What is the squared bias?
A: num 0.25
V: ((2 + 3 + 4 + 3)/4 - 2.5)^2
P: What is the variance of the predictions?
A: num 0.5
V: ((2-3)^2 + (3-3)^2 + (4-3)^2 + (3-3)^2) / 4
H: Average the predictions first: bias = average - truth.
H: Variance is the average squared distance of the predictions from their own average.
S: Average = 3, so bias = 0.5 and bias^2 = **0.25**.
S: Variance = (1 + 0 + 1 + 0) / 4 = **0.5**.

Q: A model has training error 0.30 and validation error 0.32, both well above what you need. What is the most likely problem?
O: High variance (overfitting)
O: High bias (underfitting)
O: Data leakage
O: Too much regularisation is impossible to tell from this
A: mc B
S: Both errors are high and close together: the model can't even fit the training data. **High bias** (B). Try a more flexible model or better features.

Q: A model has training error 0.02 and validation error 0.25. What is the most likely problem?
O: High variance (overfitting)
O: High bias (underfitting)
O: The noise in the data is too high
O: The model is too simple
A: mc A
S: It fits the training data almost perfectly but does badly on new data: **high variance** (A). Get more data, regularise, or simplify the model.

Q: As a polynomial model's degree increases, what usually happens?
O: Bias falls and variance rises
O: Bias rises and variance falls
O: Both fall
O: Both rise
A: mc A
S: A more flexible model can follow the true pattern more closely (**bias falls**) but also bends to the noise in each sample (**variance rises**) (A).

Q: Which problem does collecting more training data help most?
O: High bias
O: High variance
O: Noise in the labels
O: None of them
A: mc B
S: With more examples, an over-flexible model has less room to memorise noise, so the gap between training and validation error closes: it helps **high variance** (B). A model that is too simple stays too simple however much data it sees.

%% LESSON: Feature scaling and feature engineering
# Feature scaling and feature engineering

A model only sees the numbers you give it. Putting features on comparable scales, and turning raw data into features that make the pattern easy to find, often matters more than the choice of model.

## Why scale?

Suppose one feature is a house's area in square metres (about 50 to 300) and another its number of bedrooms (1 to 6):

- **k-NN and k-means** measure distance, so the area swamps the bedrooms: a 10 m² difference outweighs 5 extra bedrooms.
- **Gradient descent** zig-zags when features have very different scales, because the loss surface is a long thin valley.
- **Regularisation** and **PCA** treat every weight or direction alike, which only makes sense on a common scale.

Decision trees and forests split one feature at a time, so they are **unaffected** by scaling.

## Standardisation

Shift each feature to mean 0 and scale it to standard deviation 1 (its **z-score**):

```
  z = (x - mean) / standard deviation

  heights with mean 170 cm and sd 10 cm:   190 cm -> (190 - 170) / 10 = 2
```

## Min-max scaling

Map each feature linearly onto 0 to 1:

```
  x' = (x - min) / (max - min)

  ages 20 to 60:   30 -> (30 - 20) / (60 - 20) = 0.25
```

Min-max keeps the shape of the data but one extreme value squashes everything else together; standardisation copes better with outliers.

### Fit on the training data only

Compute the mean, standard deviation, minimum and maximum from the **training** data, then apply exactly those numbers to validation, test and future data. Fitting on everything leaks information (lesson 4.5.1).

## Feature engineering

**Feature engineering** means creating features that expose the pattern:

```
  raw data                      engineered feature
  length, width            ->   area = length x width
  date and time            ->   hour of day, day of week, is_weekend
  income (very skewed)     ->   log(income)
  x1, x2                   ->   x1^2, x1 x2, x2^2   (lets a linear model draw curves)
  colour: red/green/blue   ->   one column per colour (one-hot encoding)
```

## One-hot encoding

Categories are not numbers: coding red = 1, green = 2, blue = 3 tells a model that blue is "more" than red. Instead, **one-hot encoding** gives each category its own 0/1 column:

```
  colour     is_red   is_green   is_blue
  red          1         0          0
  blue         0         0          1
  green        0         1          0
```

## Worked example: polynomial features

Two features `x1, x2` expanded to degree 2:

```
  x1,  x2,  x1^2,  x1 x2,  x2^2          5 features
```

A linear model on these five can draw a circular boundary such as `x1^2 + x2^2 = 1`, which no straight line on `x1, x2` alone could.

> Typing answers: decimals such as `0.25` are fine.
%% PROBLEMS
Q: A feature has mean 50 and standard deviation 10 in the training data. What is the standardised value of 70?
A: num 2
V: (70 - 50) / 10
H: z = (x - mean) / standard deviation.
S: z = (70 - 50) / 10 = **2**: two standard deviations above the mean.

Q: A feature ranges from 10 to 30 in the training data. What is the min-max scaled value of 15?
A: num 0.25
V: (15 - 10) / (30 - 10)
H: x' = (x - min) / (max - min).
S: (15 - 10) / (30 - 10) = 5/20 = **0.25**.

Q: Which of these models gives the same predictions whether or not the features are scaled?
O: k-nearest neighbours
O: A decision tree
O: k-means clustering
O: An SVM trained with regularisation
A: mc B
S: A **decision tree** (B) splits on one feature at a time with a threshold, and scaling a feature just moves the threshold. The others all measure distances or weight sizes, which depend on the scale.

Q: A "colour" feature has 4 possible values. How many columns does one-hot encoding create?
A: num 4
H: One 0/1 column per category.
S: **4** columns, exactly one of which is 1 for each example. (Some libraries drop one, since it is implied by the others.)

Q: Two features x1 and x2 are expanded to all polynomial terms of degree 1 and 2 (without a constant). How many features are there?
A: num 5
H: Degree 1: x1, x2. Degree 2: x1^2, x1 x2, x2^2.
S: x1, x2, x1^2, x1 x2, x2^2: **5** features.

Q: A feature in the test set has the value 45, but the training data's minimum and maximum for it were 10 and 40. What is its min-max scaled value?
A: num 7/6 ~0.001
V: (45 - 10) / (40 - 10)
H: Use the training minimum and maximum, even for new data.
S: (45 - 10) / (40 - 10) = 35/30 = **7/6**, about 1.17. New data can fall outside 0 to 1, and that is fine.
