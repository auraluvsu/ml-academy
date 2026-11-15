%% CHAPTER: What machine learning is
%% LESSON: Learning from data: features, labels, supervised and unsupervised
# Learning from data: features, labels, supervised and unsupervised

You now have the mathematics. This module puts it to work. We start with the big picture: what "machine learning" actually means, the vocabulary everyone uses, and the main kinds of problem it solves.

## Programming versus learning

In traditional programming a human writes the rules:

```
  traditional programming:     rules + data  --->  answers

  machine learning:            data + answers  --->  rules
```

To filter spam the traditional way, you would write rules by hand: "if the email contains 'prize' and comes from an unknown sender, flag it". Spammers adapt, the rules multiply, and the program becomes unmaintainable.

The machine-learning way: collect thousands of emails that people have already marked as spam or not spam, and let an algorithm **find the rules itself**. The result is a **model** — a function with adjustable numbers inside it (its **parameters**) that have been tuned to fit the examples.

> Machine learning is the craft of building functions from examples instead of from hand-written rules.

## The vocabulary

Consider a table of houses:

```
      size (m^2)   bedrooms   age (yrs)  |   price (£k)
     ------------------------------------+--------------
          80           2          30     |      210
         120           3          15     |      340
          65           1           5     |      190

      \______________________________/      \________/
               features (inputs)             label (output)
                    X                             y
```

- Each row is an **example** (also called a sample or data point).
- The input columns are **features**: the measurable properties the model is allowed to look at. Each example's features form a vector, exactly as in Module 3.
- The column we want to predict is the **label** (or target).
- A **model** is a function `f` that maps features to a predicted label: `prediction = f(features)`.
- **Training** (or fitting) is the process of adjusting the model's parameters so that its predictions match the known labels.
- **Inference** is using the finished model on new examples whose labels are unknown.

## Supervised learning

When every training example comes with the right answer, learning is **supervised** — like a student with a marked answer sheet. There are two flavours, depending on the type of label.

**Regression** predicts a **number** on a continuous scale: a price, a temperature, a waiting time.

**Classification** predicts a **category** from a fixed list: spam or not spam; cat, dog or bird; which digit 0-9.

```
  regression                         classification

   price                              feature 2
     |            .  /                  |  o  o      x  x
     |         . ./ .                   |   o  o   /  x   x
     |      .  /.                       |  o  o  /   x  x
     |   . ./ .                         |   o   /  x   x
     |  ./.                             |  o  /     x
     +------------------ size           +------------------ feature 1

   fit a line (or curve)              find a boundary that
   through the points                 separates the classes
```

A quick test: could you sensibly average two answers? Averaging £200k and £300k gives a meaningful £250k — regression. Averaging "cat" and "dog" is nonsense — classification.

## Unsupervised learning

Sometimes there are no labels at all — just raw data — and the task is to discover structure in it. This is **unsupervised** learning.

- **Clustering** groups similar examples together: finding customer segments from shopping habits, grouping news articles by topic.
- **Dimensionality reduction** compresses many features into a few while keeping most of the information — the PCA idea from the eigenvector lesson.

```
  clustering: no labels given, but the groups are plain to see

     feature 2
       |   . .               . .
       |  . . .             . . .
       |   . .       . .     . .
       |           . . .
       |            . .
       +---------------------------- feature 1
```

(A third branch, **reinforcement learning**, trains an agent by trial, error and reward — how game-playing AIs learn. It is beyond the scope of this course.)

## The supervised learning recipe

Every supervised method in this course follows the same four-step recipe. Only the details change.

```
  1. MODEL     choose a family of functions with adjustable parameters
               e.g. the straight lines  y = wx + b

  2. LOSS      choose a way to measure how wrong the predictions are
               e.g. the mean squared error

  3. OPTIMISE  adjust the parameters to make the loss as small as possible
               e.g. by gradient descent

  4. EVALUATE  check the trained model on data it has never seen
```

**Worked example.** Predicting house prices: the features are size, bedrooms and age; the label is the price (a number, so this is regression). The model might be `price = w1 x size + w2 x bedrooms + w3 x age + b`. Training searches for the four numbers `w1, w2, w3, b` that make the predicted prices as close as possible to the real ones across all the houses in the table.

Notice what the model is: a dot product plus a bias, `w . x + b`. All the linear algebra of Module 3 was preparation for this line.

## Parameters versus hyperparameters

- **Parameters** are the numbers the model **learns** from data: the weights `w` and bias `b`.
- **Hyperparameters** are the settings **you** choose before training: the learning rate, the number of training passes, how complex the model is allowed to be.

In the labs, the sliders you adjust are hyperparameters; the numbers that change by themselves as training runs are parameters.
%% PROBLEMS
Q: A dataset records each patient's age, blood pressure and cholesterol, together with whether they later developed heart disease. In this dataset, "whether they developed heart disease" is the...
O: Feature
O: Label
O: Parameter
O: Hyperparameter
A: mc B
H: Which column is the thing we are trying to predict?
S: Age, blood pressure and cholesterol are the features (inputs). The outcome we want to predict is the **label**.

Q: Predicting tomorrow's temperature in degrees Celsius is an example of...
O: Classification
O: Regression
O: Clustering
A: mc B
H: Is the answer a number on a continuous scale, or a category?
S: Temperature is a number on a continuous scale, so this is **regression**.

Q: Deciding whether a photo shows a cat, a dog or a bird is an example of...
O: Classification
O: Regression
O: Clustering
A: mc A
H: The answer comes from a fixed list of categories.
S: The output is one of a fixed set of categories, so this is **classification**.

Q: A supermarket has purchase histories for a million customers but no labels of any kind. It wants to discover natural groups of similar shoppers. Which kind of learning is this?
O: Supervised learning: regression
O: Supervised learning: classification
O: Unsupervised learning: clustering
A: mc C
H: Are there any "right answers" provided for the algorithm to learn from?
S: There are no labels, and the aim is to find groups: **unsupervised learning (clustering)**.

Q: A house-price model is price = w1 x size + w2 x bedrooms + b. With w1 = 2, w2 = 10, b = 30, what price (in thousands of pounds) does it predict for a house with size 90 and 3 bedrooms?
P: Compute the weighted sum w1 x size + w2 x bedrooms.
A: num 210
V: 2*90 + 10*3
P: Add the bias. What is the prediction?
A: num 240
V: 2*90 + 10*3 + 30
H: This is a dot product of weights and features, plus the bias.
S: Weighted sum: 2x90 + 10x3 = 180 + 30 = 210.
S: Add the bias: 210 + 30 = **240** (thousand pounds).
S: This substitution is "inference": using a trained model to make a prediction.

Q: In the model price = w1 x size + w2 x bedrooms + b, which of these are learned from the data during training?
O: size and bedrooms
O: w1, w2 and b
O: The learning rate
O: The price
A: mc B
H: Which numbers belong to the model itself, rather than to a house?
S: The weights and bias — **w1, w2 and b** — are the model's parameters, tuned during training.
S: Size and bedrooms are features (data); the learning rate is a hyperparameter chosen by you.

Q: Put the four steps of the supervised-learning recipe in order: (A) evaluate on unseen data, (B) choose a loss, (C) choose a model family, (D) optimise the parameters. Type the four letters in order with no spaces, e.g. ABCD.
A: text CBDA
H: You need something to adjust before you can measure how wrong it is, and you must measure before you can improve.
S: First choose the model (C), then a loss to measure its errors (B), then optimise the parameters to reduce that loss (D), and finally evaluate on unseen data (A): **CBDA**.
%% LESSON: Training, validation and test sets; overfitting and underfitting
# Training, validation and test sets; overfitting and underfitting

A model that performs brilliantly on the data it was trained on may be worthless in the real world. The whole point of machine learning is to do well on **new** examples — to **generalise**. This lesson explains how to measure that honestly, and the two ways a model can fail.

## Memorising is not learning

Imagine a student who prepares for an exam by memorising the answers to last year's paper. Given last year's paper they score 100%. Given a new paper they are lost. They memorised; they did not understand.

Models do the same. A sufficiently flexible model can simply store every training example and reproduce its label — perfect on the training data, useless elsewhere. The only way to know whether a model has really learned is to **test it on data it has never seen**.

## Splitting the data

Before any training, the data is shuffled and divided:

```
  +---------------------------------------+------------+------------+
  |              TRAINING SET             | VALIDATION |    TEST    |
  |                 ~70%                  |    ~15%    |    ~15%    |
  +---------------------------------------+------------+------------+
     the model learns from this             tune your     final,
                                            choices on    one-off
                                            this          exam
```

- The **training set** is what the model actually learns from: its parameters are adjusted to fit these examples.
- The **validation set** is used during development to compare options and choose hyperparameters — which model, which learning rate, when to stop.
- The **test set** is locked away until the very end and used **once**, to report how the finished model performs on truly unseen data.

**Worked example.** A dataset of 2,000 examples split 70/15/15 gives `0.70 x 2000 = 1400` training examples, `0.15 x 2000 = 300` for validation and `300` for testing.

Why three sets rather than two? Each time you peek at a set to make a decision, you tune your choices to it a little. After trying fifty settings and keeping the best validation score, that score is slightly flattering. The untouched test set gives the honest final number.

Two rules follow. **Shuffle before splitting**, so that each set is representative. And **never let test data leak into training** — not even indirectly.

## Underfitting: too simple

A model that is too simple cannot capture the pattern in the data at all. It does badly on the training set **and** on new data.

## Overfitting: too flexible

A model that is too flexible fits the training data too well: it learns the genuine pattern **and** the random noise — the accidental quirks of those particular examples. It does superbly on the training set and poorly on new data.

```
   UNDERFITTING               GOOD FIT                 OVERFITTING
   (too simple)                                        (too flexible)

   |      . .   .             |      . .   .           |      . .   .
   |    .     .               |    .  __.---           |    . /\  ./\
   | ._________._             |  ._.-'    .            |  ._/  \_/  .\
   |  .      .                |  ./     .              |  ./      .
   | .                        | .                      | .
   +--------------            +--------------          +--------------
   a straight line            a gentle curve           a wiggle through
   misses the curve           follows the trend        every single point
```

## Diagnosing with training and validation scores

Compare the error on the training set with the error on the validation set:

```
                      training error     validation error     diagnosis
  underfitting            high                high            too simple
  good fit                low                 low             just right
  overfitting             very low            high            memorising
```

The tell-tale sign of overfitting is a **gap**: the model is far better on data it has seen than on data it has not.

**Worked example.** Model A scores 99% accuracy on training data and 72% on validation data. Model B scores 88% and 86%. Model A looks more impressive on paper, but the 27-point gap shows it is overfitting. Model B generalises better and is the one to choose.

## The complexity curve

As a model is made more flexible, training error keeps falling — but validation error falls, bottoms out, and then rises again:

```
   error
     |  \
     |   \.                                    . validation error
     |    \ '.                             . '
     |     \   ' .                    . '
     |      \      ' - . _  _ . - '
     |       '.           ^
     |         ' - . _    |               training error
     |                ' - + - . _ _ _ _
     +--------------------|--------------------- model complexity
       underfitting     best       overfitting
```

The aim is the bottom of the validation curve. The same shape appears if the horizontal axis is training time: train too long and a model starts to memorise. Stopping at the validation minimum is called **early stopping**.

## Bias and variance

Statisticians name the two failures:

- **High bias** — the model's assumptions are too rigid (underfitting). It is consistently wrong in the same way.
- **High variance** — the model is so sensitive that a different sample of training data would give a very different result (overfitting).

Reducing one tends to increase the other: the **bias-variance trade-off**.

## Cures

```
  for underfitting:                 for overfitting:
   - use a more flexible model       - get more training data
   - add more informative features   - use a simpler model
   - train for longer                - regularise (penalise large weights)
                                     - stop training earlier
```

> Try it: the Decision Tree Lab and k-NN Lab in this module both let you turn model complexity up and down and watch training accuracy and validation accuracy pull apart.
%% PROBLEMS
Q: A dataset has 5,000 examples and is split 80% training, 10% validation, 10% test. How many examples are in the validation set?
A: num 500
V: 5000 * 0.10
H: Find 10% of 5,000.
S: 10% of 5,000 = 0.10 x 5,000 = **500** examples.

Q: Which set should be used to choose between a learning rate of 0.1 and a learning rate of 0.01?
O: The training set
O: The validation set
O: The test set
A: mc B
H: Which set is for making decisions during development?
S: Choosing hyperparameters is exactly what the **validation set** is for. The test set must stay untouched until the end.

Q: A model achieves 99% accuracy on its training data but only 65% on validation data. What is the most likely problem?
O: Underfitting
O: Overfitting
O: The model is working well
A: mc B
H: Look at the gap between the two scores.
S: Excellent on seen data, poor on unseen data: the model has memorised its training set. This is **overfitting**.

Q: A model achieves 58% accuracy on training data and 57% on validation data, on a task where 95% is achievable. What is the most likely problem?
O: Underfitting
O: Overfitting
O: Data leakage
A: mc A
H: The model is poor even on the data it was trained on.
S: Both scores are low and close together. The model is too simple to capture the pattern: **underfitting**.

Q: Which of these is a sensible way to reduce overfitting?
O: Train for much longer on the same data
O: Make the model more flexible
O: Collect more training data
O: Evaluate on the training set instead
A: mc C
H: Which option makes it harder for the model to memorise individual examples?
S: With **more training data**, memorising individual quirks becomes harder and the genuine pattern stands out.
S: Training longer and adding flexibility both make overfitting worse; evaluating on the training set merely hides the problem.

Q: Why is the test set used only once, at the very end?
O: Because testing is slow
O: Because every decision made by looking at a dataset tunes the model to it a little, so a reused test set stops being an honest measure
O: Because the test set is smaller than the others
A: mc B
H: Think about what happens if you try fifty models and keep whichever scores best on the test set.
S: If you repeatedly check the test set and adjust, you gradually fit your choices to it. **It can only give an unbiased estimate if it has played no part in any decision.**

Q: Model A: training accuracy 97%, validation accuracy 80%. Model B: training accuracy 90%, validation accuracy 88%. What is the gap (training minus validation, in percentage points) for the model you should prefer?
P: Which model should you prefer? Type A or B.
A: text B
P: What is that model's gap, in percentage points?
A: num 2
V: 90 - 88
H: Prefer the model that does best on data it has not seen.
S: Model B has the higher validation accuracy (88% vs 80%), so it generalises better: choose **B**.
S: Its gap is 90 - 88 = **2** points, against 17 points for the overfitting model A.
