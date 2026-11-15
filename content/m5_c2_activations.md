%% CHAPTER: Activation functions and non-linearity
%% LABS: graph
%% LESSON: Sigmoid, tanh and ReLU
# Sigmoid, tanh and ReLU

Every neuron computes a weighted sum `z = w . x + b` and then passes it through an **activation function**. The perceptron's step function had to go, because its zero gradient makes learning impossible. This lesson introduces the three smooth replacements you will meet everywhere, and — just as important — their **derivatives**, since those are what backpropagation multiplies together.

## What we need from an activation

```
  1. non-linear         otherwise extra layers add nothing (next lesson)
  2. differentiable     so gradient descent has a slope to follow
  3. cheap to compute   it runs billions of times
  4. healthy gradients  not zero almost everywhere, like the step function
```

## Sigmoid

You know this one from logistic regression.

```
  sigma(z) = 1 / (1 + e^(-z))            output between 0 and 1

  derivative:  sigma'(z) = sigma(z) x (1 - sigma(z))

      1 |               ___-----
        |            .-'
    0.5 |          .'
        |       _.'
      0 |___---'
        +----------+----------- z
                   0
```

The derivative is largest at `z = 0`, where it equals `0.5 x 0.5 = 0.25`, and it shrinks towards zero in both tails.

**Strengths.** A smooth step; its output reads as a probability — ideal for the **output** of a binary classifier.

**Weaknesses.** In the flat tails the neuron is **saturated**: the gradient is nearly zero and learning stalls. Even at its best the derivative is only 0.25, so multiplying several of them together through many layers makes the gradient shrink rapidly. This is the **vanishing gradient problem**, and it made deep networks very hard to train for decades.

## Tanh

The hyperbolic tangent is a rescaled sigmoid that runs from -1 to 1.

```
  tanh(z) = (e^z - e^(-z)) / (e^z + e^(-z))      output between -1 and 1

  derivative:  tanh'(z) = 1 - tanh(z)^2

      1 |               ___-----
        |            .-'
      0 |----------.'-----------
        |       _.'
     -1 |___---'
        +----------+----------- z
                   0
```

**Strengths.** Its outputs are **zero-centred** — as often negative as positive — which keeps the signals flowing into the next layer balanced and usually makes training faster than with sigmoid. Its maximum derivative is 1 (at `z = 0`), four times the sigmoid's.

**Weaknesses.** It still saturates in both tails, so deep tanh networks also suffer from vanishing gradients.

## ReLU: the rectified linear unit

The modern default is almost embarrassingly simple.

```
  ReLU(z) = max(0, z)

  "if z is positive, pass it through unchanged; otherwise output zero"

  derivative:  ReLU'(z) = 1  if z > 0
                          0  if z < 0

        |                 /
        |               /
        |             /
        |           /
      0 |_________/
        +---------+------------ z
                  0
```

**Strengths.** For positive inputs the derivative is exactly 1, so gradients pass back through many layers **without shrinking** — this is what made truly deep networks trainable. It is also extremely cheap: one comparison, no exponentials.

**Weaknesses.** For negative inputs the output and the gradient are both zero. If a neuron's weights drift so that `z` is negative for every training example, it outputs zero always, receives zero gradient always, and can never recover: a **dead ReLU**. Variants such as **Leaky ReLU**, which gives negative inputs a small slope (`0.01 z`) instead of zero, are designed to prevent this.

## Side by side

```
             range       max slope  saturates?  typical use
  sigmoid    0 to 1        0.25     both tails  binary output layer
  tanh      -1 to 1        1        both tails  hidden layers (small nets)
  ReLU       0 upwards     1        left side   hidden layers (default)
```

**Worked example.** Apply each activation to `z = 2` and to `z = -2`.

```
                z = 2                    z = -2
  sigmoid      0.881                     0.119
  tanh         0.964                    -0.964
  ReLU         2                         0
```

And the derivatives at `z = 2`: sigmoid gives `0.881 x 0.119 = 0.105`; tanh gives `1 - 0.964^2 = 0.071`; ReLU gives exactly 1.

## Why the derivatives matter so much

Backpropagation (Lesson 5.3.2) sends the error backwards through the network, and at each layer it **multiplies by that layer's activation derivative**. Picture a chain of four sigmoid layers, each contributing its best-case factor of 0.25:

```
  0.25 x 0.25 x 0.25 x 0.25 = 0.0039
```

By the time the signal reaches the first layer it has shrunk more than 250-fold, so the early layers learn at a crawl. With ReLU each active neuron contributes a factor of 1, and the signal survives intact.

## Applying an activation to a layer

Activations are applied **element by element**. If a hidden layer's weighted sums are `z = (-1, 2, 0.5)`, then with ReLU its output is `(0, 2, 0.5)`: the first neuron is switched off and the other two pass their values through.

> Try it: in the Graph Explorer (press 1), the last three function families are sigmoid, tanh and ReLU. Use `w` and `b` to stretch and shift them, and note where each curve is flat.
%% PROBLEMS
Q: Evaluate ReLU(-3).
A: num 0
V: relu(-3)
H: ReLU(z) = max(0, z).
S: max(0, -3) = **0**. Negative inputs are switched off.

Q: A hidden layer's weighted sums are z = (-1, 2, 0.5, -4). Apply ReLU to each. Type the four outputs.
A: list 0, 2, 0.5, 0
H: Replace every negative entry with 0 and keep the rest.
S: ReLU acts on each element separately: **(0, 2, 0.5, 0)**.

Q: What is the derivative of ReLU at z = -2?
A: num 0
H: To the left of zero the ReLU graph is flat.
S: For negative z the function is constantly 0, so its slope is **0**. No gradient flows back through this neuron for this input.

Q: Evaluate tanh(0).
A: num 0
V: tanh(0)
H: tanh is zero-centred.
S: tanh(0) = (1 - 1) / (1 + 1) = **0**.

Q: A tanh neuron has output a = 0.6. What is the derivative of tanh at that point?
A: num 0.64
V: 1 - 0.6^2
H: tanh'(z) = 1 - tanh(z)^2, and tanh(z) is the output a.
S: 1 - 0.6^2 = 1 - 0.36 = **0.64**.

Q: A sigmoid neuron has output a = 0.9. What is the derivative of the sigmoid at that point?
A: num 0.09
V: 0.9 * (1 - 0.9)
H: sigma'(z) = sigma(z)(1 - sigma(z)), and sigma(z) is the output a.
S: 0.9 x (1 - 0.9) = 0.9 x 0.1 = **0.09**.
S: The neuron is close to saturated, so its gradient is small.

Q: A gradient passes backwards through 3 sigmoid layers, each multiplying it by the sigmoid's maximum slope of 0.25. By what factor has it been multiplied overall?
A: num 0.015625
V: 0.25^3
H: Multiply 0.25 by itself three times.
S: 0.25 x 0.25 x 0.25 = **0.015625** (that is 1/64).
S: Even in the best case the gradient shrinks 64-fold — the vanishing gradient problem.

Q: Which activation function is the usual default for the hidden layers of a deep network, and why?
O: Sigmoid, because its output is a probability
O: The step function, because it is simplest
O: ReLU, because its gradient is 1 for positive inputs, so gradients do not vanish
A: mc C
H: Which one lets a gradient pass through many layers without shrinking?
S: **ReLU**: for active neurons its derivative is exactly 1, so the backpropagated signal is preserved, and it is very cheap to compute.
%% LESSON: Why non-linearity is required, and softmax for many classes
# Why non-linearity is required, and softmax for many classes

Why bother with activation functions at all? Why not simply stack layers of weighted sums? This lesson shows that without a non-linear activation, a deep network collapses into a single-layer one — and then introduces **softmax**, the activation used when the output must choose between more than two classes.

## Stacking linear functions achieves nothing

Take two linear functions and compose them.

**Worked example.** Let `f(x) = 2x + 1` and `g(x) = 3x - 2`.

```
  g(f(x)) = 3(2x + 1) - 2 = 6x + 3 - 2 = 6x + 1
```

The result is **another straight line**. No matter how many linear functions you chain together, you only ever get one linear function.

The same happens with layers. Two layers with no activation compute:

```
  layer 1:   h = W1 x + b1
  layer 2:   y = W2 h + b2

  substitute:  y = W2 (W1 x + b1) + b2
                 = (W2 W1) x + (W2 b1 + b2)
                 =     W   x +      b
```

`W2 W1` is just another matrix (Module 3: composing transformations multiplies their matrices) and `W2 b1 + b2` is just another vector. The "two-layer network" is exactly equivalent to a **single layer**. A hundred linear layers are still a single layer.

```
   x --> [ linear ] --> [ linear ] --> [ linear ] --> y

                 is exactly the same as

   x --> [          one linear layer            ] --> y
```

And a single linear layer can only draw a straight boundary. It cannot solve XOR, however many "layers" it pretends to have.

## What the non-linearity adds

Insert a non-linear activation between the layers and the collapse is prevented:

```
  y = W2 x activation( W1 x + b1 ) + b2
```

The activation cannot be absorbed into the matrices. Each hidden neuron now contributes a **bend**. With ReLU, each neuron is a hinge: flat on one side, sloped on the other. Add several hinges together and you can build any piecewise-linear shape:

```
   one ReLU            two ReLUs added           several ReLUs
                                                     _
        /                   /\                     _/ \      _
       /                   /  \                   /    \    / \
   ___/                ___/    \___           ___/      \__/   \__

   one bend            a bump                 an arbitrary curve,
                                              built from straight pieces
```

With enough pieces, any curve — and so any decision boundary — can be approximated. **Non-linearity is what gives depth its power.** (You can verify this in the Neural Network lab: set the activation to "linear" and XOR becomes unsolvable.)

## Beyond two classes

A sigmoid output answers a yes/no question. For a problem with several classes — which digit 0 to 9? cat, dog or bird? — the network has **one output neuron per class**. Each produces a raw score, called a **logit**: any real number, bigger meaning "more likely".

Scores such as `(2.0, 1.0, 0.1)` are not probabilities: they do not lie between 0 and 1 and do not add up to 1. We need to convert them.

## The softmax function

```
                    e^(z_i)
  p_i  =  -------------------------------
           e^(z_1) + e^(z_2) + ... + e^(z_k)
```

Two steps:

1. **Exponentiate** every score. This makes them all positive, and stretches the gaps between them.
2. **Divide by the total**, so the results add up to 1.

**Worked example.** Scores `z = (2, 1, 0)` for the classes cat, dog, bird.

```
  exponentiate:   e^2 = 7.389     e^1 = 2.718     e^0 = 1.000

  total:          7.389 + 2.718 + 1.000 = 11.107

  divide:         cat   7.389 / 11.107 = 0.665
                  dog   2.718 / 11.107 = 0.245
                  bird  1.000 / 11.107 = 0.090
                                         -----
                                         1.000
```

The network is 66.5% confident the picture shows a cat.

## Properties of softmax

- Every output is between 0 and 1, and they **sum to exactly 1**: a proper probability distribution.
- The largest score always gets the largest probability, so the order is preserved.
- It is "soft": unlike a hard maximum, which would give `(1, 0, 0)`, the runners-up keep some probability.
- Only **differences** between scores matter. Adding the same constant to every score changes nothing. A gap of 1 between two scores always means the higher is `e = 2.72` times as probable.
- With two classes, softmax reduces exactly to the sigmoid. Softmax is the sigmoid's generalisation.

## Making the decision

The predicted class is the one with the highest probability — the **argmax**. In the example: cat.

## The loss for softmax: cross-entropy

The true class is written as a **one-hot** vector: 1 for the correct class and 0 elsewhere — for "dog", `(0, 1, 0)`. The loss is the same idea as in logistic regression:

```
  loss = -ln( probability the model gave to the correct class )
```

In the example, if the true class is cat the loss is `-ln(0.665) = 0.408`. If it is bird, the loss is `-ln(0.090) = 2.408` — heavily penalised.

And the gradient with respect to the scores is, once again, wonderfully simple:

```
  dL/dz = p - y      (the predicted probabilities minus the one-hot truth)
```

For the cat example: `(0.665, 0.245, 0.090) - (1, 0, 0) = (-0.335, 0.245, 0.090)`. Push the cat score up; push the others down, in proportion to how much probability they wrongly received.

## Which activation where?

```
  hidden layers                      ReLU (or tanh for small networks)
  output, regression                 none (linear)
  output, two classes                sigmoid   + binary cross-entropy
  output, many classes               softmax   + categorical cross-entropy
```

> Try it: the "Line patterns 3x3" dataset in the Neural Network lab has four classes, so the network uses a softmax output. Each test image is shown with the predicted class and its softmax probability.
%% PROBLEMS
Q: Let f(x) = 2x + 1 and g(x) = 3x - 2. Find g(f(x)) and simplify.
A: alg 6x + 1
N: 3(2x + 1) - 2 | 3(2x+1)-2
H: Substitute 2x + 1 in place of x in g, then expand.
S: g(f(x)) = 3(2x + 1) - 2 = 6x + 3 - 2 = **6x + 1**.
S: The composition of two linear functions is still linear.

Q: A network has three layers, each computing only a weighted sum with no activation function. What is it equivalent to?
O: A network with three times the capacity of a single layer
O: A single linear layer
O: A decision tree
A: mc B
H: What do you get when you multiply several matrices together?
S: The product of the weight matrices is one matrix, so the whole stack is **a single linear layer**. Depth without non-linearity adds nothing.

Q: Two linear layers have weight matrices W1 = [ 1 0 ; 2 1 ] and W2 = [ 1 2 ] (a single row), with no biases and no activation. Find the single matrix W = W2 W1 that the network is equivalent to. Type its two entries.
A: list 5, 2
H: Multiply the row (1, 2) by each column of W1: first column (1, 2), second column (0, 1).
S: First entry: 1x1 + 2x2 = 5. Second entry: 1x0 + 2x1 = 2.
S: W = **[ 5 2 ]**: the two layers together just compute 5 x1 + 2 x2.

Q: Apply softmax to the scores z = (0, 0). Type the two probabilities.
A: list 0.5, 0.5
H: e^0 = 1 for both.
S: Both exponentials are 1 and the total is 2, so each probability is 1/2: **(0.5, 0.5)**. Equal scores give equal probabilities.

Q: The scores for two classes are such that e^(z1) = 1 and e^(z2) = 3. What are the softmax probabilities?
P: What is the total of the exponentials?
A: num 4
P: Type the two probabilities.
A: list 0.25, 0.75
H: Divide each exponential by the total.
S: Total = 1 + 3 = 4.
S: Probabilities: 1/4 and 3/4, i.e. **(0.25, 0.75)**.

Q: Apply softmax to z = (2, 1, 0), using e^2 = 7.389, e^1 = 2.718 and e^0 = 1. What is the probability of the first class, to 2 decimal places?
A: num 0.67 ~0.006
V: exp(2) / (exp(2) + exp(1) + exp(0))
H: Divide 7.389 by the total of the three exponentials.
S: Total = 7.389 + 2.718 + 1 = 11.107.
S: p1 = 7.389 / 11.107 = 0.665, which is **0.67** to 2 d.p.

Q: A softmax output is (0.1, 0.7, 0.2) for the classes 1, 2 and 3. The true class is 2. What is the cross-entropy loss, to 2 decimal places?
A: num 0.36 ~0.006
V: -ln(0.7)
H: loss = -ln(probability given to the true class).
S: The true class received probability 0.7, so loss = -ln(0.7) = **0.36**.

Q: For the same output p = (0.1, 0.7, 0.2) with true class 2 (one-hot y = (0, 1, 0)), what is the gradient dL/dz = p - y? Type the three entries.
A: list 0.1, -0.3, 0.2
H: Subtract the one-hot vector from the probabilities, entry by entry.
S: (0.1 - 0, 0.7 - 1, 0.2 - 0) = **(0.1, -0.3, 0.2)**.
S: The negative entry says "raise the score of the true class"; the positive entries say "lower the others".

Q: Which statement about softmax outputs is always true?
O: They are all equal
O: They are each between 0 and 1 and add up to 1
O: Exactly one of them is 1 and the rest are 0
A: mc B
H: What kind of object is softmax designed to produce?
S: Softmax produces a probability distribution over the classes: every value lies **between 0 and 1 and they sum to 1**.
