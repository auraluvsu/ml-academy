%% CHAPTER: The perceptron and multi-layer perceptrons
%% LABS: mlp
%% LESSON: The perceptron
# The perceptron

In 1958 Frank Rosenblatt built a machine that could learn to tell shapes apart. He called it the **perceptron**, and it is the ancestor of every neural network in use today. It is a single artificial neuron: a simplified cartoon of a brain cell that receives signals, weighs them up, and either fires or stays silent.

## Anatomy of a perceptron

```
     inputs      weights
       x1 ----- w1 ----\
                        \
       x2 ----- w2 -------( sum )----[ step ]----> output (0 or 1)
                        /      ^
       x3 ----- w3 ----/       |
                              bias b
```

It does two things:

```
  1. weighted sum:     z = w1 x1 + w2 x2 + ... + wn xn + b  =  w . x + b

  2. step activation:  output = 1  if z > 0     ("fire")
                       output = 0  otherwise    ("stay silent")
```

The first step you know well: it is the dot product from Module 3, the same linear score used in logistic regression. The only difference from logistic regression is the second step — a hard, all-or-nothing **step function** instead of the smooth sigmoid.

```
   output
     1 |            +-----------
       |            |
     0 |------------+
       +------------+----------- z
                    0
```

The **bias** sets how easily the neuron fires. A large negative bias means the weighted inputs must add up to a lot before the output switches on — it acts as a threshold.

## A perceptron is a line

The perceptron fires when `w . x + b > 0`. As you saw in the last module, `w . x + b = 0` is a straight line (or a flat plane in more dimensions). So a perceptron simply answers: **which side of the line is this point on?**

## Perceptrons as logic gates

With inputs that are 0 or 1, a perceptron can compute logical operations.

**Worked example: AND.** Take `w = (1, 1)` and `b = -1.5`.

```
    x1   x2     z = x1 + x2 - 1.5     output     AND
     0    0          -1.5               0         0
     0    1          -0.5               0         0
     1    0          -0.5               0         0
     1    1           0.5               1         1      matches
```

Only when both inputs are 1 does the sum exceed the threshold. Change the bias to `b = -0.5` and a single 1 is enough to fire: the same neuron now computes **OR**.

```
     x2                               x2
    1 | o        x                   1 | x        x
      |      \                         |  \
    0 | o      \ o                   0 | o  \     x
      +----------\--- x1               +-----\-------- x1
        0        1                       0        1
      AND: line above the             OR: line below the
      three "0" corners               three "1" corners
```

## How a perceptron learns

Rosenblatt's breakthrough was a rule for finding the weights automatically from examples. Show the perceptron one training example at a time and compare its output `y_hat` with the correct label `y`:

```
  w  <-  w + lr x (y - y_hat) x x
  b  <-  b + lr x (y - y_hat)
```

The factor `(y - y_hat)` can take only three values:

```
   0    the prediction was right          -> change nothing
  +1    should have fired but did not     -> move the weights TOWARDS x
  -1    fired but should not have         -> move the weights AWAY FROM x
```

**Worked example.** Start with `w = (0, 0)`, `b = 0` and `lr = 1`. The example is `x = (1, 1)` with label `y = 1`.

```
  z = 0x1 + 0x1 + 0 = 0      not greater than 0, so y_hat = 0     (wrong)
  y - y_hat = 1

  w = (0, 0) + 1 x 1 x (1, 1) = (1, 1)
  b = 0 + 1 x 1 = 1

  now z = 1 + 1 + 1 = 3 > 0, so the perceptron fires: correct
```

Repeat over the whole training set, pass after pass, until no mistakes remain. The **perceptron convergence theorem** guarantees that if a separating line exists, this procedure will find one in a finite number of steps.

Notice the family resemblance: error times input, scaled by a learning rate. It is the same shape as the gradient-descent updates for linear and logistic regression.

## The limitation that stopped a field

"If a separating line exists." A perceptron can only solve problems that are **linearly separable**. In 1969 Marvin Minsky and Seymour Papert pointed out that a single perceptron cannot learn even the simple **XOR** function ("one or the other, but not both"):

```
    x1   x2    XOR            x2
     0    0     0            1 | x        o
     0    1     1              |
     1    0     1            0 | o        x
     1    1     0              +-------------- x1
                                 0        1
```

The two 1s sit on one diagonal and the two 0s on the other. No single straight line can separate them — try it. Interest in neural networks collapsed for more than a decade.

The solution was already known in principle: use **more than one** neuron, arranged in layers. Two lines can do what one cannot. Making such networks **learn**, however, required replacing the step function and inventing backpropagation — the subject of the rest of this module.

> Try it: in the Neural Network lab (press 1), choose the XOR dataset and set the activation to "linear". Watch a network with no proper non-linearity fail, for the same reason a single perceptron does.
%% PROBLEMS
Q: A perceptron has weights w = (2, -3) and bias b = 1. What does it output for the input x = (2, 1)?
P: Compute the weighted sum z = w . x + b.
A: num 2
V: 2*2 + (-3)*1 + 1
P: Apply the step function (1 if z > 0, otherwise 0). What is the output?
A: num 1
H: z is positive.
S: z = 2x2 + (-3)x1 + 1 = 4 - 3 + 1 = 2.
S: z > 0, so the perceptron fires: output **1**.

Q: The AND perceptron has w = (1, 1) and b = -1.5. What is its output for the input (1, 0)?
A: num 0
H: z = 1 + 0 - 1.5.
S: z = 1 + 0 - 1.5 = -0.5, which is not greater than 0, so the output is **0**. AND needs both inputs on.

Q: A perceptron has weights w = (1, 1). Which bias makes it compute OR (output 1 if at least one input is 1)?
O: b = -2.5
O: b = -1.5
O: b = -0.5
A: mc C
H: With one input on, z = 1 + b must be positive. With none on, z = b must not be.
S: With b = -0.5: input (0, 0) gives -0.5 (off); (0, 1) and (1, 0) give 0.5 (on); (1, 1) gives 1.5 (on). That is OR, so **b = -0.5**.
S: b = -1.5 gives AND, and b = -2.5 never fires.

Q: Apply the perceptron learning rule once. Currently w = (0.5, -0.5), b = 0 and lr = 0.1. The training example is x = (1, 2) with label y = 1.
P: Compute z = w . x + b.
A: num -0.5
V: 0.5*1 + (-0.5)*2 + 0
P: So the output y_hat is 0. What is the error term y - y_hat?
A: num 1
P: Update the weights: w + lr x (y - y_hat) x x. Type the new weight vector.
A: list 0.6, -0.3
P: What is the new bias?
A: num 0.1
V: 0 + 0.1 * 1
H: Each weight moves by 0.1 x 1 x (its input).
S: z = 0.5 - 1 = -0.5, so y_hat = 0. The label is 1, so y - y_hat = 1.
S: w = (0.5 + 0.1x1, -0.5 + 0.1x2) = **(0.6, -0.3)**.
S: b = 0 + 0.1 = **0.1**. The weights have moved towards x, so z will be larger next time.

Q: A perceptron classifies a training example correctly. What does the learning rule do to the weights?
O: Increases them
O: Decreases them
O: Leaves them unchanged
A: mc C
H: What is y - y_hat when the prediction is right?
S: When the prediction is correct, y - y_hat = 0, so the update is zero: the weights are **left unchanged**. A perceptron learns only from its mistakes.

Q: How many adjustable parameters does a perceptron with 10 inputs have?
A: num 11
V: 10 + 1
H: One weight per input — and do not forget the bias.
S: 10 weights + 1 bias = **11** parameters.

Q: Why can a single perceptron not learn XOR?
O: It does not have enough training data
O: XOR is not linearly separable: no single straight line separates the 1s from the 0s
O: The learning rate is always too high
A: mc B
H: Where does a perceptron's decision boundary come from?
S: A perceptron's boundary is the straight line w . x + b = 0. The XOR classes lie on opposite diagonals, so **no single line can separate them**.
%% LESSON: Multi-layer perceptrons
# Multi-layer perceptrons

One neuron draws one line. To go further, connect neurons into a **network**: let some neurons feed their outputs into others. The result is the **multi-layer perceptron** (MLP), the basic architecture of deep learning.

## Layers

```
     INPUT            HIDDEN             OUTPUT
     LAYER            LAYER              LAYER

      x1 ------------ ( h1 ) ----\
          \        /              \
            \    /                  \
              X                      ( y_hat )
            /    \                  /
          /        \              /
      x2 ------------ ( h2 ) ----/

     the data        learned,           the prediction
                     intermediate
                     features
```

- The **input layer** is not really a layer of neurons — it just holds the feature values.
- A **hidden layer** is a row of neurons between input and output. "Hidden" because its values are neither given in the data nor directly observed as output: the network invents them.
- The **output layer** produces the prediction.

Each neuron in a layer is connected to every neuron in the previous layer, so these are called **fully connected** (or dense) layers. Information flows strictly forwards, from input to output — hence "feed-forward network".

## Solving XOR with three neurons

A single perceptron cannot compute XOR, but notice: "XOR" means "OR, but not AND". We already know how to build OR and AND. So use two hidden neurons for those, and an output neuron to combine them.

```
  h1 = OR(x1, x2):        w = (1, 1),   b = -0.5
  h2 = AND(x1, x2):       w = (1, 1),   b = -1.5
  output = h1 AND NOT h2: w = (1, -1),  b = -0.5    (inputs are h1 and h2)
```

**Worked example.** Trace all four inputs (step activation: 1 if z > 0):

```
  x1  x2  |  h1 (OR)  h2 (AND)  |  z_out = h1 - h2 - 0.5  |  output  | XOR
   0   0  |     0        0      |         -0.5            |    0     |   0
   0   1  |     1        0      |          0.5            |    1     |   1
   1   0  |     1        0      |          0.5            |    1     |   1
   1   1  |     1        1      |         -0.5            |    0     |   0
```

It works. Here is **why** it works, geometrically. The hidden layer does not just pass the data along — it **moves the points to new positions**. Plot the four inputs using their hidden values `(h1, h2)` as coordinates:

```
   original space (x1, x2)         hidden space (h1, h2)

     x2                              h2
    1 | x        o                  1 |            o   (1,1) -> class 0
      |                               |
    0 | o        x                  0 | o          x   both class-1 points
      +-------------- x1              +-------------- h1   land on (1, 0)
        0        1                      0          1

     not separable                  separable by one straight line!
```

In hidden space the two class-1 points coincide at `(1, 0)`, and a single line now splits the classes. **This is the central idea of deep learning: hidden layers transform the data into a representation in which the problem becomes easy.**

## Layers as matrix equations

Stack each neuron's weights as a row of a matrix `W`, and its biases into a vector `b`. Then a whole layer is one line, exactly as in Module 3:

```
  z = W x + b          all the weighted sums at once
  a = activation(z)    apply the activation to each entry
```

The output `a` of one layer becomes the input `x` of the next. A network with two hidden layers is the composite function

```
  y_hat = f3( f2( f1(x) ) )
```

## Counting parameters

A layer with `n_in` inputs and `n_out` neurons has a weight for every connection plus one bias per neuron:

```
  parameters = n_in x n_out + n_out
```

**Worked example.** A network with 2 inputs, 4 hidden neurons and 1 output — written 2-4-1:

```
  hidden layer:  2 x 4 + 4 = 12
  output layer:  4 x 1 + 1 =  5
  total                    = 17
```

Those 17 numbers are what training must find. Real networks have millions or billions, but they are counted the same way.

## Width and depth

- **Width** is the number of neurons in a layer. More neurons means more lines to draw, so more intricate boundaries.
- **Depth** is the number of layers. Each layer builds on the features computed by the one before, so deep networks learn a **hierarchy**: in image recognition, early layers detect edges, middle layers combine edges into shapes, later layers combine shapes into objects.

The **universal approximation theorem** states that an MLP with just one hidden layer can approximate any reasonable function as closely as you like — given enough neurons. In practice, several moderately sized layers usually achieve the same result far more efficiently than one enormous layer. That observation is the "deep" in deep learning.

## The missing piece

We chose the XOR weights by hand, using cleverness. For a network with a million weights that is impossible; they must be **learned** by gradient descent. But gradient descent needs gradients, and the step function's gradient is zero everywhere (and undefined at the jump) — it gives no hint of which way to adjust a weight. The step must be replaced with something smooth. That is the next lesson.

> Try it: in the Neural Network lab, train on XOR with 1 hidden unit (it cannot succeed), then 2, then 4. The background shows the boundary the network has learned.
%% PROBLEMS
Q: How many parameters does a 2-4-1 network have (2 inputs, 4 hidden neurons, 1 output)?
P: How many parameters are in the hidden layer (weights plus biases)?
A: num 12
V: 2*4 + 4
P: How many are in the output layer?
A: num 5
V: 4*1 + 1
P: What is the total?
A: num 17
V: (2*4 + 4) + (4*1 + 1)
H: parameters = n_in x n_out + n_out for each layer.
S: Hidden: 2x4 weights + 4 biases = 12. Output: 4x1 weights + 1 bias = 5.
S: Total = **17**. (The Neural Network lab shows this same count for its default network.)

Q: How many parameters does a 3-5-2 network have (3 inputs, 5 hidden neurons, 2 outputs)?
A: num 32
V: (3*5 + 5) + (5*2 + 2)
H: Hidden layer: 3x5 + 5. Output layer: 5x2 + 2.
S: Hidden: 15 + 5 = 20. Output: 10 + 2 = 12.
S: Total = **32**.

Q: Use the hand-built XOR network from the lesson (h1 = OR with w = (1, 1), b = -0.5; h2 = AND with w = (1, 1), b = -1.5; output with w = (1, -1), b = -0.5; step activation). Trace the input (1, 1).
P: What is h1?
A: num 1
P: What is h2?
A: num 1
P: Compute z_out = h1 - h2 - 0.5.
A: num -0.5
V: 1*1 + (-1)*1 - 0.5
P: What is the final output?
A: num 0
H: h1: z = 1 + 1 - 0.5 = 1.5. h2: z = 1 + 1 - 1.5 = 0.5. Both fire.
S: h1 = step(1.5) = 1 and h2 = step(0.5) = 1.
S: z_out = 1 - 1 - 0.5 = -0.5, so the output is **0** — correct, since XOR(1, 1) = 0.

Q: Using the same XOR network, what is the output for the input (1, 0)?
A: num 1
H: h1 = step(0.5) = 1, h2 = step(-0.5) = 0.
S: h1 = step(1 + 0 - 0.5) = 1. h2 = step(1 + 0 - 1.5) = step(-0.5) = 0.
S: z_out = 1 - 0 - 0.5 = 0.5 > 0, so the output is **1** — correct, since XOR(1, 0) = 1.

Q: A fully connected layer takes 3 inputs and has 5 neurons. What is the shape of its weight matrix W in z = Wx + b? Give rows then columns.
A: list 5, 3
H: Each row holds one neuron's weights; each neuron has one weight per input.
S: One row per neuron (5) and one column per input (3): a **5 x 3** matrix. Multiplying it by a 3-vector gives a 5-vector, one value per neuron.

Q: What is the role of a hidden layer?
O: To store the training labels
O: To transform the inputs into a new representation in which the problem is easier to solve
O: To make the network run faster
A: mc B
H: Think about what the hidden layer did to the four XOR points.
S: The hidden layer **re-represents the data**: for XOR it moved the points so that one straight line could separate the classes.

Q: Why can the step function not be used when training a network by gradient descent?
O: Because it outputs only 0 and 1
O: Because its gradient is zero everywhere (and undefined at the jump), so it gives no direction in which to adjust the weights
O: Because it is too slow to compute
A: mc B
H: Gradient descent multiplies by the slope of each function in the chain. What is the slope of a flat line?
S: The step function is flat on both sides of its jump, so **its gradient is zero and nothing can be learned through it**. A smooth activation is needed.
