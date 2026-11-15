%% CHAPTER: Forward propagation and backpropagation
%% LABS: backprop
%% LESSON: Forward propagation
# Forward propagation

A neural network makes a prediction by passing numbers through its layers from input to output. This is **forward propagation** (or the forward pass). There is no new mathematics in it — only weighted sums and activations, repeated — but tracing one by hand is the best way to see that a network is not magic. It is arithmetic, organised.

## The recipe for one layer

Every layer does the same two things:

```
  1.  z = W x + b          weighted sums (one per neuron)
  2.  a = activation(z)    squash each one
```

`z` is called the **pre-activation** and `a` the **activation** (the layer's output). The output `a` of one layer is the input of the next.

## The whole pass

```
  x  -->  [ layer 1 ]  -->  a1  -->  [ layer 2 ]  -->  a2 = y_hat --> loss

          z1 = W1 x + b1              z2 = W2 a1 + b2           compare
          a1 = act(z1)                a2 = act(z2)              with y
```

The network is a composite function, evaluated from the inside out.

## The network we will use

Throughout this chapter we use one small network: 2 inputs, 2 hidden neurons and 1 output, all with sigmoid activations. It is the network in the Backpropagation Stepper lab, with the same starting weights, so you can check every number below on screen.

```
               w11 = 0.5
   x1 ---------------------> ( h1 ) ---- v1 = 0.8 ---\
      \                   /   b1 = 0.1                \
        \ w21 = -0.4    /                              \
          \           /                                 ( y_hat )  c = 0.2
          /           \                                /
        / w12 = -0.6    \                             /
      /                   \   b2 = -0.1              /
   x2 ---------------------> ( h2 ) ---- v2 = -0.5 -/
               w22 = 0.7
```

`w11` is the weight into hidden neuron 1 from input 1; `w12` is into hidden neuron 1 from input 2; and so on. `v1` and `v2` connect the hidden neurons to the output, and `c` is the output's bias.

## A complete forward pass by hand

**Worked example.** The input is `x = (1, 0)` and the target is `y = 1` (one row of the XOR table).

```
  HIDDEN NEURON 1
    z_h1 = w11 x1 + w12 x2 + b1 = 0.5(1) + (-0.6)(0) + 0.1 = 0.6
    h1   = sigma(0.6) = 0.6457

  HIDDEN NEURON 2
    z_h2 = w21 x1 + w22 x2 + b2 = (-0.4)(1) + 0.7(0) - 0.1 = -0.5
    h2   = sigma(-0.5) = 0.3775

  OUTPUT NEURON
    z_out = v1 h1 + v2 h2 + c
          = 0.8(0.6457) + (-0.5)(0.3775) + 0.2 = 0.5278
    y_hat = sigma(0.5278) = 0.6290

  LOSS
    L = (1/2)(y_hat - y)^2 = (1/2)(0.6290 - 1)^2 = 0.0688
```

The network says 0.629 where the answer should be 1. Not terrible, not good. The loss puts a number on "how wrong": 0.0688. (The factor of one half is a convenience — it cancels the 2 that appears when we differentiate.)

## The same pass in matrix form

Written with the tools of Module 3, the hidden layer is one line:

```
       W1          x       b1         z1
  [  0.5  -0.6 ] [ 1 ]   [  0.1 ]   [  0.6 ]
  [ -0.4   0.7 ] [ 0 ] + [ -0.1 ] = [ -0.5 ]
```

Each **row** of `W1` holds the weights of one hidden neuron. This is why neural-network code is written as matrix operations: one multiplication computes a whole layer, and specialised hardware (GPUs) can do such multiplications at extraordinary speed.

## Shapes

For a layer with `n_in` inputs and `n_out` neurons, `W` has `n_out` rows and `n_in` columns, and `b` has `n_out` entries. In a 4-3-2 network, `W1` is 3 x 4 and `W2` is 2 x 3. Tracking shapes is the quickest way to catch mistakes.

## Different activations, same procedure

Nothing changes if the hidden layer uses ReLU and the output is linear (as for regression) — only the squashing step differs.

**Worked example.** Input `x = (1, 2)`. Hidden layer: `W1 = [ 1 -1 ; 0.5 0.5 ]`, `b1 = (0, -1)`, ReLU. Output: weights `(2, 4)`, bias `1`, no activation.

```
  z1 = ( 1x1 - 1x2 + 0,   0.5x1 + 0.5x2 - 1 ) = ( -1, 0.5 )
  a1 = ReLU(z1) = ( 0, 0.5 )
  y_hat = 2x0 + 4x0.5 + 1 = 3
```

The first hidden neuron was switched off by ReLU and contributed nothing.

## Keep everything you computed

During training, the forward pass does one more job: it **stores** every intermediate value — each `z` and each `a` — because the backward pass needs them. The derivative of the sigmoid at a neuron, for instance, is `a(1 - a)`, which requires knowing `a`. This stored record is sometimes called the **cache** or the trace.

## Forward pass for a batch

In practice many examples are pushed through at once: stack the input vectors as the rows of a matrix and the same matrix multiplications handle them all together. The loss is then the average over the batch.

## What comes next

The forward pass tells us the loss. It does not tell us how to **reduce** it. For that we need to know how the loss would change if each of the nine weights and biases were nudged — nine partial derivatives. Computing them efficiently is the job of backpropagation.

> Try it: open the Backpropagation Stepper (press 1) and press the right arrow. Steps 1 to 7 are exactly the calculation above.
%% PROBLEMS
Q: A hidden neuron has weights (0.5, -0.6) and bias 0.1. The input is x = (1, 0). What is its pre-activation z?
A: num 0.6
V: 0.5*1 + (-0.6)*0 + 0.1
H: z = w . x + b.
S: z = 0.5(1) + (-0.6)(0) + 0.1 = **0.6**.

Q: The hidden activations are h1 = 0.646 and h2 = 0.378. The output neuron has weights v = (0.8, -0.5) and bias c = 0.2. What is z_out, to 2 decimal places?
A: num 0.53 ~0.006
V: 0.8*0.646 + (-0.5)*0.378 + 0.2
H: z_out = v1 h1 + v2 h2 + c.
S: z_out = 0.8(0.646) - 0.5(0.378) + 0.2 = 0.5168 - 0.189 + 0.2 = 0.5278, which is **0.53**.

Q: A network predicts y_hat = 0.6 when the target is y = 1. Using L = (1/2)(y_hat - y)^2, what is the loss?
A: num 0.08
V: 0.5 * (0.6 - 1)^2
H: The error is -0.4. Square it, then halve.
S: (0.6 - 1)^2 = 0.16, and half of that is **0.08**.

Q: Trace a forward pass through a ReLU network. Input x = (2, 1). Hidden layer: W1 = [ 1 -3 ; 2 1 ], b1 = (0, -1), ReLU activation. Output: weights (3, 2), bias 0.5, no activation.
P: Compute the hidden pre-activations z1. Type both values.
A: list -1, 4
P: Apply ReLU. Type both hidden activations.
A: list 0, 4
P: Compute the output y_hat.
A: num 8.5
V: 3*relu(1*2 - 3*1 + 0) + 2*relu(2*2 + 1*1 - 1) + 0.5
H: z1 = (1x2 - 3x1 + 0, 2x2 + 1x1 - 1). Then y_hat = 3 a1 + 2 a2 + 0.5.
S: z1 = (2 - 3, 4 + 1 - 1) = (-1, 4).
S: a1 = ReLU(z1) = (0, 4).
S: y_hat = 3(0) + 2(4) + 0.5 = **8.5**.

Q: In a 4-3-2 network (4 inputs, 3 hidden neurons, 2 outputs), what is the shape of the first weight matrix W1? Give rows then columns.
A: list 3, 4
H: Rows = neurons in the layer; columns = inputs to the layer.
S: The hidden layer has 3 neurons, each with 4 input weights: W1 is **3 x 4**.

Q: In what order are a layer's two operations performed during the forward pass?
O: Activation first, then the weighted sum
O: Weighted sum first, then the activation
O: They are performed at the same time on different inputs
A: mc B
H: The activation is applied to z. Where does z come from?
S: First z = Wx + b, then a = activation(z): **weighted sum, then activation**.

Q: Why does the forward pass store every intermediate z and a during training?
O: To save memory
O: Because the backward pass needs them to compute the gradients
O: So the predictions can be printed
A: mc B
H: For example, the sigmoid's derivative is a(1 - a).
S: Each local derivative in the chain rule depends on values from the forward pass, so **backpropagation reuses them** rather than recomputing.
%% LESSON: Backpropagation: the chain rule through layers
# Backpropagation: the chain rule through layers

The forward pass ended with a loss of 0.0688. Training means changing the nine weights and biases to make that number smaller. To use gradient descent we need, for every parameter, the answer to: **if I nudge this, how much does the loss change?** Backpropagation computes all of those answers in a single sweep backwards through the network. It is the algorithm that makes deep learning possible — and it is nothing more than the chain rule from Module 2, applied carefully.

## The chain of dependencies

Follow how the weight `v1` influences the loss:

```
  v1  --->  z_out  --->  y_hat  --->  L

  z_out = v1 h1 + v2 h2 + c   y_hat = sigma(z_out)   L = (1/2)(y_hat - y)^2
```

Three links, so the chain rule has three factors:

```
   dL       dL        d y_hat      d z_out
  ---- =  -------  x  -------  x  -------
  dv1     d y_hat     d z_out       dv1
```

Each factor is easy on its own:

```
  dL / d y_hat      = y_hat - y          (power rule on the squared error)
  d y_hat / d z_out = y_hat (1 - y_hat)  (the sigmoid's derivative)
  d z_out / d v1    = h1                 (z_out is linear in v1)
```

## The error signal delta

The first two factors do not depend on which output weight we are asking about, so compute them once and give the product a name:

```
  delta_out = dL / d z_out = (y_hat - y) x y_hat (1 - y_hat)
```

`delta` is the **error signal** at a neuron: how much the loss would change if that neuron's pre-activation `z` were nudged. With it, every gradient for the output neuron is immediate:

```
  dL/dv1 = delta_out x h1     dL/dv2 = delta_out x h2    dL/dc = delta_out
```

The pattern to remember: **the gradient of a weight = the delta of the neuron it feeds into x the value that flowed along that weight.**

## Passing the error backwards

A hidden neuron influences the loss only through the output neuron. So its error signal is the output's delta, sent **back along the connecting weight**, then multiplied by the hidden neuron's own activation slope:

```
  delta_h1 = delta_out x v1 x h1 (1 - h1)

             \_________/   \___________/
           error arriving   slope of h1's
           back along v1    own sigmoid
```

And the same weight-gradient pattern applies one layer down:

```
  dL/dw11 = delta_h1 x x1     dL/dw12 = delta_h1 x x2    dL/db1 = delta_h1
```

## The complete backward pass by hand

**Worked example.** Continue from the forward pass in the previous lesson: `x = (1, 0)`, `y = 1`, `h1 = 0.6457`, `h2 = 0.3775`, `y_hat = 0.6290`.

```
  OUTPUT ERROR
    dL/dy_hat = 0.6290 - 1                      = -0.3710
    delta_out = -0.3710 x 0.6290 x 0.3710       = -0.0866

  OUTPUT WEIGHTS
    dL/dv1 = -0.0866 x 0.6457                   = -0.0559
    dL/dv2 = -0.0866 x 0.3775                   = -0.0327
    dL/dc  =                                      -0.0866

  HIDDEN ERRORS
    delta_h1 = -0.0866 x 0.8 x 0.6457 x 0.3543     = -0.0158
    delta_h2 = -0.0866 x (-0.5) x 0.3775 x 0.6225  = +0.0102

  HIDDEN WEIGHTS
    dL/dw11 = -0.0158 x 1 = -0.0158        dL/dw12 = -0.0158 x 0 = 0
    dL/dw21 = +0.0102 x 1 = +0.0102        dL/dw22 = +0.0102 x 0 = 0
    dL/db1  = -0.0158                      dL/db2  = +0.0102
```

Read what the signs say. `dL/dv1` is negative: **increasing** `v1` would reduce the loss — sensible, because the output is too low and `h1` is positive. `delta_h2` is positive because `h2` feeds the output through a **negative** weight: to raise the output, `h2` should be **lower**. And the two weights attached to `x2 = 0` get zero gradient: an input of zero had no influence, so it receives no blame.

## The update

Now take one step of gradient descent on all nine parameters at once, with `lr = 0.5`:

```
  v1:   0.8    - 0.5 x (-0.0559) =  0.8280
  v2:  -0.5    - 0.5 x (-0.0327) = -0.4837
  c:    0.2    - 0.5 x (-0.0866) =  0.2433
  w11:  0.5    - 0.5 x (-0.0158) =  0.5079
  w21: -0.4    - 0.5 x (+0.0102) = -0.4051
  b1:   0.1    - 0.5 x (-0.0158) =  0.1079
  b2:  -0.1    - 0.5 x (+0.0102) = -0.1051
  (w12 and w22 do not change)
```

Run the forward pass again with the new values: the prediction rises from 0.6290 to 0.6455 and the loss falls from 0.0688 to 0.0628. One small step in the right direction. Training is this, repeated thousands of times over all the examples.

## The general algorithm

For a network of any depth the same four steps apply:

```
  1. FORWARD    compute and store every z and a, and the loss

  2. OUTPUT     delta at the output layer
                = (gradient of the loss) x (activation slope)

  3. BACKWARD   for each earlier layer, in reverse order:
                delta = (W_next transposed x delta_next) x (act. slope)

  4. GRADIENTS  for every layer:
                dL/dW = delta x (the layer's input, transposed)
                dL/db = delta
```

Step 3 is where the **transpose** from Module 3 appears: the forward pass multiplies by `W`; the backward pass sends errors back along the same connections by multiplying by `W` transposed.

## Why it is efficient

The naive way to find nine gradients is to nudge each parameter in turn and re-run the forward pass: ten passes for nine parameters, a billion and one for a billion. Backpropagation gets **every** gradient from one forward pass and one backward pass, because each delta is computed once and reused by everything upstream of it. That saving is the reason networks with billions of weights can be trained at all.

## A convenient simplification

When a sigmoid output is paired with **cross-entropy** loss (or softmax with categorical cross-entropy), the slope of the activation cancels with part of the loss's derivative, leaving simply

```
  delta_out = y_hat - y
```

This is the form used by the capstone neural network in Module 6.

## Vanishing gradients, seen in the formula

Each step backwards multiplies by an activation slope. For sigmoid that slope is at most 0.25, so deltas shrink layer by layer; for ReLU it is 1 for active neurons, so they do not. And a ReLU neuron whose `z` is negative has slope 0: its delta is zero and nothing passes back through it.

## Checking the calculus

Hand-derived gradients are easy to get wrong, so always test them against the finite-difference estimate from Module 2:

```
  dL/dw is approximately ( L(w + h) - L(w - h) ) / (2h)       for a tiny h
```

This course's test-suite does exactly that for every model, including the network in this lesson.

> Try it: in the Backpropagation Stepper, steps 8 to 15 show these calculations for the current weights. Press `t` to train for 500 epochs, then step through again and see how small the deltas have become.
%% PROBLEMS
Q: Work through backpropagation for a small sigmoid network with loss L = (1/2)(y_hat - y)^2. The forward pass gave: input x1 = 3, hidden activation h1 = 0.5, output y_hat = 0.8. The target is y = 1 and the weight from h1 to the output is v1 = 2.
P: Step 1. What is dL/dy_hat = y_hat - y?
A: num -0.2
V: 0.8 - 1
P: Step 2. What is delta_out = (y_hat - y) x y_hat x (1 - y_hat)?
A: num -0.032
V: (0.8 - 1) * 0.8 * (1 - 0.8)
P: Step 3. What is dL/dv1 = delta_out x h1?
A: num -0.016
V: (0.8 - 1) * 0.8 * (1 - 0.8) * 0.5
P: Step 4. What is delta_h1 = delta_out x v1 x h1 x (1 - h1)?
A: num -0.016
V: (0.8 - 1) * 0.8 * (1 - 0.8) * 2 * 0.5 * (1 - 0.5)
P: Step 5. What is dL/dw11 = delta_h1 x x1?
A: num -0.048
V: (0.8 - 1) * 0.8 * (1 - 0.8) * 2 * 0.5 * (1 - 0.5) * 3
H: Each step multiplies the previous result by one more local factor. The sigmoid slope is a(1 - a).
S: dL/dy_hat = 0.8 - 1 = -0.2.
S: delta_out = -0.2 x 0.8 x 0.2 = -0.032.
S: dL/dv1 = -0.032 x 0.5 = -0.016.
S: delta_h1 = -0.032 x 2 x 0.5 x 0.5 = -0.016.
S: dL/dw11 = -0.016 x 3 = **-0.048**.
S: Every gradient is negative: raising these weights would raise the output towards the target.

Q: Following on, the weight w11 is currently 0.4, its gradient is -0.048 and the learning rate is 0.5. What is w11 after the update?
A: num 0.424
V: 0.4 - 0.5 * (-0.048)
H: w_new = w - lr x gradient.
S: w11 = 0.4 - 0.5 x (-0.048) = 0.4 + 0.024 = **0.424**.

Q: A weight connects an input whose value is 0 to a hidden neuron with delta = 0.37. What is the gradient of the loss with respect to that weight?
A: num 0
V: 0.37 * 0
H: gradient = delta x (the value that flowed along the weight).
S: Gradient = 0.37 x 0 = **0**. A weight that carried no signal had no effect on the output, so it gets no blame and is not updated.

Q: A network uses a sigmoid output with cross-entropy loss. It predicts y_hat = 0.7 for an example whose label is y = 1. What is delta_out?
A: num -0.3
V: 0.7 - 1
H: With sigmoid + cross-entropy the output error simplifies to y_hat - y.
S: delta_out = y_hat - y = 0.7 - 1 = **-0.3**.

Q: A hidden ReLU neuron had pre-activation z = -1.2 in the forward pass. The error arriving back at it from the next layer is 0.5. What is the neuron's delta?
A: num 0
H: delta = (error arriving) x (activation slope). What is ReLU's slope for negative z?
S: ReLU's slope is 0 when z < 0, so delta = 0.5 x 0 = **0**. The neuron was switched off, so no gradient passes through it.

Q: Use the central finite-difference formula to check a gradient. For L(w) = w^2 at w = 3 with h = 0.01, compute (L(w + h) - L(w - h)) / (2h).
A: num 6
V: (3.01^2 - 2.99^2) / (2 * 0.01)
H: 3.01^2 = 9.0601 and 2.99^2 = 8.9401.
S: (9.0601 - 8.9401) / 0.02 = 0.12 / 0.02 = **6**.
S: The exact derivative is 2w = 6: the numerical check agrees.

Q: What is backpropagation, in one sentence?
O: A way of choosing the number of layers
O: The chain rule applied from the output back towards the input, reusing intermediate results so that all gradients are obtained from one backward pass
O: A method of generating random starting weights
A: mc B
H: It answers "how does the loss change if I nudge each weight?" for every weight at once.
S: Backpropagation is **the chain rule organised efficiently**: each neuron's error signal is computed once and reused by all the weights that feed it.

Q: A network has 1,000,000 parameters. Roughly how many forward and backward passes does backpropagation need to compute all 1,000,000 gradients for one example?
O: One forward pass and one backward pass
O: About 1,000 of each
O: About 1,000,000 of each
A: mc A
H: This is the reason backpropagation was a breakthrough.
S: **One forward and one backward pass**, however many parameters there are — compared with a million and one forward passes for the nudge-each-weight approach.
