%% CHAPTER: Optimizers and regularization
%% LABS: optimizers
%% LESSON: Optimizers: SGD, Momentum and Adam
# Optimizers: SGD, Momentum and Adam

Backpropagation tells us the gradient. The **optimizer** decides what to do with it — how to turn "the slope here is this" into "move the weights by that". Plain gradient descent is the simplest choice but far from the best. This lesson explains its weakness and the two improvements used in nearly all modern training: **momentum** and **Adam**.

## Plain gradient descent, and its stochastic version

```
  theta  <-  theta - lr x g
```

Here `theta` stands for any parameter and `g` for its gradient. Computing `g` on the entire training set is accurate but slow, so in practice the gradient is estimated from a small random **mini-batch**. That is **stochastic gradient descent (SGD)**: each step is a little noisy, but there are many more steps per pass through the data, and the noise can even help by shaking the weights out of poor spots.

## The trouble with ravines

Loss surfaces are rarely round bowls. Typically they curve sharply in some directions and gently in others — a long, narrow **ravine**.

```
        steep walls
     \                                                    /
      \    .                                             /
       \  / \    . _                                    /
        \/   \  /   ' - . _                            /
         \    \/           ' - . _      * minimum     /
          '-._____________________________________.-'

      SGD: bounces from wall to wall, creeping slowly along the floor
```

The gradient points mostly **across** the ravine (the steep direction), hardly at all along it. So SGD zig-zags between the walls while making slow progress towards the minimum. Raising the learning rate to speed up the gentle direction makes the steep direction overshoot and blow up.

There is a hard limit. For a direction with curvature `k` (so the loss looks like `(1/2) k x^2` along it), SGD is only stable when

```
  lr < 2 / k
```

The steepest direction sets the speed limit for everyone.

## Momentum

Give the optimizer a memory. Instead of stepping along the current gradient, keep a running **velocity** `v` that accumulates past gradients, like a heavy ball rolling downhill:

```
  v      <-  beta x v + g
  theta  <-  theta - lr x v
```

`beta` (typically 0.9) is how much of the old velocity is kept each step.

- Across the ravine, successive gradients point in **opposite** directions and largely **cancel** in the velocity.
- Along the ravine, successive gradients point the **same** way and **add up**, so the ball accelerates.

**Worked example.** Take `beta = 0.9`, `lr = 0.1`, start at `theta = 0` with `v = 0`, and suppose the gradient is 1 on every step.

```
  step 1:   v = 0.9 x 0   + 1 = 1      theta = 0     - 0.1 x 1    = -0.1
  step 2:   v = 0.9 x 1   + 1 = 1.9    theta = -0.1  - 0.1 x 1.9  = -0.29
  step 3:   v = 0.9 x 1.9 + 1 = 2.71   theta = -0.29 - 0.1 x 2.71 = -0.561
```

The steps grow: 0.1, 0.19, 0.271, ... With a constant gradient the velocity levels off at `g / (1 - beta) = 1 / 0.1 = 10` — ten times the plain SGD step. Now suppose instead the gradient flips sign: `+1` then `-1`. After the first step `v = 1`; after the second `v = 0.9 x 1 - 1 = -0.1`. The oscillation has almost cancelled itself.

The cost of momentum is that the ball can **overshoot** the minimum and has to roll back.

## Adam: a learning rate for every parameter

Different parameters often need different step sizes. **Adam** (adaptive moment estimation) keeps two running averages for each parameter:

```
  m  <-  beta1 x m + (1 - beta1) x g          average gradient (momentum)
  s  <-  beta2 x s + (1 - beta2) x g^2        average SQUARED gradient
```

Typical values are `beta1 = 0.9` and `beta2 = 0.999`. Both averages start at zero, which biases them towards zero early on, so they are corrected:

```
  m_hat = m / (1 - beta1^t)   s_hat = s / (1 - beta2^t)  (t = step number)
```

Then the update divides the average gradient by the typical gradient **size**:

```
  theta  <-  theta - lr x m_hat / ( sqrt(s_hat) + eps )
```

`eps` is a tiny number (such as 0.00000001) that prevents division by zero.

What does dividing by `sqrt(s_hat)` achieve? A parameter whose gradients are consistently large takes proportionally smaller steps; one whose gradients are tiny takes proportionally larger ones. Each parameter's step is normalised to roughly `lr`, **whatever the scale of its gradient**.

**Worked example.** The very first Adam step, with gradient `g`:

```
  m = 0.1 g                ->   m_hat = 0.1 g / (1 - 0.9)     = g
  s = 0.001 g^2            ->   s_hat = 0.001 g^2 / (0.001)   = g^2

  step = lr x g / sqrt(g^2) = lr x g / |g| = lr      (downhill)
```

Whether the gradient is 0.001 or 500, the first step has size `lr`. In a ravine, the steep direction and the gentle direction both move at a similar, sensible speed — no zig-zag, no crawling.

## Comparing them

```
            memory           strengths                watch out for
  SGD       none             simple, well understood  ravines; needs a
                                                      well-tuned lr
  Momentum  velocity v       fast along valleys,      can overshoot
                             damps oscillations
  Adam      m and s          robust default; adapts   can generalise a
                             step size per parameter  little worse than
                                                      well-tuned SGD
```

A typical starting point is Adam with `lr = 0.001`.

## Learning-rate schedules

It often helps to start with larger steps and shrink them as training progresses — bold moves early, fine adjustments later. A rule for changing the learning rate over time is called a **schedule** (for example, halving it every few epochs).

> Try it: the Optimizer Race lab (press 1) runs all three from the same start on a ravine. Watch SGD zig-zag. Then raise the learning rate past 0.1 — the stability limit `2 / 20` for that landscape — and watch SGD explode while Adam carries on.
%% PROBLEMS
Q: Plain SGD: a parameter is theta = 2, its gradient is 0.5 and the learning rate is 0.1. What is theta after one step?
A: num 1.95
V: 2 - 0.1 * 0.5
H: theta - lr x g.
S: theta = 2 - 0.1 x 0.5 = **1.95**.

Q: Momentum with beta = 0.9 and lr = 0.1. Start with theta = 0 and v = 0. The gradient is 1 on both of the first two steps.
P: After step 1, what is the velocity v?
A: num 1
V: 0.9*0 + 1
P: After step 1, what is theta?
A: num -0.1
V: 0 - 0.1 * 1
P: After step 2, what is the velocity v?
A: num 1.9
V: 0.9*1 + 1
P: After step 2, what is theta?
A: num -0.29
V: -0.1 - 0.1 * 1.9
H: v = beta x v + g, then theta = theta - lr x v.
S: Step 1: v = 0 + 1 = 1; theta = 0 - 0.1 x 1 = -0.1.
S: Step 2: v = 0.9 x 1 + 1 = 1.9; theta = -0.1 - 0.1 x 1.9 = **-0.29**.
S: The second step (0.19) was nearly twice the first (0.1): the ball is accelerating.

Q: With momentum beta = 0.9 and a constant gradient of 1, what value does the velocity v settle at after many steps?
A: num 10
V: 1 / (1 - 0.9)
H: At the steady state v = beta x v + g. Solve for v.
S: v = 0.9v + 1 gives 0.1v = 1, so v = **10**. Momentum amplifies a consistent gradient by a factor of 1 / (1 - beta).

Q: Momentum with beta = 0.9, starting from v = 0. The gradient is +1 on the first step and -1 on the second (the optimizer is bouncing across a ravine). What is v after the second step?
A: num -0.1
V: 0.9 * (0.9*0 + 1) + (-1)
H: After step 1, v = 1. Then v = 0.9 x 1 + (-1).
S: Step 1: v = 1. Step 2: v = 0.9 x 1 - 1 = **-0.1**.
S: The opposing gradients have almost cancelled: momentum damps the zig-zag.

Q: Adam with beta1 = 0.9 starts with m = 0. The first gradient is g = 2.
P: What is m after the update m = beta1 x m + (1 - beta1) x g?
A: num 0.2
V: 0.9*0 + (1 - 0.9)*2
P: What is the bias-corrected value m_hat = m / (1 - beta1^1)?
A: num 2
V: (0.9*0 + (1 - 0.9)*2) / (1 - 0.9)
H: 1 - 0.9 = 0.1.
S: m = 0 + 0.1 x 2 = 0.2.
S: m_hat = 0.2 / 0.1 = **2** — the bias correction recovers the actual gradient on the first step.

Q: On its very first step, Adam with lr = 0.01 receives a gradient of 500 for some parameter. Approximately how far does that parameter move?
A: num 0.01 ~0.0005
H: On the first step, m_hat = g and sqrt(s_hat) = |g|.
S: step = lr x g / |g| = lr = **0.01**.
S: Adam normalises away the gradient's scale: a gradient of 500 and a gradient of 0.005 both produce a first step of about lr.

Q: A loss surface curves along one direction like (1/2) x 20 x y^2 (curvature 20). What is the largest learning rate below which plain SGD stays stable in that direction?
A: num 0.1
V: 2 / 20
H: The stability condition is lr < 2 / curvature.
S: lr must be below 2 / 20 = **0.1**. Above that, each step overshoots by more than it started with and the iterates grow without limit.

Q: On a long narrow ravine, plain SGD zig-zags between the walls. Why does momentum help?
O: It makes every step smaller
O: Gradients across the ravine alternate in sign and cancel in the velocity, while gradients along it accumulate
O: It removes the need for a learning rate
A: mc B
H: Think about what a running sum does to a sequence like +1, -1, +1, -1 compared with +1, +1, +1, +1.
S: **The oscillating component cancels and the consistent component builds up**, so the path straightens out and speeds up along the valley floor.
%% LESSON: Regularization: L2 weight decay and dropout
# Regularization: L2 weight decay and dropout

A neural network with thousands of weights can memorise its training set — the overfitting problem from Module 4, in its most extreme form. **Regularization** is the name for any technique that deliberately makes it harder for a model to memorise, so that it is pushed towards learning the general pattern instead. This lesson covers the two most important: **L2 weight decay** and **dropout**.

## The symptom

```
   loss
     |  \
     |   \ .
     |    \  ' .                        . - '   validation loss
     |     \     ' - . _  _ . - ' ' '
     |      '.
     |        ' - . _
     |               ' ' - - . . _ _ _ _    training loss
     +----------------|------------------------ epochs
                      |
               overfitting starts here
```

Training loss keeps falling, but validation loss turns and climbs: the model is fitting noise.

## Why large weights are suspicious

A model that overfits usually does so with **large weights**. To thread a boundary around individual noisy points, it needs sharp bends and steep slopes, and those require big numbers. A model with small weights changes its output gently as the input changes — a smoother, simpler function. So: discourage large weights.

## L2 regularization

Add a penalty to the loss that grows with the size of the weights:

```
  total loss  =  data loss  +  (lambda / 2) x ( sum of all w^2 )
```

The sum of squared weights is the squared L2 norm from Module 3. `lambda` is a hyperparameter setting how strongly to penalise: `lambda = 0` means no regularization, and larger values force smaller weights. The model must now strike a balance: fit the data, but do not use bigger weights than the fit is worth. (Biases are normally left out of the penalty.)

**Worked example.** A model has weights `w = (3, -4)`, a data loss of 0.5, and `lambda = 0.1`.

```
  sum of w^2  = 9 + 16 = 25
  penalty     = (0.1 / 2) x 25 = 1.25
  total loss  = 0.5 + 1.25 = 1.75
```

## Why it is called weight decay

Differentiate the penalty `(lambda / 2) w^2` with respect to `w` and you get `lambda x w`. So every weight's gradient gains an extra term:

```
  gradient  =  dL_data/dw  +  lambda x w
```

Substitute into the update rule and rearrange:

```
  w  <-  w - lr x ( g + lambda x w )
      =  (1 - lr x lambda) x w  -  lr x g
```

Before the usual gradient step, each weight is multiplied by `(1 - lr x lambda)` — a number slightly less than 1. **Every step shrinks every weight a little towards zero.** That is "weight decay". Only weights that the data genuinely needs can resist the pull.

**Worked example.** With `w = 2`, data gradient `g = 0.2`, `lambda = 0.1` and `lr = 0.5`:

```
  gradient = 0.2 + 0.1 x 2 = 0.4
  w = 2 - 0.5 x 0.4 = 1.8
```

Without the penalty the weight would have been 1.9.

## L1 regularization, briefly

Penalising the sum of **absolute** values instead (the L1 norm) has a different effect: it drives many weights to **exactly zero**, effectively switching off unhelpful inputs. L2 shrinks all weights smoothly; L1 selects features.

## Dropout

Dropout is stranger and remarkably effective. During training, on each forward pass, **each hidden neuron is switched off at random** with probability `p` (commonly between 0.2 and 0.5).

```
   full network                      one training step with dropout

   o     o     o                     o     X     o
     \ / | \ /                         \       /
   o --- o --- o                     o --- o     X
     / \ | / \                         /   |
   o     o     o                     X     o     o

                                     X = dropped for this step only
```

A different random set is dropped every time, so the network cannot rely on any particular neuron being present.

## Why dropout works

- **No co-adaptation.** Without dropout, neurons can form fragile partnerships in which one corrects another's quirks — a way of memorising. If any partner might vanish, each neuron must learn something useful on its own.
- **An ensemble in disguise.** Every dropout pattern is a different, thinner network. Training with dropout trains a vast number of these networks that share weights; using the full network afterwards behaves like averaging their predictions, and averages of many models generalise better than any single one.

## Keeping the scale right: inverted dropout

If half the neurons are silenced, the next layer receives about half the usual signal. To compensate, the surviving activations are **scaled up** by `1 / (1 - p)` during training:

```
  keep probability = 1 - p
  each surviving activation is multiplied by 1 / (1 - p)
```

**Worked example.** With `p = 0.5`, a layer's activations `(0.8, 0.2, 0.6, 0.4)` might become `(1.6, 0, 1.2, 0)`: two neurons dropped, two survivors doubled. On average the total signal is unchanged.

## Dropout is for training only

At **test time dropout is switched off**: every neuron is used, with no scaling needed (that is the benefit of the "inverted" form). Forgetting to turn dropout off when making predictions is a classic bug — the predictions become randomly noisy.

Expect the **training** loss to be higher and bumpier with dropout on: the network is being handicapped. What matters is the validation loss.

## Other regularizers

- **Early stopping**: stop training when the validation loss stops improving.
- **More data**, or **data augmentation** (creating varied copies of the training examples, such as flipped or shifted images).
- **A smaller network**: fewer parameters to memorise with.

## How much is enough?

```
  too little regularization    overfitting: training good, validation poor
  about right                  both good
  too much regularization      underfitting: the model cannot even fit the
                               training data
```

`lambda` and the dropout rate are hyperparameters, tuned on the validation set.

> Try it: in the Neural Network lab, train on the Circles or Moons data with 16 hidden units, then turn up L2 weight decay or dropout and compare the training and test accuracy curves.
%% PROBLEMS
Q: A model has weights w = (3, -4), a data loss of 0.5 and L2 strength lambda = 0.1. Find the total loss = data loss + (lambda / 2) x sum of w^2.
P: What is the sum of the squared weights?
A: num 25
V: 3^2 + (-4)^2
P: What is the penalty term (lambda / 2) x 25?
A: num 1.25
V: (0.1 / 2) * 25
P: What is the total loss?
A: num 1.75
V: 0.5 + (0.1 / 2) * (3^2 + (-4)^2)
H: Square each weight, add, multiply by lambda / 2, then add the data loss.
S: Sum of squares = 9 + 16 = 25.
S: Penalty = 0.05 x 25 = 1.25.
S: Total loss = 0.5 + 1.25 = **1.75**.

Q: With L2 regularization, a weight w = 2 has a data gradient of 0.2 and lambda = 0.1. Take one step with lr = 0.5.
P: What is the full gradient, data gradient + lambda x w?
A: num 0.4
V: 0.2 + 0.1 * 2
P: What is the new weight?
A: num 1.8
V: 2 - 0.5 * (0.2 + 0.1 * 2)
H: The penalty adds lambda x w to the gradient.
S: Gradient = 0.2 + 0.1 x 2 = 0.4.
S: w = 2 - 0.5 x 0.4 = **1.8**. (Without the penalty it would have been 1.9.)

Q: With lr = 0.1 and lambda = 0.01, by what factor is each weight multiplied on every step before the data gradient is applied?
A: num 0.999
V: 1 - 0.1 * 0.01
H: The factor is 1 - lr x lambda.
S: 1 - 0.1 x 0.01 = **0.999**. Each step shrinks every weight by a tenth of a percent — "weight decay".

Q: A hidden layer has 200 neurons and uses dropout with p = 0.25. On average, how many neurons are active on each training step?
A: num 150
V: 200 * (1 - 0.25)
H: Each neuron is kept with probability 1 - p.
S: 200 x (1 - 0.25) = **150** neurons active on average.

Q: With inverted dropout at p = 0.5, a neuron with activation 0.8 is kept. What value is passed on to the next layer?
A: num 1.6
V: 0.8 / (1 - 0.5)
H: Survivors are scaled by 1 / (1 - p).
S: 0.8 / (1 - 0.5) = **1.6**. Doubling the survivors keeps the expected total signal the same.

Q: What should be done with dropout when the trained network is used to make predictions?
O: Keep it on, to keep the predictions regularized
O: Switch it off, so that every neuron is used
O: Double the dropout rate
A: mc B
H: Dropout injects randomness. Do you want random predictions?
S: Dropout is a training-time technique only. **Switch it off for predictions** so that the full network is used and the output is deterministic.

Q: A network reaches 99% training accuracy but only 71% validation accuracy. Which change is most likely to help?
O: Remove all regularization
O: Add L2 weight decay or dropout
O: Train for many more epochs with the same settings
A: mc B
H: Diagnose first: is this underfitting or overfitting?
S: The large gap means overfitting. **Adding regularization** (weight decay or dropout) makes memorising harder and should narrow the gap.

Q: The L2 strength lambda is increased to a very large value. What happens?
O: The model overfits more
O: The weights are forced towards zero and the model underfits, failing even on the training data
O: Nothing changes
A: mc B
H: What does the optimizer care about most when the penalty term dwarfs the data loss?
S: With a huge penalty, keeping weights small matters more than fitting the data: **the weights collapse towards zero and the model underfits**.
