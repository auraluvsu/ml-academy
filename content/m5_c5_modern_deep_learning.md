%% CHAPTER: Modern deep learning
%% LABS: mlp, backprop
%% LESSON: Weight initialisation and batch normalisation
# Weight initialisation and batch normalisation

The networks of the previous chapters had two or three layers. Modern networks have dozens or hundreds, and stacking that many layers raises a new problem: the signal passing through them must neither explode nor fade away. Two simple ideas, choosing the size of the initial weights carefully and re-normalising inside the network, are what made deep networks trainable.

## Why the scale of the weights matters

A neuron adds up `n` inputs, each times a random weight. If each input and each weight has variance 1, the sum has variance about `n`:

```
  one neuron with fan-in n:   var(output) = n x var(weight) x var(input)

  n = 256, weights ~ N(0, 1):  the variance grows 256 times at every layer
  10 layers:                   256^10 = 1.2 x 10^24      -> overflow
  weights too small:           the signal shrinks to 0   -> nothing to learn from
```

The same happens to the gradients on the way back, so a badly scaled network either diverges or learns nothing.

## Xavier and He initialisation

Choose the weights' variance so that `n x var(weight) = 1`, and the signal keeps its size:

```
  Xavier (Glorot):  std = sqrt(1 / fan_in)      for tanh and sigmoid
  He:               std = sqrt(2 / fan_in)      for ReLU

  fan_in = 100:  Xavier std = 0.1      fan_in = 50:  He std = 0.2
```

ReLU zeroes about half of its inputs, which halves the variance at every layer, and He's factor 2 makes up for it. In the Rust code (`src/ml/init.rs`), a signal sent through 30 ReLU layers of width 200 keeps its size with He initialisation, falls a thousand-fold with Xavier's, and overflows with unscaled weights.

## Batch normalisation

**Batch normalisation** re-centres and re-scales each feature inside the network, using the statistics of the current mini-batch, then lets the network choose its own scale and shift:

```
  z = (x - batch mean) / sqrt(batch variance + eps)
  y = gamma x z + beta              gamma and beta are learned
```

### Worked example

One feature takes the values 1, 2, 3, 6 in a batch:

```
  mean = 3      variance = (4 + 1 + 0 + 9) / 4 = 3.5

  x = 6  ->  z = (6 - 3) / sqrt(3.5) = 1.604
  with gamma = 2, beta = 3:  y = 2(1.604) + 3 = 6.207
```

- It keeps each layer's inputs on a steady scale while the earlier layers change, which allows higher learning rates.
- During training it uses the batch's own mean and variance; when predicting, it uses running averages collected during training, so one example's prediction doesn't depend on the others.
- Its backward pass is a little unusual: every output depends on every input in the batch through the mean and variance. The Rust version is checked against numerical differentiation.

> Typing answers: `sqrt(3.5)` works in answers.
%% PROBLEMS
Q: What standard deviation does Xavier initialisation give the weights of a layer with fan-in 100?
A: num 0.1
V: sqrt(1 / 100)
H: Xavier: std = sqrt(1 / fan_in).
S: sqrt(1/100) = **0.1**.

Q: What standard deviation does He initialisation give the weights of a ReLU layer with fan-in 50?
A: num 0.2
V: sqrt(2 / 50)
H: He: std = sqrt(2 / fan_in).
S: sqrt(2/50) = sqrt(0.04) = **0.2**.

Q: A linear neuron adds 256 inputs, each with variance 1, times weights drawn with variance 1. What is the variance of its output?
A: num 256
V: 256 * 1 * 1
H: var(output) = n x var(weight) x var(input) for independent inputs and weights.
S: 256 x 1 x 1 = **256**. Ten such layers multiply the variance by 256^10: the signal explodes.

Q: A feature takes the values 1, 2, 3 and 6 in a mini-batch. Batch normalisation uses eps = 0.
P: What is the normalised value z for x = 6, to 3 d.p.?
A: num 1.604 ~0.001
V: (6 - 3) / sqrt(3.5)
P: With gamma = 2 and beta = 3, what is the output y, to 3 d.p.?
A: num 6.207 ~0.001
V: 2 * (6 - 3) / sqrt(3.5) + 3
H: The batch mean is 3 and the variance is (4 + 1 + 0 + 9) / 4 = 3.5.
S: z = (6 - 3) / sqrt(3.5) = **1.604**.
S: y = 2 x 1.604 + 3 = **6.207**.

Q: Why does He initialisation use a variance of 2/fan_in rather than Xavier's 1/fan_in?
O: Because ReLU zeroes about half its inputs, halving the signal's variance at each layer
O: Because ReLU networks have twice as many layers
O: To make training twice as fast
O: Because ReLU outputs can be negative
A: mc A
S: ReLU sets the negative half of its inputs to zero, which **halves the variance** at every layer (A). Doubling the weights' variance cancels that.

Q: When a trained network with batch normalisation makes a prediction for one example, which mean and variance does it use?
O: The mean and variance of that single example
O: Running averages of the batch statistics collected during training
O: Mean 0 and variance 1, always
O: Those of the test set
A: mc B
S: One example has no meaningful batch statistics, and predictions shouldn't depend on what else is in a batch, so it uses the **running averages** from training (B).

%% LESSON: Convolution and CNNs
# Convolution and CNNs

An image of 32 x 32 colour pixels has 3,072 numbers. A fully connected layer of 100 neurons on top of it needs over 300,000 weights, and it would have to learn "a cat's ear" separately for every place an ear could appear. A **convolutional neural network** (CNN) instead slides small feature detectors across the image, reusing the same few weights everywhere.

## Convolution

A **kernel** (or filter) is a small grid of weights, say 3 x 3. Place it over a patch of the image, multiply each weight by the pixel under it, and add: that is one output value. Slide it one pixel along and repeat.

### Worked example: a vertical-edge detector

```
  image (dark left, bright right)     kernel              output
   0  0  1  1                        -1  0  1
   0  0  1  1                        -1  0  1            3  3
   0  0  1  1                        -1  0  1            3  3
   0  0  1  1

  top-left patch:  (-1)(0) + 0(0) + 1(1)  x 3 rows  = 3
```

On a flat region the left and right columns cancel and the output is 0. The kernel responds only where brightness changes from left to right. A network learns its kernels by gradient descent; the first layer typically ends up with edge and colour detectors like this one.

## Output size

For an input of size `n`, a kernel of size `k`, padding `p` and stride `s`:

```
  output size = floor( (n + 2p - k) / s ) + 1

  n = 28, k = 3, p = 0, s = 1   ->  26        (shrinks by k - 1)
  n = 28, k = 3, p = 1, s = 1   ->  28        ("same" padding)
  n = 7,  k = 3, p = 0, s = 2   ->  3         (stride 2 roughly halves it)
```

## Pooling

**Max pooling** keeps the largest value in each small window, shrinking the map and making the result less sensitive to exactly where a feature appeared:

```
  1  3 | 0  2
  4  2 | 1  1         2 x 2 max pooling          4  2
  -----+-----        ------------------->        2  7
  0  1 | 5  6
  2  0 | 7  0
```

## A CNN

```
  image -> [conv -> ReLU -> pool] -> [conv -> ReLU -> pool] -> flatten -> dense -> softmax
             edges, colours           textures, parts            "cat" / "dog" / ...
```

Each layer has several kernels, each producing its own **feature map**, and each kernel spans all the channels of its input. A layer of 16 kernels of size 3 x 3 on a 3-channel image has `16 x (3 x 3 x 3 + 1) = 448` weights including biases, however large the image is. That **weight sharing** is the point: few parameters, and a feature learned in one place is recognised everywhere.

> Typing answers: whole numbers such as `26` are fine.
%% PROBLEMS
Q: A 28 x 28 image is convolved with a 3 x 3 kernel, stride 1, no padding. What is the output's width?
A: num 26
V: (28 + 2*0 - 3) / 1 + 1
H: output = (n + 2p - k) / s + 1.
S: (28 - 3) / 1 + 1 = **26**.

Q: The same 28 x 28 image and 3 x 3 kernel, with padding 1 and stride 1. What is the output's width?
A: num 28
V: (28 + 2*1 - 3) / 1 + 1
S: (28 + 2 - 3) / 1 + 1 = **28**: one pixel of padding exactly makes up for the kernel's overhang.

Q: A 7 x 7 input is convolved with a 3 x 3 kernel at stride 2 and no padding. What is the output's width?
A: num 3
H: floor((7 - 3) / 2) + 1.
S: (7 - 3) / 2 + 1 = **3**.

Q: The kernel [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]] is placed over the patch [[0, 0, 1], [0, 0, 1], [0, 0, 1]]. What is the output value?
A: num 3
V: 3 * ((-1)*0 + 0*0 + 1*1)
H: Multiply each weight by the pixel under it and add all nine products.
S: Each row gives (-1)(0) + 0(0) + 1(1) = 1, so the total is **3**: a strong vertical edge.

Q: A convolutional layer has 16 kernels of size 3 x 3, its input has 3 channels, and each kernel has one bias. How many parameters does it have?
A: num 448
V: 16 * (3*3*3 + 1)
H: Each kernel spans all 3 channels: 3 x 3 x 3 weights, plus a bias.
S: 16 x (27 + 1) = **448**, whatever the size of the image.

Q: What is the result of 2 x 2 max pooling on the window [[1, 3], [4, 2]]?
A: num 4
S: Max pooling keeps the largest value in the window: **4**.

Q: What is the main advantage of convolution over a fully connected layer for images?
O: It needs no training
O: The same small kernel is reused at every position, so there are far fewer weights and a feature is found wherever it appears
O: It makes images larger
O: It works only on black-and-white images
A: mc B
S: **Weight sharing** (B): a 3 x 3 kernel has 9 weights however big the image is, and a feature it detects is detected anywhere.

%% LESSON: Recurrent networks and long sequences
# Recurrent networks and long sequences

Sentences, sound and sensor readings are **sequences**: the order matters and the length varies. A **recurrent neural network** (RNN) reads a sequence one step at a time, carrying a **hidden state** forward as its memory of what it has seen so far. This lesson shows how it works and why it finds long sequences hard.

## The recurrence

At each step the RNN combines the new input with its previous hidden state, using the **same weights** every time:

```
  h_t = tanh( W h_(t-1) + U x_t + b )         h_0 = 0
  y   = V h_T + c                             read out at the end

   x1        x2        x3
   |         |         |
  [U]       [U]       [U]
   v         v         v
  h0 -[W]-> h1 -[W]-> h2 -[W]-> h3 -[V]-> y
```

### Worked example

A one-number RNN with `W = 0.5`, `U = 1`, `b = 0`, reading the sequence 0.5, 1:

```
  h1 = tanh(0.5(0) + 1(0.5))      = tanh(0.5)   = 0.462
  h2 = tanh(0.5(0.462) + 1(1))    = tanh(1.231) = 0.843
```

`h2` depends on both inputs: the first one reaches it through `h1`.

## Backpropagation through time

To train it, unroll the loop into one long chain of layers (one per step, all sharing `W`) and run backpropagation along it: **backpropagation through time**. Each weight's gradient adds up its contributions from every step.

## Why long sequences are hard

Going back one step multiplies the gradient by `W` and by the slope of tanh, `1 - h^2`, which is at most 1. Over many steps those factors compound:

```
  factor per step at most |W| = 0.5:   after 10 steps  0.5^10 = 0.001
                                       after 20 steps  0.5^20 = 0.000001

  |dL/dh_t|
    |                                        *
    |                                     *
    |                               *
    |                    *
    |  *  *  *  *  *
    +--------------------------------------- step t
      early steps                        last step
```

- **Vanishing gradients**: the signal from the loss barely reaches the early steps, so the network can't learn that something early in a sequence matters much later. In the Rust version (`src/ml/rnn.rs`), the gradient reaching step 1 of 40 is under a thousandth of that at step 40.
- **Exploding gradients**: with large weights the factors exceed 1 and the gradient blows up. The usual fix is **gradient clipping**: if the gradient's length exceeds a limit, scale it down to that limit.

## The fixes

**LSTMs** and **GRUs** add gates and a memory cell that is updated by **addition** rather than repeated multiplication, which lets information and gradients survive many steps. Transformers (lesson 5.5.5) go further and drop the recurrence entirely: every position looks directly at every other.

> Typing answers: `tanh(0.5)` works in answers.
%% PROBLEMS
Q: A one-number RNN has W = 0.5, U = 1, b = 0 and h_0 = 0. The first input is x_1 = 0.5.
P: Find h_1, to 3 d.p.
A: num 0.462 ~0.001
V: tanh(0.5*0 + 1*0.5)
P: The second input is x_2 = 1. Find h_2, to 3 d.p.
A: num 0.843 ~0.001
V: tanh(0.5*tanh(0.5) + 1*1)
H: h_t = tanh(W h_(t-1) + U x_t + b).
S: h_1 = tanh(0.5) = **0.462**.
S: h_2 = tanh(0.5 x 0.462 + 1) = tanh(1.231) = **0.843**.

Q: An RNN has 10 inputs and 20 hidden units. How many parameters are in W, U and b together?
A: num 620
V: 20*20 + 20*10 + 20
H: W is 20 x 20, U is 20 x 10, and b has 20 entries.
S: 400 + 200 + 20 = **620**, used at every step of every sequence.

Q: Going back one step multiplies the gradient by at most 0.5. At most, what fraction of the gradient survives 10 steps? (Give 5 d.p.)
A: num 0.00098 ~0.00001
V: 0.5^10
S: 0.5^10 = 1/1024 = **0.00098**: the early steps get almost no learning signal.

Q: A gradient vector has length 50 and the clipping limit is 5. By what factor is it scaled?
A: num 0.1
V: 5 / 50
H: Clipping rescales the gradient so its length equals the limit, keeping its direction.
S: 5 / 50 = **0.1**: the direction is kept and the step stays a sensible size.

Q: What is the main reason plain RNNs struggle to learn long-range dependencies?
O: They cannot read sequences longer than their hidden state
O: Gradients are multiplied by similar factors at every step back, so they vanish or explode over long sequences
O: tanh cannot output negative numbers
O: They use different weights at every step
A: mc B
S: Backpropagation through time multiplies by W and the tanh slope once per step, so over many steps the gradient **vanishes or explodes** (B).

Q: How do LSTMs and GRUs ease the vanishing-gradient problem?
O: They use a larger learning rate
O: Their memory cell is updated by adding to it, controlled by gates, so information and gradients can pass through many steps
O: They process the sequence backwards
O: They remove the hidden state
A: mc B
S: A gated cell that is **updated by addition** (B) avoids the repeated multiplication that shrinks the gradient.

%% LESSON: Embeddings and tokenisation
# Embeddings and tokenisation

Neural networks work with numbers, but language comes as text. Two steps turn one into the other: **tokenisation** cuts text into pieces from a fixed vocabulary, and an **embedding** gives every piece a learned vector of numbers in which similar meanings end up close together.

## Tokenisation

Splitting text into whole words gives a huge vocabulary, and any word not seen in training ("unsubscribable") is unknown. Splitting into single characters gives a tiny vocabulary but very long sequences. Modern models use **subword** tokens, which sit in between.

## Byte-pair encoding

**Byte-pair encoding** (BPE) learns its vocabulary from data. Start from single characters, then repeatedly merge the most frequent adjacent pair into a new token:

```
  corpus:  low low low lower lowest newest newest widest

  merge 1:  l + o    -> lo       (5 times)
  merge 2:  lo + w   -> low      (5 times)
  merge 3:  e + s    -> es       (4 times; ties go alphabetically)
  merge 4:  es + t   -> est      (4 times)

  "lowest"  ->  low | est              2 tokens
  "newest"  ->  n | e | w | est
  "slowly"  ->  s | low | l | y        never seen, still encoded
```

Common words become single tokens, rare ones are spelled from pieces, and nothing is ever out of vocabulary. The Rust version is in `src/ml/tokenize.rs`.

## Embeddings

Each token gets a row in an **embedding** matrix: a vector of, say, 300 numbers. Looking up a token's row is the same as multiplying its one-hot vector by the matrix, so the rows are learned by gradient descent like any other weights.

```
  vocabulary 10,000 tokens x 300 numbers = 3,000,000 parameters

  token "cat"  ->  one-hot (0 ... 1 ... 0)  ->  row 2041 of the matrix  ->  [0.21, -0.53, ...]
```

Training pushes tokens used in similar contexts towards similar vectors, so **cosine similarity** (lesson 3.2.2) measures relatedness, and directions can carry meaning:

```
  vector("king") - vector("man") + vector("woman")  ~  vector("queen")

  toy 2-D example:  king (3, 1), man (2, 0), woman (2, 2)
                    king - man + woman = (3, 3)
```

## From tokens to a model

A language model's input is a sequence of token ids, turned into a sequence of embedding vectors. Since attention ignores order (lesson 5.5.5), a **positional embedding** for each position is added, and the result goes into the network.

> Typing answers: give vectors as `(3, 3)`.
%% PROBLEMS
Q: An embedding matrix holds a 300-number vector for each of 10,000 tokens. How many parameters is that?
A: num 3000000
V: 10000 * 300
S: 10,000 x 300 = **3,000,000**.

Q: Two embedding vectors are (1, 2, 2) and (2, 1, 2). What is their cosine similarity?
A: num 8/9 ~0.001
V: (1*2 + 2*1 + 2*2) / (3 * 3)
H: cosine = (a · b) / (|a| |b|), and both vectors have length 3.
S: a · b = 2 + 2 + 4 = 8, so the cosine similarity is 8 / (3 x 3) = **8/9**, about 0.889: quite similar.

Q: With the BPE merges l+o, lo+w, e+s and es+t, how many tokens is "lowest" split into?
A: num 2
H: Apply the merges in order: l o w e s t -> lo w e s t -> low e s t -> low es t -> low est.
S: "lowest" becomes low | est: **2** tokens.

Q: In a toy embedding, king = (3, 1), man = (2, 0) and woman = (2, 2). What is king - man + woman?
A: vec 3, 3
S: (3 - 2 + 2, 1 - 0 + 2) = **(3, 3)**, which a well-trained embedding would place near "queen".

Q: In byte-pair encoding, which pair is merged next?
O: The pair of tokens that appears together most often in the corpus
O: The rarest pair, to cover unusual words
O: The first two letters of each word
O: A random pair
A: mc A
S: BPE always merges **the most frequent adjacent pair** (A), so the commonest pieces become single tokens first.

Q: Why do modern language models use subword tokens instead of whole words?
O: Subwords make sentences shorter than whole words do
O: Any word, even one never seen in training, can be built from subword pieces, while the vocabulary stays a manageable size
O: Whole words cannot be embedded
O: Subwords need no training
A: mc B
S: Subwords keep the vocabulary manageable and leave **no word out of vocabulary** (B): a new word is spelled from known pieces.

%% LESSON: Attention and a transformer block
# Attention and a transformer block

An RNN passes information along a sequence one step at a time, and it fades over long distances (lesson 5.5.3). **Attention** lets every position look directly at every other position and decide, from the content, which ones matter. The **transformer**, built from attention, is the architecture behind modern language models. Here it is from first principles, then trained from scratch in Rust.

## Queries, keys and values

Each position's vector `h` is mapped by three learned matrices to three new vectors:

- a **query** `q = h Wq`: what this position is looking for,
- a **key** `k = h Wk`: what this position offers,
- a **value** `v = h Wv`: what this position passes on if chosen.

Position `i` scores every position `j` by how well its query matches their key, turns the scores into weights with a softmax, and takes the weighted average of the values:

```
  score(i, j) = q_i · k_j / sqrt(d)
  weights     = softmax of row i of the scores       (they add up to 1)
  output_i    = sum over j of  weight(i, j) x v_j

  in matrix form:   Attention(Q, K, V) = softmax( Q K^T / sqrt(d) ) V
```

### Worked example

`d = 2`. The query is `q = (1, 0)`; there are two keys, `k1 = (1, 0)` and `k2 = (0, 1)`, with values `v1 = (2, 0)` and `v2 = (0, 2)`:

```
  scores:   q·k1 / sqrt(2) = 0.707      q·k2 / sqrt(2) = 0
  weights:  softmax(0.707, 0) = (0.670, 0.330)
  output:   0.670 (2, 0) + 0.330 (0, 2) = (1.340, 0.660)
```

The query matched the first key better, so the output is mostly the first value.

Dividing by `sqrt(d)` keeps the scores from growing with the vector length; otherwise the softmax would saturate, putting all its weight on one position and leaving almost no gradient.

## The attention matrix

The weights for every pair of positions form an `n x n` matrix, one row per position. It shows what each position is looking at, and it is also the cost of attention: 100 positions need 10,000 scores.

## Position

Attention compares contents only, so on its own it would give the same answer for a shuffled sequence. A **positional embedding** is added to each token's embedding so that position can be taken into account too.

## A transformer block

```
  token embeddings + positional embeddings
          |
          +--> self-attention --> (+) --> position-wise MLP --> (+) --> next block
          |                        ^   |                         ^
          +------------------------+   +-------------------------+
                residual                       residual
```

- **Residual connections** add each part's input to its output, so information and gradients have a direct path through deep stacks.
- Real blocks also normalise their inputs (layer normalisation) and run several attention **heads** in parallel, each with its own `Wq, Wk, Wv`.
- A language model stacks dozens of blocks and predicts the next token with a softmax over the vocabulary.

## Trained from scratch: reversing a sequence

`src/ml/transformer.rs` implements one block (single head, residuals, a ReLU MLP, no layer norm) with every gradient written by hand and checked numerically. Trained with Adam to **reverse** sequences of 4 tokens, it learns within a few hundred steps, and its attention matrix shows how:

```
  attention weights after training (input 1 2 3 4, output 4 3 2 1)

               attends to position
                 0     1     2     3
  position 0   .     .     .    ###
  position 1   .     .    ###    .
  position 2   .    ###    .     .
  position 3  ###    .     .     .
```

Each output position attends to its **mirror** position, the anti-diagonal, and copies that token. Nobody told it to; the positional embeddings and the gradient found it.

> Typing answers: `1/sqrt(2)` and `exp(...)` work in answers.
%% PROBLEMS
Q: With d = 2, a query q = (1, 0) is compared with the key k = (1, 0). What is the scaled score q · k / sqrt(d), to 3 d.p.?
A: num 0.707 ~0.001
V: (1*1 + 0*0) / sqrt(2)
S: q · k = 1, and 1 / sqrt(2) = **0.707**.

Q: The scores of a query against two keys are 0.707 and 0. What attention weight goes to the first key, to 3 d.p.?
A: num 0.670 ~0.001
V: exp(1/sqrt(2)) / (exp(1/sqrt(2)) + exp(0))
H: Softmax: e^0.707 / (e^0.707 + e^0).
S: e^0.707 / (e^0.707 + 1) = 2.028 / 3.028 = **0.670**.

Q: Attention weights 0.670 and 0.330 are applied to the values v1 = (2, 0) and v2 = (0, 2). What is the output? (Give components to 2 d.p.)
A: vec 1.34, 0.66 ~0.01
H: The output is the weighted sum 0.670 v1 + 0.330 v2.
S: 0.670 (2, 0) + 0.330 (0, 2) = **(1.34, 0.66)**.

Q: A sequence has 100 tokens. How many entries are in its self-attention matrix?
A: num 10000
V: 100 * 100
S: One score for every pair of positions: 100 x 100 = **10,000**. Attention's cost grows with the square of the length.

Q: A single attention head with d = 64 has the matrices Wq, Wk, Wv and an output matrix Wo, each 64 x 64. How many weights is that?
A: num 16384
V: 4 * 64 * 64
S: 4 x 64 x 64 = **16,384**.

Q: A transformer trained to reverse sequences of length 6 has learned to attend to the mirror position. Counting positions from 0, which position does output position 1 attend to most?
A: num 4
V: 6 - 1 - 1
H: Reversing puts the token from position n - 1 - i at position i.
S: Output position i copies input position n - 1 - i, so position 1 looks at 6 - 1 - 1 = **4**.

Q: Why are the attention scores divided by sqrt(d)?
O: To make the computation faster
O: To keep the scores from growing with the vector length, so the softmax doesn't saturate and gradients still flow
O: To make the weights add up to 1
O: Because the keys are unit vectors
A: mc B
S: Dot products of longer vectors are larger, and a softmax of large scores puts nearly all the weight on one position with almost no gradient. Dividing by sqrt(d) **keeps them in range** (B). The softmax itself makes the weights add to 1.

Q: Why does a transformer add positional embeddings to the token embeddings?
O: Attention compares contents only, so without them it couldn't tell the positions apart
O: To make the vectors longer
O: To replace the values
O: Because tokens have no embeddings of their own
A: mc A
S: Self-attention gives the same result however the positions are ordered, so **position must be added** (A). The reversal task above can't be learned without it.
