# Glossary: one term per line, as `term | one-line definition | lesson`.
# The lesson is the number of the lesson that introduces the term (e.g. 3.4.2);
# the term itself must appear in that lesson's text (checked by `cargo test`).
fraction | A part of a whole written as numerator / denominator, e.g. 3/4. | 1.1.1
percentage | A number out of 100; 35% means 35/100 = 0.35. | 1.1.2
ratio | How much of one thing there is compared with another, e.g. 2 : 3. | 1.1.2
standard form | A number written as a × 10^n with 1 ≤ a < 10, e.g. 3.2 × 10^5. | 1.1.3
expression | A combination of numbers, letters and operations with no equals sign, e.g. 3x + 6. | 1.2.2
equation | A statement that two expressions are equal; solving it finds the values that make it true. | 1.2.2
inequality | A statement that one value is less or greater than another, describing a range, e.g. x > 4. | 1.2.3
interval notation | A range written with brackets: [ includes an end, ( excludes it, e.g. [1, 5). | 1.2.3
gradient | Steepness: change in y divided by change in x. For many inputs, the vector of partial derivatives. | 1.3.2
intercept | Where a line crosses the y-axis: the c in y = mx + c. | 1.3.1
probability | How likely an event is, from 0 (impossible) to 1 (certain). | 1.4.1
mean | The sum of the values divided by how many there are. | 1.4.2
median | The middle value when the data is sorted. | 1.4.2
function | A rule that turns each input into exactly one output, written f(x). | 2.1.1
quadratic | A function with an x^2 term, whose graph is a parabola. | 2.1.2
logarithm | The inverse of an exponential: log_b(y) is the power b must be raised to to give y. | 2.1.3
Euclidean distance | The straight-line distance between two points: the square root of the summed squared differences. | 2.2.2
derivative | The instantaneous rate of change of a function: the gradient of its tangent. | 2.3.1
chain rule | The derivative of f(g(x)) is f'(g(x)) · g'(x): multiply the rates along the chain. | 2.3.2
stationary point | Where a function's derivative is zero: a minimum, maximum or point of inflection. | 2.3.3
Bayes' theorem | P(A | B) = P(B | A) P(A) / P(B): updating a belief with evidence. | 2.4.1
standard deviation | The typical distance of values from the mean: the square root of the variance. | 2.4.2
variance | The mean of the squared differences from the mean. | 2.4.2
normal distribution | The bell curve, described by its mean and standard deviation. | 2.4.3
vector | An ordered list of numbers, pictured as an arrow with a direction and a length. | 3.1.1
linear combination | A sum of vectors each multiplied by a number, e.g. s·a + t·b. | 3.1.2
dot product | Multiply matching components and add: a · b. Measures how much two vectors point the same way. | 3.2.1
norm | The length of a vector; the L2 norm is the square root of the sum of squares. | 3.2.1
cosine similarity | The cosine of the angle between two vectors: their dot product divided by both lengths. | 3.2.2
orthogonal | At right angles: two vectors whose dot product is zero. | 3.2.2
matrix | A rectangular grid of numbers; multiplying by it transforms vectors. | 3.3.1
transpose | A matrix flipped over its diagonal, so rows become columns. | 3.3.1
determinant | How much a 2 × 2 matrix scales area (negative if it flips the plane). | 3.3.2
inverse | The matrix that undoes another: A⁻¹A = I. | 3.3.2
eigenvector | A direction a matrix only stretches, never turns: Av = λv. | 3.4.2
eigenvalue | How much a matrix stretches its eigenvector: the λ in Av = λv. | 3.4.2
feature | An input measurement a model learns from. | 4.1.1
label | The answer a supervised model is trained to predict. | 4.1.1
supervised | Learning from examples that come with the right answers (labels). | 4.1.1
overfitting | Fitting the training data so closely that the model does worse on new data. | 4.1.2
validation set | Data held back from training to choose settings and spot overfitting. | 4.1.2
mean squared error | The average of the squared differences between predictions and targets. | 4.2.1
gradient descent | Repeatedly stepping the parameters against the gradient to lower the loss. | 4.2.2
learning rate | How big a step gradient descent takes each time. | 4.2.2
sigmoid | σ(z) = 1 / (1 + e^-z): squashes any score into a probability between 0 and 1. | 4.3.1
logit | The raw score z before the sigmoid; the log-odds of the positive class. | 4.3.1
cross-entropy | The loss for predicted probabilities: −log of the probability given to the true class. | 4.3.2
decision boundary | Where a classifier switches from predicting one class to another. | 4.3.2
decision tree | A model that classifies by asking a sequence of yes/no questions about the features. | 4.4.1
k-nearest neighbours | Classify a point by a vote among the k closest training points. | 4.4.2
k-means | Clustering by repeatedly assigning points to the nearest centroid and moving each centroid to its points' mean. | 4.4.3
centroid | The mean position of the points in a cluster. | 4.4.3
perceptron | A single neuron: a weighted sum plus a bias, then a step function. | 5.1.1
hidden layer | A layer of neurons between a network's inputs and its outputs. | 5.1.2
activation function | The non-linear function a neuron applies to its weighted sum, e.g. ReLU or sigmoid. | 5.2.1
ReLU | Rectified linear unit: max(0, z). | 5.2.1
softmax | Turns a vector of scores into probabilities that add up to 1. | 5.2.2
forward propagation | Computing a network's output layer by layer from its inputs. | 5.3.1
backpropagation | The chain rule applied backwards through a network to get every weight's gradient. | 5.3.2
momentum | An optimiser that keeps a running average of past gradients to roll through ravines. | 5.4.1
Adam | An optimiser combining momentum with a per-parameter step size. | 5.4.1
regularization | Anything that discourages overfitting, such as weight decay or dropout. | 5.4.2
dropout | Randomly switching off neurons during training so the network can't rely on any one. | 5.4.2
expected value | The probability-weighted average of a random variable, E[X] = sum of x P(X = x): its long-run mean. | 2.5.1
binomial distribution | The number of successes in n independent trials that each succeed with probability p; mean np, variance np(1 - p). | 2.5.1
likelihood ratio | How many times more probable the evidence is if a hypothesis is true than if it is false; it multiplies the odds. | 2.5.2
naive Bayes | A classifier that applies Bayes' theorem assuming the features are independent once the class is known. | 2.5.2
Laplace smoothing | Adding 1 to every count before estimating probabilities, so nothing unseen gets probability zero. | 2.5.2
entropy | The average surprise of a distribution, -sum p log p: how uncertain its outcome is. | 2.5.3
KL divergence | The extra surprise from using distribution q when the truth is p: cross-entropy minus entropy, never negative. | 2.5.3
partial derivative | The rate of change of a function of several variables as one of them moves and the others stay fixed. | 2.6.1
Jacobian | The matrix of all partial derivatives of a vector function: one row per output, one column per input. | 2.6.2
covariance | The average product of two centred features: positive when they rise together, negative when one falls as the other rises. | 3.5.1
principal component analysis | Finding the directions of greatest variance in data (eigenvectors of its covariance matrix) to describe it with fewer numbers. | 3.5.1
explained variance ratio | The share of a dataset's total variance captured by a principal component: its eigenvalue over the sum of all of them. | 3.5.1
singular value decomposition | Writing any matrix as U Σ V^T: a rotation, a stretch along the axes by the singular values, and another rotation. | 3.5.2
k-fold cross-validation | Training k times, each time validating on a different one of k equal folds, and averaging the k scores. | 4.5.1
data leakage | Information from the validation or test data reaching training, which makes scores look better than they are. | 4.5.1
confusion matrix | A table counting each combination of actual and predicted class: true and false positives and negatives. | 4.5.2
precision | Of the examples predicted positive, the fraction that really are: TP / (TP + FP). | 4.5.2
recall | Of the positive examples, the fraction the model finds: TP / (TP + FN); also the true-positive rate. | 4.5.2
F1 score | The harmonic mean of precision and recall, 2TP / (2TP + FP + FN): high only when both are. | 4.5.2
ROC curve | The true-positive rate against the false-positive rate as a classifier's threshold is swept from high to low. | 4.5.3
AUC | The area under the ROC curve: the chance a random positive scores higher than a random negative. | 4.5.3
bias-variance trade-off | Flexible models have low bias but high variance and simple ones the reverse; the best test error lies between. | 4.5.4
learning curve | Training and validation error plotted against the training-set size, showing whether more data would help. | 4.5.4
standardisation | Rescaling a feature to mean 0 and standard deviation 1: z = (x - mean) / sd. | 4.5.5
one-hot encoding | Turning a category into one 0/1 column per possible value, so no order is implied. | 4.5.5
feature engineering | Creating new input features (products, logs, dates, polynomial terms) that make a pattern easier to learn. | 4.5.5
support vector machine | A classifier that chooses the boundary with the widest margin to the nearest training points. | 4.6.2
hinge loss | max(0, 1 - y s): zero for points beyond the margin, growing linearly for the rest. | 4.6.2
bagging | Training models on bootstrap samples of the data and averaging them, which reduces variance. | 4.6.3
random forest | Many decision trees, each on a bootstrap sample with random features at each split, that vote. | 4.6.3
gradient boosting | Adding small trees one after another, each fitted to the negative gradient of the loss (the residuals). | 4.6.4
He initialisation | Random initial weights with variance 2/fan-in, which keeps a signal's size steady through ReLU layers. | 5.5.1
batch normalisation | Re-centring and re-scaling each feature inside a network with its mini-batch mean and variance, then a learned scale and shift. | 5.5.1
convolution | Sliding a small kernel of weights across an image, taking a weighted sum of the pixels under it at each position. | 5.5.2
kernel | The small grid of shared weights a convolution slides across its input; also called a filter. | 5.5.2
max pooling | Keeping only the largest value in each small window of a feature map, shrinking it. | 5.5.2
recurrent neural network | A network that reads a sequence step by step, carrying a hidden state forward with the same weights each step. | 5.5.3
vanishing gradients | Gradients that shrink towards zero as they pass back through many layers or time steps, so early ones barely learn. | 5.5.3
byte-pair encoding | A tokeniser that starts from characters and repeatedly merges the most frequent adjacent pair into a new token. | 5.5.4
embedding | A learned vector of numbers for each token, placing tokens used in similar ways close together. | 5.5.4
attention | Letting each position take a weighted average of every position's value, weighted by how well its key matches the query. | 5.5.5
transformer | A network built from blocks of self-attention and position-wise MLPs, with residual connections. | 5.5.5
positional embedding | A vector added to each token's embedding to tell attention where in the sequence it is. | 5.5.5
