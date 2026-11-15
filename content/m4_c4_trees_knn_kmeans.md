%% CHAPTER: Decision trees, k-nearest neighbours and k-means
%% LABS: tree, knn, kmeans
%% LESSON: Decision trees
# Decision trees

Linear and logistic regression draw one straight boundary through the data. A **decision tree** takes a completely different approach: it asks a sequence of simple yes/no questions, exactly as a doctor or a troubleshooting guide would. Trees need no gradients and no feature scaling, and their reasoning can be read by a human — which is why they remain one of the most widely used methods in practice.

## A tree is a flowchart

```
                      [ size <= 100 m^2 ? ]                 <- root node
                       /                \
                    yes                  no
                     /                    \
        [ bedrooms <= 2 ? ]            ( expensive )        <- leaf
           /          \
        yes            no
         /              \
    ( cheap )        ( mid-price )                          <- leaves
```

- Each **internal node** tests one feature against a threshold.
- Each **branch** is an answer: yes or no.
- Each **leaf** gives a prediction.

To classify a new example, start at the root and follow the answers down until you reach a leaf. A house of 90 square metres with 3 bedrooms goes left at the root (90 is at most 100), then right (3 is more than 2), and lands on "mid-price".

## What a tree does to feature space

Each question cuts the space with a line parallel to an axis. A tree therefore carves the space into **rectangles**, each with its own prediction:

```
    x2
     |          |
     |    A     |       B           the cut  x1 <= 4  is vertical;
     |          |                   the cut  x2 <= 3  is horizontal
   3 |----------|                   and only applies on the left
     |    C     |
     +----------+------------ x1
                4
```

Because it can make many cuts, a tree can fit shapes no single straight line can — including XOR.

## How is a tree built? Measuring impurity

Training a tree means choosing the questions. A good question separates the classes: after the split, each side should be as **pure** as possible — ideally all one class.

The **Gini impurity** measures how mixed a group is. If the fractions of each class in the group are `p1, p2, ...` then

```
  Gini = 1 - ( p1^2 + p2^2 + ... )
```

```
  10 yes, 0 no   Gini = 1 - (1^2 + 0^2)       = 0     perfectly pure
   5 yes, 5 no   Gini = 1 - (0.5^2 + 0.5^2)   = 0.5   as mixed as possible
   8 yes, 2 no   Gini = 1 - (0.8^2 + 0.2^2)   = 0.32  fairly pure
```

Zero is pure; higher is more mixed. (An alternative measure, **entropy**, uses logarithms and behaves very similarly.)

## Choosing the best split

For every feature and every possible threshold, the algorithm asks: if I split here, how impure are the two groups I create? It scores each candidate by the **weighted average** of the two Gini values — weighted by group size — and picks the split with the lowest score.

**Worked example.** A node holds 10 examples: 6 "yes" and 4 "no".

```
  Before:  Gini = 1 - (0.6^2 + 0.4^2) = 1 - 0.52 = 0.48

  Candidate split:
     left  group:  4 yes, 0 no     Gini = 0
     right group:  2 yes, 4 no     Gini = 1 - ((2/6)^2 + (4/6)^2) = 0.444

  Weighted Gini = (4/10) x 0 + (6/10) x 0.444 = 0.267

  Improvement = 0.48 - 0.267 = 0.213
```

The split reduces impurity from 0.48 to 0.267. The algorithm compares this with every other candidate and keeps the best.

## Growing the tree

```
  1. start with all the training data at the root
  2. find the split that gives the lowest weighted impurity
  3. divide the data into two groups accordingly
  4. repeat steps 2-3 on each group
  5. stop when a group is pure, too small, or the depth limit is reached
  6. each leaf predicts the majority class of the examples in it
```

This is a **greedy** algorithm: at each step it takes the best split available right now, without looking ahead. It is fast and usually works well, but it is not guaranteed to find the best possible tree.

## Overfitting: the tree that memorises

Left to grow without limit, a tree keeps splitting until every leaf holds a single training example. Training accuracy: 100%. But those tiny boxes around individual noisy points are pure memorisation, and performance on new data suffers.

```
  shallow tree (depth 1-2)       a few big boxes       may underfit
  medium tree                    sensible regions      good balance
  very deep tree                 a box around every    overfits
                                 stray point
```

Trees are kept in check with hyperparameters:

- **Maximum depth** — how many questions may be asked in a row.
- **Minimum samples per leaf** — forbid leaves with very few examples.

Both are chosen using a validation set, exactly as Lesson 4.1.2 described.

## Strengths and weaknesses

```
  strengths                         weaknesses
  - easy to read and explain        - overfit easily if unrestricted
  - no feature scaling needed       - boundaries are axis-aligned steps
  - handles non-linear patterns     - small changes in the data can give
  - works with mixed feature types    a very different tree
```

The instability is turned into a strength by **random forests**, which train hundreds of different trees on random subsets of the data and let them vote. Averaging many unstable models gives a stable and accurate one.

> Try it: in the Decision Tree Lab (press 1), raise the maximum depth one notch at a time and watch each new cut appear, then keep going until training accuracy hits 100% while validation accuracy falls.
%% PROBLEMS
Q: Using the tree in the lesson (root: size <= 100? If yes, ask bedrooms <= 2?: yes gives cheap, no gives mid-price. If no at the root: expensive), what is predicted for a house of 120 square metres with 2 bedrooms?
O: cheap
O: mid-price
O: expensive
A: mc C
H: Start at the root. Is 120 at most 100?
S: 120 is not <= 100, so we go right at the root and immediately reach the leaf **expensive**. The bedrooms question is never asked.

Q: A node contains 10 examples, all of the same class. What is its Gini impurity?
A: num 0
V: 1 - (1^2 + 0^2)
H: The class fractions are 1 and 0.
S: Gini = 1 - (1^2 + 0^2) = **0**. A pure node has no impurity.

Q: A node contains 5 examples of class A and 5 of class B. What is its Gini impurity?
A: num 0.5
V: 1 - (0.5^2 + 0.5^2)
H: Both fractions are 0.5.
S: Gini = 1 - (0.25 + 0.25) = **0.5** — the most mixed a two-class node can be.

Q: A node contains 3 examples of class A and 1 of class B. What is its Gini impurity?
P: What is the fraction of class A?
A: num 0.75
P: Compute 1 - (0.75^2 + 0.25^2).
A: num 0.375
V: 1 - (0.75^2 + 0.25^2)
H: 0.75^2 = 0.5625 and 0.25^2 = 0.0625.
S: Fractions: 3/4 = 0.75 and 1/4 = 0.25.
S: Gini = 1 - (0.5625 + 0.0625) = **0.375**.

Q: A split sends 4 examples to a left group with Gini 0 and 6 examples to a right group with Gini 0.5. What is the weighted Gini impurity of the split?
A: num 0.3
V: (4/10)*0 + (6/10)*0.5
H: Weight each group's Gini by the fraction of examples it contains.
S: Weighted Gini = (4/10) x 0 + (6/10) x 0.5 = **0.3**.

Q: The tree-building algorithm is comparing two candidate splits. Split A has weighted Gini 0.30; split B has weighted Gini 0.42. Which does it choose?
O: Split A, because lower impurity means purer groups
O: Split B, because higher impurity means more information
O: Neither: it picks at random
A: mc A
H: The goal is groups that are as pure as possible.
S: Lower weighted impurity means the classes are better separated, so the greedy algorithm picks **split A**.

Q: A decision tree is grown with no depth limit until every leaf contains exactly one training example. What do you expect?
O: Low training accuracy and low validation accuracy
O: 100% training accuracy but noticeably lower validation accuracy
O: 100% accuracy on both
A: mc B
H: What has the tree effectively done with the training data?
S: The tree has memorised every training point, including the noise: **perfect training accuracy, weaker validation accuracy**. This is overfitting; limiting the depth is the cure.
%% LESSON: k-nearest neighbours
# k-nearest neighbours

"Tell me who your neighbours are and I will tell you who you are." The **k-nearest neighbours** algorithm (k-NN) turns that saying into a classifier. It is the simplest machine-learning method there is: no formula to fit, no training loop — just distances and a vote.

## The idea

To classify a new point:

```
  1. measure the distance from the new point to every training point
  2. pick the k closest ones (its "nearest neighbours")
  3. let them vote: the most common class among them wins
```

```
      x2
       |    o   o                      ? is the new point
       |  o       o                    its 3 nearest neighbours are
       |      o    ?   x               o, x, x  ->  the vote is 2 to 1
       |           x     x             so it is classified as x
       |         x     x
       +---------------------- x1
```

## Distance

"Closest" means smallest **Euclidean distance** — Pythagoras, from Module 2:

```
  d = sqrt( (a1 - b1)^2 + (a2 - b2)^2 + ... )
```

## A worked example

A new fruit weighs 150 g and has a sweetness score of 6. The training data, with distances already worked out:

```
   fruit   weight  sweetness   class     distance to (150, 6)
     A      148       7        apple          2.2
     B      153       5        apple          3.2
     C      155       8        orange         5.4
     D      140       3        orange        10.4
     E      170       6        orange        20.0

  k = 1:  nearest is A                 -> apple
  k = 3:  A, B, C  = apple, apple, orange   -> apple  (2 votes to 1)
  k = 5:  all five = 2 apples, 3 oranges    -> orange (3 votes to 2)
```

The answer **depends on k**. That makes `k` the crucial hyperparameter.

## Choosing k

```
  k = 1                       medium k                k very large

  every training point        smooth regions that     everything is given
  rules its own little        follow the real         the overall majority
  island; jagged boundary     pattern                 class; pattern lost

  OVERFITS                    good balance            UNDERFITS
  (high variance)                                     (high bias)
```

- With **k = 1** the model reproduces the training set perfectly — each point is its own nearest neighbour — so training accuracy is always 100%. But a single mislabelled or noisy point creates an island of wrong predictions around itself.
- With **large k**, noise is averaged away, but so eventually is the real structure. With `k` equal to the size of the whole training set, every prediction is simply the most common class.

The best `k` is found by trying several values and comparing accuracy on a **validation set**. Odd values are preferred for two-class problems because they cannot produce a tied vote.

## There is no training

k-NN is called a **lazy learner**. "Training" consists of storing the data; all the work happens at prediction time. That reverses the usual costs:

```
                      training            predicting
  most models         slow                fast
  k-NN                instant             slow (must scan all the data)
```

With a million training points, every single prediction needs a million distance calculations.

## Feature scaling is essential

Because k-NN relies entirely on distance, features measured in large units drown out the others.

**Worked example.** Two people are described by (income in pounds, age in years): `(30000, 25)` and `(31000, 60)`. The income difference is 1000; the age difference is 35. The distance is `sqrt(1000^2 + 35^2) = 1000.6` — the 35-year age gap contributes almost nothing. Yet a 35-year age difference is surely more significant than a £1,000 difference in salary.

The cure is to **standardise** every feature (convert to z-scores) so that each has a comparable spread before any distance is computed.

## The curse of dimensionality

In very high dimensions, distances behave strangely: every point becomes roughly equally far from every other, and the idea of a "nearest" neighbour loses meaning. k-NN works best with a modest number of informative features.

## k-NN for regression

The same idea predicts numbers: instead of voting, take the **mean** of the neighbours' values. If the 3 nearest houses sold for £200k, £220k and £240k, predict £220k.

## Strengths and weaknesses

```
  strengths                           weaknesses
  - trivially simple, no training     - slow predictions on large datasets
  - naturally handles many classes    - must store all the training data
  - boundaries can take any shape     - needs scaled features
                                      - struggles in high dimensions
```

> Try it: in the k-NN Lab (press 2), set k = 1 and look at the jagged islands, then raise k and watch the regions smooth out. Compare training and validation accuracy as you go.
%% PROBLEMS
Q: A query point is at (2, 2) and a training point is at (5, 6). What is the Euclidean distance between them?
A: num 5
V: sqrt((5 - 2)^2 + (6 - 2)^2)
H: Differences of 3 and 4.
S: d = sqrt(3^2 + 4^2) = sqrt(25) = **5**.

Q: A query point's five nearest training points, in order of distance, have the classes: red, blue, blue, red, red. What does k-NN predict with k = 3?
O: red
O: blue
O: It is a tie
A: mc B
H: Only the three closest get a vote.
S: The three nearest are red, blue, blue. Blue wins 2 votes to 1: the prediction is **blue**.

Q: With the same neighbours (red, blue, blue, red, red in order of distance), how many votes does red get when k = 5, and what is the prediction?
P: How many red votes are there with k = 5?
A: num 3
P: What is the prediction? Type red or blue.
A: text red
H: Now all five neighbours vote.
S: All five vote: red, blue, blue, red, red gives 3 red and 2 blue.
S: The prediction is **red** — different from the k = 3 answer. The choice of k matters.

Q: What is the training accuracy of a k-NN classifier with k = 1 (assuming no two identical points have different labels)? Give a percentage.
A: num 100
H: What is the nearest training point to a training point?
S: Each training point is its own nearest neighbour (distance 0), so it is always classified with its own label: **100%**.
S: This is why training accuracy alone says nothing about how well k = 1 will generalise.

Q: A k-NN regressor with k = 3 finds that the three nearest houses sold for £180k, £210k and £240k. What price does it predict, in thousands of pounds?
A: num 210
V: (180 + 210 + 240) / 3
H: For regression, average the neighbours' values.
S: Mean = (180 + 210 + 240) / 3 = 630 / 3 = **210** (thousand pounds).

Q: Two people are described by (income in pounds, age in years): (40000, 20) and (40500, 70). Without scaling, which feature dominates the Euclidean distance between them?
O: Age, because the difference of 50 years is very important
O: Income, because its numerical difference (500) is ten times larger than age's (50)
O: Neither: both contribute equally
A: mc B
H: The formula squares the raw numerical differences, whatever their units.
S: 500^2 = 250,000 while 50^2 = 2,500: income contributes a hundred times more to the squared distance. **Income dominates** purely because of its units — which is why features must be scaled first.

Q: As k increases from 1 towards the size of the whole training set, the model moves from...
O: underfitting towards overfitting
O: overfitting towards underfitting
O: It makes no difference
A: mc B
H: k = 1 memorises every point. What does a huge k do?
S: k = 1 follows every noisy point (overfitting); a very large k averages everything into the overall majority class (underfitting). So: **overfitting towards underfitting**.

Q: Why is k-NN called a "lazy learner"?
O: Because it is inaccurate
O: Because it does no work at training time — it just stores the data — and does all its computation when asked for a prediction
O: Because it only looks at one neighbour
A: mc B
H: Think about when the distance calculations happen.
S: There is no fitting step at all: **training is storing the data, and every prediction requires scanning it**.
%% LESSON: k-means clustering
# k-means clustering

Everything so far in this module has been supervised: every training example came with a label. Now the labels are taken away. Given nothing but the raw data points, can an algorithm discover that they fall into groups? This is **clustering**, the most common form of unsupervised learning, and **k-means** is its best-known algorithm.

## The goal

Divide the data into `k` groups (clusters) so that the points in each group are close to one another. Each cluster is represented by its **centroid** — the mean position of its points, its "centre of mass".

```
      before: unlabelled points            after: 3 clusters and centroids

      .  .                  . .            a  a                  c c
     . .  .               .  . .          a +  a               c  + c
       .       . .          .               a       b b          c
              . . .                                b + b
               .  .                                 b  b
```

## The algorithm

k-means alternates between two simple steps:

```
  0. INITIALISE   place k centroids (for example, on k random data points)

  1. ASSIGN       give every point to its nearest centroid

  2. UPDATE       move every centroid to the mean of its assigned points

  3. repeat steps 1 and 2 until the assignments stop changing
```

That is the whole algorithm. Each step can only improve the grouping, so it always settles down — usually within a handful of rounds.

## A complete worked example

Five points on a number line: `1, 2, 6, 7, 8`. We want `k = 2` clusters, and start the centroids at `c1 = 1` and `c2 = 2`.

```
  ROUND 1
  assign:   1 -> c1          (distance 0 beats distance 1)
            2 -> c2          (distance 0)
            6, 7, 8 -> c2    (each is nearer to 2 than to 1)
  update:   c1 = mean of {1}          = 1
            c2 = mean of {2, 6, 7, 8} = 23 / 4 = 5.75

  ROUND 2
  assign:   1 -> c1
            2 -> c1     (|2 - 1| = 1 beats |2 - 5.75| = 3.75)  <- changed!
            6, 7, 8 -> c2
  update:   c1 = mean of {1, 2}    = 1.5
            c2 = mean of {6, 7, 8} = 7

  ROUND 3
  assign:   nothing changes  ->  converged

  final clusters: {1, 2} with centroid 1.5 and {6, 7, 8} with centroid 7
```

Even from a poor start, two rounds were enough to find the natural grouping.

## What is being minimised: inertia

k-means has a loss function too. The **inertia** (or within-cluster sum of squares) is the total squared distance from each point to its own centroid:

```
  inertia = sum over all points of  (distance to its centroid)^2
```

For the result above: `(1 - 1.5)^2 + (2 - 1.5)^2 + (6 - 7)^2 + (7 - 7)^2 + (8 - 7)^2 = 0.25 + 0.25 + 1 + 0 + 1 = 2.5`.

Both steps reduce it. The assign step moves points to closer centroids; the update step uses the fact that the **mean** is the point minimising total squared distance. So the inertia never goes up — which is why the algorithm must converge.

## Choosing k: the elbow method

k-means needs to be told `k`. How do you choose? More clusters always means lower inertia — with one cluster per point the inertia is zero, which is useless. So look for the point of **diminishing returns**:

```
   inertia
     |
     | .
     |  \
     |   \
     |    '.
     |      '-.___  <- the "elbow": adding more clusters
     |            '''---.....____         barely helps after this
     +----+----+----+----+----+----  k
          1    2    3    4    5
```

Plot inertia against `k` and pick the `k` at the bend — the elbow.

## It depends on where you start

k-means only finds a **local** minimum. A bad set of starting centroids can leave it stuck in a poor arrangement — for example with two centroids sharing one real cluster while a third straddles two. The standard remedies are to run the algorithm several times from different random starts and keep the result with the lowest inertia, or to spread the starting centroids out deliberately (the "k-means++" method).

## Limitations

- You must choose `k` in advance.
- It assumes clusters are roughly round blobs of similar size; long thin or crescent-shaped clusters are split wrongly.
- It uses Euclidean distance, so — as with k-NN — features must be on comparable scales.
- Outliers drag centroids towards themselves, because the mean is sensitive to extreme values.

## Do not confuse k-means with k-NN

```
                   k-NN                          k-means
  type             supervised (needs labels)     unsupervised (no labels)
  task             classification / regression   clustering
  the "k" means    how many neighbours vote      how many clusters to find
  training         none (stores the data)        iterative assign / update
```

## Uses

Customer segmentation, grouping documents by topic, compressing an image's colour palette, and spotting anomalies (points far from every centroid).

> Try it: in the k-Means Lab (press 3), press `s` repeatedly to alternate the assign and update steps, and watch the centroids migrate. Press `r` to restart from different random centroids.
%% PROBLEMS
Q: Is k-means a supervised or an unsupervised method?
O: Supervised, because it uses labels to form clusters
O: Unsupervised, because it finds groups without any labels
A: mc B
H: Does the algorithm ever look at a label?
S: k-means uses only the positions of the points, never a label: it is **unsupervised**.

Q: A point is at (4, 4). Centroid A is at (1, 1) and centroid B is at (5, 6). Which centroid is the point assigned to?
P: What is the squared distance from the point to A?
A: num 18
V: (4 - 1)^2 + (4 - 1)^2
P: What is the squared distance from the point to B?
A: num 5
V: (4 - 5)^2 + (4 - 6)^2
P: Which centroid is nearer? Type A or B.
A: text B
H: Comparing squared distances gives the same winner as comparing distances.
S: To A: 3^2 + 3^2 = 18. To B: 1^2 + 2^2 = 5.
S: B is nearer, so the point joins cluster **B**.

Q: A cluster contains the points (1, 2), (3, 4) and (5, 0). Where does its centroid move to in the update step?
A: list 3, 2
H: Take the mean of the x-coordinates and the mean of the y-coordinates.
S: Mean x = (1 + 3 + 5) / 3 = 3. Mean y = (2 + 4 + 0) / 3 = 2.
S: The centroid moves to **(3, 2)**.

Q: Run k-means by hand on the 1-D points 2, 4, 10, 12 with k = 2, starting from centroids c1 = 2 and c2 = 4.
P: In the first assign step, 2 goes to c1, and 4, 10, 12 go to c2. After the update step, what is c2? (Give 2 d.p.)
A: num 8.67 ~0.006
V: (4 + 10 + 12) / 3
P: In the second assign step, the point 4 compares |4 - 2| = 2 with |4 - 8.67| = 4.67. Which centroid does it join now? Type c1 or c2.
A: text c1
P: After the second update step, what are the two centroids? Type c1 then c2.
A: list 3, 11
H: The clusters are now {2, 4} and {10, 12}.
S: Round 1: c1 = 2 and c2 = (4 + 10 + 12) / 3 = 8.67.
S: Round 2: the point 4 is nearer to 2 than to 8.67, so it switches to c1. Clusters: {2, 4} and {10, 12}.
S: Update: c1 = 3 and c2 = 11. Nothing changes after that: **(3, 11)**.

Q: The final clusters are {2, 4} with centroid 3 and {10, 12} with centroid 11. What is the inertia?
A: num 4
V: (2 - 3)^2 + (4 - 3)^2 + (10 - 11)^2 + (12 - 11)^2
H: Add up the squared distance from each point to its own centroid.
S: Each point is 1 away from its centroid: 1 + 1 + 1 + 1 = **4**.

Q: A dataset of 100 points is clustered with k = 100. The inertia is 0. Why is this not a useful result?
O: Because the algorithm has made an arithmetic error
O: Because every point is its own cluster, so nothing has been summarised or discovered
O: Because inertia cannot be 0
A: mc B
H: What does each "cluster" contain?
S: With one cluster per point, every point sits on its own centroid. The inertia is trivially 0 but **no grouping has been found**. This is why we look for an elbow rather than simply the lowest inertia.

Q: k-means is run twice on the same data with the same k, from different random starting centroids. The final inertias are 152.3 and 97.8. What does this show, and which result should be kept?
O: The algorithm is broken; keep neither
O: k-means can settle in different local minima; keep the run with inertia 97.8
O: k-means can settle in different local minima; keep the run with inertia 152.3
A: mc B
H: Lower inertia means tighter clusters.
S: The outcome depends on initialisation because k-means only finds a local minimum. **Keep the lower inertia, 97.8.**
