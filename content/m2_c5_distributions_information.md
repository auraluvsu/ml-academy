%% CHAPTER: Distributions, Bayes and information
%% LESSON: Expectation, variance rules and the binomial distribution
# Expectation, variance rules and the binomial distribution

A **random variable** is a number whose value depends on chance: the score on a die, the number of spam emails in the next ten, the error a model makes on a new example. Its **probability distribution** lists every value it can take and how likely each one is. This lesson gives you the two numbers that summarise any distribution, the rules for combining them, and the most useful distribution for counting successes.

## A distribution as a table

Roll a fair die and call the score `X`:

```
  x         1     2     3     4     5     6
  P(X=x)   1/6   1/6   1/6   1/6   1/6   1/6

  P(X=x)
   1/6 |  ##    ##    ##    ##    ##    ##
       +---------------------------------- x
          1     2     3     4     5     6
```

The probabilities always add up to 1.

## Expected value: the long-run average

The **expected value** (or mean) `E[X]` weights each value by its probability:

```
  E[X] = sum of  x x P(X=x)

  die:  E[X] = 1(1/6) + 2(1/6) + 3(1/6) + 4(1/6) + 5(1/6) + 6(1/6) = 21/6 = 3.5
```

You can never roll 3.5, but the average of many rolls settles there.

### Worked example: a prize draw

A ticket wins £10 with probability 0.1, £2 with probability 0.3 and nothing otherwise. Let `X` be the winnings:

```
  x          0      2      10
  P(X=x)    0.6    0.3    0.1

  E[X] = 0(0.6) + 2(0.3) + 10(0.1) = 0 + 0.6 + 1 = 1.6
```

If a ticket costs £2 you lose 40p per ticket on average.

## Rules for expectation

Expectation is **linear**:

```
  E[aX + b] = a E[X] + b
  E[X + Y]  = E[X] + E[Y]          (always, even if X and Y are related)
```

Doubling every prize doubles the expected winnings; adding a £1 bonus adds £1.

## Variance and its rules

**Variance** measures spread: the expected squared distance from the mean, `Var(X) = E[(X - mu)^2]`. A shortcut that is usually quicker:

```
  Var(X) = E[X^2] - (E[X])^2

  prize draw:  E[X^2] = 0^2(0.6) + 2^2(0.3) + 10^2(0.1) = 1.2 + 10 = 11.2
               Var(X) = 11.2 - 1.6^2 = 11.2 - 2.56 = 8.64
               standard deviation = sqrt(8.64) = 2.94
```

The rules differ from the ones for expectation:

```
  Var(aX + b) = a^2 Var(X)              adding b shifts but does not spread
  Var(X + Y)  = Var(X) + Var(Y)         only if X and Y are independent
```

Scaling by `a` scales the spread by `a`, so the variance (a squared quantity) by `a^2`.

## The binomial distribution

Repeat the same yes/no experiment `n` times, independently, with success probability `p` each time. The number of successes `X` follows the **binomial distribution**, written `X ~ B(n, p)`.

To get exactly `k` successes you need some arrangement of `k` successes and `n - k` failures. Each arrangement has probability `p^k (1 - p)^(n-k)`, and there are `choose(n, k)` of them (the number of ways to pick which `k` trials succeed):

```
  P(X = k) = choose(n, k) x p^k x (1 - p)^(n - k)

  choose(n, k) = n! / (k! (n - k)!)       e.g. choose(4, 2) = 6
```

### Worked example

A spam filter catches 70% of spam. Four spam emails arrive. What is the probability it catches exactly 3?

```
  n = 4, p = 0.7, k = 3

  P(X = 3) = choose(4, 3) x 0.7^3 x 0.3^1
           = 4 x 0.343 x 0.3 = 0.4116
```

Its mean and variance follow from adding `n` independent single trials, each with mean `p` and variance `p(1 - p)`:

```
  E[X] = n p            Var(X) = n p (1 - p)

  spam filter:  E[X] = 4(0.7) = 2.8      Var(X) = 4(0.7)(0.3) = 0.84
```

## Why this matters in machine learning

A model's accuracy on a test set is a binomial count divided by `n`. If the true accuracy is `p`, the measured accuracy has standard deviation `sqrt(p(1 - p) / n)`. On 100 test examples with `p = 0.9` that is 0.03, so two models scoring 89% and 91% may be no different at all. On 10,000 examples it shrinks to 0.003. Small test sets give noisy scores.

> Typing answers: type `choose(5, 2)` for the number of ways to choose 2 from 5, and `^` for powers.
%% PROBLEMS
Q: What is the expected score when a fair six-sided die is rolled?
A: num 3.5
V: (1 + 2 + 3 + 4 + 5 + 6) / 6
H: Multiply each score by its probability 1/6 and add.
S: E[X] = (1 + 2 + 3 + 4 + 5 + 6) x 1/6 = 21/6 = **3.5**.

Q: A random variable X takes the value 0 with probability 0.5, 1 with probability 0.3 and 2 with probability 0.2.
P: Find E[X].
A: num 0.7
V: 0*0.5 + 1*0.3 + 2*0.2
P: Find E[X^2].
A: num 1.1
V: 0^2*0.5 + 1^2*0.3 + 2^2*0.2
P: Find Var(X).
A: num 0.61
V: 1.1 - 0.7^2
H: E[X^2] squares each value before weighting it: 0, 1 and 4.
H: Var(X) = E[X^2] - (E[X])^2.
S: E[X] = 0(0.5) + 1(0.3) + 2(0.2) = **0.7**.
S: E[X^2] = 0(0.5) + 1(0.3) + 4(0.2) = **1.1**.
S: Var(X) = 1.1 - 0.7^2 = 1.1 - 0.49 = **0.61**.

Q: E[X] = 4 and Var(X) = 9. Let Y = 3X - 2.
P: Find E[Y].
A: num 10
V: 3*4 - 2
P: Find Var(Y).
A: num 81
V: 3^2 * 9
H: Expectation is linear: E[aX + b] = a E[X] + b.
H: Variance ignores the shift and scales by the square: Var(aX + b) = a^2 Var(X).
S: E[Y] = 3(4) - 2 = **10**.
S: Var(Y) = 3^2 x 9 = **81**. (The standard deviation goes from 3 to 9.)

Q: A fair coin is tossed 5 times. What is the probability of exactly 2 heads?
A: num 0.3125
V: choose(5, 2) * 0.5^2 * 0.5^3
H: X ~ B(5, 0.5). Use P(X = k) = choose(n, k) p^k (1 - p)^(n - k).
H: choose(5, 2) = 10.
S: P(X = 2) = choose(5, 2) x 0.5^2 x 0.5^3 = 10 / 32 = **0.3125**.

Q: Each email is spam with probability 0.2, independently. In a batch of 3 emails, what is the probability that at least one is spam?
A: num 0.488
V: 1 - 0.8^3
H: "At least one" is everything except "none".
H: P(none are spam) = 0.8^3.
S: P(no spam) = 0.8^3 = 0.512.
S: P(at least one) = 1 - 0.512 = **0.488**.

Q: A classifier is correct on 90% of examples. It is tested on 20 independent examples.
P: What is the expected number of correct answers?
A: num 18
V: 20 * 0.9
P: What is the variance of the number correct?
A: num 1.8
V: 20 * 0.9 * 0.1
H: The number correct is binomial with n = 20 and p = 0.9.
S: E[X] = np = 20 x 0.9 = **18**.
S: Var(X) = np(1 - p) = 20 x 0.9 x 0.1 = **1.8**, a standard deviation of about 1.34 answers.

Q: When does Var(X + Y) = Var(X) + Var(Y) hold?
O: Always
O: When X and Y are independent
O: Only when X and Y have the same mean
O: Never; variances cannot be added
A: mc B
H: Compare with the rule for expectation, which holds always.
S: The rule needs **independence** (B). If X and Y tend to move together, their sum spreads out more than the two variances add up to.

Q: A biased coin lands heads with probability 0.6. It is tossed 4 times. Find the probability of exactly 3 heads.
A: num 0.3456
V: choose(4, 3) * 0.6^3 * 0.4
H: There are choose(4, 3) = 4 ways to place the single tail.
S: P(X = 3) = 4 x 0.6^3 x 0.4 = 4 x 0.216 x 0.4 = **0.3456**.

%% LESSON: Bayes' theorem in depth: odds, updating and naive Bayes
# Bayes' theorem in depth: odds, updating and naive Bayes

Lesson 2.4.1 introduced Bayes' theorem and the base-rate fallacy. This lesson turns it into a working tool. You will learn a form of the theorem that makes updating a one-line multiplication, see how evidence accumulates, and build a small naive Bayes classifier by hand, which is the method behind early spam filters.

## Odds

The **odds** of an event compare how likely it is to happen with how likely it is not to:

```
  odds = p / (1 - p)          p = odds / (1 + odds)

  p = 0.5    ->  odds = 1      ("evens", 1 to 1)
  p = 0.75   ->  odds = 3      (3 to 1 on)
  p = 0.2    ->  odds = 0.25   (1 to 4)
```

## Bayes' theorem with odds

Write Bayes' theorem once for a hypothesis `H` and once for "not H", then divide one by the other. `P(E)` cancels and what is left is remarkably simple:

```
  posterior odds  =  prior odds  x  likelihood ratio

                          P(E | H)
  likelihood ratio  =  -------------
                        P(E | not H)
```

The **likelihood ratio** measures how much more probable the evidence is if `H` is true than if it is false. A ratio above 1 makes `H` more believable, below 1 less.

### Worked example: the medical test again

A disease affects 1% of people. The test is positive for 90% of people with it and 5% of people without it.

```
  prior odds        = 0.01 / 0.99 = 1/99
  likelihood ratio  = 0.90 / 0.05 = 18
  posterior odds    = 18/99 = 0.1818

  P(disease | +)    = 0.1818 / 1.1818 = 0.154
```

The same 15% as in lesson 2.4.1, with less arithmetic.

## Updating on more evidence

Today's posterior is tomorrow's prior. If a second, independent test also comes back positive, multiply by the likelihood ratio again:

```
  after test 1:   odds = 1/99  x 18 = 18/99
  after test 2:   odds = 18/99 x 18 = 324/99 = 3.27

  P(disease | two positives) = 324 / (324 + 99) = 0.766

  odds:  0.010 --x18--> 0.18 --x18--> 3.27
  prob:   1%             15%           77%
```

Each piece of independent evidence multiplies the odds. This is why a second opinion can change a diagnosis so much.

## Naive Bayes: Bayes with many clues

A spam filter sees many words at once. For each class it multiplies the prior by the likelihood of each word, **assuming the words are independent once you know the class**. That assumption is clearly false (words come in phrases), which is why the method is called **naive Bayes**, but it works surprisingly well.

```
  score(class) = P(class) x P(word1 | class) x P(word2 | class) x ...

  P(class | words) = score(class) / (sum of the scores of all classes)
```

### Worked example

From training data:

```
                        spam    not spam
  P(class)               0.4      0.6
  P("prize" | class)     0.3      0.01
  P("meeting" | class)   0.05     0.2
```

An email contains both "prize" and "meeting":

```
  score(spam)     = 0.4 x 0.3  x 0.05 = 0.0060
  score(not spam) = 0.6 x 0.01 x 0.2  = 0.0012

  P(spam | both)  = 0.0060 / (0.0060 + 0.0012) = 0.833
```

"meeting" pulls towards not spam, but "prize" is 30 times more likely in spam, and that wins.

## Two practical fixes

**Smoothing.** If a word never appeared in the not-spam training emails, its estimated probability is 0 and one word would rule the class out for ever. **Laplace smoothing** adds 1 to every count:

```
  P(word | class) = (count of word in class + 1) / (words in class + vocabulary size)
```

**Logarithms.** Multiplying hundreds of small probabilities underflows to zero on a computer. Real classifiers add logarithms instead, `ln(score) = ln P(class) + sum of ln P(word | class)`, which compares the classes in the same order.

> Typing answers: fractions such as `4/13` are fine.
%% PROBLEMS
Q: An event has probability 0.2. What are its odds?
A: num 0.25
V: 0.2 / (1 - 0.2)
H: odds = p / (1 - p).
S: odds = 0.2 / 0.8 = **0.25** (1 to 4).

Q: The odds of an event are 3. What is its probability?
A: num 0.75
V: 3 / (1 + 3)
H: p = odds / (1 + odds).
S: p = 3 / 4 = **0.75**.

Q: A test is positive for 80% of people with a condition and for 10% of people without it. What is the likelihood ratio of a positive result?
A: num 8
V: 0.8 / 0.1
H: Divide P(positive | condition) by P(positive | no condition).
S: likelihood ratio = 0.8 / 0.1 = **8**: a positive result is 8 times as likely if the condition is present.

Q: A hypothesis has prior probability 0.1. Evidence arrives with likelihood ratio 4.
P: What are the prior odds?
A: num 1/9 ~0.001
V: 0.1 / 0.9
P: What is the posterior probability?
A: num 4/13 ~0.002
V: (4/9) / (1 + 4/9)
H: Prior odds = 0.1 / 0.9. Multiply by the likelihood ratio, then turn the odds back into a probability.
S: Prior odds = 0.1 / 0.9 = **1/9**.
S: Posterior odds = 1/9 x 4 = 4/9.
S: Posterior probability = (4/9) / (1 + 4/9) = **4/13**, about 0.308.

Q: A disease affects 1% of people, and a test has likelihood ratio 18 for a positive result. A patient tests positive twice, on independent tests. What is the probability they have the disease? (Give a decimal to 3 d.p.)
A: num 0.766 ~0.001
V: 324 / (324 + 99)
H: Multiply the prior odds 1/99 by 18 twice.
S: Odds after two positives = 1/99 x 18 x 18 = 324/99.
S: P = 324 / (324 + 99) = 324/423 = **0.766**.

Q: A naive Bayes filter has P(spam) = 0.5, P(w1 | spam) = 0.2, P(w2 | spam) = 0.1, P(w1 | not spam) = 0.05 and P(w2 | not spam) = 0.1. An email contains w1 and w2.
P: Find the spam score P(spam) x P(w1 | spam) x P(w2 | spam).
A: num 0.01
V: 0.5 * 0.2 * 0.1
P: Find the not-spam score.
A: num 0.0025
V: 0.5 * 0.05 * 0.1
P: Find P(spam | w1 and w2).
A: num 0.8
V: 0.01 / (0.01 + 0.0025)
H: Divide the spam score by the total of both scores.
S: score(spam) = 0.5 x 0.2 x 0.1 = **0.01**.
S: score(not spam) = 0.5 x 0.05 x 0.1 = **0.0025**.
S: P(spam | both) = 0.01 / 0.0125 = **0.8**. Only w1 tells the classes apart; w2 is equally likely in both.

Q: The word "invoice" never appears in the 50 words of not-spam training text, and the vocabulary has 10 words. With Laplace smoothing, what is P("invoice" | not spam)?
A: num 1/60 ~0.0005
V: (0 + 1) / (50 + 10)
H: (count + 1) / (words in class + vocabulary size).
S: P = (0 + 1) / (50 + 10) = **1/60**, small but not zero, so one unseen word can no longer rule out the class.

Q: Why do practical naive Bayes classifiers add logarithms of probabilities instead of multiplying the probabilities?
O: Logarithms make the classifier more accurate
O: Multiplying many small probabilities underflows to zero on a computer
O: The probabilities would otherwise add up to more than 1
O: Logarithms remove the need for a prior
A: mc B
S: A product of hundreds of probabilities is too small to store as a floating-point number and becomes 0 (B). Sums of logarithms compare the classes in the same order without underflowing.

%% LESSON: Entropy, cross-entropy and KL divergence
# Entropy, cross-entropy and KL divergence

How surprised should you be by an outcome? How uncertain is a prediction? How far is a model's predicted distribution from the truth? **Information theory** answers all three with one idea, the logarithm of a probability. It is also where the most common loss function in machine learning comes from.

## Surprise

An unlikely outcome tells you more than a likely one. The **information** (or surprise) of an outcome with probability `p` is

```
  I = -log2(p)   bits

  p = 1      ->  0 bits     (certain: no surprise at all)
  p = 1/2    ->  1 bit      (a fair coin)
  p = 1/8    ->  3 bits     (one of eight equally likely outcomes)
  p = 1/1024 -> 10 bits
```

Halving the probability adds one bit. With natural logarithms the unit is the **nat** instead of the bit.

## Entropy: average surprise

The **entropy** of a distribution is the expected surprise:

```
  H(p) = - sum of  p(x) log2 p(x)

  fair coin (0.5, 0.5):    H = -(0.5 log2 0.5 + 0.5 log2 0.5)    = 1 bit
  biased coin (0.9, 0.1):  H = -(0.9 log2 0.9 + 0.1 log2 0.1)    = 0.469 bits
  certain (1, 0):          H = 0 bits
  fair 4-sided die:        H = log2 4                             = 2 bits
```

Entropy is largest when every outcome is equally likely and zero when the outcome is certain. It measures **uncertainty**.

```
  entropy of a coin with P(heads) = p

  1.0 |            ***
      |        **       **
  0.5 |     *               *
      |   *                   *
  0.0 | *                       *
      +--------------------------- p
        0          0.5          1
```

## Cross-entropy: surprise under the wrong model

Suppose outcomes really follow `p`, but you believe `q` and measure your surprise with it. The average surprise is the **cross-entropy**:

```
  H(p, q) = - sum of  p(x) log q(x)
```

It is never smaller than `H(p)`, and equals it only when `q = p`. Believing the wrong thing costs you extra surprise.

### Worked example

A fair coin (`p = 0.5, 0.5`), but you believe heads has probability 0.25:

```
  H(p, q) = -(0.5 log2 0.25 + 0.5 log2 0.75)
          = 0.5(2) + 0.5(0.415) = 1.208 bits

  versus H(p) = 1 bit, so the wrong belief costs 0.208 bits per toss
```

## KL divergence: the extra cost

That extra cost is the **KL divergence** (Kullback-Leibler) from `p` to `q`:

```
  D(p || q) = H(p, q) - H(p) = sum of  p(x) log( p(x) / q(x) )
```

- It is never negative, and zero only when `q = p`.
- It is **not symmetric**: `D(p || q)` and `D(q || p)` are usually different, so it is not a true distance.

## Why classifiers minimise cross-entropy

A classifier outputs a distribution `q` over the classes; the true label is a distribution `p` that puts probability 1 on the right class (a **one-hot** vector). Then `H(p) = 0`, and the cross-entropy is just the surprise at the right answer:

```
  classes:     cat    dog    bird
  true p:       0      1      0
  model q:     0.7    0.2    0.1

  loss = H(p, q) = -ln(0.2) = 1.609 nats      (machine learning uses ln)
```

Since `H(p)` is 0, minimising cross-entropy is the same as minimising the KL divergence from the truth to the model.

With two classes and `q` the predicted probability of class 1, the sum has just two terms. That is **binary cross-entropy**, the loss from lesson 4.3.2:

```
  BCE = -( y ln q + (1 - y) ln(1 - q) )
```

> Typing answers: `log2(8)` and `ln(0.2)` both work.
%% PROBLEMS
Q: How many bits of information does an outcome with probability 1/8 carry?
A: num 3
V: -log2(1/8)
H: I = -log2(p).
S: I = -log2(1/8) = log2(8) = **3** bits.

Q: What is the entropy, in bits, of a fair 4-sided die?
A: num 2
V: log2(4)
H: Each of the 4 outcomes has probability 1/4 and surprise log2(4).
S: H = 4 x (1/4) x log2(4) = **2** bits.

Q: Find the entropy, in bits, of the distribution (0.5, 0.25, 0.25).
A: num 1.5
V: -(0.5*log2(0.5) + 0.25*log2(0.25) + 0.25*log2(0.25))
H: The surprises are 1, 2 and 2 bits.
S: H = 0.5(1) + 0.25(2) + 0.25(2) = **1.5** bits.

Q: The true distribution is p = (0.5, 0.5) and a model predicts q = (0.25, 0.75).
P: Find the cross-entropy H(p, q) in bits, to 3 d.p.
A: num 1.208 ~0.001
V: -(0.5*log2(0.25) + 0.5*log2(0.75))
P: Find the KL divergence D(p || q) in bits, to 3 d.p.
A: num 0.208 ~0.001
V: 0.5*log2(0.5/0.25) + 0.5*log2(0.5/0.75)
H: H(p, q) = -sum p log2 q.
H: D(p || q) = H(p, q) - H(p), and H(p) = 1 bit here.
S: H(p, q) = 0.5 x 2 + 0.5 x 0.415 = **1.208** bits.
S: D(p || q) = 1.208 - 1 = **0.208** bits.

Q: A classifier predicts (cat, dog, bird) probabilities (0.7, 0.2, 0.1). The true label is dog. What is the cross-entropy loss in nats, to 3 d.p.?
A: num 1.609 ~0.001
V: -ln(0.2)
H: With a one-hot label, the loss is minus the log of the probability given to the right class.
S: loss = -ln(0.2) = **1.609** nats. The model was fairly confident in the wrong class, so the loss is high.

Q: A binary classifier predicts q = 0.9 for an example whose label is y = 1. What is the binary cross-entropy, to 3 d.p.?
A: num 0.105 ~0.001
V: -ln(0.9)
H: BCE = -(y ln q + (1 - y) ln(1 - q)); with y = 1 only the first term remains.
S: BCE = -ln(0.9) = **0.105**, small because the prediction was confident and right.

Q: Which statement about the KL divergence D(p || q) is true?
O: It is symmetric: D(p || q) = D(q || p)
O: It is never negative
O: It can be negative when q is a better model than p
O: It always equals the entropy of p
A: mc B
S: D(p || q) = H(p, q) - H(p), and cross-entropy is never smaller than entropy, so it is **never negative** (B). It is zero only when q = p, and it is not symmetric.
