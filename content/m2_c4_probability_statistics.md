%% CHAPTER: Probability and statistics for ML
%% LESSON: Conditional probability and Bayes' theorem
# Conditional probability and Bayes' theorem

New information changes probabilities. The chance that an email is spam is one thing; the chance that it is spam **given that it contains the word "prize"** is quite another. Updating beliefs in the light of evidence is what learning from data means, and Bayes' theorem is the rule for doing it correctly.

## Conditional probability

`P(A | B)` is read "the probability of A **given** B". It is the probability of A when we already know B has happened. Knowing B shrinks the world of possibilities to just the cases where B is true.

A **two-way table** makes this concrete. Here are 100 emails:

```
                 contains "prize"    no "prize"     total
  spam                 18                 2           20
  not spam              6                74           80
  total                24                76          100
```

- `P(spam) = 20/100 = 0.2` — out of everything.
- `P(spam | prize) = 18/24 = 0.75` — out of only the 24 emails containing "prize".

The condition changes the **denominator**. As a formula:

```
  P(A | B) = P(A and B) / P(B)

  P(spam | prize) = (18/100) / (24/100) = 18/24 = 0.75
```

## The order matters

`P(A | B)` and `P(B | A)` are different questions with different answers. From the table:

```
  P(prize | spam) = 18/20 = 0.90     of spam emails, how many say "prize"?
  P(spam | prize) = 18/24 = 0.75     of "prize" emails, how many are spam?
```

Confusing the two is one of the most common errors in reasoning about evidence. (Most professional footballers are men; that does not mean most men are professional footballers.)

## The multiplication rule and independence

Rearranging the definition gives a rule for "and":

```
  P(A and B) = P(A | B) x P(B)
```

Two events are **independent** if knowing one tells you nothing about the other: `P(A | B) = P(A)`. Only then does the rule reduce to the simple `P(A and B) = P(A) x P(B)` from Module 1.

## Bayes' theorem

Often we know `P(evidence | cause)` but want `P(cause | evidence)`. Bayes' theorem flips the condition around:

```
                P(B | A) x P(A)
  P(A | B) =  -------------------
                     P(B)
```

Each part has a name:

- `P(A)` — the **prior**: what we believed before seeing the evidence.
- `P(B | A)` — the **likelihood**: how probable the evidence is if A is true.
- `P(A | B)` — the **posterior**: our updated belief after seeing the evidence.
- `P(B)` — the overall probability of the evidence.

## The classic worked example: a medical test

A disease affects 1% of people. A test detects it 90% of the time when it is present, but also gives a false positive for 5% of healthy people. You test positive. How worried should you be?

Most people guess about 90%. Let us count instead, imagining 10,000 people:

```
                      10,000 people
                     /             \
          100 have it (1%)       9,900 do not (99%)
            /       \               /          \
     90 test +    10 test -    495 test +    9,405 test -
     (90%)                     (5%)

  total positives = 90 + 495 = 585
  P(disease | positive) = 90 / 585 = 0.154    about 15%
```

Only about 15%. The disease is so rare that the false positives from the huge healthy group outnumber the true positives from the small sick group. The same calculation with the formula:

```
  P(D | +) =        0.9 x 0.01               0.009
              --------------------------- = -------- = 0.154
              0.9 x 0.01 + 0.05 x 0.99       0.0585
```

The bottom line, `P(+)`, adds up the two ways of testing positive: sick and correctly flagged, or healthy and wrongly flagged.

## Why the prior matters

Ignoring how rare something is to begin with is called the **base-rate fallacy**. A fraud detector that is "99% accurate" will still raise mostly false alarms if only one transaction in 10,000 is fraudulent. Whenever a class is rare, check the base rate before trusting a positive result.

## Bayes in machine learning

- The **Naive Bayes** spam filter applies the theorem directly: it learns `P(word | spam)` from data and flips it to get `P(spam | words)`.
- More broadly, a trained classifier is an estimate of `P(label | features)` — a conditional probability.
- "Prior" and "posterior" are the vocabulary of all Bayesian machine learning.

> Typing answers: fractions such as `18/24` are fine, and so are decimals.
%% PROBLEMS
Q: Using the email table from the lesson (20 spam emails, of which 18 contain "prize"; 80 non-spam emails, of which 6 contain "prize"): what is P(not spam | prize)?
A: num 0.25
V: 6 / (18 + 6)
H: Restrict attention to the 24 emails containing "prize". How many of those are not spam?
S: 24 emails contain "prize"; 6 of them are not spam.
S: P(not spam | prize) = 6/24 = **0.25**.
S: (This is 1 - 0.75, as it must be.)

Q: In a class of 30 students, 12 play football and 5 of those footballers also play chess. What is P(chess | football)?
A: num 5/12 ~0.005
V: 5 / 12
H: Given that the student plays football, the denominator is the 12 footballers.
S: Among the 12 footballers, 5 play chess.
S: P(chess | football) = **5/12** (about 0.417).

Q: P(B) = 0.4 and P(A | B) = 0.3. Find P(A and B).
A: num 0.12
V: 0.3 * 0.4
H: P(A and B) = P(A | B) x P(B).
S: P(A and B) = 0.3 x 0.4 = **0.12**.

Q: A disease affects 2% of a population. A test is positive for 95% of people who have it and for 10% of people who do not. Find the probability that a person who tests positive actually has the disease.
P: Imagine 1,000 people. How many have the disease?
A: num 20
V: 1000 * 0.02
P: How many of those 20 test positive (true positives)?
A: num 19
V: 20 * 0.95
P: How many of the 980 healthy people test positive (false positives)?
A: num 98
V: 980 * 0.10
P: So P(disease | positive) = 19 / (19 + 98). Give this as a decimal to 2 d.p.
A: num 0.16 ~0.006
V: (0.95 * 0.02) / (0.95 * 0.02 + 0.10 * 0.98)
H: Posterior = true positives ÷ all positives.
S: Out of 1,000 people: 20 have the disease, 980 do not.
S: True positives: 95% of 20 = 19. False positives: 10% of 980 = 98.
S: P(disease | positive) = 19 / (19 + 98) = 19/117 = **0.16**.
S: Even with a good test, a positive result here is right only about one time in six, because the disease is rare.

Q: Use Bayes' theorem directly: P(A) = 0.3, P(B | A) = 0.8 and P(B) = 0.4. Find P(A | B).
A: num 0.6
V: 0.8 * 0.3 / 0.4
H: P(A | B) = P(B | A) x P(A) ÷ P(B).
S: P(A | B) = 0.8 x 0.3 / 0.4 = 0.24 / 0.4 = **0.6**.

Q: In Bayes' theorem, what is the name for P(A) — the probability of the hypothesis before any evidence is seen?
O: The posterior
O: The likelihood
O: The prior
O: The evidence
A: mc C
H: It is what you believe "prior to" seeing the data.
S: P(A) is the **prior**. After the evidence is taken into account it becomes the posterior, P(A | B).

Q: 1 in 1,000 transactions is fraudulent. A detector flags 99% of frauds and wrongly flags 1% of honest transactions. Out of 100,000 transactions, roughly what fraction of the flagged ones are actually fraud?
O: About 99%
O: About 50%
O: About 9%
O: About 1%
A: mc C
H: Count: 100 frauds (99 flagged); 99,900 honest (about 999 flagged).
S: Frauds: 100, of which 99 are flagged. Honest: 99,900, of which 1% = 999 are flagged.
S: Fraction of flags that are real = 99 / (99 + 999) = 99/1098, **about 9%**.
S: This is the base-rate fallacy in action: a rare class means most alarms are false.
%% LESSON: Variance and standard deviation
# Variance and standard deviation

The mean tells you where the middle of your data is. It says nothing about how tightly the data clusters around that middle — and in machine learning the spread is often what matters. Is the model's error consistently small, or usually tiny with occasional disasters? Are the input features on similar scales? **Variance** and **standard deviation** are the tools for measuring spread.

## Same mean, different spread

Two archers each shoot five arrows, scored by distance from the left edge of the target in cm:

```
  Archer A:   48  49  50  51  52        mean = 50
  Archer B:   30  40  50  60  70        mean = 50

  A:  ....................xxxxx....................
  B:  ..........x....x....x....x....x..............
```

Both average 50, but A is far more consistent. The range (4 versus 40) captures this crudely, yet it uses only two values and is wrecked by a single outlier. We want a measure that uses every data point.

## Building the variance step by step

The idea: measure how far each value is from the mean, and average those distances.

**Worked example.** Find the variance and standard deviation of `2, 4, 4, 4, 5, 5, 7, 9`.

```
  Step 1: the mean       (2+4+4+4+5+5+7+9) / 8 = 40 / 8 = 5

  Step 2-3: deviations from the mean, then square them

     value x      x - mean     (x - mean)^2
        2           -3              9
        4           -1              1
        4           -1              1
        4           -1              1
        5            0              0
        5            0              0
        7            2              4
        9            4             16
                  ---------      ---------
     totals          0             32

  Step 4: variance = mean of the squared deviations = 32 / 8 = 4
  Step 5: standard deviation = sqrt(variance) = sqrt(4) = 2
```

## Why square?

Look at the middle column: the deviations add up to **zero**. They always do — the positives and negatives cancel exactly, because the mean is the balance point. Squaring fixes that by making every term positive. It also punishes large deviations much more than small ones (a deviation of 4 contributes 16; a deviation of 1 contributes only 1).

## The formulas

Using the Greek letters statisticians use — `mu` for the mean and `sigma` for the standard deviation:

```
                  sum of (x - mu)^2
  variance   =   -------------------         written  sigma^2
                         n

  standard deviation = sqrt(variance)        written  sigma
```

## Why take the square root?

Variance is in **squared units**. If the data is in centimetres, the variance is in square centimetres, which is awkward to interpret. The standard deviation returns to the original units: "the scores typically differ from the mean by about 2" is a statement you can picture.

## Interpreting standard deviation

- **Small** standard deviation: values huddle close to the mean. Consistent.
- **Large** standard deviation: values are widely scattered. Variable.
- **Zero**: every value is identical.

For the archers, A has standard deviation about 1.4 and B about 14.1 — ten times the spread.

## Population versus sample

If your data is only a **sample** from a larger population, dividing by `n` slightly underestimates the true spread. Statisticians correct for this by dividing by `n - 1` instead (the "sample variance"). With large data sets the difference is negligible. In this course, unless told otherwise, divide by `n`.

## Standardising: the z-score

To compare values measured on different scales, convert each to "how many standard deviations from the mean":

```
  z = (x - mu) / sigma
```

A z-score of 0 is exactly average; +2 is two standard deviations above; -1 is one below.

**Worked example.** Exam scores have mean 60 and standard deviation 8. A score of 76 has `z = (76 - 60) / 8 = 2`: two standard deviations above average.

## Why this matters for ML

- **Feature scaling.** Before training, each input feature is usually standardised (replaced by its z-score) so that all features have mean 0 and standard deviation 1. Otherwise a feature measured in large units — house size in square metres — would dominate one measured in small units — number of bedrooms — and gradient descent would struggle.
- **Mean squared error** is built exactly like variance: square the deviations (errors) and average them.
- **Bias and variance** of a model — its tendency to be consistently wrong versus erratically wrong — is the central trade-off in Module 4.

> Typing answers: `sqrt(8)` is accepted where a decimal is expected.
%% PROBLEMS
Q: Find the variance of the data set 1, 3, 5, 7, 9 (divide by n).
P: What is the mean?
A: num 5
V: (1 + 3 + 5 + 7 + 9) / 5
P: The deviations from the mean are -4, -2, 0, 2, 4. What is the sum of their squares?
A: num 40
V: (-4)^2 + (-2)^2 + 0^2 + 2^2 + 4^2
P: Divide by n = 5. What is the variance?
A: num 8
V: ((1-5)^2 + (3-5)^2 + (5-5)^2 + (7-5)^2 + (9-5)^2) / 5
H: Variance = mean of the squared deviations.
S: Mean = 25/5 = 5.
S: Squared deviations: 16, 4, 0, 4, 16, which total 40.
S: Variance = 40 / 5 = **8**.

Q: A data set has variance 49. What is its standard deviation?
A: num 7
V: sqrt(49)
H: Standard deviation = square root of the variance.
S: The standard deviation is the square root of the variance: sqrt(49) = **7**.
S: Unlike the variance, it is in the same units as the data.

Q: Find the standard deviation of 4, 4, 4, 4.
A: num 0
H: How far is each value from the mean?
S: Every value equals the mean (4), so every deviation is 0. The standard deviation is **0**: there is no spread at all.

Q: Find the standard deviation of 2, 6 (divide by n).
A: num 2
V: sqrt(((2-4)^2 + (6-4)^2) / 2)
H: Mean = 4. Deviations are -2 and 2.
S: Mean = 4. Squared deviations: 4 and 4. Variance = 8 / 2 = 4.
S: Standard deviation = sqrt(4) = **2**.

Q: Why do we square the deviations when calculating variance, rather than just averaging them?
O: Because squaring makes the numbers smaller
O: Because the plain deviations always add up to zero
O: Because squares are easier to add
A: mc B
H: Try adding the deviations in any example.
S: Deviations above and below the mean cancel exactly, so their sum is always 0. Squaring makes each term positive, so **the spread no longer cancels out**.

Q: Exam scores have mean 60 and standard deviation 8. What is the z-score of a mark of 48?
A: num -1.5
V: (48 - 60) / 8
H: z = (x - mean) ÷ standard deviation.
S: z = (48 - 60) / 8 = -12 / 8 = **-1.5**.
S: The mark is one and a half standard deviations below average.

Q: A feature "house size" has mean 100 and standard deviation 25. After standardising, what value does a house of size 150 become?
A: num 2
V: (150 - 100) / 25
H: Standardising means replacing each value with its z-score.
S: z = (150 - 100) / 25 = **2**.
S: After standardising, the whole feature has mean 0 and standard deviation 1.
%% LESSON: The normal distribution
# The normal distribution

Measure the heights of a thousand adults, the weights of a thousand apples or the errors in a thousand careful measurements, and the histogram takes on the same shape: a symmetric hump, tall in the middle and tailing off on both sides. This is the **normal distribution** — the bell curve — and it is the most important distribution in statistics and machine learning.

## The shape

```
                         . - ' ' - .
                      .'             '.
                    .'                 '.
                  .'                     '.
               ..'                         '..
          ...-'                               '-...
   ------+------+------+------+------+------+------+------
       mu-3s  mu-2s  mu-s    mu    mu+s  mu+2s  mu+3s
```

Its properties:

- It is **symmetric** about the mean — so the mean, median and mode are all equal.
- Values near the mean are most common; extreme values become rapidly rarer.
- The curve never quite touches the axis, but the tails are vanishingly thin.
- The total area under the curve is 1, because it represents all the probability.

## Just two numbers

A normal distribution is completely described by its mean `mu` (where the peak sits) and its standard deviation `sigma` (how wide the bell is). We write `N(mu, sigma^2)`.

```
       small sigma: tall, narrow         large sigma: low, wide
              _                               ____
             / \                          _.-'    '-._
            /   \                      .-'            '-.
       ____/     \____            __.-'                  '-.__
```

Changing `mu` slides the bell left or right; changing `sigma` squeezes or stretches it.

## The 68 - 95 - 99.7 rule

For every normal distribution, the same percentages of data fall within 1, 2 and 3 standard deviations of the mean:

```
  within 1 sigma of the mean:   about 68%
  within 2 sigma of the mean:   about 95%
  within 3 sigma of the mean:   about 99.7%

            |<------------- 99.7% ------------->|
                  |<-------- 95% -------->|
                        |<-- 68% -->|
   ------+------+------+------+------+------+------+----
       mu-3s  mu-2s  mu-s    mu    mu+s  mu+2s  mu+3s
```

**Worked example.** Adult heights are normally distributed with mean 170 cm and standard deviation 10 cm.

```
  about 68% of people are between 160 and 180 cm    (170 ± 10)
  about 95% are between 150 and 190 cm              (170 ± 20)
  about 99.7% are between 140 and 200 cm            (170 ± 30)
```

Using symmetry: 95% lie within 2 sigma, so 5% lie outside — 2.5% in each tail. Only about 2.5% of people are taller than 190 cm.

## z-scores again

To locate a value on any normal distribution, convert it to a z-score, `z = (x - mu) / sigma`. This turns every normal distribution into the **standard normal** with mean 0 and standard deviation 1. A height of 185 cm has `z = (185 - 170) / 10 = 1.5`.

A z-score beyond about ±3 marks a value so unusual (less than 0.3% chance) that it is often treated as an outlier.

## Probability is area

For a continuous quantity like height, the probability of an exact value (precisely 170.000... cm) is zero. Instead we ask for the probability of a **range**, which is the area under the curve over that range. The 68-95-99.7 rule is just a table of three such areas.

## The formula (for reference)

The height of the curve at `x` is

```
               1             ( -(x - mu)^2 )
  f(x) = --------------  exp ( ------------- )
         sigma sqrt(2pi)     (  2 sigma^2   )
```

You need not memorise it, but notice its ingredients: the exponential function, and inside it a **squared distance from the mean**. That squared term is the reason "normally distributed errors" and "minimising squared error" are two sides of the same coin.

## Why "normal" is everywhere: the central limit theorem

When many small, independent effects add together, their total is approximately normally distributed, **whatever** the individual effects look like. Height is the sum of many genetic and environmental nudges; measurement error is the sum of many tiny disturbances. Roll one dice and every outcome is equally likely; add up ten dice and the totals form a bell.

## The normal distribution in ML

- **Weight initialisation.** A neural network's weights start as small random numbers, usually drawn from a normal distribution centred on 0.
- **Noise.** Real data is modelled as "true pattern + normally distributed noise". The synthetic housing data in this course's capstone is generated exactly that way.
- **Standardising** features assumes roughly bell-shaped data and re-centres it on 0 with spread 1.
- **Anomaly detection** flags points many standard deviations from the mean.
%% PROBLEMS
Q: A normal distribution has mean 50 and standard deviation 5. Between which two values do the middle 68% of the data lie? Give the two values separated by a comma, smaller first.
A: list 45, 55
H: 68% lies within 1 standard deviation either side of the mean.
S: mean ± 1 sigma = 50 ± 5, so between **45 and 55**.

Q: IQ scores are normally distributed with mean 100 and standard deviation 15. What percentage of people have an IQ between 70 and 130?
A: num 95
H: How many standard deviations from the mean are 70 and 130?
S: 70 = 100 - 2(15) and 130 = 100 + 2(15): two standard deviations either side.
S: About **95%** of values lie within 2 sigma.

Q: Using the same IQ distribution (mean 100, standard deviation 15), what percentage of people have an IQ above 130?
P: 95% lie between 70 and 130. What percentage lies outside that range altogether?
A: num 5
V: 100 - 95
P: The curve is symmetric, so half of those are in the upper tail. What percentage is above 130?
A: num 2.5
V: (100 - 95) / 2
H: Split the leftover percentage equally between the two tails.
S: 100% - 95% = 5% lies outside 70 to 130.
S: By symmetry half is in each tail: **2.5%** have an IQ above 130.

Q: Heights are normally distributed with mean 170 cm and standard deviation 10 cm. What is the z-score of a height of 155 cm?
A: num -1.5
V: (155 - 170) / 10
H: z = (x - mu) ÷ sigma.
S: z = (155 - 170) / 10 = **-1.5**: one and a half standard deviations below the mean.

Q: Test scores are normally distributed with mean 60 and standard deviation 8. A student has a z-score of 2. What was their score?
A: num 76
V: 60 + 2 * 8
H: Rearrange z = (x - mu) / sigma to get x = mu + z x sigma.
S: x = 60 + 2 x 8 = **76**.

Q: For a normal distribution, which statement is true?
O: The mean is larger than the median
O: The mean, median and mode are all equal
O: The mode is larger than the mean
O: It has two peaks
A: mc B
H: The curve is perfectly symmetric with a single peak.
S: The bell curve is symmetric about its single peak, so the **mean, median and mode coincide**.

Q: Two normal distributions have the same mean. Distribution A has standard deviation 2 and distribution B has standard deviation 6. Which curve is taller and narrower?
O: A
O: B
O: They are the same shape
A: mc A
H: A smaller standard deviation means the data is more tightly clustered.
S: **A** has the smaller spread, so its values crowd closer to the mean: a taller, narrower bell. (The total area under each curve is still 1.)

Q: A sensor's readings are normally distributed with mean 20 and standard deviation 0.5. A reading of 22 arrives. How many standard deviations from the mean is it, and should it be treated as suspicious?
P: What is its z-score?
A: num 4
V: (22 - 20) / 0.5
P: Is a reading this extreme very unusual? Type yes or no.
A: text yes
H: Recall that 99.7% of values lie within 3 standard deviations.
S: z = (22 - 20) / 0.5 = **4**.
S: Values beyond 3 standard deviations occur less than 0.3% of the time, so a z-score of 4 is extremely unusual: **yes**, treat it as a possible anomaly.
