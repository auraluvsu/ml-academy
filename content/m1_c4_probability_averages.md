%% CHAPTER: Probability, averages and reading data
%% LESSON: Basic probability
# Basic probability

Machine-learning models rarely say "this email **is** spam". They say "this email is spam with probability 0.93". Probability is the language of uncertainty, and a classifier's output is a probability. This lesson builds that language from the ground up.

## The probability scale

A probability is a number from 0 to 1 that measures how likely something is.

```
   0          0.25         0.5         0.75          1
   |-----------|-----------|-----------|-----------|
 impossible  unlikely   even chance   likely    certain
```

It can be written as a fraction (`1/4`), a decimal (`0.25`) or a percentage (`25%`). It can never be negative and never more than 1.

## Equally likely outcomes

When every outcome is equally likely — a fair coin, a fair dice, a shuffled deck —

```
  P(event) =  number of outcomes where the event happens
              -----------------------------------------
                    total number of outcomes
```

**Worked example.** A fair six-sided dice is rolled. What is the probability of a number greater than 4?

```
  all outcomes:        1  2  3  4  5  6       (6 of them)
  greater than 4:                  5  6       (2 of them)

  P(greater than 4) = 2/6 = 1/3
```

## The complement: "not" probabilities

Something either happens or it does not, so the two probabilities add up to 1:

```
  P(not A) = 1 - P(A)
```

If the probability of rain is 0.3, the probability of no rain is 0.7. This trick is surprisingly powerful: it is often easier to work out the chance of something **not** happening.

## Probabilities of all outcomes sum to 1

List every possible outcome, and their probabilities must total exactly 1. If a spinner can land on red (0.5), blue (0.3) or green, then green must be `1 - 0.5 - 0.3 = 0.2`. A classifier choosing between "cat", "dog" and "bird" obeys the same rule: its three output probabilities always add to 1.

## Combining events

**"Or" for events that cannot both happen** (mutually exclusive): add.

```
  P(rolling a 1 or a 2) = 1/6 + 1/6 = 2/6 = 1/3
```

**"And" for independent events** (one does not affect the other): multiply.

```
  P(heads and then heads) = 1/2 x 1/2 = 1/4
```

A tree diagram shows why multiplying works — only a quarter of the paths give two heads:

```
               first flip        second flip
                                  H   -> HH   1/2 x 1/2 = 1/4
                 H  (1/2) -------<
                /                 T   -> HT   1/4
        start -<
                \                 H   -> TH   1/4
                 T  (1/2) -------<
                                  T   -> TT   1/4
                                             ---------
                                             total = 1
```

## Expected frequency

Probability predicts the long run. If the probability of an event is `p` and you try `n` times, you expect it about `n x p` times. Roll a dice 600 times and you expect about `600 x 1/6 = 100` sixes — not exactly 100, but close.

## Estimating probability from data

Often we do not know the true probability, so we estimate it from what we have observed:

```
  relative frequency = times it happened / number of trials
```

If 30 of 200 emails were spam, we estimate `P(spam) = 30/200 = 0.15`. More data gives a better estimate. This is, in miniature, what machine learning does: it estimates probabilities from examples.

> Why this matters for ML: a classifier outputs probabilities; training rewards it for giving high probability to what actually happened. You will meet "and", "or" and "not" again in Bayes' theorem.
%% PROBLEMS
Q: A bag holds 3 red, 5 blue and 2 green counters. One is picked at random. What is the probability it is blue? (fraction or decimal)
A: num 0.5
V: 5 / (3 + 5 + 2)
H: Probability = favourable outcomes ÷ total outcomes. How many counters are there altogether?
S: There are 3 + 5 + 2 = 10 counters, and 5 are blue.
S: P(blue) = 5/10 = **1/2** (or 0.5).

Q: The probability that a bus is late is 0.15. What is the probability that it is not late?
A: num 0.85
V: 1 - 0.15
H: P(not A) = 1 - P(A).
S: P(not late) = 1 - 0.15 = **0.85**.

Q: A classifier outputs P(cat) = 0.6 and P(dog) = 0.3. The only other possibility is "bird". What is P(bird)?
A: num 0.1
V: 1 - 0.6 - 0.3
H: The probabilities of all possible outcomes add up to 1.
S: P(bird) = 1 - 0.6 - 0.3 = **0.1**.

Q: A fair dice is rolled. What is the probability of getting a 1 or a 6? (fraction or decimal)
A: num 1/3
V: 1/6 + 1/6
H: The two outcomes cannot both happen, so add their probabilities.
S: P(1 or 6) = 1/6 + 1/6 = 2/6 = **1/3**.

Q: A fair coin is flipped three times. What is the probability of getting three heads? (fraction or decimal)
P: What is the probability of heads on a single flip?
A: num 0.5
P: The flips are independent, so multiply. What is P(three heads)?
A: num 1/8
V: (1/2)^3
H: For independent events, multiply the probabilities: 1/2 x 1/2 x 1/2.
S: Each flip has P(heads) = 1/2 and the flips do not affect each other.
S: P(HHH) = 1/2 x 1/2 x 1/2 = **1/8** (0.125).

Q: A spinner lands on red with probability 0.2. If it is spun 250 times, how many reds would you expect?
A: num 50
V: 0.2 * 250
H: Expected frequency = number of trials x probability.
S: Expected reds = 250 x 0.2 = **50**.

Q: Out of 400 emails, 60 were spam. Using relative frequency, estimate the probability that the next email is spam.
A: num 0.15
V: 60 / 400
H: Relative frequency = times it happened ÷ number of trials.
S: P(spam) is estimated by 60/400 = **0.15** (15%).

Q: A bag holds {r} red and {b} blue counters. One is picked at random. What is the probability that it is red? (A fraction or a decimal to 3 d.p.)
G: r = int(2, 9); b = int(2, 9)
A: num {= r/(r + b)} ~0.001
V: {r} / ({r} + {b})
H: Probability = favourable outcomes ÷ total outcomes.
S: There are {r} + {b} = {= r + b} counters, and {r} are red.
S: P(red) = **{r}/{= r + b}** ≈ {= r/(r + b)}
%% LESSON: Averages, range and data distributions
# Averages, range and data distributions

Before any model is trained, a data scientist looks at the data. What is a typical value? How spread out is it? Are there strange values? Averages and spread are the first tools for answering these questions — and the "mean" turns out to be at the heart of how models measure their own errors.

## Three kinds of average

An average is a single number that stands in for a whole list. There are three common ones.

**Worked example.** Find all three averages, and the range, of the data set

```
  3   7   7   2   9   8
```

**Mean** — add everything up and divide by how many there are. It is the "fair share" value.

```
  mean = (3 + 7 + 7 + 2 + 9 + 8) / 6 = 36 / 6 = 6
```

**Median** — the middle value when the data is in order. With an even number of values, take the mean of the middle two.

```
  in order:  2   3   7   7   8   9
                     ^---^
  median = (7 + 7) / 2 = 7
```

**Mode** — the most common value. Here 7 appears twice, so the mode is 7. (A data set can have no mode, or more than one.)

## Range: a first measure of spread

```
  range = largest value - smallest value = 9 - 2 = 7
```

Two classes can share the same mean test score yet be very different: one with everyone near the middle (small range), the other with very high and very low scores (large range). An average on its own never tells the whole story.

## Outliers: when the mean misleads

An **outlier** is a value far from the rest. Consider five salaries, in thousands of pounds:

```
  22   24   25   27   202

  mean   = 300 / 5 = 60        <- nobody actually earns near this!
  median = 25                  <- a much better "typical" value
```

One extreme value dragged the mean far to the right. The median barely moves. Rule of thumb: for lopsided data with outliers, such as incomes or house prices, prefer the median.

## Frequency tables

Large data sets are often summarised by counting. **Worked example:** here are the goals scored in 20 matches.

```
  goals (x)   frequency (f)    x times f
     0             4               0
     1             7               7
     2             6              12
     3             3               9
              ---------        ---------
  totals          20              28

  mean = 28 / 20 = 1.4 goals per match
```

Multiply each value by how often it occurs, add up, and divide by the total frequency. The mode is the value with the highest frequency: 1 goal.

## Seeing the shape: distributions

A bar chart or histogram of the frequencies shows the **distribution** — the shape of the data.

```
  frequency
     7 |      ####
     6 |      ####  ####
     4 | ####  ####  ####
     3 | ####  ####  ####  ####
       +------------------------
          0     1     2     3     goals
```

Shapes you will meet again and again:

```
  symmetric (bell)       skewed right            two peaks (bimodal)
        _                 _                        _       _
      _/ \_              / \__                    / \     / \
    _/     \_           /     \____              /   \___/   \

  mean = median          mean > median           often two groups mixed
```

In a right-skewed distribution the long tail of large values pulls the mean above the median — exactly what happened with the salaries.

## Averages in machine learning

When a model makes predictions, each one has an error. To judge the whole model we take the **mean** of the (squared) errors — the "mean squared error" you will meet in Module 4. And because the mean is sensitive to outliers, so are models trained with it: a single wild data point can drag a fitted line towards itself. Spotting outliers before training is part of the job.

> Typing answers: decimals are fine. If a question asks for the mean and the answer is 1.4, type 1.4.
%% PROBLEMS
Q: Find the mean of 4, 8, 6, 5, 7.
P: What is the total of the values?
A: num 30
V: 4 + 8 + 6 + 5 + 7
P: Divide by how many values there are. What is the mean?
A: num 6
V: (4 + 8 + 6 + 5 + 7) / 5
H: Mean = total ÷ number of values.
S: Total = 4 + 8 + 6 + 5 + 7 = 30. There are 5 values.
S: Mean = 30 ÷ 5 = **6**.

Q: Find the median of 12, 3, 7, 9, 5.
A: num 7
H: Put the numbers in order first, then find the middle one.
S: In order: 3, 5, 7, 9, 12.
S: The middle (third) value is **7**.

Q: Find the median of 4, 10, 6, 8.
A: num 7
V: (6 + 8) / 2
H: With an even number of values, the median is halfway between the middle two.
S: In order: 4, 6, 8, 10. The middle two are 6 and 8.
S: Median = (6 + 8) / 2 = **7**.

Q: Find the mode of 2, 5, 3, 5, 8, 5, 2.
A: num 5
H: Which value appears most often?
S: 5 appears three times, 2 appears twice, and 3 and 8 once each. The mode is **5**.

Q: Find the range of 15, 22, 9, 30, 18.
A: num 21
V: 30 - 9
H: Range = largest - smallest.
S: Largest = 30, smallest = 9. Range = 30 - 9 = **21**.

Q: Five house prices (in thousands of pounds) are 180, 195, 200, 210 and 715. Which average best represents a typical house?
O: The mean, because it uses every value
O: The median, because it is not distorted by the outlier
O: The range, because it shows the spread
A: mc B
H: Work out both. The mean is 1500/5 = 300. Is any house close to that?
S: Mean = (180 + 195 + 200 + 210 + 715) / 5 = 300 — higher than four of the five houses.
S: Median = 200, which sits among the typical values.
S: The 715 outlier distorts the mean, so the **median** is the better summary.

Q: A frequency table shows the number of siblings of 10 students: 0 siblings (2 students), 1 sibling (5 students), 2 siblings (3 students). What is the mean number of siblings?
A: num 1.1
V: (0*2 + 1*5 + 2*3) / (2 + 5 + 3)
H: Multiply each value by its frequency, add these up, then divide by the total frequency.
S: Total siblings = 0x2 + 1x5 + 2x3 = 0 + 5 + 6 = 11.
S: Total students = 10.
S: Mean = 11 / 10 = **1.1**.
