%% CHAPTER: Number: fractions, ratios, percentages and standard form
%% LESSON: Number sense and fractions
# Number sense and fractions

Machine learning is, underneath everything, arithmetic done billions of times. A neural network multiplies, adds and compares numbers — nothing more exotic. So we start by making sure numbers feel solid in your hands.

## The number line

Every number lives somewhere on a line. Numbers to the right are bigger; numbers to the left are smaller. Negative numbers sit to the left of zero.

```
  <----+----+----+----+----+----+----+----+----+---->
      -4   -3   -2   -1    0    1    2    3    4
                 smaller  <--+-->  bigger
```

Two facts catch people out:

- **-3 is smaller than -1**, because it is further left. A temperature of -3°C is colder than -1°C.
- Subtracting a negative moves you right: `5 - (-2) = 5 + 2 = 7`. Taking away a debt makes you richer.

Multiplying signs follows one rule: same signs give a positive, different signs give a negative. So `(-3) x (-4) = 12` but `(-3) x 4 = -12`.

## Order of operations

When a calculation mixes operations, everyone must agree which to do first, otherwise `2 + 3 x 4` could mean 20 or 14. The agreed order is **BIDMAS**: Brackets, Indices (powers), Division and Multiplication, then Addition and Subtraction.

```
  2 + 3 x 4          multiply first:  3 x 4 = 12
= 2 + 12             then add
= 14

  (2 + 3) x 4        brackets first:  2 + 3 = 5
= 5 x 4
= 20
```

## What a fraction really is

A fraction is a division that has not been carried out yet. `3/4` means "3 divided by 4", or "cut something into 4 equal parts and take 3 of them". The bottom number (the **denominator**) says how many equal parts; the top (the **numerator**) says how many you have.

```
  3/4 of a bar:    [####|####|####|    ]
                     1    2    3    4      3 of the 4 parts are shaded
```

Carry out the division and you get the decimal: `3 / 4 = 0.75`.

## Equivalent fractions and simplifying

Multiply or divide the top and bottom by the same number and the value does not change — you are just cutting the same amount into finer or coarser pieces: `1/2 = 2/4 = 50/100`. To **simplify**, divide top and bottom by their highest common factor: `12/18` — both divide by 6 — gives `2/3`.

## Adding and subtracting: same-sized pieces first

You can only add pieces of the same size. Quarters and eighths are different sizes, so convert first.

**Worked example.** Calculate `3/8 + 1/4`.

```
  1/4 = 2/8                   (multiply top and bottom by 2)
  3/8 + 2/8 = 5/8             (now add the tops; the bottom stays 8)
```

## Multiplying and dividing

Multiplying is the easy one: tops times tops, bottoms times bottoms. `2/3 x 4/5 = 8/15`. Think of "x" as "of": two thirds **of** four fifths.

To divide, flip the second fraction and multiply. `3/4 ÷ 1/8` asks "how many eighths fit in three quarters?":

```
  3/4 ÷ 1/8  =  3/4 x 8/1  =  24/4  =  6
```

> Why this matters for ML: probabilities are fractions between 0 and 1, and a model's "weights" are just decimals that get multiplied and added. Fluency here pays off in every later module.
%% PROBLEMS
Q: Calculate 7 - (-5).
A: num 12
V: 7 - (-5)
H: Subtracting a negative is the same as adding.
S: Subtracting a negative moves right on the number line: 7 - (-5) = 7 + 5 = **12**.

Q: Calculate 4 + 6 x 3 - 2.
A: num 20
V: 4 + 6 * 3 - 2
H: BIDMAS: multiplication comes before addition and subtraction.
S: Multiply first: 6 x 3 = 18.
S: Then work left to right: 4 + 18 - 2 = **20**.

Q: Simplify the fraction 18/24 fully. Type it as a fraction such as a/b.
A: text 3/4
H: Find the largest number that divides both 18 and 24.
S: The highest common factor of 18 and 24 is 6.
S: 18 ÷ 6 = 3 and 24 ÷ 6 = 4, so 18/24 = **3/4**.

Q: Work out 2/3 + 1/6. Give your answer as a fraction or decimal.
P: First rewrite 2/3 with denominator 6. How many sixths is it? (type the numerator)
A: num 4
P: Now add: 4/6 + 1/6 = ?
A: num 5/6
V: 2/3 + 1/6
H: You can only add fractions with the same denominator.
S: 2/3 = 4/6 (multiply top and bottom by 2).
S: 4/6 + 1/6 = **5/6**.

Q: Calculate 3/5 x 10/9. Give your answer as a simplified fraction or decimal.
A: num 2/3
V: (3/5) * (10/9)
H: Tops times tops, bottoms times bottoms, then simplify.
S: 3 x 10 = 30 and 5 x 9 = 45, giving 30/45.
S: Divide top and bottom by 15: **2/3**.

Q: Calculate 3/4 ÷ 3/8.
A: num 2
V: (3/4) / (3/8)
H: Flip the second fraction and multiply.
S: 3/4 ÷ 3/8 = 3/4 x 8/3 = 24/12 = **2**.
S: Sense check: eighths are half the size of quarters, so twice as many fit.

Q: Which of these is the smallest number?
O: -2
O: -7
O: 0
O: 3
A: mc B
H: Picture the number line: smaller means further left.
S: -7 is furthest left on the number line, so **-7** is the smallest. (-7 < -2 < 0 < 3.)
%% LESSON: Ratios and percentages
# Ratios and percentages

Ratios and percentages are two ways of **comparing** quantities. They appear constantly in data science: "80% of the data is used for training", "the classes are in a ratio of 9 to 1", "accuracy rose by 5%".

## Ratios compare parts with parts

A ratio such as `2 : 3` says "for every 2 of this there are 3 of that". If a recipe mixes squash and water in the ratio 1 : 4, then every 1 part of squash goes with 4 parts of water — 5 parts in total.

```
  squash : water = 1 : 4

  [S][W][W][W][W]      5 equal parts altogether
   1 part   4 parts    squash is 1/5 of the drink, water is 4/5
```

Like fractions, ratios simplify by dividing every part by the same number: `10 : 15` becomes `2 : 3`.

## Sharing in a ratio

**Worked example.** Share £60 between Ali and Bea in the ratio 2 : 3.

```
  total parts      = 2 + 3 = 5
  one part         = 60 ÷ 5 = £12
  Ali   (2 parts)  = 2 x 12 = £24
  Bea   (3 parts)  = 3 x 12 = £36      check: 24 + 36 = 60
```

The method never changes: add the parts, find one part, multiply up.

## Percent means "out of 100"

A percentage is a fraction whose denominator is 100. `35%` is `35/100`, which is the decimal `0.35`. Moving between the three forms is the key skill:

```
  fraction     decimal     percentage
    1/2    =    0.5     =     50%
    1/4    =    0.25    =     25%
    3/4    =    0.75    =     75%
    1/10   =    0.1     =     10%
    1/5    =    0.2     =     20%

  decimal -> percentage:  multiply by 100      0.35 -> 35%
  percentage -> decimal:  divide by 100        8%   -> 0.08
```

## Finding a percentage of an amount

Turn the percentage into a decimal and multiply. "Of" means "times".

**Worked example.** Find 35% of 80.

```
  35% = 0.35
  0.35 x 80 = 28
```

## Percentage change with multipliers

To increase by 20% you keep the original 100% and add 20%, giving 120% — so multiply by `1.20`. To decrease by 15% you are left with 85% — multiply by `0.85`. One multiplication does the whole job.

```
  increase £50 by 20%:    50 x 1.20 = £60
  decrease £50 by 15%:    50 x 0.85 = £42.50
```

To measure a change that already happened:

```
  percentage change = (new - old) / old x 100
```

A price rising from £40 to £50 has changed by `(50 - 40) / 40 x 100 = 25%`.

## A warning about percentage points

If a model's accuracy goes from 80% to 85%, that is a rise of 5 **percentage points**, but a relative increase of `5/80 = 6.25%`. Both are correct descriptions; be clear which one you mean.

> Why this matters for ML: accuracy, error rates and train/test splits are all percentages; class balance is a ratio; and a probability is simply a percentage written as a decimal.
%% PROBLEMS
Q: Simplify the ratio 12 : 18. Type your answer in the form a:b.
A: text 2:3
H: Divide both numbers by their highest common factor.
S: Both 12 and 18 divide by 6: 12 ÷ 6 = 2 and 18 ÷ 6 = 3.
S: The simplified ratio is **2 : 3**.

Q: £90 is shared between Cara and Dev in the ratio 4 : 5. How much does Dev get (in pounds)?
P: How many parts are there in total?
A: num 9
P: How much is one part worth (in pounds)?
A: num 10
V: 90 / 9
P: Dev has 5 parts. How much does Dev get?
A: num 50
V: 90 / (4 + 5) * 5
H: Add the parts, find one part, multiply up.
S: Total parts = 4 + 5 = 9. One part = 90 ÷ 9 = £10.
S: Dev gets 5 parts = 5 x 10 = **£50** (and Cara gets £40; 40 + 50 = 90).

Q: Write 0.07 as a percentage.
A: num 7
V: 0.07 * 100
H: Decimal to percentage: multiply by 100.
S: 0.07 x 100 = **7%**. (A common slip is 70% — that would be 0.7.)

Q: Find 15% of 240.
A: num 36
V: 0.15 * 240
H: Convert 15% to a decimal, then multiply.
S: 15% = 0.15, and 0.15 x 240 = **36**.
S: Check another way: 10% is 24, 5% is 12, total 36.

Q: A dataset has 2,000 rows. 80% are used for training and the rest for testing. How many rows are in the test set?
A: num 400
V: 2000 * (1 - 0.8)
H: If 80% is for training, what percentage is left?
S: The test set is the remaining 100% - 80% = 20%.
S: 20% of 2,000 = 0.2 x 2,000 = **400 rows**.

Q: A jacket costing £60 is reduced by 25% in a sale. What is the sale price in pounds?
A: num 45
V: 60 * 0.75
H: After a 25% reduction you pay 75% of the price. What multiplier is that?
S: A 25% decrease leaves 75%, so the multiplier is 0.75.
S: 60 x 0.75 = **£45**.

Q: A model's error falls from 50 mistakes to 40 mistakes. What is the percentage decrease?
A: num 20
V: (50 - 40) / 50 * 100
H: Percentage change = (change ÷ original) x 100. Use the original value on the bottom.
S: Change = 50 - 40 = 10. Original = 50.
S: 10 / 50 x 100 = **20%** decrease.

Q: A price of £{p} goes up by {r}%. What is the new price?
G: p = choice(40, 60, 80, 120, 150, 200, 250, 320); r = choice(5, 10, 15, 20, 25, 30, 40)
A: num {= p*(1 + r/100)} ~0.01
V: {p} * (1 + {r}/100)
H: An increase of {r}% means multiplying by 1 + {r}/100.
S: The multiplier is 1 + {r}/100 = {= 1 + r/100}.
S: {p} × {= 1 + r/100} = **£{= p*(1 + r/100)}**
%% LESSON: Standard form and powers of ten
# Standard form and powers of ten

Machine learning deals with numbers that are absurdly large (a model with 175,000,000,000 parameters) and absurdly small (a learning rate of 0.0003). Writing out strings of zeros is slow and error-prone, so scientists use **standard form**.

## Powers of ten

A power tells you how many times to multiply a number by itself. `10^3` means `10 x 10 x 10 = 1000`. For powers of ten the pattern is simple: the power counts the zeros.

```
  10^3  = 1000          10^0  = 1
  10^2  = 100           10^-1 = 0.1      (1 ÷ 10)
  10^1  = 10            10^-2 = 0.01     (1 ÷ 100)
                        10^-3 = 0.001    (1 ÷ 1000)
```

Negative powers do not make negative numbers — they make **small** numbers. `10^-3` means "divide by 10 three times".

## The standard form shape

A number in standard form is written as

```
  A x 10^n        where A is at least 1 and less than 10,
                  and n is a whole number
```

So `3.2 x 10^5` is in standard form, but `32 x 10^4` is not (32 is too big) even though both equal 320,000.

## Converting large numbers

Count how many places the decimal point must hop to sit just after the first digit.

**Worked example.** Write 4,500,000 in standard form.

```
  4 5 0 0 0 0 0 .
   ^-----------         the point hops 6 places to the left
  4.5 x 10^6
```

## Converting small numbers

For numbers less than 1 the point hops to the right, and the power is negative.

**Worked example.** Write 0.00032 in standard form.

```
  0 . 0 0 0 3 2
      -------^          the point hops 4 places to the right
  3.2 x 10^-4
```

Going back the other way, `6.1 x 10^-3` means move the point 3 places left: `0.0061`.

## Calculating in standard form

To **multiply**, multiply the front numbers and **add** the powers:

```
  (2 x 10^3) x (4 x 10^5)  =  (2 x 4) x 10^(3+5)  =  8 x 10^8
```

To **divide**, divide the front numbers and **subtract** the powers:

```
  (6 x 10^8) ÷ (3 x 10^2)  =  (6 ÷ 3) x 10^(8-2)  =  2 x 10^6
```

If the front number ends up 10 or more, adjust: `30 x 10^4 = 3 x 10^5`.

## How computers write it

Programming languages write standard form with the letter `e` (for "exponent"): `3.2e5` means `3.2 x 10^5`, and `1e-3` means `0.001`. You will see learning rates written as `1e-3` or `3e-4` everywhere in machine learning. In this course you may type answers either way: `3.2e5` or `3.2 x 10^5`.

> Why this matters for ML: learning rates, tiny probabilities and parameter counts are all expressed in powers of ten. Reading `lr = 1e-3` at a glance is a daily skill.
%% PROBLEMS
Q: Write 10^-2 as a decimal.
A: num 0.01
V: 10^-2
H: A negative power means divide by 10 that many times.
S: 10^-2 = 1 ÷ 10 ÷ 10 = 1/100 = **0.01**.

Q: Write 320,000 in standard form. (Type it like 3.2e5 or 3.2 x 10^5.)
A: num 3.2e5
V: 320000
H: Where must the decimal point go so the front number is between 1 and 10? How many places did it hop?
S: The point hops 5 places left to sit after the 3: **3.2 x 10^5**.

Q: Write 0.0045 in standard form.
A: num 4.5e-3
V: 0.0045
H: For numbers below 1 the power is negative.
S: The point hops 3 places right to sit after the 4: **4.5 x 10^-3**.

Q: A learning rate is written as 3e-4. Write it as an ordinary decimal.
A: num 0.0003
V: 3 * 10^-4
H: 3e-4 means 3 x 10^-4. Move the point 4 places left.
S: 3 x 10^-4 = 3 ÷ 10,000 = **0.0003**.

Q: Calculate (2 x 10^3) x (4 x 10^5). Give your answer in standard form.
P: Multiply the front numbers: 2 x 4 = ?
A: num 8
P: Add the powers: 3 + 5 = ?
A: num 8
P: Put it together. What is the full answer?
A: num 8e8
V: (2 * 10^3) * (4 * 10^5)
H: Multiply the fronts, add the powers.
S: Front numbers: 2 x 4 = 8. Powers: 3 + 5 = 8.
S: Answer: **8 x 10^8** (that is 800,000,000).

Q: Calculate (6 x 10^8) ÷ (3 x 10^2). Give your answer in standard form.
A: num 2e6
V: (6 * 10^8) / (3 * 10^2)
H: Divide the fronts, subtract the powers.
S: 6 ÷ 3 = 2 and 8 - 2 = 6, so the answer is **2 x 10^6**.

Q: Which of these is correctly written in standard form?
O: 32 x 10^4
O: 0.32 x 10^6
O: 3.2 x 10^5
O: 3.2 x 5^10
A: mc C
H: The front number must be at least 1 and less than 10.
S: Only **3.2 x 10^5** has a front number between 1 and 10 multiplied by a power of ten.
S: Options A and B have the same value but the wrong shape; option D is not a power of ten at all.
