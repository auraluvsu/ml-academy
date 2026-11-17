%% CHAPTER: Algebra: manipulation, equations and inequalities
%% LESSON: Algebraic manipulation
# Algebraic manipulation

Algebra is arithmetic with a placeholder. When we write `x`, we mean "some number we have not pinned down yet". That is exactly the situation in machine learning: a model is a formula full of letters (its **parameters**), and training is the search for good numbers to put in them.

## The vocabulary

```
        3x^2  +  5x  -  7
        ----     --     -
        term    term   term (a constant)

   in the term 3x^2:   3 is the coefficient
                       x is the variable
                       2 is the power (index)
```

Conventions to know: `3x` means `3 x x` (the multiplication sign is dropped), `x` on its own means `1x`, and `x^2` means `x x x`.

## Substitution: putting numbers in

To **substitute** is to replace each letter with its value and then calculate, obeying BIDMAS.

**Worked example.** Find the value of `3x + 2y` when `x = 4` and `y = -1`.

```
  3x + 2y  =  3(4) + 2(-1)
           =  12 - 2
           =  10
```

Every prediction a machine-learning model makes is a substitution: plug the input numbers into the formula and evaluate.

## Collecting like terms

**Like terms** have exactly the same letter part. You can add apples to apples, but not apples to oranges.

```
  4x + 3y + 2x - y
= (4x + 2x) + (3y - y)       group the x terms, group the y terms
= 6x + 2y
```

`x` and `x^2` are **not** like terms — they are different things, just as a length and an area are different.

## Expanding brackets

A number outside a bracket multiplies **everything** inside it. Picture a rectangle split in two:

```
            x        2
        +-------+------+
      3 |  3x   |  6   |       3(x + 2) = 3x + 6
        +-------+------+
```

Watch the signs: `-2(x - 5) = -2x + 10`, because `-2 x -5 = +10`.

For two brackets, every term in the first multiplies every term in the second:

```
  (x + 2)(x + 3)  =  x^2 + 3x + 2x + 6  =  x^2 + 5x + 6
```

## Factorising: expanding in reverse

To **factorise**, find the largest thing that divides every term and pull it outside a bracket.

```
  6x + 9   ->  both terms divide by 3   ->  3(2x + 3)
  x^2 + 4x ->  both terms contain x     ->  x(x + 4)
```

Always check by expanding your answer: you should get back where you started.

## Laws of indices

When multiplying powers of the same letter, add the powers; when dividing, subtract them.

```
  x^2 x x^3 = x^5        (x.x) times (x.x.x) is five x's multiplied
  x^6 ÷ x^2 = x^4
  (x^2)^3   = x^6        a power of a power: multiply
```

> Typing algebra in this course: write powers with `^` (so x squared is `x^2`), and write products like `3x` or `3*x`. Your answer is checked for mathematical equivalence, so `3x + 6` and `6 + 3x` are both accepted.
%% PROBLEMS
Q: Find the value of 5a - 2b when a = 3 and b = 4.
A: num 7
V: 5*3 - 2*4
H: Replace a with 3 and b with 4, then multiply before subtracting.
S: 5a - 2b = 5(3) - 2(4) = 15 - 8 = **7**.

Q: Simplify 4x + 3y + 2x - y by collecting like terms.
A: alg 6x + 2y
N: 4x + 3y + 2x - y
H: Group the x terms together and the y terms together.
S: x terms: 4x + 2x = 6x.
S: y terms: 3y - y = 2y.
S: Answer: **6x + 2y**.

Q: Expand 3(x + 2).
A: alg 3x + 6
N: 3(x + 2) | 3(x+2)
H: The 3 multiplies both terms inside the bracket.
S: 3 x x = 3x and 3 x 2 = 6, so 3(x + 2) = **3x + 6**.

Q: Expand -2(x - 5).
A: alg -2x + 10
N: -2(x - 5) | -2(x-5)
H: A negative times a negative is positive.
S: -2 x x = -2x and -2 x -5 = +10.
S: So -2(x - 5) = **-2x + 10** (also written 10 - 2x).

Q: Expand and simplify (x + 2)(x + 3).
P: Multiply out to get four terms, then collect. What is the coefficient of x in the final answer?
A: num 5
P: Now type the full simplified expression.
A: alg x^2 + 5x + 6
N: (x + 2)(x + 3) | (x+2)(x+3)
H: Each term in the first bracket multiplies each term in the second: x.x, x.3, 2.x, 2.3
S: (x + 2)(x + 3) = x^2 + 3x + 2x + 6.
S: Collect the middle terms: 3x + 2x = 5x.
S: Answer: **x^2 + 5x + 6**.

Q: Factorise 6x + 9 fully. Which of these is correct?
O: 6(x + 9)
O: 3(2x + 3)
O: 3(2x + 9)
O: 2(3x + 4.5)
A: mc B
H: What is the largest whole number that divides both 6 and 9?
S: The highest common factor of 6 and 9 is 3.
S: 6x ÷ 3 = 2x and 9 ÷ 3 = 3, so 6x + 9 = **3(2x + 3)**.
S: Check by expanding: 3 x 2x + 3 x 3 = 6x + 9. Correct.

Q: Simplify x^2 x x^3 (that is, x squared times x cubed).
A: alg x^5
N: x^2 * x^3 | x^2 x^3 | x^2x^3
H: When multiplying powers of the same letter, add the powers.
S: x^2 x x^3 = x^(2+3) = **x^5**.
S: Written out: (x.x) times (x.x.x) is five x's multiplied together.
%% LESSON: Linear equations and rearranging formulae
# Linear equations and rearranging formulae

An **equation** says two things are equal. Solving it means finding the value of the unknown that makes the statement true. This single skill — "undo the operations to isolate what you want" — is used throughout machine learning, from finding where a line crosses an axis to deriving the formulas that train models.

## The balance idea

Think of an equation as a pair of scales in balance. You may do anything you like to one side **as long as you do exactly the same to the other**. The scales stay level.

```
        3x + 5          20
      \_________/   \_________/
            \_________/
                 ^                both sides weigh the same
```

To isolate `x`, undo what was done to it, in reverse order. In `3x + 5`, `x` was multiplied by 3 and then 5 was added — so first undo the `+ 5`, then undo the `x 3`.

## Solving step by step

**Worked example.** Solve `3x + 5 = 20`.

```
  3x + 5 = 20
  3x     = 15        subtract 5 from both sides
   x     = 5         divide both sides by 3

  check:  3(5) + 5 = 20   correct
```

Always check by substituting your answer back in. It takes seconds and catches most mistakes.

## Unknowns on both sides

Gather the `x` terms on one side and the plain numbers on the other.

**Worked example.** Solve `5x - 3 = 2x + 9`.

```
  5x - 3 = 2x + 9
  3x - 3 = 9         subtract 2x from both sides
  3x     = 12        add 3 to both sides
   x     = 4         divide both sides by 3
```

## Brackets and fractions

Expand brackets first. If there is a fraction, multiply both sides by the denominator to clear it.

```
  2(x + 3) = 14              x/4 + 1 = 6
  2x + 6   = 14              x/4     = 5       subtract 1
  2x       = 8               x       = 20      multiply by 4
   x       = 4
```

## Rearranging a formula

Rearranging ("changing the subject") is solving an equation whose answer is another expression rather than a number. The moves are identical.

**Worked example.** Make `x` the subject of `y = mx + c`.

```
  y       = mx + c
  y - c   = mx           subtract c from both sides
  (y - c)/m = x          divide both sides by m

  x = (y - c)/m
```

This particular rearrangement answers a real question: "for which input `x` does the line reach height `y`?" Later you will use the same moves to find where a classifier's decision boundary lies.

**Second example.** Make `r` the subject of `A = pr^2`... first divide by `p`, then take the square root: `r = sqrt(A/p)`. Squares are undone by square roots.

## The undo table

```
  to undo...        do this to both sides
  + 5               subtract 5
  - 5               add 5
  x 3               divide by 3
  ÷ 3               multiply by 3
  squaring          take the square root
```

> Typing answers: for "make x the subject" questions, type just the right-hand side, such as `(y - c)/m`. Brackets matter: `y - c/m` means something different.
%% PROBLEMS
Q: Solve 3x + 5 = 20.
P: Subtract 5 from both sides. What does 3x equal?
A: num 15
V: 20 - 5
P: Divide both sides by 3. What is x?
A: num 5
V: (20 - 5) / 3
H: Undo the + 5 first, then undo the multiplication by 3.
S: 3x + 5 = 20
S: 3x = 15 (subtract 5 from both sides)
S: x = **5** (divide both sides by 3)
S: Check: 3(5) + 5 = 20. Correct.

Q: Solve 4x - 7 = 13.
A: num 5
V: (13 + 7) / 4
H: Add 7 to both sides first.
S: 4x - 7 = 13
S: 4x = 20 (add 7 to both sides)
S: x = **5** (divide both sides by 4)

Q: Solve 5x - 3 = 2x + 9.
P: Subtract 2x from both sides and add 3 to both sides. What does 3x equal?
A: num 12
P: What is x?
A: num 4
V: (9 + 3) / (5 - 2)
H: Collect the x terms on the left and the numbers on the right.
S: 5x - 3 = 2x + 9
S: 3x - 3 = 9 (subtract 2x)
S: 3x = 12 (add 3)
S: x = **4**
S: Check: left side 5(4) - 3 = 17; right side 2(4) + 9 = 17. Correct.

Q: Solve 2(x + 3) = 14.
A: num 4
V: 14 / 2 - 3
H: Expand the bracket first, or divide both sides by 2 first — either works.
S: Expand: 2x + 6 = 14.
S: Subtract 6: 2x = 8.
S: Divide by 2: x = **4**.

Q: Solve x/4 + 1 = 6.
A: num 20
V: (6 - 1) * 4
H: Subtract 1 first, then multiply both sides by 4 to clear the fraction.
S: x/4 + 1 = 6
S: x/4 = 5 (subtract 1)
S: x = **20** (multiply both sides by 4)

Q: Make x the subject of y = mx + c. Type the right-hand side only (x = ...).
A: alg (y - c)/m
H: Subtract c from both sides, then divide both sides by m.
S: y = mx + c
S: y - c = mx (subtract c from both sides)
S: x = **(y - c)/m** (divide both sides by m)

Q: Make w the subject of z = 3w - b. Type the right-hand side only (w = ...).
A: alg (z + b)/3
H: Add b to both sides, then divide by 3.
S: z = 3w - b
S: z + b = 3w (add b to both sides)
S: w = **(z + b)/3** (divide both sides by 3)

Q: Solve {a}x + {b} = {c}.
G: a = int(2, 9); x = nz(-6, 9); b = int(1, 20); c = a*x + b
A: num {x}
V: ({c} - {b}) / {a}
H: Subtract {b} from both sides first.
H: Then divide both sides by {a}.
S: {a}x + {b} = {c}
S: {a}x = {= c - b} (subtract {b})
S: x = **{x}** (divide by {a})
%% LESSON: Inequalities
# Inequalities

An equation pins a value down exactly: `x = 5`. An **inequality** describes a whole range of acceptable values: `x > 5`. Machine learning is full of them — "predict spam if the score is greater than 0.5", "stop training when the loss is less than 0.01", "keep the weight between -1 and 1".

## The four symbols

```
  x < 3     x is less than 3            (3 itself is not allowed)
  x > 3     x is greater than 3         (3 itself is not allowed)
  x <= 3    x is less than or equal to 3      (3 is allowed)
  x >= 3    x is greater than or equal to 3   (3 is allowed)
```

A handy memory aid: the symbol is a hungry mouth that opens towards the bigger number. In textbooks `<=` and `>=` are printed as a single symbol with a line underneath; on a keyboard we type the two characters.

## Showing inequalities on a number line

An **open circle** means the end value is not included; a **filled circle** means it is.

```
  x > 2          o=================>
       --+---+---+---+---+---+---+--
         0   1   2   3   4   5   6

  x <= 4   <=================*
       --+---+---+---+---+---+---+--
         0   1   2   3   4   5   6

  1 <= x < 5         *===========o
       --+---+---+---+---+---+---+--
         0   1   2   3   4   5   6
```

The last one is a double inequality: `x` is trapped between 1 (included) and 5 (not included). The whole numbers that satisfy it are 1, 2, 3 and 4.

## Interval notation

A range can also be written in **interval notation**: the two ends inside brackets. A square bracket means that end is included and a round bracket means it is not — the same job as the filled and open circles.

```
  1 <= x < 5      [1, 5)
  x > 2           (2, ∞)
  x <= 4          (-∞, 4]
```

Infinity is not a number you can ever reach, so it always takes a round bracket. On a keyboard, type `inf` for ∞.

## Solving inequalities

Solve them exactly like equations — do the same thing to both sides — with **one extra rule**.

**Worked example.** Solve `2x + 3 > 11`.

```
  2x + 3 > 11
  2x     > 8         subtract 3 from both sides
   x     > 4         divide both sides by 2
```

Any number bigger than 4 works. Try `x = 5`: `2(5) + 3 = 13`, and 13 really is greater than 11.

## The one extra rule: negatives flip the sign

If you multiply or divide both sides by a **negative** number, the inequality sign must turn around.

Why? Start from a true statement, `2 < 5`. Multiply both sides by -1 and you get -2 and -5. But -2 is **greater** than -5 (it is further right on the number line). The order has reversed, so the sign must too: `-2 > -5`.

**Worked example.** Solve `-3x <= 12`.

```
  -3x <= 12
    x >= -4          divide by -3 AND flip the sign
```

Check with a value in the range, say `x = 0`: `-3(0) = 0`, and `0 <= 12` is true. Check with a value outside, `x = -5`: `-3(-5) = 15`, and `15 <= 12` is false. The answer holds up.

Adding or subtracting never flips the sign — only multiplying or dividing by a negative does.

## Inequalities as decisions

A classifier often boils down to an inequality. Suppose a model gives each email a score `s` and the rule is "flag as spam if `2s - 1 > 0`". Solving gives `s > 0.5`: the threshold. Rearranging inequalities is how we turn a model's formula into a plain-English decision rule.

> Typing answers: write `x > 4`, `x <= -2` and so on. `4 < x` is also accepted — it says the same thing. For an interval, type it with brackets, e.g. `[1, 5)` or `(-inf, 4]`; the matching inequality, such as `1 <= x < 5`, is accepted too.
%% PROBLEMS
Q: Which statement is true?
O: -5 > -2
O: -5 < -2
O: -5 = -2
A: mc B
H: Which is further left on the number line?
S: -5 is further left on the number line than -2, so it is smaller: **-5 < -2**.

Q: Solve 2x + 3 > 11.
A: ineq x > 4
H: Solve it like an equation: subtract 3, then divide by 2. Nothing negative is involved, so the sign stays.
S: 2x + 3 > 11
S: 2x > 8 (subtract 3 from both sides)
S: **x > 4** (divide both sides by 2)

Q: Solve 5x - 4 <= 21.
A: ineq x <= 5
H: Add 4 to both sides, then divide by 5.
S: 5x - 4 <= 21
S: 5x <= 25 (add 4)
S: **x <= 5** (divide by 5)

Q: Solve -3x <= 12.
A: ineq x >= -4
H: You must divide by -3. What happens to the sign when you divide by a negative?
S: Divide both sides by -3 and flip the inequality sign:
S: **x >= -4**
S: Check with x = 0: -3(0) = 0, and 0 <= 12 is true.

Q: Solve 10 - 2x > 4.
P: Subtract 10 from both sides. The inequality becomes -2x > ? (type the number)
A: num -6
P: Now divide by -2, remembering the rule. Type the final inequality.
A: ineq x < 3
H: Dividing by a negative number flips the inequality sign.
S: 10 - 2x > 4
S: -2x > -6 (subtract 10 from both sides)
S: **x < 3** (divide by -2 and flip the sign)
S: Check with x = 0: 10 - 0 = 10 > 4. True.

Q: How many whole numbers satisfy 1 <= x < 5?
A: num 4
H: List them. Is 1 included? Is 5 included?
S: 1 is included (<=) but 5 is not (<).
S: The whole numbers are 1, 2, 3 and 4 — that is **4** numbers.

Q: A spam filter flags an email when 4s - 2 > 0, where s is the email's score. Solve the inequality for s.
A: ineq s > 0.5
H: Add 2 to both sides, then divide by 4.
S: 4s - 2 > 0
S: 4s > 2 (add 2)
S: **s > 0.5** (divide by 4)
S: So the filter flags any email whose score is above one half.

Q: Write x >= 2 in interval notation.
A: interval [2, inf)
H: Is 2 itself included? Which kind of bracket shows that?
H: The range carries on forever to the right. What goes at that end, and which bracket does it take?
S: 2 is included (>=), so that end gets a square bracket.
S: There is no upper limit, so the other end is ∞, which always takes a round bracket.
S: **[2, ∞)**

Q: Solve -1 < 2x + 1 <= 7 and give the answer as an interval.
P: Subtract 1 from all three parts. What does the right-hand end become? (type the number)
A: num 6
P: Now divide all three parts by 2. Write the solution as an interval.
A: interval (-1, 3]
H: A double inequality is solved like a single one: whatever you do to the middle, do to both ends.
H: The left end uses <, so it is not included; the right end uses <=, so it is.
S: -1 < 2x + 1 <= 7
S: -2 < 2x <= 6 (subtract 1 from every part)
S: -1 < x <= 3 (divide every part by 2)
S: -1 is not included and 3 is, so the answer is **(-1, 3]**.
