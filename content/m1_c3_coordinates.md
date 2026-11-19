%% CHAPTER: Coordinate geometry: straight lines, gradients and graphs
%% LABS: graph
%% LESSON: Coordinates and plotting y = mx + c
# Coordinates and plotting y = mx + c

A graph turns numbers into a picture. Almost everything in machine learning can be drawn: data points as dots, a model as a line or curve through them, and "how wrong the model is" as a landscape to walk down. It all starts with the coordinate grid.

## The coordinate grid

Two number lines cross at right angles. The horizontal one is the **x-axis**, the vertical one is the **y-axis**, and they meet at the **origin** `(0, 0)`.

A point is named by two numbers `(x, y)`: go **along** by x, then **up** by y. ("Along the corridor, then up the stairs.") Negative x means go left; negative y means go down.

```
        y
      4 |              . B (3, 4)
      3 |
      2 |     . A (1, 2)
      1 |
   -----+---------------------- x
     -2 |  0  1  2  3  4
     -1 |
  . C   |
 (-2,-1)
```

## An equation is a rule for points

The equation `y = 2x + 1` is a rule: "take x, double it, add 1, and that is y". Each x gives one y, and each pair is a point. Plot enough of them and a pattern appears.

**Worked example.** Plot `y = 2x + 1`.

Step 1 — make a table of values by substituting:

```
   x  |  -1    0    1    2    3
  ----+-------------------------
   y  |  -1    1    3    5    7        y = 2x + 1
```

Step 2 — plot the points `(-1, -1)`, `(0, 1)`, `(1, 3)`, `(2, 5)`, `(3, 7)`.

Step 3 — join them. They lie on a perfectly straight line:

```
    y
  7 |              /
  5 |           /
  3 |        /
  1 |     /
 ---+--/------------- x
 -1 |/  0  1  2  3
```

Any equation of the form `y = mx + c` gives a straight line — which is why these are called **linear** equations.

## What m and c do

In `y = mx + c`:

- `c` is where the line crosses the y-axis (the **y-intercept**). When `x = 0`, the `mx` term vanishes and `y = c`.
- `m` is the **gradient**: how much y goes up each time x increases by 1.

For `y = 2x + 1`: it crosses the y-axis at 1, and climbs 2 for every 1 across. You can see both facts in the table — at `x = 0`, `y = 1`, and each step right adds 2.

## Is a point on the line?

A point lies on a line exactly when its coordinates satisfy the equation. Is `(4, 9)` on `y = 2x + 1`? Substitute `x = 4`: `2(4) + 1 = 9`. Yes. Is `(5, 10)`? `2(5) + 1 = 11`, not 10. No — it sits just below the line.

## Special lines

```
  y = 3       a horizontal line: y is 3 whatever x is   (m = 0)
  x = 2       a vertical line: x is 2 whatever y is
  y = x       the diagonal through the origin            (m = 1, c = 0)
```

## Why straight lines matter for ML

The simplest useful model is a straight line: `price = m x size + c`. Here `m` and `c` are the model's **parameters**. In machine-learning notation the same formula is written `y = wx + b`, with `w` the **weight** and `b` the **bias** — different letters, identical idea. "Training" means finding the m and c that put the line as close as possible to the data.

> Try it: open the Graph Explorer lab (press 1) and change m and c. Predict what will happen before you press the key.
%% PROBLEMS
Q: Point P is at (3, -2). Starting from the origin, how do you reach it?
O: 3 up, then 2 left
O: 3 right, then 2 down
O: 3 left, then 2 up
O: 2 right, then 3 down
A: mc B
H: The first number is x (along); the second is y (up or down). Negative y means down.
S: x = 3 means 3 to the right; y = -2 means 2 down. So: **3 right, then 2 down**.

Q: For the line y = 2x + 1, find y when x = 4.
A: num 9
V: 2*4 + 1
H: Substitute x = 4 into the equation.
S: y = 2(4) + 1 = 8 + 1 = **9**. So the point (4, 9) is on the line.

Q: Complete the table for y = 3x - 2. What is y when x = -1?
A: num -5
V: 3*(-1) - 2
H: Substitute carefully: 3 times -1 is -3.
S: y = 3(-1) - 2 = -3 - 2 = **-5**.

Q: Where does the line y = 4x - 3 cross the y-axis? Give the y-value.
A: num -3
V: 4*0 - 3
H: On the y-axis, x = 0.
S: Set x = 0: y = 4(0) - 3 = **-3**. The line crosses the y-axis at (0, -3).
S: This is the c in y = mx + c.

Q: Is the point (2, 7) on the line y = 3x + 1?
O: Yes
O: No, it is above the line
O: No, it is below the line
A: mc A
H: Substitute x = 2 and see whether you get y = 7.
S: When x = 2, y = 3(2) + 1 = 7. The point's y-value is also 7, so **yes**, it lies on the line.

Q: Where does the line y = 2x - 6 cross the x-axis? Give the x-value.
P: On the x-axis, y = 0. So solve 0 = 2x - 6: first, what does 2x equal?
A: num 6
P: So what is x?
A: num 3
V: 6 / 2
H: Set y = 0 and solve the equation for x.
S: On the x-axis y = 0, so 0 = 2x - 6.
S: Add 6: 2x = 6. Divide by 2: x = **3**.
S: The line crosses the x-axis at (3, 0).

Q: A model predicts price (in thousands of pounds) as price = 2 x size + 50, where size is in square metres. What price does it predict for a 60 square metre flat?
A: num 170
V: 2*60 + 50
H: This is y = mx + c with m = 2 and c = 50. Substitute size = 60.
S: price = 2(60) + 50 = 120 + 50 = **170**, i.e. £170,000.
S: Making a prediction is just substituting into the model's equation.
%% LESSON: Gradients, intercepts and interpreting graphs
# Gradients, intercepts and interpreting graphs

The **gradient** of a line measures its steepness. It is the most important single idea in this course: later, "gradient descent" — the algorithm that trains nearly every modern AI model — is nothing more than repeatedly asking "which way is downhill, and how steep is it?"

## Gradient = rise over run

Pick any two points on the line. The **run** is how far you move across; the **rise** is how far you move up.

```
  gradient  =  rise / run  =  change in y / change in x

                      . (5, 9)
                    / |
                  /   |  rise = 9 - 3 = 6
                /     |
     (2, 3)  .--------+
               run = 5 - 2 = 3

  gradient = 6 / 3 = 2
```

As a formula, for points `(x1, y1)` and `(x2, y2)`:

```
  m = (y2 - y1) / (x2 - x1)
```

It does not matter which two points on the line you choose — a straight line has the same gradient everywhere. (Curves do not, which is what calculus is for.)

## Reading the sign and size

```
  m =  3     steep uphill       /      y rises 3 per step right
  m =  0.5   gentle uphill    _/
  m =  0     flat             ___      y does not change
  m = -1     downhill           \      y falls 1 per step right
```

A negative gradient means the line slopes **down** from left to right: as x increases, y decreases.

## Finding the equation of a line

Two pieces of information fix a line: its gradient `m` and its y-intercept `c`.

**Worked example.** Find the equation of the line through `(1, 5)` and `(3, 11)`.

```
  Step 1: gradient    m = (11 - 5) / (3 - 1) = 6 / 2 = 3
  Step 2: so far      y = 3x + c
  Step 3: use (1, 5)  5 = 3(1) + c   so   c = 2
  Answer:             y = 3x + 2

  check with (3, 11): 3(3) + 2 = 11   correct
```

## Parallel lines

Lines with the **same gradient** never meet — they are parallel. `y = 2x + 1` and `y = 2x - 4` are parallel: same steepness, different starting heights.

## Interpreting real graphs

On a real graph the gradient and intercept have **meanings**, and the units tell you what they are. Suppose a taxi fare graph follows `fare = 2 x miles + 3`:

```
   fare (£)
    13 |                    .
    11 |                .
     9 |            .
     7 |        .
     5 |    .
     3 |.
       +---------------------  miles
        0   1   2   3   4   5
```

- The **intercept** 3 is the fare at 0 miles: a fixed £3 charge before you move.
- The **gradient** 2 is the extra cost per extra mile: £2 per mile.

The gradient's units are always "y-units per x-unit": pounds per mile, metres per second, pounds per square metre. It is a **rate of change**.

## Reading values from a graph

To predict from a graph, go up from the x-value to the line and across to the y-axis. Estimating inside the range of your data is **interpolation** and is usually safe; extending the line beyond the data is **extrapolation** and is risky — nothing guarantees the pattern continues.

## Gradients in machine learning

A trained model `price = 1.8 x size + 40` tells a story: each extra square metre adds about £1,800 (if price is in thousands), and 40 is the baseline. The gradient is the model's **weight** — how strongly the input influences the output. A weight near zero means "this input barely matters".

> Try it: in the Graph Explorer lab, complete the mission "pass through (0, 1) and (2, 5)". Work out m and c on paper first using the method above.
%% PROBLEMS
Q: Find the gradient of the line through (2, 3) and (5, 9).
P: What is the rise (change in y)?
A: num 6
V: 9 - 3
P: What is the run (change in x)?
A: num 3
V: 5 - 2
P: So what is the gradient?
A: num 2
V: (9 - 3) / (5 - 2)
H: Gradient = rise ÷ run = (change in y) ÷ (change in x).
S: Rise = 9 - 3 = 6. Run = 5 - 2 = 3.
S: Gradient = 6 ÷ 3 = **2**.

Q: Find the gradient of the line through (0, 8) and (4, 0).
A: num -2
V: (0 - 8) / (4 - 0)
H: The line goes down from left to right, so expect a negative answer.
S: m = (0 - 8) / (4 - 0) = -8 / 4 = **-2**.
S: The line falls 2 units for every 1 unit to the right.

Q: What is the gradient of the line y = 7 - 3x?
A: num -3
H: Rewrite it in the order y = mx + c.
S: Rearranged, y = -3x + 7. The gradient is the number multiplying x: **-3**.
S: (The 7 is the y-intercept.)

Q: Find the equation of the line through (1, 5) and (3, 11). Type the right-hand side (y = ...).
P: First find the gradient m.
A: num 3
V: (11 - 5) / (3 - 1)
P: Substitute the point (1, 5) into y = 3x + c to find c.
A: num 2
V: 5 - 3*1
P: Now type the right-hand side of the equation.
A: alg 3x + 2
H: Find m from rise over run, then substitute one of the points to find c.
S: m = (11 - 5) / (3 - 1) = 6 / 2 = 3.
S: Using (1, 5): 5 = 3(1) + c, so c = 2.
S: The line is **y = 3x + 2**. Check with (3, 11): 3(3) + 2 = 11.

Q: Which line is parallel to y = 4x + 1?
O: y = -4x + 1
O: y = x + 4
O: y = 4x - 9
O: y = 0.25x + 1
A: mc C
H: Parallel lines have the same gradient.
S: The gradient of y = 4x + 1 is 4. Only **y = 4x - 9** also has gradient 4.

Q: A plumber's bill follows cost = 35 x hours + 20, in pounds. What does the 20 represent?
O: The cost per hour
O: A fixed call-out charge, paid even for 0 hours
O: The number of hours worked
O: The total cost of a 1-hour job
A: mc B
H: Which part of y = mx + c is the 20? What is the cost when hours = 0?
S: 20 is the y-intercept: the cost when hours = 0. It is a **fixed call-out charge**.
S: The gradient, 35, is the cost per hour (pounds per hour).

Q: A trained model is price = 1.8 x size + 40, with price in thousands of pounds and size in square metres. According to the model, how much does the price rise (in thousands of pounds) when the size increases by 10 square metres?
A: num 18
V: 1.8 * 10
H: The gradient is the change in price for each 1 square metre.
S: The gradient 1.8 means +1.8 thousand pounds per extra square metre.
S: For 10 extra square metres: 1.8 x 10 = **18** thousand pounds (£18,000).

Q: Find the gradient of the straight line through ({a}, {b}) and ({c}, {d}).
G: a = int(-5, 4); h = int(1, 6); c = a + h; m = choice(-3, -2, -1, 0.5, 1, 2, 3); b = int(-5, 5); d = b + m*h
A: num {m}
V: ({d} - ({b})) / ({c} - ({a}))
H: Gradient = change in y ÷ change in x.
S: Change in y: {d} − ({b}) = {= d - b}
S: Change in x: {c} − ({a}) = {h}
S: Gradient = {= d - b} ÷ {h} = **{m}**
