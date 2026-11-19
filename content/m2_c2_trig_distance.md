%% CHAPTER: Trigonometry and the geometry of distance
%% LABS: graph
%% LESSON: Sine, cosine and waves
# Sine, cosine and waves

Trigonometry begins with triangles but its real importance is wider: sine and cosine describe anything that repeats — sound, light, seasons, heartbeats — and they describe **direction**. In machine learning the cosine of the angle between two vectors is the standard measure of how similar two pieces of text or two images are.

## Right-angled triangles

In a right-angled triangle, name the sides relative to the angle you care about (call it `t`):

```
                 /|
                / |
   hypotenuse  /  |  opposite
     (hyp)    /   |   (opp)
             /    |
            / t   |
           /______|
            adjacent (adj)
```

The **hypotenuse** is the longest side, opposite the right angle. The **opposite** side faces the angle; the **adjacent** side is next to it.

For a given angle, the ratios between the sides are always the same, however big the triangle is. Those fixed ratios are the trigonometric functions:

```
  sin(t) = opp / hyp        cos(t) = adj / hyp        tan(t) = opp / adj

  memory aid:  SOH  CAH  TOA
```

**Worked example.** A ladder 5 m long leans against a wall at 60° to the ground. How high up the wall does it reach?

```
  the ladder is the hypotenuse (5); the height is opposite the 60° angle
  sin(60°) = height / 5
  height = 5 x sin(60°) = 5 x 0.866 = 4.33 m
```

## Values worth remembering

```
  angle   |   0°     30°     45°      60°     90°
  --------+----------------------------------------
  sin     |   0      0.5    0.707    0.866    1
  cos     |   1     0.866   0.707    0.5      0
```

Notice that sin and cos are mirror images: `sin(30°) = cos(60°)`. And `cos(0°) = 1`, `cos(90°) = 0` — remember these two; they explain cosine similarity later.

## Beyond triangles: the unit circle

Imagine a point walking anticlockwise around a circle of radius 1 centred on the origin. After turning through angle `t`, its coordinates are

```
  (x, y) = (cos t, sin t)

              y
              |    . P = (cos t, sin t)
              |   /|
              |  / |  sin t
              | /t |
     ---------+----+------ x
              |cos t
```

Cosine is the horizontal position, sine the vertical. This definition works for **any** angle, including those beyond 90°, and it shows at once that both functions stay between -1 and 1. Because the point lies on a circle of radius 1, Pythagoras gives the identity `sin^2(t) + cos^2(t) = 1`.

## Degrees and radians

Mathematicians and programmers usually measure angles in **radians**. One full turn is `2 pi` radians:

```
  360° = 2 pi rad     180° = pi rad     90° = pi/2 rad
  to convert:  radians = degrees x pi / 180
```

Every programming language's `sin` and `cos` expect radians.

## Waves

Plot `sin(t)` as the point keeps going round and you get a wave that repeats forever:

```
   1 |     .-''-.                   .-''-.
     |   .'      '.               .'      '.
   0 +--'----------'.-----------.'----------'.---- t
     |               '.       .'
  -1 |                 '-..-'
     0     pi/2     pi    3pi/2    2pi
```

A general wave is `y = A sin(kt + p)`:

- `A` is the **amplitude** — the height of the peaks.
- `k` controls the **frequency** — how many cycles fit in a given distance. The **period** (length of one cycle) is `2 pi / k`.
- `p` is the **phase** — a sideways shift.

Cosine is the same wave shifted a quarter of a cycle: `cos(t) = sin(t + pi/2)`.

## Where this appears in ML

Cosine measures alignment: two arrows pointing the same way have an angle of 0° between them and `cos = 1`; at right angles, `cos = 0`; opposite, `cos = -1`. In Module 3 you will compute this "cosine similarity" for vectors. Waves also matter directly — audio is a sum of sine waves, and modern language models use sines and cosines of different frequencies to tell a network where each word sits in a sentence.

> In this course, questions use degrees unless they say otherwise. The answer checker understands `sind(30)` and `cosd(60)` for degrees, and `sin(pi/6)` for radians.
%% PROBLEMS
Q: In a right-angled triangle the side opposite angle t is 3 and the hypotenuse is 5. What is sin(t)?
A: num 0.6
V: 3/5
H: SOH: sin = opposite ÷ hypotenuse.
S: sin(t) = opp / hyp = 3/5 = **0.6**.

Q: A ramp 10 m long rises at an angle of 30° to the ground. How high is the top of the ramp, in metres?
P: The ramp is the hypotenuse and the height is opposite the angle, so use sine. What is sin(30°)?
A: num 0.5
V: sind(30)
P: height = 10 x sin(30°). What is the height?
A: num 5
V: 10 * sind(30)
H: sin(30°) = 0.5, and height = hypotenuse x sin(angle).
S: sin(30°) = height / 10, so height = 10 x sin(30°) = 10 x 0.5 = **5 m**.

Q: What is cos(0°)?
A: num 1
V: cosd(0)
H: On the unit circle, where is the point when the angle is 0? Cosine is its x-coordinate.
S: At angle 0 the point is at (1, 0), so cos(0°) = **1**.
S: Two arrows pointing the same way have cosine 1.

Q: What is cos(90°)?
A: num 0
V: cosd(90)
H: At 90° the point on the unit circle is at the very top, (0, 1).
S: At 90° the point is at (0, 1); its x-coordinate is 0, so cos(90°) = **0**.
S: Arrows at right angles have cosine 0 — this is the idea of "orthogonal" you will meet in Module 3.

Q: Convert 180° to radians. (You can type pi.)
A: num pi ~0.002
V: 180 * pi / 180
H: Multiply degrees by pi/180.
S: 180 x pi / 180 = **pi** radians (about 3.142). Half a turn is pi radians.

Q: What is the amplitude of the wave y = 3 sin(2t)?
A: num 3
H: The amplitude is the number multiplying the sine: the height of the peaks.
S: In y = A sin(kt), the amplitude is A = **3**. The wave swings between -3 and 3.

Q: What is the period of the wave y = 3 sin(2t)? (You can type pi.)
A: num pi ~0.002
V: 2 * pi / 2
H: Period = 2 pi ÷ k.
S: Here k = 2, so the period is 2 pi / 2 = **pi** (about 3.142).
S: Doubling the frequency halves the length of each cycle.

Q: If sin(t) = 0.6 and t is between 0° and 90°, what is cos(t)?
A: num 0.8
V: sqrt(1 - 0.6^2)
H: Use sin^2(t) + cos^2(t) = 1.
S: cos^2(t) = 1 - 0.6^2 = 1 - 0.36 = 0.64.
S: cos(t) = sqrt(0.64) = **0.8**. (This is the 3-4-5 triangle: 3/5 and 4/5.)
%% LESSON: Pythagoras and Euclidean distance
# Pythagoras and Euclidean distance

"How far apart are these two things?" is one of the most common questions a machine-learning algorithm asks. The k-nearest-neighbours classifier asks it of data points; k-means clustering asks it of points and cluster centres; a regression model asks how far its predictions are from the truth. The answer, nearly always, is Pythagoras' theorem.

## Pythagoras' theorem

In any right-angled triangle with shorter sides `a` and `b` and hypotenuse `c`:

```
                 /|
              c / |          a^2 + b^2 = c^2
               /  | b
              /   |
             /____|
               a
```

The square on the hypotenuse equals the sum of the squares on the other two sides.

**Worked example — finding the hypotenuse.** The shorter sides are 3 and 4.

```
  c^2 = 3^2 + 4^2 = 9 + 16 = 25
  c   = sqrt(25) = 5
```

**Worked example — finding a shorter side.** The hypotenuse is 13 and one side is 5.

```
  5^2 + b^2 = 13^2
  b^2 = 169 - 25 = 144
  b   = 12
```

When finding the hypotenuse you **add** the squares; when finding a shorter side you **subtract**. The hypotenuse must always come out as the longest side — a quick sanity check.

## Distance between two points

Take two points on a grid. Draw a horizontal line from one and a vertical line from the other: they meet at a right angle, making a triangle whose hypotenuse is the straight-line distance.

```
     y
   5 |                    . B (5, 5)
     |                 .  |
     |              .     |  difference in y = 5 - 2 = 3
     |           .        |
   2 |      A .-----------+
     |      (1, 2)    difference in x = 5 - 1 = 4
     +--------------------------- x
            1             5

   distance AB = sqrt(4^2 + 3^2) = sqrt(25) = 5
```

In general, for points `(x1, y1)` and `(x2, y2)`:

```
  d = sqrt( (x2 - x1)^2 + (y2 - y1)^2 )
```

This straight-line distance is called the **Euclidean distance**. The order of subtraction does not matter, because squaring removes any minus sign.

## More dimensions, same formula

A data point in machine learning often has more than two measurements. A house might be described by (size, bedrooms, age) — a point in three dimensions. A small image might be a point in 784 dimensions. We cannot picture such spaces, but the distance formula just gains more terms:

```
  3-D:   d = sqrt( dx^2 + dy^2 + dz^2 )
  n-D:   d = sqrt( sum of all the squared differences )
```

**Worked example.** Find the distance between `(1, 2, 2)` and `(3, 5, 8)`.

```
  differences:   2,  3,  6
  squares:       4,  9,  36       total = 49
  distance = sqrt(49) = 7
```

## Manhattan distance: an alternative

Straight lines are not the only way to measure distance. In a city laid out as a grid you cannot walk through buildings; you walk along streets. The **Manhattan** (or taxicab) distance adds the absolute differences instead:

```
  Manhattan distance = |x2 - x1| + |y2 - y1|

  from (1, 2) to (5, 5):   4 + 3 = 7 blocks      (Euclidean was 5)
```

Manhattan distance is never shorter than Euclidean. You will meet these two again in Module 3 as the L1 and L2 "norms".

## Why scale matters

Suppose two houses are described by (size in square metres, number of bedrooms): `(80, 2)` and `(120, 5)`. The size difference of 40 completely swamps the bedroom difference of 3 in the distance formula, simply because of the units chosen. That is why data is usually **rescaled** so every feature has a comparable range before using distance-based methods.

## Distance in machine learning

- **k-nearest neighbours** classifies a new point by looking at the closest known points.
- **k-means** groups points around the nearest centre.
- **Error** is a distance: the gap between prediction and truth, squared — just like the terms under the square root above.

> Typing answers: `sqrt(50)` is accepted wherever a decimal is, so you need not round unless asked.
%% PROBLEMS
Q: A right-angled triangle has shorter sides 6 and 8. Find the hypotenuse.
P: What is 6^2 + 8^2?
A: num 100
V: 6^2 + 8^2
P: Take the square root. What is the hypotenuse?
A: num 10
V: sqrt(6^2 + 8^2)
H: c^2 = a^2 + b^2, then take the square root.
S: c^2 = 36 + 64 = 100, so c = sqrt(100) = **10**.

Q: A right-angled triangle has hypotenuse 13 and one shorter side 5. Find the other side.
A: num 12
V: sqrt(13^2 - 5^2)
H: To find a shorter side, subtract: b^2 = c^2 - a^2.
S: b^2 = 13^2 - 5^2 = 169 - 25 = 144.
S: b = sqrt(144) = **12**.

Q: Find the Euclidean distance between the points (1, 2) and (4, 6).
P: What is the difference in x?
A: num 3
P: What is the difference in y?
A: num 4
P: So what is the distance?
A: num 5
V: sqrt((4 - 1)^2 + (6 - 2)^2)
H: d = sqrt(dx^2 + dy^2).
S: dx = 4 - 1 = 3 and dy = 6 - 2 = 4.
S: d = sqrt(3^2 + 4^2) = sqrt(25) = **5**.

Q: Find the Euclidean distance between (-2, 1) and (3, 13).
A: num 13
V: sqrt((3 - (-2))^2 + (13 - 1)^2)
H: Careful with the negative: 3 - (-2) = 5.
S: dx = 3 - (-2) = 5 and dy = 13 - 1 = 12.
S: d = sqrt(25 + 144) = sqrt(169) = **13**.

Q: Find the Euclidean distance between the 3-D points (0, 0, 0) and (2, 3, 6).
A: num 7
V: sqrt(2^2 + 3^2 + 6^2)
H: Add a third squared difference under the square root.
S: d = sqrt(2^2 + 3^2 + 6^2) = sqrt(4 + 9 + 36) = sqrt(49) = **7**.

Q: Find the Manhattan (taxicab) distance between (1, 2) and (4, 6).
A: num 7
V: abs(4 - 1) + abs(6 - 2)
H: Add the absolute differences instead of squaring them.
S: |4 - 1| + |6 - 2| = 3 + 4 = **7**.
S: Compare with the Euclidean distance of 5 between the same points: the straight line is shorter.

Q: A new point is at (2, 2). Known point A is at (5, 6) and known point B is at (3, 0). Which is the nearer neighbour?
O: A is nearer
O: B is nearer
O: They are the same distance away
A: mc B
H: Compute both distances. For A: dx = 3, dy = 4. For B: dx = 1, dy = 2.
S: Distance to A = sqrt(3^2 + 4^2) = 5.
S: Distance to B = sqrt(1^2 + 2^2) = sqrt(5), about 2.24.
S: **B is nearer** — a 1-nearest-neighbour classifier would copy B's label.

Q: Find the distance between the points ({a}, {b}) and ({c}, {d}), to 2 decimal places.
G: a = int(-5, 5); b = int(-5, 5); p = int(1, 8); q = int(1, 8); c = a + p; d = b + q
A: num {= sqrt(p^2 + q^2)} ~0.006
V: sqrt(({c} - ({a}))^2 + ({d} - ({b}))^2)
H: Find the differences in x and in y, then use Pythagoras.
S: Δx = {c} − ({a}) = {p} and Δy = {d} − ({b}) = {q}
S: distance = √({p}² + {q}²) = √{= p^2 + q^2} ≈ **{= sqrt(p^2 + q^2)}**
