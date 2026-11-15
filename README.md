# ML Academy

A self-paced course that runs entirely in your terminal: from Foundation GCSE
maths to building and training neural networks from scratch. One native Linux
binary, no network access, no runtime dependencies. Every lesson, practice
problem, dataset and model is compiled into the executable.

- **50 lessons** in six modules, each with worked examples and ASCII diagrams
- **369 practice problems** with instant validation, progressive hints and
  worked solutions (many are multi-step)
- **13 interactive labs** with 36 missions: tweak hyperparameters and watch
  loss curves and decision boundaries update live
- **Three capstone models in pure Rust**: a linear regressor, a logistic
  classifier and a multi-layer perceptron with hand-written backpropagation

## Build, run, install

```sh
cargo build --release                 # produces target/release/ml-academy
./target/release/ml-academy           # start the course

# optional: install for your user
mkdir -p ~/.local/bin
install -m 755 target/release/ml-academy ~/.local/bin/ml-academy
ml-academy
```

Needs a terminal of at least 80×24 (about 120×36 is more comfortable for the
labs) and a font with Unicode box-drawing and Braille characters.

Non-interactive commands:

```sh
ml-academy --outline          # print the whole curriculum
ml-academy --progress         # summarise saved progress
ml-academy --selftest         # recompute every checked answer and train the three capstone models
ml-academy --reset-progress   # delete saved progress (a .bak copy is kept)
```

Progress is saved to `~/.local/share/ml-academy/progress.json`
(`ML_ACADEMY_DATA_DIR` overrides the directory).

## Curriculum

| Module | Topic |
| --- | --- |
| 1 | Foundation GCSE Maths Bridge — number, algebra, straight-line graphs, probability, averages |
| 2 | Higher GCSE & A-Level Core Maths — functions, exponentials/logs, trigonometry, distance, calculus, statistics |
| 3 | Linear Algebra from Scratch — vectors, dot products, norms, matrices, determinants, eigenvectors |
| 4 | Classical Machine Learning — the ML workflow, linear and logistic regression, trees, k-NN, k-means |
| 5 | Deep Learning — perceptrons, MLPs, activations, forward/backward propagation, optimizers, regularization |
| 6 | Capstone Model Builder — build, train and evaluate three models |

## Project layout

```
content/            lesson text and problems, one .md file per chapter (embedded with include_str!)
src/main.rs         entry point: argument handling, terminal set-up and tear-down
src/cli.rs          --outline, --progress, --selftest, --reset-progress
src/progress.rs     JSON progress store (atomic writes, corrupt-file backup)
src/curriculum/     course structure and the chapter-file parser
src/engine/         expression parser, answer validators, linear algebra, statistics, calculus, RNG
src/ml/             linear regression, logistic regression, MLP + backprop, optimizers, k-NN, k-means, decision tree, datasets
src/labs/           the 13 interactive sandboxes
src/ui/             application loop, course map, lesson reader, practice screen, widgets
```

Dependencies: `ratatui` (with its `crossterm` backend), `serde`, `serde_json`.
All pure Rust — no OpenSSL, no C libraries beyond libc.

## Writing content

Each chapter file uses a small line-based format:

```
%% CHAPTER: Title
%% LABS: graph, descent            (optional: labs linked from this chapter)
%% LESSON: Lesson title
...markdown-style text: #, ##, lists, > callouts, ``` blocks, **bold**, `code`...
%% PROBLEMS
Q: Question text
O: an option                       (multiple choice only)
P: prompt for one step             (optional; repeat P:/A: for multi-step problems)
A: num 5/8 ~0.01                   (answer: num | mc | text | alg | ineq | list)
V: 3/8 + 1/4                       (independent expression that must equal a num answer)
H: a hint                          (repeatable)
S: worked solution                 (repeatable)
```

`cargo test` enforces the content rules: every lesson has a worked example, a
diagram block and at least five problems with solutions; every stored answer
is accepted by its own validator; and every `V:` expression is recomputed and
compared with the stated answer.

## Verification

```sh
cargo check
cargo test                    # unit tests for the solvers, models, labs, UI and content
cargo build --release
./target/release/ml-academy --selftest
```

The tests check every hand-derived gradient (linear regression, logistic
regression, the MLP, the backprop stepper and the lab landscapes) against
numerical differentiation.
