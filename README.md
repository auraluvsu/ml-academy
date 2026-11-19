# ML Academy

A self-paced course from Foundation GCSE maths to building and training
neural networks from scratch. It runs offline with no runtime dependencies:
every lesson, practice problem, dataset and model is compiled into the
executable. There are two front-ends over the same course:

- **`ml-academy`** — a terminal application for Linux
- **the window app** — the same screens and keys in their own window, in
  charcoal (`#0d0d0d`) and jade (`#00a86b`): `ml-academy.exe` on Windows, an
  app bundle on macOS and `ml-academy-gui` on Linux

- **71 lessons** in six modules, each with worked examples and ASCII diagrams
- **519 practice problems** with instant validation, progressive hints and
  worked solutions (many are multi-step)
- **13 interactive labs** with 36 missions: tweak hyperparameters and watch
  loss curves and decision boundaries update live
- **Search and a glossary**: `/` finds any lesson or practice question, `g`
  lists 106 key terms with one-line definitions and links to their lessons
- **Bookmarks and notes**: in a lesson, `m` bookmarks it and `e` keeps a note
  on it; `m` on the course map lists your bookmarks
- **Spaced repetition**: every problem you practise joins a review queue.
  Ones you got wrong, needed a hint for or skipped come back the next day;
  ones you solve cleanly come back after 3, 7, 16 and then 35 days. The
  course map shows what's due and `r` starts a review
- **End-of-module exams**: twelve mixed questions from every lesson in a
  module, with no hints, one try each and an optional time limit; scoring 80 %
  earns the module a ★ on the course map
- **Statistics**: `s` on the course map shows your streak, time spent,
  problems solved per day, accuracy by module and the lessons to revisit
- **Themes**: `o` on the course map opens the settings, where you can switch
  between dark, light and high-contrast colours in both apps
- **Your own keys**: any key can act as another (say `Alt+S` for `F2` on a
  laptop that hides F-keys behind Fn, or vim-style keys), set in
  `settings.json`; `?` or `F1` lists every shortcut for the screen you're on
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
ml-academy --reset-progress   # delete saved progress (a timestamped .bak copy is kept)
ml-academy --export-progress FILE   # copy your progress to FILE
ml-academy --import-progress FILE   # merge FILE into your progress (nothing is lost)
```

To move progress to another computer, or between the terminal and window
apps, press `x` on the course map to export it to `ml-academy-progress.json`
in your home folder (Documents on Windows), copy that file across, and press
`i` there to merge it in.

Progress is saved to `~/.local/share/ml-academy/progress.json`
(`ML_ACADEMY_DATA_DIR` overrides the directory), and settings such as the
theme to `settings.json` beside it. In the dark theme the terminal app uses
your terminal's own colours; the light and high-contrast themes set every
colour themselves, so they look the same in any terminal (best with 24-bit
colour).

Key remaps go in the same file, each mapping the key you press to the key it
should act as:

```json
{
  "theme": "dark",
  "keys": { "alt+s": "f2", "ctrl+d": "pgdn" }
}
```

Keys are written like `f2`, `ctrl+d`, `alt+shift+left`, `pgdn`, `space`,
`enter` or a single character. The original key keeps working, and a remapped
plain letter still types normally in answers, searches and notes. Press `r` on
the settings screen to load changes; entries that can't be read are listed
there and ignored. Each save merges in
whatever is already on disk, so the terminal and window apps can be open at
the same time without losing each other's progress. Resetting, or finding the
file unreadable, first copies it to `progress.json.<unix-time>.bak` beside it;
the newest five backups are kept.

## Windows application

`ml-academy.exe` is a single self-contained file for 64-bit Windows 10/11 —
no installer and no console window. It draws the same character grid as the
terminal version with an embedded font, so the layout and controls are
identical. Progress is saved to `%APPDATA%\ml-academy\progress.json`.

The mouse works too: click modules, lessons, labs, exams and search results to
open them, click a lab's controls and their ◂ ▸ arrows, scroll with the wheel,
and click a plot to move its point (k-NN, gradient descent, tangent). The
terminal app can use the mouse as well: switch it on in the settings (`o`).

Extra keys in the window: `Ctrl` `+` / `Ctrl` `-` / `Ctrl` `0` zoom, `F11`
full screen, `Ctrl` `V` paste. Lab plots — curves, loss charts, scatter points and decision
regions — are drawn at full pixel resolution with smooth, anti-aliased lines and
shading, where the terminal uses Braille dots and half blocks. The zoom, window size and position, and whether it was maximised or
full screen, are remembered in `window.json` next to `progress.json`.

Download it from the repository's *Releases* page; every merge to `master`
publishes a new one.

The executable isn't code-signed yet, so the first time you run it Windows
may show **"Windows protected your PC"**. Click **More info**, check that the
file is the one you downloaded (compare it with `SHA256SUMS` from the same
release: `Get-FileHash ml-academy-*.exe` in PowerShell), then click **Run
anyway**.

### Signing releases

The **Release** workflow signs the exe with `scripts/sign-windows.sh`
(Authenticode via `osslsigncode`, SHA-256, timestamped) whenever two
repository secrets exist, and publishes it unsigned otherwise:

- `WINDOWS_CERT_PFX`: the code-signing certificate and key as a `.pfx`,
  base64-encoded (`base64 -w0 cert.pfx`)
- `WINDOWS_CERT_PASSWORD`: its password

Pull requests check the script with a throwaway self-signed certificate.

A `.pfx` only works with a certificate whose key can be exported. Since June
2023, publicly trusted code-signing certificates (OV as well as EV) must keep
their key in a hardware token or a cloud HSM, so a newly bought one can't be
used this way. In that case, sign with Azure Trusted Signing or the CA's
cloud-signing service instead: replace the step that calls the script with the
service's own signing command (for example `jsign`, which runs on Linux and
supports Azure Trusted Signing and most cloud key stores).

### On macOS and Linux

The same window app is released for macOS 11+ as a universal app bundle
(Apple silicon and Intel; unzip it and move *ML Academy* to Applications —
it isn't notarised, so the first time right-click it and choose **Open**) and
for Linux as `ml-academy-gui`, whose archive includes `install.sh` to add it
and its icon to your applications menu under `~/.local`. Build them yourself
with `./scripts/package-macos.sh` (on a Mac) or `./scripts/package-linux-gui.sh`.

## Licence

ML Academy is free software under the **GNU General Public License, version 3
or later** (`GPL-3.0-or-later`; see `LICENSE`). The embedded Adwaita Mono font
is under the SIL Open Font License (`assets/fonts/OFL.txt`).

## Packages

`packaging/` holds definitions for the AUR, Fedora COPR, Flathub, Scoop and
winget, and every release attaches them filled in for that version
(`ml-academy-<version>-packaging.tar.gz`). `packaging/README.md` explains how
to publish each one.

## Releases

Every merge to `master` publishes a release with its own tag: the Windows
executable, the Linux terminal and window apps, the macOS app and a
`SHA256SUMS` file. The version follows the conventional commits merged since
the previous release:

| Since the last release | Next version |
| --- | --- |
| a breaking change (`feat!: …`, or a `BREAKING CHANGE:` footer) | 2.0.0 |
| at least one `feat: …` | 1.1.0 |
| anything else (`fix`, `docs`, `ci`, …) | 1.0.1 |

`scripts/next-version.sh` shows what the next version will be, and
`scripts/release-notes.sh v1.1.0 HEAD` previews its notes. The **Release**
workflow stamps the version into the build (`ml-academy --version` reports
it), runs the tests, builds everything and creates the tag with the release.
Tags are the record of versions; the `version` in `Cargo.toml` is only used
for local builds and until the first tag.

To release a particular version instead, push its tag yourself
(`git tag v2.0.0 && git push origin v2.0.0`).

Pull requests run the **Build** workflow (tests and every package), so its
artifacts can be tried before merging.

To build it yourself on Linux (cross-compiling with zig as the linker):

```sh
rustup target add x86_64-pc-windows-gnu
cargo install cargo-zigbuild          # needs zig: https://ziglang.org/download
./scripts/build-windows.sh            # produces dist/windows/ml-academy.exe
```

On Windows itself, `cargo build --release --features gui --bin ml-academy-gui`
works with the standard Rust toolchain. The same front-end also runs on Linux
(`cargo run --release --features gui --bin ml-academy-gui`).

## Curriculum

| Module | Topic |
| --- | --- |
| 1 | Foundation GCSE Maths Bridge — number, algebra, straight-line graphs, probability, averages |
| 2 | Higher GCSE & A-Level Core Maths — functions, exponentials/logs, trigonometry, distance, calculus, statistics, distributions and Bayes, entropy and cross-entropy, partial derivatives, gradients and Jacobians |
| 3 | Linear Algebra from Scratch — vectors, dot products, norms, matrices, determinants, eigenvectors, covariance and PCA, the SVD |
| 4 | Classical Machine Learning — the ML workflow, linear and logistic regression, trees, k-NN, k-means, cross-validation, precision/recall/F1, ROC and AUC, the bias–variance trade-off, feature scaling, naive Bayes, SVMs, random forests, gradient boosting |
| 5 | Deep Learning — perceptrons, MLPs, activations, forward/backward propagation, optimizers, regularization, initialisation and batch norm, CNNs, RNNs, tokenisation and embeddings, attention and a transformer block |
| 6 | Capstone Model Builder — build, train and evaluate three models |

## Project layout

```
content/            lesson text and problems, one .md file per chapter (embedded with include_str!)
content/glossary.md key terms: `term | definition | lesson number`, one per line
src/lib.rs          the shared library: everything below except the two entry points
src/main.rs         terminal entry point: argument handling, terminal set-up and tear-down
src/bin/ml-academy-gui.rs   window entry point (feature "gui")
src/cli.rs          --outline, --progress, --selftest, --reset-progress
src/progress.rs     JSON progress store (atomic writes, corrupt-file backup)
src/settings.rs     settings.json: the learner's preferences, shared by both front-ends
src/curriculum/     course structure and the chapter-file parser
src/engine/         expression parser, answer validators, linear algebra, statistics, calculus, RNG
src/ml/             linear regression, logistic regression, MLP + backprop, optimizers, k-NN, k-means, decision tree,
                    naive Bayes, linear SVM, random forest, gradient boosting, metrics (ROC, AUC, k-fold), scaling, datasets,
                    initialisation and batch norm, convolution, RNN, BPE tokeniser, a transformer block trained from scratch
src/labs/           the 13 interactive sandboxes
src/ui/             screens shared by both front-ends: course map, lesson reader, practice, exams, settings, widgets
src/ui/vector.rs    plots recorded as shapes, which the window app paints at full resolution
src/ui/keymap.rs    key remaps from settings.json; src/ui/shortcuts.rs: every shortcut, for the help
src/ui/theme.rs     colour schemes (dark, light, high contrast for each front-end) and data colours
src/gui/            the window front-end: colour scheme, pixel renderer, key mapping, event loop
assets/fonts/       Adwaita Mono (SIL Open Font License), embedded in the window front-end
assets/windows/     icon and version resources for the .exe
assets/icons/       the app icon as PNG; assets/linux/ (desktop entry, installer), assets/macos/ (Info.plist)
                    (packaged by scripts/package-linux-gui.sh and scripts/package-macos.sh)
scripts/            build-windows.sh, sign-windows.sh, release-notes.sh
tests/              robustness.rs: random and mutated input for every answer checker
fuzz/               cargo-fuzz targets for the same (nightly only; see fuzz/README.md)
.github/workflows/  build.yml: test, then build both binaries on every push to master
                    release.yml: publish a GitHub Release for every v* tag
```

Dependencies: `ratatui` (with its `crossterm` backend), `serde`, `serde_json`.
The window front-end adds `winit`, `softbuffer` and `fontdue`, only when the
`gui` feature is enabled. All pure Rust — no OpenSSL, no C libraries.

## Writing content

Each chapter file uses a small line-based format:

```
%% CHAPTER: Title
%% LABS: graph, descent            (optional: labs linked from this chapter)
%% LESSON: Lesson title
...markdown-style text: #, ##, lists, > callouts, ``` blocks, **bold**, `code`...
%% PROBLEMS
Q: Question text
I: stable-id                       (optional: progress key; defaults to a hash of the question)
O: an option                       (multiple choice only)
P: prompt for one step             (optional; repeat P:/A: for multi-step problems)
G: a = int(2, 9); x = nz(-5, 5)    (optional: a generated problem, see below)
A: num 5/8 ~0.01                   (answer kind and value: see below)
V: 3/8 + 1/4                       (independent expression that must equal a num answer)
H: a hint                          (repeatable)
S: worked solution                 (repeatable)
```

A problem with `G:` lines is **generated**: it gets fresh numbers every
practice session. `G:` defines single-letter variables in order — `int(lo, hi)`,
`nz(lo, hi)` (never zero), `choice(p, q, …)` or any expression of earlier
variables — and `{a}` or `{= a*x + b}` anywhere in the problem is replaced
by the value. Other braces, like the set answer `{2, 3}`, are left alone.

```
Q: Solve {a}x + {b} = {c}.
G: a = int(2, 9); x = nz(-6, 9); b = int(1, 20); c = a*x + b
A: num {x}
V: ({c} - {b}) / {a}
S: x = **{x}**
```

`cargo test` checks 200 variants of every generated problem.

Answer kinds (`~tol` sets the tolerance where numbers are compared):

| Kind | Example | Accepts |
| --- | --- | --- |
| `num` | `num 5/8 ~0.01` | any expression with that value: `0.625`, `10/16`, `x = 5/8`… |
| `mc` | `mc B` | the option letter |
| `text` | `text overfitting \| over-fitting` | any listed form, ignoring case and spaces |
| `alg` | `alg 3x + 6` | any equivalent expression (`N:` lists forms that don't count) |
| `ineq` | `ineq x <= -2` | the inequality either way round |
| `list` | `list 3, 5` | numbers in order |
| `vec` | `vec 3, -1, 2` | `(3, -1, 2)`, `[3, -1, 2]` or bare components |
| `mat` | `mat 1, 2; 3, 4` | rows separated by `;` or nested brackets `[[1, 2], [3, 4]]` |
| `set` | `set {2, 3}` | the elements in any order; `{}` is the empty set |
| `interval` | `interval (-inf, 3]` | bracket notation, or the matching inequality (`x <= 3`) |

`cargo test` enforces the content rules: every lesson has a worked example, a
diagram block and at least five problems with solutions; every stored answer
is accepted by its own validator; and every `V:` expression is recomputed and
compared with the stated answer.

## Verification

```sh
cargo fmt --check             # formatting (rustfmt.toml)
cargo clippy --all-targets --features gui -- -D warnings
cargo check
cargo test                    # unit tests for the solvers, models, labs, UI and content
cargo test --features gui     # ...plus the window renderer, colour scheme and key mapping
cargo build --release
./target/release/ml-academy --selftest
```

Every screen (course map, lessons, practice, search, glossary, bookmarks and
each lab) is also kept as a text snapshot in `tests/snapshots/`, in both colour
skins. If a change alters a screen on purpose, update them with
`UPDATE_SNAPSHOTS=1 cargo test snapshots` and review the diff.

Everything a learner types goes through the expression parser and the answer
checkers, which must never panic or hang. `tests/robustness.rs` throws a few
thousand random and mutated inputs at them on every `cargo test`
(`ML_ACADEMY_ROBUSTNESS_CASES=1000000` for a longer run), and `fuzz/` has
coverage-guided [cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz) targets:
`cargo +nightly fuzz run answer_check`.

The tests check every hand-derived gradient (linear regression, logistic
regression, the MLP, the backprop stepper and the lab landscapes) against
numerical differentiation. For the window front-end they check, among other
things, that box-drawing lines join without gaps, that every character any
screen can show has a glyph, and that the scheme really is `#0d0d0d` and
`#00a86b`. `ml-academy-gui --smoke-test` opens a hidden window, drives a
lesson, a practice problem and a lab, and reports how many frames it presented.
