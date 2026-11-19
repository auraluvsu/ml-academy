//! Interactive sandboxes. Each lab owns its state, reacts to keys, optionally
//! animates on ticks, and reports "missions" (small goals) that are saved to
//! the learner's progress once achieved.

mod backprop;
mod descent;
mod graph;
mod kmeans;
mod knn;
mod linreg;
mod logreg;
mod mlp;
mod optimizers;
mod tangent;
mod transform;
mod tree;
mod vectors;

use ratatui::Frame;
use ratatui::crossterm::event::KeyEvent;
use ratatui::layout::Rect;
use ratatui::symbols::Marker;
use ratatui::widgets::Block;
use ratatui::widgets::canvas::{Canvas, Context};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mission {
    pub id: &'static str,
    pub text: &'static str,
    pub done: bool,
}

pub trait Lab {
    fn on_key(&mut self, key: KeyEvent);
    /// Advance any animation; return true if the screen needs redrawing.
    fn tick(&mut self) -> bool {
        false
    }
    fn draw(&mut self, f: &mut Frame, area: Rect);
    fn missions(&self) -> Vec<Mission>;
    /// A click on the lab's plot at world position (x, y), for labs where
    /// that means something (moving a point). Returns whether it did.
    fn on_plot_click(&mut self, _x: f64, _y: f64) -> bool {
        false
    }
    /// The lab's controls, so a click can select one directly.
    fn controls(&mut self) -> Option<&mut crate::ui::widgets::Params> {
        None
    }
}

pub struct LabInfo {
    pub id: &'static str,
    pub title: &'static str,
    pub blurb: &'static str,
    /// Lab-specific keys shown in the footer.
    pub keys: &'static str,
    /// What to try, shown in the help pop-up (press ?).
    pub guide: &'static str,
}

pub const LABS: &[LabInfo] = &[
    LabInfo {
        id: "graph",
        title: "Graph Explorer",
        blurb: "Reshape lines, quadratics, exponentials, logs, waves and activation functions live.",
        keys: "",
        guide: "Pick a function family with the first control, then change its numbers and watch the curve move.\n\nTry: on the Line family, raise m and see the line steepen; make m negative and it slopes down; change c and the whole line slides up and down without changing steepness.\n\nOn the Quadratic family, flip the sign of a to turn the valley into a hill. The readout shows the vertex and roots.\n\nThe last three families are the activation functions used in neural networks: w squeezes them horizontally, b slides them sideways.",
    },
    LabInfo {
        id: "tangent",
        title: "Tangent & Derivative Lab",
        blurb: "Shrink a secant line into a tangent and watch the gradient appear.",
        keys: "",
        guide: "The yellow line joins two points on the curve, h apart. Its slope is rise over run: (f(x+h) − f(x)) / h.\n\nShrink h and the yellow secant swings onto the green tangent line. The slope it settles on is the derivative f'(x).\n\nMove x0 along the curve: where the curve is climbing the gradient is positive, where it is falling it is negative, and at the top of a hill or the bottom of a valley it is exactly zero.",
    },
    LabInfo {
        id: "descent",
        title: "Gradient Descent Playground",
        blurb: "Roll a ball downhill using only the gradient; tune the learning rate and see it converge or explode.",
        keys: "space run/pause · s step · r reset",
        guide: "Each step moves x against the gradient: x ← x − lr · f'(x).\n\nPress s to take one step and read the arithmetic in the readout, or space to run.\n\nSmall learning rate: safe but slow. Bigger: faster — until the steps overshoot the valley and the ball bounces further away every time (divergence).\n\nOn the Double well, where you start decides which valley you end in. Gradient descent only ever feels the local slope.",
    },
    LabInfo {
        id: "vectors",
        title: "Vector Lab",
        blurb: "Add, scale and compare 2-D vectors; see dot products, norms and angles update live.",
        keys: "",
        guide: "a (cyan) and b (magenta) are arrows from the origin. The green arrow is a + b: walk along a, then along b.\n\nThe yellow arrow is k·a: scaling stretches (|k| > 1), shrinks (|k| < 1) or reverses (k < 0) a vector without turning it.\n\nWatch the dot product: positive when the arrows point roughly the same way, zero when they are at right angles, negative when they oppose.",
    },
    LabInfo {
        id: "transform",
        title: "Matrix Transformation Lab",
        blurb: "Bend the plane with a 2×2 matrix; watch determinants and eigenvectors emerge.",
        keys: "p next preset",
        guide: "A 2×2 matrix moves every point of the plane. Its columns say where the unit arrows land: i → (a, c) in red and j → (b, d) in green.\n\nThe yellow parallelogram is where the unit square ends up. Its area is |det|. If det = 0 the square is squashed flat and the transformation cannot be undone (no inverse).\n\nMagenta lines are eigenvector directions: points on them stay on them, only stretched by the eigenvalue. Press p to step through presets.",
    },
    LabInfo {
        id: "knn",
        title: "k-Nearest Neighbours Lab",
        blurb: "Move a query point and change k; watch the vote and the decision regions change.",
        keys: "n new data",
        guide: "The white ✚ is a new point to classify. Its k nearest training points (shown in white, in their class's shape) vote; the majority wins.\n\nThe background shows the prediction for every possible position. With k = 1 it is jagged — it memorises every stray point (overfitting). Larger k smooths the regions; very large k blurs real structure away (underfitting).\n\nCompare training accuracy with validation accuracy (hollow points were held back) to pick a good k.",
    },
    LabInfo {
        id: "kmeans",
        title: "k-Means Clustering Lab",
        blurb: "Step through assign-and-update and watch centroids find the clusters.",
        keys: "s step · space run/pause · r re-seed centroids · n new data",
        guide: "No labels here: the algorithm must discover the groups.\n\nPress s repeatedly. Assign: every point takes the colour and shape of its nearest centroid (✚). Update: every centroid jumps to the mean of its points. Repeat until nothing changes.\n\nThe inertia (total squared distance to centroids) can only go down. Press r for a different random start — sometimes k-means settles in a worse arrangement. The elbow table shows how inertia falls as k grows.",
    },
    LabInfo {
        id: "tree",
        title: "Decision Tree Lab",
        blurb: "Grow a tree one level at a time and see its rectangular decision regions.",
        keys: "n new data",
        guide: "A decision tree asks yes/no questions such as 'is x ≤ 0.4?'. Each question cuts a region in two with a straight horizontal or vertical line.\n\nIncrease max depth one notch at a time and watch each new cut appear. Deep trees carve out tiny boxes around individual points: training accuracy climbs to 100 % while validation accuracy falls — overfitting you can see.\n\nRaise min leaf size to forbid tiny boxes.",
    },
    LabInfo {
        id: "linreg",
        title: "Capstone 1 · Linear Regressor",
        blurb: "Fit house prices with gradient descent — by hand first, then let the machine do it.",
        keys: "space train/pause · s one epoch · r reset model · n new data",
        guide: "Data: floor area (in units of 100 m²) against price (in units of £100k). The model is price = w·area + b.\n\nFirst try by hand: select w and b and nudge them to pull the white line through the points while watching the MSE fall.\n\nThen press r and space: gradient descent does the same thing automatically using the two gradients in the readout. Try different learning rates. The dashed grey line is the exact best fit computed by formula — training should land on it.\n\nYellow points are test data the model never trains on.",
    },
    LabInfo {
        id: "logreg",
        title: "Capstone 2 · Logistic Classifier",
        blurb: "Separate two point clouds; watch the probability landscape and boundary rotate into place.",
        keys: "space train/pause · s one epoch · r reset model · n new data",
        guide: "The model computes z = w1·x + w2·y + b and squashes it with the sigmoid to get P(red).\n\nBackground colour is that probability: blue ≈ 0, red ≈ 1. The pale band is the decision boundary where P = 0.5, i.e. where z = 0 — always a straight line.\n\nTrain with space. Reduce the separation so the clouds overlap: no straight line can be perfect and the loss stops falling above zero. Hollow points are test data.",
    },
    LabInfo {
        id: "mlp",
        title: "Capstone 3 · Neural Network (MLP)",
        blurb: "Build a multi-layer perceptron, train it on XOR, circles, moons or pixel patterns, live.",
        keys: "space train/pause · s one epoch · r new weights · n new data",
        guide: "Choose a dataset, an architecture and an optimiser, then press space and watch loss and accuracy epoch by epoch.\n\nXOR is the classic problem no single straight line can solve. A hidden layer bends the boundary. Set activation to 'linear' to see that without a non-linear activation the hidden layer is useless.\n\nIf training stalls, press r for fresh random weights — initialisation matters. Try 1 hidden unit, then 2, then 4. Try SGD against Adam at the same learning rate.\n\nThe 'Line patterns' dataset has nine pixel inputs and four classes, using a softmax output.",
    },
    LabInfo {
        id: "backprop",
        title: "Backpropagation Stepper",
        blurb: "Walk through one forward and backward pass of a 2-2-1 network, number by number.",
        keys: "→/space next step · ← back · t train 500 epochs · r reset weights",
        guide: "A tiny network (2 inputs, 2 hidden sigmoid neurons, 1 sigmoid output) learns XOR.\n\nPress → to advance one calculation at a time. Steps 1–6 are the forward pass: weighted sums and activations. Step 7 measures the error. Steps 8–13 are the backward pass: the chain rule assigns each weight its share of the blame. Step 14 nudges every weight downhill, and step 15 confirms the loss went down.\n\nChange the training sample with the controls, and press t to fast-forward training.",
    },
    LabInfo {
        id: "optimizers",
        title: "Optimizer Race",
        blurb: "SGD vs Momentum vs Adam on the same landscape, from the same start.",
        keys: "space run/pause · s step · r reset",
        guide: "Three optimisers start at the same point on a loss landscape (brighter bands = higher loss).\n\nOn the Ravine, plain SGD (red) zig-zags across the steep direction and crawls along the shallow one. Momentum (yellow) builds up speed along the valley floor. Adam (green) rescales each direction separately.\n\nRaise the learning rate until SGD explodes — the steep direction sets the limit. Change beta to give Momentum more or less memory.",
    },
];

pub fn info(id: &str) -> Option<&'static LabInfo> {
    LABS.iter().find(|l| l.id == id)
}

pub fn create(id: &str) -> Option<Box<dyn Lab>> {
    Some(match id {
        "graph" => Box::new(graph::GraphLab::new()),
        "tangent" => Box::new(tangent::TangentLab::new()),
        "descent" => Box::new(descent::DescentLab::new()),
        "vectors" => Box::new(vectors::VectorLab::new()),
        "transform" => Box::new(transform::TransformLab::new()),
        "knn" => Box::new(knn::KnnLab::new()),
        "kmeans" => Box::new(kmeans::KMeansLab::new()),
        "tree" => Box::new(tree::TreeLab::new()),
        "linreg" => Box::new(linreg::LinRegLab::new()),
        "logreg" => Box::new(logreg::LogRegLab::new()),
        "mlp" => Box::new(mlp::MlpLab::new()),
        "backprop" => Box::new(backprop::BackpropLab::new()),
        "optimizers" => Box::new(optimizers::OptimizerLab::new()),
        _ => return None,
    })
}

/// Total number of missions across all labs.
pub fn total_missions() -> usize {
    LABS.iter().filter_map(|l| create(l.id)).map(|lab| lab.missions().len()).sum()
}

/// World bounds giving square units on a Braille canvas: `r` is the vertical
/// half-height; the horizontal half-width follows from the cell aspect ratio.
pub(crate) fn square_bounds(area: Rect, r: f64) -> ((f64, f64), (f64, f64)) {
    let w = area.width.saturating_sub(2).max(1) as f64;
    let h = area.height.saturating_sub(2).max(1) as f64;
    let rx = r * w / (2.0 * h);
    ((-rx, rx), (-r, r))
}

pub(crate) fn canvas<'a, F>(title: String, xr: (f64, f64), yr: (f64, f64), paint: F) -> PlotCanvas<'a, F>
where
    F: Fn(&mut Context),
{
    let canvas = Canvas::default()
        .block(Block::bordered().title(title).border_style(crate::ui::theme::dim()))
        .marker(Marker::Braille)
        .x_bounds([xr.0, xr.1])
        .y_bounds([yr.0, yr.1])
        .paint(paint);
    PlotCanvas { canvas, xr, yr }
}

/// A bordered Braille canvas that also records its lines and dots (drawn
/// with `widgets::line` and `widgets::dots`) for the window app to paint
/// smoothly; see `ui::vector`.
pub(crate) struct PlotCanvas<'a, F: Fn(&mut Context)> {
    canvas: Canvas<'a, F>,
    xr: (f64, f64),
    yr: (f64, f64),
}

impl<F: Fn(&mut Context)> ratatui::widgets::Widget for PlotCanvas<'_, F> {
    fn render(self, area: Rect, buf: &mut ratatui::buffer::Buffer) {
        crate::ui::vector::canvas_begin();
        self.canvas.render(area, buf);
        crate::ui::vector::canvas_end(Block::bordered().inner(area), self.xr, self.yr);
    }
}

#[cfg(test)]
pub(crate) mod testkit {
    use super::*;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use ratatui::crossterm::event::{KeyCode, KeyModifiers};

    pub fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    pub fn ch(c: char) -> KeyEvent {
        key(KeyCode::Char(c))
    }

    /// Render a lab at the given size and return the screen as text.
    pub fn render(lab: &mut dyn Lab, w: u16, h: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
        terminal.draw(|f| lab.draw(f, f.area())).unwrap();
        let buf = terminal.backend().buffer().clone();
        let mut out = String::new();
        for y in 0..h {
            for x in 0..w {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    pub fn done(lab: &dyn Lab, id: &str) -> bool {
        lab.missions().iter().find(|m| m.id == id).unwrap_or_else(|| panic!("no mission {id}")).done
    }

    /// Select the parameter with this label prefix by pressing Down, then
    /// press Right/Left `n` times.
    pub fn nudge(lab: &mut dyn Lab, downs: usize, dir: KeyCode, n: usize) {
        for _ in 0..downs {
            lab.on_key(key(KeyCode::Down));
        }
        for _ in 0..n {
            lab.on_key(key(dir));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testkit::*;
    use super::*;
    use ratatui::crossterm::event::KeyCode;

    #[test]
    fn every_lab_can_be_created_and_has_missions() {
        for l in LABS {
            let lab = create(l.id).unwrap_or_else(|| panic!("lab {} missing", l.id));
            let missions = lab.missions();
            assert!(!missions.is_empty(), "{} has no missions", l.id);
            assert!(missions.iter().all(|m| !m.done), "{} starts with a completed mission", l.id);
            let mut ids: Vec<_> = missions.iter().map(|m| m.id).collect();
            ids.sort_unstable();
            ids.dedup();
            assert_eq!(ids.len(), missions.len());
            assert!(!l.guide.is_empty() && !l.blurb.is_empty());
        }
        assert!(create("nope").is_none());
        assert!(total_missions() >= 26);
    }

    #[test]
    fn every_lab_renders_at_many_sizes_and_survives_key_mashing() {
        let keys = [
            KeyCode::Right,
            KeyCode::Down,
            KeyCode::Left,
            KeyCode::Char(' '),
            KeyCode::Char('s'),
            KeyCode::Right,
            KeyCode::Down,
            KeyCode::Right,
            KeyCode::Char('n'),
            KeyCode::Char('p'),
            KeyCode::Char('t'),
            KeyCode::Up,
            KeyCode::Left,
            KeyCode::Char('r'),
            KeyCode::Char(' '),
        ];
        for l in LABS {
            let mut lab = create(l.id).unwrap();
            for (w, h) in [(80, 24), (100, 30), (160, 50), (60, 16), (20, 6)] {
                let screen = render(lab.as_mut(), w, h);
                assert!(!screen.trim().is_empty(), "{} drew nothing at {w}x{h}", l.id);
            }
            for round in 0..6 {
                for k in keys {
                    lab.on_key(key(k));
                    for _ in 0..3 {
                        lab.tick();
                    }
                }
                let _ = render(lab.as_mut(), 90 + round * 7, 28 + round);
                let _ = lab.missions();
            }
        }
    }
}
