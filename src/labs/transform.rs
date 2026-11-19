//! Matrix Transformation Lab: what a 2×2 matrix does to the plane.

use super::{Lab, Mission, canvas, square_bounds};
use crate::engine::linalg::{Eigen2, Matrix, det2, eigen2, inverse2, matvec};
use crate::ui::widgets::{self, Param, Params, kv, kv_colored, note};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::Rect;
use ratatui::style::Color;
use ratatui::text::Line;
use ratatui::widgets::canvas::{Context, Line as CanvasLine};

const PRESETS: &[(&str, [f64; 4])] = &[
    ("identity (do nothing)", [1.0, 0.0, 0.0, 1.0]),
    ("scale ×2", [2.0, 0.0, 0.0, 2.0]),
    ("stretch x only", [2.0, 0.0, 0.0, 1.0]),
    ("rotate 90° anticlockwise", [0.0, -1.0, 1.0, 0.0]),
    ("shear", [1.0, 1.0, 0.0, 1.0]),
    ("reflect in the line y = x", [0.0, 1.0, 1.0, 0.0]),
    ("project onto the x-axis", [1.0, 0.0, 0.0, 0.0]),
    ("symmetric stretch", [2.0, 1.0, 1.0, 2.0]),
];

type Segment = ((f64, f64), (f64, f64));

/// An "F" shape: asymmetric, so flips and rotations are easy to see.
const SHAPE: &[Segment] = &[((0.2, 0.1), (0.2, 0.9)), ((0.2, 0.9), (0.75, 0.9)), ((0.2, 0.55), (0.6, 0.55))];

const SQUARE: [(f64, f64); 4] = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];

pub struct TransformLab {
    params: Params,
    preset: usize,
    done: [bool; 3],
}

impl TransformLab {
    pub fn new() -> Self {
        TransformLab {
            params: Params::new(vec![
                Param::float("a", "a  (top-left)", 1.0, -3.0, 3.0, 0.25, 2),
                Param::float("b", "b  (top-right)", 0.0, -3.0, 3.0, 0.25, 2),
                Param::float("c", "c  (bottom-left)", 0.0, -3.0, 3.0, 0.25, 2),
                Param::float("d", "d  (bottom-right)", 1.0, -3.0, 3.0, 0.25, 2),
            ]),
            preset: 0,
            done: [false; 3],
        }
    }

    fn matrix(&self) -> Matrix {
        vec![vec![self.params.get("a"), self.params.get("b")], vec![self.params.get("c"), self.params.get("d")]]
    }

    fn check(&mut self) {
        let m = self.matrix();
        let nonzero = m.iter().flatten().any(|v| *v != 0.0);
        self.done[0] |= nonzero && det2(&m).abs() < 1e-9;
        match eigen2(&m) {
            Eigen2::Complex { .. } => self.done[1] = true,
            Eigen2::Real { values, .. } => {
                let off_axis = m[0][1] != 0.0 || m[1][0] != 0.0;
                self.done[2] |= off_axis && (values[0] - 3.0).abs() < 1e-9 && (values[1] - 1.0).abs() < 1e-9;
            }
        }
    }
}

fn outline(ctx: &mut Context, m: Option<&Matrix>, color: Color) {
    let map = |p: (f64, f64)| match m {
        Some(m) => {
            let v = matvec(m, &[p.0, p.1]);
            (v[0], v[1])
        }
        None => p,
    };
    for i in 0..4 {
        let (p, q) = (map(SQUARE[i]), map(SQUARE[(i + 1) % 4]));
        ctx.draw(&CanvasLine { x1: p.0, y1: p.1, x2: q.0, y2: q.1, color });
    }
    for (p, q) in SHAPE {
        let (p, q) = (map(*p), map(*q));
        ctx.draw(&CanvasLine { x1: p.0, y1: p.1, x2: q.0, y2: q.1, color });
    }
}

impl Lab for TransformLab {
    fn controls(&mut self) -> Option<&mut crate::ui::widgets::Params> {
        Some(&mut self.params)
    }

    fn on_key(&mut self, key: KeyEvent) {
        if key.code == KeyCode::Char('p') {
            self.preset = (self.preset + 1) % PRESETS.len();
            for (k, v) in ["a", "b", "c", "d"].iter().zip(PRESETS[self.preset].1) {
                self.params.set(k, v);
            }
        } else {
            self.params.handle_key(key);
        }
        self.check();
    }

    fn draw(&mut self, f: &mut Frame, area: Rect) {
        let (main, side) = widgets::lab_split(area);
        let m = self.matrix();
        let eig = eigen2(&m);
        let (xr, yr) = square_bounds(main, 4.0);
        let c = canvas(" grey = before · yellow = after ".into(), xr, yr, |ctx| {
            widgets::draw_axes(ctx, xr, yr);
            outline(ctx, None, Color::DarkGray);
            ctx.layer();
            if let Eigen2::Real { vectors, .. } = &eig {
                for v in vectors {
                    let t = 6.0;
                    ctx.draw(&CanvasLine { x1: -t * v[0], y1: -t * v[1], x2: t * v[0], y2: t * v[1], color: Color::Magenta });
                }
            }
            ctx.layer();
            outline(ctx, Some(&m), Color::Yellow);
            widgets::arrow(ctx, (0.0, 0.0), (m[0][0], m[1][0]), Color::LightRed, "i");
            widgets::arrow(ctx, (0.0, 0.0), (m[0][1], m[1][1]), Color::LightGreen, "j");
        });
        f.render_widget(c, main);

        let det = det2(&m);
        let mut info: Vec<Line> = vec![
            note(format!("M = [ {:>5.2} {:>5.2} ]", m[0][0], m[0][1])),
            note(format!("    [ {:>5.2} {:>5.2} ]", m[1][0], m[1][1])),
            kv_colored("i = (1,0) →", format!("({}, {})", m[0][0], m[1][0]), Color::LightRed),
            kv_colored("j = (0,1) →", format!("({}, {})", m[0][1], m[1][1]), Color::LightGreen),
            kv("det = ad − bc", format!("{det:.3}")),
            kv(
                "meaning",
                if det.abs() < 1e-9 {
                    "area → 0: plane squashed flat".to_string()
                } else if det < 0.0 {
                    format!("area ×{:.2}, and flipped over", det.abs())
                } else {
                    format!("area ×{det:.2}")
                },
            ),
        ];
        match inverse2(&m) {
            Some(inv) => {
                info.push(kv("inverse", format!("[ {:>5.2} {:>5.2} ]", inv[0][0], inv[0][1])));
                info.push(kv("", format!("[ {:>5.2} {:>5.2} ]", inv[1][0], inv[1][1])));
            }
            None => info.push(kv_colored("inverse", "none — singular matrix", Color::Red)),
        }
        match &eig {
            Eigen2::Real { values, vectors } => {
                for i in 0..2 {
                    info.push(kv_colored(
                        if i == 0 { "eigenvalue λ₁" } else { "eigenvalue λ₂" },
                        format!("{:.3}  along ({:.2}, {:.2})", values[i], vectors[i][0], vectors[i][1]),
                        Color::Magenta,
                    ));
                }
                info.push(kv("check", format!("λ₁·λ₂ = {:.2} = det", values[0] * values[1])));
            }
            Eigen2::Complex { re, im } => {
                info.push(kv_colored("eigenvalues", format!("{re:.2} ± {im:.2}i (complex)"), Color::Magenta));
                info.push(kv("meaning", "every direction gets turned:"));
                info.push(kv("", "no real eigenvectors"));
            }
        }
        info.push(kv("preset (p)", PRESETS[self.preset].0));
        widgets::side_panel(f, side, &self.params, info, &self.missions());
    }

    fn missions(&self) -> Vec<Mission> {
        vec![
            Mission { id: "singular", text: "Squash the plane flat: a non-zero matrix with det = 0", done: self.done[0] },
            Mission { id: "rotation", text: "Find a matrix with no real eigenvectors", done: self.done[1] },
            Mission { id: "eig31", text: "Get eigenvalues 3 and 1 with b or c non-zero", done: self.done[2] },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::super::testkit::*;
    use super::*;

    #[test]
    fn presets_trigger_missions() {
        let mut lab = TransformLab::new();
        assert!(lab.missions().iter().all(|m| !m.done));
        for _ in 0..3 {
            lab.on_key(ch('p'));
        }
        assert!(done(&lab, "rotation"), "the 90° rotation has complex eigenvalues");
        assert!(render(&mut lab, 110, 34).contains("complex"));
        for _ in 0..3 {
            lab.on_key(ch('p'));
        }
        assert!(done(&lab, "singular"), "projection has determinant 0");
        assert!(render(&mut lab, 110, 34).contains("singular"));
        lab.on_key(ch('p'));
        assert!(done(&lab, "eig31"));
        let screen = render(&mut lab, 110, 34);
        assert!(screen.contains("3.000") && screen.contains("1.000"), "{screen}");
    }
}
