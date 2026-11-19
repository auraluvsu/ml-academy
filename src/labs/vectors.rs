//! Vector Lab: addition, scaling, dot products, norms and angles in 2-D.

use super::{Lab, Mission, canvas, square_bounds};
use crate::engine::linalg::{add, cosine_similarity, dot, norm_l1, norm_l2, scale};
use crate::ui::widgets::{self, Param, Params, kv, kv_colored, note};
use ratatui::Frame;
use ratatui::crossterm::event::KeyEvent;
use ratatui::layout::Rect;
use ratatui::style::Color;
use ratatui::text::Line;
use ratatui::widgets::canvas::Line as CanvasLine;

pub struct VectorLab {
    params: Params,
    done: [bool; 3],
}

impl VectorLab {
    pub fn new() -> Self {
        VectorLab {
            params: Params::new(vec![
                Param::float("ax", "a: x component", 3.0, -6.0, 6.0, 0.5, 1),
                Param::float("ay", "a: y component", 1.0, -6.0, 6.0, 0.5, 1),
                Param::float("bx", "b: x component", 1.0, -6.0, 6.0, 0.5, 1),
                Param::float("by", "b: y component", 2.0, -6.0, 6.0, 0.5, 1),
                Param::float("k", "k  (scalar for k·a)", 1.5, -3.0, 3.0, 0.25, 2),
            ]),
            done: [false; 3],
        }
    }

    fn vectors(&self) -> ([f64; 2], [f64; 2], f64) {
        ([self.params.get("ax"), self.params.get("ay")], [self.params.get("bx"), self.params.get("by")], self.params.get("k"))
    }
}

impl Lab for VectorLab {
    fn controls(&mut self) -> Option<&mut crate::ui::widgets::Params> {
        Some(&mut self.params)
    }

    fn on_key(&mut self, key: KeyEvent) {
        self.params.handle_key(key);
        let (a, b, _) = self.vectors();
        let nonzero = norm_l2(&a) > 0.0 && norm_l2(&b) > 0.0;
        self.done[0] |= nonzero && dot(&a, &b).abs() < 1e-9;
        self.done[1] |= nonzero && (cosine_similarity(&a, &b) + 1.0).abs() < 1e-9;
        self.done[2] |= (norm_l2(&a) - 5.0).abs() < 1e-9 && a[0] != 0.0 && a[1] != 0.0;
    }

    fn draw(&mut self, f: &mut Frame, area: Rect) {
        let (main, side) = widgets::lab_split(area);
        let (a, b, k) = self.vectors();
        let sum = add(&a, &b);
        let ka = scale(k, &a);
        let (xr, yr) = square_bounds(main, 8.0);
        let c = canvas(" vectors from the origin ".into(), xr, yr, |ctx| {
            widgets::draw_axes(ctx, xr, yr);
            // the parallelogram: b drawn from the tip of a, and a from the tip of b
            ctx.draw(&CanvasLine { x1: a[0], y1: a[1], x2: sum[0], y2: sum[1], color: Color::DarkGray });
            ctx.draw(&CanvasLine { x1: b[0], y1: b[1], x2: sum[0], y2: sum[1], color: Color::DarkGray });
            ctx.layer();
            widgets::arrow(ctx, (0.0, 0.0), (ka[0], ka[1]), Color::Yellow, "k·a");
            widgets::arrow(ctx, (0.0, 0.0), (sum[0], sum[1]), Color::LightGreen, "a+b");
            ctx.layer();
            widgets::arrow(ctx, (0.0, 0.0), (a[0], a[1]), Color::LightCyan, "a");
            widgets::arrow(ctx, (0.0, 0.0), (b[0], b[1]), Color::LightMagenta, "b");
        });
        f.render_widget(c, main);

        let d = dot(&a, &b);
        let cos = cosine_similarity(&a, &b);
        let angle = cos.acos().to_degrees();
        let relation = if norm_l2(&a) == 0.0 || norm_l2(&b) == 0.0 {
            ("a zero vector has no direction", Color::Gray)
        } else if d.abs() < 1e-9 {
            ("ORTHOGONAL (right angle)", Color::Green)
        } else if d > 0.0 {
            ("pointing a similar way", Color::White)
        } else {
            ("pointing opposite ways", Color::White)
        };
        let info: Vec<Line> = vec![
            kv_colored("a", format!("({}, {})", a[0], a[1]), Color::LightCyan),
            kv_colored("b", format!("({}, {})", b[0], b[1]), Color::LightMagenta),
            kv_colored("a + b", format!("({}, {})", sum[0], sum[1]), Color::LightGreen),
            kv_colored("k·a", format!("({:.2}, {:.2})", ka[0], ka[1]), Color::Yellow),
            Line::default(),
            kv("‖a‖₂ (length)", format!("√({}² + {}²) = {:.3}", a[0], a[1], norm_l2(&a))),
            kv("‖a‖₁ (taxicab)", format!("|{}| + |{}| = {}", a[0], a[1], norm_l1(&a))),
            kv("‖b‖₂", format!("{:.3}", norm_l2(&b))),
            Line::default(),
            note("a·b = ax·bx + ay·by"),
            kv("a·b", format!("{}×{} + {}×{} = {d}", a[0], b[0], a[1], b[1])),
            kv("cos θ", format!("{cos:.3}  (a·b / ‖a‖‖b‖)")),
            kv("angle θ", format!("{angle:.1}°")),
            kv_colored("relationship", relation.0, relation.1),
        ];
        widgets::side_panel(f, side, &self.params, info, &self.missions());
    }

    fn missions(&self) -> Vec<Mission> {
        vec![
            Mission { id: "orthogonal", text: "Make a and b orthogonal (dot product 0)", done: self.done[0] },
            Mission { id: "opposite", text: "Make cosine similarity exactly −1", done: self.done[1] },
            Mission { id: "length5", text: "Give a length 5 without lying on an axis", done: self.done[2] },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::super::testkit::*;
    use super::*;
    use ratatui::crossterm::event::KeyCode;

    #[test]
    fn missions() {
        let mut lab = VectorLab::new();
        // a = (3, 1); set b = (1, -3): dot = 0
        nudge(&mut lab, 3, KeyCode::Left, 10);
        assert!(done(&lab, "orthogonal"));
        assert!(render(&mut lab, 110, 34).contains("ORTHOGONAL"));
        // b = (-3, -1) is exactly opposite a
        lab.params.set("bx", -3.0);
        lab.params.set("by", -1.0);
        lab.on_key(key(KeyCode::Up));
        assert!(done(&lab, "opposite"));
        // a = (3, 4) has length 5
        lab.params.set("ay", 4.0);
        lab.on_key(key(KeyCode::Up));
        assert!(done(&lab, "length5"));
    }
}
