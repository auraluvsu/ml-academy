//! k-Nearest Neighbours Lab.

use super::{Lab, Mission};
use crate::engine::rng::Rng;
use crate::ml::data::{self, Labeled};
use crate::ml::knn;
use crate::ui::theme;
use crate::ui::widgets::{self, Param, Params, Point, kv, kv_colored, note};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::Rect;
use ratatui::style::Color;
use ratatui::text::Line;
use ratatui::widgets::Block;

const XR: (f64, f64) = (-5.5, 5.5);
const YR: (f64, f64) = (-4.5, 5.5);

pub struct KnnLab {
    params: Params,
    train: Labeled,
    val: Labeled,
    seed: u64,
    /// Cached class per half-cell for the current (width, height, k).
    cache: Option<(u16, u16, usize, Vec<u8>)>,
    done: [bool; 3],
}

impl KnnLab {
    pub fn new() -> Self {
        let mut lab = KnnLab {
            params: Params::new(vec![
                Param::int("k", "k  (neighbours that vote)", 5, 1, 25),
                Param::float("qx", "query point x", 0.5, -5.0, 5.0, 0.25, 2),
                Param::float("qy", "query point y", 0.5, -4.0, 5.0, 0.25, 2),
            ]),
            train: Labeled::default(),
            val: Labeled::default(),
            seed: 7,
            cache: None,
            done: [false; 3],
        };
        lab.generate();
        lab
    }

    fn generate(&mut self) {
        let mut rng = Rng::new(self.seed);
        let d = data::blobs(&[(-2.0, -1.0), (2.2, -1.0), (0.0, 2.4)], 45, 1.25, &mut rng);
        (self.train, self.val) = d.split(0.3, &mut rng);
        self.cache = None;
    }

    fn val_acc(&self, k: usize) -> f64 {
        knn::accuracy(&self.train.x, &self.train.y, 3, &self.val.x, &self.val.y, k)
    }

    fn check(&mut self) {
        let k = self.params.geti("k");
        self.done[0] |= k == 1;
        self.done[1] |= k >= 15;
        self.done[2] |= k > 1 && self.val_acc(k) > self.val_acc(1);
    }
}

impl Lab for KnnLab {
    fn controls(&mut self) -> Option<&mut crate::ui::widgets::Params> {
        Some(&mut self.params)
    }

    fn on_key(&mut self, key: KeyEvent) {
        if key.code == KeyCode::Char('n') {
            self.seed = self.seed.wrapping_mul(31).wrapping_add(17);
            self.generate();
        } else {
            self.params.handle_key(key);
        }
        self.check();
    }

    fn draw(&mut self, f: &mut Frame, area: Rect) {
        let (main, side) = widgets::lab_split(area);
        let k = self.params.geti("k");
        let q = [self.params.get("qx"), self.params.get("qy")];
        let block = Block::bordered()
            .title(format!(" decision regions for k = {k}   ● train  ○ validation  ✚ query "))
            .border_style(theme::dim());
        let inner = block.inner(main);
        f.render_widget(block, main);

        // The votes are cached on a grid: two per cell (one per half block)
        // in a terminal, and as fine as the window app samples the field.
        let (sx, sy) = if crate::ui::vector::enabled() {
            (crate::ui::vector::FIELD_SAMPLES.0 as u16, crate::ui::vector::FIELD_SAMPLES.1 as u16)
        } else {
            (1, 2)
        };
        let (w, h) = (inner.width * sx, inner.height * sy);
        let stale = !matches!(&self.cache, Some((cw, ch, ck, _)) if *cw == w && *ch == h && *ck == k);
        if stale {
            let mut cells = Vec::with_capacity(w as usize * h as usize);
            for row in 0..h as usize {
                for col in 0..w as usize {
                    let x = XR.0 + (col as f64 + 0.5) / w.max(1) as f64 * (XR.1 - XR.0);
                    let y = YR.1 - (row as f64 + 0.5) / h.max(1) as f64 * (YR.1 - YR.0);
                    cells.push(knn::classify(&self.train.x, &self.train.y, 3, &[x, y], k).class as u8);
                }
            }
            self.cache = Some((w, h, k, cells));
        }
        let cells = &self.cache.as_ref().unwrap().3;
        let field = |x: f64, y: f64| {
            let col = (((x - XR.0) / (XR.1 - XR.0)) * w as f64) as usize;
            let row = (((YR.1 - y) / (YR.1 - YR.0)) * h as f64) as usize;
            let idx = row.min((h as usize).saturating_sub(1)) * w as usize + col.min((w as usize).saturating_sub(1));
            theme::class_bg(cells.get(idx).copied().unwrap_or(0) as usize % 6)
        };

        let vote = knn::classify(&self.train.x, &self.train.y, 3, &q, k);
        let mut points: Vec<Point> = Vec::new();
        for (x, y) in self.val.x.iter().zip(&self.val.y) {
            points.push(Point { x: x[0], y: x[1], symbol: theme::class_marker(*y, true), color: theme::class_fg(*y) });
        }
        for (i, (x, y)) in self.train.x.iter().zip(&self.train.y).enumerate() {
            let near = vote.neighbours.contains(&i);
            points.push(Point {
                x: x[0],
                y: x[1],
                // neighbours turn white but keep their class's shape
                symbol: theme::class_marker(*y, false),
                color: if near { Color::White } else { theme::class_fg(*y) },
            });
        }
        points.push(Point { x: q[0], y: q[1], symbol: '✚', color: Color::White });
        widgets::region_plot(f.buffer_mut(), inner, XR, YR, &field, &points);
        // click anywhere on the plot to move the query point there
        crate::ui::hits::add(inner, crate::ui::hits::Click::Plot { rect: inner, xr: XR, yr: YR });

        let mut info: Vec<Line> = vec![
            note(format!("Query ({}, {}): its {k} nearest vote", q[0], q[1])),
            kv_colored(&format!("{} votes", theme::class_name(0)), format!("{}", vote.votes[0]), theme::class_fg(0)),
            kv_colored(&format!("{} votes", theme::class_name(1)), format!("{}", vote.votes[1]), theme::class_fg(1)),
            kv_colored(&format!("{} votes", theme::class_name(2)), format!("{}", vote.votes[2]), theme::class_fg(2)),
            kv_colored("prediction", theme::class_name(vote.class), theme::class_fg(vote.class)),
            Line::default(),
            kv(
                "train accuracy",
                format!("{:.0}%", 100.0 * knn::accuracy(&self.train.x, &self.train.y, 3, &self.train.x, &self.train.y, k)),
            ),
            kv("validation acc.", format!("{:.0}%", 100.0 * self.val_acc(k))),
            Line::default(),
            note("validation accuracy by k:"),
        ];
        let row: String = [1, 3, 5, 9, 15, 25].iter().map(|k| format!("k={k}: {:.0}%  ", 100.0 * self.val_acc(*k))).collect();
        info.push(Line::from(row));
        widgets::side_panel(f, side, &self.params, info, &self.missions());
    }

    fn on_plot_click(&mut self, x: f64, y: f64) -> bool {
        let moved = self.params.set_snapped("qx", x) | self.params.set_snapped("qy", y);
        self.check();
        moved
    }

    fn missions(&self) -> Vec<Mission> {
        vec![
            Mission { id: "k1", text: "Set k = 1: jagged islands, 100% train accuracy", done: self.done[0] },
            Mission { id: "smooth", text: "Set k ≥ 15 and watch the regions smooth out", done: self.done[1] },
            Mission { id: "better", text: "Find a k that beats k = 1 on validation data", done: self.done[2] },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::super::testkit::*;
    use super::*;

    #[test]
    fn missions_and_cache() {
        let mut lab = KnnLab::new();
        let _ = render(&mut lab, 100, 30);
        assert!(lab.cache.is_some());
        for _ in 0..4 {
            lab.on_key(key(KeyCode::Left));
        }
        assert!(done(&lab, "k1"));
        for _ in 0..14 {
            lab.on_key(key(KeyCode::Right));
        }
        assert!(done(&lab, "smooth"));
        assert!(done(&lab, "better"), "some k between 2 and 15 should beat k = 1 on noisy blobs");
        let screen = render(&mut lab, 100, 30);
        assert!(screen.contains('✚') && screen.contains("prediction"));
        lab.on_key(ch('n'));
        assert!(lab.cache.is_none());
    }
}
