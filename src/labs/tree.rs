//! Decision Tree Lab: axis-aligned cuts, depth and overfitting.

use super::{Lab, Mission};
use crate::engine::rng::Rng;
use crate::ml::data::{self, Labeled};
use crate::ml::tree::{self, Node};
use crate::ui::theme;
use crate::ui::widgets::{self, Param, Params, Point, kv, note};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::Rect;
use ratatui::text::Line;
use ratatui::widgets::Block;

const DATASETS: &[&str] = &["Two overlapping blobs", "Three blobs", "XOR clouds", "Moons"];

pub struct TreeLab {
    params: Params,
    train: Labeled,
    val: Labeled,
    tree: Node,
    seed: u64,
    done: [bool; 2],
}

impl TreeLab {
    pub fn new() -> Self {
        let mut lab = TreeLab {
            params: Params::new(vec![
                Param::choice("data", "dataset", 0, DATASETS),
                Param::int("depth", "max depth", 1, 0, 10),
                Param::int("leaf", "min points per leaf", 1, 1, 20),
            ]),
            train: Labeled::default(),
            val: Labeled::default(),
            tree: Node::Leaf { class: 0, counts: vec![] },
            seed: 3,
            done: [false; 2],
        };
        lab.generate();
        lab
    }

    fn generate(&mut self) {
        let mut rng = Rng::new(self.seed);
        let d = match self.params.geti("data") {
            0 => data::two_blobs(90, 2.2, 1.0, &mut rng),
            1 => data::blobs(&[(-1.8, -1.0), (1.8, -1.0), (0.0, 1.8)], 60, 0.9, &mut rng),
            2 => {
                let mut d = data::xor_cloud(200, 0.22, &mut rng);
                d.x.iter_mut().for_each(|p| p.iter_mut().for_each(|v| *v = (*v - 0.5) * 4.0));
                d
            }
            _ => {
                let mut d = data::moons(200, 0.13, &mut rng);
                d.x.iter_mut().for_each(|p| p.iter_mut().for_each(|v| *v *= 2.2));
                d
            }
        };
        (self.train, self.val) = d.split(0.3, &mut rng);
        self.rebuild();
    }

    fn rebuild(&mut self) {
        self.tree =
            tree::build(&self.train.x, &self.train.y, self.train.classes, self.params.geti("depth"), self.params.geti("leaf"));
        let (tr, va) = self.accuracies();
        self.done[0] |= tr == 1.0 && va < 1.0;
        self.done[1] |= self.params.geti("data") == 2 && va >= 0.95;
    }

    fn accuracies(&self) -> (f64, f64) {
        (self.tree.accuracy(&self.train.x, &self.train.y), self.tree.accuracy(&self.val.x, &self.val.y))
    }
}

impl Lab for TreeLab {
    fn controls(&mut self) -> Option<&mut crate::ui::widgets::Params> {
        Some(&mut self.params)
    }

    fn on_key(&mut self, key: KeyEvent) {
        if key.code == KeyCode::Char('n') {
            self.seed = self.seed.wrapping_mul(29).wrapping_add(11);
            self.generate();
            return;
        }
        match self.params.handle_key(key) {
            Some("data") => self.generate(),
            Some(_) => self.rebuild(),
            None => {}
        }
    }

    fn draw(&mut self, f: &mut Frame, area: Rect) {
        let (main, side) = widgets::lab_split(area);
        let block = Block::bordered()
            .title(format!(" {} — tree regions   ● train  ○ validation ", DATASETS[self.params.geti("data")]))
            .border_style(theme::dim());
        let inner = block.inner(main);
        f.render_widget(block, main);
        let all = self.train.x.iter().chain(&self.val.x).map(|p| (p[0], p[1]));
        let (xr, yr) = widgets::bounds_of(all, 0.08);
        let tree = &self.tree;
        let mut points: Vec<Point> = Vec::new();
        for (x, y) in self.val.x.iter().zip(&self.val.y) {
            points.push(Point { x: x[0], y: x[1], symbol: theme::class_marker(*y, true), color: theme::class_fg(*y) });
        }
        for (x, y) in self.train.x.iter().zip(&self.train.y) {
            points.push(Point { x: x[0], y: x[1], symbol: theme::class_marker(*y, false), color: theme::class_fg(*y) });
        }
        widgets::region_plot(f.buffer_mut(), inner, xr, yr, &|x, y| theme::class_bg(tree.predict(&[x, y])), &points);

        let (tr, va) = self.accuracies();
        let mut info: Vec<Line> = vec![
            kv("actual depth", format!("{}", self.tree.depth())),
            kv("leaves (boxes)", format!("{}", self.tree.leaves())),
            kv("train accuracy", format!("{:.1}%", 100.0 * tr)),
            kv("validation acc.", format!("{:.1}%", 100.0 * va)),
            kv(
                "diagnosis",
                if tr - va > 0.08 {
                    "overfitting: memorising noise"
                } else if tr < 0.8 {
                    "underfitting: too simple"
                } else {
                    "generalising well"
                },
            ),
            Line::default(),
            note("The tree (top levels):"),
        ];
        let lines = self.tree.describe(&["x", "y"]);
        let shown = 9;
        info.extend(lines.iter().take(shown).map(|l| Line::from(l.clone())));
        if lines.len() > shown {
            info.push(Line::from(format!("… {} more lines", lines.len() - shown)));
        }
        widgets::side_panel(f, side, &self.params, info, &self.missions());
    }

    fn missions(&self) -> Vec<Mission> {
        vec![
            Mission {
                id: "overfit",
                text: "Grow a tree with 100% train accuracy but lower validation accuracy",
                done: self.done[0],
            },
            Mission { id: "xor", text: "XOR clouds: reach ≥ 95% validation accuracy", done: self.done[1] },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::super::testkit::*;
    use super::*;

    #[test]
    fn deeper_trees_overfit_the_blobs() {
        let mut lab = TreeLab::new();
        assert_eq!(lab.tree.depth(), 1);
        let (stump_train, _) = lab.accuracies();
        nudge(&mut lab, 1, KeyCode::Right, 9);
        let (deep_train, deep_val) = lab.accuracies();
        assert!(deep_train > stump_train);
        assert_eq!(deep_train, 1.0);
        assert!(deep_val < 1.0);
        assert!(done(&lab, "overfit"));
        assert!(render(&mut lab, 110, 34).contains("overfitting"));
    }

    #[test]
    fn xor_mission() {
        let mut lab = TreeLab::new();
        lab.on_key(key(KeyCode::Right));
        lab.on_key(key(KeyCode::Right));
        assert_eq!(lab.params.geti("data"), 2);
        assert!(!done(&lab, "xor"), "a depth-1 stump cannot do XOR");
        nudge(&mut lab, 1, KeyCode::Right, 5);
        assert!(done(&lab, "xor"), "validation accuracy {:?}", lab.accuracies());
    }
}
