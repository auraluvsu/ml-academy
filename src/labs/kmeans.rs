//! k-Means Clustering Lab: step through Lloyd's algorithm.

use super::{Lab, Mission, canvas};
use crate::engine::rng::Rng;
use crate::ml::kmeans::KMeans;
use crate::ui::theme;
use crate::ui::widgets::{self, Param, Params, kv, kv_colored, note};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use std::collections::BTreeSet;

pub struct KMeansLab {
    params: Params,
    points: Vec<Vec<f64>>,
    km: KMeans,
    rng: Rng,
    data_seed: u64,
    /// true = the next step is "assign", false = "update".
    assign_next: bool,
    iterations: usize,
    converged: bool,
    running: bool,
    frame: u32,
    elbow: Vec<f64>,
    tried: BTreeSet<usize>,
    done: [bool; 2],
}

impl KMeansLab {
    pub fn new() -> Self {
        let mut lab = KMeansLab {
            params: Params::new(vec![
                Param::int("k", "k  (clusters to find)", 3, 1, 6),
                Param::int("blobs", "true number of blobs", 3, 2, 5),
                Param::float("spread", "blob spread", 0.7, 0.3, 1.6, 0.1, 1),
            ]),
            points: vec![],
            km: KMeans { centroids: vec![], assignment: vec![] },
            rng: Rng::new(99),
            data_seed: 5,
            assign_next: false,
            iterations: 0,
            converged: false,
            running: false,
            frame: 0,
            elbow: vec![],
            tried: BTreeSet::new(),
            done: [false; 2],
        };
        lab.generate();
        lab
    }

    fn generate(&mut self) {
        let mut rng = Rng::new(self.data_seed);
        let blobs = self.params.geti("blobs");
        let spread = self.params.get("spread");
        // spread the blob centres around a circle with some jitter
        let offset = rng.range(0.0, std::f64::consts::TAU);
        self.points.clear();
        for b in 0..blobs {
            let angle = offset + b as f64 * 2.0 * std::f64::consts::PI / blobs as f64;
            let r = 3.2 + rng.range(-0.5, 0.5);
            let (cx, cy) = (r * angle.cos(), r * angle.sin());
            for _ in 0..35 {
                self.points.push(vec![cx + spread * rng.normal(), cy + spread * rng.normal()]);
            }
        }
        // the elbow table: best inertia of a few restarts for each k
        self.elbow = (1..=6)
            .map(|k| {
                (0..4)
                    .map(|_| {
                        let mut km = KMeans::init(&self.points, k, &mut rng);
                        km.fit(&self.points, 100);
                        km.inertia(&self.points)
                    })
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        self.tried.clear();
        self.reseed();
    }

    fn reseed(&mut self) {
        self.km = KMeans::init(&self.points, self.params.geti("k"), &mut self.rng);
        self.assign_next = false;
        self.iterations = 0;
        self.converged = false;
        self.running = false;
    }

    fn step(&mut self) {
        if self.converged {
            self.running = false;
            return;
        }
        if self.assign_next {
            let changed = self.km.assign(&self.points);
            self.iterations += 1;
            if changed == 0 {
                self.converged = true;
                self.running = false;
                let k = self.params.geti("k");
                self.tried.insert(k);
                self.done[0] |= k == self.params.geti("blobs");
                self.done[1] |= self.tried.len() >= 3;
            }
        } else {
            self.km.update(&self.points);
        }
        self.assign_next = !self.assign_next;
    }
}

impl Lab for KMeansLab {
    fn controls(&mut self) -> Option<&mut crate::ui::widgets::Params> {
        Some(&mut self.params)
    }

    fn on_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Char('s') => self.step(),
            KeyCode::Char(' ') => self.running = !self.running && !self.converged,
            KeyCode::Char('r') => self.reseed(),
            KeyCode::Char('n') => {
                self.data_seed = self.data_seed.wrapping_mul(13).wrapping_add(7);
                self.generate();
            }
            _ => match self.params.handle_key(key) {
                Some("k") => self.reseed(),
                Some(_) => self.generate(),
                None => {}
            },
        }
    }

    fn tick(&mut self) -> bool {
        if !self.running {
            return false;
        }
        self.frame += 1;
        if self.frame.is_multiple_of(8) {
            self.step();
            return true;
        }
        false
    }

    fn draw(&mut self, f: &mut Frame, area: Rect) {
        let (main, side) = widgets::lab_split(area);
        let (xr, yr) = ((-7.5, 7.5), (-6.0, 6.0));
        let k = self.km.centroids.len();
        let clusters: Vec<Vec<(f64, f64)>> = (0..k)
            .map(|c| self.points.iter().zip(&self.km.assignment).filter(|(_, a)| **a == c).map(|(p, _)| (p[0], p[1])).collect())
            .collect();
        let centroids = &self.km.centroids;
        let c = canvas(" points marked by nearest centroid (✚) ".into(), xr, yr, |ctx| {
            // a shape per cluster as well as a colour
            for (i, pts) in clusters.iter().enumerate() {
                let marker = theme::class_marker(i, false).to_string();
                for &(x, y) in pts {
                    ctx.print(x, y, Span::styled(marker.clone(), Style::new().fg(theme::class_fg(i))));
                }
            }
            ctx.layer();
            for (i, cen) in centroids.iter().enumerate() {
                ctx.print(
                    cen[0],
                    cen[1],
                    Span::styled("✚", Style::new().fg(theme::class_fg(i % 6)).bg(Color::Black).add_modifier(Modifier::BOLD)),
                );
            }
        });
        f.render_widget(c, main);

        let status = if self.converged {
            ("converged — nothing changes any more", Color::Green)
        } else if self.assign_next {
            ("next: ASSIGN points to nearest centroid", Color::Yellow)
        } else {
            ("next: UPDATE centroids to cluster means", Color::Yellow)
        };
        let mut info: Vec<Line> = vec![
            kv("iterations", format!("{}", self.iterations)),
            kv("inertia", format!("{:.1}", self.km.inertia(&self.points))),
            kv_colored("status", status.0, status.1),
            Line::default(),
            note("Elbow table (best inertia per k):"),
        ];
        let max = self.elbow.first().copied().unwrap_or(1.0).max(1e-9);
        for (i, v) in self.elbow.iter().enumerate() {
            let bar = "█".repeat(((v / max) * 16.0).round() as usize);
            let marker = if i + 1 == self.params.geti("k") { "▸" } else { " " };
            info.push(Line::from(format!("{marker}k={} {:>7.1} {bar}", i + 1, v)));
        }
        info.push(note("Look for the bend: extra clusters stop helping much."));
        widgets::side_panel(f, side, &self.params, info, &self.missions());
    }

    fn missions(&self) -> Vec<Mission> {
        vec![
            Mission { id: "converge", text: "Run to convergence with k = the true number of blobs", done: self.done[0] },
            Mission { id: "elbow", text: "Converge with three different values of k", done: self.done[1] },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::super::testkit::*;
    use super::*;

    fn run_to_convergence(lab: &mut KMeansLab) {
        for _ in 0..500 {
            lab.on_key(ch('s'));
        }
        assert!(lab.converged);
    }

    #[test]
    fn stepping_alternates_and_inertia_never_rises() {
        let mut lab = KMeansLab::new();
        let mut last = lab.km.inertia(&lab.points);
        for _ in 0..60 {
            lab.on_key(ch('s'));
            let now = lab.km.inertia(&lab.points);
            assert!(now <= last + 1e-9);
            last = now;
        }
    }

    #[test]
    fn missions() {
        let mut lab = KMeansLab::new();
        run_to_convergence(&mut lab);
        assert!(done(&lab, "converge"));
        assert!(!done(&lab, "elbow"));
        for _ in 0..2 {
            lab.on_key(key(KeyCode::Right));
            assert!(!lab.converged, "changing k re-seeds");
            run_to_convergence(&mut lab);
        }
        assert!(done(&lab, "elbow"));
        let screen = render(&mut lab, 110, 34);
        assert!(screen.contains("converged") && screen.contains("k=6"));
        // elbow table decreases with k
        assert!(lab.elbow.windows(2).all(|w| w[1] <= w[0] + 1e-6), "{:?}", lab.elbow);
    }

    #[test]
    fn auto_run_stops_at_convergence() {
        let mut lab = KMeansLab::new();
        lab.on_key(ch(' '));
        for _ in 0..5000 {
            lab.tick();
        }
        assert!(lab.converged && !lab.running);
    }
}
