//! The course structure. Lesson text and problems live in `content/*.md`
//! and are embedded into the binary at compile time with `include_str!`.

pub mod glossary;
pub mod parser;
pub mod search;
pub mod template;

use crate::engine::answer::Answer;

#[derive(Debug, Clone)]
pub struct Part {
    /// Prompt for this step (empty for single-step problems).
    pub prompt: String,
    pub answer: Answer,
    /// Optional independent expression that must evaluate to the same number.
    pub verify: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Problem {
    /// Stable identifier, unique within the lesson and used as the progress
    /// key: the `I:` field if given, otherwise a hash of the question text
    /// and step prompts. Reordering problems does not change it.
    pub id: String,
    pub question: String,
    /// Multiple-choice options (empty for other kinds).
    pub options: Vec<String>,
    pub parts: Vec<Part>,
    pub hints: Vec<String>,
    /// Worked solution in the same lightweight markdown as lessons.
    pub solution: String,
    /// For a generated problem (one with `G:` lines), the template it came
    /// from; the fields above then hold one fixed variant of it.
    pub template: Option<std::sync::Arc<template::Template>>,
}

impl Problem {
    /// A variant of the problem with fresh numbers for this seed; a problem
    /// without `G:` lines is always the same. Keeps the problem's id.
    pub fn variant(&self, seed: u64) -> Problem {
        match &self.template {
            Some(t) => t.instantiate(seed).map(|p| Problem { id: self.id.clone(), ..p }).unwrap_or_else(|_| self.clone()),
            None => self.clone(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Lesson {
    /// Stable identifier such as `m2.c3.l1`, used as the progress key.
    pub id: String,
    /// Human numbering such as `2.3.1`.
    pub number: String,
    pub title: String,
    pub body: String,
    pub problems: Vec<Problem>,
}

#[derive(Debug, Clone)]
pub struct Chapter {
    pub title: String,
    /// Ids of the labs that go with this chapter.
    pub labs: Vec<String>,
    pub lessons: Vec<Lesson>,
}

#[derive(Debug, Clone)]
pub struct Module {
    pub number: usize,
    pub title: &'static str,
    pub blurb: &'static str,
    pub chapters: Vec<Chapter>,
}

#[derive(Debug, Clone)]
pub struct Course {
    pub modules: Vec<Module>,
}

struct ModuleSource {
    title: &'static str,
    blurb: &'static str,
    chapters: &'static [&'static str],
}

const SOURCES: &[ModuleSource] = &[
    ModuleSource {
        title: "Foundation GCSE Maths Bridge",
        blurb: "Number, algebra, straight-line graphs, probability and averages — the bedrock everything else stands on.",
        chapters: &[
            include_str!("../../content/m1_c1_number.md"),
            include_str!("../../content/m1_c2_algebra.md"),
            include_str!("../../content/m1_c3_coordinates.md"),
            include_str!("../../content/m1_c4_probability_averages.md"),
        ],
    },
    ModuleSource {
        title: "Higher GCSE & A-Level Core Maths for ML",
        blurb: "Functions, exponentials and logs, trigonometry and distance, calculus, and the statistics ML is built from.",
        chapters: &[
            include_str!("../../content/m2_c1_functions.md"),
            include_str!("../../content/m2_c2_trig_distance.md"),
            include_str!("../../content/m2_c3_calculus.md"),
            include_str!("../../content/m2_c4_probability_statistics.md"),
            include_str!("../../content/m2_c5_distributions_information.md"),
            include_str!("../../content/m2_c6_multivariable_calculus.md"),
        ],
    },
    ModuleSource {
        title: "Linear Algebra from Scratch",
        blurb: "Vectors, dot products, matrices, transformations and eigenvectors — the language data is written in.",
        chapters: &[
            include_str!("../../content/m3_c1_vectors.md"),
            include_str!("../../content/m3_c2_dot_norms.md"),
            include_str!("../../content/m3_c3_matrices.md"),
            include_str!("../../content/m3_c4_transformations_eigen.md"),
            include_str!("../../content/m3_c5_decompositions.md"),
        ],
    },
    ModuleSource {
        title: "Classical Machine Learning",
        blurb: "What learning from data means, then linear and logistic regression, trees, k-NN and k-means from first principles.",
        chapters: &[
            include_str!("../../content/m4_c1_what_is_ml.md"),
            include_str!("../../content/m4_c2_linear_regression.md"),
            include_str!("../../content/m4_c3_logistic_regression.md"),
            include_str!("../../content/m4_c4_trees_knn_kmeans.md"),
            include_str!("../../content/m4_c5_evaluation.md"),
            include_str!("../../content/m4_c6_more_models.md"),
        ],
    },
    ModuleSource {
        title: "Deep Learning & Neural Networks",
        blurb: "Perceptrons to multi-layer networks: activations, forward and backward propagation, optimisers and regularisation.",
        chapters: &[
            include_str!("../../content/m5_c1_perceptron_mlp.md"),
            include_str!("../../content/m5_c2_activations.md"),
            include_str!("../../content/m5_c3_forward_backprop.md"),
            include_str!("../../content/m5_c4_optimizers_regularization.md"),
            include_str!("../../content/m5_c5_modern_deep_learning.md"),
        ],
    },
    ModuleSource {
        title: "Capstone Model Builder",
        blurb: "Build, train and evaluate three models written from scratch in Rust: a regressor, a classifier and a neural network.",
        chapters: &[include_str!("../../content/m6_c1_capstone.md"), include_str!("../../content/m6_c2_lab_bench.md")],
    },
];

impl Course {
    /// Parse all embedded content. Errors name the file position that failed.
    pub fn load() -> Result<Course, String> {
        let mut modules = Vec::new();
        for (mi, src) in SOURCES.iter().enumerate() {
            let mut chapters = Vec::new();
            for (ci, text) in src.chapters.iter().enumerate() {
                let chapter = parser::parse_chapter(text, mi + 1, ci + 1)
                    .map_err(|e| format!("module {} chapter {}: {e}", mi + 1, ci + 1))?;
                chapters.push(chapter);
            }
            modules.push(Module { number: mi + 1, title: src.title, blurb: src.blurb, chapters });
        }
        Ok(Course { modules })
    }

    pub fn lessons(&self) -> impl Iterator<Item = &Lesson> {
        self.modules.iter().flat_map(|m| m.chapters.iter().flat_map(|c| c.lessons.iter()))
    }

    pub fn lesson(&self, id: &str) -> Option<&Lesson> {
        self.lessons().find(|l| l.id == id)
    }

    /// The labs attached to the chapter containing a lesson.
    pub fn labs_for(&self, lesson_id: &str) -> &[String] {
        self.modules
            .iter()
            .flat_map(|m| m.chapters.iter())
            .find(|c| c.lessons.iter().any(|l| l.id == lesson_id))
            .map(|c| c.labs.as_slice())
            .unwrap_or(&[])
    }

    /// The lesson after (`step = 1`) or before (`step = -1`) the given one.
    pub fn neighbour(&self, id: &str, step: i32) -> Option<&Lesson> {
        let all: Vec<&Lesson> = self.lessons().collect();
        let pos = all.iter().position(|l| l.id == id)? as i32 + step;
        if pos < 0 { None } else { all.get(pos as usize).copied() }
    }

    pub fn total_lessons(&self) -> usize {
        self.lessons().count()
    }

    pub fn total_problems(&self) -> usize {
        self.lessons().map(|l| l.problems.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::answer::Verdict;
    use crate::engine::expr;

    fn course() -> Course {
        Course::load().expect("embedded course content must parse")
    }

    #[test]
    fn has_six_modules_with_the_required_chapters() {
        let c = course();
        assert_eq!(c.modules.len(), 6);
        for m in &c.modules[..5] {
            // the four core chapters, plus any added later at the end
            assert!(m.chapters.len() >= 4, "module {} should have at least 4 chapters", m.number);
        }
        assert!(c.total_lessons() >= 46, "only {} lessons", c.total_lessons());
    }

    #[test]
    fn every_lesson_is_substantial() {
        for l in course().lessons() {
            let words = l.body.split_whitespace().count();
            assert!(words >= 350, "lesson {} '{}' is too thin ({words} words)", l.id, l.title);
            assert!(l.body.contains("```"), "lesson {} has no diagram/worked layout block", l.id);
            assert!(
                l.body.to_lowercase().contains("worked example") || l.body.to_lowercase().contains("example"),
                "lesson {} has no worked example",
                l.id
            );
            let stubby = ["TODO", "TBD", "Stub lesson", "lorem ipsum", "coming soon"];
            assert!(!stubby.iter().any(|s| l.body.contains(s) || l.title.contains(s)), "lesson {} has a stub", l.id);
        }
    }

    #[test]
    fn every_lesson_has_at_least_five_problems_with_solutions() {
        for l in course().lessons() {
            assert!(l.problems.len() >= 5, "lesson {} '{}' has {} problems", l.id, l.title, l.problems.len());
            for (i, p) in l.problems.iter().enumerate() {
                assert!(!p.question.trim().is_empty(), "{} problem {i} has no question", l.id);
                assert!(!p.parts.is_empty(), "{} problem {i} has no answer", l.id);
                assert!(p.solution.trim().len() >= 20, "{} problem {} needs a worked solution", l.id, i + 1);
            }
        }
    }

    /// Seeds tried for every generated problem.
    const VARIANTS: u64 = 200;

    /// Every problem as a learner could meet it: fixed problems once, and
    /// generated ones for many seeds, labelled for failure messages.
    fn instances(course: &Course) -> Vec<(String, Problem)> {
        let mut out = Vec::new();
        for l in course.lessons() {
            for (i, p) in l.problems.iter().enumerate() {
                let label = |seed: Option<u64>| match seed {
                    Some(s) => format!("{} problem {} (seed {s})", l.id, i + 1),
                    None => format!("{} problem {}", l.id, i + 1),
                };
                out.push((label(None), p.clone()));
                if p.template.is_some() {
                    out.extend((0..VARIANTS).map(|s| (label(Some(s)), p.variant(s))));
                }
            }
        }
        out
    }

    #[test]
    fn every_stored_answer_is_accepted_by_its_own_validator() {
        for (at, p) in instances(&course()) {
            for part in &p.parts {
                let input = part.answer.canonical_input();
                assert_eq!(part.answer.check(&input), Verdict::Correct, "{at}: answer '{input}' rejected");
                // and an obviously wrong answer must be rejected
                let wrong = match &part.answer {
                    Answer::Num { value, tol } => format!("{}", value + 10.0 * tol.max(1.0) + 1.234),
                    Answer::Choice(c) => (if *c == 'A' { "B" } else { "A" }).to_string(),
                    Answer::Text(_) => "definitely-not-the-answer".to_string(),
                    Answer::Alg { expr, .. } => format!("({expr}) + 1.37"),
                    Answer::Ineq { var, op, value } => format!("{var} {} {}", op.symbol(), value + 7.5),
                    Answer::List { values, .. } | Answer::Vector { values, .. } => {
                        values.iter().map(|v| format!("{}", v + 3.21)).collect::<Vec<_>>().join(", ")
                    }
                    Answer::Matrix { rows, .. } => rows
                        .iter()
                        .map(|r| r.iter().map(|v| format!("{}", v + 3.21)).collect::<Vec<_>>().join(", "))
                        .collect::<Vec<_>>()
                        .join("; "),
                    Answer::Set { values, .. } if values.is_empty() => "{3.21}".to_string(),
                    Answer::Interval(i) => {
                        let shift = |v: f64| if v.is_finite() { v + 3.21 } else { v };
                        crate::engine::answer::Interval { lo: shift(i.lo), hi: shift(i.hi), ..*i }.canonical()
                    }
                    Answer::Set { values, .. } => {
                        format!("{{{}}}", values.iter().map(|v| format!("{}", v + 3.21)).collect::<Vec<_>>().join(", "))
                    }
                };
                assert!(!part.answer.check(&wrong).is_correct(), "{at}: wrong answer '{wrong}' accepted");
            }
        }
    }

    #[test]
    fn verify_expressions_recompute_every_numeric_answer() {
        let mut verified = 0;
        for (at, p) in instances(&course()) {
            for part in &p.parts {
                let Some(v) = &part.verify else { continue };
                let computed = expr::eval_str(v).unwrap_or_else(|e| panic!("{at}: verify '{v}': {e}"));
                match &part.answer {
                    Answer::Num { value, tol } => {
                        assert!((computed - value).abs() <= tol.max(1e-9), "{at}: stated answer {value} but '{v}' = {computed}")
                    }
                    other => panic!("{at}: V: only applies to num answers, found {other:?}"),
                }
                verified += 1;
            }
        }
        assert!(verified >= 120, "expected most numeric answers to carry a verify line, found {verified}");
    }

    #[test]
    fn multiple_choice_answers_point_at_real_options() {
        for (at, p) in instances(&course()) {
            for part in &p.parts {
                if let Answer::Choice(c) = part.answer {
                    let idx = (c as u8 - b'A') as usize;
                    assert!(p.options.len() >= 2, "{at} needs options");
                    assert!(idx < p.options.len(), "{at}: option {c} does not exist");
                }
            }
        }
    }

    #[test]
    fn lab_references_exist_and_ids_are_unique() {
        let c = course();
        let known: Vec<&str> = crate::labs::LABS.iter().map(|l| l.id).collect();
        for m in &c.modules {
            for ch in &m.chapters {
                for lab in &ch.labs {
                    assert!(known.contains(&lab.as_str()), "unknown lab '{lab}' in chapter '{}'", ch.title);
                }
            }
        }
        let mut ids: Vec<&str> = c.lessons().map(|l| l.id.as_str()).collect();
        let n = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), n);
        // every lab is reachable from at least one chapter
        for lab in known {
            assert!(
                c.modules.iter().flat_map(|m| &m.chapters).any(|ch| ch.labs.iter().any(|l| l == lab)),
                "lab {lab} is not linked from any chapter"
            );
        }
    }

    #[test]
    fn navigation_between_lessons() {
        let c = course();
        let first = c.lessons().next().unwrap();
        assert!(c.neighbour(&first.id, -1).is_none());
        let second = c.neighbour(&first.id, 1).unwrap();
        assert_eq!(c.neighbour(&second.id, -1).unwrap().id, first.id);
        assert!(c.lesson("nope").is_none());
    }
}
