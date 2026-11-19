//! Parser for the chapter files in `content/`.
//!
//! ```text
//! %% CHAPTER: Title of the chapter
//! %% LABS: graph, tangent            (optional)
//! %% LESSON: Title of a lesson
//! ...lesson text in lightweight markdown...
//! %% PROBLEMS
//! Q: Question text (may continue on following lines)
//! I: stable-id            (optional; defaults to a hash of the question)
//! O: an option            (multiple-choice only, one line each)
//! P: prompt for a step    (optional; starts a new step)
//! A: num 5/8 ~0.01        (answer for the current step)
//! V: 3/8 + 1/4            (optional independent check of a num answer)
//! N: 3(x+2)               (optional: equivalent forms NOT accepted, `|`-separated)
//! G: a = int(2, 9); …      (optional: makes a generated problem, see `template`)
//! H: a hint               (optional, repeatable; revealed one at a time)
//! S: worked solution      (repeatable; each S: is a new line)
//! ```

use super::template::{Generators, Template};
use super::{Chapter, Lesson, Part, Problem};
use crate::engine::answer::Answer;

#[derive(Default)]
struct ProblemBuilder {
    id: Option<String>,
    question: String,
    options: Vec<String>,
    parts: Vec<PartBuilder>,
    hints: Vec<String>,
    solution: Vec<String>,
}

#[derive(Default)]
struct PartBuilder {
    prompt: String,
    answer: Option<Answer>,
    verify: Option<String>,
}

#[derive(Clone, Copy, PartialEq)]
enum Field {
    Question,
    Option,
    Prompt,
    Hint,
    Solution,
    Other,
}

impl ProblemBuilder {
    fn build(self) -> Result<Problem, String> {
        let mut parts = Vec::new();
        for p in self.parts {
            let answer = p.answer.ok_or_else(|| format!("a step of '{}' has no A: line", self.question))?;
            parts.push(Part { prompt: p.prompt, answer, verify: p.verify });
        }
        if parts.is_empty() {
            return Err(format!("problem '{}' has no A: line", self.question));
        }
        let id = match self.id {
            Some(id) => id,
            None => {
                let prompts = parts.iter().map(|p| p.prompt.as_str());
                content_hash(std::iter::once(self.question.as_str()).chain(prompts))
            }
        };
        Ok(Problem {
            id,
            question: self.question,
            options: self.options,
            parts,
            hints: self.hints,
            solution: self.solution.join("\n"),
            template: None,
        })
    }
}

/// A short, stable hash (64-bit FNV-1a, as 12 hex digits) of some text, with
/// whitespace runs collapsed so re-wrapping a question keeps its id.
fn content_hash<'a>(texts: impl Iterator<Item = &'a str>) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for text in texts {
        for word in text.split_whitespace().chain(std::iter::once("\u{1f}")) {
            for byte in word.bytes().chain(std::iter::once(b' ')) {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    format!("{:012x}", hash >> 16)
}

fn field_of(line: &str) -> Option<(char, &str)> {
    let mut chars = line.chars();
    let tag = chars.next()?;
    if !"QIOPAVNHSG".contains(tag) || chars.next() != Some(':') {
        return None;
    }
    let rest = &line[2..];
    if rest.is_empty() || rest.starts_with(' ') { Some((tag, rest.trim())) } else { None }
}

/// Parse a lesson's problems. Each `Q:` starts a problem; one with `G:` lines
/// is a template, whose fields are filled in for a fixed seed here and for a
/// fresh one each practice session.
fn parse_problems(lines: &[&str]) -> Result<Vec<Problem>, String> {
    let mut chunks: Vec<Vec<&str>> = vec![Vec::new()];
    for line in lines {
        if matches!(field_of(line.trim_end()), Some(('Q', _))) {
            chunks.push(Vec::new());
        }
        chunks.last_mut().expect("never empty").push(line);
    }
    let mut problems = Vec::new();
    for chunk in chunks.iter().filter(|c| !c.is_empty()) {
        let is_template = chunk.iter().any(|l| matches!(field_of(l.trim_end()), Some(('G', _))));
        if is_template {
            problems.push(parse_template(chunk)?);
        } else {
            problems.extend(parse_fixed(chunk)?);
        }
    }
    let mut seen = std::collections::HashSet::new();
    for p in &problems {
        if !seen.insert(p.id.as_str()) {
            return Err(format!("two problems share the id '{}' ('{}'); give one an I: line", p.id, p.question));
        }
    }
    Ok(problems)
}

/// The variant every generated problem shows outside practice (in search,
/// the self-test and the content checks).
pub const DEFAULT_SEED: u64 = 0;

fn parse_template(chunk: &[&str]) -> Result<Problem, String> {
    let generators: Vec<&str> = chunk
        .iter()
        .filter_map(|l| match field_of(l.trim_end()) {
            Some(('G', g)) => Some(g),
            _ => None,
        })
        .collect();
    let lines: Vec<String> =
        chunk.iter().filter(|l| !matches!(field_of(l.trim_end()), Some(('G', _)))).map(|l| l.to_string()).collect();
    let question = lines.iter().find_map(|l| field_of(l).map(|(_, q)| q.to_string())).unwrap_or_default();
    let generators = Generators::parse(&generators.join(";")).map_err(|e| format!("in '{question}': {e}"))?;
    // the id comes from the template's own text, so it is the same for every variant
    let explicit = lines.iter().find_map(|l| match field_of(l) {
        Some(('I', id)) => Some(id.to_string()),
        _ => None,
    });
    let texts = lines.iter().filter_map(|l| match field_of(l) {
        Some(('Q' | 'P', text)) => Some(text),
        _ => None,
    });
    let id = explicit.unwrap_or_else(|| content_hash(texts));
    let template = Template { generators, lines };
    let problem = template.instantiate(DEFAULT_SEED).map_err(|e| format!("in '{question}': {e}"))?;
    Ok(Problem { id, template: Some(std::sync::Arc::new(template)), ..problem })
}

impl Template {
    /// The problem with this seed's values filled in.
    pub fn instantiate(&self, seed: u64) -> Result<Problem, String> {
        let vars = self.generators.sample(seed)?;
        let lines: Vec<String> = self.lines.iter().map(|l| super::template::substitute(l, &vars)).collect::<Result<_, _>>()?;
        let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
        let mut problems = parse_fixed(&refs)?;
        match problems.len() {
            1 => Ok(problems.remove(0)),
            n => Err(format!("a template should hold one problem, not {n}")),
        }
    }
}

/// Parse problems without `G:` lines.
fn parse_fixed(lines: &[&str]) -> Result<Vec<Problem>, String> {
    let mut problems = Vec::new();
    let mut current: Option<ProblemBuilder> = None;
    let mut last = Field::Other;
    for raw in lines {
        let line = raw.trim_end();
        if line.trim().is_empty() {
            if last == Field::Solution {
                // keep paragraph breaks inside solutions
                if let Some(p) = current.as_mut() {
                    p.solution.push(String::new());
                }
            }
            continue;
        }
        match field_of(line) {
            Some(('Q', text)) => {
                if let Some(p) = current.take() {
                    problems.push(p.build()?);
                }
                current = Some(ProblemBuilder { question: text.to_string(), ..Default::default() });
                last = Field::Question;
            }
            Some((tag, text)) => {
                let p = current.as_mut().ok_or_else(|| format!("'{line}' appears before any Q: line"))?;
                match tag {
                    'I' => {
                        let valid = !text.is_empty() && text.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
                        if !valid {
                            return Err(format!("I: '{text}' in '{}' must be letters, digits, '-' or '_'", p.question));
                        }
                        p.id = Some(text.to_string());
                        last = Field::Other;
                    }
                    'O' => {
                        p.options.push(text.to_string());
                        last = Field::Option;
                    }
                    'P' => {
                        p.parts.push(PartBuilder { prompt: text.to_string(), ..Default::default() });
                        last = Field::Prompt;
                    }
                    'A' => {
                        let answer = Answer::parse_spec(text).map_err(|e| format!("in '{}': {e}", p.question))?;
                        match p.parts.last_mut() {
                            Some(part) if part.answer.is_none() => part.answer = Some(answer),
                            _ => p.parts.push(PartBuilder { answer: Some(answer), ..Default::default() }),
                        }
                        last = Field::Other;
                    }
                    'V' => {
                        let part = p.parts.last_mut().ok_or_else(|| format!("V: before A: in '{}'", p.question))?;
                        part.verify = Some(text.to_string());
                        last = Field::Other;
                    }
                    'N' => {
                        let part = p.parts.last_mut().ok_or_else(|| format!("N: before A: in '{}'", p.question))?;
                        match part.answer.as_mut() {
                            Some(Answer::Alg { forbid, .. }) => forbid.extend(text.split('|').map(|s| s.trim().to_string())),
                            _ => return Err(format!("N: only applies to alg answers ('{}')", p.question)),
                        }
                        last = Field::Other;
                    }
                    'H' => {
                        p.hints.push(text.to_string());
                        last = Field::Hint;
                    }
                    'S' => {
                        p.solution.push(line[2..].strip_prefix(' ').unwrap_or("").to_string());
                        last = Field::Solution;
                    }
                    _ => return Err(format!("'{line}' isn't allowed here")),
                }
            }
            None => {
                // continuation of the previous field
                let p = current.as_mut().ok_or_else(|| format!("stray line '{line}' before any Q:"))?;
                match last {
                    Field::Question => {
                        p.question.push('\n');
                        p.question.push_str(line);
                    }
                    Field::Option => {
                        if let Some(o) = p.options.last_mut() {
                            o.push(' ');
                            o.push_str(line.trim());
                        }
                    }
                    Field::Prompt => {
                        if let Some(part) = p.parts.last_mut() {
                            part.prompt.push(' ');
                            part.prompt.push_str(line.trim());
                        }
                    }
                    Field::Hint => {
                        if let Some(h) = p.hints.last_mut() {
                            h.push(' ');
                            h.push_str(line.trim());
                        }
                    }
                    Field::Solution => p.solution.push(line.to_string()),
                    Field::Other => return Err(format!("unexpected line '{line}' in '{}'", p.question)),
                }
            }
        }
    }
    if let Some(p) = current.take() {
        problems.push(p.build()?);
    }
    // trim trailing blank solution lines
    for p in &mut problems {
        p.solution = p.solution.trim_end().to_string();
    }
    Ok(problems)
}

pub fn parse_chapter(src: &str, module: usize, chapter: usize) -> Result<Chapter, String> {
    let mut title = None;
    let mut labs = Vec::new();
    let mut lessons: Vec<Lesson> = Vec::new();

    // (title, body lines, problem lines, in_problems)
    let mut cur: Option<(String, Vec<&str>, Vec<&str>, bool)> = None;

    let finish = |cur: Option<(String, Vec<&str>, Vec<&str>, bool)>, lessons: &mut Vec<Lesson>| -> Result<(), String> {
        if let Some((title, body, probs, _)) = cur {
            let n = lessons.len() + 1;
            let problems = parse_problems(&probs).map_err(|e| format!("lesson '{title}': {e}"))?;
            lessons.push(Lesson {
                id: format!("m{module}.c{chapter}.l{n}"),
                number: format!("{module}.{chapter}.{n}"),
                title,
                body: body.join("\n").trim().to_string(),
                problems,
            });
        }
        Ok(())
    };

    for line in src.lines() {
        if let Some(directive) = line.strip_prefix("%% ") {
            let directive = directive.trim();
            if let Some(t) = directive.strip_prefix("CHAPTER:") {
                title = Some(t.trim().to_string());
            } else if let Some(l) = directive.strip_prefix("LABS:") {
                labs = l.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
            } else if let Some(t) = directive.strip_prefix("LESSON:") {
                finish(cur.take(), &mut lessons)?;
                cur = Some((t.trim().to_string(), Vec::new(), Vec::new(), false));
            } else if directive == "PROBLEMS" {
                match cur.as_mut() {
                    Some(c) => c.3 = true,
                    None => return Err("%% PROBLEMS before any %% LESSON".into()),
                }
            } else {
                return Err(format!("unknown directive '%% {directive}'"));
            }
            continue;
        }
        if let Some(c) = cur.as_mut() {
            if c.3 { c.2.push(line) } else { c.1.push(line) }
        } else if !line.trim().is_empty() {
            return Err(format!("text before the first lesson: '{line}'"));
        }
    }
    finish(cur.take(), &mut lessons)?;
    Ok(Chapter { title: title.ok_or("missing %% CHAPTER: line")?, labs, lessons })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::answer::Verdict;

    const SAMPLE: &str = "\
%% CHAPTER: Sample chapter
%% LABS: graph, descent
%% LESSON: First lesson
# Heading
Some text.

```
 diagram
```
%% PROBLEMS
Q: What is 3/8 + 1/4?
continued question line
A: num 5/8
V: 3/8 + 1/4
H: common denominator
H: second hint
S: 1/4 = 2/8
S: so the answer is 5/8

Q: Pick one
O: first
O: second
A: mc B
S: because

Q: Solve 3x + 5 = 20 step by step
P: Subtract 5: what is 3x?
A: num 15
P: Divide by 3: what is x?
A: num 5
S: x = 5

Q: Expand 3(x+2)
A: alg 3x + 6
N: 3(x+2) | (x+2)3
S: multiply out
%% LESSON: Second lesson
Body two.
%% PROBLEMS
Q: q
A: text yes | y
S: s
";

    #[test]
    fn parses_structure() {
        let ch = parse_chapter(SAMPLE, 2, 3).unwrap();
        assert_eq!(ch.title, "Sample chapter");
        assert_eq!(ch.labs, vec!["graph", "descent"]);
        assert_eq!(ch.lessons.len(), 2);
        let l = &ch.lessons[0];
        assert_eq!((l.id.as_str(), l.number.as_str()), ("m2.c3.l1", "2.3.1"));
        assert!(l.body.starts_with("# Heading") && l.body.contains(" diagram"));
        assert_eq!(l.problems.len(), 4);
        assert_eq!(ch.lessons[1].id, "m2.c3.l2");
    }

    #[test]
    fn parses_problem_fields() {
        let ch = parse_chapter(SAMPLE, 1, 1).unwrap();
        let p = &ch.lessons[0].problems;
        assert_eq!(p[0].question, "What is 3/8 + 1/4?\ncontinued question line");
        assert_eq!(p[0].hints.len(), 2);
        assert_eq!(p[0].solution, "1/4 = 2/8\nso the answer is 5/8");
        assert_eq!(p[0].parts[0].verify.as_deref(), Some("3/8 + 1/4"));
        assert_eq!(p[1].options, vec!["first", "second"]);
        assert_eq!(p[2].parts.len(), 2);
        assert_eq!(p[2].parts[1].prompt, "Divide by 3: what is x?");
        assert_eq!(
            p[3].parts[0].answer.check("3(x+2)"),
            Verdict::Incorrect(Some("that is equivalent, but it isn't in the form asked for".into()))
        );
        assert!(p[3].parts[0].answer.check("3x+6").is_correct());
    }

    #[test]
    fn reports_errors() {
        assert!(parse_chapter("%% LESSON: x\nbody\n", 1, 1).is_err()); // no chapter
        assert!(parse_chapter("%% CHAPTER: c\n%% LESSON: x\n%% PROBLEMS\nQ: q\nS: s\n", 1, 1).is_err()); // no answer
        assert!(parse_chapter("%% CHAPTER: c\n%% LESSON: x\n%% PROBLEMS\nA: num 1\n", 1, 1).is_err()); // A before Q
        assert!(parse_chapter("%% CHAPTER: c\n%% LESSON: x\n%% PROBLEMS\nQ: q\nA: num 1+\n", 1, 1).is_err());
        assert!(parse_chapter("%% CHAPTER: c\n%% BOGUS\n", 1, 1).is_err());
        assert!(parse_chapter("%% CHAPTER: c\n%% LESSON: x\n%% PROBLEMS\nQ: q\nI: bad id\nA: num 1\n", 1, 1).is_err());
    }

    const TEMPLATE: &str = "\
%% CHAPTER: c
%% LESSON: x
%% PROBLEMS
Q: Solve {a}x + {b} = {= a*x + b}.
G: a = int(2, 9); x = nz(-5, 5)
G: b = int(1, 9)
A: num {x}
V: ({= a*x + b} - {b}) / {a}
H: Subtract {b} from both sides.
S: x = **{x}**

Q: A fixed one
A: set {2, 3}
S: s
";

    #[test]
    fn generated_problems_get_fresh_numbers() {
        let lesson = parse_chapter(TEMPLATE, 1, 1).unwrap().lessons.remove(0);
        let p = &lesson.problems[0];
        assert!(p.template.is_some() && lesson.problems[1].template.is_none());
        assert!(!p.question.contains('{'), "the default variant is filled in: {}", p.question);
        let mut questions = std::collections::BTreeSet::new();
        for seed in 0..40 {
            let v = p.variant(seed);
            assert_eq!(v.id, p.id, "every variant keeps the id");
            questions.insert(v.question.clone());
            // the stated answer agrees with the V: check and with the question
            let x: f64 = v.solution.trim_start_matches("x = **").trim_end_matches("**").parse().unwrap();
            assert!(v.parts[0].answer.check(&x.to_string()).is_correct());
            let check = crate::engine::expr::eval_str(v.parts[0].verify.as_deref().unwrap()).unwrap();
            assert!((check - x).abs() < 1e-9);
            assert!(v.hints[0].starts_with("Subtract ") && !v.hints[0].contains('{'));
        }
        assert!(questions.len() > 20, "variants differ: {}", questions.len());
        assert_eq!(p.variant(7).question, p.variant(7).question, "a seed always gives the same variant");
        assert_eq!(lesson.problems[1].variant(3).question, "A fixed one");
        assert!(lesson.problems[1].parts[0].answer.check("{3, 2}").is_correct(), "set braces aren't placeholders");

        // the id comes from the template text, not from the numbers
        let renumbered = TEMPLATE.replace("int(1, 9)", "int(1, 5)");
        assert_eq!(parse_chapter(&renumbered, 1, 1).unwrap().lessons[0].problems[0].id, p.id);
    }

    #[test]
    fn broken_templates_are_reported() {
        let bad = TEMPLATE.replace("G: b = int(1, 9)", "G: b = int(9, 1)");
        assert!(parse_chapter(&bad, 1, 1).unwrap_err().contains("smallest first"));
        let bad = TEMPLATE.replace("A: num {x}", "A: num {= z}");
        assert!(parse_chapter(&bad, 1, 1).unwrap_err().contains("unknown variable"));
    }

    #[test]
    fn problem_ids_are_stable_and_unique() {
        let ch = parse_chapter(SAMPLE, 1, 1).unwrap();
        let ids: Vec<&str> = ch.lessons[0].problems.iter().map(|p| p.id.as_str()).collect();
        assert!(ids.iter().all(|id| id.len() == 12 && id.chars().all(|c| c.is_ascii_hexdigit())), "{ids:?}");
        // ids depend on the text, not on the position or on re-wrapping
        let reordered = SAMPLE.replacen("Q: Pick one\nO: first\nO: second\nA: mc B\nS: because\n\n", "", 1).replacen(
            "Q: Expand",
            "Q: Pick   one\nO: first\nO: second\nA: mc B\nS: because\n\nQ: Expand",
            1,
        );
        let again = parse_chapter(&reordered, 1, 1).unwrap();
        let moved: Vec<&str> = again.lessons[0].problems.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(moved, vec![ids[0], ids[2], ids[1], ids[3]]);

        // an explicit I: wins, and duplicates are rejected
        let explicit = "%% CHAPTER: c\n%% LESSON: x\n%% PROBLEMS\nQ: q\nI: first-q\nA: num 1\nQ: q\nA: num 2\n";
        assert_eq!(parse_chapter(explicit, 1, 1).unwrap().lessons[0].problems[0].id, "first-q");
        let duplicate = "%% CHAPTER: c\n%% LESSON: x\n%% PROBLEMS\nQ: q\nA: num 1\nQ: q\nA: num 2\n";
        assert!(parse_chapter(duplicate, 1, 1).unwrap_err().contains("share the id"));
    }
}
