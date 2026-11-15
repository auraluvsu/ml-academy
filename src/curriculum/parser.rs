//! Parser for the chapter files in `content/`.
//!
//! ```text
//! %% CHAPTER: Title of the chapter
//! %% LABS: graph, tangent            (optional)
//! %% LESSON: Title of a lesson
//! ...lesson text in lightweight markdown...
//! %% PROBLEMS
//! Q: Question text (may continue on following lines)
//! O: an option            (multiple-choice only, one line each)
//! P: prompt for a step    (optional; starts a new step)
//! A: num 5/8 ~0.01        (answer for the current step)
//! V: 3/8 + 1/4            (optional independent check of a num answer)
//! N: 3(x+2)               (optional: equivalent forms NOT accepted, `|`-separated)
//! H: a hint               (optional, repeatable; revealed one at a time)
//! S: worked solution      (repeatable; each S: is a new line)
//! ```

use super::{Chapter, Lesson, Part, Problem};
use crate::engine::answer::Answer;

#[derive(Default)]
struct ProblemBuilder {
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
        Ok(Problem {
            question: self.question,
            options: self.options,
            parts,
            hints: self.hints,
            solution: self.solution.join("\n"),
        })
    }
}

fn field_of(line: &str) -> Option<(char, &str)> {
    let mut chars = line.chars();
    let tag = chars.next()?;
    if !"QOPAVNHS".contains(tag) || chars.next() != Some(':') {
        return None;
    }
    let rest = &line[2..];
    if rest.is_empty() || rest.starts_with(' ') { Some((tag, rest.trim())) } else { None }
}

fn parse_problems(lines: &[&str]) -> Result<Vec<Problem>, String> {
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
                            Some(Answer::Alg { forbid, .. }) => {
                                forbid.extend(text.split('|').map(|s| s.trim().to_string()))
                            }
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
                    _ => unreachable!(),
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
        assert_eq!(p[3].parts[0].answer.check("3(x+2)"), Verdict::Incorrect(Some("that is equivalent, but it isn't in the form asked for".into())));
        assert!(p[3].parts[0].answer.check("3x+6").is_correct());
    }

    #[test]
    fn reports_errors() {
        assert!(parse_chapter("%% LESSON: x\nbody\n", 1, 1).is_err()); // no chapter
        assert!(parse_chapter("%% CHAPTER: c\n%% LESSON: x\n%% PROBLEMS\nQ: q\nS: s\n", 1, 1).is_err()); // no answer
        assert!(parse_chapter("%% CHAPTER: c\n%% LESSON: x\n%% PROBLEMS\nA: num 1\n", 1, 1).is_err()); // A before Q
        assert!(parse_chapter("%% CHAPTER: c\n%% LESSON: x\n%% PROBLEMS\nQ: q\nA: num 1+\n", 1, 1).is_err());
        assert!(parse_chapter("%% CHAPTER: c\n%% BOGUS\n", 1, 1).is_err());
    }
}
