//! The glossary: key terms with a one-line definition and the lesson that
//! introduces each, from `content/glossary.md`.

use super::Course;

#[derive(Debug, Clone, PartialEq)]
pub struct Term {
    pub term: String,
    pub definition: String,
    /// Id of the lesson that introduces the term, e.g. `m3.c4.l2`.
    pub lesson: String,
}

const SOURCE: &str = include_str!("../../content/glossary.md");

/// Parse the glossary, resolving lesson numbers (`3.4.2`) to lesson ids.
/// Terms come back sorted alphabetically, ignoring case.
pub fn load(course: &Course) -> Result<Vec<Term>, String> {
    parse(SOURCE, course)
}

pub fn parse(src: &str, course: &Course) -> Result<Vec<Term>, String> {
    let mut terms = Vec::new();
    for (n, line) in src.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        // the definition may itself contain " | " (P(A | B)), so split at the
        // first and last separators
        let bad = || format!("glossary line {}: expected 'term | definition | lesson'", n + 1);
        let (term, rest) = line.split_once(" | ").ok_or_else(bad)?;
        let (definition, number) = rest.rsplit_once(" | ").ok_or_else(bad)?;
        let (term, definition, number) = (term.trim(), definition.trim(), number.trim());
        let lesson = course
            .lessons()
            .find(|l| l.number == number)
            .ok_or_else(|| format!("glossary line {}: no lesson {number}", n + 1))?;
        terms.push(Term { term: term.to_string(), definition: definition.to_string(), lesson: lesson.id.clone() });
    }
    terms.sort_by_key(|t| t.term.to_lowercase());
    if let Some(w) = terms.windows(2).find(|w| w[0].term.eq_ignore_ascii_case(&w[1].term)) {
        return Err(format!("glossary: '{}' is listed twice", w[0].term));
    }
    Ok(terms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_term_appears_in_the_lesson_it_links_to() {
        let course = Course::load().unwrap();
        let terms = load(&course).expect("the glossary parses");
        assert!(terms.len() >= 50, "only {} terms", terms.len());
        for t in &terms {
            let lesson = course.lesson(&t.lesson).unwrap();
            let text = format!("{}\n{}", lesson.title, lesson.body).to_lowercase();
            assert!(text.contains(&t.term.to_lowercase()), "'{}' isn't mentioned in {} {}", t.term, lesson.number, lesson.title);
            assert!(!t.definition.is_empty());
        }
        assert!(terms.windows(2).all(|w| w[0].term.to_lowercase() <= w[1].term.to_lowercase()), "sorted");
    }

    #[test]
    fn reports_bad_lines() {
        let course = Course::load().unwrap();
        assert!(parse("vector | an arrow", &course).is_err());
        assert!(parse("vector | an arrow | 9.9.9", &course).unwrap_err().contains("no lesson 9.9.9"));
        assert!(parse("vector | a | 3.1.1\nVector | b | 3.1.1", &course).unwrap_err().contains("twice"));
        assert_eq!(parse("# comment\n\nvector | an arrow | 3.1.1", &course).unwrap()[0].lesson, "m3.c1.l1");
        let bayes = parse("Bayes | P(A | B) = ... | 2.4.1", &course).unwrap();
        assert_eq!(bayes[0].definition, "P(A | B) = ...");
    }
}
