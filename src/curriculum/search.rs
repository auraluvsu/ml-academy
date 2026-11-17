//! Full-text search over lesson titles, lesson text and practice questions.

use super::Course;

/// Where in a lesson the best match was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    Title,
    Text,
    /// A practice question (0-based index into the lesson's problems).
    Problem(usize),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    pub lesson: String,
    pub place: Place,
    /// A one-line excerpt around the first match in the text or question
    /// (for a title match, from the lesson text).
    pub snippet: String,
    score: usize,
}

/// The most results a search returns.
pub const MAX_HITS: usize = 50;

/// Lessons containing every word of `query` (case-insensitive) somewhere in
/// their title, text or questions, best first: title matches count most,
/// then matches in the text, then in questions. Ties keep course order.
pub fn search(course: &Course, query: &str) -> Vec<Hit> {
    let words: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
    if words.is_empty() {
        return Vec::new();
    }
    let mut hits: Vec<Hit> = Vec::new();
    for lesson in course.lessons() {
        let title = lesson.title.to_lowercase();
        let body = lesson.body.to_lowercase();
        let questions: Vec<String> = lesson.problems.iter().map(|p| p.question.to_lowercase()).collect();
        let found = |w: &str| title.contains(w) || body.contains(w) || questions.iter().any(|q| q.contains(w));
        if !words.iter().all(|w| found(w)) {
            continue;
        }
        let count = |text: &str| words.iter().map(|w| text.matches(w.as_str()).count()).sum::<usize>();
        let score = 100 * count(&title) + 3 * count(&body) + questions.iter().map(|q| count(q)).sum::<usize>();
        let first = &words[0];
        // (for a title match the snippet still comes from the text, as the
        // title is shown anyway)
        let (place, text) = if title.contains(first.as_str()) {
            // skip the lesson's own heading, which repeats the title
            let body = lesson.body.trim_start();
            let after_heading = if body.starts_with('#') { body.split_once('\n').map_or("", |(_, rest)| rest) } else { body };
            (Place::Title, after_heading)
        } else if body.contains(first.as_str()) {
            (Place::Text, lesson.body.as_str())
        } else {
            let i = questions.iter().position(|q| q.contains(first.as_str())).unwrap_or(0);
            (Place::Problem(i), lesson.problems.get(i).map_or("", |p| p.question.as_str()))
        };
        hits.push(Hit { lesson: lesson.id.clone(), place, snippet: snippet(text, first, 70), score });
    }
    hits.sort_by_key(|h| std::cmp::Reverse(h.score)); // stable: ties stay in course order
    hits.truncate(MAX_HITS);
    hits
}

/// About `width` characters of `text` on one line around the first
/// (case-insensitive) occurrence of `word`, with markdown markers removed.
pub fn snippet(text: &str, word: &str, width: usize) -> String {
    let plain: String = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .filter(|c| !matches!(c, '*' | '`' | '#' | '>'))
        .collect::<String>()
        .trim()
        .to_string();
    // lower-case character by character, so positions line up with `chars`
    let fold = |c: char| c.to_lowercase().next().unwrap_or(c);
    let chars: Vec<char> = plain.chars().collect();
    let lower: Vec<char> = chars.iter().map(|&c| fold(c)).collect();
    let target: Vec<char> = word.chars().map(fold).collect();
    let at = (0..lower.len()).find(|&i| lower[i..].starts_with(&target)).unwrap_or(0);
    let start = at.saturating_sub(width / 3);
    let end = (start + width).min(chars.len());
    let mut out: String = chars[start..end].iter().collect();
    if start > 0 {
        out.insert(0, '…');
    }
    if end < chars.len() {
        out.push('…');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn course() -> Course {
        Course::load().unwrap()
    }

    #[test]
    fn finds_lessons_by_title_text_and_question() {
        let c = course();
        let hits = search(&c, "eigenvector");
        assert!(!hits.is_empty());
        let first = c.lesson(&hits[0].lesson).unwrap();
        assert!(first.title.to_lowercase().contains("eigenvector"), "title matches come first: {}", first.title);
        assert_eq!(hits[0].place, Place::Title);
        assert!(!hits[0].snippet.contains(&first.title), "the snippet adds to the title rather than repeating it");
        assert!(hits.iter().all(|h| h.score <= hits[0].score));

        // every word must appear; case doesn't matter
        let both = search(&c, "SIGMOID cross-entropy");
        assert!(!both.is_empty());
        for h in &both {
            let l = c.lesson(&h.lesson).unwrap();
            let all = format!("{} {} {}", l.title, l.body, l.problems.iter().map(|p| p.question.as_str()).collect::<String>())
                .to_lowercase();
            assert!(all.contains("sigmoid") && all.contains("cross-entropy"));
        }
        assert!(search(&c, "sigmoid xyzzy-not-a-word").is_empty());
        assert!(search(&c, "   ").is_empty());
        assert!(search(&c, "the").len() <= MAX_HITS);
    }

    #[test]
    fn question_only_matches_point_at_the_problem() {
        let c = course();
        // a word that appears in some question but not in that lesson's title or text
        let (lesson, i, word) = c
            .lessons()
            .find_map(|l| {
                l.problems.iter().enumerate().find_map(|(i, p)| {
                    p.question
                        .split_whitespace()
                        .map(|w| w.trim_matches(|ch: char| !ch.is_alphanumeric()).to_lowercase())
                        .find(|w| {
                            w.len() > 6
                                && !l.title.to_lowercase().contains(w.as_str())
                                && !l.body.to_lowercase().contains(w.as_str())
                                && l.problems[..i].iter().all(|q| !q.question.to_lowercase().contains(w.as_str()))
                        })
                        .map(|w| (l, i, w))
                })
            })
            .unwrap();
        let hit = search(&c, &word).into_iter().find(|h| h.lesson == lesson.id).unwrap();
        assert_eq!(hit.place, Place::Problem(i), "{word}");
    }

    #[test]
    fn snippets_are_one_line_around_the_match() {
        let text =
            "# Heading\n\nSome **bold** words, then the gradient appears here and the text goes on for quite a while after it.";
        let s = snippet(text, "GRADIENT", 30);
        assert!(s.contains("gradient") && !s.contains('\n') && !s.contains("**"), "{s}");
        assert!(s.starts_with('…') && s.ends_with('…'));
        assert_eq!(snippet("short", "short", 30), "short");
        assert_eq!(snippet("no match here", "zzz", 7), "no matc…");
        // characters whose lower case is longer don't break the slicing
        assert!(snippet("İİİİİİİİİİ gradient", "gradient", 9).contains("gradi"));
    }
}
