//! A small renderer for the lightweight markdown used by lessons:
//! `#`/`##`/`###` headings, paragraphs, `-` bullets, `1.` numbered items,
//! `>` callouts, fenced code blocks (used for ASCII diagrams and worked
//! layouts) and inline `**bold**` and `` `code` ``.

use super::theme;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

/// Visible width of a word once inline markers are removed.
fn visible_len(word: &str) -> usize {
    word.replace("**", "").replace('`', "").chars().count()
}

/// Greedy word wrap that ignores inline markers when measuring.
fn wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(8);
    let mut lines = Vec::new();
    let mut current = String::new();
    let mut len = 0;
    for word in text.split_whitespace() {
        let w = visible_len(word);
        if len > 0 && len + 1 + w > width {
            lines.push(std::mem::take(&mut current));
            len = 0;
        }
        if len > 0 {
            current.push(' ');
            len += 1;
        }
        current.push_str(word);
        len += w;
    }
    if !current.is_empty() || lines.is_empty() {
        lines.push(current);
    }
    lines
}

#[derive(Default, Clone, Copy)]
struct Inline {
    bold: bool,
    code: bool,
}

/// Turn one wrapped line into styled spans, carrying bold/code state across lines.
fn style_inline(text: &str, base: Style, state: &mut Inline) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut buf = String::new();
    let chars: Vec<char> = text.chars().collect();
    let flush = |buf: &mut String, state: &Inline, spans: &mut Vec<Span<'static>>| {
        if buf.is_empty() {
            return;
        }
        let mut style = base;
        if state.code {
            style = style.fg(theme::CODE);
        } else if state.bold {
            style = style.fg(ratatui::style::Color::White).add_modifier(Modifier::BOLD);
        }
        spans.push(Span::styled(std::mem::take(buf), style));
    };
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '`' {
            flush(&mut buf, state, &mut spans);
            state.code = !state.code;
            i += 1;
        } else if !state.code && chars[i] == '*' && chars.get(i + 1) == Some(&'*') {
            flush(&mut buf, state, &mut spans);
            state.bold = !state.bold;
            i += 2;
        } else {
            buf.push(chars[i]);
            i += 1;
        }
    }
    flush(&mut buf, state, &mut spans);
    spans
}

fn push_wrapped(out: &mut Vec<Line<'static>>, text: &str, width: usize, first: &str, rest: &str, base: Style, lead: Style) {
    let inner = width.saturating_sub(first.chars().count());
    let mut state = Inline::default();
    for (i, line) in wrap(text, inner).into_iter().enumerate() {
        let prefix = if i == 0 { first } else { rest };
        let mut spans = Vec::new();
        if !prefix.is_empty() {
            spans.push(Span::styled(prefix.to_string(), lead));
        }
        spans.extend(style_inline(&line, base, &mut state));
        out.push(Line::from(spans));
    }
}

fn numbered_prefix(line: &str) -> Option<(usize, &str)> {
    let digits = line.chars().take_while(|c| c.is_ascii_digit()).count();
    if digits == 0 || digits > 2 {
        return None;
    }
    let rest = &line[digits..];
    rest.strip_prefix(". ").map(|body| (digits + 2, body))
}

/// Render markdown to styled lines wrapped at `width` columns.
pub fn render(src: &str, width: usize) -> Vec<Line<'static>> {
    let width = width.max(20);
    let text = Style::new().fg(theme::TEXT);
    let mut out: Vec<Line<'static>> = Vec::new();
    let mut para = String::new();
    let mut in_code = false;

    let flush_para = |para: &mut String, out: &mut Vec<Line<'static>>| {
        if !para.is_empty() {
            push_wrapped(out, para, width, "", "", text, text);
            para.clear();
        }
    };

    for raw in src.lines() {
        let line = raw.trim_end();
        if line.trim_start().starts_with("```") {
            flush_para(&mut para, &mut out);
            in_code = !in_code;
            continue;
        }
        if in_code {
            out.push(Line::from(vec![
                Span::styled("│ ", theme::dim()),
                Span::styled(line.to_string(), Style::new().fg(theme::CODE)),
            ]));
            continue;
        }
        let trimmed = line.trim_start();
        if trimmed.is_empty() {
            flush_para(&mut para, &mut out);
            if out.last().is_some_and(|l| !l.spans.is_empty()) {
                out.push(Line::default());
            }
        } else if let Some(h) = trimmed.strip_prefix("### ") {
            flush_para(&mut para, &mut out);
            out.push(Line::from(Span::styled(h.to_string(), Style::new().fg(theme::ACCENT).add_modifier(Modifier::BOLD))));
        } else if let Some(h) = trimmed.strip_prefix("## ") {
            flush_para(&mut para, &mut out);
            if out.last().is_some_and(|l| !l.spans.is_empty()) {
                out.push(Line::default());
            }
            out.push(Line::from(Span::styled(
                format!("▍{h}"),
                Style::new().fg(theme::HEADING).add_modifier(Modifier::BOLD),
            )));
        } else if let Some(h) = trimmed.strip_prefix("# ") {
            flush_para(&mut para, &mut out);
            let style = Style::new().fg(theme::HEADING).add_modifier(Modifier::BOLD | Modifier::UNDERLINED);
            out.push(Line::from(Span::styled(h.to_uppercase(), style)));
        } else if let Some(item) = trimmed.strip_prefix("- ").or_else(|| trimmed.strip_prefix("* ")) {
            flush_para(&mut para, &mut out);
            push_wrapped(&mut out, item, width, "  • ", "    ", text, theme::accent());
        } else if let Some(quote) = trimmed.strip_prefix("> ") {
            flush_para(&mut para, &mut out);
            let style = Style::new().fg(ratatui::style::Color::LightGreen);
            push_wrapped(&mut out, quote, width, "  ▌ ", "  ▌ ", style, Style::new().fg(theme::GOOD));
        } else if let Some((n, body)) = numbered_prefix(trimmed) {
            flush_para(&mut para, &mut out);
            let first = format!("  {} ", &trimmed[..n - 1]);
            let rest = " ".repeat(first.chars().count());
            push_wrapped(&mut out, body, width, &first, &rest, text, theme::accent());
        } else {
            if !para.is_empty() {
                para.push(' ');
            }
            para.push_str(trimmed);
        }
    }
    flush_para(&mut para, &mut out);
    while out.last().is_some_and(|l| l.spans.is_empty()) {
        out.pop();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(lines: &[Line]) -> Vec<String> {
        lines.iter().map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>()).collect()
    }

    #[test]
    fn wraps_paragraphs_to_width() {
        let lines = render("one two three four five six seven eight nine ten eleven twelve", 20);
        let text = plain(&lines);
        assert!(text.len() >= 3);
        assert!(text.iter().all(|l| l.chars().count() <= 20), "{text:?}");
        assert_eq!(text.join(" "), "one two three four five six seven eight nine ten eleven twelve");
    }

    #[test]
    fn joins_soft_line_breaks_and_separates_paragraphs() {
        let text = plain(&render("first line\nsecond line\n\nnew paragraph", 60));
        assert_eq!(text, vec!["first line second line", "", "new paragraph"]);
    }

    #[test]
    fn code_blocks_are_verbatim() {
        let text = plain(&render("before\n```\n  y |   /\n    |  /\n```\nafter", 30));
        assert_eq!(text, vec!["before", "│   y |   /", "│     |  /", "after"]);
    }

    #[test]
    fn inline_markers_are_removed_and_styled() {
        let lines = render("a **bold** word and `code` here", 60);
        assert_eq!(plain(&lines), vec!["a bold word and code here"]);
        let bold = lines[0].spans.iter().find(|s| s.content == "bold").unwrap();
        assert!(bold.style.add_modifier.contains(Modifier::BOLD));
        let code = lines[0].spans.iter().find(|s| s.content == "code").unwrap();
        assert_eq!(code.style.fg, Some(theme::CODE));
        // asterisks inside code are literal
        assert_eq!(plain(&render("`2**3` is eight", 40)), vec!["2**3 is eight"]);
    }

    #[test]
    fn bold_carries_across_wrapped_lines() {
        let lines = render("**alpha beta gamma delta epsilon zeta eta theta**", 20);
        assert!(lines.len() > 1);
        for l in &lines {
            assert!(l.spans.iter().all(|s| s.style.add_modifier.contains(Modifier::BOLD)));
        }
    }

    #[test]
    fn headings_bullets_numbers_and_quotes() {
        let text = plain(&render("# Top\n## Section\n### Sub\n- item one\n1. first\n> note", 40));
        assert_eq!(text, vec!["TOP", "", "▍Section", "Sub", "  • item one", "  1. first", "  ▌ note"]);
    }

    #[test]
    fn tiny_widths_do_not_panic() {
        let _ = render("# H\nsome words here\n- bullet text that is long\n```\ncode\n```", 1);
    }
}
