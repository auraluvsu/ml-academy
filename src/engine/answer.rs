//! Answer specifications and the validators behind every practice problem.

use super::expr::{self, Expr};

#[derive(Debug, Clone, PartialEq)]
pub enum Answer {
    /// A number, within an absolute tolerance.
    Num { value: f64, tol: f64 },
    /// A multiple-choice letter (A, B, C, ...).
    Choice(char),
    /// Free text; any of the listed forms is accepted (case/space-insensitive).
    Text(Vec<String>),
    /// An algebraic expression, checked for equivalence by sampling.
    Alg { expr: String, forbid: Vec<String> },
    /// A simple inequality such as `x > 3`.
    Ineq { var: char, op: IneqOp, value: f64 },
    /// A list of numbers: a vector, a coordinate pair or a matrix row by row.
    List { values: Vec<f64>, tol: f64 },
    /// A vector, written `(1, -2, 3)` or `[1, -2, 3]`.
    Vector { values: Vec<f64>, tol: f64 },
    /// A matrix, written `[[1, 2], [3, 4]]` or `1, 2; 3, 4`; compared
    /// element by element.
    Matrix { rows: Vec<Vec<f64>>, tol: f64 },
    /// A set of numbers, written `{1, 2, 3}`: order and repeats don't
    /// matter. `{}` or `∅` is the empty set.
    Set { values: Vec<f64>, tol: f64 },
    /// An interval such as `[0, 1)` or `(-∞, 3]`; either end may be infinite.
    Interval(Interval),
}

/// An interval of the real line. Infinite ends are always open.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    pub lo: f64,
    pub hi: f64,
    pub lo_closed: bool,
    pub hi_closed: bool,
}

impl Interval {
    /// Bracket notation at full precision, e.g. `[0.25, inf)`.
    pub fn canonical(&self) -> String {
        self.display_with(|v| format!("{v}"))
    }

    fn display_with(&self, num: impl Fn(f64) -> String) -> String {
        let end = |v: f64| match v {
            f64::INFINITY => "∞".to_string(),
            f64::NEG_INFINITY => "-∞".to_string(),
            v => num(v),
        };
        format!(
            "{}{}, {}{}",
            if self.lo_closed { '[' } else { '(' },
            end(self.lo),
            end(self.hi),
            if self.hi_closed { ']' } else { ')' }
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IneqOp {
    Lt,
    Le,
    Gt,
    Ge,
}

impl IneqOp {
    fn flip(self) -> Self {
        match self {
            IneqOp::Lt => IneqOp::Gt,
            IneqOp::Le => IneqOp::Ge,
            IneqOp::Gt => IneqOp::Lt,
            IneqOp::Ge => IneqOp::Le,
        }
    }

    pub fn symbol(self) -> &'static str {
        match self {
            IneqOp::Lt => "<",
            IneqOp::Le => "<=",
            IneqOp::Gt => ">",
            IneqOp::Ge => ">=",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    Correct,
    /// Wrong, with an optional nudge about what probably went wrong.
    Incorrect(Option<String>),
    /// The input could not be understood; this does not count as an attempt.
    Invalid(String),
}

impl Verdict {
    pub fn is_correct(&self) -> bool {
        matches!(self, Verdict::Correct)
    }
}

const DEFAULT_TOL: f64 = 1e-6;

impl Answer {
    /// Parse an answer spec from a lesson file, e.g. `num 5/8 ~0.01`.
    pub fn parse_spec(spec: &str) -> Result<Answer, String> {
        let spec = spec.trim();
        let (kind, rest) = spec.split_once(char::is_whitespace).unwrap_or((spec, ""));
        let rest = rest.trim();
        match kind {
            "num" => {
                let (body, tol) = split_tol(rest)?;
                let value = expr::eval_str(body).map_err(|e| format!("num '{body}': {e}"))?;
                if !value.is_finite() {
                    return Err(format!("num '{body}' is not finite"));
                }
                Ok(Answer::Num { value, tol })
            }
            "mc" => {
                let c = rest.chars().next().ok_or("mc needs a letter")?.to_ascii_uppercase();
                if !c.is_ascii_uppercase() || rest.chars().count() != 1 {
                    return Err(format!("mc answer must be a single letter, got '{rest}'"));
                }
                Ok(Answer::Choice(c))
            }
            "text" => {
                let forms: Vec<String> =
                    rest.split('|').map(normalize_text).filter(|s| !s.is_empty()).collect();
                if forms.is_empty() {
                    return Err("text answer needs at least one accepted form".into());
                }
                Ok(Answer::Text(forms))
            }
            "alg" => {
                expr::parse(rest).map_err(|e| format!("alg '{rest}': {e}"))?;
                Ok(Answer::Alg { expr: rest.to_string(), forbid: vec![] })
            }
            "ineq" => {
                let (var, op, value) = parse_ineq(rest)?;
                Ok(Answer::Ineq { var, op, value })
            }
            "list" => {
                let (body, tol) = split_tol(rest)?;
                let values = parse_list(body)?;
                if values.is_empty() {
                    return Err("list answer is empty".into());
                }
                Ok(Answer::List { values, tol })
            }
            "vec" => {
                let (body, tol) = split_tol(rest)?;
                let values = parse_list(body)?;
                Ok(Answer::Vector { values, tol })
            }
            "mat" => {
                let (body, tol) = split_tol(rest)?;
                let rows = parse_matrix(body)?;
                Ok(Answer::Matrix { rows, tol })
            }
            "set" => {
                let (body, tol) = split_tol(rest)?;
                let values = parse_set(body, tol)?;
                Ok(Answer::Set { values, tol })
            }
            "interval" => {
                let i = parse_interval(rest)?;
                if (i.lo.is_infinite() && i.lo_closed) || (i.hi.is_infinite() && i.hi_closed) {
                    return Err(format!("interval '{rest}': an infinite end must be open"));
                }
                Ok(Answer::Interval(i))
            }
            other => Err(format!("unknown answer kind '{other}'")),
        }
    }

    /// A short hint about the expected input format, shown under the input box.
    pub fn format_hint(&self) -> &'static str {
        match self {
            Answer::Num { .. } => "a number — decimals, fractions (3/4) and sums (2*3+1) all work",
            Answer::Choice(_) => "type the letter of your choice",
            Answer::Text(_) => "a short text answer",
            Answer::Alg { .. } => "an expression, e.g. 3x + 6 or 2(x - 1)  (use ^ for powers)",
            Answer::Ineq { .. } => "an inequality, e.g. x > 3 or x <= -2",
            Answer::List { .. } => "numbers separated by commas, e.g. 3, -1  (matrices: row by row)",
            Answer::Vector { .. } => "a vector, e.g. (3, -1, 2)",
            Answer::Matrix { .. } => "a matrix row by row, e.g. [[1, 2], [3, 4]] or 1, 2; 3, 4",
            Answer::Set { .. } => "a set in any order, e.g. {1, 2, 3}  ({} for the empty set)",
            Answer::Interval(_) => "an interval, e.g. [0, 1) or (-inf, 3]  — or an inequality such as 0 <= x < 1",
        }
    }

    /// A human-readable version of the correct answer.
    pub fn display(&self) -> String {
        match self {
            Answer::Num { value, .. } => fmt_num(*value),
            Answer::Choice(c) => c.to_string(),
            Answer::Text(forms) => forms[0].clone(),
            Answer::Alg { expr, .. } => expr.clone(),
            Answer::Ineq { var, op, value } => format!("{var} {} {}", op.symbol(), fmt_num(*value)),
            Answer::List { values, .. } => {
                values.iter().map(|v| fmt_num(*v)).collect::<Vec<_>>().join(", ")
            }
            Answer::Vector { values, .. } => {
                format!("({})", values.iter().map(|v| fmt_num(*v)).collect::<Vec<_>>().join(", "))
            }
            Answer::Matrix { rows, .. } => fmt_matrix(rows, |v| fmt_num(v)),
            Answer::Set { values, .. } => {
                format!("{{{}}}", values.iter().map(|v| fmt_num(*v)).collect::<Vec<_>>().join(", "))
            }
            Answer::Interval(i) => i.display_with(fmt_num),
        }
    }

    /// An input the validator must accept, at full precision (unlike
    /// `display`, which rounds for people). Used by the self-tests.
    pub fn canonical_input(&self) -> String {
        match self {
            Answer::Num { value, .. } => format!("{value}"),
            Answer::List { values, .. } => values.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(", "),
            Answer::Vector { values, .. } => {
                format!("({})", values.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(", "))
            }
            Answer::Matrix { rows, .. } => fmt_matrix(rows, |v| format!("{v}")),
            Answer::Set { values, .. } => {
                format!("{{{}}}", values.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(", "))
            }
            Answer::Interval(i) => i.canonical(),
            Answer::Ineq { var, op, value } => format!("{var} {} {value}", op.symbol()),
            other => other.display(),
        }
    }

    /// Check a learner's input against this answer.
    pub fn check(&self, input: &str) -> Verdict {
        let input = input.trim();
        if input.is_empty() {
            return Verdict::Invalid("type an answer first".into());
        }
        match self {
            Answer::Num { value, tol } => match parse_number(input) {
                Err(e) => Verdict::Invalid(e),
                Ok(u) => {
                    if !u.is_finite() {
                        return Verdict::Invalid("that doesn't evaluate to a finite number".into());
                    }
                    if approx(u, *value, *tol) {
                        Verdict::Correct
                    } else {
                        Verdict::Incorrect(num_nudge(u, *value, *tol))
                    }
                }
            },
            Answer::Choice(c) => {
                let cleaned: String = input.chars().filter(|ch| ch.is_ascii_alphabetic()).collect();
                if cleaned.len() != 1 {
                    return Verdict::Invalid("type a single letter, e.g. B".into());
                }
                if cleaned.to_ascii_uppercase().starts_with(*c) {
                    Verdict::Correct
                } else {
                    Verdict::Incorrect(None)
                }
            }
            Answer::Text(forms) => {
                let n = normalize_text(input);
                if forms.iter().any(|f| *f == n) { Verdict::Correct } else { Verdict::Incorrect(None) }
            }
            Answer::Alg { expr: reference, forbid } => check_alg(reference, forbid, input),
            Answer::Ineq { var, op, value } => match parse_ineq(input) {
                Err(e) => Verdict::Invalid(e),
                Ok((v, o, x)) => {
                    if v != *var {
                        return Verdict::Incorrect(Some(format!("the answer should be about {var}")));
                    }
                    if o == *op && approx(x, *value, DEFAULT_TOL) {
                        Verdict::Correct
                    } else if approx(x, *value, DEFAULT_TOL) {
                        Verdict::Incorrect(Some(
                            "right boundary number — check the direction and whether it is strict".into(),
                        ))
                    } else {
                        Verdict::Incorrect(None)
                    }
                }
            },
            Answer::List { values, tol } => match parse_list(input) {
                Err(e) => Verdict::Invalid(e),
                Ok(u) => {
                    if u.len() != values.len() {
                        return Verdict::Incorrect(Some(format!(
                            "expected {} number(s), you gave {}",
                            values.len(),
                            u.len()
                        )));
                    }
                    if u.iter().zip(values).all(|(a, b)| approx(*a, *b, *tol)) {
                        Verdict::Correct
                    } else {
                        let right = u.iter().zip(values).filter(|(a, b)| approx(**a, **b, *tol)).count();
                        Verdict::Incorrect(Some(format!("{right} of {} entries are right", values.len())))
                    }
                }
            },
            Answer::Vector { values, tol } => match parse_list(input) {
                Err(e) => Verdict::Invalid(e),
                Ok(u) => check_vector(values, *tol, &u),
            },
            Answer::Matrix { rows, tol } => match parse_matrix(input) {
                Err(e) => Verdict::Invalid(e),
                Ok(u) => check_matrix(rows, *tol, &u),
            },
            Answer::Set { values, tol } => match parse_set(input, *tol) {
                Err(e) => Verdict::Invalid(e),
                Ok(u) => {
                    let has = |set: &[f64], x: f64| set.iter().any(|y| approx(x, *y, *tol));
                    let missing = values.iter().filter(|x| !has(&u, **x)).count();
                    let extra = u.iter().filter(|x| !has(values, **x)).count();
                    match (missing, extra) {
                        (0, 0) => Verdict::Correct,
                        (m, 0) => Verdict::Incorrect(Some(format!("{m} element(s) missing"))),
                        (0, e) => Verdict::Incorrect(Some(format!("{e} element(s) that don't belong"))),
                        (m, e) => Verdict::Incorrect(Some(format!("{m} element(s) missing and {e} that don't belong"))),
                    }
                }
            },
            Answer::Interval(expected) => match parse_interval(input) {
                Err(e) => Verdict::Invalid(e),
                Ok(u) => check_interval(expected, &u),
            },
        }
    }
}

fn check_vector(expected: &[f64], tol: f64, u: &[f64]) -> Verdict {
    if u.len() != expected.len() {
        return Verdict::Incorrect(Some(format!(
            "expected a vector with {} components, you gave {}",
            expected.len(),
            u.len()
        )));
    }
    let matches = |k: f64| u.iter().zip(expected).all(|(a, b)| approx(*a, k * b, tol));
    if matches(1.0) {
        return Verdict::Correct;
    }
    if matches(-1.0) {
        return Verdict::Incorrect(Some("right size, opposite direction — every sign is flipped".into()));
    }
    // a non-zero multiple: same direction, wrong length
    if let Some((a, b)) = u.iter().zip(expected).find(|(_, b)| b.abs() > 1e-9) {
        let k = a / b;
        if k.abs() > 1e-9 && matches(k) {
            return Verdict::Incorrect(Some(format!(
                "parallel to the answer but {} times as long",
                fmt_num(k)
            )));
        }
    }
    let right = u.iter().zip(expected).filter(|(a, b)| approx(**a, **b, tol)).count();
    Verdict::Incorrect(Some(format!("{right} of {} components are right", expected.len())))
}

fn shape(m: &[Vec<f64>]) -> (usize, usize) {
    (m.len(), m.first().map_or(0, Vec::len))
}

fn transpose(m: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (r, c) = shape(m);
    (0..c).map(|j| (0..r).map(|i| m[i][j]).collect()).collect()
}

fn check_matrix(expected: &[Vec<f64>], tol: f64, u: &[Vec<f64>]) -> Verdict {
    let same = |a: &[Vec<f64>], b: &[Vec<f64>]| {
        shape(a) == shape(b) && a.iter().flatten().zip(b.iter().flatten()).all(|(x, y)| approx(*x, *y, tol))
    };
    if same(u, expected) {
        return Verdict::Correct;
    }
    let (er, ec) = shape(expected);
    if same(u, &transpose(expected)) {
        return Verdict::Incorrect(Some("that's the transpose — rows and columns are swapped".into()));
    }
    if shape(u) != (er, ec) {
        let (ur, uc) = shape(u);
        return Verdict::Incorrect(Some(format!("expected a {er}×{ec} matrix, you gave {ur}×{uc}")));
    }
    let right = u.iter().flatten().zip(expected.iter().flatten()).filter(|(a, b)| approx(**a, **b, tol)).count();
    Verdict::Incorrect(Some(format!("{right} of {} entries are right", er * ec)))
}

fn fmt_matrix(rows: &[Vec<f64>], num: impl Fn(f64) -> String) -> String {
    let rows: Vec<String> =
        rows.iter().map(|r| format!("[{}]", r.iter().map(|v| num(*v)).collect::<Vec<_>>().join(", "))).collect();
    format!("[{}]", rows.join(", "))
}

/// Parse a matrix: nested brackets `[[1, 2], [3, 4]]`, or rows separated by
/// `;` or new lines (`1, 2; 3, 4`, `[1 2; 3 4]`). Every row must be the
/// same length.
fn parse_matrix(input: &str) -> Result<Vec<Vec<f64>>, String> {
    let s = strip_assignment(input.trim());
    let rows: Vec<String> = if s.contains([';', '\n']) {
        s.split([';', '\n']).map(str::to_string).collect()
    } else {
        // the bracketed groups inside the outer pair of brackets
        let inner = s
            .strip_prefix(['[', '('])
            .and_then(|t| t.strip_suffix([']', ')']))
            .filter(|t| t.trim_start().starts_with(['[', '(']))
            .ok_or("write the matrix row by row, e.g. [[1, 2], [3, 4]] or 1, 2; 3, 4")?;
        let mut groups = Vec::new();
        let mut current: Option<String> = None;
        for c in inner.chars() {
            match (c, current.as_mut()) {
                ('[' | '(', None) => current = Some(String::new()),
                (']' | ')', Some(_)) => groups.push(current.take().unwrap_or_default()),
                ('[' | '(' | ']' | ')', _) => return Err("the brackets in that matrix don't match up".into()),
                (c, Some(g)) => g.push(c),
                (',' | ' ', None) => {}
                (c, None) => return Err(format!("unexpected '{c}' between the rows")),
            }
        }
        if current.is_some() {
            return Err("the brackets in that matrix don't match up".into());
        }
        groups
    };
    let rows: Vec<Vec<f64>> =
        rows.iter().filter(|r| !r.trim().is_empty()).map(|r| parse_list(r)).collect::<Result<_, _>>()?;
    if rows.is_empty() {
        return Err("type the matrix row by row".into());
    }
    if rows.iter().any(|r| r.len() != rows[0].len()) {
        return Err("every row needs the same number of entries".into());
    }
    Ok(rows)
}

/// Parse a set: numbers in any order, with or without braces; repeats are
/// dropped and the result is sorted. `{}`, `∅` and `empty` are the empty set.
fn parse_set(input: &str, tol: f64) -> Result<Vec<f64>, String> {
    let s = strip_assignment(input.trim());
    let bare: String = s.chars().filter(|c| !c.is_whitespace() && !matches!(c, '{' | '}')).collect();
    if matches!(bare.to_lowercase().as_str(), "" | "∅" | "empty" | "emptyset") {
        return Ok(Vec::new());
    }
    let mut values = parse_list(s)?;
    values.sort_by(f64::total_cmp);
    values.dedup_by(|a, b| approx(*a, *b, tol));
    Ok(values)
}

fn check_interval(expected: &Interval, u: &Interval) -> Verdict {
    let same = |a: f64, b: f64| a == b || approx(a, b, DEFAULT_TOL);
    if (u.lo.is_infinite() && u.lo_closed) || (u.hi.is_infinite() && u.hi_closed) {
        return Verdict::Incorrect(Some("∞ is never included, so it always takes a round bracket".into()));
    }
    match (same(u.lo, expected.lo) && same(u.hi, expected.hi), u.lo_closed == expected.lo_closed && u.hi_closed == expected.hi_closed) {
        (true, true) => Verdict::Correct,
        (true, false) => Verdict::Incorrect(Some(
            "right endpoints — check which ends are included: [ ] includes an end, ( ) excludes it".into(),
        )),
        _ if same(u.lo, expected.lo) || same(u.hi, expected.hi) => {
            Verdict::Incorrect(Some("one endpoint is right and the other isn't".into()))
        }
        _ => Verdict::Incorrect(None),
    }
}

fn parse_endpoint(text: &str) -> Result<f64, String> {
    let t: String = text.chars().filter(|c| !c.is_whitespace()).collect::<String>().to_lowercase();
    let (sign, body) = match t.strip_prefix('-') {
        Some(rest) => (-1.0, rest),
        None => (1.0, t.strip_prefix('+').unwrap_or(&t)),
    };
    if matches!(body, "inf" | "infinity" | "∞" | "oo") {
        return Ok(sign * f64::INFINITY);
    }
    expr::eval_str(text.trim()).map_err(|e| format!("I couldn't read '{}' ({e})", text.trim()))
}

/// Parse an interval in bracket notation (`[0, 1)`, `(-inf, 3]`), as a
/// double inequality (`0 <= x < 1`) or as a single one (`x > 3`).
fn parse_interval(input: &str) -> Result<Interval, String> {
    let s = input.trim();
    let interval = if s.starts_with(['[', '(']) {
        let lo_closed = s.starts_with('[');
        let hi_closed = match s.chars().last() {
            Some(']') => true,
            Some(')') => false,
            _ => return Err("close the interval with ] or )".into()),
        };
        let body = &s[1..s.len() - 1];
        let (lo, hi) = body.split_once(',').ok_or("separate the two ends with a comma, e.g. [0, 1)")?;
        Interval { lo: parse_endpoint(lo)?, hi: parse_endpoint(hi)?, lo_closed, hi_closed }
    } else {
        let s = s.replace('≤', "<=").replace('≥', ">=");
        let ops: Vec<(usize, &str)> = s.match_indices("<=").chain(s.match_indices('<').filter(|(i, _)| !s[*i..].starts_with("<="))).collect();
        if ops.len() == 2 {
            // a < x <= b
            let mut ops = ops;
            ops.sort();
            let (first, second) = (ops[0], ops[1]);
            let lo = &s[..first.0];
            let middle = s[first.0 + first.1.len()..second.0].trim();
            let hi = &s[second.0 + second.1.len()..];
            if middle.chars().count() != 1 || !middle.chars().all(|c| c.is_ascii_alphabetic()) {
                return Err("write it as a < x <= b, with the letter in the middle".into());
            }
            Interval { lo: parse_endpoint(lo)?, hi: parse_endpoint(hi)?, lo_closed: first.1 == "<=", hi_closed: second.1 == "<=" }
        } else {
            let (_, op, v) = parse_ineq(&s).map_err(|_| {
                "write an interval such as [0, 1) or (-inf, 3], or an inequality such as 0 <= x < 1".to_string()
            })?;
            match op {
                IneqOp::Gt | IneqOp::Ge => Interval { lo: v, hi: f64::INFINITY, lo_closed: op == IneqOp::Ge, hi_closed: false },
                IneqOp::Lt | IneqOp::Le => {
                    Interval { lo: f64::NEG_INFINITY, hi: v, lo_closed: false, hi_closed: op == IneqOp::Le }
                }
            }
        }
    };
    if interval.lo.is_nan() || interval.hi.is_nan() {
        return Err("that interval has an end that isn't a number".into());
    }
    if interval.lo > interval.hi {
        return Err("write the smaller end first".into());
    }
    Ok(interval)
}

fn split_tol(rest: &str) -> Result<(&str, f64), String> {
    match rest.split_once('~') {
        Some((body, tol)) => {
            let tol = expr::eval_str(tol).map_err(|e| format!("tolerance '{tol}': {e}"))?;
            Ok((body.trim(), tol.abs()))
        }
        None => Ok((rest, DEFAULT_TOL)),
    }
}

fn approx(u: f64, value: f64, tol: f64) -> bool {
    (u - value).abs() <= tol.max(1e-9 * value.abs())
}

fn num_nudge(u: f64, value: f64, tol: f64) -> Option<String> {
    let t = tol.max(1e-9);
    if value != 0.0 && approx(-u, value, t) {
        return Some("right size, wrong sign".into());
    }
    if value != 0.0 && (approx(u * 100.0, value, t * 100.0) || approx(u / 100.0, value, t)) {
        return Some("out by a factor of 100 — percentage or decimal?".into());
    }
    if value != 0.0 && u != 0.0 && approx(1.0 / u, value, t) {
        return Some("that looks upside-down (the reciprocal)".into());
    }
    if value != 0.0 && ((u - value) / value).abs() < 0.02 {
        return Some("very close — check your rounding".into());
    }
    None
}

/// Lower-case, strip whitespace and trailing full stops.
pub fn normalize_text(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(|c| c.to_lowercase())
        .collect::<String>()
        .trim_end_matches('.')
        .to_string()
}

/// Take the right-hand side if the learner typed something like `x = 5`.
fn strip_assignment(s: &str) -> &str {
    match s.rfind('=') {
        Some(i) if !s[..i].ends_with(['<', '>', '!']) => s[i + 1..].trim(),
        _ => s,
    }
}

/// Parse a learner's numeric input: tolerant of `£`, `%`, thousands commas,
/// `x = ...` prefixes, mixed numbers (`1 1/2`) and `3.2 x 10^5`.
pub fn parse_number(input: &str) -> Result<f64, String> {
    let s = strip_assignment(input.trim());
    let mut cleaned = String::new();
    let chars: Vec<char> = s.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        match c {
            '£' | '$' | '%' | '°' => {}
            ',' => {}
            'x' | 'X' => {
                // "3.2 x 10^5" — an x directly before a 10 means "times"
                // (peek at two characters only, so this stays linear)
                let next: String = chars[i + 1..].iter().filter(|c| !c.is_whitespace()).take(2).collect();
                if next == "10" { cleaned.push('*') } else { cleaned.push(c) }
            }
            _ => cleaned.push(c),
        }
    }
    let cleaned = cleaned.trim();
    // mixed number: "1 1/2" or "-2 3/4"
    let parts: Vec<&str> = cleaned.split_whitespace().collect();
    if parts.len() == 2 && parts[1].contains('/') {
        let whole_ok = parts[0].trim_start_matches('-').chars().all(|c| c.is_ascii_digit());
        let frac: Vec<&str> = parts[1].split('/').collect();
        let frac_ok = frac.len() == 2
            && frac.iter().all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()));
        if whole_ok && frac_ok && !parts[0].trim_start_matches('-').is_empty() {
            let whole: f64 = parts[0].parse().map_err(|_| "I can't read that number".to_string())?;
            let n: f64 = frac[0].parse().unwrap_or(0.0);
            let d: f64 = frac[1].parse().unwrap_or(1.0);
            let sign = if parts[0].starts_with('-') { -1.0 } else { 1.0 };
            return Ok(whole + sign * n / d);
        }
    }
    expr::eval_str(cleaned).map_err(|e| format!("I couldn't read that as a number ({e})"))
}

fn parse_list(input: &str) -> Result<Vec<f64>, String> {
    let s = strip_assignment(input.trim());
    let cleaned: String = s
        .chars()
        .map(|c| match c {
            '(' | ')' | '[' | ']' | '{' | '}' | '|' => ' ',
            ';' | '\n' => ',',
            c => c,
        })
        .collect();
    let pieces: Vec<&str> = if cleaned.contains(',') {
        cleaned.split(',').collect()
    } else {
        cleaned.split_whitespace().collect()
    };
    let mut out = Vec::new();
    for p in pieces {
        let p = p.trim();
        if p.is_empty() {
            continue;
        }
        out.push(expr::eval_str(p).map_err(|e| format!("I couldn't read '{p}' ({e})"))?);
    }
    if out.is_empty() {
        return Err("type numbers separated by commas".into());
    }
    Ok(out)
}

fn parse_ineq(input: &str) -> Result<(char, IneqOp, f64), String> {
    let s: String = input.replace('≥', ">=").replace('≤', "<=").replace("=>", ">=").replace("=<", "<=");
    let (idx, op, len) = [(">=", IneqOp::Ge), ("<=", IneqOp::Le), (">", IneqOp::Gt), ("<", IneqOp::Lt)]
        .iter()
        .filter_map(|(sym, op)| s.find(sym).map(|i| (i, *op, sym.len())))
        .min_by_key(|(i, _, len)| (*i, usize::MAX - *len))
        .ok_or_else(|| "write an inequality using <, >, <= or >=".to_string())?;
    let (lhs, rhs) = (s[..idx].trim(), s[idx + len..].trim());
    if rhs.contains(['<', '>']) {
        return Err("give a single inequality, e.g. x > 3".into());
    }
    let is_var = |t: &str| t.chars().count() == 1 && t.chars().all(|c| c.is_ascii_alphabetic());
    if is_var(lhs) {
        let v = expr::eval_str(rhs).map_err(|e| format!("I couldn't read '{rhs}' ({e})"))?;
        Ok((lhs.chars().next().unwrap().to_ascii_lowercase(), op, v))
    } else if is_var(rhs) {
        let v = expr::eval_str(lhs).map_err(|e| format!("I couldn't read '{lhs}' ({e})"))?;
        Ok((rhs.chars().next().unwrap().to_ascii_lowercase(), op.flip(), v))
    } else {
        Err("put the letter on one side and a number on the other, e.g. x > 3".into())
    }
}

/// Deterministic sample value for variable `c` at sample index `k`.
fn sample_value(c: char, k: usize) -> f64 {
    let seed = (c as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add((k as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03));
    let mut z = seed ^ (seed >> 31);
    z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z ^= z >> 29;
    let unit = (z >> 11) as f64 / (1u64 << 53) as f64; // [0, 1)
    let magnitude = 0.6 + 2.2 * unit;
    if k >= 4 && (z & 1) == 1 { -magnitude } else { magnitude }
}

fn eval_at(e: &Expr, k: usize) -> Option<f64> {
    expr::eval(e, &|c| Some(sample_value(c, k))).ok().filter(|v| v.is_finite())
}

/// Are two expressions equal for all sampled values of their variables?
pub fn equivalent(a: &Expr, b: &Expr) -> bool {
    let mut compared = 0;
    for k in 0..8 {
        match (eval_at(a, k), eval_at(b, k)) {
            (Some(x), Some(y)) => {
                if (x - y).abs() > 1e-6 * x.abs().max(1.0) {
                    return false;
                }
                compared += 1;
            }
            (None, None) => {}
            _ => return false,
        }
    }
    compared >= 3
}

fn check_alg(reference: &str, forbid: &[String], input: &str) -> Verdict {
    let body = strip_assignment(input);
    let user = match expr::parse(body) {
        Ok(e) => e,
        Err(e) => return Verdict::Invalid(format!("I couldn't read that expression ({e})")),
    };
    let reference = match expr::parse(reference) {
        Ok(e) => e,
        Err(e) => return Verdict::Invalid(format!("internal error in reference answer: {e}")),
    };
    let extra: Vec<char> =
        expr::variables(&user).into_iter().filter(|v| !expr::variables(&reference).contains(v)).collect();
    if !equivalent(&user, &reference) {
        return Verdict::Incorrect(
            extra.first().map(|v| format!("the answer shouldn't contain the letter '{v}'")),
        );
    }
    let n = normalize_text(body);
    if forbid.iter().any(|f| normalize_text(f) == n) {
        return Verdict::Incorrect(Some("that is equivalent, but it isn't in the form asked for".into()));
    }
    Verdict::Correct
}

/// Format a number without trailing noise: 5, 0.625, 1.3333, 3.2e-7.
pub fn fmt_num(v: f64) -> String {
    if !v.is_finite() {
        return format!("{v}");
    }
    if v == 0.0 {
        return "0".into();
    }
    let a = v.abs();
    if !(1e-4..1e9).contains(&a) {
        return format!("{v:.3e}");
    }
    if (v - v.round()).abs() < 1e-9 {
        return format!("{}", v.round() as i64);
    }
    let s = format!("{v:.4}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(s: &str) -> Answer {
        Answer::parse_spec(s).unwrap_or_else(|e| panic!("{s}: {e}"))
    }

    #[test]
    fn numeric_answers_accept_equivalent_forms() {
        let a = spec("num 5/8");
        for ok in ["5/8", "0.625", "10/16", " .625 ", "x = 5/8", "62.5/100"] {
            assert!(a.check(ok).is_correct(), "{ok}");
        }
        assert!(!a.check("0.63").is_correct());
        assert!(matches!(a.check("five eighths"), Verdict::Invalid(_)));
        assert!(matches!(a.check(""), Verdict::Invalid(_)));
    }

    #[test]
    fn numeric_tolerance_and_units() {
        let a = spec("num 3.14159 ~0.006");
        assert!(a.check("3.14").is_correct());
        assert!(a.check("3.142").is_correct());
        assert!(!a.check("3.2").is_correct());
        let pct = spec("num 35");
        assert!(pct.check("35%").is_correct());
        let money = spec("num 1200");
        assert!(money.check("£1,200").is_correct());
        let sf = spec("num 3.2e5");
        assert!(sf.check("3.2 x 10^5").is_correct());
        assert!(sf.check("3.2×10^5").is_correct());
        assert!(sf.check("320000").is_correct());
        let mixed = spec("num 1.5");
        assert!(mixed.check("1 1/2").is_correct());
        assert!(spec("num -2.75").check("-2 3/4").is_correct());
    }

    #[test]
    fn long_input_is_read_in_linear_time() {
        // every 'x' used to copy the rest of the input to look for "10"
        let start = std::time::Instant::now();
        assert!(parse_number(&"x".repeat(100_000)).is_err());
        assert!(start.elapsed() < std::time::Duration::from_secs(2), "{:?}", start.elapsed());
        assert!(spec("num 3.2e5").check("3.2 x 10^5").is_correct());
    }

    #[test]
    fn numeric_nudges() {
        let a = spec("num 0.35");
        assert_eq!(a.check("-0.35"), Verdict::Incorrect(Some("right size, wrong sign".into())));
        assert!(matches!(a.check("35"), Verdict::Incorrect(Some(m)) if m.contains("factor of 100")));
        let b = spec("num 4");
        assert!(matches!(b.check("0.25"), Verdict::Incorrect(Some(m)) if m.contains("upside-down")));
    }

    #[test]
    fn multiple_choice() {
        let a = spec("mc B");
        assert!(a.check("b").is_correct());
        assert!(a.check("(B)").is_correct());
        assert!(!a.check("C").is_correct());
        assert!(matches!(a.check("BC"), Verdict::Invalid(_)));
        assert!(Answer::parse_spec("mc 12").is_err());
    }

    #[test]
    fn text_answers() {
        let a = spec("text Overfitting | over-fitting");
        assert!(a.check("overfitting").is_correct());
        assert!(a.check(" Over-Fitting. ").is_correct());
        assert!(!a.check("underfitting").is_correct());
    }

    #[test]
    fn algebra_equivalence() {
        let a = spec("alg 3x + 6");
        for ok in ["3x+6", "6 + 3x", "3(x+2)", "y = 3*x + 6", "(6x + 12)/2"] {
            assert!(a.check(ok).is_correct(), "{ok}");
        }
        assert!(!a.check("3x + 5").is_correct());
        assert!(!a.check("3y + 6").is_correct());
        assert!(matches!(a.check("3x +"), Verdict::Invalid(_)));

        let simp = Answer::Alg { expr: "3x + 6".into(), forbid: vec!["3(x+2)".into()] };
        assert!(simp.check("3x + 6").is_correct());
        assert!(matches!(simp.check("3 (x + 2)"), Verdict::Incorrect(Some(_))));

        let rearr = spec("alg (y - c)/m");
        assert!(rearr.check("x = (y-c)/m").is_correct());
        assert!(rearr.check("y/m - c/m").is_correct());
        assert!(!rearr.check("(y+c)/m").is_correct());

        let powers = spec("alg x^5");
        assert!(powers.check("x^2 * x^3").is_correct());
        assert!(!powers.check("x^6").is_correct());
    }

    #[test]
    fn inequalities() {
        let a = spec("ineq x > 3");
        assert!(a.check("x>3").is_correct());
        assert!(a.check("3 < x").is_correct());
        assert!(a.check("x > 6/2").is_correct());
        assert!(!a.check("x >= 3").is_correct());
        assert!(!a.check("x < 3").is_correct());
        assert!(!a.check("x > 4").is_correct());
        let b = spec("ineq x <= -2");
        assert!(b.check("x ≤ -2").is_correct());
        assert!(b.check("-2 >= x").is_correct());
        assert!(matches!(b.check("-2"), Verdict::Invalid(_)));
    }

    #[test]
    fn lists_vectors_and_matrices() {
        let a = spec("list 3, -1");
        for ok in ["3, -1", "(3, -1)", "[3 -1]", "3,-1", "6/2, -1"] {
            assert!(a.check(ok).is_correct(), "{ok}");
        }
        assert!(!a.check("3, 1").is_correct());
        assert!(!a.check("3").is_correct());
        let m = spec("list 1, 2, 3, 4");
        assert!(m.check("1, 2; 3, 4").is_correct());
        assert!(m.check("[[1,2],[3,4]]").is_correct());
        let t = spec("list 0.71, 0.71 ~0.01");
        assert!(t.check("0.707, 0.707").is_correct());
    }

    #[test]
    fn vectors() {
        let a = spec("vec 3, -1, 2");
        for ok in ["(3, -1, 2)", "[3, -1, 2]", "3, -1, 2", "v = (6/2, -1, 2)", "(3 -1 2)"] {
            assert!(a.check(ok).is_correct(), "{ok}");
        }
        assert_eq!(a.display(), "(3, -1, 2)");
        assert!(matches!(a.check("(3, -1)"), Verdict::Incorrect(Some(m)) if m.contains("3 components")));
        assert!(matches!(a.check("(-3, 1, -2)"), Verdict::Incorrect(Some(m)) if m.contains("opposite")));
        assert!(matches!(a.check("(6, -2, 4)"), Verdict::Incorrect(Some(m)) if m.contains("2 times as long")));
        assert!(matches!(a.check("(3, 1, 2)"), Verdict::Incorrect(Some(m)) if m.contains("2 of 3")));
        assert!(matches!(a.check("(3, x, 2)"), Verdict::Invalid(_)));
        let unit = spec("vec 0.6, 0.8 ~0.01");
        assert!(unit.check("(0.6, 0.8)").is_correct());
    }

    #[test]
    fn matrices() {
        let a = spec("mat [[1, 2, 3], [4, 5, 6]]");
        assert_eq!(a, spec("mat 1, 2, 3; 4, 5, 6"));
        for ok in ["[[1, 2, 3], [4, 5, 6]]", "[[1,2,3],[4,5,6]]", "1, 2, 3; 4, 5, 6", "[1 2 3; 4 5 6]", "((1, 2, 3), (4, 5, 6))", "A = [[2/2, 2, 3], [4, 5, 6]]", "1 2 3\n4 5 6"] {
            assert!(a.check(ok).is_correct(), "{ok}");
        }
        assert_eq!(a.display(), "[[1, 2, 3], [4, 5, 6]]");
        assert!(matches!(a.check("[[1, 4], [2, 5], [3, 6]]"), Verdict::Incorrect(Some(m)) if m.contains("transpose")));
        assert!(matches!(a.check("[[1, 2], [4, 5]]"), Verdict::Incorrect(Some(m)) if m.contains("2×3") && m.contains("2×2")));
        assert!(matches!(a.check("[[1, 2, 3], [4, 5, 7]]"), Verdict::Incorrect(Some(m)) if m.contains("5 of 6")));
        assert!(matches!(a.check("1, 2, 3, 4, 5, 6"), Verdict::Invalid(_)));
        assert!(matches!(a.check("[[1, 2, 3], [4, 5]]"), Verdict::Invalid(m) if m.contains("same number")));
        assert!(matches!(a.check("[[1, 2], [3, 4]"), Verdict::Invalid(_)));
        assert!(Answer::parse_spec("mat [[1, 2], [3]]").is_err());
        let t = spec("mat 0.71, -0.71; 0.71, 0.71 ~0.01");
        assert!(t.check("[[0.707, -0.707], [0.707, 0.707]]").is_correct());
    }

    #[test]
    fn sets() {
        let a = spec("set {3, 1, 2}");
        for ok in ["{1, 2, 3}", "{3, 2, 1}", "1, 2, 3", "{1, 1, 2, 3, 3}", "S = {4/2, 1, 3}"] {
            assert!(a.check(ok).is_correct(), "{ok}");
        }
        assert_eq!(a.display(), "{1, 2, 3}");
        assert!(matches!(a.check("{1, 2}"), Verdict::Incorrect(Some(m)) if m == "1 element(s) missing"));
        assert!(matches!(a.check("{1, 2, 3, 4}"), Verdict::Incorrect(Some(m)) if m.contains("don't belong")));
        assert!(matches!(a.check("{1, 2, 5}"), Verdict::Incorrect(Some(m)) if m.contains("missing and")));
        assert!(matches!(a.check("{1, two}"), Verdict::Invalid(_)));

        let empty = spec("set {}");
        for ok in ["{}", "{ }", "∅", "empty"] {
            assert!(empty.check(ok).is_correct(), "{ok}");
        }
        assert!(!empty.check("{0}").is_correct());
        assert!(!a.check("{}").is_correct());
    }

    #[test]
    fn intervals() {
        let a = spec("interval [0, 1)");
        for ok in ["[0, 1)", "[0,1)", "[1-1, 2/2)", "0 <= x < 1", "0 ≤ p < 1"] {
            assert!(a.check(ok).is_correct(), "{ok}");
        }
        assert_eq!(a.display(), "[0, 1)");
        assert!(matches!(a.check("[0, 1]"), Verdict::Incorrect(Some(m)) if m.contains("which ends are included")));
        assert!(matches!(a.check("[0, 2)"), Verdict::Incorrect(Some(m)) if m.contains("one endpoint")));
        assert!(matches!(a.check("[2, 3)"), Verdict::Incorrect(None)));
        assert!(matches!(a.check("[1, 0)"), Verdict::Invalid(m) if m.contains("smaller end")));
        assert!(matches!(a.check("[0, 1"), Verdict::Invalid(_)));
        assert!(matches!(a.check("0 to 1"), Verdict::Invalid(_)));

        let ray = spec("interval (-inf, 3]");
        assert_eq!(ray.display(), "(-∞, 3]");
        for ok in ["(-∞, 3]", "(-infinity, 3]", "x <= 3", "3 >= x"] {
            assert!(ray.check(ok).is_correct(), "{ok}");
        }
        assert!(matches!(ray.check("[-inf, 3]"), Verdict::Incorrect(Some(m)) if m.contains("never included")));
        assert!(spec("interval (2, oo)").check("x > 2").is_correct());
        assert!(Answer::parse_spec("interval [0, inf]").is_err());
        assert!(Answer::parse_spec("interval [3, 1]").is_err());
    }

    #[test]
    fn every_answer_accepts_its_own_display() {
        for s in ["num 5/8", "num -3.5", "mc C", "text hello", "alg 2x^2 - 3", "ineq x <= 2.5", "list 1, 2.5, -3", "vec 1, -2", "mat 1, 2; 3, 4", "set {2, -1}", "set {}", "interval (-inf, 2.5]"] {
            let a = spec(s);
            assert!(a.check(&a.display()).is_correct(), "{s} -> {}", a.display());
        }
    }

    #[test]
    fn every_answer_accepts_its_canonical_input() {
        for s in ["num 1/3", "num -3.5", "mc C", "text hello", "alg 2x^2 - 3", "ineq x <= 1/3", "list 1/3, 2.5, -3", "vec 1/3, 0", "mat 1/3, 0; 0, 1/3", "set {1/3, 2/3}", "interval [1/3, inf)"] {
            let a = spec(s);
            assert!(a.check(&a.canonical_input()).is_correct(), "{s} -> {}", a.canonical_input());
        }
    }

    #[test]
    fn number_formatting() {
        assert_eq!(fmt_num(5.0), "5");
        assert_eq!(fmt_num(0.625), "0.625");
        assert_eq!(fmt_num(-1.0 / 3.0), "-0.3333");
        assert_eq!(fmt_num(0.0), "0");
    }
}
