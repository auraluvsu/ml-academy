//! Generated problems: a problem with `G:` lines declares single-letter
//! variables, and `{a}` or `{= a*x + b}` anywhere in its text, steps, answers,
//! hints and solution is replaced by their values. Each practice session
//! draws fresh values, so repeating a lesson means working the problems out
//! again rather than remembering the answers.
//!
//! ```text
//! Q: Solve {a}x + {b} = {c}.
//! G: a = int(2, 9); x = nz(-5, 5); b = int(-9, 9); c = a*x + b
//! A: num {x}
//! V: ({c} - {b}) / {a}
//! ```
//!
//! Generators, evaluated in order (later ones may use earlier variables):
//! `int(lo, hi)` a whole number from lo to hi, `nz(lo, hi)` the same but never
//! zero, `choice(p, q, …)` one of the listed values, or any expression.

use crate::engine::answer::fmt_num;
use crate::engine::expr::{self, Expr};
use crate::engine::rng::Rng;
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Gen {
    Int(i64, i64),
    NonZero(i64, i64),
    Choice(Vec<f64>),
    Expr(Expr),
}

/// A generated problem: its definitions and its lines with placeholders.
#[derive(Debug, Clone, PartialEq)]
pub struct Template {
    pub generators: Generators,
    /// The problem's lines (without `G:`), placeholders still in.
    pub lines: Vec<String>,
}

/// The variables a problem declares, in order.
#[derive(Debug, Clone, PartialEq)]
pub struct Generators(pub Vec<(char, Gen)>);

/// How many times to redraw when a value comes out unusable (division by
/// zero and the like) before giving up on a seed.
const RETRIES: u64 = 50;

impl Generators {
    /// Parse `a = int(2, 9); x = nz(-5, 5); c = a*x + b` (several `G:` lines
    /// are joined with `;`).
    pub fn parse(src: &str) -> Result<Generators, String> {
        let mut out: Vec<(char, Gen)> = Vec::new();
        for item in src.split(';').map(str::trim).filter(|s| !s.is_empty()) {
            let (name, rhs) = item.split_once('=').ok_or_else(|| format!("'{item}' should look like a = int(1, 9)"))?;
            let name = name.trim();
            let var = match name.chars().collect::<Vec<_>>()[..] {
                [c] if c.is_ascii_lowercase() => c,
                _ => return Err(format!("variable '{name}' must be a single lower-case letter")),
            };
            if out.iter().any(|(v, _)| *v == var) {
                return Err(format!("variable '{var}' is defined twice"));
            }
            let rhs = rhs.trim();
            let call = |f: &str| rhs.strip_prefix(f).and_then(|r| r.strip_prefix('(')).and_then(|r| r.strip_suffix(')'));
            let numbers = |args: &str| -> Result<Vec<f64>, String> {
                args.split(',').map(|a| expr::eval_str(a.trim()).map_err(|e| format!("in '{item}': {e}"))).collect()
            };
            let bounds = |args: &str| -> Result<(i64, i64), String> {
                match numbers(args)?[..] {
                    [lo, hi] if lo.fract() == 0.0 && hi.fract() == 0.0 && lo <= hi => Ok((lo as i64, hi as i64)),
                    _ => Err(format!("'{item}' needs two whole numbers, smallest first")),
                }
            };
            let generator = if let Some(args) = call("int") {
                let (lo, hi) = bounds(args)?;
                Gen::Int(lo, hi)
            } else if let Some(args) = call("nz") {
                let (lo, hi) = bounds(args)?;
                if lo == 0 && hi == 0 {
                    return Err(format!("'{item}' has no non-zero values"));
                }
                Gen::NonZero(lo, hi)
            } else if let Some(args) = call("choice") {
                Gen::Choice(numbers(args)?)
            } else {
                let e = expr::parse(rhs).map_err(|e| format!("in '{item}': {e}"))?;
                if let Some(v) = expr::variables(&e).into_iter().find(|v| !out.iter().any(|(d, _)| d == v)) {
                    return Err(format!("in '{item}': '{v}' is used before it is defined"));
                }
                Gen::Expr(e)
            };
            out.push((var, generator));
        }
        if out.is_empty() {
            return Err("G: lines define no variables".into());
        }
        Ok(Generators(out))
    }

    /// Values for every variable for this seed (the same seed always gives
    /// the same values). Draws are repeated if a value comes out infinite or
    /// undefined.
    pub fn sample(&self, seed: u64) -> Result<BTreeMap<char, f64>, String> {
        let mut last_error = String::new();
        for attempt in 0..RETRIES {
            let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(attempt));
            let mut vars = BTreeMap::new();
            let mut ok = true;
            for (name, generator) in &self.0 {
                let int = |rng: &mut Rng, lo: i64, hi: i64| lo + rng.below((hi - lo + 1) as usize) as i64;
                let value = match generator {
                    Gen::Int(lo, hi) => int(&mut rng, *lo, *hi) as f64,
                    Gen::NonZero(lo, hi) => loop {
                        let v = int(&mut rng, *lo, *hi);
                        if v != 0 {
                            break v as f64;
                        }
                    },
                    Gen::Choice(options) => options[rng.below(options.len())],
                    Gen::Expr(e) => expr::eval(e, &|c| vars.get(&c).copied())?,
                };
                if !value.is_finite() {
                    last_error = format!("'{name}' came out as {value}");
                    ok = false;
                    break;
                }
                vars.insert(*name, value);
            }
            if ok {
                return Ok(vars);
            }
        }
        Err(format!("no usable values after {RETRIES} draws ({last_error})"))
    }
}

/// Replace `{a}` with the value of `a` and `{= expr}` with the value of the
/// expression. Any other braces (set answers like `{2, 3}`) are left alone.
pub fn substitute(text: &str, vars: &BTreeMap<char, f64>) -> Result<String, String> {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let Some(close) = after.find('}') else {
            out.push_str(&rest[open..]);
            return Ok(out);
        };
        let inside = &after[..close];
        let mut chars = inside.chars();
        let replacement = match (chars.next(), chars.next()) {
            (Some(c), None) if vars.contains_key(&c) => Some(fmt_num(vars[&c])),
            _ => match inside.trim_start().strip_prefix('=') {
                Some(e) => {
                    let v = expr::parse(e)
                        .and_then(|e| expr::eval(&e, &|c| vars.get(&c).copied()))
                        .map_err(|err| format!("{{{inside}}}: {err}"))?;
                    Some(fmt_num(v))
                }
                None => None,
            },
        };
        match replacement {
            Some(r) => out.push_str(&r),
            None => {
                out.push('{');
                out.push_str(inside);
                out.push('}');
            }
        }
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generators_parse_and_sample_deterministically() {
        let g = Generators::parse("a = int(2, 9); x = nz(-5, 5); b = choice(1, 10, 100); c = a*x + b").unwrap();
        assert_eq!(g.0.len(), 4);
        for seed in 0..200 {
            let v = g.sample(seed).unwrap();
            assert!((2.0..=9.0).contains(&v[&'a']) && v[&'a'].fract() == 0.0);
            assert!(v[&'x'] != 0.0 && (-5.0..=5.0).contains(&v[&'x']));
            assert!([1.0, 10.0, 100.0].contains(&v[&'b']));
            assert_eq!(v[&'c'], v[&'a'] * v[&'x'] + v[&'b']);
            assert_eq!(g.sample(seed).unwrap(), v, "same seed, same values");
        }
        let distinct: std::collections::BTreeSet<i64> = (0..50).map(|s| g.sample(s).unwrap()[&'x'] as i64).collect();
        assert!(distinct.len() >= 8, "values vary between seeds: {distinct:?}");
    }

    #[test]
    fn bad_generators_are_reported() {
        for (src, why) in [
            ("ab = int(1, 2)", "single lower-case letter"),
            ("a = int(3, 1)", "smallest first"),
            ("a = int(1.5, 2)", "whole numbers"),
            ("a = nz(0, 0)", "no non-zero"),
            ("a = b + 1; b = int(1, 2)", "used before"),
            ("a = int(1, 2); a = int(3, 4)", "twice"),
            ("a", "should look like"),
            ("", "no variables"),
        ] {
            let err = Generators::parse(src).unwrap_err();
            assert!(err.contains(why), "{src}: {err}");
        }
    }

    #[test]
    fn unusable_values_are_redrawn() {
        // d is 0 a fifth of the time, which would make q infinite
        let g = Generators::parse("d = int(0, 4); q = 12 / d").unwrap();
        for seed in 0..100 {
            assert!(g.sample(seed).unwrap()[&'q'].is_finite());
        }
        assert!(Generators::parse("d = int(0, 0); q = 1 / d").unwrap().sample(1).is_err());
    }

    #[test]
    fn substitution() {
        let vars: BTreeMap<char, f64> = [('a', 3.0), ('x', -2.0), ('h', 0.5)].into();
        assert_eq!(substitute("Solve {a}x + 1 = {= a*x + 1}", &vars).unwrap(), "Solve 3x + 1 = -5");
        assert_eq!(substitute("set {2, 3} and {x}, {h}", &vars).unwrap(), "set {2, 3} and -2, 0.5");
        assert_eq!(substitute("{q} {} {= 1/2} unclosed {a", &vars).unwrap(), "{q} {} 0.5 unclosed {a");
        assert!(substitute("{= y + 1}", &vars).unwrap_err().contains("unknown variable"));
    }
}
