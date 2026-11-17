//! A small recursive-descent expression parser and evaluator.
//!
//! Supports numbers (including scientific notation), single-letter variables,
//! `+ - * / ^`, parentheses, implicit multiplication (`3x`, `2(x+1)`, `xy`),
//! common functions and the constants `pi` and `e`. It powers answer checking
//! (so `5/8`, `0.625` and `10/16` are all the same answer) and the `V:` verify
//! lines in the lesson files, which let the test-suite recompute every numeric
//! answer in the course independently.

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Num(f64),
    Var(char),
    Neg(Box<Expr>),
    Bin(char, Box<Expr>, Box<Expr>),
    Call(&'static str, Vec<Expr>),
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Name(&'static str),
    Var(char),
    Op(char),
    LParen,
    RParen,
    Comma,
}

/// Known function names with their arity (0 = constant).
const NAMES: &[(&str, usize)] = &[
    ("sigmoid", 1),
    ("sqrt", 1),
    ("cbrt", 1),
    ("sind", 1),
    ("cosd", 1),
    ("tand", 1),
    ("asin", 1),
    ("acos", 1),
    ("atan", 1),
    ("tanh", 1),
    ("relu", 1),
    ("log2", 1),
    ("sin", 1),
    ("cos", 1),
    ("tan", 1),
    ("exp", 1),
    ("abs", 1),
    ("log", 1),
    ("min", 2),
    ("max", 2),
    ("deg", 1),
    ("rad", 1),
    ("ln", 1),
    ("pi", 0),
    ("e", 0),
];

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        match c {
            ' ' | '\t' | '\u{a0}' => i += 1,
            '0'..='9' | '.' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                    i += 1;
                }
                // scientific notation: 3.2e5, 3.2E-5 (but not "2e" or "2e^x")
                if i < chars.len() && (chars[i] == 'e' || chars[i] == 'E') {
                    let mut j = i + 1;
                    if j < chars.len() && (chars[j] == '+' || chars[j] == '-') {
                        j += 1;
                    }
                    if j < chars.len() && chars[j].is_ascii_digit() {
                        while j < chars.len() && chars[j].is_ascii_digit() {
                            j += 1;
                        }
                        i = j;
                    }
                }
                let text: String = chars[start..i].iter().collect();
                let v: f64 = text
                    .parse()
                    .map_err(|_| format!("I can't read the number '{text}'"))?;
                out.push(Tok::Num(v));
            }
            '+' => {
                out.push(Tok::Op('+'));
                i += 1
            }
            '-' | '\u{2212}' | '\u{2013}' => {
                out.push(Tok::Op('-'));
                i += 1
            }
            '*' | '\u{d7}' | '\u{b7}' | '\u{22c5}' => {
                out.push(Tok::Op('*'));
                i += 1
            }
            '/' | '\u{f7}' => {
                out.push(Tok::Op('/'));
                i += 1
            }
            '^' => {
                out.push(Tok::Op('^'));
                i += 1
            }
            '\u{b2}' => {
                out.push(Tok::Op('^'));
                out.push(Tok::Num(2.0));
                i += 1
            }
            '\u{b3}' => {
                out.push(Tok::Op('^'));
                out.push(Tok::Num(3.0));
                i += 1
            }
            '\u{221a}' => {
                out.push(Tok::Name("sqrt"));
                i += 1
            }
            '\u{3c0}' => {
                out.push(Tok::Name("pi"));
                i += 1
            }
            '(' | '[' => {
                out.push(Tok::LParen);
                i += 1
            }
            ')' | ']' => {
                out.push(Tok::RParen);
                i += 1
            }
            ',' => {
                out.push(Tok::Comma);
                i += 1
            }
            c if c.is_ascii_alphabetic() => {
                // Greedily match a known name, otherwise a one-letter variable.
                // (only as far ahead as the longest name, so a long run of
                // letters is still tokenised in linear time)
                let longest = NAMES.iter().map(|(n, _)| n.len()).max().unwrap_or(0);
                let rest: String = chars[i..]
                    .iter()
                    .take(longest)
                    .take_while(|c| c.is_ascii_alphanumeric())
                    .collect::<String>()
                    .to_ascii_lowercase();
                if let Some((name, _)) = NAMES.iter().find(|(n, _)| rest.starts_with(n)) {
                    out.push(Tok::Name(name));
                    i += name.len();
                } else {
                    out.push(Tok::Var(c.to_ascii_lowercase()));
                    i += 1;
                }
            }
            other => return Err(format!("I don't understand the symbol '{other}'")),
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        self.pos += 1;
        t
    }

    fn expr(&mut self) -> Result<Expr, String> {
        let mut lhs = self.term()?;
        while let Some(Tok::Op(c)) = self.peek().cloned() {
            if c == '+' || c == '-' {
                self.pos += 1;
                let rhs = self.term()?;
                lhs = Expr::Bin(c, Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn term(&mut self) -> Result<Expr, String> {
        let mut lhs = self.unary()?;
        loop {
            match self.peek().cloned() {
                Some(Tok::Op(c)) if c == '*' || c == '/' => {
                    self.pos += 1;
                    let rhs = self.unary()?;
                    lhs = Expr::Bin(c, Box::new(lhs), Box::new(rhs));
                }
                // implicit multiplication: 3x, 2(x+1), x y, (a)(b), 2sqrt(3)
                Some(Tok::Var(_)) | Some(Tok::Name(_)) | Some(Tok::LParen) => {
                    let rhs = self.power()?;
                    lhs = Expr::Bin('*', Box::new(lhs), Box::new(rhs));
                }
                Some(Tok::Num(_)) => {
                    return Err("two numbers next to each other — did you miss an operator?".into());
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn unary(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some(Tok::Op('-')) => {
                self.pos += 1;
                Ok(Expr::Neg(Box::new(self.unary()?)))
            }
            Some(Tok::Op('+')) => {
                self.pos += 1;
                self.unary()
            }
            _ => self.power(),
        }
    }

    fn power(&mut self) -> Result<Expr, String> {
        let base = self.primary()?;
        if let Some(Tok::Op('^')) = self.peek() {
            self.pos += 1;
            let exp = self.unary()?; // right associative, allows 2^-1
            return Ok(Expr::Bin('^', Box::new(base), Box::new(exp)));
        }
        Ok(base)
    }

    fn primary(&mut self) -> Result<Expr, String> {
        match self.next() {
            Some(Tok::Num(v)) => Ok(Expr::Num(v)),
            Some(Tok::Var(c)) => Ok(Expr::Var(c)),
            Some(Tok::LParen) => {
                let e = self.expr()?;
                match self.next() {
                    Some(Tok::RParen) => Ok(e),
                    _ => Err("missing a closing bracket ')'".into()),
                }
            }
            Some(Tok::Name(name)) => {
                let arity = NAMES.iter().find(|(n, _)| *n == name).map(|x| x.1).unwrap_or(0);
                if arity == 0 {
                    return Ok(Expr::Call(name, vec![]));
                }
                if let Some(Tok::LParen) = self.peek() {
                    self.pos += 1;
                    let mut args = vec![self.expr()?];
                    while let Some(Tok::Comma) = self.peek() {
                        self.pos += 1;
                        args.push(self.expr()?);
                    }
                    match self.next() {
                        Some(Tok::RParen) => {}
                        _ => return Err(format!("missing ')' after {name}(")),
                    }
                    if args.len() != arity {
                        return Err(format!("{name} takes {arity} argument(s)"));
                    }
                    Ok(Expr::Call(name, args))
                } else if arity == 1 {
                    // allow "sqrt 2" / "√2"
                    let arg = self.power()?;
                    Ok(Expr::Call(name, vec![arg]))
                } else {
                    Err(format!("{name} needs brackets, e.g. {name}(a, b)"))
                }
            }
            Some(Tok::Op(c)) => Err(format!("unexpected '{c}'")),
            Some(Tok::RParen) => Err("unexpected ')'".into()),
            Some(Tok::Comma) => Err("unexpected ','".into()),
            None => Err("the expression ends too early".into()),
        }
    }
}

/// Parse a string into an expression tree.
pub fn parse(src: &str) -> Result<Expr, String> {
    let toks = tokenize(src)?;
    if toks.is_empty() {
        return Err("nothing to evaluate".into());
    }
    let mut p = Parser { toks, pos: 0 };
    let e = p.expr()?;
    if p.pos < p.toks.len() {
        return Err(match &p.toks[p.pos] {
            Tok::RParen => "there is an extra ')'".to_string(),
            Tok::Comma => "unexpected ','".to_string(),
            _ => "I couldn't read the end of that expression".to_string(),
        });
    }
    Ok(e)
}

/// Evaluate an expression. `vars` supplies values for variables.
pub fn eval(e: &Expr, vars: &dyn Fn(char) -> Option<f64>) -> Result<f64, String> {
    Ok(match e {
        Expr::Num(v) => *v,
        Expr::Var(c) => vars(*c).ok_or_else(|| format!("unknown variable '{c}'"))?,
        Expr::Neg(a) => -eval(a, vars)?,
        Expr::Bin(op, a, b) => {
            let (x, y) = (eval(a, vars)?, eval(b, vars)?);
            match op {
                '+' => x + y,
                '-' => x - y,
                '*' => x * y,
                '/' => x / y,
                '^' => x.powf(y),
                _ => return Err(format!("unknown operator '{op}'")),
            }
        }
        Expr::Call(name, args) => {
            let a: Vec<f64> = args.iter().map(|x| eval(x, vars)).collect::<Result<_, _>>()?;
            match *name {
                "pi" => std::f64::consts::PI,
                "e" => std::f64::consts::E,
                "sqrt" => a[0].sqrt(),
                "cbrt" => a[0].cbrt(),
                "sin" => a[0].sin(),
                "cos" => a[0].cos(),
                "tan" => a[0].tan(),
                "sind" => a[0].to_radians().sin(),
                "cosd" => a[0].to_radians().cos(),
                "tand" => a[0].to_radians().tan(),
                "asin" => a[0].asin(),
                "acos" => a[0].acos(),
                "atan" => a[0].atan(),
                "deg" => a[0].to_degrees(),
                "rad" => a[0].to_radians(),
                "tanh" => a[0].tanh(),
                "relu" => a[0].max(0.0),
                "sigmoid" => 1.0 / (1.0 + (-a[0]).exp()),
                "exp" => a[0].exp(),
                "ln" => a[0].ln(),
                "log" => a[0].log10(),
                "log2" => a[0].log2(),
                "abs" => a[0].abs(),
                "min" => a[0].min(a[1]),
                "max" => a[0].max(a[1]),
                _ => return Err(format!("unknown function '{name}'")),
            }
        }
    })
}

/// Evaluate a purely numeric expression (no variables allowed).
pub fn eval_str(src: &str) -> Result<f64, String> {
    let e = parse(src)?;
    eval(&e, &|c| {
        let _ = c;
        None
    })
}

/// The set of variables used in an expression, sorted.
pub fn variables(e: &Expr) -> Vec<char> {
    fn walk(e: &Expr, out: &mut Vec<char>) {
        match e {
            Expr::Var(c) => {
                if !out.contains(c) {
                    out.push(*c)
                }
            }
            Expr::Neg(a) => walk(a, out),
            Expr::Bin(_, a, b) => {
                walk(a, out);
                walk(b, out)
            }
            Expr::Call(_, args) => args.iter().for_each(|a| walk(a, out)),
            Expr::Num(_) => {}
        }
    }
    let mut out = Vec::new();
    walk(e, &mut out);
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(s: &str) -> f64 {
        eval_str(s).unwrap_or_else(|e| panic!("{s}: {e}"))
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn arithmetic_and_precedence() {
        assert!(close(ev("1 + 2 * 3"), 7.0));
        assert!(close(ev("(1 + 2) * 3"), 9.0));
        assert!(close(ev("3/8 + 1/4"), 0.625));
        assert!(close(ev("2^3^2"), 512.0));
        assert!(close(ev("-2^2"), -4.0));
        assert!(close(ev("(-2)^2"), 4.0));
        assert!(close(ev("2^-1"), 0.5));
        assert!(close(ev("10 - 4 - 3"), 3.0));
        assert!(close(ev("100 / 10 / 2"), 5.0));
    }

    #[test]
    fn scientific_notation_and_constants() {
        assert!(close(ev("3.2e5"), 320000.0));
        assert!(close(ev("4.5E-3"), 0.0045));
        assert!(close(ev("2e"), 2.0 * std::f64::consts::E));
        assert!(close(ev("e^2"), std::f64::consts::E.powi(2)));
        assert!(close(ev("2pi"), 2.0 * std::f64::consts::PI));
        assert!(close(ev("3.2 × 10^5"), 320000.0));
    }

    #[test]
    fn functions() {
        assert!(close(ev("sqrt(16)"), 4.0));
        assert!(close(ev("√9"), 3.0));
        assert!(close(ev("2sqrt(9)"), 6.0));
        assert!(close(ev("sind(30)"), 0.5));
        assert!(close(ev("cosd(60)"), 0.5));
        assert!(close(ev("ln(e^3)"), 3.0));
        assert!(close(ev("log(1000)"), 3.0));
        assert!(close(ev("log2(8)"), 3.0));
        assert!(close(ev("sigmoid(0)"), 0.5));
        assert!(close(ev("relu(-3) + relu(2)"), 2.0));
        assert!(close(ev("max(2, 7) - min(2, 7)"), 5.0));
        assert!(close(ev("5²"), 25.0));
    }

    #[test]
    fn variables_and_implicit_multiplication() {
        let e = parse("3x^2 + 2(x + 1) - xy").unwrap();
        let v = eval(&e, &|c| match c {
            'x' => Some(2.0),
            'y' => Some(5.0),
            _ => None,
        })
        .unwrap();
        assert!(close(v, 12.0 + 6.0 - 10.0));
        assert_eq!(variables(&e), vec!['x', 'y']);
    }

    #[test]
    fn errors_are_reported() {
        assert!(eval_str("").is_err());
        assert!(eval_str("2 +").is_err());
        assert!(eval_str("(2 + 3").is_err());
        assert!(eval_str("2 + 3)").is_err());
        assert!(eval_str("2 3").is_err());
        assert!(eval_str("x + 1").is_err());
        assert!(eval_str("3 $ 4").is_err());
    }
}
