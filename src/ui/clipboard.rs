//! Copying to the system clipboard. Each front-end installs its own way of
//! doing it: the window app talks to the operating system, the terminal app
//! asks the terminal (OSC 52, which most modern terminals pass on to the
//! clipboard). Pasting arrives as an event instead (see `App::paste`).

use std::cell::RefCell;
use std::io::Write;

type Backend = Box<dyn FnMut(&str) -> Result<(), String>>;

thread_local! {
    static BACKEND: RefCell<Option<Backend>> = const { RefCell::new(None) };
}

/// Use `backend` for copies made on this thread (the UI thread).
pub fn set_backend(backend: impl FnMut(&str) -> Result<(), String> + 'static) {
    BACKEND.with(|b| *b.borrow_mut() = Some(Box::new(backend)));
}

/// Copy `text`, through the installed backend or, if none, the terminal.
pub fn copy(text: &str) -> Result<(), String> {
    BACKEND.with(|b| match b.borrow_mut().as_mut() {
        Some(backend) => backend(text),
        None => osc52(text),
    })
}

/// Ask the terminal to put `text` on the clipboard.
fn osc52(text: &str) -> Result<(), String> {
    let mut out = std::io::stdout();
    write!(out, "\x1b]52;c;{}\x07", base64(text.as_bytes())).and_then(|_| out.flush()).map_err(|e| e.to_string())
}

/// Standard base64 with padding.
pub fn base64(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// Turn pasted text into something a one-line input box can take: line
/// breaks and tabs become spaces and other control characters are dropped.
pub fn single_line(text: &str) -> String {
    let joined: String =
        text.chars().map(|c| if c == '\n' || c == '\r' || c == '\t' { ' ' } else { c }).filter(|c| !c.is_control()).collect();
    joined.split(' ').filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_the_standard() {
        for (raw, encoded) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foobar", "Zm9vYmFy"),
            ("√2 ≈ 1.414", "4oiaMiDiiYggMS40MTQ="),
        ] {
            assert_eq!(base64(raw.as_bytes()), encoded, "{raw}");
        }
    }

    #[test]
    fn pasted_text_becomes_one_line() {
        assert_eq!(single_line("  3x +\r\n 6\t"), "3x + 6");
        assert_eq!(single_line("a\u{0}b\u{1b}[31mc"), "ab[31mc");
    }

    #[test]
    fn copies_go_to_the_installed_backend() {
        let copied = std::rc::Rc::new(RefCell::new(Vec::new()));
        let sink = copied.clone();
        set_backend(move |t| {
            sink.borrow_mut().push(t.to_string());
            Ok(())
        });
        copy("hello").unwrap();
        assert_eq!(*copied.borrow(), vec!["hello".to_string()]);
        set_backend(|_| Err("no clipboard here".into()));
        assert_eq!(copy("x").unwrap_err(), "no clipboard here");
    }
}
