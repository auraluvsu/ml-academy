//! Key remapping from `settings.json`.
//!
//! ```json
//! "keys": { "alt+s": "f2", "ctrl+d": "pgdn", "ctrl+k": "up" }
//! ```
//!
//! Each entry makes the key on the left act as the key on the right, on every
//! screen and in both front-ends, so screens never need to know about it. The
//! original key keeps working too. A remap of a plain character (`"j":
//! "down"`) is ignored while you are typing an answer, a search or a note, so
//! it can't stop you typing that letter.

use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use std::collections::BTreeMap;

/// Key names understood in `settings.json`, besides single characters and
/// `f1`–`f12`.
const NAMED: &[(&str, KeyCode)] = &[
    ("enter", KeyCode::Enter),
    ("return", KeyCode::Enter),
    ("esc", KeyCode::Esc),
    ("escape", KeyCode::Esc),
    ("tab", KeyCode::Tab),
    ("backtab", KeyCode::BackTab),
    ("space", KeyCode::Char(' ')),
    ("backspace", KeyCode::Backspace),
    ("delete", KeyCode::Delete),
    ("del", KeyCode::Delete),
    ("insert", KeyCode::Insert),
    ("up", KeyCode::Up),
    ("down", KeyCode::Down),
    ("left", KeyCode::Left),
    ("right", KeyCode::Right),
    ("home", KeyCode::Home),
    ("end", KeyCode::End),
    ("pgup", KeyCode::PageUp),
    ("pageup", KeyCode::PageUp),
    ("pgdn", KeyCode::PageDown),
    ("pagedown", KeyCode::PageDown),
    // characters that are awkward to write on their own in JSON or with a `+`
    ("plus", KeyCode::Char('+')),
    ("minus", KeyCode::Char('-')),
];

/// A key with modifiers, normalised so that equal presses compare equal:
/// for characters the case carries Shift, so the Shift flag is dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Key {
    pub code: KeyCode,
    pub modifiers: KeyModifiers,
}

impl Key {
    pub fn of(event: &KeyEvent) -> Key {
        let mut modifiers = event.modifiers & (KeyModifiers::CONTROL | KeyModifiers::ALT | KeyModifiers::SHIFT);
        if matches!(event.code, KeyCode::Char(_)) {
            modifiers.remove(KeyModifiers::SHIFT);
        }
        Key { code: event.code, modifiers }
    }

    pub fn event(self) -> KeyEvent {
        KeyEvent::new(self.code, self.modifiers)
    }

    /// A plain character, with no Ctrl or Alt: something you could be typing.
    pub fn is_typed(self) -> bool {
        matches!(self.code, KeyCode::Char(_)) && self.modifiers.is_empty()
    }
}

/// Parse a key name such as `f2`, `ctrl+d`, `alt+shift+left`, `G` or `?`.
pub fn parse(spec: &str) -> Result<Key, String> {
    let spec = spec.trim();
    if spec.is_empty() {
        return Err("an empty key name".into());
    }
    // a lone "+" is the plus key; otherwise "+" separates modifiers
    let mut parts: Vec<&str> = if spec == "+" { vec!["+"] } else { spec.split('+').map(str::trim).collect() };
    let last = parts.pop().unwrap_or_default();
    let mut modifiers = KeyModifiers::NONE;
    for m in parts {
        modifiers |= match m.to_ascii_lowercase().as_str() {
            "ctrl" | "control" => KeyModifiers::CONTROL,
            "alt" | "option" | "meta" => KeyModifiers::ALT,
            "shift" => KeyModifiers::SHIFT,
            other => return Err(format!("unknown modifier \"{other}\" in \"{spec}\" (use ctrl, alt or shift)")),
        };
    }
    let lower = last.to_ascii_lowercase();
    let mut chars = last.chars();
    let code = if let (Some(c), None) = (chars.next(), chars.clone().next()) {
        KeyCode::Char(c)
    } else if let Some((_, code)) = NAMED.iter().find(|(name, _)| *name == lower) {
        *code
    } else if let Some(n) = lower.strip_prefix('f').and_then(|n| n.parse::<u8>().ok()).filter(|n| (1..=12).contains(n)) {
        KeyCode::F(n)
    } else {
        return Err(format!("unknown key \"{last}\" in \"{spec}\""));
    };
    // shift+g means G
    let code = match code {
        KeyCode::Char(c) if modifiers.contains(KeyModifiers::SHIFT) => {
            modifiers.remove(KeyModifiers::SHIFT);
            KeyCode::Char(c.to_uppercase().next().unwrap_or(c))
        }
        other => other,
    };
    Ok(Key::of(&KeyEvent::new(code, modifiers)))
}

/// How a key is written in the help: `Ctrl+D`, `F2`, `PgDn`, `G`.
pub fn name(key: Key) -> String {
    let mut out = String::new();
    for (flag, label) in [(KeyModifiers::CONTROL, "Ctrl+"), (KeyModifiers::ALT, "Alt+"), (KeyModifiers::SHIFT, "Shift+")] {
        if key.modifiers.contains(flag) {
            out.push_str(label);
        }
    }
    out.push_str(&match key.code {
        KeyCode::Char(' ') => "Space".into(),
        KeyCode::Char(c) => c.to_string(),
        KeyCode::F(n) => format!("F{n}"),
        KeyCode::Enter => "Enter".into(),
        KeyCode::Esc => "Esc".into(),
        KeyCode::Tab => "Tab".into(),
        KeyCode::BackTab => "Shift+Tab".into(),
        KeyCode::Backspace => "Backspace".into(),
        KeyCode::Delete => "Delete".into(),
        KeyCode::Insert => "Insert".into(),
        KeyCode::Up => "↑".into(),
        KeyCode::Down => "↓".into(),
        KeyCode::Left => "←".into(),
        KeyCode::Right => "→".into(),
        KeyCode::Home => "Home".into(),
        KeyCode::End => "End".into(),
        KeyCode::PageUp => "PgUp".into(),
        KeyCode::PageDown => "PgDn".into(),
        other => format!("{other:?}"),
    });
    out
}

/// The remaps from the settings, ready to apply.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Keymap {
    /// (key pressed, key it acts as), each pressed key once.
    map: Vec<(Key, Key)>,
    /// Entries that couldn't be understood, to show the learner.
    pub problems: Vec<String>,
}

impl Keymap {
    pub fn from_settings(keys: &BTreeMap<String, String>) -> Keymap {
        let mut keymap = Keymap::default();
        for (from, to) in keys {
            match (parse(from), parse(to)) {
                (Ok(f), Ok(t)) if f == t => {}
                (Ok(f), Ok(t)) => match keymap.map.iter_mut().find(|(k, _)| *k == f) {
                    // "G" and "shift+g" are the same key: the later entry wins
                    Some(entry) => entry.1 = t,
                    None => keymap.map.push((f, t)),
                },
                (Err(e), _) | (_, Err(e)) => keymap.problems.push(format!("\"{from}\": \"{to}\" — {e}")),
            }
        }
        keymap
    }

    /// The key a press acts as. `typing` says whether the screen is taking
    /// text, in which case plain characters are never remapped.
    pub fn apply(&self, event: KeyEvent, typing: bool) -> KeyEvent {
        let key = Key::of(&event);
        if typing && key.is_typed() {
            return event;
        }
        match self.map.iter().find(|(from, _)| *from == key).map(|(_, to)| to) {
            Some(to) => KeyEvent { kind: event.kind, state: event.state, ..to.event() },
            None => event,
        }
    }

    /// (key pressed, key it acts as), for the help.
    pub fn entries(&self) -> impl Iterator<Item = (Key, Key)> + '_ {
        self.map.iter().copied()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn k(code: KeyCode, modifiers: KeyModifiers) -> Key {
        Key { code, modifiers }
    }

    #[test]
    fn key_names_parse() {
        let none = KeyModifiers::NONE;
        assert_eq!(parse("f2"), Ok(k(KeyCode::F(2), none)));
        assert_eq!(parse("F12"), Ok(k(KeyCode::F(12), none)));
        assert_eq!(parse("ctrl+d"), Ok(k(KeyCode::Char('d'), KeyModifiers::CONTROL)));
        assert_eq!(parse(" Ctrl + Alt + Left "), Ok(k(KeyCode::Left, KeyModifiers::CONTROL | KeyModifiers::ALT)));
        assert_eq!(parse("shift+g"), Ok(k(KeyCode::Char('G'), none)));
        assert_eq!(parse("G"), Ok(k(KeyCode::Char('G'), none)));
        assert_eq!(parse("?"), Ok(k(KeyCode::Char('?'), none)));
        assert_eq!(parse("+"), Ok(k(KeyCode::Char('+'), none)));
        assert_eq!(parse("ctrl+plus"), Ok(k(KeyCode::Char('+'), KeyModifiers::CONTROL)));
        assert_eq!(parse("PageDown"), parse("pgdn"));
        assert_eq!(parse("space"), Ok(k(KeyCode::Char(' '), none)));
        assert_eq!(parse("shift+tab"), Ok(k(KeyCode::Tab, KeyModifiers::SHIFT)));
        for bad in ["", "f13", "f0", "hyper+x", "ctrl+", "banana"] {
            assert!(parse(bad).is_err(), "{bad:?} should not parse");
        }
    }

    #[test]
    fn names_read_back() {
        for spec in ["ctrl+d", "f2", "pgdn", "alt+left", "G", "space", "ctrl+shift+up"] {
            let key = parse(spec).unwrap();
            assert_eq!(parse(&name(key).replace('↑', "up").replace('←', "left")), Ok(key), "{spec}");
        }
        assert_eq!(name(parse("ctrl+d").unwrap()), "Ctrl+d");
        assert_eq!(name(parse("pgdn").unwrap()), "PgDn");
    }

    #[test]
    fn remaps_apply_except_to_typed_letters_while_typing() {
        let keys: BTreeMap<String, String> = [("alt+s", "f2"), ("j", "down"), ("ctrl+d", "pgdn"), ("x", "nonsense"), ("q", "q")]
            .into_iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect();
        let map = Keymap::from_settings(&keys);
        assert_eq!(map.problems.len(), 1);
        assert!(map.problems[0].contains("nonsense"));
        assert_eq!(map.entries().count(), 3, "a key mapped to itself is dropped");

        let press = |code, m| KeyEvent::new(code, m);
        let alt_s = press(KeyCode::Char('s'), KeyModifiers::ALT);
        assert_eq!(map.apply(alt_s, true).code, KeyCode::F(2), "modified keys remap even while typing");
        assert_eq!(map.apply(alt_s, true).modifiers, KeyModifiers::NONE);
        let j = press(KeyCode::Char('j'), KeyModifiers::NONE);
        assert_eq!(map.apply(j, false).code, KeyCode::Down);
        assert_eq!(map.apply(j, true), j, "j stays j in an answer box");
        // Shift is carried by the character's case
        let shift_j = press(KeyCode::Char('J'), KeyModifiers::SHIFT);
        assert_eq!(map.apply(shift_j, false), shift_j);
        let other = press(KeyCode::Char('z'), KeyModifiers::NONE);
        assert_eq!(map.apply(other, false), other);
    }
}
