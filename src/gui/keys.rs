//! Keyboard translation: window key presses become the same key events the
//! terminal front-end produces, so every screen keeps its controls.

use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use winit::keyboard::{Key, ModifiersState, NamedKey};

/// Window-level shortcuts that never reach the course screens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shortcut {
    ZoomIn,
    ZoomOut,
    ZoomReset,
    ToggleFullscreen,
    /// Ctrl+V (or Ctrl+Shift+V): paste from the system clipboard.
    Paste,
}

/// Is this key press one of the window's own shortcuts?
pub fn shortcut(key: &Key, mods: ModifiersState) -> Option<Shortcut> {
    if let Key::Named(NamedKey::F11) = key {
        return Some(Shortcut::ToggleFullscreen);
    }
    if !mods.control_key() || mods.alt_key() {
        return None;
    }
    match key {
        Key::Character(s) => match s.as_str() {
            "=" | "+" => Some(Shortcut::ZoomIn),
            "-" | "_" => Some(Shortcut::ZoomOut),
            "0" => Some(Shortcut::ZoomReset),
            "v" | "V" => Some(Shortcut::Paste),
            _ => None,
        },
        _ => None,
    }
}

/// Translate a key press. `text` is the text the press would type, if any.
pub fn translate(key: &Key, text: Option<&str>, mods: ModifiersState) -> Option<KeyEvent> {
    let mut modifiers = KeyModifiers::NONE;
    if mods.shift_key() {
        modifiers |= KeyModifiers::SHIFT;
    }
    // AltGr arrives as Ctrl+Alt on Windows and types ordinary characters.
    let ctrl = mods.control_key() && !mods.alt_key();
    if ctrl {
        modifiers |= KeyModifiers::CONTROL;
    }

    let code = match key {
        Key::Named(named) => match named {
            NamedKey::Enter => KeyCode::Enter,
            NamedKey::Escape => KeyCode::Esc,
            NamedKey::Tab => KeyCode::Tab,
            NamedKey::Backspace => KeyCode::Backspace,
            NamedKey::Delete => KeyCode::Delete,
            NamedKey::ArrowUp => KeyCode::Up,
            NamedKey::ArrowDown => KeyCode::Down,
            NamedKey::ArrowLeft => KeyCode::Left,
            NamedKey::ArrowRight => KeyCode::Right,
            NamedKey::PageUp => KeyCode::PageUp,
            NamedKey::PageDown => KeyCode::PageDown,
            NamedKey::Home => KeyCode::Home,
            NamedKey::End => KeyCode::End,
            NamedKey::Space => KeyCode::Char(' '),
            NamedKey::F1 => KeyCode::F(1),
            NamedKey::F2 => KeyCode::F(2),
            NamedKey::F3 => KeyCode::F(3),
            NamedKey::F4 => KeyCode::F(4),
            NamedKey::F5 => KeyCode::F(5),
            NamedKey::F6 => KeyCode::F(6),
            NamedKey::F7 => KeyCode::F(7),
            NamedKey::F8 => KeyCode::F(8),
            NamedKey::F9 => KeyCode::F(9),
            NamedKey::F10 => KeyCode::F(10),
            NamedKey::F12 => KeyCode::F(12),
            _ => return None,
        },
        Key::Character(s) => {
            if ctrl {
                // Ctrl+C, Ctrl+N, Ctrl+U, Ctrl+S: report the plain letter.
                KeyCode::Char(s.chars().next()?.to_ascii_lowercase())
            } else {
                // Prefer the text actually typed (it respects Shift, AltGr
                // and the keyboard layout) over the key's label.
                let typed = text.unwrap_or(s.as_str());
                let c = typed.chars().next()?;
                if c.is_control() {
                    return None;
                }
                // A typed character already includes the effect of Shift.
                return Some(KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE));
            }
        }
        _ => return None,
    };
    Some(KeyEvent::new(code, modifiers))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ch(s: &str) -> Key {
        Key::Character(s.into())
    }

    const NONE: ModifiersState = ModifiersState::empty();

    #[test]
    fn navigation_keys_match_the_terminal() {
        let cases = [
            (NamedKey::Enter, KeyCode::Enter),
            (NamedKey::Escape, KeyCode::Esc),
            (NamedKey::Tab, KeyCode::Tab),
            (NamedKey::Backspace, KeyCode::Backspace),
            (NamedKey::ArrowUp, KeyCode::Up),
            (NamedKey::ArrowDown, KeyCode::Down),
            (NamedKey::ArrowLeft, KeyCode::Left),
            (NamedKey::ArrowRight, KeyCode::Right),
            (NamedKey::PageUp, KeyCode::PageUp),
            (NamedKey::PageDown, KeyCode::PageDown),
            (NamedKey::Home, KeyCode::Home),
            (NamedKey::End, KeyCode::End),
            (NamedKey::F2, KeyCode::F(2)),
            (NamedKey::Space, KeyCode::Char(' ')),
        ];
        for (named, code) in cases {
            assert_eq!(translate(&Key::Named(named), None, NONE), Some(KeyEvent::new(code, KeyModifiers::NONE)));
        }
        assert_eq!(translate(&Key::Named(NamedKey::CapsLock), None, NONE), None);
    }

    #[test]
    fn typed_text_wins_over_key_labels() {
        assert_eq!(translate(&ch("p"), Some("p"), NONE), Some(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::NONE)));
        // Shift+g types "G" (jump to the end of a lesson)
        assert_eq!(
            translate(&ch("G"), Some("G"), ModifiersState::SHIFT),
            Some(KeyEvent::new(KeyCode::Char('G'), KeyModifiers::NONE))
        );
        // symbols needed for answers
        for s in ["^", "/", "(", ")", "*", "<", ">", "=", ".", "-", "?", "5"] {
            assert_eq!(translate(&ch(s), Some(s), NONE).unwrap().code, KeyCode::Char(s.chars().next().unwrap()));
        }
        // AltGr combinations (Ctrl+Alt) still type their character
        let altgr = ModifiersState::CONTROL | ModifiersState::ALT;
        assert_eq!(translate(&ch("2"), Some("²"), altgr), Some(KeyEvent::new(KeyCode::Char('²'), KeyModifiers::NONE)));
    }

    #[test]
    fn control_combinations_and_shifted_arrows() {
        let ctrl = ModifiersState::CONTROL;
        assert_eq!(translate(&ch("c"), None, ctrl), Some(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL)));
        assert_eq!(translate(&ch("N"), Some("\u{e}"), ctrl), Some(KeyEvent::new(KeyCode::Char('n'), KeyModifiers::CONTROL)));
        assert_eq!(
            translate(&Key::Named(NamedKey::ArrowRight), None, ModifiersState::SHIFT),
            Some(KeyEvent::new(KeyCode::Right, KeyModifiers::SHIFT))
        );
        // a control character with no Ctrl held is not text
        assert_eq!(translate(&ch("\u{8}"), Some("\u{8}"), NONE), None);
    }

    #[test]
    fn window_shortcuts() {
        let ctrl = ModifiersState::CONTROL;
        assert_eq!(shortcut(&ch("="), ctrl), Some(Shortcut::ZoomIn));
        assert_eq!(shortcut(&ch("+"), ctrl | ModifiersState::SHIFT), Some(Shortcut::ZoomIn));
        assert_eq!(shortcut(&ch("-"), ctrl), Some(Shortcut::ZoomOut));
        assert_eq!(shortcut(&ch("0"), ctrl), Some(Shortcut::ZoomReset));
        assert_eq!(shortcut(&ch("v"), ctrl), Some(Shortcut::Paste));
        assert_eq!(shortcut(&ch("V"), ctrl | ModifiersState::SHIFT), Some(Shortcut::Paste));
        assert_eq!(shortcut(&ch("v"), NONE), None, "a plain v is typed");
        assert_eq!(shortcut(&Key::Named(NamedKey::F11), NONE), Some(Shortcut::ToggleFullscreen));
        assert_eq!(shortcut(&ch("-"), NONE), None, "a plain minus is just text");
        assert_eq!(shortcut(&ch("c"), ctrl), None);
    }
}
