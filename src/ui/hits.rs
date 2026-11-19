//! What a mouse click on each part of the screen does.
//!
//! While a frame is drawn, screens mark their clickable regions here: a list
//! row opens its lesson, a lab control is selected or nudged, a plot takes a
//! position. `App::on_mouse` looks up the region under a click in the frame
//! on screen. Most regions act through key presses the screen already
//! understands, so a click can never do anything a key couldn't.

use super::Action;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Position, Rect};
use std::cell::RefCell;

#[derive(Debug, Clone, PartialEq)]
pub enum Click {
    /// Press these keys, in order.
    Keys(Vec<KeyEvent>),
    /// Do this directly (open a lesson, a lab, an exam...).
    Do(Action),
    /// Select a lab's control `index`, then press `keys` (←/→ to change it).
    Control { index: usize, keys: Vec<KeyEvent> },
    /// A lab plot spanning `rect` with these world ranges: the click is
    /// passed to the lab as a position.
    Plot { rect: Rect, xr: (f64, f64), yr: (f64, f64) },
}

thread_local! {
    static HITS: RefCell<Vec<(Rect, Click)>> = const { RefCell::new(Vec::new()) };
}

pub fn begin_frame() {
    HITS.with(|h| h.borrow_mut().clear());
}

/// Make `rect` clickable. Regions marked later sit on top.
pub fn add(rect: Rect, click: Click) {
    if rect.width > 0 && rect.height > 0 {
        HITS.with(|h| h.borrow_mut().push((rect, click)));
    }
}

/// What a click at a cell does, if anything.
pub fn at(column: u16, row: u16) -> Option<Click> {
    HITS.with(|h| h.borrow().iter().rev().find(|(r, _)| r.contains(Position::new(column, row))).map(|(_, c)| c.clone()))
}

/// The keys that move a selection from `from` to `to` in a list moved with
/// ↑/↓ (without wrapping round).
pub fn steps(from: usize, to: usize) -> Vec<KeyEvent> {
    let key = KeyEvent::from(if to > from { KeyCode::Down } else { KeyCode::Up });
    vec![key; from.abs_diff(to)]
}

/// Mark the visible rows of a list drawn in `area` (inside any border),
/// scrolled to `offset`, whose items are `heights` lines tall.
pub fn list_rows(area: Rect, offset: usize, heights: impl IntoIterator<Item = usize>, click: impl Fn(usize) -> Click) {
    let mut y = area.y;
    for (i, h) in heights.into_iter().enumerate().skip(offset) {
        if y >= area.bottom() {
            break;
        }
        let h = (h as u16).min(area.bottom() - y);
        add(Rect::new(area.x, y, area.width, h), click(i));
        y += h;
    }
}

/// A position inside a plot, in its world coordinates (the centre of the
/// clicked cell).
pub fn world(rect: Rect, xr: (f64, f64), yr: (f64, f64), column: u16, row: u16) -> (f64, f64) {
    let fx = (column.saturating_sub(rect.x) as f64 + 0.5) / rect.width.max(1) as f64;
    let fy = (row.saturating_sub(rect.y) as f64 + 0.5) / rect.height.max(1) as f64;
    (xr.0 + fx * (xr.1 - xr.0), yr.1 - fy * (yr.1 - yr.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_topmost_region_wins_and_frames_start_empty() {
        begin_frame();
        add(Rect::new(0, 0, 10, 10), Click::Do(Action::Back));
        add(Rect::new(2, 2, 2, 2), Click::Do(Action::Quit));
        add(Rect::new(5, 5, 0, 3), Click::Do(Action::Help)); // empty: ignored
        assert_eq!(at(3, 3), Some(Click::Do(Action::Quit)));
        assert_eq!(at(0, 9), Some(Click::Do(Action::Back)));
        assert_eq!(at(10, 0), None);
        assert_eq!(at(5, 5), Some(Click::Do(Action::Back)));
        begin_frame();
        assert_eq!(at(3, 3), None);
    }

    #[test]
    fn list_rows_follow_scrolling_and_item_heights() {
        begin_frame();
        // items 0..5, two lines each, scrolled so item 1 is at the top
        list_rows(Rect::new(1, 1, 20, 5), 1, [2; 5], |i| Click::Keys(steps(0, i)));
        assert_eq!(at(1, 1), Some(Click::Keys(steps(0, 1))));
        assert_eq!(at(5, 2), Some(Click::Keys(steps(0, 1))));
        assert_eq!(at(5, 3), Some(Click::Keys(steps(0, 2))));
        assert_eq!(at(5, 5), Some(Click::Keys(steps(0, 3))), "cut off at the bottom");
        assert_eq!(at(5, 6), None);
        assert_eq!(steps(3, 1), vec![KeyEvent::from(KeyCode::Up); 2]);
        assert!(steps(2, 2).is_empty());
    }

    #[test]
    fn plot_positions_are_cell_centres() {
        let rect = Rect::new(10, 5, 4, 2);
        assert_eq!(world(rect, (0.0, 4.0), (0.0, 2.0), 10, 5), (0.5, 1.5));
        assert_eq!(world(rect, (0.0, 4.0), (0.0, 2.0), 13, 6), (3.5, 0.5));
    }
}
