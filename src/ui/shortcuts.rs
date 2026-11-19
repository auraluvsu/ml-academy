//! Every shortcut, screen by screen, for the help overlay (`?` or F1).
//! Keep these in step with each screen's `on_key`; the tests check that the
//! help for every screen renders and mentions its keys.

pub struct Section {
    pub title: &'static str,
    /// (keys, what they do)
    pub keys: &'static [(&'static str, &'static str)],
}

pub const COURSE_MAP: Section = Section {
    title: "course map",
    keys: &[
        ("↑/↓ or k/j", "move through modules, or through a module's lessons and labs"),
        ("→ / Enter / l", "open the module, then the highlighted lesson, lab or exam"),
        ("← / h / Esc", "back to the module list"),
        ("Tab", "switch between the module list and the module's contents"),
        ("1–6", "jump to a module"),
        ("c", "continue with the highlighted lesson"),
        ("r", "review the problems due today (spaced repetition)"),
        ("/", "search every lesson and practice question"),
        ("g", "the glossary of key terms"),
        ("m", "your bookmarked lessons"),
        ("s", "your statistics"),
        ("o", "settings: theme and keys"),
        ("x", "export your progress to ml-academy-progress.json in your home folder (Documents on Windows)"),
        ("i", "merge that file back in, e.g. on another computer or in the other app"),
        ("q", "quit"),
    ],
};

pub const LESSON: Section = Section {
    title: "lessons",
    keys: &[
        ("↑/↓ or k/j", "scroll a line"),
        ("PgUp/PgDn, u/d, Space", "scroll a page"),
        ("Home/End or g/G", "top / bottom"),
        ("p or Enter", "practise this lesson"),
        ("n / b", "next / previous lesson"),
        ("1–9", "open a lab linked from the lesson"),
        ("m", "bookmark or unbookmark the lesson"),
        ("e", "write a note on the lesson (Enter new line · Ctrl+U clear · Esc save)"),
        ("y", "copy the lesson's code and diagrams"),
        ("Esc, q or ←", "back"),
    ],
};

pub const PRACTICE: Section = Section {
    title: "practice",
    keys: &[
        ("Enter", "check your answer"),
        ("Tab", "show a hint (each costs a quarter of the problem's mark, down to a quarter)"),
        ("F2 or Ctrl+S", "reveal the worked solution (the problem then counts as unsolved)"),
        ("Ctrl+N", "skip the problem"),
        ("Ctrl+U", "clear your answer"),
        ("PgUp/PgDn", "scroll the question and feedback"),
        ("Enter, Space or →", "after a problem: the next one"),
        ("y", "after a problem: copy its worked solution"),
        ("r / n", "at the end: practise again / next lesson"),
        ("Esc", "leave practice"),
    ],
};

pub const EXAM: Section = Section {
    title: "exams",
    keys: &[
        ("Enter", "start the exam, then record each answer and move on"),
        ("t", "before starting: switch the time limit on or off"),
        ("Ctrl+N", "skip a question (it counts as wrong)"),
        ("Ctrl+U", "clear your answer"),
        ("Esc, Esc", "abandon the exam (it isn't recorded)"),
        ("↑/↓", "results: choose a question"),
        ("PgUp/PgDn", "results: scroll its worked solution"),
        ("o", "results: open the question's lesson"),
        ("r", "results: take a new exam"),
    ],
};

pub const FINDER: Section = Section {
    title: "search, glossary and bookmarks",
    keys: &[
        ("type", "filter the list"),
        ("↑/↓, PgUp/PgDn", "move through the results"),
        ("Enter", "open the lesson"),
        ("Backspace / Ctrl+U", "delete a character / clear the search"),
        ("Esc", "back"),
    ],
};

pub const STATS: Section = Section {
    title: "statistics",
    keys: &[("↑/↓ or k/j", "choose a lesson to revisit"), ("Enter or →", "open it"), ("Esc, q or ←", "back")],
};

pub const SETTINGS: Section = Section {
    title: "settings",
    keys: &[("↑/↓ or k/j", "choose a setting"), ("←/→, Enter or Space", "change it"), ("Esc or q", "back")],
};

pub const LAB: Section = Section {
    title: "labs",
    keys: &[
        ("↑/↓", "choose a control"),
        ("←/→", "change it (Shift for bigger steps)"),
        ("? or F1", "the lab's guide"),
        ("Esc or q", "back to the course; missions are saved automatically"),
    ],
};

pub const EVERYWHERE: Section = Section {
    title: "everywhere",
    keys: &[("F1", "this help, even while typing an answer"), ("?", "this help, where you're not typing"), ("Ctrl+C", "quit")],
};

pub const WINDOW: Section = Section {
    title: "the window app",
    keys: &[("Ctrl + / Ctrl − / Ctrl 0", "zoom in / out / reset"), ("F11", "full screen"), ("Ctrl+V", "paste")],
};

/// A section as markdown: a heading and one bullet per shortcut.
pub fn markdown(section: &Section) -> String {
    let mut out = format!("## Keys — {}\n", section.title);
    for (keys, what) in section.keys {
        out.push_str(&format!("- `{keys}`  {what}\n"));
    }
    out
}
