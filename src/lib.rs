//! ML Academy — a self-paced course from GCSE maths to neural networks.
//!
//! The library holds everything both front-ends share: the course content,
//! the maths engine, the from-scratch ML models, the labs and the screens.
//! `src/main.rs` is the terminal front-end; `src/bin/ml-academy-gui.rs`
//! (behind the `gui` feature) draws the same screens in a native window.

pub mod cli;
pub mod curriculum;
pub mod engine;
pub mod labs;
pub mod ml;
pub mod progress;
pub mod settings;
pub mod ui;

#[cfg(feature = "gui")]
pub mod gui;
