//! The windowed front-end: the same screens and controls as the terminal
//! version, painted into a native window in charcoal and jade.
//!
//! * `palette` maps the screens' colours onto the scheme,
//! * `render` paints the cell grid with an embedded font,
//! * `keys` turns key presses into the events the screens expect,
//! * `settings` remembers the window's zoom, size and position,
//! * `window` owns the window and the event loop.

pub mod keys;
pub mod palette;
pub mod png;
pub mod render;
pub mod settings;
mod window;

pub use window::{Options, run};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::{testkit, theme};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    /// Not a check: renders a screen to a PNG for eyeballing the look.
    /// `SCREEN=lab:mlp KEYS=space,tick*40 OUT=/tmp/x.png SIZE=120x36 PX=17 THEME=light BRAILLE=1 \
    ///   cargo test --features gui save_screenshot -- --ignored`
    #[test]
    #[ignore]
    fn save_screenshot() {
        theme::set_skin(theme::Skin::Jade);
        let mut app = testkit::app("gui-shot");
        let chosen = std::env::var("THEME").ok().and_then(|t| serde_json::from_str(&format!("\"{t}\"")).ok());
        theme::set_theme(chosen.unwrap_or_default());
        testkit::drive(&mut app, &std::env::var("SCREEN").unwrap_or_default(), &std::env::var("KEYS").unwrap_or_default());
        let size = std::env::var("SIZE").unwrap_or_else(|_| "120x36".into());
        let (cols, rows) = size.split_once('x').map(|(w, h)| (w.parse().unwrap(), h.parse().unwrap())).unwrap();
        let px: f32 = std::env::var("PX").ok().and_then(|p| p.parse().ok()).unwrap_or(17.0);
        let mut terminal = Terminal::new(TestBackend::new(cols, rows)).unwrap();
        crate::ui::vector::set_enabled(std::env::var_os("BRAILLE").is_none());
        terminal.draw(|f| app.draw(f)).unwrap();
        let mut fonts = render::Fonts::new(px);
        let plots = crate::ui::vector::take();
        let (pixels, w, h) = render::render(terminal.backend().buffer(), &mut fonts, 8, &plots);
        let out = std::env::var("OUT").expect("set OUT to the PNG path");
        std::fs::write(&out, png::encode(&pixels, w, h)).unwrap();
        println!("wrote {out}: {w}x{h} px, cell {}x{}", fonts.cell_w, fonts.cell_h);
        let _ = std::fs::remove_dir_all(app.store.path.parent().unwrap());
        theme::set_skin(theme::Skin::Classic);
        theme::set_theme(theme::Theme::Dark);
        crate::ui::vector::set_enabled(false);
    }

    /// Not a check: regenerates `assets/windows/ml-academy.ico` from the
    /// same drawing code as the window icon.
    /// `cargo test --features gui write_icon_file -- --ignored`
    #[test]
    #[ignore]
    fn write_icon_file() {
        let sizes = [16usize, 24, 32, 48, 64, 256];
        let mut images = Vec::new();
        for size in sizes {
            let rgba = render::icon_rgba(size);
            // a device-independent bitmap: header, BGRA rows bottom-up, then an empty AND mask
            let mut dib = Vec::new();
            dib.extend(40u32.to_le_bytes());
            dib.extend((size as i32).to_le_bytes());
            dib.extend((2 * size as i32).to_le_bytes());
            dib.extend(1u16.to_le_bytes());
            dib.extend(32u16.to_le_bytes());
            dib.extend([0u8; 24]);
            for row in (0..size).rev() {
                for px in rgba[row * size * 4..(row + 1) * size * 4].chunks(4) {
                    dib.extend([px[2], px[1], px[0], px[3]]);
                }
            }
            let mask_row = size.div_ceil(32) * 4;
            dib.extend(vec![0u8; mask_row * size]);
            images.push(dib);
        }
        let mut ico = Vec::new();
        ico.extend([0u8, 0, 1, 0]);
        ico.extend((sizes.len() as u16).to_le_bytes());
        let mut offset = 6 + 16 * sizes.len();
        for (size, image) in sizes.iter().zip(&images) {
            let dim = if *size >= 256 { 0u8 } else { *size as u8 };
            ico.extend([dim, dim, 0, 0, 1, 0, 32, 0]);
            ico.extend((image.len() as u32).to_le_bytes());
            ico.extend((offset as u32).to_le_bytes());
            offset += image.len();
        }
        images.iter().for_each(|i| ico.extend(i));
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/windows/ml-academy.ico");
        std::fs::create_dir_all(std::path::Path::new(path).parent().unwrap()).unwrap();
        std::fs::write(path, &ico).unwrap();
        println!("wrote {path} ({} bytes)", ico.len());
    }
}
