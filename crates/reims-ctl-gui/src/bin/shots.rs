//! Draws every page of the window into PNGs, light and dark, with no window: `shots DIR`.

use iced::theme::Mode;
use iced::{Event, mouse};
use iced_test::simulator::Simulator;
use reims_ctl_gui::{pages, theme};
use std::path::Path;

fn main() {
    let dir = std::env::args().nth(1).expect("usage: shots DIR");
    for (mode, name) in [(Mode::Dark, "dark"), (Mode::Light, "light")] {
        for (page, app) in pages::all(mode, desktop()) {
            let settings = iced::Settings {
                default_font: theme::SANS,
                fonts: theme::FONTS.map(Into::into).to_vec(),
                ..iced::Settings::default()
            };
            let mut window: Simulator<'_, _> = Simulator::with_size(settings, app.size, app.view());
            if app.menu.is_some() {
                // The pointer on its first entry.
                if let Ok(first) = window.find("Start VM").or_else(|_| window.find("Stop VM")) {
                    let at = first.bounds().center();
                    window.point_at(at);
                    window.simulate([Event::Mouse(mouse::Event::CursorMoved { position: at })]);
                }
            }
            let shot = window.snapshot(&app.theme()).expect("draw the page");
            let file = Path::new(&dir).join(format!("{page}-{name}.png"));
            shot.matches_image(&file).expect("write the picture");
        }
    }
}

/// The README's picture of a guest's desktop, for a VM's screen.
fn desktop() -> Option<(u32, u32, Vec<u8>)> {
    let file = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../assets/readme/reims-vgpu-macos-x86-desktop.png"
    );
    let mut decoder = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(file).ok()?));
    decoder.set_transformations(
        png::Transformations::normalize_to_color8() | png::Transformations::ALPHA,
    );
    let mut reader = decoder.read_info().ok()?;
    let mut rgba = vec![0; reader.output_buffer_size()?];
    let info = reader.next_frame(&mut rgba).ok()?;
    rgba.truncate(info.buffer_size());
    Some((info.width, info.height, rgba))
}
