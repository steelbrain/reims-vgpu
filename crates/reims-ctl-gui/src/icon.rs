//! The project's icon, and the interface's own small ones.

use crate::theme::{Tones, tones};
use iced::widget::{image, svg};
use iced::{Color, Element, Theme, window};
use std::sync::LazyLock;

/// The project's icon, the one the VMs' windows have.
static ICON: LazyLock<Option<(u32, u32, Vec<u8>)>> = LazyLock::new(|| {
    let file = include_bytes!("../../reims-vgpu-window/icon/reims-vgpu-icon-512.png");
    let mut decoder = png::Decoder::new(std::io::Cursor::new(&file[..]));
    decoder.set_transformations(png::Transformations::normalize_to_color8() | png::Transformations::ALPHA);
    let mut reader = decoder.read_info().ok()?;
    let mut rgba = vec![0; reader.output_buffer_size()?];
    let info = reader.next_frame(&mut rgba).ok()?;
    rgba.truncate(info.buffer_size());
    round(&mut rgba, info.width, info.height);
    Some((info.width, info.height, rgba))
});

static HANDLE: LazyLock<Option<image::Handle>> =
    LazyLock::new(|| ICON.clone().map(|(w, h, rgba)| image::Handle::from_rgba(w, h, rgba)));

/// Rounds the corners of the picture `rgba`, which is square and fills its edges.
fn round(rgba: &mut [u8], w: u32, h: u32) {
    let r = w as f32 * 0.22;
    for (i, p) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let (x, y) = ((i as u32 % w) as f32 + 0.5, (i as u32 / w) as f32 + 0.5);
        let past = |at: f32, end: f32| (r - at).max(at - (end - r)).max(0.0);
        let out = past(x, w as f32).hypot(past(y, h as f32)) - r;
        let cover = (0.5 - out).clamp(0.0, 1.0);
        p[3] = (f32::from(p[3]) * cover) as u8;
    }
}

/// The window's icon.
pub fn window() -> Option<window::Icon> {
    let (w, h, rgba) = ICON.clone()?;
    window::icon::from_rgba(rgba, w, h).ok()
}

/// The project's icon, `size` high.
pub fn project<'a, M: 'a>(size: f32) -> Element<'a, M> {
    match &*HANDLE {
        Some(h) => image(h.clone()).width(size).height(size).into(),
        None => iced::widget::space().into(),
    }
}

/// A small icon: its strokes on a square of 24.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Icon(&'static str);

pub const PLUS: Icon = Icon("M12 5v14M5 12h14");
pub const MINUS: Icon = Icon("M5 12h14");
pub const PLAY: Icon = Icon("M8 5.5v13l10.5-6.5z");
pub const POWER: Icon = Icon("M12 4v8M7.5 7a7 7 0 1 0 9 0");
pub const PAUSE: Icon = Icon("M9 6v12M15 6v12");
pub const SETTINGS: Icon = Icon("M4 7h9M17 7h3M4 17h3M11 17h9M15 4.8v4.4M9 14.8v4.4");
pub const CLOCK: Icon = Icon("M12 4a8 8 0 1 0 0 16 8 8 0 0 0 0-16zM12 8v4.5l3 1.8");
pub const USB: Icon = Icon("M12 20V5M9.5 7.5L12 4.5l2.5 3M12 15l5-3V9M12 17l-5-3v-3");
pub const DISK: Icon = Icon("M5 5h14v14H5zM5 14h14M15.5 16.5h1");
pub const DOWNLOAD: Icon = Icon("M12 4v11M7.5 11l4.5 4.5L16.500 11M5 20h14");
pub const COMPUTER: Icon = Icon("M4 5h16v11H4zM9 20h6M12 16v4");
pub const CHECK: Icon = Icon("M5 12.500l4.500 4.500L19 7.500");
pub const ALERT: Icon = Icon("M12 4.500L3.500 19.500h17zM12 10v4.500M12 17v.2");
pub const CLOSE: Icon = Icon("M6.500 6.500l11 11M17.500 6.500l-11 11");
pub const DOWN: Icon = Icon("M7 10l5 5 5-5");
pub const RIGHT: Icon = Icon("M10 7l5 5-5 5");
pub const REFRESH: Icon = Icon("M19 12a7 7 0 1 1-2.200-5.100M19 4.500v3.500h-3.500");
pub const TRASH: Icon = Icon("M5 7h14M10 7V4.500h4V7M7 7l1 12.500h8L17 7");

/// `icon`, `size` high, in the colour `color` picks.
pub fn small<'a, M: 'a>(icon: Icon, size: f32, color: fn(&Tones) -> Color) -> Element<'a, M> {
    let drawing = format!(
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path d='{}' fill='none' \
         stroke='#000' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'/></svg>",
        icon.0
    );
    svg(svg::Handle::from_memory(drawing.into_bytes()))
        .width(size)
        .height(size)
        .style(move |theme: &Theme, _| svg::Style {
            color: Some(color(tones(theme))),
        })
        .into()
}
