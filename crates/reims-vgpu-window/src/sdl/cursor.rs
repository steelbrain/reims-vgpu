//! The host's cursor over a window's image: the guest's glyph as SDL's colour cursor, sized as the
//! image shows it, or hidden while the guest hides its own. UI thread only.
//!
//! The glyph's RGBA bytes are straight alpha, as the guest's glyph comes, so a guest's cursor
//! looks as it does on macOS and in QEMU's own displays; SDL's X11 driver premultiplies them for
//! Xcursor, whose images are premultiplied (read from SDL 3.4.22's code,
//! `X11_CreateXCursorImage`). SDL takes a cursor's image in its sizes ([`images`]). Where they
//! are points (Wayland), that is the image at the screen's 100% scale, with an alternate
//! image for the screen's own scale, in pixels (`SDL_AddSurfaceAlternateImage`), which SDL draws
//! on a screen of that scale: at 190% a guest one to one with the screen's pixels gets one glyph
//! pixel per screen pixel. Where they are pixels (X11, Windows), it is the image at the window's
//! pixels alone, which SDL draws as it is: read from SDL 3.4.22's code, its X11 driver never
//! scales a cursor's image, and its Windows driver scales it by the monitor's content scale only
//! under `SDL_HINT_MOUSE_DPI_SCALE_CURSORS`, which the window leaves off there
//! (`native/sdl_thread/ui.rs`): on a Windows screen at 150% that would draw the guest's cursor
//! half as large again, its hot spot not scaled with it. Each image is the
//! glyph resampled to its size by area ([`resample`]): at a whole scale up, a 1× guest's on a 2×
//! screen, the glyph keeps its own pixels and their hard edges, and at any other each of its rows
//! and columns counts the same, where the nearest pixel alone would drop some or draw some wider
//! than others, and leave its edges jagged.
//!
//! **The clear margins go** where the image is one in pixels ([`Image::trimmed`]). A display shows
//! the host's cursor itself, on a plane of its own that follows the hand at once, only up to a
//! size of its own: 64 pixels a side on AMD's newest (DCN 3.2 and 4.01, `max_cursor_size` in the
//! display code AMD publishes), 256 on others. Past it Windows draws the cursor into the desktop's
//! image, which then follows the compositor's frames. macOS' images are mostly margin: its arrow
//! on a 2× screen is 56 × 80 pixels, of which 29 × 43 are not clear (**measured** on macOS 27).
//!
//! **A still cursor on Windows.** SDL 3.4.22 hands Windows every colour cursor as an animated
//! cursor's file of one frame (read from its code, `WIN_CreateAnimatedCursorInternal`). Windows
//! makes a plain still one of it. **Measured** 2026-12-26 on Windows 11 26H2, an Intel UHD 630,
//! with cursors SDL made (potluck job 157687), and against `CreateIconIndirect`'s with a file of
//! the same layout (job 157107): each has one step and no rate, where a file of two frames has two
//! steps; and Desktop Duplication reports each as a pointer apart from the desktop's image up to
//! 256 pixels a side, its shape sent once and never again while it moves, and none past that. So
//! the window makes no cursor of its own beside SDL's.

use std::ptr::NonNull;

use sdl3_sys::everything::{
    SDL_AddSurfaceAlternateImage, SDL_CreateColorCursor, SDL_CreateSurface, SDL_Cursor,
    SDL_DestroyCursor, SDL_DestroySurface, SDL_PIXELFORMAT_RGBA32, SDL_Surface,
};

use crate::geometry;
use crate::handle::Glyph;

/// A cursor SDL made, destroyed with this.
#[derive(Debug)]
pub(crate) struct Cursor(NonNull<SDL_Cursor>);

impl Cursor {
    /// SDL's cursor.
    pub(crate) fn raw(&self) -> *mut SDL_Cursor {
        self.0.as_ptr()
    }
}

impl Drop for Cursor {
    fn drop(&mut self) {
        // SAFETY: the cursor is SDL's, made on the UI thread, where this runs; SDL falls back to
        // its default cursor where this one is set.
        unsafe { SDL_DestroyCursor(self.0.as_ptr()) };
    }
}

/// The cursor built from a glyph, and what it was built from.
#[derive(Debug)]
struct Built {
    /// The glyph.
    glyph: Glyph,
    /// Points per guest pixel.
    points_per_pixel: f64,
    /// The screen's pixels per point.
    density: f64,
    /// The cursor.
    cursor: Cursor,
}

/// The cursor built for one window, built again when the glyph or a scale changes.
#[derive(Debug, Default)]
pub(crate) struct CursorCache {
    /// The last cursor built from the guest's glyph.
    built: Option<Built>,
}

impl CursorCache {
    /// The guest's `glyph` as a cursor drawn at `points_per_pixel` points per guest pixel, on a
    /// screen of `density` pixels per point; `None` (the host's arrow) before the guest has set
    /// a glyph, for one with no pixels, or where SDL makes none. An unchanged request answers the
    /// cursor it answered before.
    pub(crate) fn cursor(
        &mut self,
        glyph: Option<&Glyph>,
        points_per_pixel: f64,
        density: f64,
    ) -> Option<&Cursor> {
        let glyph = glyph?;
        let same = self.built.as_ref().is_some_and(|b| {
            b.points_per_pixel.to_bits() == points_per_pixel.to_bits()
                && b.density.to_bits() == density.to_bits()
                && b.glyph == *glyph
        });
        if !same {
            self.built = build(glyph, points_per_pixel, density).map(|cursor| Built {
                glyph: glyph.clone(),
                points_per_pixel,
                density,
                cursor,
            });
        }
        self.built.as_ref().map(|b| &b.cursor)
    }
}

/// `glyph` as a cursor drawn at `points_per_pixel` points per glyph pixel on a screen of
/// `density` (the module doc), or `None`.
fn build(glyph: &Glyph, points_per_pixel: f64, density: f64) -> Option<Cursor> {
    let size = geometry::cursor_size(
        (glyph.width, glyph.height),
        glyph.hot_spot,
        points_per_pixel,
    );
    let (points, pixels) = images(size.size, density);
    let mut image = Image::new(glyph, points, size.hot_spot)?;
    if pixels.is_none() {
        image = image.trimmed();
    }
    let base = surface(&image.rgba, image.size)?;
    if let Some(pixels) = pixels
        && let Some(alternate) = resample(glyph, pixels).and_then(|rgba| surface(&rgba, pixels))
    {
        // SAFETY: both surfaces are live; SDL takes a reference to the alternate.
        unsafe {
            SDL_AddSurfaceAlternateImage(base, alternate);
            SDL_DestroySurface(alternate);
        }
    }
    let hot = |v: u32| i32::try_from(v).unwrap_or(0);
    // SAFETY: `base` is a live RGBA surface; SDL copies what it needs into the cursor.
    let cursor = unsafe {
        let cursor = SDL_CreateColorCursor(base, hot(image.hot.0), hot(image.hot.1));
        SDL_DestroySurface(base);
        cursor
    };
    NonNull::new(cursor).map(Cursor)
}

/// A cursor's image, with its hot spot.
#[derive(Debug, PartialEq, Eq)]
struct Image {
    /// `size.1` rows of `size.0 * 4` RGBA bytes.
    rgba: Vec<u8>,
    /// Pixels wide, then high.
    size: (u32, u32),
    /// The hot spot's pixel.
    hot: (u32, u32),
}

impl Image {
    /// `glyph` resampled to `size`, its hot spot `hot` from the image's top left, held on the
    /// image; `None` for a glyph with no pixels.
    fn new(glyph: &Glyph, size: (u32, u32), hot: (f64, f64)) -> Option<Image> {
        let on = |v: f64, extent: u32| (v.round().max(0.0) as u32).min(extent.saturating_sub(1));
        Some(Image {
            rgba: resample(glyph, size)?,
            size,
            hot: (on(hot.0, size.0), on(hot.1, size.1)),
        })
    }

    /// The image without its clear margins: the least of it that holds every pixel that is not
    /// clear, and the hot spot. It looks the same over the same point (the module doc).
    fn trimmed(self) -> Image {
        let row = self.size.0 as usize * 4;
        let (mut from, mut to) = (self.hot, self.hot);
        for (y, line) in (0..).zip(self.rgba.chunks_exact(row)) {
            for (x, px) in (0..).zip(line.as_chunks::<4>().0) {
                if px[3] != 0 {
                    from = (from.0.min(x), from.1.min(y));
                    to = (to.0.max(x), to.1.max(y));
                }
            }
        }
        let columns = from.0 as usize * 4..(to.0 as usize + 1) * 4;
        let rows = from.1 as usize..=to.1 as usize;
        Image {
            rgba: rows
                .flat_map(|y| &self.rgba[y * row..][columns.clone()])
                .copied()
                .collect(),
            size: (to.0 - from.0 + 1, to.1 - from.1 + 1),
            hot: (self.hot.0 - from.0, self.hot.1 - from.1),
        }
    }
}

/// The pixels of the images SDL takes for a cursor of `size` in SDL's sizes, on a window of
/// `density` pixels a unit of them (the module doc): the image at SDL's sizes, and where the
/// density is above 1 (points, on a screen above 100%) an alternate at the window's pixels; each
/// on whole pixels, at least 1 a side.
fn images(size: (f64, f64), density: f64) -> ((u32, u32), Option<(u32, u32)>) {
    let whole = |v: f64| v.round().max(1.0) as u32;
    let base = (whole(size.0), whole(size.1));
    let alternate = (density.is_finite() && density > 1.0)
        .then(|| (whole(size.0 * density), whole(size.1 * density)));
    (base, alternate)
}

/// An RGBA surface of `size` pixels holding `pixels`, or `None` where SDL makes no surface.
fn surface(pixels: &[u8], size: (u32, u32)) -> Option<*mut SDL_Surface> {
    let (width, height) = (i32::try_from(size.0).ok()?, i32::try_from(size.1).ok()?);
    // SAFETY: a valid size and format.
    let surface = unsafe { SDL_CreateSurface(width, height, SDL_PIXELFORMAT_RGBA32) };
    if surface.is_null() {
        return None;
    }
    // SAFETY: the surface is SDL's new one, `height` rows of at least `width * 4` bytes, `pitch`
    // apart, which nothing else touches.
    unsafe {
        let s = &*surface;
        let pitch = usize::try_from(s.pitch).ok()?;
        let row = usize::try_from(size.0).ok()?.checked_mul(4)?;
        for (y, line) in pixels.chunks_exact(row).enumerate() {
            let at = s.pixels.cast::<u8>().add(y * pitch);
            std::ptr::copy_nonoverlapping(line.as_ptr(), at, row);
        }
    }
    Some(surface)
}

/// `glyph`'s pixels resampled to `size` by area: `size.1` rows of `size.0 * 4` RGBA bytes, each
/// pixel the average of the glyph's pixels under it, by how much of it each covers. A colour
/// counts by its alpha too, as the bytes are straight alpha: a clear pixel's colour is not seen.
/// A pixel the glyph's bytes do not cover is transparent. `None` for a glyph or a size with no
/// pixels.
pub(crate) fn resample(glyph: &Glyph, size: (u32, u32)) -> Option<Vec<u8>> {
    let (gw, gh) = (
        usize::try_from(glyph.width).ok()?,
        usize::try_from(glyph.height).ok()?,
    );
    let (w, h) = (usize::try_from(size.0).ok()?, usize::try_from(size.1).ok()?);
    if gw == 0 || gh == 0 || w == 0 || h == 0 {
        return None;
    }
    let average = |sum: u64, of: u64| u8::try_from((sum + of / 2) / of).unwrap_or(u8::MAX);
    let mut out = vec![0u8; w.checked_mul(h)?.checked_mul(4)?];
    for (y, row) in out.chunks_exact_mut(w * 4).enumerate() {
        for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let mut colour = [0u64; 3];
            let mut alpha = 0;
            for (sy, high) in under(y, h, gh) {
                for (sx, wide) in under(x, w, gw) {
                    let at = (sy * gw + sx) * 4;
                    if let Some(&[r, g, b, a]) = glyph.rgba.get(at..at + 4) {
                        let weight = (high * wide) as u64 * u64::from(a);
                        alpha += weight;
                        for (sum, c) in colour.iter_mut().zip([r, g, b]) {
                            *sum += weight * u64::from(c);
                        }
                    }
                }
            }
            if alpha > 0 {
                let [r, g, b] = colour.map(|sum| average(sum, alpha));
                *px = [r, g, b, average(alpha, (gw * gh) as u64)];
            }
        }
    }
    Some(out)
}

/// The pixels of a side of `from` under pixel `at` of the same side drawn in `to` pixels, each
/// with how much of it is under that pixel, in `to`ths: `from` of them in all.
fn under(at: usize, to: usize, from: usize) -> impl Iterator<Item = (usize, usize)> {
    let (start, end) = (at * from, (at + 1) * from);
    (start / to..end.div_ceil(to)).map(move |s| (s, end.min((s + 1) * to) - start.max(s * to)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 2×2 glyph: red, green / blue, clear.
    fn glyph() -> Glyph {
        Glyph {
            width: 2,
            height: 2,
            hot_spot: (0, 0),
            rgba: vec![
                255, 0, 0, 255, 0, 255, 0, 255, //
                0, 0, 255, 255, 0, 0, 0, 0,
            ],
        }
    }

    /// At its own size the glyph is its own pixels; doubled, each pixel is a 2×2 block
    #[test]
    fn a_glyph_at_a_whole_scale_keeps_its_pixels() {
        assert_eq!(resample(&glyph(), (2, 2)), Some(glyph().rgba));
        let doubled = resample(&glyph(), (4, 4)).unwrap();
        let px = |x: usize, y: usize| &doubled[(y * 4 + x) * 4..(y * 4 + x) * 4 + 4];
        assert_eq!(px(0, 0), &[255, 0, 0, 255]);
        assert_eq!(px(1, 1), &[255, 0, 0, 255]);
        assert_eq!(px(2, 0), &[0, 255, 0, 255]);
        assert_eq!(px(0, 3), &[0, 0, 255, 255]);
        assert_eq!(px(3, 3), &[0, 0, 0, 0]);
    }

    /// Between whole scales each pixel is the average of the glyph under it, so no row or column
    /// of the glyph is dropped or drawn wider than the next
    #[test]
    fn a_glyph_between_whole_scales_is_averaged_by_area() {
        let row = |values: &[u8]| Glyph {
            width: u32::try_from(values.len()).unwrap(),
            height: 1,
            hot_spot: (0, 0),
            rgba: values.iter().flat_map(|&v| [v, v, v, 255]).collect(),
        };
        // Three pixels on two: each takes one end and half of the middle.
        let shrunk = resample(&row(&[0, 255, 0]), (2, 1));
        assert_eq!(shrunk, Some(row(&[85, 85]).rgba));
        // Two pixels on three: the middle one takes half of each.
        let stretched = resample(&row(&[0, 255]), (3, 1));
        assert_eq!(stretched, Some(row(&[0, 128, 255]).rgba));
        // Colours count by their alpha: the clear pixel thins the three others' average, and
        // does not darken it.
        assert_eq!(resample(&glyph(), (1, 1)), Some(vec![85, 85, 85, 191]));
        // Each side by its own scale: two columns doubled, and three rows on two.
        let grey = |values: &[u8]| values.iter().flat_map(|&v| [v, v, v, 255]).collect();
        let tall = Glyph {
            width: 2,
            height: 3,
            hot_spot: (0, 0),
            rgba: grey(&[0, 30, 90, 60, 180, 150]),
        };
        let sized = grey(&[30, 30, 40, 40, 150, 150, 120, 120]);
        assert_eq!(resample(&tall, (4, 2)), Some(sized));
    }

    /// SDL takes the guest's cursor at the size the image shows it, on every host: where SDL's
    /// sizes are pixels (Windows and X11, whose windows have a density of 1 at any scale), the
    /// image at the window's pixels alone, which SDL draws as it is (SDL is not told to scale
    /// cursors: `native::sdl_thread::ui`); where they are points (Wayland), the image in
    /// points and one at the screen's pixels, which SDL draws on a screen of that scale
    #[test]
    fn a_cursor_is_handed_sdl_at_the_guest_s_size_in_sdl_s_units() {
        // A 32 × 32 glyph of a guest of `guest` pixels shown on an image `width` wide in SDL's
        // sizes, on a window of `density` pixels a unit of them: the image SDL takes, and the
        // alternate.
        let handed = |width: f64, guest: (u16, u16), density: f64| {
            let image = geometry::Rect {
                width,
                ..geometry::Rect::default()
            };
            let per_pixel = geometry::cursor_points_per_pixel(image, guest);
            let size = geometry::cursor_size((32, 32), (0, 0), per_pixel).size;
            images(size, density)
        };
        // Windows at 150%: a guest of 2880 × 1620 on an image of 2880 pixels, a guest pixel a
        // screen pixel, hands SDL its glyph's 32 pixels, which SDL draws as they are, not at 48.
        assert_eq!(handed(2880.0, (2880, 1620), 1.0), ((32, 32), None));
        // Windows at 125%: a guest 1920 pixels wide on an image of 2400 pixels, 40.
        assert_eq!(handed(2400.0, (1920, 1080), 1.0), ((40, 40), None));
        // X11 the same way: a guest at a screen pixel a pixel, and one at two.
        assert_eq!(handed(2560.0, (2560, 1440), 1.0), ((32, 32), None));
        assert_eq!(handed(2560.0, (1280, 720), 1.0), ((64, 64), None));
        // Wayland at 2: a guest of 2880 × 1800 on an image of 1440 points, 16 points
        // and 32 pixels.
        assert_eq!(
            handed(1440.0, (2880, 1800), 2.0),
            ((16, 16), Some((32, 32)))
        );
        // Wayland at 2.1: 1829 points, 3841 pixels, over a guest 3840 pixels wide.
        assert_eq!(
            handed(1829.0, (3840, 2160), 3841.0 / 1829.0),
            ((15, 15), Some((32, 32)))
        );
        // Wayland at 1: a point a guest pixel.
        assert_eq!(handed(1440.0, (1440, 900), 1.0), ((32, 32), None));
        // No pixels to speak of, or no density known: one pixel a side, and no alternate.
        assert_eq!(images((0.2, f64::NAN), f64::NAN), ((1, 1), None));
    }

    /// macOS' arrow for a 2× screen, 56 × 80 pixels mostly of clear margin, goes to SDL as the
    /// 29 × 43 it draws, small enough for a display that shows no cursor above 64 pixels a side
    /// itself, with the hot spot on the same pixel of the arrow. A hot spot off the drawn pixels
    /// stays on the image, and a glyph all clear is one pixel
    #[test]
    fn a_cursor_s_clear_margins_go() {
        let drawn = |x: u32, y: u32| (4..33).contains(&x) && (5..48).contains(&y);
        let arrow = Glyph {
            width: 56,
            height: 80,
            hot_spot: (10, 11),
            rgba: (0..80)
                .flat_map(|y| (0..56).map(move |x| (x, y)))
                .flat_map(|(x, y)| [x as u8, y as u8, 0, u8::from(drawn(x, y))])
                .collect(),
        };
        let whole = Image::new(&arrow, (56, 80), (10.0, 11.0)).unwrap();
        let trimmed = whole.trimmed();
        assert_eq!((trimmed.size, trimmed.hot), ((29, 43), (6, 6)));
        let pixels: Vec<u8> = (5..48)
            .flat_map(|y| (4..33).flat_map(move |x| [x, y, 0, 1]))
            .collect();
        assert_eq!(trimmed.rgba, pixels);

        let image = |hot: (f64, f64)| Image::new(&glyph(), (2, 2), hot).unwrap();
        assert_eq!(image((9.0, 1.0)).hot, (1, 1), "held on the image");
        assert_eq!(image((1.0, 1.0)).trimmed(), image((1.0, 1.0)));
        let dot = Glyph {
            rgba: [[0; 4], [7, 8, 9, 255], [0; 4], [0; 4]].concat(),
            ..glyph()
        };
        let at = |hot| Image::new(&dot, (2, 2), hot).unwrap().trimmed();
        assert_eq!((at((1.0, 0.0)).size, at((1.0, 0.0)).hot), ((1, 1), (0, 0)));
        assert_eq!((at((1.0, 1.0)).size, at((1.0, 1.0)).hot), ((1, 2), (0, 1)));
        let clear = Glyph {
            rgba: vec![0; 16],
            ..glyph()
        };
        let clear = Image::new(&clear, (2, 2), (1.0, 1.0)).unwrap().trimmed();
        assert_eq!((clear.size, clear.hot), ((1, 1), (0, 0)));
    }

    /// A glyph short of its bytes is transparent where they run out; one with no pixels is none
    #[test]
    fn a_short_or_empty_glyph() {
        let mut short = glyph();
        short.rgba.truncate(8);
        let out = resample(&short, (2, 2)).unwrap();
        assert_eq!(&out[8..], &[0; 8]);
        let empty = Glyph::default();
        assert_eq!(resample(&empty, (2, 2)), None);
        assert_eq!(resample(&glyph(), (0, 2)), None);
    }
}
