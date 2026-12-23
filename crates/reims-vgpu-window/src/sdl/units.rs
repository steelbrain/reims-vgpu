//! SDL's sizes, and a windowed window's first size in them. SDL's sizes are points on Wayland, and
//! pixels on X11, where a desktop at a content scale above 1 has more than one of
//! them to the host's point: read from SDL 3.4.22's code, its X11 driver makes a window of the
//! size asked for in pixels, its display bounds and usable bounds are pixels, its modes have a
//! pixel density of 1, and the content scale is the desktop's (`Xft.dpi` over 96, else GDK's
//! scale). Wayland's modes have the output's scale as their density, with SDL's sizes in points.
//! Windows's are as X11's, in a process SDL declares per-monitor DPI aware (`native/windows.rs`):
//! read from SDL 3.4.22's code, its windows driver makes a window's client area of the size asked
//! for in pixels, its display bounds and usable bounds (the monitor's work area) are pixels, its
//! modes have a pixel density of 1, and the content scale is the monitor's effective DPI over 96.
//!
//! So a window's pixels over its size in SDL's sizes are its screen's scale on Wayland alone: on
//! X11 and Windows they are 1 at any scale, and the screen's scale is SDL's display scale of the
//! window, which SDL documents as the pixel density times the content scale of the window's screen
//! (`SDL_GetWindowDisplayScale`, docs/README-highdpi.md, read in SDL 3.4.22's code: X11's and
//! Windows' drivers have no window content scale of their own, and Wayland's is the window's
//! buffer scale). The scale a window's guest is told is chosen as a screen's is
//! ([`pixels_per_point`]), from the window's density and that display scale.
//!
//! `native/sdl_thread/sdl.rs` sizes the windows by these.

use super::shell::MIN_CONTENT;
use crate::geometry::{self, Lead, Shape};

/// A screen's pixels per host point, from its current mode's `pixel_density` and SDL's
/// `content_scale` of it: the density where it is above 1 (Wayland at a scale above 1), else the
/// content scale (X11 and Windows, where the desktop's scale is the content scale alone), else 1.
/// A window's the same way, from its pixels over its size in SDL's sizes and SDL's display scale
/// of it (the module doc): so on Wayland the density, as the window's pixels come (3841 over
/// 1829 points at 2.1), and on X11 and Windows its screen's content scale.
pub(crate) fn pixels_per_point(density: f64, content_scale: f32) -> f64 {
    if density > 1.0 {
        density
    } else if content_scale.is_finite() && content_scale > 0.0 {
        f64::from(content_scale)
    } else {
        1.0
    }
}

/// What SDL's sizes on a screen are (the module doc).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Units {
    /// Pixels per unit of SDL's sizes: the mode's pixel density, at least 1.
    pixels: f64,
    /// Pixels per host point ([`pixels_per_point`]).
    scale: f64,
}

impl Units {
    /// The units of a screen whose current mode has `pixel_density` and whose content scale is
    /// `content_scale`. A density above 1 (Wayland's) is taken to the nearest 120th, the unit of
    /// Wayland's fractional scales, by which SDL's Wayland backend sizes a window's buffer: the
    /// mode's density is a float (2.1 reads as 2.0999999), and at a size whose pixels end in a
    /// half (965 points at 2.1 are 2026.5) the float rounds the other way.
    pub(crate) fn new(pixel_density: f32, content_scale: f32) -> Units {
        let in_120ths = |scale: f64| (scale * 120.0).round() / 120.0;
        let pixels = f64::from(pixel_density).max(1.0);
        let scale = pixels_per_point(f64::from(pixel_density), content_scale);
        if pixels > 1.0 {
            Units {
                pixels: in_120ths(pixels),
                scale: in_120ths(scale),
            }
        } else {
            Units { pixels, scale }
        }
    }

    /// Units per host point.
    fn per_point(self) -> f64 {
        self.scale / self.pixels
    }

    /// `points` host points, on whole pixels, as a size SDL takes.
    fn whole(self, points: f64) -> i32 {
        ((points * self.scale).floor() / self.pixels).round() as i32
    }

    /// The pixels SDL makes of `size`, one of its sizes: the size times the pixels per unit,
    /// rounded halfway away from zero, as SDL's Wayland backend rounds a window's buffer from its
    /// size in points (its `PointToPixel`, read from SDL 3.4.22's code); on X11 the size itself.
    fn pixels_of(self, size: i32) -> i64 {
        (f64::from(size) * self.pixels + 1e-6).round() as i64
    }

    /// Where a window centred at `at` opens beside those `taken`, each where its content starts:
    /// there, or moved right and down by [`geometry::CASCADE`] points for each it would lie over,
    /// so that two windows on one screen do not show as one. One less than half a step off, as a
    /// window manager may have placed it, counts as there.
    pub(crate) fn cascaded(self, at: (i32, i32), taken: &[(i32, i32)]) -> (i32, i32) {
        let step = self.whole(geometry::CASCADE).max(1);
        let near = |a: i32, b: i32| (i64::from(a) - i64::from(b)).abs() * 2 < i64::from(step);
        let (mut x, mut y) = at;
        while taken.iter().any(|t| near(t.0, x) && near(t.1, y)) {
            (x, y) = (x + step, y + step);
        }
        (x, y)
    }

    /// The largest of SDL's sizes up to `size`, and not below `min`, whose pixels are a multiple
    /// of `step`: at a fractional scale few sizes in points come to such a number of pixels (at
    /// 2.1, 971 points are 2039 pixels, and the ten sizes from 965 to 974 points all come out
    /// odd; one size in 16 comes to a multiple of 16).
    fn aligned(self, size: i32, min: i32, step: u64) -> i32 {
        let step = i64::try_from(step).unwrap_or(1).max(1);
        let mut aligned = size;
        while aligned > min && self.pixels_of(aligned) % step != 0 {
            aligned -= 1;
        }
        aligned
    }

    /// [`MIN_CONTENT`] as a size SDL takes.
    pub(crate) fn min_content(self) -> (i32, i32) {
        let side = |points: i32| (f64::from(points) * self.per_point()).round() as i32;
        (side(MIN_CONTENT.0), side(MIN_CONTENT.1))
    }

    /// The pixels SDL makes of `size`, one of its sizes, each way, none below 0.
    fn pixels_of_size(self, size: (i32, i32)) -> (u64, u64) {
        let side = |v: i32| u64::try_from(self.pixels_of(v)).unwrap_or(0);
        (side(size.0), side(size.1))
    }

    /// The one size SDL takes that comes to `pixels` pixels, where one does: sizes a unit apart
    /// are a pixel apart or more, so at most one does, and at a fractional scale some pixels have
    /// none (at 1.5, 64 pixels lie between 42 and 43 points, 63 and 64.5 pixels).
    fn size_of(self, pixels: u64) -> Option<i32> {
        let guess = (pixels as f64 / self.pixels).round() as i64;
        (guess - 1..=guess + 1)
            .filter(|&size| size > 0 && self.pixels_of(size as i32) == pixels as i64)
            .map(|size| size as i32)
            .next()
    }

    /// The fewest steps of `shape` a window takes here: those that reach [`MIN_CONTENT`] on one
    /// side (`Shape::min_steps`).
    pub(crate) fn fewest_steps(self, shape: Shape) -> u64 {
        shape.min_steps(self.pixels_of_size(self.min_content()))
    }

    /// The smallest size SDL takes, in its sizes, of a window that keeps `shape`: the fewest
    /// steps ([`Units::fewest_steps`]) that have a size in SDL's sizes ([`Units::shaped`]).
    pub(crate) fn fewest(self, shape: Shape) -> (i32, i32) {
        self.shaped((0, 0), shape, Lead::Both)
    }

    /// The size SDL takes, in its sizes, of the most whole steps of `shape` inside `size`, led
    /// by `lead` (`Shape::steps_led`), whose pixels SDL makes exactly those steps, never fewer
    /// steps than [`Units::fewest_steps`]: at a fractional scale not every count of steps has a
    /// size in points (at 1.5, 16:9's 2 steps, 64 x 36 pixels, have none), and the next fewer
    /// that has one is taken, or, below the fewest, the next more.
    pub(crate) fn shaped(self, size: (i32, i32), shape: Shape, lead: Lead) -> (i32, i32) {
        let fewest = self.fewest_steps(shape);
        let sized = |steps: u64| {
            let (w, h) = shape.of(steps);
            Some((self.size_of(w)?, self.size_of(h)?))
        };
        let most = shape.steps_led(self.pixels_of_size(size), lead, fewest);
        (fewest..=most)
            .rev()
            .find_map(sized)
            .or_else(|| (most + 1..most + 64).find_map(sized))
            .unwrap_or(size)
    }
}

/// A window's edge or corner, which Windows' sizing loop names (`WM_SIZING`'s `WMSZ_*`).
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Edge {
    /// `WMSZ_LEFT`.
    Left,
    /// `WMSZ_RIGHT`.
    Right,
    /// `WMSZ_TOP`.
    Top,
    /// `WMSZ_TOPLEFT`.
    TopLeft,
    /// `WMSZ_TOPRIGHT`.
    TopRight,
    /// `WMSZ_BOTTOM`.
    Bottom,
    /// `WMSZ_BOTTOMLEFT`.
    BottomLeft,
    /// `WMSZ_BOTTOMRIGHT`.
    BottomRight,
}

#[cfg(any(windows, test))]
impl Edge {
    /// The edge `WMSZ_*` `value` names (winuser.h: 1 left to 8 bottom right).
    pub(crate) fn of_wmsz(value: usize) -> Option<Edge> {
        Some(match value {
            1 => Edge::Left,
            2 => Edge::Right,
            3 => Edge::Top,
            4 => Edge::TopLeft,
            5 => Edge::TopRight,
            6 => Edge::Bottom,
            7 => Edge::BottomLeft,
            8 => Edge::BottomRight,
            _ => return None,
        })
    }

    /// The side the drag leads by: a side edge's width, the top or bottom edge's height, a
    /// corner's both.
    fn lead(self) -> Lead {
        match self {
            Edge::Left | Edge::Right => Lead::Width,
            Edge::Top | Edge::Bottom => Lead::Height,
            _ => Lead::Both,
        }
    }
}

/// Where Windows' sizing loop puts a window that keeps `shape`, whose person drags `edge` to the
/// frame `rect` (screen pixels, in Win32's `RECT` order: left, top, right, bottom), with
/// `chrome` the frame's borders past its content each side, in the same order: its content made the most whole steps inside the dragged size
/// ([`Units::shaped`], led by the edge), at least the fewest. The edges the person dragged give
/// up the difference, and the others stay: a drag of a side edge keeps the top edge and the
/// opposite side, a drag of the top or bottom edge the left edge and the opposite one, and a
/// corner's drag the opposite corner.
#[cfg(any(windows, test))]
pub(crate) fn shaped_drag(
    edge: Edge,
    rect: [i32; 4],
    chrome: [i32; 4],
    shape: Shape,
    units: Units,
) -> [i32; 4] {
    let [left, top, right, bottom] = rect;
    let content = (
        right - left - chrome[0] - chrome[2],
        bottom - top - chrome[1] - chrome[3],
    );
    let (w, h) = units.shaped(content, shape, edge.lead());
    let (w, h) = (w + chrome[0] + chrome[2], h + chrome[1] + chrome[3]);
    let from_left = |left: i32| (left, left + w);
    let from_right = |right: i32| (right - w, right);
    let from_top = |top: i32| (top, top + h);
    let from_bottom = |bottom: i32| (bottom - h, bottom);
    let ((l, r), (t, b)) = match edge {
        Edge::Left => (from_right(right), from_top(top)),
        Edge::Right => (from_left(left), from_top(top)),
        Edge::Top => (from_left(left), from_bottom(bottom)),
        Edge::Bottom => (from_left(left), from_top(top)),
        Edge::TopLeft => (from_right(right), from_bottom(bottom)),
        Edge::TopRight => (from_left(left), from_bottom(bottom)),
        Edge::BottomLeft => (from_right(right), from_top(top)),
        Edge::BottomRight => (from_left(left), from_top(top)),
    };
    [l, t, r, b]
}

/// The content size, in `units`, of a windowed window for a guest mode `mode`, on a screen whose
/// usable bounds are `usable` in those units, where known: a guest pixel per host point
/// ([`geometry::initial_content_size`]), shrunk to fit the usable bounds less
/// `title_room` points, on whole pixels, made smaller where it takes that to come to a multiple
/// of [`geometry::MODE_WIDTH_STEP`] pixels wide and of [`geometry::MODE_HEIGHT_STEP`] high, and
/// at least [`MIN_CONTENT`] points. The guest is offered the window's pixels rounded down to
/// those steps ([`geometry::offered_mode`]), so such a window shows the guest's whole mode, with
/// no black beside it.
pub(crate) fn windowed_size(
    mode: (u16, u16),
    usable: Option<(i32, i32)>,
    title_room: f64,
    units: Units,
) -> (i32, i32) {
    let per_point = units.per_point();
    let room = usable.map_or((0.0, 0.0), |(w, h)| {
        (
            f64::from(w) / per_point,
            f64::from(h) / per_point - title_room,
        )
    });
    let (width, height) = geometry::initial_content_size(mode, room);
    let min = units.min_content();
    (
        units.aligned(
            units.whole(width).max(min.0),
            min.0,
            geometry::MODE_WIDTH_STEP,
        ),
        units.aligned(
            units.whole(height).max(min.1),
            min.1,
            geometry::MODE_HEIGHT_STEP,
        ),
    )
}

/// [`windowed_size`] for a window that keeps `shape`: the most whole steps of it inside that
/// size, whose pixels SDL makes exactly those steps ([`Units::shaped`]).
pub(crate) fn windowed_size_shaped(
    mode: (u16, u16),
    usable: Option<(i32, i32)>,
    title_room: f64,
    units: Units,
    shape: Shape,
) -> (i32, i32) {
    let per_point = units.per_point();
    let room = usable.map_or((0.0, 0.0), |(w, h)| {
        (
            f64::from(w) / per_point,
            f64::from(h) / per_point - title_room,
        )
    });
    let (width, height) = geometry::initial_content_size(mode, room);
    units.shaped((units.whole(width), units.whole(height)), shape, Lead::Both)
}

/// `size`, a content size in `units` the person gave a window, made the largest up to it whose
/// pixels are a multiple of [`geometry::MODE_WIDTH_STEP`] wide and of
/// [`geometry::MODE_HEIGHT_STEP`] high, and at least [`MIN_CONTENT`] points: the size whose
/// pixels the guest is offered whole ([`geometry::offered_mode`]), so the image fills the window
/// with no black beside it.
#[cfg(any(windows, test))]
pub(crate) fn offered_size(size: (i32, i32), units: Units) -> (i32, i32) {
    let min = units.min_content();
    (
        units.aligned(size.0, min.0, geometry::MODE_WIDTH_STEP),
        units.aligned(size.1, min.1, geometry::MODE_HEIGHT_STEP),
    )
}

/// Where a window whose content the person resized from position `was` to `size` at `position`
/// goes as its size is made `fitted`, all in SDL's sizes: where the person moved its left edge
/// (its position's x changed) its right edge stays, and where the top edge, its bottom edge, so a
/// drag of the left or top edge trims the edge the person dragged, as a drag of the right or
/// bottom edge does.
#[cfg(any(windows, test))]
pub(crate) fn fitted_position(
    was: (i32, i32),
    position: (i32, i32),
    size: (i32, i32),
    fitted: (i32, i32),
) -> (i32, i32) {
    let x = if position.0 == was.0 {
        position.0
    } else {
        position.0 + (size.0 - fitted.0)
    };
    let y = if position.1 == was.1 {
        position.1
    } else {
        position.1 + (size.1 - fitted.1)
    };
    (x, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A drag of the left or top edge trims that edge: the opposite edge stays where it was
    #[test]
    fn a_left_or_top_edge_drag_trims_the_edge_dragged() {
        let before = (100, 50);
        // The right edge dragged: the left edge stays, and the trim takes the right's columns.
        assert_eq!(
            fitted_position(before, (100, 50), (1645, 1000), (1632, 1000)),
            (100, 50)
        );
        // The left edge dragged from 100 to 55: the right edge stays at 1700.
        let (x, y) = fitted_position(before, (55, 50), (1645, 1000), (1632, 1000));
        assert_eq!((x, y), (68, 50));
        assert_eq!(x + 1632, 55 + 1645);
        // The top edge dragged up by 43 rows: the bottom edge stays.
        let (x, y) = fitted_position(before, (100, 7), (1600, 1043), (1600, 1042));
        assert_eq!((x, y), (100, 8));
        assert_eq!(y + 1042, 7 + 1043);
        // The top-left corner: both.
        assert_eq!(
            fitted_position(before, (55, 7), (1645, 1043), (1632, 1042)),
            (68, 8)
        );
    }

    /// A size the person gave is made the next smaller the guest is offered whole
    #[test]
    fn a_person_s_size_is_made_the_next_the_guest_is_offered_whole() {
        let pixels = Units::new(1.0, 1.0);
        assert_eq!(offered_size((1645, 1090), pixels), (1632, 1090));
        assert_eq!(offered_size((2000, 1143), pixels), (2000, 1142));
        assert_eq!(offered_size((1920, 1080), pixels), (1920, 1080));
        // SDL's sizes are pixels at a content scale too (Windows, X11).
        assert_eq!(
            offered_size((2575, 1401), Units::new(1.0, 1.5)),
            (2560, 1400)
        );
    }

    /// A second window centred on one screen opens below and right of the first, not over it, and a
    /// third past both, in points at any scale; a window elsewhere moves none
    #[test]
    fn windows_on_one_screen_open_apart() {
        let units = Units::new(1.0, 1.0);
        let first = (100, 50);
        assert_eq!(units.cascaded(first, &[]), first);
        assert_eq!(units.cascaded(first, &[first]), (124, 74));
        assert_eq!(units.cascaded(first, &[(124, 74), first]), (148, 98));
        // Placed a few pixels off by the window manager.
        assert_eq!(units.cascaded(first, &[(103, 41)]), (124, 74));
        assert_eq!(units.cascaded(first, &[(100, 300), (400, 50)]), first);
        assert_eq!(
            Units::new(1.0, 2.0).cascaded(first, &[first]),
            (148, 98)
        );
    }

    /// A screen's scale is its mode's density above 1, else its content scale
    #[test]
    fn a_screen_s_scale_is_its_density_else_its_content_scale() {
        assert_eq!(pixels_per_point(2.0, 1.0), 2.0);
        assert_eq!(pixels_per_point(1.5, 1.0), 1.5);
        assert_eq!(pixels_per_point(1.0, 2.0), 2.0);
        assert_eq!(pixels_per_point(1.0, 1.25), 1.25);
        assert_eq!(pixels_per_point(1.0, f32::NAN), 1.0);
        assert_eq!(pixels_per_point(0.0, 0.0), 1.0);
    }

    /// A window's guest is told its pixels over its points where SDL's sizes are points (Wayland:
    /// the ratio as its pixels come, not SDL's float of the scale), and where they are pixels, a
    /// density of 1 at any scale (X11, Windows), SDL's display scale of it, its screen's content
    /// scale: a Windows screen at 150% is 1.5, not 1
    #[test]
    fn a_window_s_scale_is_its_density_where_sizes_are_points_else_its_screen_s() {
        // Wayland at 2×, at 2.1 and at 1×: the density, whatever SDL's display scale says.
        assert_eq!(pixels_per_point(2.0, 2.0), 2.0);
        assert_eq!(pixels_per_point(3841.0 / 1829.0, 2.1), 3841.0 / 1829.0);
        assert_eq!(pixels_per_point(1.0, 1.0), 1.0);
        // Windows at 150% and 125%, X11 at 200%: the content scale.
        assert_eq!(pixels_per_point(1.0, 1.5), 1.5);
        assert_eq!(pixels_per_point(1.0, 1.25), 1.25);
        assert_eq!(pixels_per_point(1.0, 2.0), 2.0);
        // No display scale known: 1.
        assert_eq!(pixels_per_point(1.0, 0.0), 1.0);
        assert_eq!(pixels_per_point(1.0, f32::INFINITY), 1.0);
    }

    /// A window opens at a guest point per host point in SDL's sizes: points on Wayland, and on
    /// X11 pixels, the content scale of them to the point, so a window at a content scale of 2
    /// is not opened at half its size; on whole pixels, shrunk to fit, and never below the
    /// smallest content
    #[test]
    fn a_window_opens_a_guest_point_per_host_point_in_sdl_s_sizes() {
        const ROOM: f64 = 48.0;
        let fhd = (1920, 1080);
        // Wayland at 1×, and at 2×: points, the usable bounds in points.
        let wayland = Units::new(1.0, 1.0);
        assert_eq!(
            windowed_size(fhd, Some((2560, 1400)), ROOM, wayland),
            (1920, 1080)
        );
        let wayland_2x = Units::new(2.0, 1.0);
        assert_eq!(
            windowed_size(fhd, Some((1920, 1080)), ROOM, wayland_2x),
            (1832, 1032)
        );
        // Wayland at 150%: whole pixels, 1280 points of 1.5 pixels.
        let wayland_150 = Units::new(1.5, 1.0);
        assert_eq!(
            windowed_size((1280, 800), Some((1707, 960)), ROOM, wayland_150),
            (1280, 800)
        );
        // X11 at a content scale of 2: pixels, two to the point; 1920 × 1080 shrinks to fit
        // 1920 × 1008 points, 3584 × 2016 pixels.
        let x11_2x = Units::new(1.0, 2.0);
        assert_eq!(
            windowed_size(fhd, Some((3840, 2112)), ROOM, x11_2x),
            (3584, 2016)
        );
        // 1280 × 800 fits there whole, at 2560 × 1600 pixels.
        assert_eq!(
            windowed_size((1280, 800), Some((3840, 2112)), ROOM, x11_2x),
            (2560, 1600)
        );
        // X11 at 150%: 1280 × 800 points are 1920 × 1200 pixels.
        let x11_150 = Units::new(1.0, 1.5);
        assert_eq!(
            windowed_size((1280, 800), Some((2560, 1392)), ROOM, x11_150),
            (1920, 1200)
        );
        // The smallest content, 320 × 200 points, in pixels at 2.
        assert_eq!(x11_2x.min_content(), (640, 400));
        assert_eq!(wayland_2x.min_content(), (320, 200));
        assert_eq!(windowed_size((200, 150), None, ROOM, x11_2x), (640, 400));
    }

    /// At the fractional scales desktops offer, a window opens a multiple of 16 pixels wide and an
    /// even number high, as SDL rounds its sizes to pixels: on Wayland, points made smaller until
    /// they come to such pixels; on X11, the pixels themselves
    #[test]
    fn a_window_opens_a_multiple_of_16_pixels_wide_at_fractional_scales() {
        const ROOM: f64 = 48.0;
        let modes = [
            (1920, 1080),
            (2560, 1600),
            (3840, 2160),
            (1366, 768),
            (1280, 800),
        ];
        for scale in [1.25_f32, 1.5, 1.75, 2.1] {
            // A 3840 × 2160 screen: its points on Wayland, its pixels on X11.
            let points = (
                (3840.0 / f64::from(scale)).round() as i32,
                (2160.0 / f64::from(scale)).round() as i32,
            );
            let wayland = Units::new(scale, 1.0);
            let x11 = Units::new(1.0, scale);
            for mode in modes {
                for (units, usable) in [(wayland, points), (x11, (3840, 2160))] {
                    let size = windowed_size(mode, Some(usable), ROOM, units);
                    let pixels = (units.pixels_of(size.0), units.pixels_of(size.1));
                    assert!(
                        pixels.0 % 16 == 0 && pixels.1 % 2 == 0,
                        "{mode:?} at {scale}: {size:?}, {pixels:?} pixels"
                    );
                }
            }
        }
        // Wayland at 2.1: 1570 points are 3297 pixels, and 1562 the next size down that comes to
        // a multiple of 16.
        let wayland_21 = Units::new(2.1, 1.0);
        let size = windowed_size((2560, 1600), Some((1829, 1029)), ROOM, wayland_21);
        assert_eq!(size, (1562, 981));
        assert_eq!(
            (wayland_21.pixels_of(size.0), wayland_21.pixels_of(size.1)),
            (3280, 2060)
        );
        // At 1.5: 2227 points are 3341 pixels (3340.5 rounded away from zero), 2208 are 3312.
        let wayland_15 = Units::new(1.5, 1.0);
        assert_eq!(
            windowed_size((2560, 1600), Some((2560, 1440)), ROOM, wayland_15),
            (2208, 1392)
        );
        assert_eq!(wayland_15.pixels_of(2208), 3312);
        // X11 at 2.1: 3660 × 2059 pixels, 3648 wide and one fewer high.
        let x11_21 = Units::new(1.0, 2.1);
        assert_eq!(
            windowed_size((1920, 1080), Some((3840, 2160)), ROOM, x11_21),
            (3648, 2058)
        );
        // The ten sizes from 965 to 974 points are odd at 2.1 (2027 to 2045 pixels); 964 is even,
        // and 960 the first below 975 that comes to a multiple of 16.
        assert_eq!(wayland_21.aligned(974, 200, 2), 964);
        assert_eq!(wayland_21.pixels_of(964), 2024);
        assert_eq!(wayland_21.aligned(974, 200, 16), 960);
        assert_eq!(wayland_21.pixels_of(960), 2016);
    }

    fn shape(w: u32, h: u32) -> Shape {
        Shape::new(w, h).unwrap_or_else(|e| unreachable!("{e}"))
    }

    /// A window that keeps a shape opens at whole steps of it in pixels, at any scale: on
    /// Wayland in points whose pixels are those steps, on X11 and Windows in the pixels
    /// themselves; at 16:9 and 1920 x 1080 where that fits whole
    #[test]
    fn a_shaped_window_opens_at_whole_steps_at_any_scale() {
        const ROOM: f64 = 48.0;
        let sixteen_nine = shape(16, 9);
        assert_eq!(
            windowed_size_shaped(
                (1920, 1080),
                Some((2560, 1400)),
                ROOM,
                Units::new(1.0, 1.0),
                sixteen_nine
            ),
            (1920, 1080)
        );
        for s in [
            shape(16, 9),
            shape(16, 10),
            shape(4, 3),
            shape(64, 27),
            shape(7, 3),
        ] {
            let mode = s.default_size();
            let mode = (mode.0 as u16, mode.1 as u16);
            for scale in [1.0_f32, 1.25, 1.5, 1.75, 2.0, 2.1] {
                let points = (
                    (3840.0 / f64::from(scale)).round() as i32,
                    (2160.0 / f64::from(scale)).round() as i32,
                );
                let wayland = Units::new(scale, 1.0);
                let x11 = Units::new(1.0, scale);
                for (units, usable) in [(wayland, points), (x11, (3840, 2160))] {
                    let size = windowed_size_shaped(mode, Some(usable), ROOM, units, s);
                    let pixels = units.pixels_of_size(size);
                    assert!(s.holds(pixels), "{s:?} at {scale}: {size:?}, {pixels:?}");
                }
            }
        }
    }

    /// The most whole steps inside a size, in SDL's sizes, at the scales desktops offer: the
    /// pixels SDL makes of the size taken are whole steps, never fewer than the window's smallest
    /// ([`Units::fewest`]: the fewest steps that reach the smallest content and have a size in
    /// SDL's sizes), and inside the size given wherever more than the smallest fit in it. At 1.25,
    /// 4:3's fewest steps, 21 (336 x 252 pixels), have no size in points, nor 22: the smallest is
    /// 23 steps
    #[test]
    fn a_shaped_size_is_whole_steps_in_pixels_at_any_scale() {
        for s in [
            shape(16, 9),
            shape(16, 10),
            shape(4, 3),
            shape(64, 27),
            shape(7, 3),
        ] {
            for scale in [1.0_f32, 1.25, 1.5, 1.75, 2.0, 2.1, 2.25] {
                for units in [Units::new(scale, 1.0), Units::new(1.0, scale)] {
                    let least = units.pixels_of_size(units.fewest(s)).0 / s.step().0;
                    assert!(least >= units.fewest_steps(s), "{s:?} {scale}");
                    for w in (300..2600).step_by(37) {
                        for h in (200..1600).step_by(41) {
                            let shaped = units.shaped((w, h), s, Lead::Both);
                            let pixels = units.pixels_of_size(shaped);
                            assert!(s.holds(pixels), "{s:?} {scale}: {w}x{h} -> {shaped:?}");
                            let steps = pixels.0 / s.step().0;
                            assert!(steps >= least, "{s:?} {scale}: {w}x{h}");
                            if steps > least {
                                assert!(shaped.0 <= w && shaped.1 <= h, "{w}x{h} {shaped:?}");
                            }
                        }
                    }
                }
            }
        }
        // At 1.5, 16:9's 2 steps (64 x 36 pixels) have no size in points.
        assert_eq!(Units::new(1.5, 1.0).size_of(64), None);
        assert_eq!(Units::new(1.5, 1.0).size_of(96), Some(64));
        let wayland_125 = Units::new(1.25, 1.0);
        assert_eq!(wayland_125.fewest_steps(shape(4, 3)), 21);
        assert_eq!(
            wayland_125.pixels_of_size(wayland_125.fewest(shape(4, 3))),
            (368, 276)
        );
    }

    /// A Windows drag of each edge and corner keeps the shape at every rectangle it passes
    /// through: the content is whole steps, the dragged edges give up the difference, and the
    /// opposite ones stay where they were
    #[test]
    fn a_windows_drag_keeps_the_shape_and_the_edges_not_dragged() {
        let s = shape(16, 9);
        let chrome = [8, 31, 8, 8];
        let start = [100, 100, 100 + 1920 + 16, 100 + 1080 + 39];
        for units in [Units::new(1.0, 1.0), Units::new(1.0, 1.5)] {
            for edge in [
                Edge::Left,
                Edge::Right,
                Edge::Top,
                Edge::TopLeft,
                Edge::TopRight,
                Edge::Bottom,
                Edge::BottomLeft,
                Edge::BottomRight,
            ] {
                let mut rect = start;
                for delta in [-7, -33, -1, -150, 12, 260, 3, -900, 40, 1] {
                    // The pointer moves the dragged edges by `delta`.
                    let [mut l, mut t, mut r, mut b] = rect;
                    match edge {
                        Edge::Left => l -= delta,
                        Edge::Right => r += delta,
                        Edge::Top => t -= delta,
                        Edge::Bottom => b += delta,
                        Edge::TopLeft => (l, t) = (l - delta, t - delta),
                        Edge::TopRight => (r, t) = (r + delta, t - delta),
                        Edge::BottomLeft => (l, b) = (l - delta, b + delta),
                        Edge::BottomRight => (r, b) = (r + delta, b + delta),
                    }
                    let sized = shaped_drag(edge, [l, t, r, b], chrome, s, units);
                    let content = (
                        (sized[2] - sized[0] - 16) as u64,
                        (sized[3] - sized[1] - 39) as u64,
                    );
                    assert!(s.holds(content), "{edge:?} {delta}: {content:?}");
                    let kept = match edge {
                        Edge::Left => [None, Some(rect[1]), Some(rect[2]), None],
                        Edge::Right => [Some(rect[0]), Some(rect[1]), None, None],
                        Edge::Top => [Some(rect[0]), None, None, Some(rect[3])],
                        Edge::Bottom => [Some(rect[0]), Some(rect[1]), None, None],
                        Edge::TopLeft => [None, None, Some(rect[2]), Some(rect[3])],
                        Edge::TopRight => [Some(rect[0]), None, None, Some(rect[3])],
                        Edge::BottomLeft => [None, Some(rect[1]), Some(rect[2]), None],
                        Edge::BottomRight => [Some(rect[0]), Some(rect[1]), None, None],
                    };
                    for (side, kept) in kept.iter().enumerate() {
                        if let Some(at) = kept {
                            assert_eq!(sized[side], *at, "{edge:?} {delta}: side {side}");
                        }
                    }
                    rect = sized;
                }
            }
        }
        assert_eq!(Edge::of_wmsz(1), Some(Edge::Left));
        assert_eq!(Edge::of_wmsz(8), Some(Edge::BottomRight));
        assert_eq!(Edge::of_wmsz(9), None);
    }
}
