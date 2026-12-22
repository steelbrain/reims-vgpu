//! Where the guest's image sits in a window, and where the pointer is on it.
//!
//! Every value here is in the view's own space, y down: the origin is the view's top left, as
//! in a flipped `NSView`. Points are `f64`; the drawable's pixels are whole numbers
//! ([`PixelRect`]). The one exception is [`resized_frame`], which places a window on its screen,
//! in the screen's points, y down too.
//!
//! The image is the guest mode aspect-fit into the view, less its insets (a screen's camera
//! housing), centred between black bars; a guest mode of the view's ratio to within its steps (a
//! smaller mode the reims-graphics display offers, or its larger one, `reims-vgpu-graphics`'
//! `display::offered_modes`) fills it. It is fitted in the drawable's pixels, so its edges fall on
//! whole pixels, and
//! [`Layout::image`] is that pixel rectangle again in points. The pointer is mapped through the
//! same rectangle, so the guest pixel under the host's pointer is the one drawn there, and the
//! guest's cursor is drawn at the image's scale ([`cursor_points_per_pixel`]).
//!
//! **The guest's modes are a multiple of 16 pixels wide** ([`MODE_WIDTH_STEP`], [`offered_mode`]).
//! The guest's desktop surfaces are its mode's width in BGRA8 pixels, 4 bytes each, and a
//! surface over the guest's RAM is drawn in place only where each of its rows starts and ends on
//! a line of the GPU's memory: on Intel's Vulkan driver (ANV) a render pass writes back whole
//! 64-byte lines, so the bytes past a row's last pixel on its last line would be written too.
//! 16 pixels are 64 bytes. Measured by metal2vulkan's lane on an Iris Xe
//! (2026-11-07): the guest's 3662-pixel desktop surface, 14648 bytes a row (ending 56 bytes
//! into a line), stayed a copy of the guest's pages, 2.54 ms of the GPU's time a plain frame and
//! 3.94 ms a frame that reads its own pixels. Padding a row's bytes alone does not help: the
//! row's last line still holds bytes past its last pixel.
//!
//! **A window may keep a shape** ([`Shape`]): a ratio, the resolution setting's `16:9`. Every size
//! it takes while the person drags it is then a whole number of the shape's step, the least size
//! of the ratio a multiple of 16 wide and even high, so the guest is offered the window's pixels
//! whole ([`offered_mode_shaped`]) and the image fills the window, unscaled, with no black beside
//! it. Where the system picks the size (zoom, full screen, tiling), the image's place is the
//! largest size of whole steps inside it, centred between black bars ([`layout_shaped`]), and that
//! is the mode the guest is offered: the shape is exact there too.

use crate::config::{BUTTON_EXTRA, BUTTON_LEFT, BUTTON_MIDDLE, BUTTON_RIGHT, BUTTON_SIDE};
use crate::handle::{ImagePlace, PixelRect};

/// A rectangle in points, y down.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    /// Points from the left.
    pub x: f64,
    /// Points from the top.
    pub y: f64,
    /// Points wide.
    pub width: f64,
    /// Points high.
    pub height: f64,
}

/// Room kept clear at each edge of a view, in points: the image is fitted inside it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Insets {
    /// From the top (a camera housing's height).
    pub top: f64,
    /// From the left.
    pub left: f64,
    /// From the bottom.
    pub bottom: f64,
    /// From the right.
    pub right: f64,
}

/// Where a view's drawable and image are, for one size, scale and guest mode.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Layout {
    /// The drawable's size in pixels, width then height: the view's bounds times its backing
    /// scale, rounded, at least 1×1.
    pub drawable: (u64, u64),
    /// The image, in the view's points.
    pub image: Rect,
    /// The image, in the drawable's pixels: inside the drawable, and inside the insets unless
    /// they leave no room.
    pub pixels: PixelRect,
    /// The image's columns and rows the drawable's right and bottom edges cut off, past
    /// [`Layout::pixels`]: none but in a window that fills its screen ([`Layout::filling`]).
    pub cut: (u64, u64),
    /// The drawable's pixels a point: the view's backing scale, 1 where it is not a positive
    /// number.
    pub scale: f64,
    /// The pixels a host point of the screen the view is on, which the reims-graphics display
    /// tells its guest: [`Layout::scale`] where the view's points are the host's (AppKit's, and
    /// SDL's on Wayland), and the screen's own scale where they are the screen's pixels (SDL's on
    /// X11 and Windows, whose drawable is a pixel a point at any scale:
    /// [`Layout::on_screen_of`]).
    pub screen_scale: f64,
}

impl Layout {
    /// This layout on a screen of `scale` pixels a host point ([`Layout::screen_scale`]), its
    /// drawable, image and pixels unchanged; a `scale` that is not a positive number keeps the
    /// layout's own.
    pub fn on_screen_of(self, scale: f64) -> Layout {
        Layout {
            screen_scale: valid_scale_or(scale, self.screen_scale),
            ..self
        }
    }

    /// This layout, of a window with no insets and no shape, for a window that fills its screen:
    /// where the guest's mode `guest` is larger than the drawable by a point's pixels at most
    /// either way ([`cut_of`]), as the mode offered such a window is ([`offered_mode_filling`]),
    /// it is drawn a guest pixel to a pixel at the drawable's top left, and the drawable's edges
    /// cut off the rest ([`Layout::cut`]). Scaled into the drawable it would be soft all over. Any
    /// other mode is laid out as in every window: one larger by more than that is scaled whole.
    pub fn filling(self, guest: Option<(u16, u16)>) -> Layout {
        let Some((width, height)) = guest.filter(|&(w, h)| w > 0 && h > 0) else {
            return self;
        };
        let mode = (u64::from(width), u64::from(height));
        let beside = (
            self.drawable.0.saturating_sub(mode.0),
            self.drawable.1.saturating_sub(mode.1),
        );
        match cut_of(mode, self.drawable, self.screen_scale) {
            Some(cut)
                if cut != (0, 0) && beside.0 < MODE_WIDTH_STEP && beside.1 < MODE_HEIGHT_STEP =>
            {
                let pixels = PixelRect {
                    x: 0,
                    y: 0,
                    width: mode.0 - cut.0,
                    height: mode.1 - cut.1,
                };
                Layout {
                    image: in_points(pixels, self.scale),
                    pixels,
                    cut,
                    ..self
                }
            }
            _ => self,
        }
    }

    /// Where the image is drawn in the drawable, with what its edges cut off.
    pub fn place(&self) -> ImagePlace {
        ImagePlace {
            region: self.pixels,
            cut: self.cut,
        }
    }
}

/// How many columns and rows `size` has past `drawable`, where they are a point's pixels at most
/// either way at `scale` pixels a point; `None` where they are more. The one bound of the mode
/// offered a window that fills its screen ([`offered_mode_filling`]) and of the image that window
/// cuts ([`Layout::filling`]).
fn cut_of(size: (u64, u64), drawable: (u64, u64), scale: f64) -> Option<(u64, u64)> {
    let point = to_pixels(1.0, valid_scale(scale));
    let past = (
        size.0.saturating_sub(drawable.0),
        size.1.saturating_sub(drawable.1),
    );
    (past.0 <= point && past.1 <= point).then_some(past)
}

/// `pixels` of a drawable of `scale` pixels a point, in points.
fn in_points(pixels: PixelRect, scale: f64) -> Rect {
    Rect {
        x: as_f64(pixels.x) / scale,
        y: as_f64(pixels.y) / scale,
        width: as_f64(pixels.width) / scale,
        height: as_f64(pixels.height) / scale,
    }
}

/// `value` where it is finite and not below 0, else 0.
fn non_negative(value: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

/// `scale` where it is finite and above 0, else 1.
fn valid_scale(scale: f64) -> f64 {
    valid_scale_or(scale, 1.0)
}

/// `scale` where it is finite and above 0, else `otherwise`.
fn valid_scale_or(scale: f64, otherwise: f64) -> f64 {
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        otherwise
    }
}

/// Points to whole pixels: `points × scale`, rounded, never below 0.
fn to_pixels(points: f64, scale: f64) -> u64 {
    (non_negative(points) * scale).round() as u64
}

/// Whole pixels as a float, for the fit's arithmetic.
fn as_f64(pixels: u64) -> f64 {
    pixels as f64
}

/// The view's layout: its bounds in points `(width, height)`, its backing scale (pixels per
/// point), the room kept clear at its edges, and the guest's mode `(width, height)` once the
/// guest has set one.
///
/// The drawable is the bounds in pixels. The image is the guest mode aspect-fit into the
/// drawable less the insets (in points, so scaled with the bounds), on whole pixels, centred;
/// where the insets leave no room it is fitted into the whole drawable. With no guest mode yet
/// (or an empty one) the image is that whole area.
pub fn layout(bounds: (f64, f64), scale: f64, insets: Insets, guest: Option<(u16, u16)>) -> Layout {
    layout_shaped(bounds, scale, insets, guest, None)
}

/// [`layout`] for a window that keeps `shape` ([`Shape`]), where it keeps one: the image's
/// place is then the largest size of whole steps of the shape in the area, centred on whole
/// pixels between black bars ([`Shape::place_in`]), which is the whole area where the window
/// is a whole number of steps. A guest mode of the shape fills the place, unscaled where it is
/// the place's size; a mode of another ratio (a boot mode, before the guest takes the display's)
/// is fitted into the area as [`layout`] fits it. An area smaller than one step is laid out as
/// [`layout`] lays it out.
pub fn layout_shaped(
    bounds: (f64, f64),
    scale: f64,
    insets: Insets,
    guest: Option<(u16, u16)>,
    shape: Option<Shape>,
) -> Layout {
    let scale = valid_scale(scale);
    let drawable = (
        to_pixels(bounds.0, scale).max(1),
        to_pixels(bounds.1, scale).max(1),
    );
    let (left, top) = (to_pixels(insets.left, scale), to_pixels(insets.top, scale));
    let (right, bottom) = (
        to_pixels(insets.right, scale),
        to_pixels(insets.bottom, scale),
    );
    let inset_width = drawable.0.saturating_sub(left).saturating_sub(right);
    let inset_height = drawable.1.saturating_sub(top).saturating_sub(bottom);
    let area = if inset_width == 0 || inset_height == 0 {
        PixelRect {
            x: 0,
            y: 0,
            width: drawable.0,
            height: drawable.1,
        }
    } else {
        PixelRect {
            x: left,
            y: top,
            width: inset_width,
            height: inset_height,
        }
    };
    let guest = guest.filter(|&(w, h)| w > 0 && h > 0);
    let place = shape.and_then(|shape| shape.place_in(area));
    let pixels = match (place, guest) {
        (Some(place), Some(mode)) if shape.is_some_and(|s| s.holds_ratio_of(mode)) => place,
        (Some(place), None) => place,
        (_, Some(mode)) => fit(area, mode),
        (None, None) => area,
    };
    Layout {
        drawable,
        image: in_points(pixels, scale),
        pixels,
        cut: (0, 0),
        scale,
        screen_scale: scale,
    }
}

/// The pixels the width of every mode offered the guest is a multiple of: 16 BGRA8 pixels are
/// a 64-byte line of the GPU's memory, so each row of a guest surface of the mode's width starts
/// and ends on a line (the module doc).
pub const MODE_WIDTH_STEP: u64 = 16;

/// The pixels the height of every mode offered the guest is a multiple of: the guest kext
/// offers a mode HiDPI only where its pixels halve exactly (guest/kext's `RgfxMode::hiDpi`).
pub const MODE_HEIGHT_STEP: u64 = 2;

/// The guest mode a window that keeps its size offers the guest, for a drawable of `drawable`
/// pixels: its width rounded down to a multiple of [`MODE_WIDTH_STEP`] and its height to a
/// multiple of [`MODE_HEIGHT_STEP`] (a side below its step is kept). Both halve exactly, as a
/// HiDPI mode's pixels must. A window's pixels are often neither: a resize of the person's, or a
/// borderless window at a fractional scale, as on a 3840 × 2160 screen at 2.1, the screen's
/// 1828.57 × 1028.57 points rounded to 1829 × 1029, which SDL's Wayland backend makes 3841 × 2161
/// pixels (points times the scale, rounded), offered 3840 × 2160, the screen's own pixels. The
/// layout draws that mode a guest pixel to a pixel at the drawable's top left ([`fit`]).
pub fn offered_mode(drawable: (u64, u64)) -> (u64, u64) {
    let down = |pixels: u64, step: u64| {
        if pixels >= step {
            pixels - pixels % step
        } else {
            pixels
        }
    };
    (
        down(drawable.0, MODE_WIDTH_STEP),
        down(drawable.1, MODE_HEIGHT_STEP),
    )
}

/// The guest mode a window that fills a screen of `screen` pixels offers the guest, for a drawable
/// of `drawable` pixels at `scale` pixels a point: the screen's own size, to the steps
/// ([`offered_mode`]), where the drawable is less than it by a point's pixels at most each way,
/// else the drawable's. A Wayland compositor gives a window whole points: at a fractional scale
/// that does not divide the screen, one that rounds them down gives a borderless window a little
/// less than its screen. On a 2560 × 1440 screen at 1.5, sway gives 1706 × 960 of the screen's
/// 1706.67 × 960 points, which are 2559 × 1440 pixels: rounded down to the step they would show a
/// 2544 × 1440 mode beside 15 black columns, on a screen of 2560. The layout draws the screen's
/// size a guest pixel to a pixel, and the drawable's edge cuts off its last column
/// ([`Layout::filling`]).
pub fn offered_mode_filling(drawable: (u64, u64), screen: (u64, u64), scale: f64) -> (u64, u64) {
    if cut_of(screen, drawable, scale).is_some() {
        offered_mode((drawable.0.max(screen.0), drawable.1.max(screen.1)))
    } else {
        offered_mode(drawable)
    }
}

/// The most pixels a [`Shape`]'s step may be either way. A window keeps its shape by resizing in
/// whole steps, so a shape of a larger step would resize in jumps of more than this: such a
/// shape is refused ([`ShapeRefused::StepTooLarge`]). Of the shapes of screens, 16:9 steps by
/// 32 x 18, 16:10 by 16 x 10, 4:3 by 16 x 12, 21:9 (7:3) by 112 x 48, 32:9 by 64 x 18 and
/// 64:27 by 128 x 54; 43:18 (3440 x 1440) steps by 688 x 288, and is refused.
pub const SHAPE_STEP_MAX: u64 = 256;

/// The most rows a window of a [`Shape`] opens at where it is given no size
/// ([`Shape::default_size`]): the default resolution's, 1920 x 1080.
pub const SHAPE_DEFAULT_HEIGHT: u64 = 1080;

/// A ratio a window keeps, `width:height`, reduced (the resolution setting's `16:9`), with its
/// step: the smallest size of the ratio whose width is a multiple of [`MODE_WIDTH_STEP`] and
/// whose height a multiple of [`MODE_HEIGHT_STEP`], the steps of every mode the guest is offered
/// ([`offered_mode`]). Every size of exactly that ratio that the guest can be offered whole is a
/// whole number of steps, and each whole number of steps is one: the ratio is reduced, so a size
/// of it is `m` times the ratio, whose width is a multiple of 16 exactly where `m` is a multiple of
/// `16 / gcd(width, 16)`, and whose height is even exactly where `m` is a multiple of
/// `2 / gcd(height, 2)`. A window of a shape takes only whole numbers of steps while the person
/// drags it, so the guest is offered the window's pixels whole, of the shape, and the image fills
/// the window, unscaled, at every size a drag passes through.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Shape {
    /// The ratio, reduced: its width, then its height.
    ratio: (u32, u32),
    /// The step, in pixels: its width, then its height.
    step: (u64, u64),
}

/// Why a ratio is not a [`Shape`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapeRefused {
    /// A side of 0.
    Empty,
    /// Its step is more than [`SHAPE_STEP_MAX`] pixels either way.
    StepTooLarge {
        /// The ratio, reduced.
        ratio: (u32, u32),
        /// Its step.
        step: (u64, u64),
    },
}

impl std::fmt::Display for ShapeRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ShapeRefused::Empty => f.write_str("a ratio's sides are each at least 1"),
            ShapeRefused::StepTooLarge { ratio, step } => write!(
                f,
                "{}:{} keeps its shape in steps of {} x {} pixels, more than {SHAPE_STEP_MAX}",
                ratio.0, ratio.1, step.0, step.1
            ),
        }
    }
}

/// The greatest common divisor of `a` and `b`; `a` where `b` is 0.
fn gcd(a: u64, b: u64) -> u64 {
    let (mut a, mut b) = (a, b);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The step of the reduced ratio `ratio` ([`Shape`]): `k` times the ratio, where `k` is the least
/// common multiple of `16 / gcd(width, 16)` and `2 / gcd(height, 2)`.
pub fn shape_step(ratio: (u32, u32)) -> (u64, u64) {
    let (a, b) = (u64::from(ratio.0), u64::from(ratio.1));
    let for_width = MODE_WIDTH_STEP / gcd(a, MODE_WIDTH_STEP);
    let for_height = MODE_HEIGHT_STEP / gcd(b, MODE_HEIGHT_STEP);
    let k = for_width / gcd(for_width, for_height) * for_height;
    (k * a, k * b)
}

/// Which side of a window the person's drag sizes it by ([`Shape::steps_led`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lead {
    /// Its width: a drag of its left or right edge.
    Width,
    /// Its height: a drag of its top or bottom edge.
    Height,
    /// Both: a drag of a corner. The window takes the size of whole steps inside the size the
    /// drag gives, so it never runs past the pointer.
    Both,
}

impl Shape {
    /// The shape of the ratio `width:height`, reduced; refused where a side is 0 or the step is
    /// more than [`SHAPE_STEP_MAX`] pixels either way.
    pub fn new(width: u32, height: u32) -> Result<Shape, ShapeRefused> {
        if width == 0 || height == 0 {
            return Err(ShapeRefused::Empty);
        }
        let divisor = gcd(u64::from(width), u64::from(height));
        let ratio = (
            u32::try_from(u64::from(width) / divisor).unwrap_or(u32::MAX),
            u32::try_from(u64::from(height) / divisor).unwrap_or(u32::MAX),
        );
        let step = shape_step(ratio);
        if step.0 > SHAPE_STEP_MAX || step.1 > SHAPE_STEP_MAX {
            return Err(ShapeRefused::StepTooLarge { ratio, step });
        }
        Ok(Shape { ratio, step })
    }

    /// The ratio, reduced.
    pub fn ratio(self) -> (u32, u32) {
        self.ratio
    }

    /// The step, in pixels.
    pub fn step(self) -> (u64, u64) {
        self.step
    }

    /// The size of `steps` steps, in pixels.
    pub fn of(self, steps: u64) -> (u64, u64) {
        (
            self.step.0.saturating_mul(steps),
            self.step.1.saturating_mul(steps),
        )
    }

    /// How many steps the largest size of whole steps inside `size` pixels has: 0 where not one
    /// fits.
    pub fn steps_in(self, size: (u64, u64)) -> u64 {
        (size.0 / self.step.0).min(size.1 / self.step.1)
    }

    /// The largest size of whole steps inside `size` pixels, `None` where not one step fits.
    pub fn largest_in(self, size: (u64, u64)) -> Option<(u64, u64)> {
        let steps = self.steps_in(size);
        (steps > 0).then(|| self.of(steps))
    }

    /// Whether `size` pixels is a whole number of steps, one at least.
    pub fn holds(self, size: (u64, u64)) -> bool {
        let steps = size.0 / self.step.0;
        steps > 0 && self.of(steps) == size
    }

    /// Whether a guest mode `mode` is of the shape's ratio exactly.
    pub fn holds_ratio_of(self, mode: (u16, u16)) -> bool {
        let (a, b) = (u64::from(self.ratio.0), u64::from(self.ratio.1));
        mode.0 > 0 && u64::from(mode.0) * b == u64::from(mode.1) * a
    }

    /// The image's place in `area`: the largest size of whole steps inside it, centred on whole
    /// pixels (to within half a pixel), the rest black; `None` where not one step fits.
    pub fn place_in(self, area: PixelRect) -> Option<PixelRect> {
        let (width, height) = self.largest_in((area.width, area.height))?;
        Some(PixelRect {
            x: area.x + (area.width - width) / 2,
            y: area.y + (area.height - height) / 2,
            width,
            height,
        })
    }

    /// The size a window of the shape opens at where it is given none: the largest of whole steps
    /// at most [`SHAPE_DEFAULT_HEIGHT`] high, one step at least. 16:9 opens at 1920 x 1080, 16:10
    /// at 1728 x 1080, 4:3 at 1440 x 1080, 64:27 at 2560 x 1080.
    pub fn default_size(self) -> (u64, u64) {
        self.of((SHAPE_DEFAULT_HEIGHT / self.step.1).max(1))
    }

    /// The size a window of the shape opens at for the size `asked` it is given, where it is given
    /// one: the largest of whole steps inside it, one step at least; else [`Shape::default_size`].
    pub fn opening(self, asked: Option<(u16, u16)>) -> (u64, u64) {
        match asked.filter(|&(w, h)| w > 0 && h > 0) {
            Some((w, h)) => self.of(self.steps_in((u64::from(w), u64::from(h))).max(1)),
            None => self.default_size(),
        }
    }

    /// The fewest steps a window of the shape takes, where its content may be no smaller than
    /// `min` pixels: the fewest that reach `min` on one side at least, one at least. On both sides
    /// would make a window of a tall or wide shape larger than its screen.
    pub fn min_steps(self, min: (u64, u64)) -> u64 {
        min.0
            .div_ceil(self.step.0)
            .min(min.1.div_ceil(self.step.1))
            .max(1)
    }

    /// How many steps a window the person drags to `size` pixels takes, led by `lead`: the steps
    /// its width holds, or its height, or the fewer of the two for a corner, never fewer than
    /// `fewest` ([`Shape::min_steps`]).
    pub fn steps_led(self, size: (u64, u64), lead: Lead, fewest: u64) -> u64 {
        let by_width = size.0 / self.step.0;
        let by_height = size.1 / self.step.1;
        let steps = match lead {
            Lead::Width => by_width,
            Lead::Height => by_height,
            Lead::Both => by_width.min(by_height),
        };
        steps.max(fewest)
    }

    /// How a drag from `current` pixels to `proposed` leads ([`Lead`]): by the side that changed,
    /// or by both where both did, or neither.
    pub fn lead_of(current: (u64, u64), proposed: (u64, u64)) -> Lead {
        match (proposed.0 != current.0, proposed.1 != current.1) {
            (true, false) => Lead::Width,
            (false, true) => Lead::Height,
            _ => Lead::Both,
        }
    }
}

/// The guest mode a window that keeps `shape` offers first for a drawable of `drawable` pixels:
/// the largest size of whole steps inside it ([`Shape::largest_in`]), which is the whole drawable
/// where the window is a whole number of steps; where not one step fits, [`offered_mode`]'s.
pub fn offered_mode_shaped(drawable: (u64, u64), shape: Shape) -> (u64, u64) {
    shape
        .largest_in(drawable)
        .unwrap_or_else(|| offered_mode(drawable))
}

/// The largest rectangle of `guest`'s ratio in `area`, on whole pixels, centred (to within half
/// a pixel). One side fills the area; the other is the ratio's, rounded, at least 1. A guest
/// mode of the area's pixels, or fewer by less than a step each way ([`MODE_WIDTH_STEP`],
/// [`MODE_HEIGHT_STEP`]), is drawn a guest pixel to a pixel, at the area's top left: that is the
/// mode a window offers for its pixels ([`offered_mode`]), which shows whole and unscaled,
/// beside up to 15 columns and a row of black. Otherwise a guest mode whose height is less than
/// [`MODE_HEIGHT_STEP`] rows from its width's at the area's ratio fills the area, stretched by
/// less than that step: a smaller mode a display offers is its first mode's ratio with the height
/// rounded down to the step (`reims-vgpu-graphics`' `display::offered_modes`), and a fit would
/// leave a bar of a row or more beside it.
fn fit(area: PixelRect, guest: (u16, u16)) -> PixelRect {
    let (gw, gh) = (u64::from(guest.0), u64::from(guest.1));
    if gw <= area.width
        && gh <= area.height
        && area.width - gw < MODE_WIDTH_STEP
        && area.height - gh < MODE_HEIGHT_STEP
    {
        return PixelRect {
            x: area.x,
            y: area.y,
            width: gw,
            height: gh,
        };
    }
    // The height of the guest's width at the area's ratio is gw × height / width: |gh − that| <
    // MODE_HEIGHT_STEP, times the width.
    if (gh * area.width).abs_diff(gw * area.height) < MODE_HEIGHT_STEP * area.width {
        return area;
    }
    let (aw, ah) = (as_f64(area.width), as_f64(area.height));
    let (gw, gh) = (f64::from(guest.0), f64::from(guest.1));
    let (width, height) = if aw * gh <= ah * gw {
        (
            area.width,
            ((aw * gh / gw).round() as u64).clamp(1, area.height),
        )
    } else {
        (
            ((ah * gw / gh).round() as u64).clamp(1, area.width),
            area.height,
        )
    };
    PixelRect {
        x: area.x + (area.width - width) / 2,
        y: area.y + (area.height - height) / 2,
        width,
        height,
    }
}

/// The guest pixel under `point`, for an image at `image` showing a guest mode `guest` (width,
/// height): `x` in `0..width`, `y` in `0..height`. A point outside the image holds at its
/// nearest edge, so a drag that leaves the image keeps the guest's pointer at that edge.
/// `(0, 0)` for an empty image or mode.
pub fn pointer_to_guest(point: (f64, f64), image: Rect, guest: (u16, u16)) -> (u16, u16) {
    let axis = |p: f64, origin: f64, extent: f64, size: u16| -> u16 {
        if size == 0 || extent.is_nan() || extent <= 0.0 {
            return 0;
        }
        let at = ((p - origin) / extent * f64::from(size)).floor();
        at.clamp(0.0, f64::from(size - 1)) as u16
    };
    (
        axis(point.0, image.x, image.width, guest.0),
        axis(point.1, image.y, image.height, guest.1),
    )
}

/// Whether `point` is on the image: its left and top edges are in, its right and bottom out.
pub fn contains(image: Rect, point: (f64, f64)) -> bool {
    point.0 >= image.x
        && point.0 < image.x + image.width
        && point.1 >= image.y
        && point.1 < image.y + image.height
}

/// `point` (in points) as a fraction of `image`: on each side `(point − origin) / extent`,
/// held at 0..1 (an empty or non-finite extent, or point, gives 0 on that side), and whether
/// the point is on the image at all ([`contains`]: left and top in, right and bottom out). For
/// a host-drop over a window: where over the guest's image the files fell.
pub fn normalized(point: (f64, f64), image: &Rect) -> (f64, f64, bool) {
    let axis = |at: f64, origin: f64, extent: f64| -> f64 {
        if at.is_finite() && origin.is_finite() && extent.is_finite() && extent > 0.0 {
            ((at - origin) / extent).clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    (
        axis(point.0, image.x, image.width),
        axis(point.1, image.y, image.height),
        contains(*image, point),
    )
}

/// The `BUTTON_*` bit of the host's mouse button `ns_button_number` (`NSEvent.buttonNumber`):
/// 0 left, 1 right, 2 middle, 3 and 4 the side buttons. 0 for a button past those: the guest's
/// tablet has five.
pub fn button_bit(ns_button_number: i64) -> u32 {
    match ns_button_number {
        0 => BUTTON_LEFT,
        1 => BUTTON_RIGHT,
        2 => BUTTON_MIDDLE,
        3 => BUTTON_SIDE,
        4 => BUTTON_EXTRA,
        _ => 0,
    }
}

/// A new window's content size in points, for a guest mode `guest` (width, height), with
/// `visible` the room there is for the content (the screen's visible area less the window's
/// title bar): one guest pixel per host point, shrunk with its ratio kept where it does not fit.
/// So on a Retina screen the window's drawable is twice the mode each way. At least one point
/// each way; `visible` with no room is ignored.
pub fn initial_content_size(guest: (u16, u16), visible: (f64, f64)) -> (f64, f64) {
    let (width, height) = (f64::from(guest.0), f64::from(guest.1));
    let (room_w, room_h) = (non_negative(visible.0), non_negative(visible.1));
    let shrink = if room_w > 0.0 && room_h > 0.0 && width > 0.0 && height > 0.0 {
        (room_w / width).min(room_h / height).min(1.0)
    } else {
        1.0
    };
    ((width * shrink).max(1.0), (height * shrink).max(1.0))
}

/// A window's frame `frame` resized to `size` (width, height), as a window following the guest's
/// mode is: its top left corner kept, then moved as little as it takes to be inside `visible`,
/// its screen's visible area. Where it is wider or taller than `visible`, its left or top edge is
/// `visible`'s, so its title bar stays on the screen. Both rectangles are in the screen's points,
/// y down.
pub fn resized_frame(frame: Rect, size: (f64, f64), visible: Rect) -> Rect {
    let (width, height) = size;
    // The far edge pulled back inside first, then the near edge, which wins.
    let inside =
        |at: f64, extent: f64, start: f64, room: f64| at.min(start + room - extent).max(start);
    Rect {
        x: inside(frame.x, width, visible.x, visible.width),
        y: inside(frame.y, height, visible.y, visible.height),
        width,
        height,
    }
}

/// Points of the view per guest pixel, for an image at `image` showing a guest mode `guest`:
/// the size the guest's cursor is drawn at. 1 for an empty image or mode.
pub fn cursor_points_per_pixel(image: Rect, guest: (u16, u16)) -> f64 {
    let per_pixel = image.width / f64::from(guest.0);
    if per_pixel.is_finite() && per_pixel > 0.0 {
        per_pixel
    } else {
        1.0
    }
}

/// The host cursor's image size and hot spot, in points.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CursorSize {
    /// Points wide, then high.
    pub size: (f64, f64),
    /// The hot spot, in points from the image's top left.
    pub hot_spot: (f64, f64),
}

/// The host cursor for a guest glyph `glyph` pixels (width, height) with its hot spot at
/// `hot_spot` pixels from its top left, drawn at `points_per_pixel`
/// ([`cursor_points_per_pixel`]): the guest's cursor at the size the image shows it. The hot
/// spot is kept on the glyph (a hot spot past its edge holds at the last pixel).
pub fn cursor_size(glyph: (u32, u32), hot_spot: (u16, u16), points_per_pixel: f64) -> CursorSize {
    let scale = valid_scale(points_per_pixel);
    let on_glyph = |spot: u16, extent: u32| -> f64 {
        f64::from(u32::from(spot).min(extent.saturating_sub(1)))
    };
    CursorSize {
        size: (f64::from(glyph.0) * scale, f64::from(glyph.1) * scale),
        hot_spot: (
            on_glyph(hot_spot.0, glyph.0) * scale,
            on_glyph(hot_spot.1, glyph.1) * scale,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NO_INSETS: Insets = Insets {
        top: 0.0,
        left: 0.0,
        bottom: 0.0,
        right: 0.0,
    };

    /// The ratios, and windows wide, tall and of odd sizes, at 1× and 2×.
    const GUESTS: [(u16, u16); 5] = [
        (1920, 1200),
        (2560, 1600),
        (1920, 1080),
        (1024, 768),
        (1366, 768),
    ];
    const WINDOWS: [(f64, f64); 6] = [
        (1728.0, 1080.0),
        (2000.0, 600.0),
        (500.0, 1400.0),
        (1001.0, 777.0),
        (333.5, 999.25),
        (1.0, 1.0),
    ];

    /// The image's side that does not fill the area is the guest ratio's, to within half a
    /// pixel
    fn assert_ratio(pixels: PixelRect, area: (u64, u64), guest: (u16, u16)) {
        let (gw, gh) = (f64::from(guest.0), f64::from(guest.1));
        let (w, h) = (pixels.width as f64, pixels.height as f64);
        if pixels.width == area.0 {
            assert!(
                (h - (w * gh / gw).max(1.0)).abs() <= 0.5 || pixels.height == area.1,
                "{pixels:?} in {area:?} for {guest:?}"
            );
        } else {
            assert_eq!(
                pixels.height, area.1,
                "{pixels:?} in {area:?} for {guest:?}"
            );
            assert!(
                (w - (h * gw / gh).max(1.0)).abs() <= 0.5,
                "{pixels:?} in {area:?} for {guest:?}"
            );
        }
    }

    /// 16:10, 16:9 and 4:3 guests keep their ratio in wide, tall and odd windows
    #[test]
    fn keeps_the_guest_ratio() {
        for scale in [1.0, 2.0, 3.0] {
            for window in WINDOWS {
                for guest in GUESTS {
                    let l = layout(window, scale, NO_INSETS, Some(guest));
                    assert_ratio(l.pixels, l.drawable, guest);
                }
            }
        }
        // A 16:10 guest in a wide window: full height, bars left and right.
        let l = layout((2000.0, 600.0), 1.0, NO_INSETS, Some((1920, 1200)));
        assert_eq!(
            l.pixels,
            PixelRect {
                x: 520,
                y: 0,
                width: 960,
                height: 600
            }
        );
        // A 4:3 guest in a tall window: full width, bars above and below.
        let l = layout((500.0, 1400.0), 2.0, NO_INSETS, Some((1024, 768)));
        assert_eq!(
            l.pixels,
            PixelRect {
                x: 0,
                y: 1025,
                width: 1000,
                height: 750
            }
        );
    }

    /// The image is centred between the bars, to within half a pixel
    #[test]
    fn centres_the_image() {
        for scale in [1.0, 2.0] {
            for window in WINDOWS {
                for guest in GUESTS {
                    let l = layout(window, scale, NO_INSETS, Some(guest));
                    let p = l.pixels;
                    let (left, right) = (p.x, l.drawable.0 - p.x - p.width);
                    let (top, bottom) = (p.y, l.drawable.1 - p.y - p.height);
                    assert!(right - left <= 1, "{l:?}");
                    assert!(bottom - top <= 1, "{l:?}");
                }
            }
        }
    }

    /// The image's edges fall on whole pixels, inside the drawable, and `image` is those pixels
    /// in points
    #[test]
    fn the_image_is_on_whole_pixels() {
        for scale in [1.0, 1.5, 2.0] {
            for window in WINDOWS {
                for guest in GUESTS {
                    let l = layout(window, scale, NO_INSETS, Some(guest));
                    let p = l.pixels;
                    assert!(p.width >= 1 && p.height >= 1);
                    assert!(p.x + p.width <= l.drawable.0 && p.y + p.height <= l.drawable.1);
                    let near = |a: f64, b: u64| (a * scale - b as f64).abs() < 1e-9;
                    assert!(near(l.image.x, p.x) && near(l.image.y, p.y), "{l:?}");
                    assert!(near(l.image.width, p.width), "{l:?}");
                    assert!(near(l.image.height, p.height), "{l:?}");
                }
            }
        }
    }

    /// The drawable is the bounds in pixels, rounded, and never empty
    #[test]
    fn the_drawable_is_the_bounds_in_pixels() {
        let l = layout((1728.0, 1117.0), 2.0, NO_INSETS, None);
        assert_eq!(l.drawable, (3456, 2234));
        let l = layout((100.3, 50.7), 1.0, NO_INSETS, None);
        assert_eq!(l.drawable, (100, 51));
        let l = layout((0.0, -5.0), 2.0, NO_INSETS, None);
        assert_eq!(l.drawable, (1, 1));
        let l = layout((f64::NAN, f64::INFINITY), f64::NAN, NO_INSETS, None);
        assert_eq!(l.drawable, (1, 1));
    }

    /// The layout carries the scale of the screen the window is on, which the reims-graphics
    /// display tells its guest, so the guest's density follows the screen at any window size:
    /// the view's backing scale, else, where the view's points are the screen's pixels (SDL's on
    /// X11 and Windows), the screen's own scale, the drawable and the image left as they are
    #[test]
    fn the_layout_carries_the_screen_s_scale() {
        for scale in [1.0, 1.25, 2.0, 2.1] {
            for bounds in [(800.0, 600.0), (1371.0, 800.0), (1829.0, 1000.0)] {
                let l = layout(bounds, scale, NO_INSETS, None);
                assert_eq!((l.scale, l.screen_scale), (scale, scale));
            }
        }
        assert_eq!(layout((800.0, 600.0), f64::NAN, NO_INSETS, None).scale, 1.0);
        assert_eq!(
            layout((800.0, 600.0), 0.0, NO_INSETS, None).screen_scale,
            1.0
        );
        // A Windows screen of 2560 × 1600 at 150%: SDL's sizes are its pixels, a pixel a point to
        // the drawable, and the guest is told 1.5.
        let pixels = layout((2560.0, 1600.0), 1.0, NO_INSETS, Some((2560, 1600)));
        let windows = pixels.on_screen_of(1.5);
        assert_eq!(windows.screen_scale, 1.5);
        assert_eq!(
            Layout {
                screen_scale: 1.0,
                ..windows
            },
            pixels
        );
        assert_eq!(windows.drawable, (2560, 1600));
        // A scale that is not a positive number keeps the layout's.
        assert_eq!(windows.on_screen_of(f64::NAN).screen_scale, 1.5);
        assert_eq!(pixels.on_screen_of(0.0).screen_scale, 1.0);
    }

    /// The mode offered for a drawable is its width rounded down to a multiple of 16 pixels and
    /// its height to even, and a guest at that mode is drawn a guest pixel to a pixel, at the top
    /// left, beside up to 15 columns and a row of black
    #[test]
    fn a_drawable_offers_a_mode_a_multiple_of_16_wide_drawn_unscaled() {
        assert_eq!(offered_mode((3841, 2161)), (3840, 2160));
        assert_eq!(offered_mode((3662, 2039)), (3648, 2038));
        assert_eq!(offered_mode((3663, 2040)), (3648, 2040));
        assert_eq!(offered_mode((3840, 2160)), (3840, 2160));
        assert_eq!(offered_mode((1366, 768)), (1360, 768));
        assert_eq!(offered_mode((15, 9)), (15, 8));
        assert_eq!(offered_mode((1, 1)), (1, 1));
        // Every mode a wide drawable offers starts each BGRA8 row on a 64-byte line, and halves
        // exactly.
        for width in 16..4000 {
            let (w, h) = offered_mode((width, width / 2 + 1));
            assert_eq!((w * 4) % 64, 0, "{width}");
            assert!(width - w < MODE_WIDTH_STEP && h % 2 == 0 && (w / 2) % 8 == 0);
        }
        // Borderless on a 3840 × 2160 screen at 2.1: 1829 × 1029 points, 3841 × 2161 pixels,
        // which show the 3840 × 2160 offered whole.
        let l = layout(
            (1829.0, 1029.0),
            3841.0 / 1829.0,
            NO_INSETS,
            Some((3840, 2160)),
        );
        assert_eq!(l.drawable, (3841, 2161));
        let whole = |width, height| PixelRect {
            x: 0,
            y: 0,
            width,
            height,
        };
        assert_eq!(l.pixels, whole(3840, 2160));
        // A window of 3662 × 2039 pixels shows 3648 × 2038 whole, beside 14 columns and a row.
        let l = layout((3662.0, 2039.0), 1.0, NO_INSETS, Some((3648, 2038)));
        assert_eq!(l.pixels, whole(3648, 2038));
        // A guest 16 pixels narrower, or 2 lower, is fitted as any other: centred, filling a side.
        let l = layout((3856.0, 2160.0), 1.0, NO_INSETS, Some((3840, 2160)));
        assert_eq!(l.pixels.height, 2160);
        assert_ne!(l.pixels, whole(3840, 2160));
        let l = layout((3850.0, 2162.0), 1.0, NO_INSETS, Some((3840, 2160)));
        assert_eq!(l.pixels.height, 2162);
    }

    /// A window that fills a screen whose points are not whole is offered the screen's own size
    /// where its whole points come to a little less, and shows it a guest pixel to a pixel, the
    /// drawable's edge cutting off its last column or row, with no black beside it: 1706 × 960
    /// points at 1.5 on a 2560 × 1440 screen, 2559 × 1440 pixels. The image is the drawable, and
    /// the pointer at its far corner is at the guest's last pixel. A window further from the
    /// screen's size, and one that exceeds it, is offered its own
    #[test]
    fn a_window_that_fills_a_fractional_screen_is_offered_the_screen_s_size() {
        let whole = |(width, height)| PixelRect {
            x: 0,
            y: 0,
            width,
            height,
        };
        for (points, scale, drawable, screen) in [
            ((1706.0, 960.0), 1.5, (2559, 1440), (2560, 1440)),
            ((960.0, 1706.0), 1.5, (1440, 2559), (1440, 2560)),
            ((2194.0, 1234.0), 1.75, (3840, 2160), (3840, 2160)),
            ((1828.0, 1028.0), 2.1, (3839, 2159), (3840, 2160)),
            ((1137.0, 640.0), 2.25, (2558, 1440), (2560, 1440)),
        ] {
            let offered = offered_mode_filling(drawable, screen, scale);
            assert_eq!(offered, screen, "{points:?} at {scale}");
            let mode = (offered.0 as u16, offered.1 as u16);
            let l = layout(points, scale, NO_INSETS, Some(mode)).filling(Some(mode));
            assert_eq!(l.drawable, drawable);
            assert_eq!(l.pixels, whole(drawable), "{points:?} at {scale}");
            assert_eq!(l.cut, (screen.0 - drawable.0, screen.1 - drawable.1));
            assert_eq!(l.place().image(), whole(screen), "{points:?} at {scale}");
            let near = |points: f64, pixels: u64| (points * scale - pixels as f64).abs() < 1e-6;
            assert!(near(l.image.width, drawable.0) && near(l.image.height, drawable.1));
            let far = (l.image.width - 0.1, l.image.height - 0.1);
            assert_eq!(pointer_to_guest((0.0, 0.0), l.image, mode), (0, 0));
            assert_eq!(
                pointer_to_guest(far, l.image, mode),
                (mode.0 - 1, mode.1 - 1)
            );
        }
        // Rounded up, 2561 pixels: the screen's own size already.
        assert_eq!(
            offered_mode_filling((2561, 1440), (2560, 1440), 1.5),
            (2560, 1440)
        );
        // Not the screen's size less a fraction of a point: the window's own.
        for drawable in [(2557, 1440), (2559, 1400), (1280, 720)] {
            assert_eq!(
                offered_mode_filling(drawable, (2560, 1440), 1.5),
                offered_mode(drawable)
            );
        }
        // A screen that is no multiple of 16 wide keeps the step.
        assert_eq!(
            offered_mode_filling((1365, 768), (1366, 768), 1.25),
            (1360, 768)
        );
    }

    /// A window that fills its screen cuts the image where the guest's mode is larger than the
    /// drawable by a point's pixels at most each way, 2 at a scale of 1.5, and lays out any other
    /// mode as every window does: one a pixel past that bound, and one 2% larger, are scaled
    /// whole into the window, as a mode of any size is in a window that does not fill its screen
    #[test]
    fn only_a_point_s_pixels_past_a_window_that_fills_its_screen_are_cut() {
        let lay = |mode| layout((1706.0, 960.0), 1.5, NO_INSETS, Some(mode));
        for (mode, cut) in [
            ((2560, 1440), (1, 0)),
            ((2561, 1440), (2, 0)),
            ((2561, 1442), (2, 2)),
            ((2544, 1441), (0, 1)),
        ] {
            let l = lay(mode).filling(Some(mode));
            assert_eq!((l.drawable, l.cut), ((2559, 1440), cut), "{mode:?}");
            let image = l.place().image();
            assert_eq!(
                (image.x, image.y, image.width, image.height),
                (0, 0, u64::from(mode.0), u64::from(mode.1))
            );
            assert!(l.pixels.width <= 2559 && l.pixels.height <= 1440);
            // Titled, the same mode is scaled whole.
            assert_eq!(lay(mode).cut, (0, 0), "{mode:?}");
            assert!(lay(mode).pixels.width <= 2559 && lay(mode).pixels.height <= 1440);
        }
        // A pixel past the bound either way, 2% larger, the larger mode the display offers, and
        // modes that are not larger.
        for mode in [
            (2562, 1440),
            (2560, 1443),
            (2610, 1468),
            (3408, 1916),
            (2544, 1440),
            (2240, 1260),
            (1024, 768),
        ] {
            assert_eq!(lay(mode).filling(Some(mode)), lay(mode), "{mode:?}");
        }
        for mode in [(2562, 1440), (2610, 1468), (3408, 1916)] {
            let l = lay(mode).filling(Some(mode));
            assert_eq!((l.pixels.width, l.pixels.height), l.drawable, "{mode:?}");
        }
        assert_eq!(lay((2560, 1440)).filling(None), lay((2560, 1440)));
    }

    /// A smaller mode of the window's ratio, rounded to the steps as the reims-graphics display
    /// offers it (its width a multiple of 16, its height the ratio's rounded down to even), fills
    /// the window that keeps its size, where a fit would leave a row or two of black, on a
    /// window whose pixels are a mode's and on a borderless one a pixel past it; the pointer maps
    /// through it to the guest pixel drawn under it, and the guest's cursor is drawn at its
    /// scale. A mode a row further from the ratio, or of another ratio, is fitted between bars
    #[test]
    fn a_smaller_mode_of_the_window_s_ratio_fills_it() {
        let whole = |width, height| PixelRect {
            x: 0,
            y: 0,
            width,
            height,
        };
        for (window, smaller) in [
            ((3840, 2160), [(3360, 1890), (3008, 1692), (1440, 810)]),
            ((1920, 1080), [(1680, 944), (1504, 846), (1440, 810)]),
            ((1712, 1148), [(1488, 996), (1328, 890), (1280, 858)]),
            ((3456, 2234), [(3024, 1954), (2304, 1488), (1296, 836)]),
            ((1080, 1920), [(944, 1678), (832, 1478), (800, 1422)]),
        ] {
            for scale in [1.0, 2.0] {
                let bounds = (window.0 as f64 / scale, window.1 as f64 / scale);
                for mode in smaller {
                    let l = layout(bounds, scale, NO_INSETS, Some(mode));
                    assert_eq!(
                        l.pixels,
                        whole(window.0, window.1),
                        "{mode:?} in {window:?}"
                    );
                    let far = (bounds.0 - 0.1, bounds.1 - 0.1);
                    let at = pointer_to_guest(far, l.image, mode);
                    assert_eq!(at, (mode.0 - 1, mode.1 - 1), "{mode:?} in {window:?}");
                    let mid = (bounds.0 / 2.0, bounds.1 / 2.0);
                    assert_eq!(
                        pointer_to_guest(mid, l.image, mode),
                        (mode.0 / 2, mode.1 / 2),
                        "{mode:?} in {window:?}"
                    );
                    let per_pixel = cursor_points_per_pixel(l.image, mode);
                    let want = window.0 as f64 / scale / f64::from(mode.0);
                    assert!((per_pixel - want).abs() < 1e-9, "{mode:?} in {window:?}");
                }
            }
        }
        // Borderless at 2.1 on a 3840 × 2160 screen, 3841 × 2161 pixels: filled.
        for mode in [(3360, 1890), (1440, 810)] {
            let l = layout((1829.0, 1029.0), 3841.0 / 1829.0, NO_INSETS, Some(mode));
            assert_eq!(l.pixels, whole(3841, 2161), "{mode:?}");
        }
        // Two rows from the ratio: fitted, a row of black above and below.
        let l = layout((1920.0, 1080.0), 1.0, NO_INSETS, Some((1680, 942)));
        assert_eq!(
            l.pixels,
            PixelRect {
                x: 0,
                y: 1,
                width: 1920,
                height: 1077
            }
        );
        // 16:10 in a 16:9 window: bars left and right.
        let l = layout((1920.0, 1080.0), 1.0, NO_INSETS, Some((1680, 1050)));
        assert_eq!(
            l.pixels,
            PixelRect {
                x: 96,
                y: 0,
                width: 1728,
                height: 1080
            }
        );
    }

    /// A mode larger than the window, of its ratio as the reims-graphics display offers it (the
    /// backing of a HiDPI mode: 4/3 of the window's width, a multiple of 16, and the ratio's
    /// height rounded down to even, 5120 × 2880 for 3840 × 2160), fills the window that keeps its
    /// size, on a window whose pixels are a mode's and on a borderless one a pixel past it; the
    /// pointer maps through it to the guest pixel drawn under it, and the guest's cursor is drawn
    /// at its scale, less than a drawable pixel a guest pixel
    #[test]
    fn a_larger_mode_of_the_window_s_ratio_fills_it() {
        let whole = |width, height| PixelRect {
            x: 0,
            y: 0,
            width,
            height,
        };
        for (window, larger) in [
            ((3840, 2160), (5120, 2880)),
            ((3840, 2400), (5120, 3200)),
            ((1920, 1080), (2560, 1440)),
            ((1712, 1148), (2272, 1522)),
            ((3456, 2234), (4608, 2978)),
            ((1080, 1920), (1440, 2560)),
        ] {
            for scale in [1.0, 2.0] {
                let bounds = (window.0 as f64 / scale, window.1 as f64 / scale);
                let l = layout(bounds, scale, NO_INSETS, Some(larger));
                assert_eq!(
                    l.pixels,
                    whole(window.0, window.1),
                    "{larger:?} in {window:?}"
                );
                let far = (bounds.0 - 0.1, bounds.1 - 0.1);
                let at = pointer_to_guest(far, l.image, larger);
                assert_eq!(at, (larger.0 - 1, larger.1 - 1), "{larger:?} in {window:?}");
                let mid = (bounds.0 / 2.0, bounds.1 / 2.0);
                assert_eq!(
                    pointer_to_guest(mid, l.image, larger),
                    (larger.0 / 2, larger.1 / 2),
                    "{larger:?} in {window:?}"
                );
                let per_pixel = cursor_points_per_pixel(l.image, larger);
                let want = window.0 as f64 / scale / f64::from(larger.0);
                assert!((per_pixel - want).abs() < 1e-9, "{larger:?} in {window:?}");
                assert!(per_pixel * scale < 1.0, "{larger:?} in {window:?}");
            }
        }
        // Borderless at 2.1 on a 3840 × 2160 screen, 3841 × 2161 pixels: filled.
        let l = layout(
            (1829.0, 1029.0),
            3841.0 / 1829.0,
            NO_INSETS,
            Some((5120, 2880)),
        );
        assert_eq!(l.pixels, whole(3841, 2161));
    }

    /// With no guest mode yet, the image is the whole area inside the insets
    #[test]
    fn with_no_mode_the_image_is_the_inset_area() {
        let insets = Insets {
            top: 32.0,
            ..NO_INSETS
        };
        let l = layout((1728.0, 1117.0), 2.0, insets, None);
        assert_eq!(
            l.pixels,
            PixelRect {
                x: 0,
                y: 64,
                width: 3456,
                height: 2170
            }
        );
        assert_eq!(
            l.image,
            Rect {
                x: 0.0,
                y: 32.0,
                width: 1728.0,
                height: 1085.0
            }
        );
        assert_eq!(
            layout((10.0, 10.0), 1.0, NO_INSETS, Some((0, 768)))
                .pixels
                .width,
            10
        );
    }

    /// On a screen with a camera housing (a notch-like top inset), the image fits below it
    #[test]
    fn the_image_fits_below_a_camera_housing() {
        // A borderless window on a 3456×2234 built-in screen, 32 points of housing.
        let insets = Insets {
            top: 32.0,
            ..NO_INSETS
        };
        let l = layout((1728.0, 1117.0), 2.0, insets, Some((3456, 2160)));
        assert_eq!(l.drawable, (3456, 2234));
        assert!(l.pixels.y >= 64, "{l:?}");
        assert!(l.image.y >= 32.0, "{l:?}");
        assert_ratio(l.pixels, (3456, 2170), (3456, 2160));
        // It fills the width and is centred in the 2170 rows below the housing.
        assert_eq!(
            l.pixels,
            PixelRect {
                x: 0,
                y: 64 + 5,
                width: 3456,
                height: 2160
            }
        );
        // Every edge's inset is kept.
        let insets = Insets {
            top: 10.0,
            left: 20.0,
            bottom: 30.0,
            right: 40.0,
        };
        let l = layout((1000.0, 1000.0), 1.0, insets, Some((1000, 1000)));
        assert_eq!(
            l.pixels,
            PixelRect {
                x: 20,
                y: 10 + 10,
                width: 940,
                height: 940
            }
        );
        // Insets that leave no room are ignored.
        let insets = Insets {
            top: 600.0,
            bottom: 600.0,
            ..NO_INSETS
        };
        let l = layout((1000.0, 1000.0), 1.0, insets, Some((1000, 1000)));
        assert_eq!(l.pixels.height, 1000);
    }

    /// A guest mode change re-fits the image; the drawable (the window's size) is unchanged
    #[test]
    fn a_mode_change_refits_the_image() {
        let before = layout((1200.0, 800.0), 2.0, NO_INSETS, Some((1920, 1200)));
        let after = layout((1200.0, 800.0), 2.0, NO_INSETS, Some((1024, 768)));
        assert_eq!(before.drawable, after.drawable);
        assert_eq!(
            before.pixels,
            PixelRect {
                x: 0,
                y: 50,
                width: 2400,
                height: 1500
            }
        );
        assert_eq!(
            after.pixels,
            PixelRect {
                x: 133,
                y: 0,
                width: 2133,
                height: 1600
            }
        );
        assert_ratio(after.pixels, after.drawable, (1024, 768));
    }

    /// The pointer maps to the guest pixel under it
    #[test]
    fn the_pointer_maps_to_the_guest_pixel_under_it() {
        let image = Rect {
            x: 100.0,
            y: 50.0,
            width: 960.0,
            height: 600.0,
        };
        let guest = (1920, 1200);
        assert_eq!(pointer_to_guest((100.0, 50.0), image, guest), (0, 0));
        assert_eq!(pointer_to_guest((580.0, 350.0), image, guest), (960, 600));
        assert_eq!(pointer_to_guest((100.4, 50.6), image, guest), (0, 1));
        assert_eq!(
            pointer_to_guest((1059.9, 649.9), image, guest),
            (1919, 1199)
        );
        assert!(contains(image, (100.0, 50.0)));
        assert!(contains(image, (1059.9, 649.9)));
        assert!(!contains(image, (1060.0, 300.0)));
        assert!(!contains(image, (99.9, 300.0)));
        assert!(!contains(image, (500.0, 650.0)));
        assert!(!contains(image, (500.0, 49.0)));
    }

    /// A point as a fraction of the image: centre, corners and edges in its terms, points far
    /// outside held at 0 or 1, and an empty image at 0
    #[test]
    fn a_point_normalizes_to_the_image() {
        let image = Rect {
            x: 100.0,
            y: 50.0,
            width: 960.0,
            height: 600.0,
        };
        // Centre, and the top-left corner (in, as `contains` has it).
        assert_eq!(normalized((580.0, 350.0), &image), (0.5, 0.5, true));
        assert_eq!(normalized((100.0, 50.0), &image), (0.0, 0.0, true));
        assert_eq!(normalized((100.0, 350.0), &image), (0.0, 0.5, true));
        // The right and bottom edges are out, at a fraction of 1.
        assert_eq!(normalized((1060.0, 350.0), &image), (1.0, 0.5, false));
        assert_eq!(normalized((580.0, 650.0), &image), (0.5, 1.0, false));
        assert_eq!(normalized((1060.0, 650.0), &image), (1.0, 1.0, false));
        // Just inside the far corner is in.
        let (nx, ny, inside) = normalized((1059.9, 649.9), &image);
        assert!(inside && nx < 1.0 && ny < 1.0, "{nx}, {ny}, {inside}");
        // Far outside, on either side: held at the nearest edge, and out.
        assert_eq!(normalized((-500.0, 9000.0), &image), (0.0, 1.0, false));
        assert_eq!(normalized((1e9, -1e9), &image), (1.0, 0.0, false));
        // An empty image: 0 on the empty sides, and out (no point is on it).
        let flat = Rect {
            x: 10.0,
            y: 20.0,
            width: 0.0,
            height: 600.0,
        };
        assert_eq!(normalized((10.0, 320.0), &flat), (0.0, 0.5, false));
        assert_eq!(
            normalized((10.0, 20.0), &Rect::default()),
            (0.0, 0.0, false)
        );
    }

    /// A point outside the image holds at its nearest edge, on all four sides
    #[test]
    fn the_pointer_holds_at_the_nearest_edge() {
        let image = Rect {
            x: 100.0,
            y: 50.0,
            width: 960.0,
            height: 600.0,
        };
        let guest = (1920, 1200);
        // Left, right, top, bottom.
        assert_eq!(pointer_to_guest((-500.0, 350.0), image, guest), (0, 600));
        assert_eq!(pointer_to_guest((5000.0, 350.0), image, guest), (1919, 600));
        assert_eq!(pointer_to_guest((580.0, -20.0), image, guest), (960, 0));
        assert_eq!(pointer_to_guest((580.0, 9000.0), image, guest), (960, 1199));
        // The corners, and what is not a number.
        assert_eq!(pointer_to_guest((-1.0, -1.0), image, guest), (0, 0));
        assert_eq!(pointer_to_guest((1e9, 1e9), image, guest), (1919, 1199));
        assert_eq!(pointer_to_guest((f64::NAN, f64::NAN), image, guest), (0, 0));
        // An empty image or mode.
        assert_eq!(pointer_to_guest((5.0, 5.0), Rect::default(), guest), (0, 0));
        assert_eq!(pointer_to_guest((500.0, 300.0), image, (0, 0)), (0, 0));
    }

    /// The host's buttons 0 to 4 are left, right, middle and the two side buttons
    #[test]
    fn buttons_map_to_the_five_bits() {
        assert_eq!(button_bit(0), BUTTON_LEFT);
        assert_eq!(button_bit(1), BUTTON_RIGHT);
        assert_eq!(button_bit(2), BUTTON_MIDDLE);
        assert_eq!(button_bit(3), BUTTON_SIDE);
        assert_eq!(button_bit(4), BUTTON_EXTRA);
        assert_eq!(button_bit(5), 0);
        assert_eq!(button_bit(31), 0);
        assert_eq!(button_bit(-1), 0);
        let all = [0, 1, 2, 3, 4].map(button_bit);
        assert_eq!(all.iter().fold(0, |a, b| a | b).count_ones(), 5);
    }

    /// A new window shows a guest pixel per host point
    #[test]
    fn a_new_window_shows_a_guest_point_per_host_point() {
        assert_eq!(
            initial_content_size((960, 600), (1728.0, 1080.0)),
            (960.0, 600.0)
        );
        assert_eq!(
            initial_content_size((1280, 800), (1920.0, 1050.0)),
            (1280.0, 800.0)
        );
        // On a 1× screen its drawable is the guest mode, and the image fills it.
        let size = initial_content_size((1920, 1200), (1920.0, 1200.0));
        let l = layout(size, 1.0, NO_INSETS, Some((1920, 1200)));
        assert_eq!(l.drawable, (1920, 1200));
        assert_eq!(
            l.pixels,
            PixelRect {
                x: 0,
                y: 0,
                width: 1920,
                height: 1200
            }
        );
        // 1920×1080 on a Retina screen opens at 1920×1080 points where they fit: its drawable is
        // twice the mode each way, and the image, scaled on the GPU, fills it.
        let size = initial_content_size((1920, 1080), (1920.0, 1200.0));
        assert_eq!(size, (1920.0, 1080.0));
        let l = layout(size, 2.0, NO_INSETS, Some((1920, 1080)));
        assert_eq!(l.drawable, (3840, 2160));
        assert_eq!(
            l.pixels,
            PixelRect {
                x: 0,
                y: 0,
                width: 3840,
                height: 2160
            }
        );
    }

    /// A guest larger than the screen's visible area is shrunk to fit it, ratio kept
    #[test]
    fn a_new_window_shrinks_to_the_visible_area() {
        let (w, h) = initial_content_size((1728, 1080), (1728.0, 1050.0));
        assert!(
            (w - 1680.0).abs() < 1e-9 && (h - 1050.0).abs() < 1e-9,
            "{w}x{h}"
        );
        let (w, h) = initial_content_size((3840, 2160), (1920.0, 1200.0));
        assert_eq!((w, h), (1920.0, 1080.0));
        // No room given: left at 1:1.
        assert_eq!(
            initial_content_size((1024, 768), (0.0, 0.0)),
            (1024.0, 768.0)
        );
        // Never below a point.
        assert_eq!(initial_content_size((0, 0), (100.0, 100.0)), (1.0, 1.0));
    }

    /// A window following the guest's mode keeps its top left corner where the new size fits
    #[test]
    fn a_resize_keeps_the_top_left_corner() {
        // The built-in screen's visible area below the menu bar, y down.
        let visible = Rect {
            x: 0.0,
            y: 38.0,
            width: 1728.0,
            height: 1079.0,
        };
        let frame = Rect {
            x: 100.0,
            y: 200.0,
            width: 960.0,
            height: 568.0,
        };
        let smaller = resized_frame(frame, (640.0, 428.0), visible);
        assert_eq!((smaller.x, smaller.y), (100.0, 200.0));
        assert_eq!((smaller.width, smaller.height), (640.0, 428.0));
        let larger = resized_frame(frame, (1600.0, 900.0), visible);
        assert_eq!(
            larger,
            Rect {
                x: 100.0,
                y: 200.0,
                width: 1600.0,
                height: 900.0
            }
        );
    }

    /// A window following the guest's mode is moved inside the screen's visible area, and where
    /// it does not fit, its left and top edges are the area's: its title bar stays on the screen
    #[test]
    fn a_resize_stays_in_the_visible_area() {
        // A second screen, right of the first, y down.
        let visible = Rect {
            x: 1728.0,
            y: 0.0,
            width: 1920.0,
            height: 1050.0,
        };
        let frame = Rect {
            x: 2800.0,
            y: 500.0,
            width: 700.0,
            height: 400.0,
        };
        // Past the right and bottom edges: moved left and up, just inside.
        let r = resized_frame(frame, (1000.0, 800.0), visible);
        assert_eq!((r.x, r.y), (2648.0, 250.0));
        // Wider and taller than the area: at its left and top.
        let r = resized_frame(frame, (2000.0, 1200.0), visible);
        assert_eq!((r.x, r.y), (1728.0, 0.0));
        assert_eq!((r.width, r.height), (2000.0, 1200.0));
        // Above or left of the area: moved down or right into it.
        let above = Rect {
            x: 1700.0,
            y: -30.0,
            ..frame
        };
        let r = resized_frame(above, (700.0, 400.0), visible);
        assert_eq!((r.x, r.y), (1728.0, 0.0));
    }

    /// The guest's cursor is drawn at the image's points per guest pixel, its hot spot scaled
    /// with it
    #[test]
    fn the_cursor_scales_with_the_image() {
        // A 1920-wide guest shown 960 points wide: half a point per guest pixel.
        let image = Rect {
            x: 0.0,
            y: 0.0,
            width: 960.0,
            height: 600.0,
        };
        let ppp = cursor_points_per_pixel(image, (1920, 1200));
        assert_eq!(ppp, 0.5);
        assert_eq!(
            cursor_size((64, 64), (10, 20), ppp),
            CursorSize {
                size: (32.0, 32.0),
                hot_spot: (5.0, 10.0)
            }
        );
        // The window doubled: the cursor doubles.
        let image = Rect {
            width: 1920.0,
            height: 1200.0,
            ..image
        };
        let ppp = cursor_points_per_pixel(image, (1920, 1200));
        assert_eq!(
            cursor_size((64, 64), (10, 20), ppp),
            CursorSize {
                size: (64.0, 64.0),
                hot_spot: (10.0, 20.0)
            }
        );
        // A hot spot past the glyph holds at its last pixel.
        assert_eq!(cursor_size((16, 8), (40, 40), 2.0).hot_spot, (30.0, 14.0));
        // An empty mode draws at a point per pixel.
        assert_eq!(cursor_points_per_pixel(image, (0, 0)), 1.0);
    }

    /// The shapes of screens, each with its step: the least size of the ratio a multiple of 16
    /// wide and even high; every size of the ratio the guest can be offered whole is a whole
    /// number of steps
    #[test]
    fn a_shape_steps_by_the_least_size_offered_whole() {
        for (ratio, reduced, step) in [
            ((16, 9), (16, 9), (32, 18)),
            ((16, 10), (8, 5), (16, 10)),
            ((4, 3), (4, 3), (16, 12)),
            ((64, 27), (64, 27), (128, 54)),
            ((21, 9), (7, 3), (112, 48)),
            ((32, 9), (32, 9), (64, 18)),
            ((1, 1), (1, 1), (16, 16)),
            ((9, 16), (9, 16), (144, 256)),
            ((1920, 1080), (16, 9), (32, 18)),
            ((3, 2), (3, 2), (48, 32)),
        ] {
            let shape = Shape::new(ratio.0, ratio.1).unwrap_or_else(|e| unreachable!("{e}"));
            assert_eq!(shape.ratio(), reduced, "{ratio:?}");
            assert_eq!(shape.step(), step, "{ratio:?}");
        }
        // Every ratio of sides up to 64: the step is of the ratio exactly, a multiple of 16 wide
        // and even high, and no fewer times the ratio is.
        for a in 1..=64u32 {
            for b in 1..=64u32 {
                if gcd(u64::from(a), u64::from(b)) != 1 {
                    continue;
                }
                let (w, h) = shape_step((a, b));
                assert_eq!(w * u64::from(b), h * u64::from(a), "{a}:{b}");
                assert!(
                    w % MODE_WIDTH_STEP == 0 && h % MODE_HEIGHT_STEP == 0,
                    "{a}:{b}"
                );
                let times = w / u64::from(a);
                for fewer in 1..times {
                    let (fw, fh) = (fewer * u64::from(a), fewer * u64::from(b));
                    assert!(
                        fw % MODE_WIDTH_STEP != 0 || fh % MODE_HEIGHT_STEP != 0,
                        "{a}:{b} at {fewer}"
                    );
                }
            }
        }
    }

    /// A shape whose step is more than 256 pixels either way is refused, saying its step; one of
    /// 256 is taken
    #[test]
    fn a_shape_past_the_step_bound_is_refused() {
        assert_eq!(
            Shape::new(43, 18),
            Err(ShapeRefused::StepTooLarge {
                ratio: (43, 18),
                step: (688, 288)
            })
        );
        assert_eq!(
            Shape::new(3440, 1440),
            Err(ShapeRefused::StepTooLarge {
                ratio: (43, 18),
                step: (688, 288)
            })
        );
        assert_eq!(
            Shape::new(1, 128),
            Err(ShapeRefused::StepTooLarge {
                ratio: (1, 128),
                step: (16, 2048)
            })
        );
        assert_eq!(Shape::new(0, 9), Err(ShapeRefused::Empty));
        assert_eq!(Shape::new(16, 0), Err(ShapeRefused::Empty));
        assert_eq!(
            Shape::new(9, 16).map(Shape::step),
            Ok((144, SHAPE_STEP_MAX))
        );
        assert_eq!(
            ShapeRefused::StepTooLarge {
                ratio: (43, 18),
                step: (688, 288)
            }
            .to_string(),
            "43:18 keeps its shape in steps of 688 x 288 pixels, more than 256"
        );
    }

    /// The shape opens at its largest size of whole steps up to 1080 rows, or inside the size it
    /// is given
    #[test]
    fn a_shape_opens_at_its_steps_up_to_1080_rows() {
        let shape = |w, h| Shape::new(w, h).unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(shape(16, 9).default_size(), (1920, 1080));
        assert_eq!(shape(16, 10).default_size(), (1728, 1080));
        assert_eq!(shape(4, 3).default_size(), (1440, 1080));
        assert_eq!(shape(64, 27).default_size(), (2560, 1080));
        assert_eq!(shape(7, 3).default_size(), (2464, 1056));
        assert_eq!(shape(9, 16).default_size(), (576, 1024));
        assert_eq!(shape(16, 9).opening(None), (1920, 1080));
        assert_eq!(shape(16, 9).opening(Some((2560, 1440))), (2560, 1440));
        assert_eq!(shape(16, 9).opening(Some((1000, 1000))), (992, 558));
        assert_eq!(shape(16, 9).opening(Some((10, 10))), (32, 18));
        // The fewest steps reach the smallest content on one side.
        assert_eq!(shape(16, 9).min_steps((320, 200)), 10);
        assert_eq!(shape(9, 16).min_steps((320, 200)), 1);
        assert_eq!(shape(16, 9).min_steps((0, 0)), 1);
    }

    /// Every size a drag passes through is a whole number of steps, of the shape exactly: the
    /// guest is offered the window's pixels whole and the image fills the window unscaled, with
    /// no black beside it, at each of them
    #[test]
    fn a_drag_takes_whole_steps_alone() {
        let mut seed = 0x2545_f491_u64;
        let mut next = move |below: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % below
        };
        for (w, h) in [
            (16, 9),
            (16, 10),
            (4, 3),
            (64, 27),
            (7, 3),
            (32, 9),
            (9, 16),
        ] {
            let shape = Shape::new(w, h).unwrap_or_else(|e| unreachable!("{e}"));
            let fewest = shape.min_steps((320, 200));
            let mut size = shape.default_size();
            for _ in 0..500 {
                // The pointer moves an edge or a corner by up to 200 pixels either way.
                let lead = [Lead::Width, Lead::Height, Lead::Both][next(3) as usize];
                let mut delta = |n: u64| n.saturating_add(next(400)).saturating_sub(200).max(1);
                let proposed = match lead {
                    Lead::Width => (delta(size.0), size.1),
                    Lead::Height => (size.0, delta(size.1)),
                    Lead::Both => (delta(size.0), delta(size.1)),
                };
                let steps = shape.steps_led(proposed, Shape::lead_of(size, proposed), fewest);
                size = shape.of(steps);
                assert!(shape.holds(size), "{w}:{h} at {size:?}");
                assert_eq!(size.0 * u64::from(h), size.1 * u64::from(w), "{w}:{h}");
                assert!(steps >= fewest);
                assert_eq!(offered_mode_shaped(size, shape), size);
                let mode = (size.0 as u16, size.1 as u16);
                for scale in [1.0, 2.0] {
                    let bounds = (size.0 as f64 / scale, size.1 as f64 / scale);
                    let l = layout_shaped(bounds, scale, NO_INSETS, Some(mode), Some(shape));
                    let whole = PixelRect {
                        x: 0,
                        y: 0,
                        width: size.0,
                        height: size.1,
                    };
                    assert_eq!(l.drawable, size);
                    assert_eq!(l.pixels, whole, "{w}:{h} at {size:?}, {scale}x");
                }
            }
        }
    }

    /// Where the system picks a window's size (zoom, full screen, tiling), the guest is offered
    /// the largest size of whole steps inside it, drawn unscaled and centred on whole pixels
    /// between black bars; a mode of the shape smaller than it fills it
    #[test]
    fn a_size_the_system_picks_shows_the_largest_steps_centred() {
        let shape = Shape::new(16, 9).unwrap_or_else(|e| unreachable!("{e}"));
        for (drawable, place) in [
            ((1920, 1200), (0, 60, 1920, 1080)),
            ((2560, 1600), (0, 80, 2560, 1440)),
            ((1001, 777), (4, 109, 992, 558)),
            ((3024, 1964), (8, 136, 3008, 1692)),
        ] {
            let offered = offered_mode_shaped(drawable, shape);
            assert_eq!(offered, (place.2, place.3), "{drawable:?}");
            let mode = (offered.0 as u16, offered.1 as u16);
            let bounds = (drawable.0 as f64, drawable.1 as f64);
            let l = layout_shaped(bounds, 1.0, NO_INSETS, Some(mode), Some(shape));
            let expected = PixelRect {
                x: place.0,
                y: place.1,
                width: place.2,
                height: place.3,
            };
            assert_eq!(l.pixels, expected, "{drawable:?}");
            // A smaller mode of the shape the guest picks in its settings fills the same place.
            let smaller = (mode.0 / 2 / 16 * 16, 0);
            let smaller = (smaller.0, smaller.0 / 16 * 9);
            let l = layout_shaped(bounds, 1.0, NO_INSETS, Some(smaller), Some(shape));
            assert_eq!(l.pixels, expected, "{drawable:?} at {smaller:?}");
        }
        // A mode of another ratio (a boot mode) is fitted as any window fits it.
        let bounds = (1920.0, 1080.0);
        assert_eq!(
            layout_shaped(bounds, 1.0, NO_INSETS, Some((1024, 768)), Some(shape)),
            layout(bounds, 1.0, NO_INSETS, Some((1024, 768)))
        );
        // Smaller than one step: as any window.
        assert_eq!(offered_mode_shaped((20, 10), shape), offered_mode((20, 10)));
    }
}
