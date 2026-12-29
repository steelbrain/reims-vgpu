//! The device's display as the guest drives it, and [`Screen`], what shows it on the host: the
//! window of `reims-vgpu`'s glue, or a fixed mode with nothing shown ([`FixedScreen`]).
//!
//! **Modes.** The display offers first, and prefers, the screen's size and refresh rate
//! ([`Screen::mode`]), which for a window is its size in pixels at its host screen's rate, with
//! the host screen's scale, which a guest that took `DISPLAY_SCALE` is told after the display's
//! record (`RgfxDisplayScale`). After it come the smaller modes of its ratio at a Mac's steps
//! ([`offered_modes`]), each at the same rate; a window keeps its size at a smaller mode and shows
//! it scaled to fill it (`reims-vgpu`'s `graphics::sink`). Where the screen lists other rates
//! below its own ([`Screen::rates`]: a borderless window's screen), every size is offered again
//! at each of them, as a Mac lists a screen's rates for each of its sizes. On a screen above 1x,
//! to a guest told its scale, one or two larger modes follow them all, at the same rates: 4/3 of
//! the first mode's width ([`LARGER_MODE_STEP`]), which the guest's kexts offer HiDPI at half its
//! pixels each way, so a 3840 × 2160 window offers "looks like 2560 × 1440" at 5120 × 2880; and
//! on a screen below 2x the one that looks as large as the host's own desktop
//! ([`SCALE_MODE_FLOOR_120THS`]), "looks like 1536 × 960" on a 1920 × 1200 screen at 1.25. The
//! window shows either scaled down to fill it. When what the display offers changes (the window
//! resized, or moved to a screen of another scale or other rates), the device tells the guest
//! with `DISPLAY_CHANGED`, and the guest asks `GET_DISPLAYS` again (`refresh`); the smaller
//! modes, the larger ones and the other rates follow the first.
//!
//! **Scanout.** `SET_SCANOUT` names the pixels the display shows, in the scanout's room of the
//! region (`RGFX_SCANOUT_SPAN` bytes at `RGFX_ALLOCATIONS_OFFSET`, before the processes' blocks,
//! so the display never shows a process's memory); the screen reads them in place. It shows them
//! again at a refresh while it shows the scanout ([`Screen::shows_scanout`]) where the host's dirty
//! log of the scanout's pages says the guest wrote them since they last showed
//! (`device::Host::scanout_written`; a host with no log says so at every refresh), at most 60
//! times a second whatever the display's rate (`device::SCANOUT_REDRAWS_A_SECOND`), through
//! [`Screen::present`], which `refresh` calls. A reset of the device keeps the scanout (`device`'s
//! module doc); only `SET_SCANOUT` changes it.
//!
//! **Cursor.** `SET_CURSOR` copies the guest's image, premultiplied BGRA8, out of the region,
//! and hands the screen straight-alpha RGBA ([`straight_rgba`]); `MOVE_CURSOR` tells it where the
//! cursor is and whether it shows. Where the guest set the cursor's colour chain
//! (`CURSOR_COLOR`, [`cursor_color`]), the screen is handed the image converted through it, and
//! a new chain hands it the last image again, converted through the new one.
//!
//! **The panel.** `SET_DISPLAY_POWER` turns the display's panel off while the guest's display
//! sleeps and on at its wake ([`Screen::power`]): while it is off, the screen shows black and no
//! cursor, and everything else goes on (the scanout, presents and their answers, the cursor's
//! commands, `VBLANK`), so the screen shows what the guest set meanwhile once it is on. A reset
//! turns it on.
//!
//! **Several displays.** A device has 1 to `RGFX_DISPLAYS_MAX` displays, fixed when it is made,
//! each with a [`Screen`] of its own (docs/graphics-kext/design.md, "Multiple displays"). Each
//! display's scanout lies in a room of its own: the scanout's room split evenly among them
//! ([`scanout_room`], [`scanout_room_at`]), so one display keeps the whole room, as before any
//! display had a room of its own. On a device of more than one display each display offers first
//! a mode whose scanout fits its room ([`offered_in`]); with one, the screen's mode as it is.
//! Each smaller mode, and each larger one, is offered only where its scanout fits the room.
//!
//! **Displays plugged in and out.** On a device whose displays have a connected state, to a guest
//! that took `RGFX_FEATURE_EXT_DISPLAY_CONNECT`, display 0's room is the whole scanout span, as
//! with one display, and each later display's is a room of its own in BAR 5, at region offsets
//! from `RGFX_SCANOUTS_OFFSET` ([`ScanoutRoom::connected`]): no room depends on the count or on
//! which displays are plugged in.

pub(crate) mod cursor_color;

use crate::device::ScreenWake;
use crate::wire::{
    RGFX_ALLOCATIONS_OFFSET, RGFX_SCANOUT_BYTES_PER_PIXEL, RGFX_SCANOUT_ROOM_ALIGN,
    RGFX_SCANOUT_SPAN, RGFX_SCANOUT_STRIDE_ALIGN, RGFX_SCANOUTS_OFFSET, RGFX_SCANOUTS_ROOM,
};

/// A display's scanout room: where it starts in the region's offsets, how many bytes it holds,
/// and whether the display's first mode is fitted to it ([`offered_in`]), as on a device of
/// several displays, or offered as its screen gives it, as on a device of one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScanoutRoom {
    /// Its first byte's region offset.
    pub start: u64,
    /// Its bytes.
    pub bytes: u64,
    /// The display's first mode is fitted to it.
    pub fitted: bool,
}

impl ScanoutRoom {
    /// Display `display`'s room on a device of `count` displays without a connected state:
    /// [`scanout_room`] bytes at [`scanout_room_at`], fitted where there are two or more.
    pub fn split(display: u32, count: u32) -> ScanoutRoom {
        ScanoutRoom {
            start: scanout_room_at(display, count),
            bytes: scanout_room(count),
            fitted: count > 1,
        }
    }

    /// Display `display`'s room on a device whose displays have a connected state, to a guest
    /// that took `RGFX_FEATURE_EXT_DISPLAY_CONNECT`: display 0's the whole scanout span at
    /// `RGFX_ALLOCATIONS_OFFSET`, unfitted, as a device of one display's; display `i` of 1 and up
    /// `RGFX_SCANOUTS_ROOM` bytes at `RGFX_SCANOUTS_OFFSET + (i - 1) * RGFX_SCANOUTS_ROOM`, in
    /// BAR 5, fitted.
    pub fn connected(display: u32) -> ScanoutRoom {
        match display {
            0 => ScanoutRoom::split(0, 1),
            i => ScanoutRoom {
                start: RGFX_SCANOUTS_OFFSET + u64::from(i - 1) * RGFX_SCANOUTS_ROOM,
                bytes: RGFX_SCANOUTS_ROOM,
                fitted: true,
            },
        }
    }

    /// Whether `len` bytes at `offset` lie in the room.
    pub fn holds(&self, offset: u64, len: u64) -> bool {
        offset >= self.start && len <= self.bytes && offset - self.start <= self.bytes - len
    }
}

/// The bytes of each display's scanout room on a device of `count` displays:
/// `RGFX_SCANOUT_SPAN / count`, rounded down to a multiple of `RGFX_SCANOUT_ROOM_ALIGN`. The whole
/// span for one display (and for a `count` of 0, which no device has).
pub fn scanout_room(count: u32) -> u64 {
    let room = RGFX_SCANOUT_SPAN / u64::from(count.max(1));
    room - room % RGFX_SCANOUT_ROOM_ALIGN
}

/// Where display `display`'s scanout room starts in the region, on a device of `count`
/// displays: `RGFX_ALLOCATIONS_OFFSET` for display 0, and each next display's a room on.
pub fn scanout_room_at(display: u32, count: u32) -> u64 {
    RGFX_ALLOCATIONS_OFFSET + u64::from(display) * scanout_room(count)
}

/// The bytes a scanout of `width` x `height` takes in a room, laid out as the guest's kexts and
/// the option ROM lay theirs: `height` rows of `width` pixels, each row rounded up to a multiple
/// of `RGFX_SCANOUT_STRIDE_ALIGN` bytes.
fn laid_out(width: u32, height: u32) -> u64 {
    let row = u64::from(width) * u64::from(RGFX_SCANOUT_BYTES_PER_PIXEL);
    row.next_multiple_of(u64::from(RGFX_SCANOUT_STRIDE_ALIGN)) * u64::from(height)
}

/// The mode a display of `room` whose screen offers `mode` offers its guest: `mode` itself where
/// the room is not fitted ([`ScanoutRoom::fitted`]), as on a device of one display, or its scanout
/// fits it (rows laid out as [`laid_out`] says); otherwise the largest mode of `mode`'s ratio
/// whose scanout fits, a multiple of 16 pixels wide and an even number high (the steps of a
/// window's offered modes, `reims-vgpu-window`'s `geometry::offered_mode`), at `mode`'s rate and
/// scale. Of a scanout room split evenly, four displays take up to 3840 x 2160 each, two up to
/// 5120 x 2880.
pub fn offered_in(mode: Mode, room: ScanoutRoom) -> Mode {
    offered_in_shaped(mode, room, None)
}

/// [`offered_in`] for a display whose window keeps a shape of `step` pixels (its step: width,
/// then height; [`Screen::shape_step`]), where it keeps one: `mode`, a whole number of steps,
/// itself where it fits as [`offered_in`] says, else the largest whole number of steps whose
/// scanout fits, one step at least.
pub fn offered_in_shaped(mode: Mode, room: ScanoutRoom, step: Option<(u32, u32)>) -> Mode {
    let (fitted, room) = (room.fitted, room.bytes);
    if !fitted || laid_out(mode.width, mode.height) <= room {
        return mode;
    }
    if let Some((sw, sh)) = step.filter(|&(sw, sh)| sw > 0 && sh > 0) {
        let fits = |steps: u32| laid_out(sw * steps, sh * steps) <= room;
        let mut steps = mode.width / sw;
        while steps > 1 && !fits(steps) {
            steps -= 1;
        }
        let steps = steps.max(1);
        return Mode {
            width: sw * steps,
            height: sh * steps,
            ..mode
        };
    }
    let (w, h) = (u64::from(mode.width.max(1)), u64::from(mode.height.max(1)));
    // The height of a mode `width` wide at `mode`'s ratio, rounded down to even.
    let height_of = |width: u64| (width * h / w) & !1;
    let fits = |width: u64| {
        let height = height_of(width);
        let (Ok(width), Ok(height)) = (u32::try_from(width), u32::try_from(height)) else {
            return false;
        };
        laid_out(width, height) <= room
    };
    // Every width from `mode`'s down, in steps of 16: the first that fits is the largest.
    let mut width = w & !15;
    while width > 16 && !fits(width) {
        width -= 16;
    }
    let width = width.max(16);
    let clamp = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
    Mode {
        width: clamp(width),
        height: clamp(height_of(width).max(2)),
        ..mode
    }
}

/// The steps of a display's smaller modes, largest first: each a fraction of its first mode's
/// width, so that a 3840 × 2160 screen is offered 3360 × 1890, 3008 × 1692, 2880 × 1620,
/// 2560 × 1440, 1920 × 1080 and 1440 × 810 below its own. They come from two sources:
/// - 7/8, 3/4, 1/2 and 3/8 are steps of the modes of its own ratio a Mac's built-in panel lists
///   below its native one: CoreGraphics lists the 3072 × 1920 panel of a MacBook Pro 16-inch
///   (2019, macOS 26.7.1) at 2688 × 1680, 2304 × 1440, 1536 × 960, 1440 × 900, 1280 × 800 and
///   1152 × 720 below it (`CGDisplayCopyAllDisplayModes`, measured 2026-12-02);
/// - 47/60 and 2/3 are the steps of 3008 × 1692 and 2560 × 1440, which a Mac lists for an
///   external 3840 × 2160 screen, taken from a user's report and from what is known of that
///   list; they were not read on a Mac of ours.
///
/// That panel's 15/32 and 5/12 (1440 × 900 and 1280 × 800) are left out as near twins of 1/2,
/// and so are the 1650 × 1050 it lists, of another ratio, and the 3584 × 2240 above its native
/// mode.
const SMALLER_MODE_STEPS: [(u64, u64); 6] = [(7, 8), (47, 60), (3, 4), (2, 3), (1, 2), (3, 8)];

/// The smallest smaller mode a display offers, its longer side then its shorter: the smallest a
/// Mac takes for its desktop. On that MacBook Pro CoreGraphics lists 800 × 600 usable for the
/// desktop and 840 × 524 and 640 × 480 not (`CGDisplayModeIsUsableForDesktopGUI`); a portrait
/// screen's modes take the floor turned.
const SMALLER_MODE_FLOOR: (u32, u32) = (800, 600);

// A host-side bound: the guest reads each display's count from the answer, so cbindgen leaves it out of
// the wire header.
/// The most modes a display offers, its first among them: as many as the guest's kexts take of a
/// display (`ReimsGraphics::kMaxModes`).
/// cbindgen:ignore
pub const MODES_MAX: usize = 64;

/// The most modes a display's first size and its smaller ones make at all their rates, which says
/// how many rates it offers: three where all seven sizes fit, four at six. A larger size comes at
/// those rates past this bound ([`offered_modes`]), so it costs no rate, and no rate costs it.
const RATED_MODES_MAX: usize = 24;

// The first mode and one for each step fit, at three rates; and the larger mode at every rate, at
// most as many modes as those, fits beside them.
const _: () = assert!((SMALLER_MODE_STEPS.len() + 1) * 3 <= RATED_MODES_MAX);
const _: () = assert!(RATED_MODES_MAX * 2 <= MODES_MAX);

/// The step of the larger mode that a display offers on every screen above 1x, to a guest told the screen's scale (`RgfxDisplayScale`): 4/3 of the first mode's width. A
/// 3840 × 2160 screen is offered 5120 × 2880, the backing a Mac draws its "looks like
/// 2560 × 1440" mode at for an external 3840 × 2160 screen and scales down to the panel (from the
/// owner's issue list, item 196; not read on a Mac of ours). The guest's kexts offer each mode of
/// even pixels HiDPI, at half its pixels each way, on such a screen (guest/kext's
/// `RgfxMode::hiDpi`), and at 1x as well, but macOS lists no 1x copy of the larger mode
/// (measured 12-04 on 3840 × 2160 windows: CoreGraphics' list with its low-resolution modes has
/// no 5120 × 2880 on macOS 26.7.2 x86-64 or 26.6.2 arm64, nor has Displays' "Show all
/// resolutions" on the x86-64 guest). The window shows a mode of its ratio at any size scaled to
/// fill it (`reims-vgpu`'s `graphics::sink`, "Sizes").
pub const LARGER_MODE_STEP: (u64, u64) = (4, 3);

/// The lowest scale, in 120ths, of a screen whose display offers the mode of the screen's own
/// scale: 1.1. On a screen of scale S that mode is 2/S of the first mode's width, so at HiDPI, half
/// its pixels each way, the guest's desktop is as many points as the host's and its text as large:
/// a 1920 × 1200 screen at 1.25 is offered 3072 × 1920, which looks like 1536 × 960 there and on
/// the host. [`LARGER_MODE_STEP`]'s mode is that at 1.5 alone: it looks like 1280 × 800 on every
/// 1920 × 1200 screen. From 2x the first mode's own HiDPI size is that large or larger. Below 1.1
/// it would take the guest 3.3 times the first mode's pixels or more to draw a desktop less than a
/// tenth larger, and a scale can come out a little above 1 by rounding.
const SCALE_MODE_FLOOR_120THS: u32 = 132;

/// The scale of a screen whose display is dense, in 120ths, is above this: above 1x. It is the
/// guest's kexts' own rule for a mode they offer HiDPI (`rgfxDisplayHighDensity`, 110 pixels per
/// inch a point, rounded to nearest: 111 at 121), so a larger mode is offered where the guest
/// runs it HiDPI.
const DENSE_ABOVE_120THS: u32 = 120;

/// How far apart two rates of one size a display offers are, in thousandths of a hertz: more
/// than this. The guest's kexts take a mode the device lists for the one they listed where its
/// rate is within 500 mHz of it (`RgfxDisplayModes`' `near`), so two rates of one size closer
/// than that would be one mode to them (60 Hz and 59.94).
const RATES_APART_MHZ: u32 = 500;

/// The modes a display whose screen offers `mode`, and lists `rates` too ([`Screen::rates`]),
/// offers its guest on a device of `count` displays, at most [`MODES_MAX`], where `scale_told`
/// says whether the guest is told the screen's scale (it took `DISPLAY_SCALE`): first the mode
/// [`offered_in`] gives, which the guest prefers, then each smaller mode of its ratio at
/// [`SMALLER_MODE_STEPS`] that is at least [`SMALLER_MODE_FLOOR`] and whose scanout fits the
/// display's room ([`scanout_room`], rows laid out as [`laid_out`] says), largest first, all at
/// the first mode's rate. A smaller mode is a multiple of 16 pixels wide and an even number high
/// (the steps of a window's offered modes, `reims-vgpu-window`'s `geometry::offered_mode`): its
/// width is the step's fraction of the first mode's, rounded down to a multiple of 16, and its
/// height the first mode's ratio of that width, rounded down to even. Every mode has the first's
/// scale.
///
/// Then come those sizes again, in the same order, at each other rate the display offers,
/// highest first ([`other_rates`]): the rates of `rates` below the first mode's, never one above
/// it, as the host's screen keeps running at its own, and each more than [`RATES_APART_MHZ`] from
/// the first mode's and from each other. Of rates closer than that the one nearer the first
/// mode's is kept: of 60 Hz and 59.94 below 120, 60. Every size gets the same rates, as many as
/// [`RATED_MODES_MAX`] leaves room for: two besides the first mode's where seven sizes fit, three
/// where six do.
///
/// Last, on a screen above 1x ([`DENSE_ABOVE_120THS`]) to a guest told its scale, come the
/// larger modes ([`larger_modes`]), that of [`LARGER_MODE_STEP`] and then that of the screen's
/// own scale, each at the first mode's rate and then at each other rate in the same order, where
/// its scanout fits the room, and where the display then offers [`MODES_MAX`] modes at most: past
/// them goes only the second, of a display of one size at more than 21 rates. So every mode before
/// them keeps its place, and with it the ID the guest's kexts gave it, and the first stays the one
/// the guest prefers.
pub fn offered_modes(mode: Mode, rates: &[u32], count: u32, scale_told: bool) -> Vec<Mode> {
    offered_modes_in(mode, rates, ScanoutRoom::split(0, count), scale_told)
}

/// [`offered_modes`] for a display of `room` ([`ScanoutRoom`]): its first mode as
/// [`offered_in`] gives it, and every other one whose scanout fits the room's bytes.
pub fn offered_modes_in(
    mode: Mode,
    rates: &[u32],
    room: ScanoutRoom,
    scale_told: bool,
) -> Vec<Mode> {
    offered_modes_shaped_in(mode, rates, room, scale_told, None)
}

/// [`offered_modes_in`] for a display whose window keeps a shape of `step` pixels, where it
/// keeps one ([`Screen::shape_step`]): every mode is a whole number of steps, so each is of the
/// shape exactly and the window's image fills its place at any of them. The first is
/// [`offered_in_shaped`]'s; a smaller mode is the largest whole number of steps at most its
/// step's fraction of the first mode's width, and a larger mode the largest at most the width
/// [`larger_modes`] asks for, each kept or left out as [`offered_modes`] says. Without a shape,
/// [`offered_modes_in`]'s.
pub fn offered_modes_shaped_in(
    mode: Mode,
    rates: &[u32],
    room: ScanoutRoom,
    scale_told: bool,
    step: Option<(u32, u32)>,
) -> Vec<Mode> {
    let step = step.filter(|&(sw, sh)| sw > 0 && sh > 0);
    let first = offered_in_shaped(mode, room, step);
    let mut modes = vec![first];
    let (w, h) = (u64::from(first.width), u64::from(first.height));
    if w == 0 || h == 0 {
        return modes;
    }
    let room = room.bytes;
    for (numerator, denominator) in SMALLER_MODE_STEPS {
        let Some((width, height)) = sized_at(w * numerator / denominator, first, step) else {
            continue;
        };
        let (longer, shorter) = (width.max(height), width.min(height));
        if longer < SMALLER_MODE_FLOOR.0
            || shorter < SMALLER_MODE_FLOOR.1
            || laid_out(width, height) > room
            || modes.iter().any(|m| (m.width, m.height) == (width, height))
        {
            continue;
        }
        modes.push(Mode {
            width,
            height,
            ..first
        });
    }
    let sizes = modes.clone();
    let rates = other_rates(first.refresh_mhz, rates, RATED_MODES_MAX / sizes.len() - 1);
    for &rate in &rates {
        modes.extend(sizes.iter().map(|size| Mode {
            refresh_mhz: rate,
            ..*size
        }));
    }
    let dense = scale_told && first.scale_120ths > DENSE_ABOVE_120THS;
    if dense {
        for larger in larger_modes(first, room, step) {
            if modes.len() + rates.len() < MODES_MAX {
                modes.push(larger);
                modes.extend(rates.iter().map(|&rate| Mode {
                    refresh_mhz: rate,
                    ..larger
                }));
            }
        }
    }
    modes
}

/// The size of a mode other than its first a display offers, for a width of `width` pixels:
/// where its window keeps a shape of `step` pixels, the largest whole number of steps at most
/// that wide (`None` below one step); otherwise `width` rounded down to a multiple of 16, and
/// `first`'s ratio of that width rounded down to even. `None` where a side is past `u32`.
fn sized_at(width: u64, first: Mode, step: Option<(u32, u32)>) -> Option<(u32, u32)> {
    if let Some((sw, sh)) = step {
        let steps = u32::try_from(width / u64::from(sw)).ok()?;
        return (steps > 0).then(|| (sw.saturating_mul(steps), sh.saturating_mul(steps)));
    }
    let (w, h) = (u64::from(first.width.max(1)), u64::from(first.height));
    let width = width & !15;
    let height = (width * h / w) & !1;
    Some((u32::try_from(width).ok()?, u32::try_from(height).ok()?))
}

/// The modes larger than `first` a display offers on a screen above 1x ([`offered_modes`]), at
/// `first`'s rate and scale: the one [`LARGER_MODE_STEP`] of its width, then, on a screen from
/// [`SCALE_MODE_FLOOR_120THS`] to under 2x, the one of the screen's own scale, 2/S of its width.
/// The second is left out where it is within a step of the first one's width, or of `first`'s: at
/// 1.5 it is the first one itself.
fn larger_modes(first: Mode, room: u64, step: Option<(u32, u32)>) -> Vec<Mode> {
    let width = u64::from(first.width);
    let mut modes: Vec<Mode> = larger_mode(
        first,
        width * LARGER_MODE_STEP.0 / LARGER_MODE_STEP.1,
        room,
        step,
    )
    .into_iter()
    .collect();
    if first.scale_120ths >= SCALE_MODE_FLOOR_120THS {
        let wide = width * 240 / u64::from(first.scale_120ths);
        let apart = step.map_or(16, |(sw, _)| sw);
        let near = |own: &Mode, m: &Mode| own.width.abs_diff(m.width) <= apart;
        let own = larger_mode(first, wide, room, step)
            .filter(|own| !near(own, &first) && !modes.iter().any(|m| near(own, m)));
        modes.extend(own);
    }
    modes
}

/// The mode `width` pixels wide, or a little less, that is larger than `first`: the width rounded
/// down to a multiple of 16, and its height `first`'s ratio of that width, rounded down to even, as
/// a smaller mode's are, or where its window keeps a shape of `step` pixels the largest whole
/// number of steps at most that wide ([`sized_at`]), at `first`'s rate and scale; `None` where it is
/// no larger than `first` each way or its scanout misses the display's `room` ([`laid_out`]).
fn larger_mode(first: Mode, width: u64, room: u64, step: Option<(u32, u32)>) -> Option<Mode> {
    if first.width == 0 || first.height == 0 {
        return None;
    }
    let (width, height) = sized_at(width, first, step)?;
    (width > first.width && height > first.height && laid_out(width, height) <= room).then_some(
        Mode {
            width,
            height,
            ..first
        },
    )
}

/// The first mode of a display whose rate is set to `fixed` ([`Screen::fixed_rate`]), in
/// thousandths of a hertz, where its screen offers `mode`: `mode` at `fixed`, or at `mode`'s
/// own rate where `fixed` is above it, as the host's screen keeps running at its own and shows
/// no frame faster; `fixed` where the screen gives no rate. With no other rate, every size the
/// display offers is at that one ([`offered_modes`]). Whether `fixed` was above the screen's
/// rate, and so lowered to it, comes back beside the mode.
pub fn fixed_rate_mode(mode: Mode, fixed: u32) -> (Mode, bool) {
    let clamped = mode.refresh_mhz > 0 && fixed > mode.refresh_mhz;
    let refresh_mhz = if clamped { mode.refresh_mhz } else { fixed };
    (
        Mode {
            refresh_mhz,
            ..mode
        },
        clamped,
    )
}

/// The rates a display whose first mode runs at `current` offers besides it, of the `listed`
/// rates its screen lists at its size, in thousandths of a hertz: at most `most` of them, highest
/// first, each below `current` and more than [`RATES_APART_MHZ`] below `current` and below the
/// rate kept before it. As they are taken highest first, of rates closer than that the one
/// nearer `current` is kept.
fn other_rates(current: u32, listed: &[u32], most: usize) -> Vec<u32> {
    let mut below: Vec<u32> = listed
        .iter()
        .copied()
        .filter(|&rate| rate > 0 && current.saturating_sub(rate) > RATES_APART_MHZ)
        .collect();
    below.sort_unstable_by(|a, b| b.cmp(a));
    let mut kept: Vec<u32> = Vec::new();
    for rate in below {
        if kept.len() == most {
            break;
        }
        if kept
            .last()
            .is_none_or(|&last| last - rate > RATES_APART_MHZ)
        {
            kept.push(rate);
        }
    }
    kept
}

/// A display mode: pixels each way and a refresh rate, and the scale of the host screen that
/// shows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mode {
    /// Pixels a row.
    pub width: u32,
    /// Rows.
    pub height: u32,
    /// The refresh rate, in thousandths of a hertz.
    pub refresh_mhz: u32,
    /// The host screen's pixels a point, in 120ths (`RgfxDisplayScale`'s `scale_120ths`): 120 at
    /// 1x, 240 at 2x; 0 where no screen shows the display.
    pub scale_120ths: u32,
}

impl Mode {
    /// The time between two refreshes, in nanoseconds: 60 Hz's where the rate is 0.
    pub fn period_ns(&self) -> u64 {
        let mhz = if self.refresh_mhz == 0 {
            60_000
        } else {
            self.refresh_mhz
        };
        1_000_000_000_000 / u64::from(mhz)
    }
}

/// The pixels a display shows: `height` rows of `width` BGRA8 pixels, `stride` bytes apart,
/// from `offset` in the region, every byte of them inside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scanout {
    /// Pixels a row, above 0.
    pub width: u32,
    /// Rows, above 0.
    pub height: u32,
    /// Bytes from one row's start to the next's.
    pub stride: u32,
    /// Where the first row starts in the region.
    pub offset: u64,
}

impl Scanout {
    /// The bytes from the first row's start to the last row's end: the range the guest's writes
    /// to which are a new frame.
    pub fn span(&self) -> u64 {
        u64::from(self.stride) * u64::from(self.height - 1)
            + u64::from(self.width) * u64::from(crate::wire::RGFX_SCANOUT_BYTES_PER_PIXEL)
    }
}

/// A cursor image, copied from the guest's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CursorImage {
    /// Pixels a row.
    pub width: u32,
    /// Rows.
    pub height: u32,
    /// The hot spot, in pixels from the top left.
    pub hot_spot: (u32, u32),
    /// `height` rows of `width * 4` bytes, RGBA, the alpha straight.
    pub rgba: Vec<u8>,
}

/// What shows the device's display on the host. Its methods are called on the device's threads
/// (the control thread and the refresh thread, never inside a call of the host's) and must not
/// wait for the device.
pub trait Screen: Send + Sync + 'static {
    /// The mode the display offers first now, which the guest prefers: for a window, its size in
    /// pixels at its host screen's refresh rate, with that screen's scale. Asked at
    /// `GET_DISPLAYS`, where the smaller modes follow from it ([`offered_modes`]), and at each
    /// refresh, where a change is told to the guest.
    fn mode(&self) -> Mode;

    /// The other refresh rates, in thousandths of a hertz, that the screen showing the display
    /// lists at its size, which the display offers each of its sizes at too ([`offered_modes`]):
    /// for a borderless window, those of the screen it fills. Asked with [`Screen::mode`]. None
    /// by default: the display offers its modes at [`Screen::mode`]'s rate alone.
    fn rates(&self) -> Vec<u32> {
        Vec::new()
    }

    /// The one refresh rate, in thousandths of a hertz, set for the display (a VM's refresh rate,
    /// `reims-vgpu-window`'s `REIMS_VGPU_WINDOW_REFRESH_RATE`), which it then offers every size
    /// at alone, in place of [`Screen::mode`]'s rate and [`Screen::rates`], and at most the
    /// screen's rate ([`fixed_rate_mode`]). Asked with [`Screen::mode`]. None by default: the
    /// display offers the screen's rates.
    fn fixed_rate(&self) -> Option<u32> {
        None
    }

    /// The refresh rate, in thousandths of a hertz, of the host's screen a window shows the display
    /// on, which [`Screen::mode`] has then too; `None` where there is no window, or its screen is
    /// not known. For the log alone ([`RateLog`](crate::rate_log::RateLog)). It has no default, so
    /// that a screen that passes another's answers on can't leave this one out.
    fn host_rate(&self) -> Option<u32>;

    /// The step, in pixels (width, then height), of the shape the screen's window keeps, where it
    /// keeps one (`reims-vgpu-window`'s `geometry::Shape`): [`Screen::mode`] is then a whole
    /// number of steps, and so is every other mode the display offers
    /// ([`offered_modes_shaped_in`]). Asked with [`Screen::mode`]. None by default: the window
    /// resizes freely.
    fn shape_step(&self) -> Option<(u32, u32)> {
        None
    }

    /// Whether the modes the screen answers are its own yet. A window a load of a snapshot opens
    /// answers false until it first draws, as it learns its size, its screen's scale and rates
    /// only by then, and the guest goes on with the modes it was told before the save: until the
    /// screen answers true no change of them is told, and then only where they differ. Asked
    /// before [`Screen::mode`]; a change of it wakes the thread ([`Screen::watch`]). True by
    /// default.
    fn settled(&self) -> bool {
        true
    }

    /// The device's handle to wake the display's refresh thread ([`ScreenWake`]), given once,
    /// as the device is made, before the thread asks anything. A screen whose answers to
    /// [`Screen::mode`], [`Screen::rates`], [`Screen::fixed_rate`], [`Screen::shape_step`] or
    /// [`Screen::shows_scanout`] change on their own, not at a call of the device's (a window
    /// resized or moved to another host screen), wakes it at each such change: a display with
    /// nothing to refresh waits for no timer, and is told the change within a refresh of its
    /// wake. The default drops it, for a screen whose answers change only at the device's calls.
    fn watch(&self, wake: ScreenWake) {
        drop(wake);
    }

    /// The guest set the pixels the display shows, or blanked it (`None`). The screen shows
    /// them at once, and then at each refresh that finds them written ([`Screen::present`]),
    /// across the device's resets, until the guest sets others.
    fn scanout(&self, scanout: Option<Scanout>);

    /// Whether a refresh would show the scanout again: the screen shows the guest's scanout, not
    /// something of the host's in its place (a presented surface), and its panel is on. Asked at
    /// each refresh while the guest has a scanout; only while it answers true does the device ask
    /// the host whether the guest wrote the scanout (`device::Host::scanout_written`), so a screen
    /// that shows something else costs the host no dirty log. True by default.
    fn shows_scanout(&self) -> bool {
        true
    }

    /// A refresh while the screen shows the scanout ([`Screen::shows_scanout`]) and the host's log
    /// says the guest wrote it since it last showed, at most 60 times a second
    /// (`device::SCANOUT_REDRAWS_A_SECOND`): the screen shows its pixels again.
    fn present(&self);

    /// The guest set its cursor image, or removed it (`None`).
    fn cursor_image(&self, image: Option<CursorImage>);

    /// The guest moved its cursor's hot spot to (`x`, `y`) in the display's pixels, and shows it
    /// where `visible`.
    fn cursor_moved(&self, x: i32, y: i32, visible: bool);

    /// The display's panel went off (`on` false: the guest's display sleeps) or on again
    /// (`SET_DISPLAY_POWER`, or a reset of a device whose panel was off). While it is off the
    /// screen shows black, with no cursor, whatever the guest sets; on, it shows what the guest
    /// set, and its cursor, again.
    fn power(&self, on: bool);
}

/// A screen that shows nothing, with a fixed mode: a display with no window.
#[derive(Clone, Copy, Debug)]
pub struct FixedScreen(pub Mode);

impl Screen for FixedScreen {
    fn mode(&self) -> Mode {
        self.0
    }

    fn host_rate(&self) -> Option<u32> {
        None
    }

    fn scanout(&self, _scanout: Option<Scanout>) {}

    /// It shows nothing, so the device keeps no watch of its scanout.
    fn shows_scanout(&self) -> bool {
        false
    }

    fn present(&self) {}

    fn cursor_image(&self, _image: Option<CursorImage>) {}

    fn cursor_moved(&self, _x: i32, _y: i32, _visible: bool) {}

    fn power(&self, _on: bool) {}
}

/// The guest's premultiplied BGRA8 pixels as straight-alpha RGBA: each colour divided by the
/// alpha, rounded to nearest and kept to 255, and a pixel of alpha 0 all zeros.
pub fn straight_rgba(bgra_premultiplied: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bgra_premultiplied.len());
    for &[b, g, r, a] in bgra_premultiplied.as_chunks::<4>().0 {
        if a == 0 {
            out.extend_from_slice(&[0, 0, 0, 0]);
            continue;
        }
        let a16 = u16::from(a);
        let straight = |c: u8| {
            let v = (u16::from(c) * 255 + a16 / 2) / a16;
            u8::try_from(v.min(255)).unwrap_or(u8::MAX)
        };
        out.extend_from_slice(&[straight(r), straight(g), straight(b), a]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Premultiplied BGRA becomes straight RGBA; transparent pixels are zeros, and colours past
    /// their alpha are kept to 255
    #[test]
    fn a_premultiplied_cursor_becomes_straight_rgba() {
        let bgra = [
            10, 20, 30, 255, // opaque
            64, 32, 0, 128, // half
            9, 9, 9, 0, // transparent
            200, 0, 0, 100, // past its alpha
        ];
        assert_eq!(
            straight_rgba(&bgra),
            [30, 20, 10, 255, 0, 64, 128, 128, 0, 0, 0, 0, 0, 0, 255, 100]
        );
    }

    /// A mode's period is its rate's; a rate of 0 is 60 Hz
    #[test]
    fn a_mode_s_period_follows_its_rate() {
        let mode = |refresh_mhz| Mode {
            width: 1,
            height: 1,
            refresh_mhz,
            scale_120ths: 120,
        };
        assert_eq!(mode(120_000).period_ns(), 8_333_333);
        assert_eq!(mode(0).period_ns(), 16_666_666);
        assert_eq!(mode(59_940).period_ns(), 16_683_350);
    }

    /// The scanout's room is split evenly, in 64 KiB steps: 128 MiB for one display, 64 MiB each
    /// for two, 0x2aa_0000 bytes each for three and 32 MiB each for four, display 0's where the
    /// one display's always was
    #[test]
    fn the_scanout_s_room_is_split_evenly_among_the_displays() {
        assert_eq!(scanout_room(1), RGFX_SCANOUT_SPAN);
        assert_eq!(scanout_room(2), 64 << 20);
        assert_eq!(scanout_room(3), 0x2aa_0000);
        assert_eq!(scanout_room(4), 32 << 20);
        for count in 1..=crate::wire::RGFX_DISPLAYS_MAX {
            assert_eq!(scanout_room_at(0, count), RGFX_ALLOCATIONS_OFFSET);
            let last = scanout_room_at(count - 1, count) + scanout_room(count);
            assert!(last <= crate::wire::RGFX_CONTEXT_ALLOCATIONS_OFFSET);
        }
        assert_eq!(scanout_room_at(3, 4), RGFX_ALLOCATIONS_OFFSET + (96 << 20));
    }

    /// With a connected state, display 0's room is the whole scanout span, as one display's is,
    /// and each later display's is a room of its own in BAR 5, 0x555_0000 bytes, none past the
    /// BAR's end: the rooms are those of no count
    #[test]
    fn connected_displays_rooms_are_the_whole_span_then_bar_5() {
        use crate::wire::{RGFX_DISPLAYS_MAX, RGFX_SCANOUTS_SPAN};
        assert_eq!(ScanoutRoom::connected(0), ScanoutRoom::split(0, 1));
        assert!(!ScanoutRoom::connected(0).fitted);
        assert_eq!(RGFX_SCANOUTS_ROOM, 0x555_0000);
        let mut end = RGFX_SCANOUTS_OFFSET;
        for display in 1..RGFX_DISPLAYS_MAX {
            let room = ScanoutRoom::connected(display);
            assert!(room.fitted);
            assert_eq!(
                room.start, end,
                "display {display}'s room follows the one before"
            );
            assert_eq!(room.start % RGFX_SCANOUT_ROOM_ALIGN, 0);
            end = room.start + room.bytes;
        }
        assert!(end <= RGFX_SCANOUTS_OFFSET + RGFX_SCANOUTS_SPAN);
        let room = ScanoutRoom::connected(1);
        assert!(room.holds(room.start, room.bytes));
        assert!(!room.holds(room.start - 4, 8));
        assert!(!room.holds(room.start + room.bytes - 4, 8));
        assert!(laid_out(6016, 3384) <= room.bytes);
        assert!(laid_out(7680, 4320) > room.bytes);
    }

    /// A display whose window keeps a shape offers whole numbers of the shape's step alone: its
    /// first mode, each smaller mode (the largest whole steps at most its step's fraction of the
    /// first's width), the larger one on a dense screen, at every rate and in every room, so a
    /// mode the guest picks in its Displays settings is of the window's shape exactly
    #[test]
    fn a_shaped_display_offers_whole_steps_alone() {
        let mode = |width, height| Mode {
            width,
            height,
            refresh_mhz: 120_000,
            scale_120ths: 240,
        };
        let sizes = |modes: &[Mode]| -> Vec<(u32, u32)> {
            let mut sizes: Vec<_> = modes.iter().map(|m| (m.width, m.height)).collect();
            sizes.dedup();
            sizes
        };
        let modes = offered_modes_shaped_in(
            mode(1920, 1080),
            &[],
            ScanoutRoom::split(0, 1),
            true,
            Some((32, 18)),
        );
        assert_eq!(
            sizes(&modes),
            [
                (1920, 1080),
                (1664, 936),
                (1504, 846),
                (1440, 810),
                (1280, 720),
                (2560, 1440)
            ]
        );
        for (step, first) in [
            ((32, 18), (3840, 2160)),
            ((16, 10), (2880, 1800)),
            ((16, 12), (2048, 1536)),
            ((128, 54), (3840, 1620)),
            ((112, 48), (2464, 1056)),
            ((144, 256), (1152, 2048)),
            ((32, 18), (7680, 4320)),
        ] {
            for room in [
                ScanoutRoom::split(0, 1),
                ScanoutRoom::split(0, 4),
                ScanoutRoom::connected(2),
            ] {
                let modes = offered_modes_shaped_in(
                    mode(first.0, first.1),
                    &[60_000, 50_000],
                    room,
                    true,
                    Some(step),
                );
                for m in &modes {
                    let steps = m.width / step.0;
                    assert!(steps > 0, "{step:?} {m:?}");
                    assert_eq!((m.width, m.height), (step.0 * steps, step.1 * steps));
                    assert!(
                        laid_out(m.width, m.height) <= room.bytes,
                        "{m:?} in {room:?}"
                    );
                }
            }
        }
        // Without a shape: as before.
        assert_eq!(
            offered_modes_shaped_in(mode(1920, 1080), &[], ScanoutRoom::split(0, 1), true, None),
            offered_modes(mode(1920, 1080), &[], 1, true)
        );
    }

    /// Display 0 of a device with a connected state offers what one display offers, an 8K
    /// screen's mode as it is among them; a later display offers the largest mode its BAR 5 room
    /// holds, and no other mode past it
    #[test]
    fn connected_displays_offer_modes_their_rooms_hold() {
        let mode = Mode {
            width: 7680,
            height: 4320,
            refresh_mhz: 60_000,
            scale_120ths: 240,
        };
        assert_eq!(
            offered_modes_in(mode, &[], ScanoutRoom::connected(0), true),
            offered_modes(mode, &[], 1, true)
        );
        let modes = offered_modes_in(mode, &[], ScanoutRoom::connected(2), true);
        assert_eq!((modes[0].width, modes[0].height), (6272, 3528));
        for m in &modes {
            assert!(laid_out(m.width, m.height) <= RGFX_SCANOUTS_ROOM, "{m:?}");
        }
        let small = Mode {
            width: 2560,
            height: 1440,
            ..mode
        };
        assert_eq!(
            offered_modes_in(small, &[], ScanoutRoom::connected(3), true),
            offered_modes(small, &[], 1, true)
        );
    }

    /// [`offered_in`] for a display of a device of `count`.
    fn offered_in_room(mode: Mode, count: u32) -> Mode {
        offered_in(mode, ScanoutRoom::split(0, count))
    }

    /// One display offers its screen's mode, however large; several offer each the largest of
    /// its ratio that fits a room, 16 pixels wide and 2 high a step, at its rate and scale
    #[test]
    fn a_display_offers_the_largest_mode_of_its_ratio_its_room_holds() {
        let mode = |width, height| Mode {
            width,
            height,
            refresh_mhz: 120_000,
            scale_120ths: 240,
        };
        // One display: as it is, 8K included.
        assert_eq!(offered_in_room(mode(7680, 4320), 1), mode(7680, 4320));
        // What fits stays: four take up to 3840 x 2160 (31.6 MiB of 32), two 5120 x 2880.
        assert_eq!(offered_in_room(mode(3840, 2160), 4), mode(3840, 2160));
        assert_eq!(offered_in_room(mode(5120, 2880), 2), mode(5120, 2880));
        assert_eq!(offered_in_room(mode(1920, 1080), 4), mode(1920, 1080));
        // Too large: the largest of its ratio that fits.
        assert_eq!(offered_in_room(mode(7680, 4320), 4), mode(3840, 2160));
        assert_eq!(offered_in_room(mode(7680, 4320), 2), mode(5440, 3060));
        assert_eq!(offered_in_room(mode(5120, 2880), 4), mode(3840, 2160));
        // Each a step of the window's modes, and inside its room.
        for (w, h) in [(6016, 3384), (5120, 1440), (4096, 4096), (7680, 2160)] {
            for count in 2..=4 {
                let offered = offered_in_room(mode(w, h), count);
                assert_eq!(offered.width % 16, 0, "{w}x{h} on {count}");
                assert_eq!(offered.height % 2, 0, "{w}x{h} on {count}");
                assert!(laid_out(offered.width, offered.height) <= scanout_room(count));
                assert!(offered.width <= w && offered.height <= h);
                if offered == mode(w, h) {
                    continue;
                }
                // The next step up does not fit.
                let up = offered.width + 16;
                let up_height = (u64::from(up) * u64::from(h) / u64::from(w)) as u32 & !1;
                assert!(
                    laid_out(up, up_height) > scanout_room(count),
                    "{w}x{h} on {count}"
                );
                assert_eq!((offered.refresh_mhz, offered.scale_120ths), (120_000, 240));
            }
        }
    }

    /// The modes a display offers for a screen of `width` x `height` at 2x on a device of `count`
    /// displays, to a guest told the screen's scale, as sizes.
    fn sizes(width: u32, height: u32, count: u32) -> Vec<(u32, u32)> {
        let mode = Mode {
            width,
            height,
            refresh_mhz: 59_940,
            scale_120ths: 240,
        };
        offered_modes(mode, &[], count, true)
            .iter()
            .map(|m| (m.width, m.height))
            .collect()
    }

    /// A 4K screen is offered the modes a Mac lists for an external 4K screen, its own first, and
    /// last the 5120 x 2880 a Mac draws "looks like 2560 x 1440" at; a screen of the Mac panel
    /// four of the steps were read from is offered that panel's modes at those steps, and two of
    /// the external screen's steps between them, then its larger mode
    #[test]
    fn a_display_offers_its_screen_s_ratio_at_a_mac_s_steps() {
        assert_eq!(
            sizes(3840, 2160, 1),
            [
                (3840, 2160),
                (3360, 1890),
                (3008, 1692),
                (2880, 1620),
                (2560, 1440),
                (1920, 1080),
                (1440, 810),
                (5120, 2880)
            ]
        );
        assert_eq!(
            sizes(3072, 1920, 1),
            [
                (3072, 1920),
                (2688, 1680),
                (2400, 1500),
                (2304, 1440),
                (2048, 1280),
                (1536, 960),
                (1152, 720),
                (4096, 2560)
            ]
        );
        assert_eq!(
            sizes(2560, 1440, 2),
            [
                (2560, 1440),
                (2240, 1260),
                (2000, 1124),
                (1920, 1080),
                (1696, 954),
                (1280, 720),
                (3408, 1916)
            ]
        );
    }

    /// Where its screen lists no other rate, every mode a display offers carries its first mode's
    /// refresh rate and scale, the guest running at the host screen's rate whichever it picks; a
    /// smaller mode is a multiple of 16 pixels wide and even high, smaller each way than the
    /// first, and the one larger mode of a screen at 1.5, last, the same steps at 4/3 of the
    /// first's width; each is of the first's ratio to within those steps, and there are at most
    /// `MODES_MAX`
    #[test]
    fn every_mode_has_the_screen_s_rate_and_steps() {
        for (w, h) in [
            (3840, 2160),
            (3456, 2234),
            (1712, 1148),
            (1366, 768),
            (1001, 777),
            (2160, 3840),
            (5120, 1440),
            (7680, 4320),
        ] {
            for count in 1..=crate::wire::RGFX_DISPLAYS_MAX {
                let mode = Mode {
                    width: w,
                    height: h,
                    refresh_mhz: 143_912,
                    scale_120ths: 180,
                };
                let modes = offered_modes(mode, &[], count, true);
                assert!(modes.len() <= MODES_MAX, "{w}x{h} on {count}");
                assert_eq!(modes[0], offered_in_room(mode, count));
                let (fw, fh) = (u64::from(modes[0].width), u64::from(modes[0].height));
                for (i, m) in modes.iter().enumerate().skip(1) {
                    assert_eq!((m.refresh_mhz, m.scale_120ths), (143_912, 180));
                    assert_eq!((m.width % 16, m.height % 2), (0, 0), "{m:?} of {w}x{h}");
                    if m.width > modes[0].width {
                        assert_eq!(i, modes.len() - 1, "{m:?} of {w}x{h} on {count}");
                        assert_eq!(u64::from(m.width), (fw * 4 / 3) & !15, "{m:?} of {w}x{h}");
                        assert!(m.height > modes[0].height, "{m:?} of {w}x{h}");
                    } else {
                        assert!(m.width < modes[0].width && m.height < modes[0].height);
                    }
                    assert!(laid_out(m.width, m.height) <= scanout_room(count));
                    // The first mode's height for the width, less under two rows.
                    let exact = u64::from(m.width) * fh / fw;
                    assert!(exact - u64::from(m.height) < 2, "{m:?} of {w}x{h}");
                }
            }
        }
    }

    /// The rates of the modes `modes`, each once, in the order they first come.
    fn rates_of(modes: &[Mode]) -> Vec<u32> {
        let mut rates: Vec<u32> = Vec::new();
        for m in modes {
            if !rates.contains(&m.refresh_mhz) {
                rates.push(m.refresh_mhz);
            }
        }
        rates
    }

    /// A screen that lists other rates below its own offers every size again at each of them,
    /// highest first, after its sizes at its own rate, which come first as they do with no other
    /// rate, and its larger size last at each rate: a 3840 x 2400 panel at 120 Hz, which lists
    /// 60 too, offers its seven sizes at 120, then the seven at 60, then 5120 x 3200 at 120 and 60
    #[test]
    fn a_screen_s_other_rates_offer_every_size_again() {
        let first = Mode {
            width: 3840,
            height: 2400,
            refresh_mhz: 120_000,
            scale_120ths: 240,
        };
        let alone = offered_modes(first, &[], 1, true);
        assert_eq!(alone.len(), 8);
        let modes = offered_modes(first, &[120_000, 60_000], 1, true);
        assert_eq!(modes.len(), 16);
        assert_eq!(modes[0], first, "the default first, at the screen's rate");
        assert_eq!(modes[..7], alone[..7]);
        for (at_60, at_120) in modes[7..14].iter().zip(&alone[..7]) {
            let again = Mode {
                refresh_mhz: 60_000,
                ..*at_120
            };
            assert_eq!(*at_60, again);
        }
        let larger = Mode {
            width: 5120,
            height: 3200,
            ..first
        };
        assert_eq!(alone[7], larger);
        let larger_at_60 = Mode {
            refresh_mhz: 60_000,
            ..larger
        };
        assert_eq!(modes[14..], [larger, larger_at_60]);
        // With no other rate, or only the screen's own, the display offers what it did.
        assert_eq!(offered_modes(first, &[120_000], 1, true), alone);
    }

    /// Of rates within 0.5 Hz of each other, the guest's kexts' tolerance, the one nearer the
    /// screen's rate is kept, whatever order the screen lists them in; one within 0.5 Hz of the
    /// screen's own, or above it, is not offered; seven sizes and the larger one take three rates
    /// each, the highest: the M3 Max's ProMotion panel at 120 Hz offers 120, 60 and 50, and a
    /// 4K screen at 60 Hz 60, 50 and 30
    #[test]
    fn rates_closer_than_the_kexts_tolerance_keep_the_one_nearer_the_screen_s() {
        let mode = |width, height, refresh_mhz| Mode {
            width,
            height,
            refresh_mhz,
            scale_120ths: 240,
        };
        // Below 120 Hz: 60 rather than 59.94, listed either way round; 48 rather than 47.95.
        for listed in [
            [60_000, 59_940, 48_000, 47_952],
            [59_940, 60_000, 47_952, 48_000],
        ] {
            assert_eq!(other_rates(120_000, &listed, 9), [60_000, 48_000]);
        }
        // Rates more than 0.5 Hz apart are both kept; 0.5 Hz apart, the nearer alone.
        assert_eq!(other_rates(120_000, &[60_000, 59_400], 9), [60_000, 59_400]);
        assert_eq!(other_rates(120_000, &[60_000, 59_500], 9), [60_000]);
        // At 60 Hz: 59.94 is the screen's own to the kexts, and 120 is above it.
        assert_eq!(other_rates(60_000, &[120_000, 59_940, 50_000], 9), [50_000]);
        // Unknown rates (0) count for nothing.
        assert_eq!(other_rates(60_000, &[0, 30_000], 9), [30_000]);
        // The M3 Max's panel, as CoreGraphics lists it (macOS 27.0.1).
        let promotion = mode(3456, 2234, 120_000);
        let listed = [120_000, 60_000, 59_940, 50_000, 48_000, 47_952];
        let modes = offered_modes(promotion, &listed, 1, true);
        let sizes = offered_modes(promotion, &[], 1, true).len();
        assert_eq!(rates_of(&modes), [120_000, 60_000, 50_000]);
        assert_eq!(modes.len(), sizes * 3);
        // A 4K screen at 60 Hz, as KWin lists its modes of that size (read 2026-12-03).
        let uhd = mode(3840, 2160, 60_000);
        let listed = [
            59_997, 60_000, 60_000, 59_940, 50_000, 30_000, 30_000, 29_970, 25_000, 24_000, 23_976,
        ];
        let modes = offered_modes(uhd, &listed, 1, true);
        assert_eq!(rates_of(&modes), [60_000, 50_000, 30_000]);
        assert_eq!(modes.len(), 24);
    }

    /// However many rates a screen lists, a display offers at most `RATED_MODES_MAX` modes, and
    /// every size it offers at each rate it offers, its first mode first (the larger mode a guest told
    /// a dense screen's scale is offered after them:
    /// `a_dense_screen_s_display_offers_a_larger_mode_after_every_other`)
    #[test]
    fn other_rates_hold_the_bound_and_every_size_takes_each() {
        let listed: Vec<u32> = (1..=40).map(|hz| hz * 6_000).collect();
        for (w, h) in [(3840, 2160), (1366, 768), (2160, 3840), (7680, 4320)] {
            for count in 1..=crate::wire::RGFX_DISPLAYS_MAX {
                let first = Mode {
                    width: w,
                    height: h,
                    refresh_mhz: 240_000,
                    scale_120ths: 240,
                };
                let sizes = offered_modes(first, &[], count, false);
                let modes = offered_modes(first, &listed, count, false);
                assert!(modes.len() <= RATED_MODES_MAX, "{w}x{h} on {count}");
                assert_eq!(modes[..sizes.len()], sizes[..], "{w}x{h} on {count}");
                assert_eq!(modes.len() % sizes.len(), 0, "{w}x{h} on {count}");
                assert!(modes.len() / sizes.len() >= 3, "{w}x{h} on {count}");
                for (i, m) in modes.iter().enumerate() {
                    let size = sizes[i % sizes.len()];
                    assert_eq!((m.width, m.height), (size.width, size.height));
                    assert_eq!(m.scale_120ths, 240);
                }
            }
        }
    }

    /// On a screen above 1x, a display whose guest is told the screen's scale offers a larger
    /// mode after every mode it offered before, at each of their rates: 4/3 of its first mode's
    /// width, a 3840 x 2160 window's 5120 x 2880, the backing of "looks like 2560 x 1440". Every
    /// mode before it keeps its place, the first, which the guest prefers, among them, so the
    /// guest's kexts give each the ID they gave it before. At 1x (and before a screen shows the
    /// display, at 0), or to a guest not told the scale, the display offers what it did; where
    /// the larger mode's scanout misses the room, it is left out, never a rate or a smaller mode.
    /// However many rates the screen lists, it is offered at each the display takes: a screen of
    /// six sizes at four rates (1920 x 1200, 2560 x 1440) keeps its one HiDPI size above half
    #[test]
    fn a_dense_screen_s_display_offers_a_larger_mode_after_every_other() {
        let mode = |width, height, refresh_mhz, scale_120ths| Mode {
            width,
            height,
            refresh_mhz,
            scale_120ths,
        };
        // A 4K screen at 2.1 (252), alone and with the rates KWin lists at its size.
        let uhd = mode(3840, 2160, 60_000, 252);
        let untold = offered_modes(uhd, &[], 1, false);
        assert_eq!(untold.len(), 7);
        let told = offered_modes(uhd, &[], 1, true);
        assert_eq!(told[..7], untold[..]);
        assert_eq!(told[7..], [mode(5120, 2880, 60_000, 252)]);
        let listed = [60_000, 50_000, 30_000];
        let untold = offered_modes(uhd, &listed, 1, false);
        let told = offered_modes(uhd, &listed, 1, true);
        assert_eq!(told[..21], untold[..]);
        assert_eq!(
            told[21..],
            [
                mode(5120, 2880, 60_000, 252),
                mode(5120, 2880, 50_000, 252),
                mode(5120, 2880, 30_000, 252)
            ]
        );
        // At 1x none, from just above it (the kexts' HiDPI rule) one.
        for (scale, more) in [(0, 0), (120, 0), (121, 1), (180, 1), (240, 1)] {
            let first = mode(3840, 2160, 60_000, scale);
            let told = offered_modes(first, &[], 1, true);
            assert_eq!(told.len(), 7 + more, "at {scale}");
        }
        // Too large for the room of three displays (42.6 MiB), not for two (64 MiB).
        assert_eq!(sizes(3840, 2160, 2).last(), Some(&(5120, 2880)));
        assert_eq!(sizes(3840, 2160, 3).last(), Some(&(1440, 810)));
        // Six sizes at four rates, all their bound takes: the larger mode comes at the four too.
        let listed = [100_000, 60_000, 50_000, 30_000];
        for (w, h, larger) in [(1920, 1200, (2560, 1600)), (2560, 1440, (3408, 1916))] {
            let six = mode(w, h, 120_000, 180);
            let untold = offered_modes(six, &listed, 2, false);
            assert_eq!(untold.len(), 24);
            let told = offered_modes(six, &listed, 2, true);
            assert_eq!(told[..24], untold[..]);
            assert_eq!(
                told[24..],
                [120_000, 100_000, 60_000, 50_000].map(|hz| mode(larger.0, larger.1, hz, 180))
            );
        }
        // No larger mode where the step gives no more pixels.
        assert_eq!(sizes(16, 12, 1), [(16, 12)]);

        // Any screen: the told list starts with the untold one and adds one size at most, larger
        // each way, of the first's ratio and steps, in the room, at each of its rates in order.
        let many: Vec<u32> = (1..=40).map(|hz| hz * 6_000).collect();
        for (w, h) in [
            (3840, 2160),
            (3456, 2234),
            (1366, 768),
            (2160, 3840),
            (7680, 4320),
        ] {
            for count in 1..=crate::wire::RGFX_DISPLAYS_MAX {
                for scale in [0, 120, 121, 180, 252] {
                    for listed in [&[][..], &[120_000, 60_000, 50_000][..], &many[..]] {
                        let first = mode(w, h, 144_000, scale);
                        let untold = offered_modes(first, listed, count, false);
                        let told = offered_modes(first, listed, count, true);
                        let case = format!("{w}x{h} on {count} at {scale}, {} rates", listed.len());
                        assert!(told.len() <= MODES_MAX, "{case}");
                        assert_eq!(told[..untold.len()], untold[..], "{case}");
                        let extra = &told[untold.len()..];
                        if extra.is_empty() {
                            continue;
                        }
                        assert!(scale > 120, "{case}");
                        assert_eq!(rates_of(extra), rates_of(&untold), "{case}");
                        assert_eq!(extra.len(), rates_of(&untold).len(), "{case}");
                        let (fw, fh) = (u64::from(untold[0].width), u64::from(untold[0].height));
                        for m in extra {
                            assert_eq!((m.width, m.height), (extra[0].width, extra[0].height));
                            assert_eq!(u64::from(m.width), (fw * 4 / 3) & !15, "{case}");
                            assert!(m.height > untold[0].height, "{case}");
                            assert_eq!((m.height % 2, m.scale_120ths), (0, scale), "{case}");
                            assert!(laid_out(m.width, m.height) <= scanout_room(count));
                            let exact = u64::from(m.width) * fh / fw;
                            assert!(exact - u64::from(m.height) < 2, "{case}");
                        }
                    }
                }
            }
        }
    }

    /// On a screen between 1.1x and 2x a display offers, after every other mode, the one whose
    /// HiDPI size is the host's own desktop: a 1920 x 1200 screen at 1.25 offers 3072 x 1920, which
    /// looks like 1536 x 960. It is left out below 1.1, from 2x, at 1.5, where the 4/3 mode is it,
    /// and wherever the room does not hold it
    #[test]
    fn a_fractional_screen_s_display_offers_the_size_of_the_host_s_desktop() {
        let offered = |(w, h): (u32, u32), scale_120ths, count, step| {
            let first = Mode {
                width: w,
                height: h,
                refresh_mhz: 60_000,
                scale_120ths,
            };
            let room = ScanoutRoom::split(0, count);
            offered_modes_shaped_in(first, &[], room, true, step)
                .iter()
                .map(|m| (m.width, m.height))
                .filter(|&(width, _)| width > w)
                .collect::<Vec<(u32, u32)>>()
        };
        let (wuxga, third) = ((1920, 1200), (2560, 1600));
        for (scale, own) in [
            (121, None),
            (126, None),
            (131, None),
            (132, Some((3488, 2180))),
            (144, Some((3200, 2000))),
            (150, Some((3072, 1920))),
            (160, Some((2880, 1800))),
            (179, None),
            (180, None),
            (181, None),
            (200, Some((2304, 1440))),
            (210, Some((2192, 1370))),
            (228, Some((2016, 1260))),
            (239, None),
            (240, None),
            (252, None),
            (360, None),
        ] {
            let larger: Vec<_> = [third].into_iter().chain(own).collect();
            assert_eq!(offered(wuxga, scale, 1, None), larger, "at {scale}");
        }
        assert_eq!(
            offered((2560, 1440), 150, 1, None),
            [(3408, 1916), (4096, 2304)]
        );
        // 6144 x 3456 is 81 MiB: one display's room holds it and two displays' do not. At 1.75 on
        // three displays the room of 42.6 MiB holds the scale's mode and not the 4/3 one.
        let uhd = (3840, 2160);
        assert_eq!(offered(uhd, 150, 1, None), [(5120, 2880), (6144, 3456)]);
        assert_eq!(offered(uhd, 150, 2, None), [(5120, 2880)]);
        assert_eq!(offered(uhd, 210, 3, None), [(4384, 2466)]);
        // Whole steps of a window's shape.
        assert_eq!(
            offered((1920, 1080), 210, 1, Some((32, 18))),
            [(2560, 1440), (2176, 1224)]
        );
    }

    /// The mode of the host's scale comes last, at each rate the display offers, and every mode
    /// before it stays where it was; it never takes the display past the kexts' 64 modes
    #[test]
    fn the_scale_s_mode_follows_every_other_at_every_rate() {
        let first = |width, height, scale_120ths| Mode {
            width,
            height,
            refresh_mhz: 165_000,
            scale_120ths,
        };
        let listed = [165_000, 120_000, 60_000, 50_000];
        let whole = offered_modes(first(1920, 1200, 180), &listed, 1, true);
        let scaled = offered_modes(first(1920, 1200, 150), &listed, 1, true);
        let shown = |modes: &[Mode]| -> Vec<(u32, u32, u32)> {
            (modes.iter())
                .map(|m| (m.width, m.height, m.refresh_mhz))
                .collect()
        };
        assert_eq!((whole.len(), scaled.len()), (28, 32));
        assert_eq!(shown(&scaled[..28]), shown(&whole));
        assert_eq!(shown(&scaled[28..]), listed.map(|hz| (3072, 1920, hz)));

        let many: Vec<u32> = (1..=40).map(|hz| hz * 4_000).collect();
        for (w, h) in [
            (3840, 2160),
            (1920, 1200),
            (1280, 800),
            (800, 600),
            (640, 480),
        ] {
            for scale in 121..=240 {
                let modes = offered_modes(first(w, h, scale), &many, 1, true);
                let sizes = shown(&modes).into_iter().filter(|m| m.2 == 165_000).count();
                assert!(modes.len() <= MODES_MAX, "{w}x{h} at {scale}");
                assert_eq!(modes.len() % sizes, 0, "{w}x{h} at {scale}");
            }
        }
    }

    /// Sizes of odd pixels, a fixed screen's (`resolution=`), take the steps too, each smaller
    /// mode on even pixels; and a portrait screen's modes are its own ratio, the floor turned;
    /// each larger mode is of the same steps and ratio
    #[test]
    fn odd_and_portrait_screens_offer_their_own_ratio() {
        assert_eq!(
            sizes(1366, 768, 1),
            [(1366, 768), (1184, 664), (1808, 1016)]
        );
        assert_eq!(sizes(1001, 777, 1), [(1001, 777), (864, 670), (1328, 1030)]);
        assert_eq!(
            sizes(1080, 1920, 1),
            [
                (1080, 1920),
                (944, 1678),
                (832, 1478),
                (800, 1422),
                (720, 1280),
                (1440, 2560)
            ]
        );
        assert_eq!(
            sizes(1440, 2560, 1),
            [
                (1440, 2560),
                (1248, 2218),
                (1120, 1990),
                (1072, 1904),
                (960, 1706),
                (720, 1280),
                (1920, 3412)
            ]
        );
    }

    /// No smaller mode is below 800 x 600, the smallest a Mac takes for its desktop (960 x 600
    /// is at it); a screen's own mode is offered whatever its size, its smaller modes only where
    /// a step reaches the floor, and on a screen above 1x its larger one after them
    #[test]
    fn no_smaller_mode_is_below_the_floor() {
        assert_eq!(
            sizes(1280, 800, 1),
            [
                (1280, 800),
                (1120, 700),
                (992, 620),
                (960, 600),
                (1696, 1060)
            ]
        );
        assert_eq!(
            sizes(1920, 1080, 1),
            [
                (1920, 1080),
                (1680, 944),
                (1504, 846),
                (1440, 810),
                (1280, 720),
                (2560, 1440)
            ]
        );
        assert_eq!(
            sizes(1024, 768, 1),
            [(1024, 768), (896, 672), (800, 600), (1360, 1020)]
        );
        assert_eq!(sizes(800, 600, 1), [(800, 600), (1056, 792)]);
        assert_eq!(sizes(640, 480, 1), [(640, 480), (848, 636)]);
        assert_eq!(sizes(0, 0, 1), [(0, 0)]);
    }

    /// The first mode is sized to the display's room on a device of several, and the smaller
    /// modes follow it; on a device of one a screen too large for the room is offered as it is,
    /// and of its smaller modes, and its larger one, only those whose scanout the room holds
    #[test]
    fn smaller_modes_keep_to_the_display_s_room() {
        assert_eq!(sizes(7680, 4320, 4), sizes(3840, 2160, 4));
        assert_eq!(
            sizes(7680, 4320, 2),
            [
                (5440, 3060),
                (4752, 2672),
                (4256, 2394),
                (4080, 2294),
                (3616, 2034),
                (2720, 1530),
                (2032, 1142)
            ]
        );
        // 7168 x 7168, 6416 x 6416 and 6144 x 6144 miss the room's 128 MiB, and so does the
        // larger 10912 x 10912.
        assert_eq!(
            sizes(8192, 8192, 1),
            [(8192, 8192), (5456, 5456), (4096, 4096), (3072, 3072)]
        );
    }

    /// A scanout's range runs from its first row's start to its last row's end
    #[test]
    fn a_scanout_s_range_ends_at_its_last_pixel() {
        let s = Scanout {
            width: 10,
            height: 3,
            stride: 64,
            offset: 0,
        };
        assert_eq!(s.span(), 64 * 2 + 40);
    }
}
