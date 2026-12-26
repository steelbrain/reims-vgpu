//! An X11 window's resize steps: its `WM_NORMAL_HINTS` size increments (`PResizeInc`) and base
//! size (`PBaseSize`), which SDL 3.4.22 has no call for (ICCCM 4.1.2.3). A window that keeps a
//! shape (`crate::geometry::Shape`) asks its window manager for the shape's step as the
//! increments and a base of none, beside the shape's ratio as both aspect bounds, which SDL's own
//! aspect ratio sets (`SDL_SetWindowAspectRatio`, `PAspect`, from SDL's fraction of the float,
//! exact for a ratio of small integers: `SDL_CalculateFraction` walks the Stern-Brocot tree to the
//! float's equal). A window manager that honours both then gives a drag only whole steps. SDL
//! rewrites the hints when its minimum size or aspect ratio changes, reading them back first and
//! clearing only `PMinSize`, `PMaxSize` and `PAspect` (`X11_SetWindowMinMax`, read from SDL
//! 3.4.22's code), so the increments and base size set here stay.
//!
//! Where Xlib or a call of it is missing (`super::xlib`), or SDL's window is not X11's, nothing is
//! set, and the window manager sizes the window by the aspect ratio alone: the window then takes
//! the most whole steps inside the size a drag leaves once the drag ends
//! (`super::super::sdl_thread::sdl::settle`).

use std::ffi::{c_int, c_long};

use sdl3_sys::everything::SDL_Window;

use super::xlib::{x11_window, xlib};

/// `PResizeInc` (`X11/Xutil.h`).
const P_RESIZE_INC: c_long = 1 << 6;
/// `PBaseSize`.
const P_BASE_SIZE: c_long = 1 << 8;

/// An aspect bound of `XSizeHints`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Aspect {
    x: c_int,
    y: c_int,
}

/// Xlib's `XSizeHints` (`X11/Xutil.h`).
#[repr(C)]
pub(super) struct SizeHints {
    flags: c_long,
    x: c_int,
    y: c_int,
    width: c_int,
    height: c_int,
    min_width: c_int,
    min_height: c_int,
    max_width: c_int,
    max_height: c_int,
    width_inc: c_int,
    height_inc: c_int,
    min_aspect: Aspect,
    max_aspect: Aspect,
    base_width: c_int,
    base_height: c_int,
    win_gravity: c_int,
}

/// The increments and base size a window of a shape of `step` pixels asks for, over the hints
/// `hints` it had: the step each way, and a base of none, so its sizes are whole steps.
fn with_steps(hints: &mut SizeHints, step: (u64, u64)) {
    let side = |v: u64| c_int::try_from(v).unwrap_or(c_int::MAX);
    hints.flags |= P_RESIZE_INC | P_BASE_SIZE;
    hints.width_inc = side(step.0);
    hints.height_inc = side(step.1);
    hints.base_width = 0;
    hints.base_height = 0;
}

/// Asks the window manager to size SDL's window `sdl`, on X11, in steps of `step` pixels (the
/// module doc). Whether it was asked: not where SDL's window is not X11's or Xlib is missing.
pub(crate) fn ask_steps(sdl: *mut SDL_Window, step: (u64, u64)) -> bool {
    // SAFETY: SDL's window, on the UI thread.
    let (Some(xlib), Some((display, window))) = (xlib(), unsafe { x11_window(sdl) }) else {
        return false;
    };
    // SAFETY: Xlib's calls over SDL's display and window, on the thread SDL uses them on; the
    // hints are Xlib's, written by `XGetWMNormalHints` and freed here.
    unsafe {
        let hints = (xlib.alloc_size_hints)();
        let Some(hints_ref) = hints.as_mut() else {
            return false;
        };
        let mut supplied: c_long = 0;
        (xlib.get_normal_hints)(display, window, hints, &mut supplied);
        with_steps(hints_ref, step);
        (xlib.set_normal_hints)(display, window, hints);
        (xlib.free)(hints.cast());
        (xlib.flush)(display);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `XSizeHints` has Xlib's layout on a 64-bit host: a long, then 17 ints, padded to 80 bytes.
    #[test]
    fn size_hints_is_xlib_s_layout() {
        assert_eq!(size_of::<SizeHints>(), 80);
        assert_eq!(std::mem::offset_of!(SizeHints, width_inc), 40);
        assert_eq!(std::mem::offset_of!(SizeHints, base_width), 64);
    }

    /// A shape's step becomes the increments, with a base of none, keeping the other hints.
    #[test]
    fn a_shape_s_step_is_the_increments_over_no_base() {
        let mut hints = SizeHints {
            flags: 1 << 4 | 1 << 7,
            x: 0,
            y: 0,
            width: 0,
            height: 0,
            min_width: 320,
            min_height: 180,
            max_width: 0,
            max_height: 0,
            width_inc: 0,
            height_inc: 0,
            min_aspect: Aspect { x: 16, y: 9 },
            max_aspect: Aspect { x: 16, y: 9 },
            base_width: 7,
            base_height: 7,
            win_gravity: 0,
        };
        with_steps(&mut hints, (32, 18));
        assert_eq!(hints.flags, 1 << 4 | 1 << 7 | P_RESIZE_INC | P_BASE_SIZE);
        assert_eq!((hints.width_inc, hints.height_inc), (32, 18));
        assert_eq!((hints.base_width, hints.base_height), (0, 0));
        assert_eq!((hints.min_width, hints.min_aspect.x), (320, 16));
    }
}
