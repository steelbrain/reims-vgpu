//! The gestures on the host's touchpad, whose fingers go on the guest's trackpad
//! (`crate::touch`), so that macOS in the guest makes of them what it makes of any trackpad's.
//!
//! - **Which messages.** Windows 11 gives a window registered for it (`RegisterTouchpadCapableWindow`)
//!   a precision touchpad's gestures of two fingers as pointer messages of the type `PT_TOUCHPAD`,
//!   with each finger's place on the touchpad in 1/100 mm (`GetPointerFrameTouchpadInfoHistory`),
//!   in place of the wheel's messages. The messages begin once Windows knows a gesture from a tap,
//!   a click or the pointer's move, which it keeps, and go to the window the pointer is over. SDL
//!   passes them on (read from SDL 3.4.22's code, `WIN_WindowProc`), so the window's procedure
//!   takes them ahead of SDL's ([`handles`]).
//! - **Which gestures.** The window decides as a gesture's first finger is down
//!   ([`super::super::sdl_thread::sdl::gesture_begins`]) and keeps to it until the last one lifts.
//!   One it leaves goes on to Windows' own handler, message for message, which makes of it the
//!   wheel's messages the window would have had without the registration.
//! - **What a message holds.** Every finger of the gesture, and with it each earlier place of theirs
//!   the window was not told of, as Windows folds the moves of a window that is slow to take them:
//!   the guest gets them all, oldest first. The place of the pointer is the one it had as the
//!   gesture began, and stays.
//! - **What stops the guest's coast.** macOS coasts on from a gesture until a finger touches the
//!   trackpad, and Windows tells a window nothing of a finger alone but the pointer's moves and
//!   clicks. So the window says that it coasts while the guest does (`ReportWindowContentInertia`,
//!   for as long as `touch::Gesture::coast` says), and Windows then tells it of the touch that is to
//!   stop it (`WM_STOPINERTIA`, `WM_ENDINERTIA`), and makes no click of a tap that does.
//! - **Three fingers and four.** Windows' shell acts on those (Task View, another desktop), and gives
//!   them to a process that asks, while one of its windows is in front
//!   (`Windows.UI.Input.TouchpadGesturesController`). A window asks while the guest gets the shell's
//!   keys too ([`take_shell_gestures`]): the shell then does nothing of them. Each event names one
//!   finger, and [`frames`] reads them all from it as from a message. Measured on Windows 11 26H2 with
//!   simulated fingers: Task View stays shut then, and opens with the controller off or another
//!   program's window in front. The events come on the window's thread, which has COM as a
//!   single-threaded apartment, only where it has a dispatcher queue ([`gives_a_queue`]): without one
//!   Windows keeps the gestures from its shell and tells no one.
//! - **Where Windows has no such calls** (before a late Windows 11), nothing is registered and the
//!   touchpad scrolls by the wheel as ever. Microsoft calls them subject to change, so both are
//!   looked up in user32 at run time.
//!
//! What Windows documents of them is "Precision Touchpad" in its Win32 documentation.

use std::cell::{Cell, OnceCell};
use std::ffi::{CStr, c_void};
use std::ptr::null_mut;
use std::sync::OnceLock;

use windows::Foundation::TypedEventHandler;
use windows::UI::Core::PointerEventArgs;
use windows::UI::Input::{TouchpadGesturesController, TouchpadGlobalGestureKinds};
use windows::core::Ref;
use windows_sys::Win32::Foundation::{FALSE, HWND, POINT, RECT, TRUE, WPARAM};
use windows_sys::Win32::Graphics::Gdi::ScreenToClient;
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};
use windows_sys::Win32::System::Performance::QueryPerformanceFrequency;
use windows_sys::Win32::UI::Input::Pointer::{
    GetPointerDeviceRects, GetPointerType, POINTER_FLAG_DOWN, POINTER_FLAG_INCONTACT,
    POINTER_TOUCH_INFO, SkipPointerFrameMessages,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    KillTimer, PT_TOUCHPAD, SetTimer, SystemParametersInfoW, WM_POINTERCAPTURECHANGED,
    WM_POINTERDOWN, WM_POINTERUP, WM_POINTERUPDATE, WM_TIMER,
};
use windows_sys::core::BOOL;

use super::super::sdl_thread::sdl;
use super::wide;
use crate::touch::{Finger, REST_MS};

/// An export as `GetProcAddress` gives it.
type Found = unsafe extern "system" fn() -> isize;
/// `RegisterTouchpadCapableWindow`'s signature, as Microsoft documents it in `winuser.h`.
type Register = unsafe extern "system" fn(HWND, BOOL) -> BOOL;
/// `GetPointerFrameTouchpadInfoHistory`'s: a pointer's ID, how many frames and fingers the buffer
/// has room for, which it answers with how many there are, and the buffer, or null.
type History = unsafe extern "system" fn(u32, *mut u32, *mut u32, *mut POINTER_TOUCH_INFO) -> BOOL;

/// `WM_STOPINERTIA` and `WM_ENDINERTIA`: a finger touched the touchpad as the window's content coasts,
/// and it is to stop there (the module doc). windows-sys has neither. Measured on Windows 11 26H2, with
/// a window that had said it coasts: the first comes about 60 ms after the touch, the second at the lift
/// or as the finger moves on, each with the window in `wparam` and an `lparam` of 0.
const WM_STOPINERTIA: u32 = 0x023B;
const WM_ENDINERTIA: u32 = 0x023C;

/// The window's timers: for the end of the guest's coast, and for the lift of the finger that stopped
/// it. SDL's own has a function's address for its id.
const COASTS: usize = 0x5247_0001;
const RESTS: usize = 0x5247_0002;

/// user32's calls (the module doc).
#[derive(Clone, Copy)]
struct Calls {
    register: Register,
    history: History,
    /// `ReportWindowContentInertia`, of the signature [`Register`] has: whether the window coasts.
    coasts: Register,
}

/// user32's calls, where it has all of them.
fn calls() -> Option<Calls> {
    static CALLS: OnceLock<Option<Calls>> = OnceLock::new();
    *CALLS.get_or_init(|| {
        // SAFETY: a NUL-terminated name; user32 is loaded in a process that made a window.
        let module = unsafe { GetModuleHandleW(wide("user32.dll").as_ptr()) };
        if module.is_null() {
            return None;
        }
        // SAFETY: the module just found and NUL-terminated names; user32's exports of those names
        // have the documented signatures.
        let found = unsafe {
            let find = |name: &CStr| GetProcAddress(module, name.as_ptr().cast());
            find(c"RegisterTouchpadCapableWindow")
                .zip(find(c"GetPointerFrameTouchpadInfoHistory"))
                .zip(find(c"ReportWindowContentInertia"))
                .map(|((register, history), coasts)| Calls {
                    register: std::mem::transmute::<Found, Register>(register),
                    history: std::mem::transmute::<Found, History>(history),
                    coasts: std::mem::transmute::<Found, Register>(coasts),
                })
        };
        if found.is_none() {
            log::info!(
                "this Windows gives a window no touchpad gestures: a touchpad scrolls the guest \
                 as a wheel does"
            );
        }
        found
    })
}

/// Has Windows give the window whose handle is `hwnd` the touchpad's gestures, where it can.
///
/// # Safety
///
/// On the thread that made `hwnd`, a live window or null, which Windows refuses.
pub(super) unsafe fn register(hwnd: HWND) {
    if let Some(calls) = calls() {
        // SAFETY: the caller's promise. Refused, the touchpad scrolls by the wheel.
        unsafe { (calls.register)(hwnd, TRUE) };
    }
}

/// `SPI_GETTOUCHPADPARAMETERS`, which windows-sys does not have, and what it fills
/// (`TOUCHPAD_PARAMETERS` of version 1, as Microsoft documents it): its version, how many fingers the
/// touchpad knows, what one that is no precision touchpad does, flags of which the lowest is
/// `touchpadPresent`, and the user's settings.
const SPI_GETTOUCHPADPARAMETERS: u32 = 0x00AE;
type Parameters = [u32; 11];

/// Whether the host has a precision touchpad now, and Windows gives a window its gestures.
///
/// `GetPointerDevices` does not say: it names no touchpad that Windows simulates, whose gestures a
/// window gets as any's (measured on Windows 11 26H2), and the test below has no other.
pub(super) fn is_there() -> bool {
    let mut parameters: Parameters = [0; 11];
    parameters[0] = 1;
    // SAFETY: a buffer of the size it is told, for the version it names.
    let read = unsafe {
        SystemParametersInfoW(
            SPI_GETTOUCHPADPARAMETERS,
            size_of::<Parameters>() as u32,
            parameters.as_mut_ptr().cast(),
            0,
        )
    };
    calls().is_some() && read != FALSE && parameters[3] & 1 != 0
}

/// Whose the gesture on the touchpad is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Whose {
    /// None is under way, or it began before the window heard of it.
    #[default]
    Nobodys,
    /// The window's, for the guest's trackpad.
    Ours,
    /// Windows' own handler's, which scrolls by the wheel.
    Windows,
}

thread_local! {
    /// The gesture under way over the UI thread's windows: there is one pointer.
    static GESTURE: Cell<Whose> = const { Cell::new(Whose::Nobodys) };
}

/// The window whose handle is `hwnd` got `message`: whether it was a touchpad's, or a timer's of the
/// guest's coast, and the window took it (the module doc). One it did not take goes on to the
/// procedure before.
pub(super) fn handles(hwnd: HWND, message: u32, wparam: WPARAM) -> bool {
    match message {
        WM_POINTERDOWN | WM_POINTERUPDATE | WM_POINTERUP | WM_POINTERCAPTURECHANGED => {
            gesture(hwnd, message, wparam)
        }
        WM_TIMER if wparam == COASTS => {
            coasts(hwnd, None);
            true
        }
        WM_TIMER if wparam == RESTS => {
            // SAFETY: a window of this thread's, and its timer.
            unsafe { KillTimer(hwnd, RESTS) };
            sdl::rests(hwnd, false);
            true
        }
        WM_STOPINERTIA | WM_ENDINERTIA => {
            // Windows knows that it has stopped.
            // SAFETY: a window of this thread's, and its timers.
            unsafe {
                KillTimer(hwnd, COASTS);
                SetTimer(hwnd, RESTS, REST_MS, None);
            }
            sdl::rests(hwnd, true);
            true
        }
        _ => false,
    }
}

/// The guest coasts for `ms` from here, or no more: Windows is told, now and as that ends.
fn coasts(hwnd: HWND, ms: Option<u32>) {
    // SAFETY: a window of this thread's, and its timer.
    unsafe {
        match ms {
            Some(ms) => SetTimer(hwnd, COASTS, ms, None),
            None => KillTimer(hwnd, COASTS) as usize,
        };
        if let Some(calls) = calls() {
            (calls.coasts)(hwnd, BOOL::from(ms.is_some()));
        }
    }
}

/// [`handles`] of a pointer's `message`.
fn gesture(hwnd: HWND, message: u32, wparam: WPARAM) -> bool {
    // `GET_POINTERID_WPARAM`.
    let pointer = (wparam & 0xffff) as u32;
    let mut kind = 0;
    // SAFETY: a value to fill.
    if unsafe { GetPointerType(pointer, &mut kind) } == FALSE || kind != PT_TOUCHPAD {
        return false;
    }
    if message == WM_POINTERCAPTURECHANGED {
        let was = GESTURE.take();
        if was == Whose::Ours {
            sdl::gesture_ends(hwnd);
        }
        return was == Whose::Ours;
    }
    let Some(frames) = calls().and_then(|calls| frames(calls.history, pointer)) else {
        return GESTURE.get() == Whose::Ours;
    };
    let ours = told(hwnd, &frames, message == WM_POINTERDOWN, |first| {
        // The pointer's place, on the desktop, as the window's.
        let mut at = first.pointer;
        // SAFETY: a window of this thread's, and a point to change.
        unsafe { ScreenToClient(hwnd, &mut at) };
        sdl::gesture_begins(hwnd, (at.x as f32, at.y as f32))
    });
    if ours {
        // The other fingers' messages of this frame hold no more than this one's.
        // SAFETY: the pointer whose message this thread handles.
        unsafe { SkipPointerFrameMessages(pointer) };
    }
    ours
}

/// The window whose handle is `hwnd` was told of `frames` of a gesture, as a finger of it touched the
/// touchpad (`touched`) or later: whether the gesture is the window's, which `begins` says of a new one
/// by its first frame.
fn told(hwnd: HWND, frames: &[Frame], touched: bool, begins: impl FnOnce(&Frame) -> bool) -> bool {
    if touched
        && let Some(first) = frames.first()
        && (GESTURE.get() == Whose::Nobodys || first.all_new)
    {
        GESTURE.set(if begins(first) {
            Whose::Ours
        } else {
            Whose::Windows
        });
    }
    let ours = GESTURE.get() == Whose::Ours;
    if ours {
        for frame in frames {
            let coast = sdl::fingers(hwnd, &frame.fingers, frame.pad, frame.time_us);
            if coast.is_some() {
                coasts(hwnd, coast);
            }
        }
    }
    if frames.last().is_some_and(|last| last.fingers.is_empty()) {
        GESTURE.set(Whose::Nobodys);
    }
    ours
}

thread_local! {
    /// The window that asked for the shell's gestures, or null: the one with the keyboard.
    static ASKS: Cell<HWND> = const { Cell::new(null_mut()) };
    /// Windows' giver of them, once a window asked, where it has one.
    static SHELL_S: OnceCell<Option<TouchpadGesturesController>> = const { OnceCell::new() };
    /// The last frame of theirs, which each finger's event tells again.
    static LAST: Cell<u32> = const { Cell::new(0) };
}

/// Has Windows give the window whose handle is `hwnd` the gestures its shell acts on (`takes`), or the
/// shell again (the module doc): whether that changed.
pub(super) fn take_shell_gestures(hwnd: HWND, takes: bool) -> bool {
    if takes == (ASKS.get() == hwnd) {
        return false;
    }
    ASKS.set(if takes { hwnd } else { null_mut() });
    SHELL_S.with(|controller| {
        if let Some(controller) = controller.get_or_init(shell_s) {
            // Refused, the shell keeps them.
            let _ = controller.SetEnabled(takes);
        }
    });
    true
}

/// Windows' giver of the shell's gestures, telling [`shell_gesture`] of each finger's events, off yet.
fn shell_s() -> Option<TouchpadGesturesController> {
    calls()?;
    if !gives_a_queue() {
        return None;
    }
    let made = || -> windows::core::Result<TouchpadGesturesController> {
        let controller = TouchpadGesturesController::CreateForProcess()?;
        let tells = |touched: bool| {
            TypedEventHandler::new(move |_, event: Ref<PointerEventArgs>| {
                shell_gesture(event.ok()?.CurrentPoint()?.PointerId()?, touched);
                Ok(())
            })
        };
        controller.PointerPressed(&tells(true))?;
        controller.PointerMoved(&tells(false))?;
        controller.PointerReleased(&tells(false))?;
        controller.SetSupportedGestures(
            TouchpadGlobalGestureKinds::ThreeFingerManipulations
                | TouchpadGlobalGestureKinds::FourFingerManipulations,
        )?;
        Ok(controller)
    };
    made()
        .inspect_err(|refused| {
            log::info!(
                "this Windows keeps the touchpad's gestures of three fingers and four: {refused}"
            );
        })
        .ok()
}

/// Gives this thread a dispatcher queue, which Windows' events come through as the thread takes its
/// messages, for as long as it runs: whether it has one.
fn gives_a_queue() -> bool {
    /// `DispatcherQueueOptions`, for the thread that calls (`DQTYPE_THREAD_CURRENT`), whose COM stays
    /// as it is (`DQTAT_COM_NONE`).
    #[repr(C)]
    struct Options {
        size: u32,
        thread: i32,
        apartment: i32,
    }
    type Create = unsafe extern "system" fn(Options, *mut *mut c_void) -> i32;
    let options = Options {
        size: size_of::<Options>() as u32,
        thread: 2,
        apartment: 0,
    };
    // The queue's controller, whose reference is never given back: the queue ends with it.
    let mut queue = null_mut();
    // SAFETY: NUL-terminated names; the export of that name has the documented signature, and gets
    // the options it reads and a pointer to fill.
    unsafe {
        let module = LoadLibraryW(wide("CoreMessaging.dll").as_ptr());
        let name = c"CreateDispatcherQueueController";
        !module.is_null()
            && GetProcAddress(module, name.as_ptr().cast())
                .map(|found| std::mem::transmute::<Found, Create>(found))
                .is_some_and(|create| create(options, &mut queue) >= 0)
    }
}

/// The shell's gesture told of the finger `pointer`, as it touched the touchpad (`touched`) or later.
fn shell_gesture(pointer: u32, touched: bool) {
    let hwnd = ASKS.get();
    let Some(frames) = calls().and_then(|calls| frames(calls.history, pointer)) else {
        return;
    };
    let new = frames
        .last()
        .is_some_and(|last| LAST.replace(last.id) != last.id);
    if !hwnd.is_null() && new {
        told(hwnd, &frames, touched, |_| sdl::shell_gesture_begins(hwnd));
    }
}

/// The gesture's fingers at one time.
#[derive(Default)]
struct Frame {
    /// Its number, Windows' own.
    id: u32,
    /// Those on the touchpad.
    fingers: Vec<Finger>,
    /// Whether each of them touches it only now, and there is one: a gesture's beginning.
    all_new: bool,
    /// The touchpad's width and height, in 1/100 mm.
    pad: (i32, i32),
    /// When, in microseconds, wrapping.
    time_us: u32,
    /// Where the pointer was as the gesture began, on the desktop.
    pointer: POINT,
}

/// What the message of `pointer` this thread handles tells of the gesture, oldest first; none where
/// Windows refuses.
fn frames(history: History, pointer: u32) -> Option<Vec<Frame>> {
    let (mut entries, mut fingers) = (0, 0);
    // SAFETY: the two counts to fill, and no buffer.
    unsafe { history(pointer, &mut entries, &mut fingers, null_mut()) };
    let room = usize::try_from(entries).ok()? * usize::try_from(fingers).ok()?;
    if room == 0 {
        return None;
    }
    let mut read = vec![POINTER_TOUCH_INFO::default(); room];
    // SAFETY: a buffer of as many frames of as many fingers as it is told.
    if unsafe { history(pointer, &mut entries, &mut fingers, read.as_mut_ptr()) } == FALSE {
        return None;
    }
    let (entries, fingers) = (entries as usize, fingers as usize);
    if fingers == 0 || entries * fingers > room {
        return None;
    }
    // Windows gives the newest first.
    let frames = read[..entries * fingers].chunks_exact(fingers).rev();
    Some(frames.map(frame).collect())
}

/// One of the frames of a message.
fn frame(read: &[POINTER_TOUCH_INFO]) -> Frame {
    let on = || {
        read.iter()
            .map(|finger| &finger.pointerInfo)
            .filter(|finger| finger.pointerFlags & POINTER_FLAG_INCONTACT != 0)
    };
    let Some(first) = read.first().map(|finger| &finger.pointerInfo) else {
        return Frame::default();
    };
    let (mut pad, mut desktop) = (RECT::default(), RECT::default());
    // SAFETY: the device Windows says the finger is on, and two rectangles to fill, which stay
    // empty where it refuses.
    unsafe { GetPointerDeviceRects(first.sourceDevice, &mut pad, &mut desktop) };
    Frame {
        id: first.frameId,
        fingers: on()
            .map(|finger| Finger {
                id: finger.pointerId,
                at: (
                    finger.ptHimetricLocation.x.saturating_sub(pad.left),
                    finger.ptHimetricLocation.y.saturating_sub(pad.top),
                ),
            })
            .collect(),
        all_new: on().next().is_some() && on().all(|f| f.pointerFlags & POINTER_FLAG_DOWN != 0),
        pad: (
            pad.right.saturating_sub(pad.left),
            pad.bottom.saturating_sub(pad.top),
        ),
        time_us: micros(first.PerformanceCount, first.dwTime),
        pointer: first.ptPixelLocation,
    }
}

/// The time of a frame in microseconds, wrapping, and never 0, which says none: of the high-resolution
/// counter's `count`, or of `ms`, the system's milliseconds, where the frame has none.
fn micros(count: u64, ms: u32) -> u32 {
    static PER_SECOND: OnceLock<u64> = OnceLock::new();
    let per_second = *PER_SECOND.get_or_init(|| {
        let mut hz = 0;
        // SAFETY: a value to fill, which cannot fail on a Windows this runs on.
        unsafe { QueryPerformanceFrequency(&mut hz) };
        u64::try_from(hz).unwrap_or(0)
    });
    if count == 0 || per_second == 0 {
        return ms.wrapping_mul(1000).max(1);
    }
    ((u128::from(count) * 1_000_000 / u128::from(per_second)) as u32).max(1)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::time::Duration;

    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
    use windows_sys::Win32::System::Performance::QueryPerformanceCounter;
    use windows_sys::Win32::UI::Controls::{HSYNTHETICPOINTERDEVICE, POINTER_TYPE_INFO};
    use windows_sys::Win32::UI::Input::Pointer::{
        InjectSyntheticPointerInput, POINTER_FLAG_CONFIDENCE, POINTER_FLAG_INRANGE,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, MSG, PM_REMOVE,
        PeekMessageW, RegisterClassW, SetCursorPos, WM_MOUSEWHEEL, WNDCLASSW, WS_EX_NOACTIVATE,
        WS_EX_TOPMOST, WS_POPUP, WS_VISIBLE,
    };

    use super::*;

    /// The simulated touchpad's width and height, in 1/100 mm.
    const PAD: (i32, i32) = (10_500, 6_500);

    /// `CreateSyntheticPointerDevice2`'s parameters, as Microsoft documents them.
    #[repr(C)]
    struct Simulated {
        kind: i32,
        fingers: u32,
        feedback: u32,
        monitor: *mut c_void,
        width: u32,
        height: u32,
        options: u32,
    }
    type Create = unsafe extern "system" fn(*const Simulated) -> HSYNTHETICPOINTERDEVICE;

    /// What the window got.
    #[derive(Default)]
    struct Got {
        /// Whether it takes the gestures.
        takes: bool,
        /// What its messages told of them.
        frames: Vec<Frame>,
        /// How many of the wheel's messages.
        wheels: usize,
    }
    thread_local! {
        static GOT: RefCell<Got> = RefCell::default();
    }

    unsafe extern "system" fn procedure(
        hwnd: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        let took = GOT.with_borrow_mut(|got| match message {
            WM_POINTERDOWN | WM_POINTERUPDATE | WM_POINTERUP if got.takes => {
                let history = calls().unwrap().history;
                let told = frames(history, (wparam & 0xffff) as u32).unwrap();
                got.frames.extend(told);
                true
            }
            WM_MOUSEWHEEL => {
                got.wheels += 1;
                true
            }
            _ => false,
        });
        if took {
            return 0;
        }
        // SAFETY: the message this procedure was called with.
        unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
    }

    /// Hands the thread's windows their messages for `ms` at least.
    fn pump(ms: u64) {
        for _ in 0..ms.div_ceil(10) {
            let mut message = MSG::default();
            // SAFETY: a message to fill, of this thread's windows.
            while unsafe { PeekMessageW(&mut message, null_mut(), 0, 0, PM_REMOVE) } != FALSE {
                // SAFETY: the message just taken.
                unsafe { DispatchMessageW(&message) };
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Two fingers go 30 mm up the touchpad `device` in 250 ms and lift.
    fn swipe_up(device: HSYNTHETICPOINTERDEVICE) {
        let play = |y: i32, on: bool| {
            let mut count = 0;
            // SAFETY: a value to fill, which cannot fail on a Windows this runs on.
            unsafe { QueryPerformanceCounter(&mut count) };
            // The system's milliseconds, which have to rise from gesture to gesture.
            let at = micros(count.cast_unsigned() / 1000, 0);
            let mut fingers = [POINTER_TYPE_INFO::default(); 2];
            for (id, finger) in fingers.iter_mut().enumerate() {
                finger.r#type = PT_TOUCHPAD;
                let mut touch = POINTER_TOUCH_INFO::default();
                touch.pointerInfo.pointerType = PT_TOUCHPAD;
                touch.pointerInfo.pointerId = id as u32;
                touch.pointerInfo.pointerFlags = POINTER_FLAG_CONFIDENCE
                    | if on {
                        POINTER_FLAG_INRANGE | POINTER_FLAG_INCONTACT
                    } else {
                        0
                    };
                touch.pointerInfo.ptHimetricLocation = POINT {
                    x: 3000 + 2500 * id as i32,
                    y,
                };
                touch.pointerInfo.dwTime = at;
                finger.Anonymous.touchInfo = touch;
            }
            // SAFETY: the device just made, and as many fingers as it is told.
            let played = unsafe { InjectSyntheticPointerInput(device, fingers.as_ptr(), 2) };
            assert_ne!(played, FALSE, "{}", std::io::Error::last_os_error());
            // Windows' clock steps by up to 16 ms.
            pump(20);
        };
        for step in 0..=12 {
            play(4500 - 250 * step, true);
        }
        play(1500, false);
        pump(700);
    }

    /// Windows tells a registered window where each finger of a gesture is, to the lift, and makes the
    /// wheel's messages of a gesture the window leaves to it, as a window not registered gets them
    #[test]
    #[ignore = "moves the host's pointer, and plays fingers on a touchpad that Windows simulates"]
    fn a_gesture_comes_as_its_fingers_or_as_the_wheel() {
        // SAFETY: a NUL-terminated name; user32 is loaded where a window can be made, and its export
        // of that name has the documented signature.
        let create = unsafe {
            GetProcAddress(
                GetModuleHandleW(wide("user32.dll").as_ptr()),
                c"CreateSyntheticPointerDevice2".as_ptr().cast(),
            )
            .map(|found| std::mem::transmute::<Found, Create>(found))
        };
        let (Some(create), Some(_)) = (create, calls()) else {
            panic!("this Windows has no touchpad calls");
        };
        let class = wide("reims-touchpad-test");
        let described = WNDCLASSW {
            lpfnWndProc: Some(procedure),
            lpszClassName: class.as_ptr(),
            ..WNDCLASSW::default()
        };
        // SAFETY: a described class; a window of it with no parent, menu or data; and the pointer's
        // move into the window.
        let hwnd = unsafe {
            RegisterClassW(&described);
            let hwnd = CreateWindowExW(
                WS_EX_TOPMOST | WS_EX_NOACTIVATE,
                class.as_ptr(),
                class.as_ptr(),
                WS_POPUP | WS_VISIBLE,
                200,
                200,
                600,
                400,
                null_mut(),
                null_mut(),
                null_mut(),
                std::ptr::null(),
            );
            SetCursorPos(500, 400);
            hwnd
        };
        assert!(!hwnd.is_null(), "no window");
        let parameters = Simulated {
            kind: PT_TOUCHPAD,
            fingers: 5,
            // POINTER_FEEDBACK_NONE.
            feedback: 3,
            monitor: null_mut(),
            width: PAD.0 as u32,
            height: PAD.1 as u32,
            options: 1,
        };
        // SAFETY: the parameters it reads.
        let device = unsafe { create(&parameters) };
        assert!(!device.is_null(), "{}", std::io::Error::last_os_error());
        // Windows takes the new touchpad's input a moment later.
        pump(500);
        assert!(is_there(), "the touchpad it now has");

        swipe_up(device);
        let plain = GOT.take();
        assert!(plain.wheels > 0, "a window that is not registered scrolls");

        // SAFETY: this thread's window.
        unsafe { register(hwnd) };
        swipe_up(device);
        let left = GOT.take();
        assert!(left.wheels > 0, "a gesture it leaves scrolls it as before");

        GOT.with_borrow_mut(|got| got.takes = true);
        swipe_up(device);
        let taken = GOT.take();
        assert_eq!(taken.wheels, 0, "one it takes scrolls nothing beside");
        assert_eq!(taken.frames.last().unwrap().fingers, [], "lifted");
        // Each finger's message tells of the lift.
        let mut moves = taken.frames.iter().rev();
        let end = moves.find(|frame| !frame.fingers.is_empty()).unwrap();
        let places: Vec<(i32, i32)> = end.fingers.iter().map(|finger| finger.at).collect();
        assert_eq!(places, [(3000, 1500), (5500, 1500)]);
        assert_eq!(end.pad, PAD);
        // SAFETY: this thread's window.
        unsafe { DestroyWindow(hwnd) };
    }
}
