//! The state of the Windows host's display, which its GPU's work is timed by (docs/qemu.md,
//! "Windows hosts: timing with the display on"): read, asked to stay on, and turned off by the
//! ordinary command. No setting of the machine is changed.

use std::ffi::{CStr, c_char, c_void};
use std::ptr::{NonNull, null, null_mut};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use crate::com::{Guid, guid, system_function};

/// The state last told: 0 off, 1 on, 2 dimmed.
static STATE: AtomicU32 = AtomicU32::new(u32::MAX);
/// How often it was told, the first time, at the start of the watch, included.
static TOLD: AtomicU32 = AtomicU32::new(0);

/// The function `name` of `library`.
fn function(library: &str, name: &CStr) -> NonNull<c_void> {
    system_function(library, name).unwrap()
}

/// `PowerSettingRegisterNotification`'s callback for the display's state, whose
/// `POWERBROADCAST_SETTING` holds it at byte 20.
unsafe extern "system" fn told(_context: *mut c_void, _kind: u32, data: *mut c_void) -> u32 {
    if !data.is_null() {
        // SAFETY: a setting of this name is a `GUID`, a length and a `DWORD`.
        let state = unsafe { data.cast::<u32>().add(5).read_unaligned() };
        STATE.store(state, Ordering::SeqCst);
        TOLD.fetch_add(1, Ordering::SeqCst);
    }
    0
}

/// The display's state, 0 off, 1 on and 2 dimmed, and how often it was told since the first call.
pub(super) fn state() -> (u32, u32) {
    const CONSOLE_DISPLAY_STATE: Guid = guid(
        0x6fe6_9556,
        0x704a,
        0x47a0,
        [0x8f, 0x24, 0xc2, 0x8d, 0x93, 0x6f, 0xda, 0x47],
    );
    /// `DEVICE_NOTIFY_CALLBACK`.
    const CALLBACK: u32 = 2;
    /// `DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS`.
    #[repr(C)]
    struct Parameters {
        callback: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) -> u32,
        context: *mut c_void,
    }
    type Register =
        unsafe extern "system" fn(*const Guid, u32, *const Parameters, *mut *mut c_void) -> u32;
    static WATCH: OnceLock<u32> = OnceLock::new();
    let result = *WATCH.get_or_init(|| {
        let parameters = Parameters {
            callback: told,
            context: null_mut(),
        };
        let mut handle = null_mut();
        // SAFETY: the function its name exports; the callback lives as long as the process, and so
        // does the registration.
        let result = unsafe {
            let register = function("powrprof.dll", c"PowerSettingRegisterNotification");
            let register = std::mem::transmute::<NonNull<c_void>, Register>(register);
            register(&CONSOLE_DISPLAY_STATE, CALLBACK, &parameters, &mut handle)
        };
        for _ in 0..40 {
            if TOLD.load(Ordering::SeqCst) > 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        result
    });
    assert_eq!(result, 0, "the display's state is not told");
    (STATE.load(Ordering::SeqCst), TOLD.load(Ordering::SeqCst))
}

/// Waits up to `seconds` for the display to be in `state`; whether it is.
fn within(seconds: u32, wanted: u32) -> bool {
    for _ in 0..seconds * 20 {
        if state().0 == wanted {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    state().0 == wanted
}

/// Asks Windows to keep the display on while this thread lives, and lights it with a mouse move of
/// one pixel where it is off; whether it is on.
pub(super) fn light() -> bool {
    /// `ES_CONTINUOUS | ES_DISPLAY_REQUIRED`.
    const KEEP_ON: u32 = 0x8000_0002;
    /// An `INPUT` of a mouse, its union aligned to 8 bytes after the kind.
    #[repr(C)]
    struct Input {
        kind: u64,
        dx: i32,
        dy: i32,
        data: u32,
        flags: u32,
        time: u32,
        extra: usize,
    }
    const _: () = assert!(size_of::<Input>() == 40);
    type Keep = unsafe extern "system" fn(u32) -> u32;
    type Send = unsafe extern "system" fn(u32, *const Input, i32) -> u32;
    // SAFETY: the functions their names export, of their signatures in the SDK's headers.
    unsafe {
        let keep = function("kernel32.dll", c"SetThreadExecutionState");
        std::mem::transmute::<NonNull<c_void>, Keep>(keep)(KEEP_ON);
        if within(1, 1) {
            return true;
        }
        // `INPUT_MOUSE` and `MOUSEEVENTF_MOVE`.
        let moved = Input {
            kind: 0,
            dx: 1,
            dy: 0,
            data: 0,
            flags: 1,
            time: 0,
            extra: 0,
        };
        let send = function("user32.dll", c"SendInput");
        std::mem::transmute::<NonNull<c_void>, Send>(send)(1, &moved, 40);
    }
    within(10, 1)
}

/// Lets go of [`light`]'s request and turns the display off with the ordinary command
/// (`SC_MONITORPOWER`), sent to a window of ours that is never shown; whether it is off.
pub(super) fn turn_off() -> bool {
    /// `ES_CONTINUOUS`, `WM_SYSCOMMAND` and `SC_MONITORPOWER`.
    const LET_GO: u32 = 0x8000_0000;
    const SYSTEM_COMMAND: u32 = 0x0112;
    const MONITOR_POWER: usize = 0xf170;
    type Keep = unsafe extern "system" fn(u32) -> u32;
    type Create = unsafe extern "system" fn(
        u32,
        *const c_char,
        *const c_char,
        u32,
        i32,
        i32,
        i32,
        i32,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *const c_void,
    ) -> *mut c_void;
    type Default = unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize;
    type Destroy = unsafe extern "system" fn(*mut c_void) -> i32;
    let (class, none) = (c"STATIC".as_ptr(), null_mut());
    // SAFETY: the functions their names export, of their signatures in the SDK's headers; the
    // window is made, used and destroyed on this thread.
    unsafe {
        let keep = function("kernel32.dll", c"SetThreadExecutionState");
        std::mem::transmute::<NonNull<c_void>, Keep>(keep)(LET_GO);
        let create = function("user32.dll", c"CreateWindowExA");
        let create = std::mem::transmute::<NonNull<c_void>, Create>(create);
        let window = create(
            0,
            class,
            c"".as_ptr(),
            0,
            0,
            0,
            0,
            0,
            none,
            none,
            none,
            null(),
        );
        assert!(!window.is_null(), "no window to send the command to");
        let default = function("user32.dll", c"DefWindowProcA");
        let default = std::mem::transmute::<NonNull<c_void>, Default>(default);
        default(window, SYSTEM_COMMAND, MONITOR_POWER, 2);
        let off = within(5, 0);
        let destroy = function("user32.dll", c"DestroyWindow");
        std::mem::transmute::<NonNull<c_void>, Destroy>(destroy)(window);
        off
    }
}
