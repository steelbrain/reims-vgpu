//! The window on Windows: SDL3's Win32 window, on the library's UI thread
//! (`super::sdl_thread`), and what Windows adds under it.
//!
//! - **The UI thread owns the window.** A Win32 window's messages go to the thread that made it,
//!   and SDL makes the window and pumps its messages on the thread its video started on, the UI
//!   thread, which waits in SDL between its events as on Linux. **Measured** 2026-11-15 with a
//!   probe of this crate's calls on Windows 11 26H2, an Intel UHD 630 (driver 101.2145): SDL's
//!   video starts on a spawned thread (85 ms), which SDL then takes for its main thread; the
//!   window's HWND belongs to that thread; a second thread makes the window's Vulkan surface
//!   through SDL (`VK_KHR_win32_surface`) and presents 297 frames, FIFO at the screen's 59.94 Hz,
//!   while the first resizes the window, grabs and frees the keyboard, makes it full screen and
//!   windowed again, and hides and shows it, with no error and no stall of either; an event
//!   another thread pushes wakes the UI thread's wait in 0.11 ms (median of 50, at most 10.6 ms).
//! - **DPI.** SDL's video start declares the process per-monitor DPI aware (v2), unless the
//!   process has declared its awareness already (read from SDL 3.4.18's code,
//!   `WIN_InitDPIAwareness`): SDL's sizes are then pixels, its modes have a pixel density of 1,
//!   and a screen's content scale is its DPI over 96, as on X11 (`crate::sdl::units`). A window's
//!   pixels over its size are 1 at any scale, so the scale its guest is told is SDL's display
//!   scale of the window, its monitor's content scale (`super::sdl_thread::sdl::screen_scale`):
//!   1.5 at 150%.
//! - **The keyboard grab** (`SDL_SetWindowKeyboardGrab`, `crate::grab`) is a low-level keyboard
//!   hook SDL installs on the UI thread while the window has the keyboard, which takes the
//!   system's shortcuts (the Windows key, Alt+Tab, Alt+Esc) before Windows does (read from SDL
//!   3.4.18's code, `WIN_GrabKeyboard`). No hook sees Win+L or Ctrl+Alt+Del: they stay
//!   Windows' own. Windows calls the hook on that thread, so it is answered
//!   between the thread's events and jobs.
//! - **The compositor's GPU**: Windows names none to a window's client ([`compositor_device`]),
//!   so the window presents on the runtime's device, as a window does where Linux names none.
//! - **The release chord's keys** ([`HOST_OS`]): the Windows keys are SDL's GUI keys, the keys
//!   the chord holds with Ctrl and Alt, so the title names the chord Ctrl+Alt+Win. SDL gives the
//!   left and right Windows keys (`VK_LWIN` and `VK_RWIN` in the keyboard grab's hook, scan codes
//!   E0 5B and E0 5C otherwise) as `SDL_SCANCODE_LGUI` and `SDL_SCANCODE_RGUI`, the guest's left
//!   and right ⌘ (read from SDL 3.4.18's code, `WIN_KeyboardHookProc` and
//!   `scancodes_windows.h`).
//! - **Full screen to the shell.** A borderless window is SDL's desktop full screen: a popup
//!   window over its monitor's whole rect (read from SDL 3.4.18's code,
//!   `WIN_SetWindowFullscreen`). SDL never tells the shell a window is full screen (read from its
//!   code: it makes the taskbar list only for a window's progress), and a taskbar set to hide
//!   itself then comes up over the window when the pointer meets the screen's bottom edge
//!   (reported on a Windows 11 host). So the window marks it full screen
//!   ([`FullScreenMark`], `ITaskbarList2::MarkFullscreenWindow`) from the moment SDL has made it
//!   so until it hides at the display's end: Microsoft's documentation of the call says the
//!   taskbar then goes to the bottom of the z-order while the window is active, and that taking
//!   the mark away leaves the window to the shell's own detection.
//! - **Modal loops.** Moving or sizing the window, or opening its system menu, runs a modal loop
//!   of Windows' inside the window's message (`WM_ENTERSIZEMOVE`, `WM_ENTERMENULOOP`), which holds
//!   the UI thread until the loop ends. SDL lifts the keys it holds as the loop starts
//!   (`SDL_ResetKeyboard`), but queues their ups, which reach the window's input only once the
//!   loop ends, so a key held in the guest stayed held there through the loop (read from SDL
//!   3.4.18's code, `WIN_WindowProc`). SDL calls its message hook (`SDL_SetWindowsMessageHook`,
//!   set as its video starts, [`hook_messages`]) with either message before its reset, and the
//!   hook has the window's input lift every key and button it holds and send their ups at once
//!   (`super::sdl_thread::sdl::modal_loop_started`); SDL's own ups then send nothing. SDL handles
//!   every message as it would without the hook.
//! - **An arranged window** ([`is_arranged`]): one Windows snapped to a side or a corner of its
//!   screen, or stretched to the screen's height, keeps the size Windows gave it, as a maximized
//!   one does (`super::sdl_thread::sdl::fit_offered`). Windows tells it by `IsWindowArranged`,
//!   which the window looks up in user32 as it first asks, so the process starts on a Windows
//!   whose user32 has no such export, where no window counts as arranged.
//! - **The close's question** ([`ask_in_a_message_box`]) is the system's message box
//!   (`MessageBoxW`), which the window owns, shown on the question thread
//!   (`super::sdl_thread::dialog`), not the UI thread: a message box runs its modal loop on the
//!   thread that shows it, and disables its owner, here another thread's window, until it ends,
//!   so the UI thread runs on, the other windows' events and the work posted to it with it. Its
//!   OK is named Turn Off as it activates, through a CBT hook of the question thread's own
//!   (`SetDlgItemTextW`): Turn Off left of Cancel, the default, which Return and Escape answer. The
//!   display's end sends it Cancel ([`end_message_box`]).

use std::cell::Cell;
use std::ffi::c_void;
use std::ptr::{NonNull, null, null_mut};
use std::sync::OnceLock;

use sdl3_sys::everything::{
    MSG, SDL_GetPointerProperty, SDL_GetWindowFlags, SDL_GetWindowProperties,
    SDL_PROP_WINDOW_WIN32_HWND_POINTER, SDL_SetWindowsMessageHook, SDL_WINDOW_FULLSCREEN,
    SDL_Window,
};
use windows_sys::Win32::Foundation::{
    FALSE, HWND, LPARAM, LRESULT, RPC_E_CHANGED_MODE, S_FALSE, S_OK, TRUE, WPARAM,
};
use windows_sys::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx,
    CoUninitialize,
};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
use windows_sys::Win32::System::Threading::GetCurrentThreadId;
use windows_sys::Win32::UI::Shell::TaskbarList;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, HCBT_ACTIVATE, HCBT_DESTROYWND, IDCANCEL, IDOK, MB_DEFBUTTON2, MB_ICONWARNING,
    MB_OKCANCEL, MB_SETFOREGROUND, MSG as WinMsg, MessageBoxW, PostMessageW, SetDlgItemTextW,
    SetWindowsHookExW, UnhookWindowsHookEx, WH_CBT, WM_COMMAND, WM_ENTERMENULOOP, WM_ENTERSIZEMOVE,
};
use windows_sys::core::{BOOL, GUID, HRESULT};

use super::sdl_thread::dialog::{self, Ender};
use crate::close::{self, Answer};
use crate::grab::HostOs;

/// The OS whose names the title gives the release chord's keys: Ctrl+Alt+Win (the module doc).
pub(super) const HOST_OS: HostOs = HostOs::Windows;

/// The GPU the compositor composites SDL's window on: none known on Windows (the module doc).
///
/// # Safety
///
/// None of its own: `unsafe` as Linux's, which reads SDL's window.
pub(super) unsafe fn compositor_device(_window: *mut SDL_Window) -> Option<(u32, u32)> {
    None
}

/// The window system the windows open through: Windows has one, Win32's, and SDL picks it
/// (`crate::winsys`).
pub(super) fn window_system(_sink: Option<&dyn crate::FrameSink>) -> crate::winsys::Choice {
    crate::winsys::Choice::Sdls
}

/// `IsWindowArranged`'s signature, as Microsoft documents it in `winuser.h`.
type IsWindowArranged = unsafe extern "system" fn(HWND) -> BOOL;

/// Whether Windows has SDL's window `window` arranged (the module doc): false where user32 has no
/// `IsWindowArranged`, or SDL names no window handle.
///
/// # Safety
///
/// On the UI thread, which made `window`, a window SDL has open.
pub(super) unsafe fn is_arranged(window: *mut SDL_Window) -> bool {
    static CALL: OnceLock<Option<IsWindowArranged>> = OnceLock::new();
    let call = CALL.get_or_init(|| {
        let user32: Vec<u16> = "user32.dll\0".encode_utf16().collect();
        // SAFETY: a NUL-terminated name; user32 is loaded in a process that made a window.
        let module = unsafe { GetModuleHandleW(user32.as_ptr()) };
        if module.is_null() {
            return None;
        }
        // SAFETY: the module just found and a NUL-terminated name.
        let found = unsafe { GetProcAddress(module, c"IsWindowArranged".as_ptr().cast()) }?;
        // SAFETY: user32's export of that name has the documented signature.
        Some(unsafe {
            std::mem::transmute::<unsafe extern "system" fn() -> isize, IsWindowArranged>(found)
        })
    });
    let Some(call) = *call else {
        return false;
    };
    // SAFETY: SDL's window, on its thread (the caller's promise); the handle lives while SDL's
    // window does.
    let hwnd = unsafe {
        SDL_GetPointerProperty(
            SDL_GetWindowProperties(window),
            SDL_PROP_WINDOW_WIN32_HWND_POINTER,
            null_mut(),
        )
    };
    // SAFETY: the window's handle, on the thread that made it, or none.
    !hwnd.is_null() && unsafe { call(hwnd) } != FALSE
}

/// The handle of SDL's window `window`, or null where SDL names none.
///
/// # Safety
///
/// On the UI thread, which made `window`, a window SDL has open.
pub(super) unsafe fn handle_of(window: *mut SDL_Window) -> *mut c_void {
    // SAFETY: SDL's window, on its thread (the caller's promise); the handle lives while SDL's
    // window does.
    unsafe {
        SDL_GetPointerProperty(
            SDL_GetWindowProperties(window),
            SDL_PROP_WINDOW_WIN32_HWND_POINTER,
            null_mut(),
        )
    }
}

/// Sets SDL's hook of the UI thread's window messages (the module doc, "Modal loops"), as SDL's
/// video starts on it.
pub(super) fn hook_messages() {
    // SAFETY: SDL's video runs on this thread; the hook is a function, with no data of its own.
    unsafe { SDL_SetWindowsMessageHook(Some(message_hook), null_mut()) };
}

/// SDL's message hook (the module doc, "Modal loops"), on the UI thread: each message SDL takes
/// from the thread's queue, and each a window gets as a modal loop starts and while it runs. A
/// loop's start has the window's input lift what it holds; SDL handles every message as it would
/// without the hook.
unsafe extern "C" fn message_hook(_userdata: *mut c_void, msg: *mut MSG) -> bool {
    // SAFETY: SDL hands a Win32 MSG, which sdl3-sys leaves opaque without a windows-sys feature
    // of its own (it has none for this windows-sys): windows-sys's is the same C struct.
    let Some(msg) = (unsafe { msg.cast::<WinMsg>().as_ref() }) else {
        return true;
    };
    if starts_modal_loop(msg.message) {
        super::sdl_thread::sdl::modal_loop_started(msg.hwnd);
    }
    true
}

/// Whether window message `message` starts a modal loop of Windows' over the window: moving or
/// sizing it (`WM_ENTERSIZEMOVE`), or its system menu (`WM_ENTERMENULOOP`).
fn starts_modal_loop(message: u32) -> bool {
    message == WM_ENTERSIZEMOVE || message == WM_ENTERMENULOOP
}

/// The message box the question thread shows, while it shows one: the window whose close asks,
/// and the box's window once it activates.
#[derive(Clone, Copy)]
struct Asking {
    window: u64,
    shown: Option<usize>,
}

thread_local! {
    /// The message box this thread shows (the question thread's), while it shows one.
    static ASKING: Cell<Option<Asking>> = const { Cell::new(None) };
}

/// Asks the question a close asks for window `window` (`crate::close`) in the system's message
/// box (the module doc), owned by the window whose handle is `owner`, another thread's, on this
/// thread, and waits for its answer ([`message_box_answer`]): `None` where it did not show. Its OK
/// is named Turn Off as it activates ([`cbt`]), and the question thread is told it shows
/// (`dialog::shown`) and goes (`dialog::gone`).
pub(super) fn ask_in_a_message_box(owner: usize, window: u64) -> Option<Answer> {
    // SAFETY: a hook of this thread's own, a function with no data of its own.
    let hook = unsafe { SetWindowsHookExW(WH_CBT, Some(cbt), null_mut(), GetCurrentThreadId()) };
    if hook.is_null() {
        return None;
    }
    ASKING.with(|a| {
        a.set(Some(Asking {
            window,
            shown: None,
        }))
    });
    let text = wide(close::DETAIL);
    let caption = wide(close::QUESTION);
    // SAFETY: NUL-terminated strings that outlive the call; the owner a window of this process's.
    let chosen = unsafe {
        MessageBoxW(
            owner as HWND,
            text.as_ptr(),
            caption.as_ptr(),
            MB_OKCANCEL | MB_ICONWARNING | MB_DEFBUTTON2 | MB_SETFOREGROUND,
        )
    };
    ASKING.with(|a| a.set(None));
    // SAFETY: the hook set above, on this thread.
    unsafe { UnhookWindowsHookEx(hook) };
    message_box_answer(chosen)
}

/// The answer of the message box, which returned `chosen`: Turn Off by its OK alone; Cancel, by
/// its button, Return, Escape or its close, is Cancel; `None` where it did not show (0).
fn message_box_answer(chosen: i32) -> Option<Answer> {
    match chosen {
        0 => None,
        IDOK => Some(Answer::TurnOff),
        _ => Some(Answer::Cancel),
    }
}

/// The question thread's CBT hook while it shows the message box: the box's window, the one
/// window the thread activates, gets Turn Off for its OK's name as it first activates, and the
/// question thread is told it shows, and, as it is destroyed, that it goes.
unsafe extern "system" fn cbt(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match u32::try_from(code) {
        Ok(HCBT_ACTIVATE) => box_activated(wparam as HWND),
        Ok(HCBT_DESTROYWND) => box_destroyed(wparam as HWND),
        _ => {}
    }
    // SAFETY: the hook's own arguments, handed on.
    unsafe { CallNextHookEx(null_mut(), code, wparam, lparam) }
}

/// The message box's window `hwnd` activates: the first time, its OK is named Turn Off and the
/// question thread is told it shows.
fn box_activated(hwnd: HWND) {
    let Some(mut asking) = ASKING.with(Cell::get) else {
        return;
    };
    if asking.shown.is_some() {
        return;
    }
    asking.shown = Some(hwnd as usize);
    ASKING.with(|a| a.set(Some(asking)));
    let turn_off = wide(close::TURN_OFF);
    // SAFETY: the box's window, on this thread, which shows it; a NUL-terminated name it copies.
    unsafe { SetDlgItemTextW(hwnd, IDOK, turn_off.as_ptr()) };
    dialog::shown(asking.window, Ender::Window(hwnd as usize));
}

/// A window of the question thread's, `hwnd`, is destroyed: where it is the message box's, the
/// question thread is told it goes.
fn box_destroyed(hwnd: HWND) {
    if let Some(asking) = ASKING.with(Cell::get)
        && asking.shown == Some(hwnd as usize)
    {
        dialog::gone(asking.window);
    }
}

/// Ends the message box whose window is `hwnd` as Cancel, from any thread: its Cancel's command,
/// posted to its window.
pub(super) fn end_message_box(hwnd: usize) {
    // SAFETY: a message posted, which the box's thread takes; a box gone takes none.
    unsafe { PostMessageW(hwnd as HWND, WM_COMMAND, IDCANCEL as WPARAM, 0) };
}

/// `text` as a NUL-terminated UTF-16 string.
fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

/// `ITaskbarList2`'s interface ID, as the Windows SDK's `shobjidl.h` defines it (windows-sys has
/// the taskbar list's class ID, `CLSID_TaskbarList`, but no COM interfaces).
const IID_ITASKBARLIST2: GUID = GUID::from_u128(0x602d4995_b13a_429b_a66e_1935e44f4317);

/// An `ITaskbarList2` object: a pointer to its methods.
#[repr(C)]
struct TaskbarList2 {
    /// Its methods.
    methods: *const TaskbarList2Methods,
}

/// `ITaskbarList2`'s methods, in `shobjidl.h`'s order: `IUnknown`'s, `ITaskbarList`'s, then its
/// own.
#[repr(C)]
struct TaskbarList2Methods {
    /// `QueryInterface` and `AddRef`, which the mark does not call.
    _unknown: [*const c_void; 2],
    /// `Release`.
    release: unsafe extern "system" fn(*mut TaskbarList2) -> u32,
    /// `HrInit`, which comes before any other of the list's methods.
    hr_init: unsafe extern "system" fn(*mut TaskbarList2) -> HRESULT,
    /// `AddTab`, `DeleteTab`, `ActivateTab` and `SetActiveAlt`, which the mark does not call.
    _tabs: [*const c_void; 4],
    /// `MarkFullscreenWindow`.
    mark_fullscreen_window: unsafe extern "system" fn(*mut TaskbarList2, HWND, BOOL) -> HRESULT,
}

/// The shell's mark of a full-screen window as full screen (the module doc): made marking it,
/// dropped taking the mark away, on the UI thread, which made the window.
///
/// It follows the call's documented contract: the taskbar list (`CLSID_TaskbarList`) is made with
/// `CoCreateInstance` on a thread where COM is initialised, and `HrInit` is called before any of
/// its other methods. COM is SDL's on this thread already, single-threaded (its video start
/// initialises it, `WIN_VideoInit`, read from SDL 3.4.18's code); the mark initialises it again
/// for itself, which COM counts, and lets that go after the list. The list is held while the mark
/// is.
pub(super) struct FullScreenMark {
    /// The taskbar list.
    list: NonNull<TaskbarList2>,
    /// The window marked.
    hwnd: HWND,
    /// Whether the mark's `CoInitializeEx` is matched by a `CoUninitialize`: not where COM was
    /// the thread's already, multi-threaded (`RPC_E_CHANGED_MODE`).
    uninitialize: bool,
}

impl FullScreenMark {
    /// Marks SDL's window `window` full screen to the shell, where SDL has it full screen; `None`
    /// where it is not, or where Windows refuses a step, which is logged for the window titled
    /// `title`.
    ///
    /// # Safety
    ///
    /// On the UI thread, which made `window`, a window SDL has open.
    pub(super) unsafe fn of(window: *mut SDL_Window, title: &str) -> Option<Self> {
        // SAFETY: SDL's window, on its thread (the caller's promise); the handle lives while
        // SDL's window does.
        let (flags, hwnd) = unsafe {
            (
                SDL_GetWindowFlags(window),
                SDL_GetPointerProperty(
                    SDL_GetWindowProperties(window),
                    SDL_PROP_WINDOW_WIN32_HWND_POINTER,
                    null_mut(),
                ),
            )
        };
        if (flags & SDL_WINDOW_FULLSCREEN).0 == 0 {
            return None;
        }
        if hwnd.is_null() {
            unmarked(title, "SDL names no window handle", None);
            return None;
        }
        // SAFETY: SDL's window's handle, on the thread that made the window.
        match unsafe { Self::mark(hwnd) } {
            Ok(mark) => {
                log::info!(
                    target: "reims_vgpu_window",
                    "window {title:?}: marked full screen to the shell, so a taskbar set to hide \
                     itself stays down over it"
                );
                Some(mark)
            }
            Err((step, refused)) => {
                unmarked(title, step, Some(refused));
                None
            }
        }
    }

    /// Marks the window `hwnd` full screen to the shell; else the step Windows refused, and the
    /// `HRESULT` it refused it with.
    ///
    /// # Safety
    ///
    /// On the thread that made `hwnd`, a live window.
    unsafe fn mark(hwnd: HWND) -> Result<Self, (&'static str, HRESULT)> {
        // SAFETY: COM's start on this thread, matched by `let_go` where it is this call's.
        let started = unsafe { CoInitializeEx(null(), COINIT_APARTMENTTHREADED as u32) };
        let uninitialize = match started {
            S_OK | S_FALSE => true,
            RPC_E_CHANGED_MODE => false,
            refused => return Err(("CoInitializeEx", refused)),
        };
        let mut object = null_mut();
        // SAFETY: COM is initialised on this thread; the IDs are the class's and the interface's.
        let made = unsafe {
            CoCreateInstance(
                &TaskbarList,
                null_mut(),
                CLSCTX_INPROC_SERVER,
                &IID_ITASKBARLIST2,
                &mut object,
            )
        };
        let Some(list) = NonNull::new(object.cast::<TaskbarList2>()).filter(|_| made >= 0) else {
            // SAFETY: no list was made; COM's start is let go where it was this call's.
            unsafe { let_go(None, uninitialize) };
            return Err(("CoCreateInstance", made));
        };
        // SAFETY: the list just made, on this thread: `HrInit` first, as its contract asks, then
        // the mark, of the caller's window.
        let refused = unsafe {
            let methods = &*list.as_ref().methods;
            let init = (methods.hr_init)(list.as_ptr());
            if init < 0 {
                Some(("HrInit", init))
            } else {
                let marked = (methods.mark_fullscreen_window)(list.as_ptr(), hwnd, TRUE);
                (marked < 0).then_some(("MarkFullscreenWindow", marked))
            }
        };
        if let Some(refused) = refused {
            // SAFETY: the list is this call's, and marks nothing; COM's start as above.
            unsafe { let_go(Some(list), uninitialize) };
            return Err(refused);
        }
        Ok(Self {
            list,
            hwnd,
            uninitialize,
        })
    }
}

impl Drop for FullScreenMark {
    /// Takes the mark away, then lets the list and COM go, in that order.
    fn drop(&mut self) {
        // SAFETY: the mark's list, initialised, on the UI thread, which made it and the window;
        // the window has not gone yet (`crate::sdl::shell` destroys SDL's window after its OS
        // side lets go).
        let unmarked = unsafe {
            let methods = &*self.list.as_ref().methods;
            (methods.mark_fullscreen_window)(self.list.as_ptr(), self.hwnd, FALSE)
        };
        if unmarked < 0 {
            log::debug!(
                target: "reims_vgpu_window",
                "the shell's full-screen mark was not taken away: {}",
                hresult(unmarked)
            );
        }
        // SAFETY: the mark's list, released once, here; COM's start as in `mark`.
        unsafe { let_go(Some(self.list), self.uninitialize) };
    }
}

/// Releases `list`, then lets COM go on this thread where `uninitialize`.
///
/// # Safety
///
/// `list` is a live list of this thread's, released no more after this; `uninitialize` only for
/// a `CoInitializeEx` of this thread's that nothing else matches.
unsafe fn let_go(list: Option<NonNull<TaskbarList2>>, uninitialize: bool) {
    if let Some(list) = list {
        // SAFETY: the caller's promise.
        unsafe { ((*list.as_ref().methods).release)(list.as_ptr()) };
    }
    if uninitialize {
        // SAFETY: the caller's promise.
        unsafe { CoUninitialize() };
    }
}

/// Logs that the window titled `title` is not marked full screen: at `step`, which Windows
/// refused with `refused` where it returned an `HRESULT`.
fn unmarked(title: &str, step: &str, refused: Option<HRESULT>) {
    let refused = refused.map_or_else(String::new, |r| format!(": {}", hresult(r)));
    log::warn!(
        target: "reims_vgpu_window", kind:% = "no full-screen mark";
        "window {title:?}: not marked full screen to the shell ({step}{refused}), so a taskbar \
         set to hide itself can come up over it"
    );
}

/// An `HRESULT` as Windows prints one: `0x80004005`.
fn hresult(result: HRESULT) -> String {
    format!("{:#010x}", result.cast_unsigned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Windows build's title names the release chord in Windows' keys, Ctrl+Alt+Win: the
    /// constant the SDL thread passes is Windows' (the module doc), not Linux's Super.
    #[test]
    fn a_windows_build_names_the_release_chord_in_windows_keys() {
        assert_eq!(HOST_OS, HostOs::Windows);
        let title = crate::grab::held_suffix(HOST_OS, true, false);
        assert!(
            title.contains("Ctrl+Alt+Win") && !title.contains("Super"),
            "{title}"
        );
    }

    /// The message box's answer is Turn Off by its OK alone, Cancel by any other end, and none
    /// where it did not show
    #[test]
    fn a_message_box_s_answer_is_turn_off_only_by_its_ok() {
        assert_eq!(message_box_answer(IDOK), Some(Answer::TurnOff));
        assert_eq!(message_box_answer(IDCANCEL), Some(Answer::Cancel));
        assert_eq!(message_box_answer(0), None);
    }

    /// Moving or sizing the window and its system menu start a modal loop (the module doc); the
    /// loops' ends and other messages start none
    #[test]
    fn moving_sizing_and_the_system_menu_start_modal_loops() {
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            WM_EXITMENULOOP, WM_EXITSIZEMOVE, WM_KEYDOWN, WM_SYSCOMMAND,
        };
        assert!(starts_modal_loop(WM_ENTERSIZEMOVE));
        assert!(starts_modal_loop(WM_ENTERMENULOOP));
        for other in [WM_EXITSIZEMOVE, WM_EXITMENULOOP, WM_KEYDOWN, WM_SYSCOMMAND] {
            assert!(!starts_modal_loop(other), "{other:#x}");
        }
    }

    /// The hook lets SDL handle every message, a modal loop's start over a window that is none of
    /// the library's among them
    #[test]
    fn the_hook_lets_sdl_handle_every_message() {
        use windows_sys::Win32::UI::WindowsAndMessaging::WM_KEYDOWN;
        for message in [WM_ENTERSIZEMOVE, WM_ENTERMENULOOP, WM_KEYDOWN] {
            // SAFETY: MSG is plain data, for which all zeroes is a valid value.
            let mut msg: WinMsg = unsafe { std::mem::zeroed() };
            msg.message = message;
            // SAFETY: a valid MSG, on a thread with no window open.
            assert!(unsafe { message_hook(null_mut(), (&raw mut msg).cast()) });
        }
    }
}
