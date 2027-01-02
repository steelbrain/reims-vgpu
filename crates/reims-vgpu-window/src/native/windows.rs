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
//!   process has declared its awareness already (read from SDL 3.4.22's code,
//!   `WIN_InitDPIAwareness`): SDL's sizes are then pixels, its modes have a pixel density of 1,
//!   and a screen's content scale is its DPI over 96, as on X11 (`crate::sdl::units`). A window's
//!   pixels over its size are 1 at any scale, so the scale its guest is told is SDL's display
//!   scale of the window, its monitor's content scale (`super::sdl_thread::sdl::screen_scale`):
//!   1.5 at 150%.
//! - **The keyboard grab** (`SDL_SetWindowKeyboardGrab`, `crate::grab`) is a low-level keyboard
//!   hook SDL installs on the UI thread while the window has the keyboard, which takes the
//!   system's shortcuts (the Windows key, Alt+Tab, Alt+Esc) before Windows does (read from SDL
//!   3.4.22's code, `WIN_GrabKeyboard`). No hook sees Win+L or Ctrl+Alt+Del: they stay
//!   Windows' own. Windows calls the hook on that thread, so it is answered
//!   between the thread's events and jobs.
//! - **The volume keys** ([`take_volume_keys`]): SDL's low-level keyboard hook
//!   (`WIN_KeyboardHookProc`, read from SDL 3.4.22's code) takes only the Windows keys, Alt, Ctrl,
//!   Tab, Escape and PrintScreen and passes every other key on, so mute, volume down and volume up
//!   changed Windows' volume alongside the guest's. While a window has the keyboard and holds the
//!   grab, the UI thread keeps a low-level keyboard hook of its own ([`volume_hook`]) that takes
//!   `VK_VOLUME_MUTE`, `VK_VOLUME_DOWN` and `VK_VOLUME_UP` while that window is still the
//!   foreground window, and pushes their SDL key events onto SDL's queue (`SDL_PushEvent`) rather
//!   than calling the window's input directly, because the hook can run while this thread has the
//!   windows borrowed. It keeps each down from Windows and passes each up on, which changes no
//!   volume: Windows may have had the down, and would count the key as held for good without its
//!   up. A key held as the hook comes is Windows' until it comes up. Where this thread answers
//!   nothing for 300 ms, Windows gives up on the hook for that key, may never call it for the key,
//!   and posts the key's message to the window and tells the shell of it. **Measured** 2027-01-01
//!   on Windows 11 with keys sent by `SendInput` in stalls of 400 ms to 2 s: SDL dropped the
//!   message of an up whose down the hook had taken, as it never heard of the down, and the guest
//!   held the key until it was next pressed. So a volume key's message goes through what the hook
//!   keeps of the keys ([`late_volume_key`]), never through SDL's state of them: what the hook has
//!   seen is dropped, and what it has not is sent as the hook sends it. Windows may take away a
//!   hook that answers late, and tells nobody (Microsoft's documentation of
//!   `LowLevelKeyboardProc`): the keys then reach the guest by their messages, and Windows too, as
//!   without the hook. Play, next, previous and brightness are passed on: the guest has no use for
//!   them, so Windows keeps them. The hook goes once the release chord lets the grab go, or the
//!   window loses the keyboard or closes, and while files are dragged out of the guest.
//! - **Which window gets a key.** A letter, a digit or any other key but the hooks' own reaches the
//!   guest as the key message Windows posts to one window, the one in front: SDL reads no raw
//!   input of a keyboard unless asked (`SDL_WINDOWS_RAW_KEYBOARD`), both hooks pass such a key on
//!   untouched, and a key that comes while SDL has none of the windows in front is no window's
//!   and goes nowhere (read from SDL 3.4.22's code, `WIN_KeyboardHookProc`, `WIN_WindowProc` and
//!   `SDL_SendKeyboardKeyInternal`). **Measured** 2026-12-26 on Windows 11 26H2 (potluck job
//!   141480), two borderless windows made as the library makes them, with the grab, and a window
//!   of another thread's, one clicked at random 300 times and keys sent after it, before SDL
//!   heard of the click among them: each key of either kind reached one window, never two. So a
//!   text that shows in a window here and in another program's was read there by that program
//!   itself, as by a keyboard hook of its own, which sees each letter whatever window has the
//!   keyboard. One exception, for the keys a low-level hook takes alone: where this thread answers
//!   none of its messages for 300 ms, Windows passes such a key on to the shell too, and SDL still
//!   sends it; the hook stays (measured for SDL's hook: 64 stalls of 400 ms to 2.5 s, the same
//!   job).
//! - **Keys a program makes** ([`program_key`]) are told in the log, once each time a window gains
//!   the keyboard and naming no key: Windows says of each message whether a keyboard sent it, a
//!   program made it (`SendInput`), or that it does not know (`GetCurrentInputMessageSource`), its
//!   answer for a message posted to the window (measured in the same job). A program with UI
//!   access counts as a keyboard (Microsoft's documentation of `INPUT_MESSAGE_ORIGIN_ID`).
//! - **The host's input method is off** in every window ([`input_method_off`]): the guest takes
//!   keys, not text, and an input method (IME) that composes, as Japanese, Chinese and Korean
//!   ones do, would compose the keys typed in the window and show its own composition over it,
//!   while each key reached the guest too: SDL sends a key the IME takes (`VK_PROCESSKEY`) with
//!   the scan code its message carries. SDL turns the input method off as it makes each window
//!   (`WIN_StopTextInput`), but keeps one input method state for the process, set up from its
//!   first window, whose input context alone it then takes away (read from SDL 3.4.22's code,
//!   `IME_Init`, `IME_Disable`, `WIN_WindowProc`): the second and later windows kept theirs. So
//!   the library takes away each window's input context itself as SDL makes it, before it shows
//!   (`ImmAssociateContextEx` with no context and no flags), on the UI thread, which made it. SDL
//!   gives a window a context again only as text input starts (`SDL_StartTextInput`), which the
//!   library never calls, and its first window as its video ends (`IME_Quit`).
//! - **The compositor's GPU**: Windows names none to a window's client ([`compositor_device`]),
//!   so the window presents on the runtime's device, as a window does where Linux names none.
//! - **The release chord's keys** ([`HOST_OS`]): the Windows keys are SDL's GUI keys, the keys
//!   the chord holds with Ctrl and Alt, so the title names the chord Ctrl+Alt+Win. SDL gives the
//!   left and right Windows keys (`VK_LWIN` and `VK_RWIN` in the keyboard grab's hook, scan codes
//!   E0 5B and E0 5C otherwise) as `SDL_SCANCODE_LGUI` and `SDL_SCANCODE_RGUI`, the guest's left
//!   and right ⌘ (read from SDL 3.4.22's code, `WIN_KeyboardHookProc` and
//!   `scancodes_windows.h`).
//! - **Full screen to the shell.** A borderless window, and one the full-screen chord took there,
//!   is SDL's desktop full screen: a popup window over its monitor's whole rect (read from SDL
//!   3.4.22's code, `WIN_SetWindowFullscreen`). SDL never tells the shell a window is full screen
//!   (read from its code: it makes the taskbar list only for a window's progress), and a taskbar
//!   set to hide itself then comes up over the window when the pointer meets the screen's bottom
//!   edge (reported on a Windows 11 host). So the window marks it full screen
//!   ([`FullScreenMark`], `ITaskbarList2::MarkFullscreenWindow`) from the moment SDL has made it
//!   so until it leaves full screen or hides at the display's end: Microsoft's documentation of
//!   the call says the taskbar then goes to the bottom of the z-order while the window is active,
//!   and that taking the mark away leaves the window to the shell's own detection.
//! - **Modal loops.** Moving or sizing the window, or opening its system menu, runs a modal loop
//!   of Windows' inside the window's message (`WM_ENTERSIZEMOVE`, `WM_ENTERMENULOOP`), which holds
//!   the UI thread until the loop ends. SDL lifts the keys it holds as the loop starts
//!   (`SDL_ResetKeyboard`), but queues their ups, which reach the window's input only once the
//!   loop ends, so a key held in the guest stayed held there through the loop (read from SDL
//!   3.4.22's code, `WIN_WindowProc`). SDL calls its message hook (`SDL_SetWindowsMessageHook`,
//!   set as its video starts, [`hook_messages`]) with either message before its reset, and the
//!   hook has the window's input lift every key and button it holds and send their ups at once
//!   (`super::sdl_thread::sdl::modal_loop_started`); SDL's own ups then send nothing. SDL handles
//!   every message as it would without the hook, but for a volume key's ("The volume keys").
//! - **An arranged window** ([`is_arranged`]): one Windows snapped to a side or a corner of its
//!   screen, or stretched to the screen's height, keeps the size Windows gave it, as a maximized
//!   one does (`super::sdl_thread::sdl::fit_offered`). Windows tells it by `IsWindowArranged`,
//!   which the window looks up in user32 as it first asks, so the process starts on a Windows
//!   whose user32 has no such export, where no window counts as arranged.
//! - **A shape kept** ([`keep_shape`]): a window that keeps a shape (`crate::geometry::Shape`)
//!   takes whole steps of it through the person's drag. Windows' sizing loop sends the window
//!   `WM_SIZING` with the frame's rectangle as the pointer moves, before it sizes the window, and
//!   takes the rectangle back as the handler leaves it. SDL calls its message hook with each
//!   message a window gets during a modal loop, the rectangle's pointer among them, before it
//!   handles the message itself, and takes the message back as the hook leaves it (read from
//!   SDL 3.4.22's code, `WIN_WindowProc` and `DispatchModalLoopMessageHook`); SDL itself changes
//!   the rectangle only for a window given an aspect ratio, which this one is not. So the hook
//!   makes the rectangle the frame of the most whole steps inside it, led by the edge dragged
//!   (`crate::sdl::units::shaped_drag`): the window never takes a size off its steps, and the
//!   dragged edges give up the difference, the others staying where they were. The content's
//!   borders are the frame's rectangle less the client area's (`GetWindowInfo`), measured at
//!   each message. A maximized or arranged window is sized by the system and sends none, and
//!   keeps the size it is given (`super::sdl_thread::sdl::fit_offered`).
//! - **The close's question** ([`ask_in_a_message_box`]) is the system's message box
//!   (`MessageBoxW`), which the window owns, shown on the question thread
//!   (`super::sdl_thread::dialog`), not the UI thread: a message box runs its modal loop on the
//!   thread that shows it, and disables its owner, here another thread's window, until it ends,
//!   so the UI thread runs on, the other windows' events and the work posted to it with it. Its
//!   OK is named Turn Off as it activates, through a CBT hook of the question thread's own
//!   (`SetDlgItemTextW`): Turn Off left of Cancel, the default, which Return and Escape answer. The
//!   display's end sends it Cancel ([`end_message_box`]).
//! - **The rates of the screen a window fills** ([`listed_rates`]) are asked of Windows
//!   (`EnumDisplaySettingsW`), not read from SDL's list of the screen's modes, which SDL makes from
//!   the same call and a search of DXGI's for each mode (`IDXGIOutput::FindClosestMatchingMode`,
//!   read from SDL 3.4.22's code, `WIN_GetDisplayModes`) and drops at each change of a screen.
//! - **The screen's own rate** ([`current_rate`]) is asked of Windows too, at each snapshot of a
//!   screen. SDL takes it from that search of DXGI's, whose closest match can be a mode of another
//!   size at another rate: a contributor's 3840 x 2160 screen at 160 Hz read as 59.987. Windows
//!   gives whole rates. Where SDL's rate is that whole one with its fraction, SDL's is taken; where
//!   the two differ, Windows' is; and where Windows names no monitor, no rate or another size than
//!   SDL's, SDL's stays.
//! - **A restart, shutdown or sign-out of Windows** ([`hold_session`]) would end the process, and
//!   with it cut the guest's power, with nobody asked. Windows asks each window first
//!   (`WM_QUERYENDSESSION`), and SDL leaves the message to Windows' own handler, which agrees
//!   (read from SDL 3.4.22's code). So the window answers no, with a reason
//!   (`ShutdownBlockReasonCreate`), and Windows shows the reason over the whole screen beside its
//!   own choice, to go on anyway or to cancel (Microsoft's documentation of "Shutdown Changes for
//!   Windows Vista"). The guest is not asked to shut down: the person may cancel. Windows lets
//!   only a process with a visible window hold the session's end so: a VM without one ends with
//!   it. The message is sent, not posted, so SDL's message hook does not get it, and the window's
//!   procedure is ours in front of SDL's.
//! - **Off every screen** ([`off_every_screen`]). Windows keeps a minimized window at -32000,-32000,
//!   and a program can put any window of the desktop there or elsewhere off the screens, and again
//!   each time it comes back: one that runs macOS apps over this library does so to each window of
//!   every process named `qemu-system-x86_64.exe`, its own VM's or not, every 400 ms, and makes it a
//!   tool window that takes no activation and passes clicks on (read from its published source,
//!   2027-01-02). The VM runs on and its window is drawn, where nobody sees it. So the first time a
//!   window stands on no screen and isn't minimized, the host is told, with those styles and the
//!   window's owner (`crate::told`). Windows names nobody for a move. The window is not moved
//!   back: the two would take turns for as long as both ran.
//! - **The touchpad's gestures** go on the guest's trackpad, where Windows tells the window its
//!   fingers ([`touchpad`]).

pub(super) mod drag;
pub(crate) mod drop;
mod touchpad;

/// Registers the window's own OLE drop target for live host drag-in, where the host-drag URL is configured.
pub(crate) fn drop_target_install(sdl: *mut SDL_Window, window_id: u64) {
    // SAFETY: SDL's window, on its UI thread.
    unsafe { drop::install(sdl, window_id) };
}

/// Revokes the window's own OLE drop target before SDL destroys the window.
pub(crate) fn drop_target_remove(sdl: *mut SDL_Window) {
    // SAFETY: SDL's window, on its UI thread, still alive.
    unsafe { drop::remove(sdl) };
}

use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::ptr::{NonNull, null, null_mut};
use std::sync::OnceLock;

use sdl3_sys::everything::{
    MSG, SDL_DisplayID, SDL_EVENT_KEY_DOWN, SDL_EVENT_KEY_UP, SDL_Event, SDL_GetDisplayProperties,
    SDL_GetModState, SDL_GetPointerProperty, SDL_GetWindowFlags, SDL_GetWindowID,
    SDL_GetWindowProperties, SDL_PROP_DISPLAY_WINDOWS_HMONITOR_POINTER,
    SDL_PROP_WINDOW_WIN32_HWND_POINTER, SDL_PushEvent, SDL_SCANCODE_MUTE, SDL_SCANCODE_VOLUMEDOWN,
    SDL_SCANCODE_VOLUMEUP, SDL_Scancode, SDL_SetWindowsMessageHook, SDL_WINDOW_FULLSCREEN,
    SDL_Window, SDL_WindowID,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VIRTUAL_KEY, VK_VOLUME_DOWN, VK_VOLUME_MUTE, VK_VOLUME_UP,
};
use windows_sys::Win32::Foundation::{
    FALSE, HWND, LPARAM, LRESULT, RECT, RPC_E_CHANGED_MODE, S_FALSE, S_OK, TRUE, WPARAM,
};
use windows_sys::Win32::Graphics::Gdi::{
    DEVMODEW, DM_DISPLAYFREQUENCY, DM_PELSHEIGHT, DM_PELSWIDTH, ENUM_CURRENT_SETTINGS,
    EnumDisplaySettingsW, GetMonitorInfoW, MONITOR_DEFAULTTONULL, MONITORINFOEXW,
    MonitorFromWindow,
};
use windows_sys::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx,
    CoUninitialize,
};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
use windows_sys::Win32::System::Shutdown::ShutdownBlockReasonCreate;
use windows_sys::Win32::System::Threading::GetCurrentThreadId;
use windows_sys::Win32::UI::Input::Ime::{ImmAssociateContextEx, ImmGetContext, ImmReleaseContext};
use windows_sys::Win32::UI::Input::{
    GetCurrentInputMessageSource, IMO_INJECTED, IMO_UNAVAILABLE, INPUT_MESSAGE_ORIGIN_ID,
    INPUT_MESSAGE_SOURCE,
};
use windows_sys::Win32::UI::Shell::TaskbarList;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, CallWindowProcW, GW_OWNER, GWL_EXSTYLE, GWLP_WNDPROC, GetForegroundWindow,
    GetSystemMetrics, GetWindow, GetWindowInfo, GetWindowLongPtrW, GetWindowRect, HC_ACTION,
    HCBT_ACTIVATE, HCBT_DESTROYWND, HHOOK, IDCANCEL, IDOK, IsIconic, IsWindowVisible,
    KBDLLHOOKSTRUCT, MB_DEFBUTTON2, MB_ICONWARNING, MB_OK, MB_OKCANCEL, MB_SETFOREGROUND,
    MSG as WinMsg, MessageBoxW, PostMessageW, SM_CMONITORS, SetDlgItemTextW, SetWindowLongPtrW,
    SetWindowsHookExW, UnhookWindowsHookEx, WH_CBT, WH_KEYBOARD_LL, WINDOWINFO, WM_COMMAND,
    WM_ENTERMENULOOP, WM_ENTERSIZEMOVE, WM_KEYDOWN, WM_KEYUP, WM_QUERYENDSESSION, WM_SIZING,
    WM_SYSKEYDOWN, WM_SYSKEYUP, WNDPROC, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TRANSPARENT,
};
use windows_sys::core::{BOOL, GUID, HRESULT};

use super::sdl_thread::dialog::{self, Ender};
use crate::close::{self, Answer, Topic};
use crate::geometry::Shape;
use crate::grab::{HostOs, ProgramKey};
use crate::screens::screen_rates;
use crate::sdl::units::{self, Edge, Units};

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

/// How Windows has the window `hwnd`, where it shows, isn't minimized and stands on no screen (the
/// module doc, "Off every screen"): its place and size, the styles that hide it from a person, and
/// whether a window owns it. `None` for any other window, and where Windows has no screen at all.
///
/// # Safety
///
/// None of its own: Windows refuses a handle that is no window's.
pub(super) unsafe fn off_every_screen(hwnd: *mut c_void) -> Option<String> {
    let mut at = RECT::default();
    // SAFETY: each asks of a window by its handle, which Windows checks, or of the system.
    let (away, style, owner) = unsafe {
        let away = IsWindowVisible(hwnd) != FALSE
            && IsIconic(hwnd) == FALSE
            && MonitorFromWindow(hwnd, MONITOR_DEFAULTTONULL).is_null()
            && GetSystemMetrics(SM_CMONITORS) > 0
            && GetWindowRect(hwnd, &mut at) != FALSE;
        let style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE) as u32;
        (away, style, GetWindow(hwnd, GW_OWNER))
    };
    let styles = [
        (WS_EX_TOOLWINDOW, "a tool window"),
        (WS_EX_NOACTIVATE, "takes no activation"),
        (WS_EX_TRANSPARENT, "passes clicks on"),
    ]
    .into_iter()
    .filter(|(bit, _)| style & bit != 0)
    .map(|(_, says)| format!(", {says}"))
    .collect::<String>();
    let owner = if owner.is_null() { "no" } else { "an" };
    away.then(|| {
        format!(
            "at {},{}, {}x{}, not minimized{styles}, with {owner} owner",
            at.left,
            at.top,
            at.right - at.left,
            at.bottom - at.top
        )
    })
}

/// The handle of SDL's window `window`, or null where SDL names none.
///
/// # Safety
///
/// `window` is a window SDL has open, for the call: on the UI thread, which made it, or on its
/// render thread while it holds the window's target (`super::sdl_thread::render`).
pub(super) unsafe fn handle_of(window: *mut SDL_Window) -> *mut c_void {
    // SAFETY: SDL's window, open for the call (the caller's promise); the handle lives while SDL's
    // window does, and SDL locks a window's properties for each read.
    unsafe {
        SDL_GetPointerProperty(
            SDL_GetWindowProperties(window),
            SDL_PROP_WINDOW_WIN32_HWND_POINTER,
            null_mut(),
        )
    }
}

/// The name Windows uses for SDL's monitor on the UI thread.
fn display_name(id: SDL_DisplayID) -> Option<[u16; 32]> {
    // SAFETY: SDL's video runs on this thread, the UI thread; the property is the monitor's
    // handle, or null.
    let monitor = unsafe {
        SDL_GetPointerProperty(
            SDL_GetDisplayProperties(id),
            SDL_PROP_DISPLAY_WINDOWS_HMONITOR_POINTER,
            null_mut(),
        )
    };
    let mut info = MONITORINFOEXW::default();
    info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
    // SAFETY: `info` says its size, that of the structure with the device's name; a handle that is
    // no monitor's is refused.
    let named = unsafe { GetMonitorInfoW(monitor, (&raw mut info).cast()) } != FALSE;
    named.then_some(info.szDevice)
}

/// Reads one mode by number, or the active settings for this particular monitor.
fn display_mode(name: &[u16; 32], index: u32) -> Option<DEVMODEW> {
    let mut mode = DEVMODEW {
        dmSize: size_of::<DEVMODEW>() as u16,
        ..Default::default()
    };
    // SAFETY: the name from GetMonitorInfoW is NUL-terminated. The writable
    // mode gives its size and neither pointer is retained.
    let listed = unsafe { EnumDisplaySettingsW(name.as_ptr(), index, &mut mode) };
    (listed != FALSE).then_some(mode)
}

/// SDL 3.4.22's WIN_GetRefreshRate uses DXGI's closest match. That match can
/// have different pixels, even for the current mode. Check only when taking a
/// screen snapshot, on the UI thread, without listing the monitor's modes.
pub(super) fn current_rate(id: SDL_DisplayID, pixels: (u32, u32), sdl: f64) -> f64 {
    display_name(id)
        .and_then(|name| display_mode(&name, ENUM_CURRENT_SETTINGS))
        .map_or(sdl, |mode| active_rate(&mode, pixels, sdl))
}

/// A size mismatch can be a mode change in progress. Leave it to the next
/// snapshot. Preserve the more precise rate when it fits the whole rate.
fn active_rate(mode: &DEVMODEW, pixels: (u32, u32), sdl: f64) -> f64 {
    let required = DM_PELSWIDTH | DM_PELSHEIGHT | DM_DISPLAYFREQUENCY;
    if mode.dmFields & required != required || (mode.dmPelsWidth, mode.dmPelsHeight) != pixels {
        return sdl;
    }
    let hz = rate_of(mode.dmDisplayFrequency, sdl);
    if crate::screens::is_rate(hz) { hz } else { sdl }
}

/// The refresh rates in Hz, highest first, of the modes Windows lists of SDL's display `id` at
/// `pixels` (the module doc), whose own rate is `own_hz`, that rate among them.
pub(super) fn listed_rates(id: SDL_DisplayID, pixels: (u32, u32), own_hz: f64) -> Vec<f64> {
    let name = display_name(id);
    let modes = (0..).map_while(|index| {
        let mode = display_mode(name.as_ref()?, index)?;
        let size = (mode.dmPelsWidth, mode.dmPelsHeight);
        Some((size, rate_of(mode.dmDisplayFrequency, own_hz)))
    });
    screen_rates(pixels, [(pixels, own_hz)].into_iter().chain(modes))
}

/// The rate in Hz of a mode Windows lists at `whole` Hz, of a screen that runs at `own_hz`: the
/// screen's own where Windows' whole one is that with its fraction cut or rounded away, the NTSC
/// rate for 119, 59 and 29, as SDL takes them (SDL 3.4.22's `WIN_GetRefreshRate`), else `whole`.
/// 0 and 1, Windows' words for the hardware's default rate, are none.
fn rate_of(whole: u32, own_hz: f64) -> f64 {
    let hz = f64::from(whole);
    match whole {
        0 | 1 => 0.0,
        _ if (hz - own_hz).abs() < 1.0 => own_hz,
        119 | 59 | 29 => (hz + 1.0) * 1000.0 / 1001.0,
        _ => hz,
    }
}

/// Turns the host's input method off in SDL's window `window`, titled `title` (the module doc,
/// "The host's input method is off"): the window is given no input context, so no input method
/// composes the keys typed in it. Where SDL names no window handle, or the window still has a
/// context after it (`has_input_context`), it is logged.
///
/// # Safety
///
/// On the UI thread, which made `window`, a window SDL has open.
pub(super) unsafe fn input_method_off(window: *mut SDL_Window, title: &str) {
    // SAFETY: the caller's promise.
    let hwnd = unsafe { handle_of(window) };
    let refused = if hwnd.is_null() {
        Some("SDL names no window handle")
    } else {
        // SAFETY: the window's handle, on the thread that made it; no input context, for that
        // window alone (no flags). What it answers is not read: the window's context after it
        // is, which is what the call is for.
        unsafe { ImmAssociateContextEx(hwnd, null_mut(), 0) };
        // SAFETY: as above.
        unsafe { has_input_context(hwnd) }.then_some("the window kept its input context")
    };
    if let Some(why) = refused {
        log::warn!(
            kind:% = why;
            "window {title:?}: the host's input method stays on ({why}), so it can compose the \
             keys typed in it"
        );
    }
}

/// What Windows shows beside the VM where its end of the session waits for the window.
const HOLDS: &str = "macOS is running in this VM. Cancel, and shut macOS down first.";

/// What it shows while the VM is being saved ([`Topic::Saving`]).
const HOLDS_SAVING: &str = "This VM is being saved, and turns off by itself.";

thread_local! {
    /// The procedure SDL gave its windows, all of one class, which [`session_proc`] stands before.
    static SDL_PROC: Cell<WNDPROC> = const { Cell::new(None) };
}

/// Has the window whose handle is `hwnd` hold the end of the person's session (the module doc, "A
/// restart, shutdown or sign-out of Windows").
///
/// # Safety
///
/// On the thread that made `hwnd`, a live window or null, not held yet.
pub(super) unsafe fn hold_session(hwnd: *mut c_void) {
    // SAFETY: the caller's promise; the procedure lives as long as the process. A null window is
    // refused, with 0.
    let before =
        unsafe { SetWindowLongPtrW(hwnd, GWLP_WNDPROC, session_proc as *const () as isize) };
    if before == 0 {
        log::warn!("a window can't hold a restart of Windows, which then turns the VM off at once");
        return;
    }
    // SAFETY: the window's own procedure, as Windows gave it: a function, not 0.
    SDL_PROC.set(unsafe { std::mem::transmute::<isize, WNDPROC>(before) });
}

/// Has the window whose handle is `hwnd` given the touchpad's gestures ([`touchpad`]), which
/// [`session_proc`] takes.
///
/// # Safety
///
/// On the thread that made `hwnd`, a live window or null, whose session's end is held
/// ([`hold_session`]).
pub(super) unsafe fn take_gestures(hwnd: *mut c_void) {
    // SAFETY: the caller's promise.
    unsafe { touchpad::register(hwnd) };
}

/// Has Windows give the window whose handle is `hwnd` the touchpad gestures of three fingers and
/// four its shell acts on (`takes`), or the shell again (`touchpad`'s module doc): whether that
/// changed.
pub(super) fn take_shell_gestures(hwnd: *mut c_void, takes: bool) -> bool {
    touchpad::take_shell_gestures(hwnd, takes)
}

/// Whether the host has a touchpad whose gestures a window is given ([`touchpad`]).
pub(super) fn touchpad_is_there() -> bool {
    touchpad::is_there()
}

/// The window's procedure: no to the end of the session, with the reason; the touchpad's gestures
/// for the guest ([`touchpad::handles`]); and SDL's for all else.
unsafe extern "system" fn session_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if touchpad::handles(hwnd, message, wparam) {
        return 0;
    }
    if message != WM_QUERYENDSESSION {
        // SAFETY: the window's procedure before this one, with the message as it came.
        return unsafe { CallWindowProcW(SDL_PROC.get(), hwnd, message, wparam, lparam) };
    }
    let reason = if close::topic() == Topic::Saving {
        HOLDS_SAVING
    } else {
        HOLDS
    };
    // SAFETY: a window of this thread's, and a NUL-terminated string, copied.
    let shown = unsafe { ShutdownBlockReasonCreate(hwnd, wide(reason).as_ptr()) } != 0;
    log::info!(
        shown;
        "Windows asks to end the session: the VM runs, so the window says no"
    );
    FALSE as LRESULT
}

/// Whether the window whose handle is `hwnd` has an input context, which an input method composes
/// the keys typed in the window with (`ImmGetContext`); a context taken is given back.
///
/// # Safety
///
/// On the thread that made `hwnd`, a live window.
unsafe fn has_input_context(hwnd: HWND) -> bool {
    // SAFETY: the caller's promise.
    let context = unsafe { ImmGetContext(hwnd) };
    if context.is_null() {
        return false;
    }
    // SAFETY: the context just taken, of that window, given back once.
    unsafe { ImmReleaseContext(hwnd, context) };
    true
}

/// Sets SDL's hook of the UI thread's window messages (the module doc, "Modal loops"), as SDL's
/// video starts on it.
pub(super) fn hook_messages() {
    // SAFETY: SDL's video runs on this thread; the hook is a function, with no data of its own.
    unsafe { SDL_SetWindowsMessageHook(Some(message_hook), null_mut()) };
}

/// The volume keys' virtual key codes, and the scancodes SDL gives them.
const VOLUME_KEYS: [(VIRTUAL_KEY, SDL_Scancode); 3] = [
    (VK_VOLUME_MUTE, SDL_SCANCODE_MUTE),
    (VK_VOLUME_DOWN, SDL_SCANCODE_VOLUMEDOWN),
    (VK_VOLUME_UP, SDL_SCANCODE_VOLUMEUP),
];

/// Which of [`VOLUME_KEYS`] has the virtual key code `vk`.
fn volume_key(vk: usize) -> Option<usize> {
    VOLUME_KEYS
        .iter()
        .position(|(key, _)| usize::from(key.0) == vk)
}

/// What the hook does with each of [`VOLUME_KEYS`] (the module doc, "The volume keys").
#[derive(Default)]
struct VolumeKeys {
    /// Held since before the hook came: Windows' until it comes up.
    before: [bool; 3],
    /// Gone down for the guest, by the hook or by its message, and not up yet.
    taken: [bool; 3],
    /// When the last down the hook saw was, taken or not, in the time of the window's messages.
    seen: [Option<u32>; 3],
}

impl VolumeKeys {
    /// The keys as the hook comes, those held now among them.
    fn now() -> Self {
        // SAFETY: a key's state, asked by its code; the sign says it is down.
        let held = |(key, _): (VIRTUAL_KEY, _)| unsafe { GetAsyncKeyState(key.0.into()) } < 0;
        Self {
            before: VOLUME_KEYS.map(held),
            ..Self::default()
        }
    }

    /// The key whose virtual key code is `vk` goes `down` or up at `time`: its scancode and whether
    /// it is a repeat where the hook takes it, or `None` where it passes it on. A down is taken, but
    /// for the repeats of a key held since before the hook came; an up is where its down was.
    fn key(&mut self, vk: u32, down: bool, time: u32) -> Option<(SDL_Scancode, bool)> {
        let at = volume_key(vk as usize)?;
        if down {
            self.seen[at] = Some(time);
        }
        if self.before[at] {
            self.before[at] = down;
            return None;
        }
        let taken = std::mem::replace(&mut self.taken[at], down);
        (down || taken).then_some((VOLUME_KEYS[at].1, down && taken))
    }

    /// The message of the key whose virtual key code is `vk`, which went `down` or up at `time`,
    /// came to the window: Windows passed the key on, as the hook did or as it gave up on the hook.
    fn message(&mut self, vk: usize, down: bool, time: u32) -> Message {
        let Some(at) = volume_key(vk) else {
            return Message::Sdls;
        };
        // How long before the last down the hook saw: the hook runs before a message waiting is
        // there to take, so it may have seen later keys. The times wrap.
        let before = self.seen[at]
            .map(|last| last.wrapping_sub(time))
            .filter(|&by| by <= u32::MAX / 2);
        if down {
            if before.is_some() || self.before[at] || std::mem::replace(&mut self.taken[at], true) {
                return Message::Dropped;
            }
            return Message::Missed(VOLUME_KEYS[at].1);
        }
        // An up from before that down is an earlier press's, and that down's own is yet to come. One
        // that the hook saw too counts: its down may have been a message, read after it.
        if before.is_some_and(|by| by > 0) {
            return Message::Sdls;
        }
        self.before[at] = false;
        if std::mem::take(&mut self.taken[at]) {
            Message::Missed(VOLUME_KEYS[at].1)
        } else {
            Message::Sdls
        }
    }
}

/// What becomes of a key's message while the volume keys' hook is there ([`VolumeKeys::message`]).
enum Message {
    /// SDL handles it: another key's, or an up the guest has no down of from the hook's keys.
    Sdls,
    /// Nobody does: the down of a key the hook has seen, or that the guest has down.
    Dropped,
    /// The hook missed the key: its event is sent in the hook's place, and SDL handles nothing.
    Missed(SDL_Scancode),
}

/// The UI thread's low-level keyboard hook for the volume keys, while a window holds the keyboard
/// grab.
struct VolumeHook {
    /// Windows' hook handle.
    hook: HHOOK,
    /// The foreground window the hook watches for.
    hwnd: HWND,
    /// SDL's window ID for events pushed to its queue.
    window: SDL_WindowID,
    /// What it does with each key.
    keys: VolumeKeys,
}

thread_local! {
    /// The UI thread's volume-key hook while a window holds the keyboard grab
    /// ([`take_volume_keys`]).
    static VOLUME_HOOK: RefCell<Option<VolumeHook>> = const { RefCell::new(None) };
}

/// Installs the UI thread's low-level keyboard hook for the volume keys while `window` holds the
/// keyboard grab (`takes`), or unhooks it where the hook is for `window` (the module doc, "The
/// volume keys").
pub(super) fn take_volume_keys(window: *mut SDL_Window, takes: bool) {
    // SAFETY: `window` is SDL's window, open on this thread, the UI thread.
    let (hwnd, id) = unsafe { (handle_of(window), SDL_GetWindowID(window)) };
    if takes {
        if hwnd.is_null() || id.0 == 0 {
            return;
        }
        let installed = VOLUME_HOOK.with(|slot| {
            let mut slot = slot.borrow_mut();
            let Some(current) = slot.as_mut() else {
                return false;
            };
            if current.window.0 != id.0 || current.hwnd != hwnd {
                current.hwnd = hwnd;
                current.window = id;
                current.keys = VolumeKeys::now();
            }
            true
        });
        if installed {
            return;
        }
        // SAFETY: `GetModuleHandleW(null())` is this executable's handle; `WH_KEYBOARD_LL` runs
        // `volume_hook` on this thread's message loop (thread ID 0, as Windows requires).
        let hook = unsafe {
            SetWindowsHookExW(
                WH_KEYBOARD_LL,
                Some(volume_hook),
                GetModuleHandleW(null()),
                0,
            )
        };
        if hook.is_null() {
            log::warn!(
                "the volume keys can't be hooked, so Windows changes its own volume alongside \
                 the guest's"
            );
            return;
        }
        VOLUME_HOOK.with(|slot| {
            *slot.borrow_mut() = Some(VolumeHook {
                hook,
                hwnd,
                window: id,
                keys: VolumeKeys::now(),
            });
        });
    } else {
        let hook = VOLUME_HOOK.with(|slot| {
            let mut slot = slot.borrow_mut();
            slot.take_if(|current| current.window.0 == id.0)
                .map(|current| current.hook)
        });
        if let Some(hook) = hook {
            // SAFETY: the hook installed above, on this thread.
            unsafe { UnhookWindowsHookEx(hook) };
        }
    }
}

/// The UI thread's low-level keyboard hook for the volume keys (the module doc, "The volume
/// keys"): takes mute, volume down and volume up while the watched window is still the foreground
/// window, pushes their SDL key events onto SDL's queue (the hook can run while this thread has
/// the windows borrowed) and returns 1 for a down. Everything else, an up and any event SDL refuses
/// among them, goes to `CallNextHookEx`.
unsafe extern "system" fn volume_hook(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    // SAFETY: for `HC_ACTION`, Windows passes a pointer to a `KBDLLHOOKSTRUCT` in `lparam`.
    if u32::try_from(code) == Ok(HC_ACTION)
        && let Some(info) = unsafe { (lparam as *const KBDLLHOOKSTRUCT).as_ref() }
    {
        // SAFETY: reads the current foreground window handle.
        let foreground = unsafe { GetForegroundWindow() };
        let down = matches!(u32::try_from(wparam), Ok(WM_KEYDOWN | WM_SYSKEYDOWN));
        let taken = VOLUME_HOOK.with(|slot| {
            let mut slot = slot.try_borrow_mut().ok()?;
            let current = slot.as_mut()?;
            if current.hwnd != foreground {
                return None;
            }
            let (scancode, repeat) = current.keys.key(info.vkCode, down, info.time)?;
            Some((current.window, scancode, repeat))
        });
        if let Some((window, scancode, repeat)) = taken
            && push_volume_key(window, scancode, down, repeat)
            && down
        {
            return 1;
        }
    }
    // SAFETY: the hook's own arguments, handed on.
    unsafe { CallNextHookEx(null_mut(), code, wparam, lparam) }
}

/// Puts a volume key's event for `window` on SDL's queue: whether SDL took it. On the UI thread.
fn push_volume_key(window: SDL_WindowID, scancode: SDL_Scancode, down: bool, repeat: bool) -> bool {
    // SAFETY: an all-zero `SDL_Event` is valid to fill; SDL's video runs on this thread, and
    // `SDL_PushEvent` copies the event into SDL's queue.
    unsafe {
        let mut event: SDL_Event = std::mem::zeroed();
        event.key.r#type = if down {
            SDL_EVENT_KEY_DOWN
        } else {
            SDL_EVENT_KEY_UP
        };
        event.key.windowID = window;
        event.key.scancode = scancode;
        event.key.down = down;
        event.key.repeat = repeat;
        event.key.r#mod = SDL_GetModState();
        SDL_PushEvent(&mut event)
    }
}

/// SDL's message hook (the module doc, "Modal loops", "A shape kept" and "Keys a program makes"),
/// on the UI thread: each message SDL takes from the thread's queue, and each a window gets as a
/// modal loop starts and while it runs. A loop's start has the window's input lift what it holds,
/// a drag of a window that keeps a shape is made whole steps of it ([`shape_drag`]), and a key a
/// program made is told; SDL handles every message as it would without the hook, but for a volume
/// key's while the volume keys' hook is there ([`late_volume_key`]).
unsafe extern "C" fn message_hook(_userdata: *mut c_void, msg: *mut MSG) -> bool {
    // SAFETY: SDL hands a Win32 MSG, which sdl3-sys leaves opaque without a windows-sys feature
    // of its own (it has none for this windows-sys): windows-sys's is the same C struct.
    let Some(msg) = (unsafe { msg.cast::<WinMsg>().as_ref() }) else {
        return true;
    };
    if starts_modal_loop(msg.message) {
        super::sdl_thread::sdl::modal_loop_started(msg.hwnd);
    }
    if msg.message == WM_SIZING {
        // SAFETY: a `WM_SIZING` of Windows' sizing loop, whose `lParam` is its rectangle.
        unsafe { shape_drag(msg) };
    }
    if (msg.message == WM_KEYDOWN || msg.message == WM_SYSKEYDOWN)
        && let Some(key) = message_origin().and_then(program_key)
    {
        super::sdl_thread::sdl::program_key(msg.hwnd, key);
    }
    !late_volume_key(msg)
}

/// Whether `msg` is a volume key's that SDL is not to handle, as the volume keys' hook is there for
/// its window: the down of a key the hook has seen, one Windows left to itself as it was held
/// before the hook came among them, or a key the hook missed, which is sent here in its place. SDL
/// never hears of a key the hook takes, so it would keep its up from the guest, or keep a down as
/// held whose up the hook takes. A hook's time of a key is its message's (Microsoft's documentation
/// of `KBDLLHOOKSTRUCT`).
fn late_volume_key(msg: &WinMsg) -> bool {
    let down = match msg.message {
        WM_KEYDOWN | WM_SYSKEYDOWN => true,
        WM_KEYUP | WM_SYSKEYUP => false,
        _ => return false,
    };
    let told = VOLUME_HOOK.with_borrow_mut(|hook| {
        let hook = hook.as_mut().filter(|hook| hook.hwnd == msg.hwnd)?;
        Some((hook.window, hook.keys.message(msg.wParam, down, msg.time)))
    });
    match told {
        None | Some((_, Message::Sdls)) => false,
        Some((_, Message::Dropped)) => true,
        Some((window, Message::Missed(scancode))) => push_volume_key(window, scancode, down, false),
    }
}

/// Where Windows says the message this thread handles came from; `None` where the call fails.
fn message_origin() -> Option<INPUT_MESSAGE_ORIGIN_ID> {
    let mut source = INPUT_MESSAGE_SOURCE::default();
    // SAFETY: a structure to fill.
    let told = unsafe { GetCurrentInputMessageSource(&mut source) } != FALSE;
    told.then_some(source.originId)
}

/// How a program made the key whose message is of `origin` (the module doc, "Keys a program
/// makes"); `None` for a keyboard's key, or one of Windows' own.
fn program_key(origin: INPUT_MESSAGE_ORIGIN_ID) -> Option<ProgramKey> {
    match origin {
        IMO_INJECTED => Some(ProgramKey::Made),
        IMO_UNAVAILABLE => Some(ProgramKey::Posted),
        _ => None,
    }
}

thread_local! {
    /// The UI thread's windows that keep a shape, by handle, with SDL's sizes on their screen
    /// ([`keep_shape`]).
    static SHAPED: RefCell<Vec<(usize, Shape, Units)>> = const { RefCell::new(Vec::new()) };
}

/// Has the window whose handle is `hwnd`, of this thread, keep `shape` through the person's drag
/// (the module doc, "A shape kept"), in SDL's sizes `units` on its screen.
pub(super) fn keep_shape(hwnd: *mut c_void, shape: Shape, units: Units) {
    SHAPED.with(|shaped| {
        let mut shaped = shaped.borrow_mut();
        shaped.retain(|&(at, ..)| at != hwnd as usize);
        shaped.push((hwnd as usize, shape, units));
    });
}

/// The window whose handle is `hwnd` is in SDL's sizes `units` now, where it keeps a shape: its
/// screen changed.
pub(super) fn shape_units(hwnd: *mut c_void, units: Units) {
    SHAPED.with(|shaped| {
        if let Some(kept) = shaped
            .borrow_mut()
            .iter_mut()
            .find(|(at, ..)| *at == hwnd as usize)
        {
            kept.2 = units;
        }
    });
}

/// The window whose handle is `hwnd` keeps no shape: it goes.
pub(super) fn forget_shape(hwnd: *mut c_void) {
    SHAPED.with(|shaped| shaped.borrow_mut().retain(|&(at, ..)| at != hwnd as usize));
}

/// The shape the window whose handle is `hwnd` keeps, with SDL's sizes on its screen.
fn shape_of(hwnd: HWND) -> Option<(Shape, Units)> {
    SHAPED.with(|shaped| {
        shaped
            .borrow()
            .iter()
            .find(|&&(at, ..)| at == hwnd as usize)
            .map(|&(_, shape, units)| (shape, units))
    })
}

/// A drag of an edge of a window (`WM_SIZING`, whose `wParam` names the edge and whose `lParam`
/// points at the frame's rectangle, in screen pixels): where the window keeps a shape, the
/// rectangle becomes the frame of the most whole steps inside it, led by the edge
/// (`units::shaped_drag`, the module doc's "A shape kept"). Nothing where the window keeps none,
/// or Windows names no edge or tells no borders.
///
/// # Safety
///
/// `msg` is a `WM_SIZING` of Windows' sizing loop, on the UI thread, whose `lParam` is null or
/// points at its rectangle.
unsafe fn shape_drag(msg: &WinMsg) {
    let Some((shape, units)) = shape_of(msg.hwnd) else {
        return;
    };
    let (Some(edge), Some(chrome)) = (Edge::of_wmsz(msg.wParam), chrome_of(msg.hwnd)) else {
        return;
    };
    // SAFETY: the rectangle the message points at (the caller's promise), Windows' to take back.
    let Some(rect) = (unsafe { (msg.lParam as *mut RECT).as_mut() }) else {
        return;
    };
    let dragged = [rect.left, rect.top, rect.right, rect.bottom];
    let [left, top, right, bottom] = units::shaped_drag(edge, dragged, chrome, shape, units);
    *rect = RECT {
        left,
        top,
        right,
        bottom,
    };
}

/// The borders of the window whose handle is `hwnd` past its content, each side (left, top,
/// right, bottom), in screen pixels: its frame's rectangle, the one a drag sizes, less its client
/// area's (`GetWindowInfo`). `None` where Windows tells neither.
fn chrome_of(hwnd: HWND) -> Option<[i32; 4]> {
    // SAFETY: WINDOWINFO is plain data, for which all zeroes is a valid value.
    let mut info: WINDOWINFO = unsafe { std::mem::zeroed() };
    info.cbSize = size_of::<WINDOWINFO>() as u32;
    // SAFETY: a window handle, and a WINDOWINFO of its size to fill.
    let told = unsafe { GetWindowInfo(hwnd, &raw mut info) } != FALSE;
    let (frame, client) = (info.rcWindow, info.rcClient);
    told.then_some([
        client.left - frame.left,
        client.top - frame.top,
        frame.right - client.right,
        frame.bottom - client.bottom,
    ])
}

/// Whether window message `message` starts a modal loop of Windows' over the window: moving or
/// sizing it (`WM_ENTERSIZEMOVE`), or its system menu (`WM_ENTERMENULOOP`).
fn starts_modal_loop(message: u32) -> bool {
    message == WM_ENTERSIZEMOVE || message == WM_ENTERMENULOOP
}

/// The message box the question thread shows, while it shows one: the window whose close asks,
/// what it asks, and the box's window once it activates.
#[derive(Clone, Copy)]
struct Asking {
    window: u64,
    topic: Topic,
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
/// (`dialog::shown`) and goes (`dialog::gone`). While the VM is being saved it says so, with OK
/// alone (`close::Topic`).
pub(super) fn ask_in_a_message_box(owner: usize, window: u64) -> Option<Answer> {
    let topic = close::topic();
    // SAFETY: a hook of this thread's own, a function with no data of its own.
    let hook = unsafe { SetWindowsHookExW(WH_CBT, Some(cbt), null_mut(), GetCurrentThreadId()) };
    if hook.is_null() {
        return None;
    }
    ASKING.with(|a| {
        a.set(Some(Asking {
            window,
            topic,
            shown: None,
        }))
    });
    let text = wide(topic.detail());
    let caption = wide(topic.title());
    let buttons = if topic.turns_off() {
        MB_OKCANCEL | MB_DEFBUTTON2
    } else {
        MB_OK
    };
    // SAFETY: NUL-terminated strings that outlive the call; the owner a window of this process's.
    let chosen = unsafe {
        MessageBoxW(
            owner as HWND,
            text.as_ptr(),
            caption.as_ptr(),
            buttons | MB_ICONWARNING | MB_SETFOREGROUND,
        )
    };
    ASKING.with(|a| a.set(None));
    // SAFETY: the hook set above, on this thread.
    unsafe { UnhookWindowsHookEx(hook) };
    message_box_answer(chosen, topic)
}

/// The answer of the message box, which returned `chosen`: Turn Off by its OK alone, and only where
/// `topic` asks for it; Cancel, by its button, Return, Escape or its close, is Cancel; `None` where it did not show (0).
fn message_box_answer(chosen: i32, topic: Topic) -> Option<Answer> {
    match chosen {
        0 => None,
        IDOK if topic.turns_off() => Some(Answer::TurnOff),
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
    if asking.topic.turns_off() {
        let turn_off = wide(close::TURN_OFF);
        // SAFETY: the box's window, on this thread, which shows it; a NUL-terminated name it copies.
        unsafe { SetDlgItemTextW(hwnd, IDOK, turn_off.as_ptr()) };
    }
    if matches!(asking.topic, Topic::DiskFull | Topic::Failed) {
        let keep = wide(asking.topic.keep());
        // SAFETY: as above.
        unsafe { SetDlgItemTextW(hwnd, IDCANCEL, keep.as_ptr()) };
    }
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
/// initialises it, `WIN_VideoInit`, read from SDL 3.4.22's code); the mark initialises it again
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
        kind:% = "no full-screen mark";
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

    /// The three volume keys are taken with their USB usages (mute, volume down, volume up),
    /// repeated downs are marked as repeats, and passed on are an up whose down was not taken, a key
    /// held since before the hook, a letter and the other media keys
    #[test]
    fn the_volume_keys_are_taken_and_the_other_media_keys_are_not() {
        use windows::Win32::UI::Input::KeyboardAndMouse::{
            VK_MEDIA_NEXT_TRACK, VK_MEDIA_PLAY_PAUSE,
        };

        let mut keys = VolumeKeys::default();
        let take = |keys: &mut VolumeKeys, vk: u32, down: bool| {
            keys.key(vk, down, 0)
                .map(|(scancode, repeat)| (scancode.0, repeat))
        };
        for (vk, want_scancode, usage) in [
            (VK_VOLUME_MUTE, SDL_SCANCODE_MUTE, 0x7F),
            (VK_VOLUME_DOWN, SDL_SCANCODE_VOLUMEDOWN, 0x81),
            (VK_VOLUME_UP, SDL_SCANCODE_VOLUMEUP, 0x80),
        ] {
            let vk = u32::from(vk.0);
            assert_eq!(want_scancode.0, usage);
            assert_eq!(take(&mut keys, vk, false), None, "up before down: {vk:#x}");
            assert_eq!(take(&mut keys, vk, true), Some((usage, false)));
            assert_eq!(take(&mut keys, vk, true), Some((usage, true)));
            assert_eq!(take(&mut keys, vk, false), Some((usage, false)));
            assert_eq!(take(&mut keys, vk, false), None, "second up: {vk:#x}");
        }
        // One held since before the hook is Windows' through its repeats and its up.
        let mut held = VolumeKeys {
            before: [true; 3],
            ..VolumeKeys::default()
        };
        let up = u32::from(VK_VOLUME_UP.0);
        assert_eq!(take(&mut held, up, true), None);
        assert_eq!(take(&mut held, up, false), None);
        assert_eq!(take(&mut held, up, true), Some((0x80, false)));
        for vk in [
            u32::from(b'A'),
            u32::from(VK_MEDIA_PLAY_PAUSE.0),
            u32::from(VK_MEDIA_NEXT_TRACK.0),
        ] {
            assert_eq!(take(&mut keys, vk, true), None, "down passed on: {vk:#x}");
            assert_eq!(take(&mut keys, vk, false), None, "up passed on: {vk:#x}");
        }
    }

    /// A message of a key for a window, as SDL's message hook has it: whether SDL is to handle it.
    fn sdl_handles(hwnd: HWND, message: u32, vk: VIRTUAL_KEY, time: u32) -> bool {
        // SAFETY: MSG is plain data, for which all zeroes is a valid value.
        let mut msg: WinMsg = unsafe { std::mem::zeroed() };
        (msg.hwnd, msg.message, msg.wParam, msg.time) = (hwnd, message, vk.0.into(), time);
        // SAFETY: a valid MSG, on a thread with no window open.
        unsafe { message_hook(null_mut(), (&raw mut msg).cast()) }
    }

    /// The volume keys' hook as it is there for the window `hwnd`, with `keys`, but Windows' own.
    fn hooked(hwnd: HWND, keys: VolumeKeys) {
        VOLUME_HOOK.set(Some(VolumeHook {
            hook: null_mut(),
            hwnd,
            window: SDL_WindowID(1),
            keys,
        }));
    }

    /// The message of a volume key's down that the hook has seen is nobody's to handle. SDL handles
    /// an up the hook passed on, another key's down and another window's. Times wrap
    #[test]
    fn a_volume_key_passed_on_late_goes_down_once_in_the_guest() {
        let hwnd = 8 as HWND;
        let handled = sdl_handles;
        assert!(handled(hwnd, WM_KEYDOWN, VK_VOLUME_UP, 5), "no hook");
        let mut keys = VolumeKeys::default();
        for (down, time) in [(true, u32::MAX - 10), (true, 5), (false, 6)] {
            keys.key(VK_VOLUME_UP.0.into(), down, time);
        }
        hooked(hwnd, keys);
        for time in [u32::MAX - 10, 5] {
            assert!(!handled(hwnd, WM_KEYDOWN, VK_VOLUME_UP, time), "{time}");
        }
        assert!(handled(hwnd, WM_KEYUP, VK_VOLUME_UP, 6));
        assert!(handled(hwnd, WM_KEYDOWN, VIRTUAL_KEY(u16::from(b'A')), 5));
        assert!(handled(16 as HWND, WM_KEYDOWN, VK_VOLUME_UP, 5));
        VOLUME_HOOK.set(None);
    }

    /// A key that Windows gave up on the hook for is sent from its message, whichever of its down
    /// and its up that was: the guest has one down and one up of each press, the next press is a
    /// press and no repeat, and SDL hears of none of it
    #[test]
    fn a_volume_key_the_hook_missed_goes_down_and_up_once_in_the_guest() {
        use sdl3_sys::everything::{SDL_GETEVENT, SDL_INIT_EVENTS, SDL_Init, SDL_PeepEvents};
        // SAFETY: SDL's event queue alone, which needs no window system.
        assert!(unsafe { SDL_Init(SDL_INIT_EVENTS) });
        let sent = || {
            let mut sent = Vec::new();
            // SAFETY: an all-zero event to fill, one at a time; the range's events are keys'.
            unsafe {
                let mut event: SDL_Event = std::mem::zeroed();
                let (first, last) = (SDL_EVENT_KEY_DOWN.0, SDL_EVENT_KEY_UP.0);
                while SDL_PeepEvents(&mut event, 1, SDL_GETEVENT, first, last) == 1 {
                    assert_eq!(event.key.scancode.0, SDL_SCANCODE_VOLUMEUP.0);
                    sent.push((event.key.down, event.key.repeat));
                }
            }
            sent
        };
        // SAFETY: reads which window is in front, none among them; the hook asks for it too.
        let hwnd = unsafe { GetForegroundWindow() };
        // The hook as Windows calls it: whether it keeps the key from Windows.
        let hook = |down, time| {
            // SAFETY: KBDLLHOOKSTRUCT is plain data, for which all zeroes is a valid value.
            let mut info: KBDLLHOOKSTRUCT = unsafe { std::mem::zeroed() };
            (info.vkCode, info.time) = (VK_VOLUME_UP.0.into(), time);
            let message = if down { WM_KEYDOWN } else { WM_KEYUP };
            // SAFETY: a hook's arguments, of a key.
            let answer = unsafe {
                volume_hook(
                    HC_ACTION as i32,
                    message as WPARAM,
                    (&raw const info) as LPARAM,
                )
            };
            answer == 1
        };
        let down = |time| sdl_handles(hwnd, WM_KEYDOWN, VK_VOLUME_UP, time);
        let up = |time| sdl_handles(hwnd, WM_KEYUP, VK_VOLUME_UP, time);
        hooked(hwnd, VolumeKeys::default());

        // Windows hears of no down the hook takes, and of each up: it would count a key whose down
        // it had as held for good, and the next hook would leave it the key.
        assert!(hook(true, 1) && hook(true, 2) && !hook(false, 3));
        assert_eq!(sent(), [(true, false), (true, true), (false, false)]);
        // The up's message comes after the next press: that one stays down.
        assert!(hook(true, 4) && up(3));
        assert!(!hook(false, 5) && up(5));
        assert_eq!(sent(), [(true, false), (false, false)]);

        // The up missed.
        assert!(hook(true, 10) && !up(400));
        assert_eq!(sent(), [(true, false), (false, false)], "the hook's key");
        // Both missed, with a repeat between them.
        assert!(!down(1000) && !down(1030) && !up(1060));
        assert_eq!(sent(), [(true, false), (false, false)], "none the hook's");
        // The down missed: the hook has the repeats and the up.
        assert!(!down(2000) && hook(true, 2030) && !hook(false, 2060) && up(2060));
        assert_eq!(sent(), [(true, false), (true, true), (false, false)]);
        // The down missed, and a repeat the hook has before the message is read.
        assert!(hook(true, 3030) && !down(3000) && !hook(false, 3060) && up(3060));
        assert_eq!(sent(), [(true, false), (false, false)], "the hook's own");
        // Held since before the hook, it stays Windows', and the next press is the hook's, where
        // Windows gave up on the hook for its up too.
        hooked(
            hwnd,
            VolumeKeys {
                before: [true; 3],
                ..VolumeKeys::default()
            },
        );
        assert!(!hook(true, 4000) && !down(4000) && !down(4300) && up(4400));
        assert_eq!(sent(), []);
        assert!(hook(true, 5000));
        VOLUME_HOOK.set(None);
    }

    /// Two presses, the first with a repeat, in every order this thread can meet them in: each of the
    /// five the hook's or missed by it, each message read at once or after any of the later ones, and
    /// the first press begun before the hook came or not. Nothing stays down in the guest, and where
    /// each message is read before the next key, the guest has each press once
    #[test]
    fn no_order_of_a_volume_key_s_hook_and_messages_leaves_it_down() {
        use std::collections::VecDeque;
        const PRESSES: [bool; 5] = [true, true, false, true, false];
        let vk = VK_VOLUME_UP.0;
        // What the guest has of the key, as `crate::keys::KeyState` keeps it, and its downs.
        fn tell(guest: &mut (bool, u32), down: bool, repeat: bool) {
            if down && !guest.0 && !repeat {
                *guest = (true, guest.1 + 1);
            } else if !down {
                guest.0 = false;
            }
        }
        let read = |keys: &mut VolumeKeys, guest: &mut (bool, u32), (down, time)| {
            if let Message::Missed(_) = keys.message(vk.into(), down, time) {
                tell(guest, down, false);
            }
        };
        // Of each key: whether the hook missed it, and how many messages are left unread after it.
        for order in 0..2 * 2_u32.pow(5) * 4_u32.pow(5) {
            let held = order % 2 == 1;
            let missed = |n: usize| order >> (1 + n) & 1 == 1;
            let unread = |n: usize| (order >> (6 + 2 * n) & 3) as usize;
            let mut keys = VolumeKeys {
                before: [held; 3],
                ..VolumeKeys::default()
            };
            let (mut guest, mut messages) = ((false, 0), VecDeque::new());
            for (n, down) in PRESSES.into_iter().enumerate() {
                let time = 100 * n as u32;
                let taken = (!missed(n)).then(|| keys.key(vk.into(), down, time));
                if let Some(Some((_, repeat))) = taken {
                    tell(&mut guest, down, repeat);
                }
                // The hook keeps a down it takes, and nothing else.
                if !(down && matches!(taken, Some(Some(_)))) {
                    messages.push_back((down, time));
                }
                while messages.len() > unread(n) {
                    if let Some(message) = messages.pop_front() {
                        read(&mut keys, &mut guest, message);
                    }
                }
            }
            for message in messages {
                read(&mut keys, &mut guest, message);
            }
            assert!(
                !guest.0,
                "order {order:#x}: the key stays down in the guest"
            );
            assert_eq!(keys.taken, [false; 3], "order {order:#x}");
            if (0..5).all(|n| unread(n) == 0) {
                assert_eq!(guest.1, if held { 1 } else { 2 }, "order {order:#x}");
            }
        }
    }

    /// The message box's answer is Turn Off by its OK alone, Cancel by any other end, and none
    /// where it did not show
    #[test]
    fn a_message_box_s_answer_is_turn_off_only_by_its_ok() {
        assert_eq!(
            message_box_answer(IDOK, Topic::TurnOff),
            Some(Answer::TurnOff)
        );
        assert_eq!(
            message_box_answer(IDOK, Topic::Saving),
            Some(Answer::Cancel)
        );
        assert_eq!(
            message_box_answer(IDCANCEL, Topic::TurnOff),
            Some(Answer::Cancel)
        );
        assert_eq!(message_box_answer(0, Topic::TurnOff), None);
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

    /// Windows tells a key's message posted to a window of this thread's, never shown, from a
    /// keyboard's, as the hook reads it once the message is taken from the queue; a message made by
    /// `SendInput` is a program's too, and a keyboard's or Windows' own is not
    #[test]
    fn a_key_a_program_makes_is_told_from_a_keyboard_s() {
        use windows_sys::Win32::UI::Input::{IMO_HARDWARE, IMO_SYSTEM};
        use windows_sys::Win32::UI::WindowsAndMessaging::{DestroyWindow, PM_REMOVE, PeekMessageW};
        assert_eq!(program_key(IMO_INJECTED), Some(ProgramKey::Made));
        assert_eq!(program_key(IMO_HARDWARE), None);
        assert_eq!(program_key(IMO_SYSTEM), None);
        /// F15's virtual key, which nothing acts on.
        const F15: WPARAM = 0x7E;
        let hwnd = hidden_window();
        // SAFETY: the window made above, on this thread; MSG is plain data, for which all zeroes
        // is a valid value.
        unsafe {
            assert_ne!(PostMessageW(hwnd, WM_KEYDOWN, F15, 1), FALSE);
            let mut msg: WinMsg = std::mem::zeroed();
            let taken = PeekMessageW(&mut msg, hwnd, WM_KEYDOWN, WM_KEYDOWN, PM_REMOVE);
            assert_ne!(taken, FALSE, "the message posted");
            assert_eq!(
                message_origin().and_then(program_key),
                Some(ProgramKey::Posted)
            );
            DestroyWindow(hwnd);
        }
    }

    /// The hook lets SDL handle every message, a modal loop's start over a window that is none of
    /// the library's among them, and a drag of one with no rectangle
    #[test]
    fn the_hook_lets_sdl_handle_every_message() {
        use windows_sys::Win32::UI::WindowsAndMessaging::WM_KEYDOWN;
        for message in [WM_ENTERSIZEMOVE, WM_ENTERMENULOOP, WM_KEYDOWN, WM_SIZING] {
            // SAFETY: MSG is plain data, for which all zeroes is a valid value.
            let mut msg: WinMsg = unsafe { std::mem::zeroed() };
            msg.message = message;
            // SAFETY: a valid MSG, on a thread with no window open.
            assert!(unsafe { message_hook(null_mut(), (&raw mut msg).cast()) });
        }
    }

    /// Every window the library opens has the host's input method off, the second as the first
    /// (the module doc, "The host's input method is off"): two windows SDL makes as the library
    /// makes them (`sdl::create_window`) have no input context. A third, which SDL makes alone
    /// after them, has one where Windows turns input methods on (`SM_IMMENABLED`): SDL takes
    /// away its first window's context alone, and the check sees a context where there is one.
    /// The windows are never shown
    #[test]
    fn every_window_opens_with_the_host_input_method_off() {
        use sdl3_sys::everything::{
            SDL_CreateWindow, SDL_DestroyWindow, SDL_GetPrimaryDisplay, SDL_INIT_VIDEO, SDL_Init,
            SDL_Quit, SDL_WINDOW_HIDDEN,
        };
        use windows_sys::Win32::UI::WindowsAndMessaging::SM_IMMENABLED;

        use crate::sdl::{c_string, sdl_error};

        /// Whether SDL's window `window`, of this thread, has an input context.
        fn has_context(window: *mut SDL_Window) -> bool {
            // SAFETY: SDL's window, open, on this thread, which made it.
            let hwnd = unsafe { handle_of(window) };
            assert!(!hwnd.is_null(), "SDL names no window handle");
            // SAFETY: the window's handle, on the thread that made it.
            unsafe { has_input_context(hwnd) }
        }

        // SAFETY: SDL's video starts on this thread, which SDL takes for its main thread.
        assert!(
            unsafe { SDL_Init(SDL_INIT_VIDEO) },
            "SDL's video: {}",
            sdl_error()
        );
        let names = ["first", "second"];
        let made = names.map(|name| {
            // SAFETY: SDL's video runs on this thread.
            let window = unsafe {
                super::super::sdl_thread::sdl::create_window(
                    &c_string(name),
                    name,
                    SDL_GetPrimaryDisplay(),
                    (640, 360),
                    SDL_WINDOW_HIDDEN,
                )
            };
            assert!(!window.is_null(), "the {name} window: {}", sdl_error());
            window
        });
        // SAFETY: as above; the title is copied.
        let alone = unsafe { SDL_CreateWindow(c"alone".as_ptr(), 640, 360, SDL_WINDOW_HIDDEN) };
        assert!(
            !alone.is_null(),
            "the window SDL makes alone: {}",
            sdl_error()
        );
        for (window, name) in made.iter().zip(names) {
            assert!(
                !has_context(*window),
                "the {name} window has an input context"
            );
        }
        // SAFETY: a system metric, which any thread reads.
        if unsafe { GetSystemMetrics(SM_IMMENABLED) } != 0 {
            assert!(
                has_context(alone),
                "a window SDL makes after its first has no input context: the check sees none"
            );
        } else {
            eprintln!("Windows has input methods off (SM_IMMENABLED 0): no window has a context");
        }
        // SAFETY: the windows made above, on this thread, then SDL's video.
        unsafe {
            for window in made.into_iter().chain([alone]) {
                SDL_DestroyWindow(window);
            }
            SDL_Quit();
        }
    }

    /// A window of this thread, never shown, framed as the library's are (`WS_OVERLAPPEDWINDOW`:
    /// a title bar and sizing borders), of the system's static class.
    fn hidden_window() -> HWND {
        use windows_sys::Win32::UI::WindowsAndMessaging::{CreateWindowExW, WS_OVERLAPPEDWINDOW};
        let class = wide("STATIC");
        // SAFETY: a NUL-terminated class name of the system's; no parent, menu or data.
        let hwnd = unsafe {
            CreateWindowExW(
                0,
                class.as_ptr(),
                null(),
                WS_OVERLAPPEDWINDOW,
                100,
                100,
                1200,
                800,
                null_mut(),
                null_mut(),
                null_mut(),
                null(),
            )
        };
        assert!(!hwnd.is_null(), "no window");
        hwnd
    }

    /// A DXGI match at another resolution must neither cap a fast screen
    /// nor let a slower one offer a rate it is not running at.
    #[test]
    fn the_active_mode_corrects_a_different_rate_in_both_directions() {
        let size = (3840, 2160);
        let mut mode = DEVMODEW {
            dmFields: DM_PELSWIDTH | DM_PELSHEIGHT | DM_DISPLAYFREQUENCY,
            dmPelsWidth: size.0,
            dmPelsHeight: size.1,
            dmDisplayFrequency: 160,
            ..Default::default()
        };
        assert_eq!(active_rate(&mode, size, 59.987), 160.0);
        mode.dmDisplayFrequency = 60;
        assert_eq!(active_rate(&mode, size, 160.0), 60.0);
        assert_eq!(active_rate(&mode, size, 59.94), 59.94);
        mode.dmDisplayFrequency = 143;
        assert_eq!(active_rate(&mode, size, 143.86), 143.86);
    }

    /// Ignore a partial or obsolete snapshot and the hardware default.
    #[test]
    fn a_missing_active_rate_or_a_changed_size_keeps_the_sdl_rate() {
        let mut mode = DEVMODEW {
            dmFields: DM_PELSWIDTH | DM_PELSHEIGHT | DM_DISPLAYFREQUENCY,
            dmPelsWidth: 1920,
            dmPelsHeight: 1080,
            dmDisplayFrequency: 60,
            ..Default::default()
        };
        assert_eq!(active_rate(&mode, (3840, 2160), 120.0), 120.0);
        for value in [0, 1] {
            mode.dmDisplayFrequency = value;
            assert_eq!(active_rate(&mode, (1920, 1080), 120.0), 120.0);
        }
        mode.dmDisplayFrequency = 60;
        mode.dmFields &= !DM_DISPLAYFREQUENCY;
        assert_eq!(active_rate(&mode, (1920, 1080), 120.0), 120.0);
    }

    /// Windows' whole rate of a mode is the screen's own where it is that without its fraction,
    /// cut or rounded, so a screen at 143.86 Hz offers no 143 or 144 beside it; the NTSC rates
    /// are SDL's; the hardware's default rate is none
    #[test]
    fn a_whole_rate_of_windows_is_the_screen_s_own_or_as_sdl_reads_it() {
        let read = |own: f64| [0, 1, 30, 59, 60, 119, 120, 143, 144].map(|hz| rate_of(hz, own));
        let ntsc = |hz: f64| hz * 1000.0 / 1001.0;
        let (n60, n120) = (ntsc(60.0), ntsc(120.0));
        assert_eq!(
            read(143.86),
            [0.0, 0.0, 30.0, n60, 60.0, n120, 120.0, 143.86, 143.86]
        );
        assert_eq!(
            read(59.94),
            [0.0, 0.0, 30.0, 59.94, 59.94, n120, 120.0, 143.0, 144.0]
        );
    }

    /// The person drags each edge and corner of a window that keeps 16:9, through the hook as
    /// Windows' sizing loop sends it (`WM_SIZING`, the module doc's "A shape kept"), at 100% and
    /// 150%: each rectangle the hook hands back is the frame of whole steps (32 x 18 pixels), and
    /// the edges not dragged stay where they were. A window that keeps no shape gets its
    /// rectangle back as it was. The window is never shown.
    #[test]
    fn the_hook_keeps_a_shaped_window_s_drag_on_whole_steps() {
        use windows_sys::Win32::UI::WindowsAndMessaging::DestroyWindow;
        let hwnd = hidden_window();
        let chrome = chrome_of(hwnd).expect("the window's borders");
        let (across, down) = (chrome[0] + chrome[2], chrome[1] + chrome[3]);
        let shape = Shape::new(16, 9).expect("16:9");
        let send = |edge: usize, rect: &mut RECT| {
            // SAFETY: MSG is plain data, for which all zeroes is a valid value.
            let mut msg: WinMsg = unsafe { std::mem::zeroed() };
            msg.hwnd = hwnd;
            msg.message = WM_SIZING;
            msg.wParam = edge;
            msg.lParam = std::ptr::from_mut(rect) as LPARAM;
            // SAFETY: a valid MSG, on the thread that made the window, whose rectangle lives.
            assert!(unsafe { message_hook(null_mut(), (&raw mut msg).cast()) });
        };
        for units in [Units::new(1.0, 1.0), Units::new(1.0, 1.5)] {
            keep_shape(hwnd, shape, units);
            for wmsz in 1..=8 {
                let edge = Edge::of_wmsz(wmsz).expect("an edge");
                let mut was = RECT {
                    left: 100,
                    top: 100,
                    right: 100 + 1920 + across,
                    bottom: 100 + 1080 + down,
                };
                for delta in [-7, -33, -1, -150, 12, 260, 3, -900, 40, 1] {
                    let mut rect = was;
                    let left = matches!(wmsz, 1 | 4 | 7);
                    let right = matches!(wmsz, 2 | 5 | 8);
                    let top = matches!(wmsz, 3..=5);
                    let bottom = matches!(wmsz, 6..=8);
                    if left {
                        rect.left -= delta;
                    }
                    if right {
                        rect.right += delta;
                    }
                    if top {
                        rect.top -= delta;
                    }
                    if bottom {
                        rect.bottom += delta;
                    }
                    send(wmsz, &mut rect);
                    let content = (
                        rect.right - rect.left - across,
                        rect.bottom - rect.top - down,
                    );
                    let pixels = (content.0 as u64, content.1 as u64);
                    assert!(shape.holds(pixels), "{edge:?} by {delta}: {content:?}");
                    if !left {
                        assert_eq!(rect.left, was.left, "{edge:?} by {delta}: the left edge");
                    }
                    if !top {
                        assert_eq!(rect.top, was.top, "{edge:?} by {delta}: the top edge");
                    }
                    if !right && left {
                        assert_eq!(rect.right, was.right, "{edge:?} by {delta}: the right edge");
                    }
                    if !bottom && top {
                        assert_eq!(rect.bottom, was.bottom, "{edge:?} by {delta}: the bottom");
                    }
                    was = rect;
                }
            }
        }
        forget_shape(hwnd);
        let mut rect = RECT {
            left: 100,
            top: 100,
            right: 1001,
            bottom: 777,
        };
        send(2, &mut rect);
        assert_eq!(
            (rect.left, rect.top, rect.right, rect.bottom),
            (100, 100, 1001, 777)
        );
        // SAFETY: the window made above, on this thread.
        unsafe { DestroyWindow(hwnd) };
    }

    /// A window another program parks off the screens, as it would be seen there: shown, its size
    /// kept, a tool window nothing reaches, is told with its place and styles. One on a screen, a
    /// hidden one and a minimized one, which Windows itself keeps at -32000,-32000, are not.
    #[test]
    fn a_window_moved_off_every_screen_is_told_and_a_minimized_one_is_not() {
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            DestroyWindow, SW_RESTORE, SW_SHOWMINNOACTIVE, SW_SHOWNOACTIVATE, SWP_NOACTIVATE,
            SWP_NOSIZE, SWP_NOZORDER, SetWindowPos, ShowWindow,
        };
        let hwnd = hidden_window();
        // SAFETY: the window made above, on this thread.
        let away = || unsafe { off_every_screen(hwnd) };
        let put = |x, y| {
            let flags = SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE;
            // SAFETY: as above.
            assert_ne!(
                unsafe { SetWindowPos(hwnd, null_mut(), x, y, 0, 0, flags) },
                0
            );
        };
        let show = |how| {
            // SAFETY: as above; whether it was visible before is not read.
            unsafe { ShowWindow(hwnd, how) };
        };
        // Windows makes a window no larger than its screens, so its size is asked.
        let mut made = RECT::default();
        // SAFETY: as above.
        assert_ne!(unsafe { GetWindowRect(hwnd, &mut made) }, 0);
        let size = format!("{}x{}", made.right - made.left, made.bottom - made.top);
        put(-32000, -32000);
        assert_eq!(away(), None, "hidden");
        put(100, 100);
        show(SW_SHOWNOACTIVATE);
        assert_eq!(away(), None, "on a screen");
        put(-32000, -32000);
        let at = format!("at -32000,-32000, {size}, not minimized");
        assert_eq!(away(), Some(format!("{at}, with no owner")));
        put(100, 100);
        show(SW_SHOWMINNOACTIVE);
        assert_eq!(away(), None, "minimized");
        show(SW_RESTORE);
        // SAFETY: as above.
        unsafe {
            let style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
            let hides = WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TRANSPARENT;
            SetWindowLongPtrW(hwnd, GWL_EXSTYLE, style | hides as isize);
        }
        put(-32000, -32000);
        assert_eq!(
            away(),
            Some(format!(
                "{at}, a tool window, takes no activation, passes clicks on, with no owner"
            ))
        );
        // SAFETY: as above.
        unsafe { DestroyWindow(hwnd) };
    }

    /// A window asked whether Windows may end the session says no, with a reason Windows can
    /// show; before it held the session it said yes, and it handles its other messages as before.
    #[test]
    fn a_window_holds_the_session_s_end_with_a_reason() {
        use windows_sys::Win32::System::Shutdown::ShutdownBlockReasonQuery;
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            DestroyWindow, GetWindowTextLengthW, SendMessageW, SetWindowTextW,
        };
        let hwnd = hidden_window();
        // SAFETY: the window made above, on this thread.
        let ask = || unsafe { SendMessageW(hwnd, WM_QUERYENDSESSION, 0, 0) };
        assert_eq!(ask(), 1, "Windows' own answer");
        // SAFETY: as above, once.
        unsafe { hold_session(hwnd) };
        assert_eq!(ask(), 0);
        let mut reason = [0u16; 256];
        let mut len = reason.len() as u32;
        // SAFETY: the buffer and its length.
        let read = unsafe { ShutdownBlockReasonQuery(hwnd, reason.as_mut_ptr(), &mut len) };
        assert_ne!(read, 0, "no reason");
        assert!(String::from_utf16_lossy(&reason).starts_with(HOLDS));
        // SAFETY: as above, with a NUL-terminated title.
        unsafe {
            SetWindowTextW(hwnd, wide("title").as_ptr());
            assert_eq!(GetWindowTextLengthW(hwnd), 5);
            DestroyWindow(hwnd);
        }
    }
}
