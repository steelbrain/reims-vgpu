//! The UI thread on Linux and Windows, `reims-vgpu.ui`: SDL's thread, the work posted to it, and
//! the host's screens as SDL lists them.
//!
//! It starts at the first window's opening or the first look at the host's screens, and runs for
//! the process: SDL's video is initialized there (so SDL takes it for its main thread) and every
//! SDL call but a render thread's Vulkan surface is made there. Work is posted to it ([`post`]):
//! queued, then run in the order posted, between its events, with an event of its own pushed to
//! wake it and its own wait signalled. A window's input reaches the host's callbacks here, one at
//! a time.
//!
//! **Its wait.** While SDL has a window, the thread waits in SDL for the next event, so it costs
//! nothing while nothing happens. While SDL has none (from SDL's start to the first window's
//! opening, after an opening that failed, after the last window's close), SDL 3.4.22 would look
//! for events every millisecond, whatever its driver: `SDL_WaitEventTimeoutNS` waits in the
//! driver only where it has a window to wake (`SDL_find_active_window`), and otherwise pumps and
//! sleeps a millisecond at a time (`EVENT_POLL_INTERVAL_NS`; read from its code,
//! `src/events/SDL_events.c`). There the thread waits for work posted instead, up to [`WAIT_MS`],
//! then hands over SDL's events of its wait, before the work runs. With no window open, the only
//! SDL events handled here are the host's screens' changes, which the snapshot below takes: a
//! look at it off the UI thread while the thread waits there ([`screens`]) wakes the thread to
//! hand over SDL's events, and waits for that, so it sees every change SDL has, as a look did
//! while SDL looked for events every millisecond; the thread hands them over again where a look
//! asked during a handover, so no look waits for one behind the work posted. Otherwise a change
//! is taken within a second, or before the next work posted (a window's opening among it).
//! Nothing that ends the process or opens a window comes as an SDL event: SDL's signal handlers
//! are off and its last window's close sends no quit (the settings below), a quit event says
//! something else (below), a window opens through work posted, and the process ends through the
//! host's exit, which this wait holds no step of (the exit gate, below).
//!
//! **The desktop's end.** Where the Wayland compositor ends under the windows (it crashed, or the
//! person logged out with the VM kept), SDL sends one quit event, the only one it sends here on
//! Linux, once it could not connect again (`Wayland_HandleDisplayDisconnected`). From then on its
//! wait answers at once, as the connection's error reads as an event, and looks again until its
//! time is up (`Wayland_WaitEventTimeout`, `SDL_WaitEventTimeoutNS`; all read from SDL 3.4.22's
//! code), which took a whole core for the rest of the VM's life. So the thread waits in SDL no
//! more, but for work posted, as with no window (`desktop_ended`): the VM runs on with no window,
//! the input lets every key and button go, and the host is told (`crate::told`). An X server's end
//! ends the process instead, inside Xlib.
//!
//! **SDL's settings**, before its video starts: no signal handlers of its own (the host's stay
//! the host's), the screen saver allowed (the windows keep the host from sleeping no more than
//! any other window, but while the guest plays a video: `crate::awake`), the name and the reason
//! the session shows for that, `reims-vgpu` the windows' application ID (the task bar's entry on Wayland;
//! SDL 3.4.22's Windows driver does not read it), cursors drawn at the size they are given (no
//! `SDL_MOUSE_DPI_SCALE_CURSORS`, which SDL 3.4.22's Windows driver alone reads: the window gives
//! a cursor's image in SDL's sizes, pixels there, which the hint would scale again by the
//! monitor's content scale; [`crate::sdl::cursor`]), no quit event when the last window closes,
//! as the windows' end is the display's, the locked pointer's motion as the compositor or window
//! system accelerates it, so a drag gone past the image's edge (`crate::beyond`) moves on as fast
//! as it moved over the image, and Alt+Tab the guest's in a full screen window as in any other
//! (`SDL_ALLOW_ALT_TAB_WHILE_GRABBED` 0): SDL 3.4.22 otherwise minimizes a full screen window
//! that holds the keyboard grab at Alt+Tab, the keys still sent (read from its code,
//! `SDL_SendKeyboardKeyInternal`). Measured without the hint, borderless with the grab: on KWin
//! 6.8.3 Alt+Tab reached the guest in full and another window was then active, in each of 4
//! trials on Wayland and through XWayland (potluck jobs 85442, 85443 and 85483); on Windows
//! 11 the window minimized and the window before it was active, in 6 of 6 (jobs 85459 and
//! 85554), where a titled window kept the keyboard in 6 of 6.
//!
//! **X11's events** go through a hook of SDL's on Linux (`x11_event`): another client's grab of
//! the keyboard, which SDL passes over, lifts what the focused window's input holds once the batch
//! of events it came in has been handed over (`super::sdl`'s module doc). An X server's
//! touchpad's scrolling says there when its fingers lift, which SDL drops
//! (`super::super::x11_fingers_event`), and the XDND messages of a window's own drop target are
//! consumed there (`super::super::x11_dnd_event`).
//!
//! **The window system** the windows open through on Linux is chosen as SDL's video starts, by the
//! GPU of the sink of the window whose opening starts the UI thread (`crate::winsys`,
//! `super::super::window_system`): one it presents to, Wayland first, named to SDL as its video
//! driver. Where it presents to none of the session's, or the session has neither a Wayland
//! compositor nor an X server, SDL's video is not started, so no window opens to stay empty (SDL's
//! own pick there, its KMS/DRM driver, opens one that does, and has the thread look for events
//! every millisecond: `crate::winsys`), and the host is told so on stderr (`crate::told`).
//!
//! Where SDL's video does not start (no Wayland compositor and no X server to reach on Linux, or
//! none the GPU presents to, or SDL's own start fails), the reason is logged once and told to the
//! host (`crate::told`), no window opens, the work posted is dropped, the host's screens are
//! none, and the UI thread ends.
//!
//! **The process's exit.** SDL's video's start and each job posted are steps of the exit gate
//! ([`reims_vgpu_vulkan::exit_gate`]), each job's begun where it was posted, since each may call a
//! GPU's driver: the start asks the sink's GPU which window systems it presents to, a window's
//! opening has SDL load the Vulkan library (`SDL_WINDOW_VULKAN`), whose loader starts every
//! driver installed, and its close lets them go. A host's quiesce ahead of its exit (QEMU's
//! `rvg_quiesce_for_exit`) waits for the one in progress, and answers false where it outlasts
//! the quiesce's bound; once the gate closed, the UI thread parks for good at its next job, which
//! never runs. Measured before they were steps: a QEMU realized paused (`-S`) and quit 3 s later
//! ended in `SIGSEGV` on a host with an AMD GPU and NVIDIA's driver installed, the UI thread
//! inside NVIDIA's Vulkan driver's start that the opening's `SDL_CreateWindow` had begun while
//! QEMU's `exit` ran the exit handlers (potluck job 86030, its core read in job 86094).
//! Its events are no steps: their handling calls no GPU's driver.
//!
//! **The host's screens** ([`screens`]): a snapshot the UI thread takes once SDL's video starts
//! and again when SDL reports a screen added, removed, moved or changed. The main screen (SDL's
//! primary display) comes first, then the others top to bottom, left to right. A look before the
//! first snapshot starts the UI thread and waits for it, up to [`FIRST_SNAPSHOT`]; a look off the
//! UI thread while it waits for work with no window open has it hand over SDL's events first
//! (its wait, above), waiting up to [`ASK_WAIT`], which a look meets only where the handover
//! takes that long: SDL's pump held up by its window system (an X server or a Wayland compositor
//! that does not answer), or the thread not run. With no window that handover reaches no window
//! and calls none of the host's callbacks, so it waits for no lock a look's caller holds. On the
//! UI thread itself a look never waits and never asks.

use std::cell::Cell;
use std::collections::VecDeque;
use std::ffi::CStr;
use std::panic::Location;
use std::sync::Arc;
#[cfg(target_os = "linux")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use reims_vgpu_vulkan::core::sync::{Condvar, Mutex, MutexGuard};
use reims_vgpu_vulkan::core::work::{DRIVER_STACK, spawn_named};
use reims_vgpu_vulkan::exit_gate;
use reims_vgpu_vulkan::os::OsThreads;
use sdl3_sys::everything::*;

use crate::present::FrameSink;
use crate::screens::HostScreen;
use crate::sdl::sdl_error;
use crate::told;
use crate::winsys::Choice;

/// How long a look at the host's screens waits for the UI thread's first snapshot.
const FIRST_SNAPSHOT: Duration = Duration::from_secs(1);

/// How long the UI thread waits at most, in SDL or for work (the module doc), before it looks at
/// its work and SDL's events again, in ms.
const WAIT_MS: i32 = 1000;

/// How long a look at the host's screens off the UI thread waits at most for the UI thread to
/// hand over SDL's events, while the thread waits for work with no window open (the module doc).
const ASK_WAIT: Duration = Duration::from_millis(100);

/// How long it waits at most while a window waits for the person's drag to end, in ms: the
/// window takes whole steps of its shape at most this long after the drag ends
/// (`crate::sdl::shell::settle`). A window manager's drag sends the window no event as the
/// person lets go.
#[cfg(target_os = "linux")]
const SETTLE_MS: i32 = 50;

/// Work for the UI thread, with where it was posted.
struct Job {
    /// Where [`post`] was called: the job's step of the exit gate begins there (the module doc).
    site: &'static Location<'static>,
    /// The work.
    run: Box<dyn FnOnce() + Send>,
}

/// Where SDL's video is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// No UI thread yet.
    Idle,
    /// The UI thread is starting SDL's video.
    Starting,
    /// SDL's video runs: work posted wakes the UI thread.
    Running,
    /// SDL's video did not start: work posted is dropped.
    Failed,
}

/// The work posted and not run yet, with where SDL's video is, and the looks at the host's
/// screens that asked the UI thread for SDL's events (the module doc).
struct Queue {
    phase: Phase,
    jobs: VecDeque<Job>,
    /// The UI thread waits for work with no window open, or hands over SDL's events after that
    /// wait ([`wait_for_work`]): a look at the host's screens asks it for SDL's events then.
    waiting: bool,
    /// How many looks at the host's screens have asked for SDL's events ([`ask_for_events`]).
    asked: u64,
    /// How many of them a handover of SDL's events that began after them answered.
    answered: u64,
}

/// The queue.
static QUEUE: Mutex<Queue> = Mutex::new(Queue {
    phase: Phase::Idle,
    jobs: VecDeque::new(),
    waiting: false,
    asked: 0,
    answered: 0,
});

/// Signalled as work is posted while SDL's video runs, or a look at the host's screens asks for
/// SDL's events: the UI thread waits on it while SDL has no window (the module doc).
static WORK: Condvar = Condvar::new();

/// Signalled when the UI thread has answered the looks at the host's screens that asked for
/// SDL's events.
static ANSWERED: Condvar = Condvar::new();

/// The event type the UI thread is woken with, once SDL has given one.
static WAKE: AtomicU32 = AtomicU32::new(0);

/// The last snapshot of the host's screens, once taken.
static SCREENS: Mutex<Option<Vec<HostScreen>>> = Mutex::new(None);
/// Signalled when a snapshot is taken.
static SCREENS_TAKEN: Condvar = Condvar::new();

thread_local! {
    /// Whether this thread is the UI thread.
    static ON_UI: Cell<bool> = const { Cell::new(false) };
    /// Whether the desktop the windows were on has ended, on the UI thread ([`desktop_ended`]).
    static DESKTOP_ENDED: Cell<bool> = const { Cell::new(false) };
}

/// Whether the caller runs on the UI thread.
pub(crate) fn on_ui_thread() -> bool {
    ON_UI.with(Cell::get)
}

/// Starts the UI thread, once.
pub(crate) fn start() {
    start_presenting(None);
}

/// Starts the UI thread, once, choosing the window system the windows open through by the GPU of
/// `sink`, the sink of the window whose opening starts it (the module doc); SDL picks where the
/// start has none, as a look at the host's screens has. The thread holds the sink only while it
/// chooses.
pub(crate) fn start_presenting(sink: Option<Arc<dyn FrameSink>>) {
    {
        let mut queue = QUEUE.lock();
        if queue.phase != Phase::Idle {
            return;
        }
        queue.phase = Phase::Starting;
    }
    spawn_named(
        &OsThreads::new(),
        "reims-vgpu.ui",
        // A window's opening loads the Vulkan library, whose loader starts every driver installed.
        DRIVER_STACK,
        move || run(sink),
    );
}

/// Posts `job` to the UI thread, starting it where it has not started: it runs after the work
/// posted before it, as a step of the exit gate begun at the caller's site (the module doc).
/// Dropped where SDL's video did not start.
#[track_caller]
pub(crate) fn post(job: impl FnOnce() + Send + 'static) {
    let job = Job {
        site: Location::caller(),
        run: Box::new(job),
    };
    start();
    let mut queue = QUEUE.lock();
    match queue.phase {
        Phase::Failed => {}
        Phase::Idle | Phase::Starting => queue.jobs.push_back(job),
        Phase::Running => {
            queue.jobs.push_back(job);
            drop(queue);
            WORK.notify_one();
            wake();
        }
    }
}

/// Wakes the UI thread from its wait in SDL.
fn wake() {
    let kind = WAKE.load(Ordering::Acquire);
    if kind == 0 {
        return;
    }
    // SAFETY: an all-zero event is a valid one to fill; SDL copies it into its queue, from any
    // thread.
    unsafe {
        let mut event: SDL_Event = std::mem::zeroed();
        event.r#type = kind;
        SDL_PushEvent(&mut event);
    }
}

/// The host's screens (the module doc): the snapshot, waited for up to [`FIRST_SNAPSHOT`] where
/// none is taken yet, off the UI thread, and taken after SDL's events are handed over where the
/// UI thread waits for work with no window open. Empty where none comes.
pub(crate) fn screens() -> Vec<HostScreen> {
    start();
    if !on_ui_thread() {
        ask_for_events();
    }
    let mut screens = SCREENS.lock();
    if screens.is_none() && !on_ui_thread() {
        SCREENS_TAKEN.wait_for(&mut screens, FIRST_SNAPSHOT);
    }
    screens.clone().unwrap_or_default()
}

/// Where the UI thread waits for work with no window open, or hands over SDL's events after that
/// wait, has it hand over SDL's events, and waits for that up to [`ASK_WAIT`] (the module doc).
/// Off the UI thread, which answers.
fn ask_for_events() {
    let mut queue = QUEUE.lock();
    if !queue.waiting {
        return;
    }
    queue.asked += 1;
    let ask = queue.asked;
    WORK.notify_one();
    ANSWERED.wait_while_for(&mut queue, |queue| queue.answered < ask, ASK_WAIT);
}

/// SDL's settings (the module doc).
const HINTS: [(&CStr, &CStr); 9] = [
    (c"SDL_NO_SIGNAL_HANDLERS", c"1"),
    (c"SDL_VIDEO_ALLOW_SCREENSAVER", c"1"),
    (c"SDL_APP_ID", c"reims-vgpu"),
    (c"SDL_APP_NAME", c"Reims vGPU"),
    (
        c"SDL_SCREENSAVER_INHIBIT_ACTIVITY_NAME",
        c"a video plays in a virtual machine",
    ),
    (c"SDL_QUIT_ON_LAST_WINDOW_CLOSE", c"0"),
    (c"SDL_MOUSE_FOCUS_CLICKTHROUGH", c"1"),
    (c"SDL_MOUSE_RELATIVE_SYSTEM_SCALE", c"1"),
    (c"SDL_ALLOW_ALT_TAB_WHILE_GRABBED", c"0"),
];

/// Sets SDL's settings (the module doc).
fn set_hints() {
    for (name, value) in HINTS {
        // SAFETY: both are NUL-terminated strings SDL copies.
        unsafe { SDL_SetHint(name.as_ptr(), value.as_ptr()) };
    }
}

/// What the host is told where the GPU presents to none of the session's window systems.
const PRESENTS_TO_NEITHER: &str = "this GPU cannot show a window on this desktop: it presents to \
                                   neither its Wayland compositor nor its X server";

/// What the host is told where the session has no window system to show a window on.
const NO_WINDOW_SYSTEM: &str = "there is no desktop here to show a window on: neither a Wayland \
                                compositor nor an X server";

/// What the host is told where the Wayland compositor ended under the windows.
#[cfg(target_os = "linux")]
const DESKTOP_GONE: &str =
    "the desktop this VM's window was on has ended; the VM runs on with none";

/// What the host is told where SDL's video does not start, before SDL's error.
const NO_VIDEO: &str = "SDL's video did not start, so no window opens: ";

/// Starts SDL's video, through the window system `sink`'s GPU presents to (the module doc):
/// whether it started.
fn start_video(sink: Option<&dyn FrameSink>) -> bool {
    set_hints();
    start_video_through(super::super::window_system(sink))
}

/// Starts SDL's video through `choice`, SDL's settings set, or does not start it where the
/// choice opens no window, logged and told (the module doc): whether it started.
fn start_video_through(choice: Choice) -> bool {
    let none = match choice {
        Choice::Neither => Some(PRESENTS_TO_NEITHER),
        Choice::NoWindowSystem => Some(NO_WINDOW_SYSTEM),
        Choice::Sdls | Choice::Wayland | Choice::X11 => None,
    };
    if let Some(why) = none {
        log::warn!("SDL's video does not start: {why}, so no window opens");
        told::none(why);
        return false;
    }
    if let Some(driver) = choice.driver() {
        // SAFETY: NUL-terminated strings SDL copies, before its video starts.
        unsafe { SDL_SetHint(c"SDL_VIDEO_DRIVER".as_ptr(), driver.as_ptr()) };
    }
    // SAFETY: SDL's video starts on this thread, which becomes its main thread; only the hints,
    // which SDL takes on any thread before it starts, came first.
    if !unsafe { SDL_Init(SDL_INIT_VIDEO) } {
        let error = sdl_error();
        log::warn!("SDL's video does not start ({error}): no window opens");
        told::none(&format!("{NO_VIDEO}{error}"));
        return false;
    }
    // SDL's own file drops stay off; live host drags use the window's own target.
    crate::sdl::gate_drop_events();
    // A modal loop of Windows' over a window lifts what its input holds as it starts.
    #[cfg(target_os = "windows")]
    super::super::windows::hook_messages();
    // Another X client's grab of the keyboard lifts what the focused window's input holds.
    // SAFETY: SDL's video runs on this thread; the hook is a function for the process's life.
    #[cfg(target_os = "linux")]
    unsafe {
        SDL_SetX11EventHook(Some(x11_event), std::ptr::null_mut());
    }
    // SAFETY: SDL's video runs.
    let kind = unsafe { SDL_RegisterEvents(1) };
    WAKE.store(kind, Ordering::Release);
    let driver = super::sdl::video_driver();
    crate::winsys::opens(&driver);
    log::info!(
        "windows open through SDL's {driver} driver{}",
        driver_note(&driver, super::sdl::wayland_session(), choice)
    );
    true
}

/// What the log adds to SDL's `driver`: where a Wayland compositor runs (`wayland_session`) and SDL
/// took X11, that the windows are XWayland's, and why: the GPU presents to X11 and not to Wayland
/// (`choice`), or SDL took it on its own (`super::sdl`'s module doc).
fn driver_note(driver: &str, wayland_session: bool, choice: Choice) -> &'static str {
    match (driver, wayland_session, choice) {
        ("x11", true, Choice::X11) => {
            ", through XWayland: the GPU presents to the X server and not to the Wayland \
             compositor"
        }
        ("x11", true, Choice::Wayland) => {
            ", through XWayland: SDL_VIDEO_DRIVER names it, or SDL did not open the Wayland \
             compositor"
        }
        ("x11", true, _) => {
            ", through XWayland: SDL takes it where the Wayland compositor has no fifo-v1 \
             (SDL_VIDEO_DRIVER=wayland asks for Wayland)"
        }
        _ => "",
    }
}

/// The UI thread's body, starting SDL's video through the window system `sink`'s GPU presents to
/// (the module doc), the sink let go of once it is chosen.
fn run(sink: Option<Arc<dyn FrameSink>>) {
    ON_UI.with(|on| on.set(true));
    let started = {
        let Some(_step) = exit_gate::step() else {
            exit_gate::stay()
        };
        start_video(sink.as_deref())
    };
    drop(sink);
    serve(started);
}

/// The UI thread's work once SDL's video has `started` or not: where it has, the screens' first
/// snapshot, then the work posted and SDL's events, for good; where it has not, the work posted
/// dropped and no screens.
fn serve(started: bool) {
    if !started {
        QUEUE.lock().phase = Phase::Failed;
        // Dropped with the queue let go of: a job's drop may post another.
        let left = std::mem::take(&mut QUEUE.lock().jobs);
        drop(left);
        *SCREENS.lock() = Some(Vec::new());
        SCREENS_TAKEN.notify_all();
        return;
    }
    snapshot_screens();
    QUEUE.lock().phase = Phase::Running;
    loop {
        run_jobs();
        #[cfg(target_os = "windows")]
        super::super::windows::drag::pass();
        #[cfg(target_os = "linux")]
        {
            super::super::x11_dnd_pass();
            super::super::wayland_dnd_pass();
        }
        if has_window() && !DESKTOP_ENDED.get() {
            wait_in_sdl();
        } else {
            wait_for_work();
        }
        #[cfg(target_os = "linux")]
        {
            crate::sdl::shell::settle();
            if let Some(after) = super::super::fingers_lifted() {
                // SAFETY: SDL's clock.
                crate::sdl::shell::fingers_lifted(unsafe { SDL_GetTicksNS() }, after);
            }
            for told in super::super::gestures_told() {
                // SAFETY: SDL's clock.
                crate::sdl::shell::gesture_told(told, unsafe { SDL_GetTicksNS() });
            }
            // SAFETY: SDL's clock.
            crate::sdl::shell::rested(unsafe { SDL_GetTicksNS() });
        }
    }
}

/// Whether SDL has a window, where it waits in its driver for the next event (the module doc).
fn has_window() -> bool {
    let mut count = 0;
    // SAFETY: SDL's video runs on this thread; the list is SDL's to free.
    let list = unsafe { SDL_GetWindows(&mut count) };
    if !list.is_null() {
        // SAFETY: SDL's allocation, not read.
        unsafe { SDL_free(list.cast()) };
    }
    count > 0
}

/// Waits in SDL for its next event, up to [`WAIT_MS`] (on Linux a drag's settle's shorter wait, or
/// a touchpad gesture's, whose end SDL gives no event: `super::super::fingers_lifted`; on Windows
/// a drag's that a launcher may take out of the guest: `super::super::windows::drag::wait`), and
/// hands over the events it has.
fn wait_in_sdl() {
    // SAFETY: an all-zero event is a valid one for SDL to fill.
    let mut event: SDL_Event = unsafe { std::mem::zeroed() };
    #[cfg(target_os = "linux")]
    let wait = {
        let base = if crate::sdl::shell::settling() {
            SETTLE_MS
        } else {
            // SAFETY: SDL's clock.
            let now = unsafe { SDL_GetTicksNS() };
            crate::sdl::shell::swipe_wait(now).unwrap_or(WAIT_MS)
        };
        let x11 = super::super::x11_dnd_wait();
        let wayland = super::super::wayland_dnd_wait();
        x11.into_iter()
            .chain(wayland)
            .min()
            .map_or(base, |drag| base.min(drag))
    };
    #[cfg(target_os = "windows")]
    let wait = super::super::windows::drag::wait().unwrap_or(WAIT_MS);
    // SAFETY: SDL's video runs on this thread.
    if unsafe { SDL_WaitEventTimeout(&mut event, wait) } {
        dispatch(&event);
        hand_over_events();
    }
}

/// Waits for work posted or a look at the host's screens, up to [`WAIT_MS`], where SDL has no
/// window and would look for events every millisecond (the module doc); then hands over SDL's
/// events of the wait, again until no look asked during a handover, and answers the looks.
fn wait_for_work() {
    let mut queue = QUEUE.lock();
    queue.waiting = true;
    if queue.jobs.is_empty() {
        WORK.wait_for(
            &mut queue,
            Duration::from_millis(WAIT_MS.unsigned_abs().into()),
        );
    }
    loop {
        let asked = queue.asked;
        MutexGuard::unlocked(&mut queue, hand_over_events);
        if queue.asked == asked {
            break;
        }
    }
    queue.answered = queue.asked;
    queue.waiting = false;
    drop(queue);
    ANSWERED.notify_all();
}

/// Hands over the events SDL has queued, then ends the batch (`crate::sdl::shell::batch_over`),
/// with another X client's grab of the keyboard on Linux first.
fn hand_over_events() {
    // SAFETY: an all-zero event is a valid one for SDL to fill.
    let mut event: SDL_Event = unsafe { std::mem::zeroed() };
    // SAFETY: SDL's video runs on this thread.
    while unsafe { SDL_PollEvent(&mut event) } {
        dispatch(&event);
    }
    #[cfg(target_os = "linux")]
    if KEYBOARD_TAKEN.swap(false, Ordering::Relaxed) {
        crate::sdl::shell::keyboard_taken();
    }
    crate::sdl::shell::batch_over();
}

/// X11's `FocusOut` event type and its `NotifyGrab` mode (`X11/X.h`).
#[cfg(target_os = "linux")]
const FOCUS_OUT: std::ffi::c_int = 10;
#[cfg(target_os = "linux")]
const NOTIFY_GRAB: std::ffi::c_int = 1;

/// The fields of Xlib's `XFocusChangeEvent` the hook reads, as Xlib lays them out on a 64-bit
/// host: the event's type, then, past its serial, `send_event`, display and window, its mode.
#[cfg(target_os = "linux")]
#[repr(C)]
struct FocusChange {
    /// `type`.
    kind: std::ffi::c_int,
    /// `serial`.
    _serial: std::ffi::c_ulong,
    /// `send_event`.
    _send_event: std::ffi::c_int,
    /// `display`.
    _display: *mut std::ffi::c_void,
    window: std::ffi::c_ulong,
    /// `mode`: `NotifyNormal`, `NotifyGrab`, `NotifyUngrab` or `NotifyWhileGrabbed`.
    mode: std::ffi::c_int,
    detail: std::ffi::c_int,
}

/// Set where another X client grabbed the keyboard since the last batch of events was handed
/// over ([`x11_event`]).
#[cfg(target_os = "linux")]
static KEYBOARD_TAKEN: AtomicBool = AtomicBool::new(false);

/// SDL's hook of every X11 event, on this thread, before SDL handles it (the module doc): a
/// window's `FocusOut` in `NotifyGrab` mode, which SDL passes over as a global hot key's, marks
/// the keyboard taken, a touchpad's scrolling tells of its fingers
/// (`super::super::x11_fingers_event`), and the XDND messages of the window's own drop target
/// are consumed there (`super::super::x11_dnd_event`). Every other event goes on to SDL.
#[cfg(target_os = "linux")]
unsafe extern "C" fn x11_event(_userdata: *mut std::ffi::c_void, event: *mut XEvent) -> bool {
    // SAFETY: SDL's event, with a generic one's data fetched, on the thread SDL runs on.
    unsafe { super::super::x11_fingers_event(event.cast()) };
    // SAFETY: as above.
    if unsafe { super::super::x11_dnd_event(event.cast()) } {
        return false;
    }
    // SAFETY: SDL hands an Xlib `XEvent`, a union whose every member starts with the event's type
    // and which is larger than a focus event, so a focus event's fields are in it.
    let focus = unsafe { &*event.cast::<FocusChange>() };
    if focus.kind == FOCUS_OUT && focus.mode == NOTIFY_GRAB {
        log::debug!(
            "X window {:#x}: the keyboard grabbed by another client (detail {})",
            focus.window,
            focus.detail
        );
        KEYBOARD_TAKEN.store(true, Ordering::Relaxed);
    }
    true
}

/// Runs the work posted, in order, until there is none, each job a step of the exit gate begun
/// where it was posted; once the process's exit closed the gate, parks for good at the next job,
/// which never runs (the module doc).
fn run_jobs() {
    loop {
        let Some(job) = QUEUE.lock().jobs.pop_front() else {
            return;
        };
        let Some(_step) = exit_gate::step_at(job.site) else {
            exit_gate::stay()
        };
        (job.run)();
    }
}

/// Hands `event` to whatever it is about.
fn dispatch(event: &SDL_Event) {
    // SAFETY: every event starts with its type.
    let kind = unsafe { event.r#type };
    if kind == WAKE.load(Ordering::Relaxed) {
        return;
    }
    #[cfg(target_os = "linux")]
    if super::super::wayland_dnd_event(event) {
        return;
    }
    #[cfg(target_os = "linux")]
    if kind == SDL_EVENT_QUIT.0 {
        desktop_ended();
        return;
    }
    let display = SDL_EVENT_DISPLAY_FIRST.0..=SDL_EVENT_DISPLAY_LAST.0;
    if display.contains(&kind) {
        snapshot_screens();
        crate::sdl::shell::screens_changed();
        return;
    }
    crate::sdl::shell::event(event);
}

/// SDL's quit event on Linux: the desktop the windows were on has ended (the module doc, "The
/// desktop's end"). The host is told once.
#[cfg(target_os = "linux")]
fn desktop_ended() {
    if DESKTOP_ENDED.replace(true) {
        return;
    }
    log::warn!("{DESKTOP_GONE}");
    crate::sdl::shell::keyboard_taken();
    told::none(DESKTOP_GONE);
}

/// Takes a snapshot of the host's screens (the module doc).
fn snapshot_screens() {
    let screens = list_screens();
    log::debug!("host screens: {screens:?}");
    *SCREENS.lock() = Some(screens);
    SCREENS_TAKEN.notify_all();
}

/// Whether SDL lists no screen now, as where the last one dropped its link as it slept: asked of
/// SDL itself, as a window's event SDL sends before the screens' own finds the snapshot old.
pub(crate) fn no_screens() -> bool {
    #[cfg(test)]
    if tests::SCREENLESS.load(Ordering::Relaxed) {
        return true;
    }
    let mut count = 0;
    // SAFETY: SDL's video runs on this thread; the list is SDL's to free, null among them.
    unsafe { SDL_free(SDL_GetDisplays(&mut count).cast()) };
    count == 0
}

/// The host's screens as SDL lists them, the main one first (the module doc).
fn list_screens() -> Vec<HostScreen> {
    let mut count = 0;
    // SAFETY: SDL's video runs on this thread; the list is SDL's to free.
    let list = unsafe { SDL_GetDisplays(&mut count) };
    if list.is_null() {
        return Vec::new();
    }
    let count = usize::try_from(count).unwrap_or(0);
    // SAFETY: SDL returned `count` display IDs at `list`.
    let ids: Vec<SDL_DisplayID> = unsafe { std::slice::from_raw_parts(list, count) }.to_vec();
    // SAFETY: the list is SDL's allocation, copied out above.
    unsafe { SDL_free(list.cast()) };
    // SAFETY: SDL's video runs on this thread.
    let primary = unsafe { SDL_GetPrimaryDisplay() };
    let mut screens: Vec<(bool, (i32, i32), HostScreen)> = ids
        .into_iter()
        .filter_map(|id| {
            let screen = host_screen(id)?;
            let mut bounds = SDL_Rect {
                x: 0,
                y: 0,
                w: 0,
                h: 0,
            };
            // SAFETY: as above.
            unsafe { SDL_GetDisplayBounds(id, &mut bounds) };
            Some((id != primary, (bounds.y, bounds.x), screen))
        })
        .collect();
    screens.sort_by_key(|&(other, at, _)| (other, at));
    screens.into_iter().map(|(_, _, s)| s).collect()
}

/// Screen `id` as SDL knows it now ([`screen_as`]), or `None` where SDL gives no current mode. It
/// lists no rates but where a window fills it ([`super::sdl::filled_screen`]).
pub(crate) fn host_screen(id: SDL_DisplayID) -> Option<HostScreen> {
    // SAFETY: SDL's video runs on this thread; the mode is SDL's, valid until the display
    // changes, and read at once.
    let mode = SdlMode::of(unsafe { SDL_GetCurrentDisplayMode(id).as_ref() }?);
    #[cfg(target_os = "windows")]
    let mode = SdlMode {
        hz: super::super::windows::current_rate(id, mode.pixels, mode.hz),
        ..mode
    };
    // SAFETY: as above.
    let content = unsafe { SDL_GetDisplayContentScale(id) };
    let scale = crate::sdl::units::pixels_per_point(mode.density, content);
    Some(screen_as(id.0, &mode, scale, || full_screen_modes(id)))
}

/// A display mode as SDL gives it.
struct SdlMode {
    /// Its size in pixels.
    pixels: (u32, u32),
    /// Its pixels per point.
    density: f64,
    /// Its refresh rate in Hz, 0 where unknown.
    hz: f64,
}

impl SdlMode {
    fn of(mode: &SDL_DisplayMode) -> Self {
        let density = f64::from(mode.pixel_density);
        SdlMode {
            pixels: (mode_pixels(mode.w, density), mode_pixels(mode.h, density)),
            density,
            hz: f64::from(mode.refresh_rate),
        }
    }
}

/// Screen `id`, whose current mode is `current` at `scale`: its size in pixels
/// ([`screen_pixels`]) and its refresh rate (`crate::screens::screen_refresh`). `modes` gives its
/// full-screen modes, and is asked only where the current mode does not answer alone: where it
/// has no rate, or is of more than a pixel a point. SDL's video start has read every screen's
/// current mode, but makes the list as it is first asked for, and again after each change of a
/// screen: the UI thread, with every window's input, stops for as long. **Measured** in 34 VM
/// starts on Windows 11 on an Intel UHD 630: SDL's video starts in 7 to 14 ms, and a snapshot of
/// one screen with its list then took over a second, longer than a look at the screens waits
/// ([`FIRST_SNAPSHOT`]).
fn screen_as(
    id: u32,
    current: &SdlMode,
    scale: f64,
    modes: impl FnOnce() -> Vec<SdlMode>,
) -> HostScreen {
    let modes = if current.density > 1.0 || !crate::screens::is_rate(current.hz) {
        modes()
    } else {
        Vec::new()
    };
    let unscaled = modes.iter().filter(|m| m.density <= 1.0);
    let pixels = screen_pixels(
        current.pixels,
        current.density,
        unscaled.map(|m| m.pixels).collect(),
    );
    HostScreen {
        id,
        pixels,
        scale,
        refresh_hz: crate::screens::screen_refresh(
            pixels,
            current.hz,
            modes.iter().map(|m| (m.pixels, m.hz)),
        ),
        rates_hz: Vec::new(),
    }
}

/// The refresh rates SDL lists of screen `id` at `pixels` (`crate::screens::screen_rates`). On
/// Wayland SDL lists a screen's modes at the current rate alone (SDL 3.4.22's
/// `handle_wl_output_mode` keeps only the current mode's rate, and its full-screen modes are sizes
/// at the desktop's rate; read from its code), so a screen there lists no rate but its own.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn listed_rates(id: SDL_DisplayID, pixels: (u32, u32)) -> Vec<f64> {
    let modes = full_screen_modes(id);
    crate::screens::screen_rates(pixels, modes.iter().map(|m| (m.pixels, m.hz)))
}

/// The full-screen modes SDL lists of screen `id`, which can take it over a second to make
/// ([`screen_as`]).
fn full_screen_modes(id: SDL_DisplayID) -> Vec<SdlMode> {
    let mut count = 0;
    // SAFETY: SDL's video runs on this thread; the list is SDL's to free.
    let modes = unsafe { SDL_GetFullscreenDisplayModes(id, &mut count) };
    if modes.is_null() {
        return Vec::new();
    }
    let count = usize::try_from(count).unwrap_or(0);
    // SAFETY: SDL returned `count` mode pointers at `modes`.
    let read = unsafe { std::slice::from_raw_parts(modes, count) }
        .iter()
        // SAFETY: each is a mode SDL keeps until the list is freed.
        .filter_map(|&m| unsafe { m.as_ref() }.map(SdlMode::of))
        .collect();
    // SAFETY: the list is SDL's allocation.
    unsafe { SDL_free(modes.cast()) };
    read
}

/// The pixels of a screen whose current mode SDL gives as `current` pixels at `density` pixels a
/// point, among `unscaled`, the sizes of its full-screen modes of 1 pixel a point. On Wayland a
/// scaled screen's current mode is whole points, so `current`, those points at the density, can
/// pass the screen's own pixels or fall short of them: a 2560 × 1440 screen at 1.5 that its
/// compositor makes 1706 × 960 points reads 2560 × 1441. SDL lists the screen's own mode too,
/// unscaled, and every other unscaled mode smaller (SDL 3.4.22's `handle_wl_output_done` and
/// `AddEmulatedModes`, which take the density from the widths, so the width is exact; read from
/// its code). So the screen is the largest of `unscaled`, where that is as wide as `current` and
/// within three points of its height, more than whole points move it; else `current`, as for a
/// screen that is not scaled.
fn screen_pixels(current: (u32, u32), density: f64, unscaled: Vec<(u32, u32)>) -> (u32, u32) {
    if density <= 1.0 {
        return current;
    }
    let area = |&(w, h): &(u32, u32)| u64::from(w) * u64::from(h);
    unscaled
        .into_iter()
        .max_by_key(area)
        .filter(|own| own.0 == current.0 && f64::from(own.1.abs_diff(current.1)) <= 3.0 * density)
        .unwrap_or(current)
}

/// The pixels of a side of an SDL display mode, `points` long at `density` pixels per point
/// (SDL's points are pixels where the density is 1 or less).
fn mode_pixels(points: i32, density: f64) -> u32 {
    (f64::from(points) * density.max(1.0)).round() as u32
}

#[cfg(test)]
pub(in crate::native) mod tests {
    use super::*;

    /// A screen whose current mode has a rate, at a pixel a point, answers without SDL's list of
    /// its modes, which can take over a second to make and holds the device's start and the
    /// window's input as long: a 144 Hz one is a 144 Hz screen at once. The list is made only for
    /// a screen of no known rate, and for a scaled one, whose own size it has
    #[test]
    fn a_screen_whose_current_mode_has_a_rate_asks_for_no_list() {
        let mode = |pixels, density, hz| SdlMode {
            pixels,
            density,
            hz,
        };
        let own = (2560, 1440);
        let never = || panic!("asked SDL to list the screen's modes");
        for density in [1.0, 0.0] {
            let screen = screen_as(7, &mode(own, density, 144.0), 1.5, never);
            let read = (screen.id, screen.pixels, screen.scale, screen.refresh_hz);
            assert_eq!(read, (7, own, 1.5, 144.0));
            assert!(screen.rates_hz.is_empty());
        }
        let listed = || {
            vec![
                mode(own, 1.0, 60.0),
                mode(own, 1.0, 144.0),
                mode((1920, 1080), 1.0, 240.0),
            ]
        };
        for unknown in [0.0, f64::NAN] {
            let screen = screen_as(7, &mode(own, 1.0, unknown), 1.0, listed);
            assert_eq!((screen.pixels, screen.refresh_hz), (own, 144.0));
        }
        let scaled = mode((2560, 1441), f64::from(1.500_586_2_f32), 144.0);
        let screen = screen_as(7, &scaled, 1.5, listed);
        assert_eq!((screen.pixels, screen.refresh_hz), (own, 144.0));
    }

    /// The rates Windows lists of each screen at its size are those SDL lists of it, to the
    /// fraction Windows leaves out, and it prints how long each list takes. In a child, on SDL's
    /// own driver, as SDL's video is the process's
    #[cfg(target_os = "windows")]
    #[test]
    fn windows_lists_the_rates_sdl_lists_of_a_screen() {
        use reims_vgpu_vulkan::core::platform::os::Clock as _;
        use reims_vgpu_vulkan::os::OsClock;

        const TEST: &str = "native::sdl_thread::ui::tests::\
                            windows_lists_the_rates_sdl_lists_of_a_screen";
        const CHILD: &str = "RVG_UI_RATES_CHILD";
        if std::env::var(CHILD).as_deref() == Ok(TEST) {
            let clock = OsClock::new();
            let began = clock.now_mono();
            serve_offscreen();
            let took = clock.now_mono().saturating_duration_since(began);
            let screens = screens();
            say(&format!(
                "SDL's start and the screens {took:?}: {screens:?}"
            ));
            assert!(!screens.is_empty());
            // SDL's list alone took 1.8 to 3.1 s for a screen of 313 modes.
            on_ui_within(Duration::from_secs(60), move || {
                for s in screens {
                    let id = SDL_DisplayID(s.id);
                    let began = clock.now_mono();
                    let ours =
                        super::super::super::windows::listed_rates(id, s.pixels, s.refresh_hz);
                    let windows = clock.now_mono().saturating_duration_since(began);
                    let began = clock.now_mono();
                    let modes = full_screen_modes(id).len();
                    let sdls = clock.now_mono().saturating_duration_since(began);
                    let listed = listed_rates(id, s.pixels);
                    say(&format!(
                        "Windows' list {windows:?}: {ours:?}; SDL's of {modes} modes {sdls:?}: \
                         {listed:?}"
                    ));
                    assert_eq!(host_screen(id), Some(s.clone()));
                    assert!(ours.contains(&s.refresh_hz), "{ours:?}");
                    let near = |a: &[f64], b: &[f64]| {
                        a.iter().all(|x| b.iter().any(|y| (x - y).abs() < 1.0))
                    };
                    assert!(near(&ours, &listed) && near(&listed, &ours));
                }
            });
            say("the lists agree");
            // SAFETY: the C library's exit, which never returns.
            unsafe { exit(0) }
        }
        let stderr = sdl_child(TEST, CHILD, &[]);
        say(&stderr);
        assert!(stderr.contains("the lists agree"), "{stderr}");
    }

    /// A scaled Wayland screen's size is its own mode's, which SDL lists unscaled, not its whole
    /// points at the density: a 2560 × 1440 screen at 1.25, 1.5 and 1.75, in the points of a
    /// compositor that drops a part of a point and of one that rounds it, and a turned one
    #[test]
    fn a_scaled_screen_is_the_size_of_its_own_mode() {
        // As SDL makes the current mode: the points each way, the density from the widths.
        let read = |own: (u32, u32), points: (i32, i32)| {
            let density = f64::from((f64::from(own.0) / f64::from(points.0)) as f32);
            let current = (
                mode_pixels(points.0, density),
                mode_pixels(points.1, density),
            );
            // Its own mode, then the smaller ones SDL emulates, one of them as wide.
            let listed = vec![own, (own.0, own.1 - 90), (1920, 1080), (1280, 720)];
            (current, screen_pixels(current, density, listed))
        };
        let own = (2560, 1440);
        assert_eq!(read(own, (2048, 1152)), (own, own));
        assert_eq!(read(own, (1706, 960)), ((2560, 1441), own));
        assert_eq!(read(own, (1707, 960)), (own, own));
        assert_eq!(read(own, (1462, 822)), ((2560, 1439), own));
        assert_eq!(read(own, (1463, 823)), (own, own));
        assert_eq!(
            read((1440, 2560), (960, 1706)),
            ((1440, 2559), (1440, 2560))
        );
        assert_eq!(read((3840, 2160), (1829, 1029)).1, (3840, 2160));
    }

    /// Where SDL lists no unscaled mode of the screen's width, or only one of another height, as
    /// where the compositor scales whole pixels alone, and on a screen that is not scaled, the
    /// size is the current mode's
    #[test]
    fn a_screen_whose_own_mode_sdl_does_not_list_is_its_current_mode_s_size() {
        let at = (2560, 1441);
        assert_eq!(screen_pixels(at, 1.5, vec![]), at);
        assert_eq!(screen_pixels(at, 1.5, vec![(1920, 1080)]), at);
        assert_eq!(screen_pixels(at, 1.5, vec![(2560, 1600), (1920, 1080)]), at);
        assert_eq!(screen_pixels(at, 1.5, vec![(3840, 2160), (2560, 1440)]), at);
        assert_eq!(
            screen_pixels((2560, 1440), 1.0, vec![(3840, 2160)]),
            (2560, 1440)
        );
    }

    /// Where the session has neither a Wayland compositor nor an X server, SDL's video does not
    /// start: SDL's own pick there, its KMS/DRM driver, opened a window that stayed empty, read
    /// the host's input devices, and had the UI thread look for events every millisecond
    /// (`crate::winsys`'s module doc)
    #[test]
    fn sdl_s_video_does_not_start_where_the_session_has_no_window_system() {
        assert!(!start_video_through(Choice::NoWindowSystem));
        // SAFETY: asks SDL's state alone, from any thread.
        let started = unsafe { SDL_WasInit(SDL_INIT_VIDEO) };
        assert_eq!(started.0, 0, "SDL's video not started");
    }

    /// The hook reads an X focus event's fields where Xlib lays them out on a 64-bit host
    #[cfg(target_os = "linux")]
    #[test]
    fn the_hook_reads_a_focus_event_where_xlib_lays_it_out() {
        assert_eq!(std::mem::offset_of!(FocusChange, window), 32);
        assert_eq!(std::mem::offset_of!(FocusChange, mode), 40);
        assert_eq!(std::mem::offset_of!(FocusChange, detail), 44);
    }

    /// Only a `FocusOut` in `NotifyGrab` mode, another client's grab, marks the keyboard taken;
    /// every event goes on to SDL
    #[cfg(target_os = "linux")]
    #[test]
    fn another_client_s_grab_marks_the_keyboard_taken() {
        const FOCUS_IN: std::ffi::c_int = 9;
        const NOTIFY_NORMAL: std::ffi::c_int = 0;
        for (kind, mode, taken) in [
            (FOCUS_OUT, NOTIFY_NORMAL, false),
            (FOCUS_IN, NOTIFY_GRAB, false),
            (FOCUS_OUT, NOTIFY_GRAB, true),
        ] {
            // An Xlib `XEvent` is 24 longs.
            let mut event = [0u64; 24];
            let focus = event.as_mut_ptr().cast::<FocusChange>();
            // SAFETY: the buffer is larger than a focus event and aligned as one.
            unsafe {
                (*focus).kind = kind;
                (*focus).mode = mode;
            }
            // SAFETY: an event laid out as Xlib's, alive for the call.
            assert!(unsafe { x11_event(std::ptr::null_mut(), event.as_mut_ptr().cast()) });
            assert_eq!(
                KEYBOARD_TAKEN.swap(false, Ordering::Relaxed),
                taken,
                "type {kind}, mode {mode}"
            );
        }
    }

    /// X11 in a Wayland session is named XWayland, with why: the GPU presents to X11 and not to
    /// Wayland, or SDL took it; otherwise the driver
    /// stands alone
    #[test]
    fn x11_in_a_wayland_session_says_xwayland() {
        assert!(driver_note("x11", true, Choice::Sdls).contains("no fifo-v1"));
        assert!(driver_note("x11", true, Choice::X11).contains("not to the Wayland compositor"));
        assert!(driver_note("x11", true, Choice::Wayland).contains("SDL_VIDEO_DRIVER names it"));
        assert_eq!(driver_note("wayland", true, Choice::Wayland), "");
        assert_eq!(driver_note("x11", false, Choice::Sdls), "");
        assert_eq!(driver_note("x11", false, Choice::X11), "");
        assert_eq!(driver_note("wayland", true, Choice::Sdls), "");
    }

    /// SDL is not told to scale cursors by the screen's content scale: the window gives a
    /// cursor's image in SDL's sizes (`crate::sdl::cursor`), pixels on X11 and Windows, where
    /// SDL 3.4.22's Windows driver would draw it again at the monitor's scale under the hint
    #[test]
    fn sdl_draws_a_cursor_at_the_size_it_is_given() {
        assert!(
            !HINTS
                .iter()
                .any(|&(name, _)| name == c"SDL_MOUSE_DPI_SCALE_CURSORS")
        );
    }

    unsafe extern "C" {
        /// The C library's `exit`, which runs the exit handlers, as QEMU's exit does.
        pub(in crate::native) fn exit(status: i32) -> !;
    }

    /// Writes `line` to standard error at once.
    fn say(line: &str) {
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr(), "{line}");
    }

    /// Queues `job` as [`post`] does, with no UI thread started.
    #[track_caller]
    fn queue(job: impl FnOnce() + Send + 'static) {
        QUEUE.lock().jobs.push_back(Job {
            site: Location::caller(),
            run: Box::new(job),
        });
    }

    /// A job of the UI thread's is a step of the exit gate: the gate's close ahead of the exit,
    /// which a host's quiesce makes (QEMU's at a quit), waits for a window's opening in
    /// progress, and the job queued behind it never runs, the UI thread parked. In a child, as
    /// the close is the process's
    #[test]
    fn a_quit_waits_for_an_opening_in_progress_and_runs_no_job_after_it() {
        use std::sync::atomic::AtomicBool;

        use reims_vgpu_vulkan::core::platform::os::Clock as _;
        use reims_vgpu_vulkan::os::OsClock;

        const TEST: &str = "native::sdl_thread::ui::tests::\
                            a_quit_waits_for_an_opening_in_progress_and_runs_no_job_after_it";
        if std::env::var("RVG_UI_EXIT_CHILD").as_deref() == Ok(TEST) {
            let (began, at_begin) = std::sync::mpsc::channel();
            let (go, at_go) = std::sync::mpsc::channel();
            queue(move || {
                began.send(()).unwrap();
                // Until the short close has answered, then into the long one.
                at_go.recv().unwrap();
                std::thread::sleep(Duration::from_millis(300));
                say("the opening ended");
            });
            let ran = Arc::new(AtomicBool::new(false));
            let after = Arc::clone(&ran);
            queue(move || {
                after.store(true, Ordering::SeqCst);
                say("a job ran after the close");
            });
            std::thread::Builder::new()
                .name("ui".into())
                .spawn(run_jobs)
                .unwrap();
            at_begin.recv().unwrap();
            let clock = OsClock::new();
            let short =
                exit_gate::close_ahead(clock.now_mono().saturating_add(Duration::from_millis(50)));
            say(&format!("a 50 ms deadline answered {short}"));
            go.send(()).unwrap();
            let long =
                exit_gate::close_ahead(clock.now_mono().saturating_add(Duration::from_secs(30)));
            say(&format!("a 30 s deadline answered {long}"));
            // Time for the job behind the opening to run, where it would.
            for _ in 0..500 {
                if ran.load(Ordering::SeqCst) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            // SAFETY: the C library's exit, which never returns.
            unsafe { exit(0) }
        }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", TEST, "--nocapture", "--test-threads=1"])
            .env("RVG_UI_EXIT_CHILD", TEST)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        let at = |line: &str| {
            stderr
                .find(line)
                .unwrap_or_else(|| panic!("no {line:?}: {stderr}"))
        };
        assert!(at("a 50 ms deadline answered false") < at("the opening ended"));
        assert!(at("the opening ended") < at("a 30 s deadline answered true"));
        assert!(!stderr.contains("a job ran after the close"), "{stderr}");
    }

    /// The name of the UI thread a test's child starts ([`serve_offscreen`]), short enough for
    /// Linux to keep whole (15 bytes).
    const OFFSCREEN_UI: &str = "rvg-ui-test";

    /// Starts the UI thread of a test's child on SDL's offscreen driver, which the parent names
    /// ([`offscreen_child`]), or on SDL's own where it names none ([`sdl_child`]), as [`run`] does
    /// but for the choice, and waits for SDL's video to run.
    pub(in crate::native) fn serve_offscreen() {
        QUEUE.lock().phase = Phase::Starting;
        std::thread::Builder::new()
            .name(OFFSCREEN_UI.into())
            .spawn(|| {
                ON_UI.with(|on| on.set(true));
                set_hints();
                serve(start_video_through(Choice::Sdls));
            })
            .unwrap();
        for _ in 0..5000 {
            match QUEUE.lock().phase {
                Phase::Running => return,
                Phase::Failed => panic!("SDL's offscreen video did not start"),
                Phase::Idle | Phase::Starting => {}
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("SDL's offscreen video did not start in 5 s");
    }

    /// Waits for the UI thread to wait for work, with no window open, up to 5 s.
    fn until_waiting() {
        for _ in 0..5000 {
            if QUEUE.lock().waiting {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("the UI thread does not wait for work");
    }

    /// Runs `test` again in a child, with `var` set to its name and SDL's offscreen driver named
    /// (`SDL_VIDEO_DRIVER`): the child's standard error, once it exited with 0.
    fn offscreen_child(test: &str, var: &str) -> String {
        sdl_child(test, var, &[("SDL_VIDEO_DRIVER", "offscreen")])
    }

    /// Runs `test` again in a child, with `var` set to its name and SDL's settings `sdl` in its
    /// environment: the child's standard error, once it exited with 0.
    pub(in crate::native) fn sdl_child(test: &str, var: &str, sdl: &[(&str, &str)]) -> String {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture", "--test-threads=1"])
            .env(var, test)
            .envs(sdl.iter().copied())
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        String::from_utf8_lossy(&out.stderr).into_owned()
    }

    /// The number a child wrote on its standard error after `label`, a line of its own.
    fn figure(stderr: &str, label: &str) -> u128 {
        stderr
            .lines()
            .find_map(|line| line.strip_prefix(label))
            .unwrap_or_else(|| panic!("no {label:?}: {stderr}"))
            .trim()
            .parse()
            .unwrap()
    }

    /// The voluntary context switches of this process's thread `name` so far (Linux's
    /// `/proc/self/task/*/status`): each a wait of the thread's.
    #[cfg(target_os = "linux")]
    fn voluntary_switches(name: &str) -> u64 {
        for task in std::fs::read_dir("/proc/self/task").unwrap() {
            let dir = task.unwrap().path();
            let comm = std::fs::read_to_string(dir.join("comm"));
            if comm.unwrap_or_default().trim() != name {
                continue;
            }
            let status = std::fs::read_to_string(dir.join("status")).unwrap();
            return status
                .lines()
                .find_map(|line| line.strip_prefix("voluntary_ctxt_switches:"))
                .unwrap()
                .trim()
                .parse()
                .unwrap();
        }
        panic!("no thread {name}");
    }

    /// With no window open, the UI thread waits for work, not in SDL, which looks for events every
    /// millisecond while it has no window (the module doc), and runs work posted at once; with a
    /// window open, it waits in SDL and takes SDL's events at once. In a child, on SDL's offscreen
    /// driver, as SDL's video is the process's
    #[test]
    fn with_no_window_open_the_ui_thread_waits_for_work_not_in_sdl() {
        use reims_vgpu_vulkan::core::platform::os::Clock as _;
        use reims_vgpu_vulkan::os::OsClock;

        const TEST: &str = "native::sdl_thread::ui::tests::\
                            with_no_window_open_the_ui_thread_waits_for_work_not_in_sdl";
        const CHILD: &str = "RVG_UI_WAIT_CHILD";
        if std::env::var(CHILD).as_deref() == Ok(TEST) {
            let clock = OsClock::new();
            serve_offscreen();
            std::thread::sleep(Duration::from_millis(100));
            // The thread's waits over half a second with no window open: about one a millisecond
            // in SDL's wait.
            #[cfg(target_os = "linux")]
            {
                let before = voluntary_switches(OFFSCREEN_UI);
                std::thread::sleep(Duration::from_millis(500));
                let waits = voluntary_switches(OFFSCREEN_UI) - before;
                say(&format!("no window, waits in 500 ms: {waits}"));
            }
            // Work posted with no window open.
            let (ran, at_ran) = std::sync::mpsc::channel();
            let posted = clock.now_mono();
            post(move || ran.send(OsClock::new().now_mono()).unwrap());
            let at = at_ran.recv_timeout(Duration::from_secs(5)).unwrap();
            say(&format!(
                "no window, a job ran after us: {}",
                at.saturating_duration_since(posted).as_micros()
            ));
            // A window open: SDL's events are taken at once.
            let (made, at_made) = std::sync::mpsc::channel();
            post(move || {
                let flags = SDL_WINDOW_HIDDEN;
                // SAFETY: SDL's video runs on this thread.
                let window = unsafe { SDL_CreateWindow(c"wait".as_ptr(), 64, 64, flags) };
                made.send(!window.is_null()).unwrap();
            });
            let opened = at_made.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(opened, "a window made");
            std::thread::sleep(Duration::from_millis(100));
            *SCREENS.lock() = None;
            let pushed = clock.now_mono();
            // SAFETY: an all-zero event is a valid one to fill; SDL copies it into its queue,
            // from any thread.
            unsafe {
                let mut event: SDL_Event = std::mem::zeroed();
                event.r#type = SDL_EVENT_DISPLAY_ADDED.0;
                SDL_PushEvent(&mut event);
            }
            let mut screens = SCREENS.lock();
            for _ in 0..500 {
                if screens.is_some() {
                    break;
                }
                SCREENS_TAKEN.wait_for(&mut screens, Duration::from_millis(10));
            }
            assert!(screens.is_some(), "a display event taken");
            let took = clock.now_mono().saturating_duration_since(pushed);
            let us = took.as_micros();
            say(&format!("a window, a display event taken after us: {us}"));
            drop(screens);
            // SAFETY: the C library's exit, which never returns.
            unsafe { exit(0) }
        }
        let stderr = offscreen_child(TEST, CHILD);
        #[cfg(target_os = "linux")]
        {
            let waits = figure(&stderr, "no window, waits in 500 ms: ");
            say(&format!("no window: {waits} waits in 500 ms"));
            assert!(
                waits < 20,
                "{waits} waits in 500 ms with no window open: {stderr}"
            );
        }
        let job = figure(&stderr, "no window, a job ran after us: ");
        say(&format!("no window: a job ran {job} us after its post"));
        assert!(job < 100_000, "a job ran {job} us after its post: {stderr}");
        let event = figure(&stderr, "a window, a display event taken after us: ");
        say(&format!(
            "a window: a display event taken {event} us after its push"
        ));
        assert!(
            event < 100_000,
            "a display event taken {event} us after its push: {stderr}"
        );
    }

    /// Once the desktop ended under an open window, which SDL says by a quit event, the UI thread
    /// waits in SDL no more, whose wait would spin on the dead connection: here, on the offscreen
    /// driver, it looks for events every millisecond instead. The host is told once, the window's
    /// keys go up, and work posted still runs. In a child, as SDL's video is the process's
    #[cfg(target_os = "linux")]
    #[test]
    fn once_the_desktop_ended_the_ui_thread_waits_for_work_not_in_sdl() {
        use crate::handle::{Window, title};
        use crate::sdl::shell;

        const TEST: &str = "native::sdl_thread::ui::tests::\
                            once_the_desktop_ended_the_ui_thread_waits_for_work_not_in_sdl";
        const CHILD: &str = "RVG_UI_DESKTOP_CHILD";
        if std::env::var(CHILD).as_deref() == Ok(TEST) {
            serve_offscreen();
            let config = crate::WindowConfig {
                callbacks: crate::WindowCallbacks {
                    key: Some(Arc::new(|usage, down| {
                        say(&format!("key {usage:#x} {down}"))
                    })),
                    ..crate::WindowCallbacks::default()
                },
                ..crate::WindowConfig::default()
            };
            let window = Window::new(config, 0, title(0));
            let opening = Arc::clone(&window);
            let sdl_id = on_ui(move || {
                // Made with no Vulkan surface: nothing is drawn.
                let none = SDL_WindowFlags(0);
                let opened = super::super::sdl::open_for(&opening, false, &[], none).unwrap();
                // SAFETY: the window SDL just made, on this thread.
                let sdl_id = unsafe { SDL_GetWindowID(opened.sdl) };
                shell::keep(&opening, false, opened);
                sdl_id
            });
            // SAFETY: all-zero events are valid ones to fill; SDL copies them into its queue, from
            // any thread.
            unsafe {
                let mut event: SDL_Event = std::mem::zeroed();
                event.window.r#type = SDL_EVENT_WINDOW_FOCUS_GAINED;
                event.window.windowID = sdl_id;
                SDL_PushEvent(&mut event);
                let mut event: SDL_Event = std::mem::zeroed();
                event.key.r#type = SDL_EVENT_KEY_DOWN;
                event.key.windowID = sdl_id;
                event.key.scancode = SDL_SCANCODE_A;
                event.key.down = true;
                SDL_PushEvent(&mut event);
            }
            let waits = |what: &str| {
                std::thread::sleep(Duration::from_millis(100));
                let before = voluntary_switches(OFFSCREEN_UI);
                std::thread::sleep(Duration::from_millis(500));
                let waits = voluntary_switches(OFFSCREEN_UI) - before;
                say(&format!("{what}, waits in 500 ms: {waits}"));
            };
            waits("a window");
            for _ in 0..2 {
                // SAFETY: as above.
                unsafe {
                    let mut event: SDL_Event = std::mem::zeroed();
                    event.r#type = SDL_EVENT_QUIT.0;
                    SDL_PushEvent(&mut event);
                }
            }
            waits("the desktop ended");
            on_ui(|| say("a job ran after it"));
            // SAFETY: the C library's exit, which never returns.
            unsafe { exit(0) }
        }
        let stderr = offscreen_child(TEST, CHILD);
        let (before, after) = (
            figure(&stderr, "a window, waits in 500 ms: "),
            figure(&stderr, "the desktop ended, waits in 500 ms: "),
        );
        say(&format!("waits in 500 ms: {before}, then {after}"));
        assert!(before > 100, "SDL's own wait: {stderr}");
        assert!(after < 20, "{after} waits in 500 ms: {stderr}");
        assert_eq!(stderr.matches(told::NONE).count(), 1, "{stderr}");
        assert!(stderr.contains(DESKTOP_GONE), "{stderr}");
        let line = |what: &str| stderr.lines().position(|l| l == what);
        assert!(line("key 0x4 true").is_some(), "{stderr}");
        assert!(line("key 0x4 false") > line("key 0x4 true"), "{stderr}");
        assert!(line("a job ran after it").is_some(), "{stderr}");
    }

    /// SDL keeps the host's screen on while the guest plays a video and a window shows it: from
    /// the first decode until the video stops, which the watching thread sees with nothing else to
    /// wake the UI thread, and not while the window is hidden. With no video the screen follows
    /// the host's settings. In a child, on SDL's offscreen driver, as SDL's video is the process's
    #[test]
    fn sdl_keeps_the_screen_on_while_a_video_shows() {
        use sdl3_sys::everything::{
            SDL_EVENT_WINDOW_HIDDEN, SDL_EVENT_WINDOW_SHOWN, SDL_ScreenSaverEnabled,
        };

        use crate::awake;
        use crate::handle::{Window, title};
        use crate::sdl::shell;

        const TEST: &str = "native::sdl_thread::ui::tests::\
                            sdl_keeps_the_screen_on_while_a_video_shows";
        const CHILD: &str = "RVG_UI_AWAKE_CHILD";
        if std::env::var(CHILD).as_deref() == Ok(TEST) {
            serve_offscreen();
            let window = Window::new(crate::WindowConfig::default(), 0, title(0));
            let opening = Arc::clone(&window);
            let sdl_id = on_ui(move || {
                // Made with no Vulkan surface: nothing is drawn.
                let none = SDL_WindowFlags(0);
                let opened = super::super::sdl::open_for(&opening, false, &[], none).unwrap();
                // SAFETY: the window SDL just made, on this thread.
                let sdl_id = unsafe { SDL_GetWindowID(opened.sdl) };
                shell::keep(&opening, false, opened);
                sdl_id
            });
            awake::window_opened();
            let tell = |kind| {
                // SAFETY: an all-zero event is a valid one to fill; SDL copies it into its queue,
                // from any thread.
                unsafe {
                    let mut event: SDL_Event = std::mem::zeroed();
                    event.window.r#type = kind;
                    event.window.windowID = sdl_id;
                    SDL_PushEvent(&mut event);
                }
            };
            // SAFETY: SDL's video runs, on its thread.
            let kept = || !on_ui(|| unsafe { SDL_ScreenSaverEnabled() });
            let shows = || window.surface().is_visible();

            tell(SDL_EVENT_WINDOW_SHOWN);
            until("the window shows", shows);
            assert!(!kept(), "no video");
            awake::decoded_ago(awake::PLAYS_FOR - Duration::from_secs(1));
            until("kept on", kept);
            until("let go as the video stopped", || !kept());
            assert!(shows());
            awake::decoded();
            until("kept on again", kept);
            tell(SDL_EVENT_WINDOW_HIDDEN);
            until("let go as the window hid", || !kept());
            assert!(awake::plays());
            tell(SDL_EVENT_WINDOW_SHOWN);
            until("kept on as the window shows", kept);
            say("each came");
            // SAFETY: the C library's exit, which never returns.
            unsafe { exit(0) }
        }
        let stderr = offscreen_child(TEST, CHILD);
        assert!(stderr.lines().any(|l| l == "each came"), "{stderr}");
    }

    /// With no window open, a look at the host's screens off the UI thread has the thread hand
    /// over SDL's events first, so it sees a change of the screens SDL has at once, as when SDL
    /// looked for events every millisecond, and not at the thread's next look, up to a second
    /// later (the module doc). In a child, on SDL's offscreen driver, as SDL's video is the
    /// process's
    #[test]
    fn with_no_window_open_a_look_at_the_screens_sees_a_change_sdl_has() {
        use reims_vgpu_vulkan::core::platform::os::Clock as _;
        use reims_vgpu_vulkan::os::OsClock;

        const TEST: &str = "native::sdl_thread::ui::tests::\
                            with_no_window_open_a_look_at_the_screens_sees_a_change_sdl_has";
        const CHILD: &str = "RVG_UI_SCREENS_CHILD";
        if std::env::var(CHILD).as_deref() == Ok(TEST) {
            let clock = OsClock::new();
            serve_offscreen();
            until_waiting();
            let first = screens().len();
            say(&format!("the first snapshot's screens: {first}"));
            until_waiting();
            // A snapshot behind SDL's events: no screens, where SDL now has a screen added.
            *SCREENS.lock() = Some(Vec::new());
            // SAFETY: an all-zero event is a valid one to fill; SDL copies it into its queue,
            // from any thread.
            unsafe {
                let mut event: SDL_Event = std::mem::zeroed();
                event.r#type = SDL_EVENT_DISPLAY_ADDED.0;
                SDL_PushEvent(&mut event);
            }
            let asked = clock.now_mono();
            let seen = screens().len();
            let took = clock.now_mono().saturating_duration_since(asked);
            let us = took.as_micros();
            say(&format!("no window, screens after a change: {seen}"));
            say(&format!("no window, screens() answered after us: {us}"));
            // SAFETY: the C library's exit, which never returns.
            unsafe { exit(0) }
        }
        let stderr = offscreen_child(TEST, CHILD);
        let first = figure(&stderr, "the first snapshot's screens: ");
        let seen = figure(&stderr, "no window, screens after a change: ");
        let took = figure(&stderr, "no window, screens() answered after us: ");
        say(&format!(
            "no window: screens() answered {took} us after its call, {seen} screens seen \
             ({first} at the first snapshot)"
        ));
        assert!(first > 0, "SDL's offscreen driver lists a screen: {stderr}");
        assert_eq!(seen, first, "the change SDL has seen: {stderr}");
        assert!(
            took < ASK_WAIT.as_micros(),
            "screens() answered {took} us after its call: {stderr}"
        );
    }

    /// Where SDL's own start of its video fails, the host is told that no window opens, with
    /// SDL's error (`crate::told`), and not later that a window has not opened. In a child, with
    /// SDL told a video driver it does not have, as SDL's video is the process's
    #[test]
    fn where_sdl_s_video_does_not_start_the_host_is_told_no_window_opens() {
        const TEST: &str = "native::sdl_thread::ui::tests::\
                            where_sdl_s_video_does_not_start_the_host_is_told_no_window_opens";
        const CHILD: &str = "RVG_UI_NO_VIDEO_CHILD";
        if std::env::var(CHILD).as_deref() == Ok(TEST) {
            QUEUE.lock().phase = Phase::Starting;
            std::thread::Builder::new()
                .name(OFFSCREEN_UI.into())
                .spawn(|| {
                    ON_UI.with(|on| on.set(true));
                    set_hints();
                    serve(start_video_through(Choice::Sdls));
                })
                .unwrap();
            for _ in 0..5000 {
                if QUEUE.lock().phase == Phase::Failed {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            say(&format!("phase: {:?}", QUEUE.lock().phase));
            say(&format!("a late opening told: {}", told::not_opened(0)));
            // SAFETY: the C library's exit, which never returns.
            unsafe { exit(0) }
        }
        let stderr = sdl_child(TEST, CHILD, &[("SDL_VIDEO_DRIVER", "none-such")]);
        assert!(stderr.contains("phase: Failed"), "{stderr}");
        let line = format!("{}{NO_VIDEO}", told::NONE);
        assert!(stderr.contains(&line), "no {line:?}: {stderr}");
        assert!(stderr.contains("a late opening told: false"), "{stderr}");
        assert!(!stderr.contains("has not opened yet"), "{stderr}");
    }

    /// Where SDL cannot make a window, its opening returns at once, and the host is told so then,
    /// with SDL's error, and not later that the window has not opened (`super::super::render`).
    /// In a child, on SDL's offscreen driver with a Vulkan library that is not there, as SDL's
    /// video is the process's
    #[test]
    fn a_window_sdl_cannot_make_is_told_so_as_its_opening_returns() {
        use crate::handle::{Window, title};

        const TEST: &str = "native::sdl_thread::ui::tests::\
                            a_window_sdl_cannot_make_is_told_so_as_its_opening_returns";
        const CHILD: &str = "RVG_UI_UNMADE_CHILD";
        if std::env::var(CHILD).as_deref() == Ok(TEST) {
            serve_offscreen();
            let window = Window::new(crate::WindowConfig::default(), 0, title(0));
            let (returned, at_return) = std::sync::mpsc::channel();
            let opening = Arc::clone(&window);
            post(move || {
                let opened = super::super::sdl::open(&opening, false, &[]);
                returned.send(opened.is_none()).unwrap();
            });
            let refused = at_return.recv_timeout(Duration::from_secs(5)).unwrap();
            say(&format!("refused: {refused}"));
            let returned = window.surface().opened_within(Duration::ZERO);
            say(&format!("the opening returned: {returned}"));
            // SAFETY: the C library's exit, which never returns.
            unsafe { exit(0) }
        }
        let stderr = sdl_child(
            TEST,
            CHILD,
            &[
                ("SDL_VIDEO_DRIVER", "offscreen"),
                ("SDL_VULKAN_LIBRARY", "/nonexistent/libvulkan.so"),
            ],
        );
        assert!(stderr.contains("refused: true"), "{stderr}");
        let line = format!("{}display 0{}", told::NONE, told::UNMADE);
        assert!(stderr.contains(&line), "no {line:?}: {stderr}");
        assert!(stderr.contains("the opening returned: true"), "{stderr}");
        assert!(!stderr.contains("has not opened yet"), "{stderr}");
    }

    /// Runs `job` on the UI thread and answers what it answered, within 5 s.
    pub(in crate::native) fn on_ui<R: Send + 'static>(
        job: impl FnOnce() -> R + Send + 'static,
    ) -> R {
        on_ui_within(Duration::from_secs(5), job)
    }

    /// Runs `job` on the UI thread and answers what it answered, within `limit`.
    fn on_ui_within<R: Send + 'static>(
        limit: Duration,
        job: impl FnOnce() -> R + Send + 'static,
    ) -> R {
        let (done, at_done) = std::sync::mpsc::channel();
        post(move || {
            let _ = done.send(job());
        });
        at_done.recv_timeout(limit).unwrap()
    }

    /// Waits for `so`, up to 5 s; `what` names it where it does not come.
    pub(in crate::native) fn until(what: &str, so: impl Fn() -> bool) {
        until_or(|| what.into(), so);
    }

    /// As [`until`], with what is told where it does not come taken only then.
    fn until_or(told: impl Fn() -> String, so: impl Fn() -> bool) {
        for _ in 0..5000 {
            if so() {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("not within 5 s: {}", told());
    }

    /// A titled window is on the screen it opens for from its opening, though SDL says nothing of
    /// a window that stays there: a display made before the host's screens were known runs at that
    /// screen's rate from its window's opening, not at 60 Hz. In a child, on SDL's offscreen
    /// driver, as SDL's video is the process's
    #[test]
    fn a_titled_window_opens_on_the_screen_its_display_is_told() {
        use crate::handle::{Window, title};
        use crate::sdl::shell;

        const TEST: &str = "native::sdl_thread::ui::tests::\
                            a_titled_window_opens_on_the_screen_its_display_is_told";
        const CHILD: &str = "RVG_UI_OPENS_CHILD";
        if std::env::var(CHILD).as_deref() == Ok(TEST) {
            serve_offscreen();
            let window = Window::new(crate::WindowConfig::default(), 0, title(0));
            let opening = Arc::clone(&window);
            on_ui(move || {
                // The screens as the opening finds them, one at 144 Hz, listed only after the
                // display was made.
                let mut listed = SCREENS.lock();
                for screen in listed.as_mut().unwrap() {
                    screen.refresh_hz = 144.0;
                }
                drop(listed);
                assert_eq!(opening.screen(), None);
                // Made with no Vulkan surface: nothing is drawn.
                let none = SDL_WindowFlags(0);
                let opened = super::super::sdl::open_for(&opening, false, &[], none).unwrap();
                shell::keep(&opening, false, opened);
                let on = opening.screen().expect("the screen it opens on");
                assert_eq!(on.refresh_hz, 144.0);
                assert_eq!(opening.filled_screen(), None);
                say("on its screen");
            });
            // SAFETY: the C library's exit, which never returns.
            unsafe { exit(0) }
        }
        let stderr = offscreen_child(TEST, CHILD);
        assert!(stderr.contains("on its screen"), "{stderr}");
    }

    /// Whether the test's SDL is taken to list no screen ([`no_screens`]).
    pub(super) static SCREENLESS: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    /// While the host has no screen, as while its last one sleeps with its link dropped, a window
    /// keeps the screen it was told, its rates among it, and its layout, whatever the window system
    /// says of it meanwhile, so its guest is told no other modes; once a screen is back it is told
    /// that one and laid out again, and its display's sink is told that the screen changed. In a
    /// child, on SDL's offscreen driver, as SDL's video is the process's
    #[test]
    fn a_window_keeps_its_screen_and_layout_while_the_host_has_none() {
        use crate::handle::{Window, title};
        use crate::present::{Presenter, VulkanTarget};
        use crate::sdl::shell;

        /// Counts the changes of the window's screen it is told.
        #[derive(Default)]
        struct Sink(AtomicU32);
        impl FrameSink for Sink {
            fn presenter(&self, _target: &dyn VulkanTarget) -> Option<Box<dyn Presenter>> {
                None
            }
            fn screen_changed(&self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        const TEST: &str = "native::sdl_thread::ui::tests::\
                            a_window_keeps_its_screen_and_layout_while_the_host_has_none";
        const CHILD: &str = "RVG_UI_SCREENLESS_CHILD";
        if std::env::var(CHILD).as_deref() == Ok(TEST) {
            serve_offscreen();
            let window = Window::new(crate::WindowConfig::default(), 0, title(0));
            let sink = Arc::new(Sink::default());
            window.give_sink(Arc::clone(&sink) as Arc<dyn FrameSink>);
            let opening = Arc::clone(&window);
            on_ui(move || {
                // Made with no Vulkan surface: nothing is drawn.
                let none = SDL_WindowFlags(0);
                let opened = super::super::sdl::open_for(&opening, false, &[], none).unwrap();
                // Kept as a window that fills its screen.
                shell::keep(&opening, true, opened);
                let id = opening.id();
                let layout = || shell::with_shell(id, |s| s.layout).unwrap();
                // A screen of two rates, which SDL's own does not list.
                let mut told = opening.screen().expect("the screen it opens on");
                told.refresh_hz = 144.0;
                told.rates_hz = vec![144.0, 60.0];
                opening.fills(Some(told.clone()));
                let laid = layout();
                assert_ne!(laid, crate::geometry::Layout::default());
                let told_sink = || sink.0.load(Ordering::Relaxed);
                let before = told_sink();

                SCREENLESS.store(true, Ordering::Relaxed);
                // SAFETY: the window is SDL's, on this thread.
                shell::with_shell(id, |s| unsafe { SDL_SetWindowSize(s.sdl, 640, 400) }).unwrap();
                shell::screens_changed();
                assert_eq!(opening.screen().as_ref(), Some(&told));
                assert_eq!(opening.filled_screen().as_ref(), Some(&told));
                assert_eq!(layout(), laid);
                assert_eq!(told_sink(), before);

                SCREENLESS.store(false, Ordering::Relaxed);
                shell::screens_changed();
                assert_ne!(opening.filled_screen().expect("SDL's screen"), told);
                assert_ne!(layout(), laid);
                assert_eq!(told_sink(), before + 1);
                say("kept, then told");
            });
            // SAFETY: the C library's exit, which never returns.
            unsafe { exit(0) }
        }
        let stderr = offscreen_child(TEST, CHILD);
        assert!(stderr.contains("kept, then told"), "{stderr}");
    }

    /// The full-screen chord takes a titled window into SDL's full screen, where it fills its
    /// screen and its display is told so, as a borderless window's is, and the chord again takes
    /// it back to a titled window of the size it had; the guest gets the chord's Ctrl and Alt, down
    /// and up, and none of its Enters. In a child, on SDL's offscreen driver, as SDL's video is
    /// the process's
    #[test]
    fn the_full_screen_chord_takes_the_window_in_and_out_again() {
        use crate::handle::{Window, title};
        use crate::sdl::shell;

        const TEST: &str = "native::sdl_thread::ui::tests::\
                            the_full_screen_chord_takes_the_window_in_and_out_again";
        const CHILD: &str = "RVG_UI_FULL_SCREEN_CHILD";
        const CTRL: SDL_Scancode = SDL_SCANCODE_LCTRL;
        const ALT: SDL_Scancode = SDL_SCANCODE_LALT;
        const ENTER: SDL_Scancode = SDL_SCANCODE_RETURN;
        if std::env::var(CHILD).as_deref() == Ok(TEST) {
            serve_offscreen();
            let sent = Arc::new(Mutex::new(Vec::new()));
            let keys = Arc::clone(&sent);
            let config = crate::WindowConfig {
                callbacks: crate::WindowCallbacks {
                    key: Some(Arc::new(move |usage, down| keys.lock().push((usage, down)))),
                    ..crate::WindowCallbacks::default()
                },
                ..crate::WindowConfig::default()
            };
            let window = Window::new(config, 0, title(0));
            let opening = Arc::clone(&window);
            let sdl_id = on_ui(move || {
                // Made with no Vulkan surface: nothing is drawn.
                let none = SDL_WindowFlags(0);
                let opened = super::super::sdl::open_for(&opening, false, &[], none).unwrap();
                // SAFETY: the window SDL just made, on this thread.
                let sdl_id = unsafe { SDL_GetWindowID(opened.sdl) };
                shell::keep(&opening, false, opened);
                // SAFETY: an all-zero event is a valid one to fill; SDL copies it into its queue.
                unsafe {
                    let mut event: SDL_Event = std::mem::zeroed();
                    event.window.r#type = SDL_EVENT_WINDOW_FOCUS_GAINED;
                    event.window.windowID = sdl_id;
                    SDL_PushEvent(&mut event);
                }
                sdl_id
            });
            let press = |keys: &'static [(SDL_Scancode, bool)]| {
                on_ui(move || {
                    for &(scancode, down) in keys {
                        // SAFETY: as above.
                        unsafe {
                            let mut event: SDL_Event = std::mem::zeroed();
                            event.key.r#type = if down {
                                SDL_EVENT_KEY_DOWN
                            } else {
                                SDL_EVENT_KEY_UP
                            };
                            event.key.windowID = sdl_id;
                            event.key.scancode = scancode;
                            event.key.down = down;
                            SDL_PushEvent(&mut event);
                        }
                    }
                });
            };
            // Whether SDL has the window full screen, and its size.
            let id = window.id();
            let look = move || {
                on_ui(move || {
                    shell::with_shell(id, |shell| {
                        let (mut w, mut h) = (0, 0);
                        // SAFETY: the window is SDL's, on this thread.
                        let flags = unsafe {
                            SDL_GetWindowSize(shell.sdl, &raw mut w, &raw mut h);
                            SDL_GetWindowFlags(shell.sdl)
                        };
                        ((flags & SDL_WINDOW_FULLSCREEN).0 != 0, (w, h))
                    })
                    .unwrap()
                })
            };
            let (full, titled) = look();
            assert!(!full && window.filled_screen().is_none());

            press(&[(CTRL, true), (ALT, true), (ENTER, true), (ENTER, false)]);
            until("the window fills its screen", || {
                window.filled_screen().is_some()
            });
            let screen = window.filled_screen().unwrap();
            let points = |pixels| i32::try_from(pixels).unwrap();
            let pixels = (points(screen.pixels.0), points(screen.pixels.1));
            assert_eq!(look(), (true, pixels));
            assert_ne!(titled, pixels);

            press(&[(ENTER, true), (ENTER, false), (ALT, false), (CTRL, false)]);
            until("the window fills no screen", || {
                window.filled_screen().is_none()
            });
            assert!(window.screen().is_some(), "it is on one still");
            assert_eq!(look(), (false, titled));
            until("the modifiers' ups", || sent.lock().len() >= 4);
            assert_eq!(
                *sent.lock(),
                [(0xE0, true), (0xE2, true), (0xE2, false), (0xE0, false)]
            );
            // SAFETY: the C library's exit, which never returns.
            unsafe { exit(0) }
        }
        offscreen_child(TEST, CHILD);
    }

    /// A GPU lost under a window that showed a frame is told, once however often the guest asks for
    /// draws after it: one line for what started the VM, the title, and a dialog, whose Keep
    /// Running tells the host nothing. In a child, on SDL's offscreen driver, as SDL's video is
    /// the process's, with a stand-in for zenity, the one program on its path
    #[cfg(target_os = "linux")]
    #[test]
    fn a_gpu_lost_under_a_window_is_told_in_the_log_the_title_and_a_dialog() {
        use std::os::unix::fs::PermissionsExt as _;

        use crate::handle::{DrawnCursor, DrawnOverlay, ImagePlace, Window, title};
        use crate::present::{Drawn, Presenter, VulkanTarget};
        use crate::sdl::shell;

        /// Presents a frame, then says its device is lost.
        struct Losing(Drawn);
        impl Presenter for Losing {
            fn draw(
                &mut self,
                _drawable: (u64, u64),
                _scale: f64,
                _place: ImagePlace,
                _cursor: Option<&DrawnCursor>,
                _overlay: Option<&DrawnOverlay>,
            ) -> Drawn {
                std::mem::replace(&mut self.0, Drawn::Lost)
            }
        }
        /// Makes that presenter.
        struct Sink;
        impl FrameSink for Sink {
            fn presenter(&self, _target: &dyn VulkanTarget) -> Option<Box<dyn Presenter>> {
                Some(Box::new(Losing(Drawn::Presented)))
            }
        }

        const TEST: &str = "native::sdl_thread::ui::tests::\
                            a_gpu_lost_under_a_window_is_told_in_the_log_the_title_and_a_dialog";
        const CHILD: &str = "RVG_UI_GPU_LOST_CHILD";
        if std::env::var(CHILD).as_deref() == Ok(TEST) {
            serve_offscreen();
            let config = crate::WindowConfig {
                callbacks: crate::WindowCallbacks {
                    close: Some(Arc::new(|| say("the host is told"))),
                    ..crate::WindowCallbacks::default()
                },
                ..crate::WindowConfig::default()
            };
            let window = Window::new(config, 0, title(0));
            window.give_sink(Arc::new(Sink));
            let opening = Arc::clone(&window);
            on_ui(move || {
                // Made with no Vulkan surface: the presenter draws nothing.
                let none = SDL_WindowFlags(0);
                let opened = super::super::sdl::open_for(&opening, false, &[], none).unwrap();
                shell::keep(&opening, false, opened);
            });
            super::super::render::start(Arc::clone(&window));
            let id = window.id();
            let read = move || {
                let of = |s: &mut shell::Shell| {
                    // SAFETY: the window is SDL's, on this thread, and its title SDL's to keep.
                    unsafe { CStr::from_ptr(SDL_GetWindowTitle(s.sdl)) }
                        .to_string_lossy()
                        .into_owned()
                };
                on_ui(move || shell::with_shell(id, of).unwrap())
            };
            until("the title says it", || {
                window.surface().request_draw();
                read().contains("the GPU has stopped")
            });
            for _ in 0..200 {
                window.surface().request_draw();
                std::thread::sleep(Duration::from_millis(5));
            }
            // SAFETY: the C library's exit, which never returns.
            unsafe { exit(0) }
        }
        let dir = std::env::temp_dir().join(format!("reims-vgpu-lost-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let zenity = dir.join("zenity");
        std::fs::write(
            &zenity,
            "#!/bin/sh\nif [ \"$1\" = --version ]; then echo 4.0.1; exit 0; fi\n\
             echo \"asked: $8\" >&2\necho 'Keep Running'\nexit 1\n",
        )
        .unwrap();
        std::fs::set_permissions(&zenity, std::fs::Permissions::from_mode(0o755)).unwrap();
        let path = dir.to_str().unwrap();
        let stderr = sdl_child(
            TEST,
            CHILD,
            &[("SDL_VIDEO_DRIVER", "offscreen"), ("PATH", path)],
        );
        std::fs::remove_dir_all(&dir).unwrap();
        let count = |what: &str| stderr.matches(what).count();
        assert_eq!(count(told::SHOWN), 1, "{stderr}");
        assert_eq!(count(told::STOPPED), 1, "{stderr}");
        assert_eq!(count("asked: The GPU has stopped"), 1, "{stderr}");
        assert_eq!(count("the host is told"), 0, "{stderr}");
    }

    /// A window that showed a frame and whose surface then goes, with none to be had for seconds,
    /// shows again by itself, though the guest asks for no draw meanwhile, and the host is told
    /// nothing of it. In a child, on SDL's offscreen driver, as SDL's video is the process's
    #[test]
    fn a_window_whose_surface_goes_for_seconds_shows_again_by_itself() {
        use std::sync::atomic::{AtomicU32, Ordering};

        use crate::handle::{DrawnCursor, DrawnOverlay, ImagePlace, Window, title};
        use crate::present::{Drawn, Presenter, VulkanTarget};
        use crate::sdl::shell;

        /// The frames presented.
        static FRAMES: AtomicU32 = AtomicU32::new(0);
        /// Answers its first draw so, and that its surface is lost after it.
        struct Losing(Drawn);
        impl Presenter for Losing {
            fn draw(
                &mut self,
                _drawable: (u64, u64),
                _scale: f64,
                _place: ImagePlace,
                _cursor: Option<&DrawnCursor>,
                _overlay: Option<&DrawnOverlay>,
            ) -> Drawn {
                let drawn = std::mem::replace(&mut self.0, Drawn::Ended);
                if drawn == Drawn::Presented {
                    FRAMES.fetch_add(1, Ordering::SeqCst);
                }
                drawn
            }
        }
        /// Makes a presenter that presents, then none, then two whose surface is lost, then one
        /// that presents.
        #[derive(Default)]
        struct Sink(AtomicU32);
        impl FrameSink for Sink {
            fn presenter(&self, _target: &dyn VulkanTarget) -> Option<Box<dyn Presenter>> {
                match self.0.fetch_add(1, Ordering::SeqCst) {
                    1 | 2 => None,
                    3 | 4 => Some(Box::new(Losing(Drawn::Ended))),
                    _ => Some(Box::new(Losing(Drawn::Presented))),
                }
            }
        }

        const TEST: &str = "native::sdl_thread::ui::tests::\
                            a_window_whose_surface_goes_for_seconds_shows_again_by_itself";
        const CHILD: &str = "RVG_UI_SURFACE_GONE_CHILD";
        if std::env::var(CHILD).as_deref() == Ok(TEST) {
            serve_offscreen();
            let window = Window::new(crate::WindowConfig::default(), 0, title(0));
            let sink = Arc::new(Sink::default());
            let given = Arc::clone(&sink);
            window.give_sink(given);
            let opening = Arc::clone(&window);
            on_ui(move || {
                // Made with no Vulkan surface: the presenter draws nothing.
                let none = SDL_WindowFlags(0);
                let opened = super::super::sdl::open_for(&opening, false, &[], none).unwrap();
                shell::keep(&opening, false, opened);
            });
            super::super::render::start(Arc::clone(&window));
            until("it shows", || FRAMES.load(Ordering::SeqCst) == 1);
            // The guest's last draw for now, which finds the surface gone.
            window.surface().request_draw();
            until_or(
                || {
                    let asked = sink.0.load(Ordering::SeqCst);
                    let visible = window.surface().is_visible();
                    format!("it shows again; presenters asked for: {asked}, visible: {visible}")
                },
                || FRAMES.load(Ordering::SeqCst) == 2,
            );
            assert_eq!(sink.0.load(Ordering::SeqCst), 6, "the presenters asked for");
            // SAFETY: the C library's exit, which never returns.
            unsafe { exit(0) }
        }
        let stderr = offscreen_child(TEST, CHILD);
        let count = |what: &str| stderr.matches(what).count();
        assert_eq!(count(told::SHOWN), 1, "{stderr}");
        assert_eq!(count(told::STOPPED) + count(told::NONE), 0, "{stderr}");
    }

    /// A VM stopped for want of room on the host's disk is told in the window's title and in the
    /// question drawn in it, whose default has the host run the VM again and whose Turn Off ends it,
    /// and leaves the host its keys until it runs again;
    /// a frame that waits for some seconds is told in the title alone, the keys the host's too;
    /// it comes back each time the VM stops for it, and the title is the window's own once the VM
    /// runs. In a child, on SDL's offscreen driver, as SDL's video is the process's
    #[cfg(target_os = "linux")]
    #[test]
    fn a_full_disk_is_told_in_the_title_and_a_question_that_resumes() {
        use crate::handle::{Window, title};
        use crate::sdl::shell;

        const TEST: &str = "native::sdl_thread::ui::tests::\
                            a_full_disk_is_told_in_the_title_and_a_question_that_resumes";
        const CHILD: &str = "RVG_UI_DISK_FULL_CHILD";
        if std::env::var(CHILD).as_deref() == Ok(TEST) {
            serve_offscreen();
            let told = Arc::new(Mutex::new(Vec::new()));
            let (resumed, closed) = (Arc::clone(&told), Arc::clone(&told));
            let config = crate::WindowConfig {
                callbacks: crate::WindowCallbacks {
                    close: Some(Arc::new(move || closed.lock().push("close"))),
                    resume: Some(Arc::new(move || resumed.lock().push("resume"))),
                    ..crate::WindowCallbacks::default()
                },
                ..crate::WindowConfig::default()
            };
            let window = Window::new(config, 0, title(0));
            let opening = Arc::clone(&window);
            let sdl_id = on_ui(move || {
                // Made with no Vulkan surface: nothing is drawn.
                let none = SDL_WindowFlags(0);
                let opened = super::super::sdl::open_for(&opening, false, &[], none).unwrap();
                // SAFETY: the window SDL just made, on this thread.
                let sdl_id = unsafe { SDL_GetWindowID(opened.sdl) };
                shell::keep(&opening, false, opened);
                sdl_id
            });
            let id = window.id();
            // The window's title, and whether a question is open in it.
            let look = move || {
                on_ui(move || {
                    shell::with_shell(id, |s| {
                        // SAFETY: the window is SDL's, on this thread, and its title SDL's to keep.
                        let title = unsafe { CStr::from_ptr(SDL_GetWindowTitle(s.sdl)) };
                        let title = title.to_string_lossy().into_owned();
                        (title, super::super::sdl::asks(s))
                    })
                    .unwrap()
                })
            };
            let press = |scancode: SDL_Scancode| {
                on_ui(move || {
                    // SAFETY: an all-zero event is a valid one to fill; SDL copies it into its queue.
                    unsafe {
                        let mut event: SDL_Event = std::mem::zeroed();
                        event.key.r#type = SDL_EVENT_KEY_DOWN;
                        event.key.windowID = sdl_id;
                        event.key.scancode = scancode;
                        event.key.down = true;
                        SDL_PushEvent(&mut event);
                    }
                });
            };
            let stops = || {
                crate::vm_disk_full(true);
                super::super::standing_changed(id);
            };
            assert!(!look().1);
            // Asks for the keyboard grab, whether or not the driver has the window hold the keyboard.
            let holds =
                move || on_ui(move || shell::with_shell(id, |s| s.input.holds_keyboard()).unwrap());
            assert!(holds());
            // The window's own and the wait's, with no release chord, as nothing is held.
            let waits = format!("{} - the disk is full, the VM waits", title(0));
            for times in 1..=2 {
                stops();
                until("the question is open", || look().1);
                assert_eq!(look().0, waits);
                assert!(!holds(), "the host's keys are its own");
                press(SDL_SCANCODE_RETURN);
                until("the host resumes", || told.lock().len() == times);
                assert!(!look().1 && !holds());
            }
            crate::vm_disk_full(false);
            super::super::standing_changed(id);
            until("the title is its own", || {
                !look().0.contains("disk is full")
            });
            assert!(!look().1, "a VM that runs asks nothing");
            assert!(holds(), "the guest's again");
            // A frame that waits asks nothing: the title says it, and the host has its keys. The
            // window was never attached, so its own post does nothing.
            for waits in [true, false] {
                window.await_frame(waits);
                super::super::standing_changed(id);
                until("the keys follow", || holds() != waits);
                let (title, asks) = look();
                assert_eq!(title.contains("the next frame is not ready yet"), waits);
                assert!(!asks);
            }
            stops();
            until("the question is open", || look().1);
            press(SDL_SCANCODE_TAB);
            press(SDL_SCANCODE_SPACE);
            until("the host is told", || told.lock().len() == 3);
            assert_eq!(*told.lock(), ["resume", "resume", "close"]);
            // SAFETY: the C library's exit, which never returns.
            unsafe { exit(0) }
        }
        offscreen_child(TEST, CHILD);
    }

    /// With no window open, the host's quit (its quiesce's close of the exit gate, QEMU's at a
    /// quit) is not held by the UI thread's wait for work, which is no step of the gate: the close
    /// answers at once, and work posted after it never runs. SDL sends no quit of its own here
    /// (the module doc). In a child, on SDL's offscreen driver, as the close is the process's
    #[test]
    fn a_quit_with_no_window_open_is_not_held_by_the_ui_thread_s_wait() {
        use std::sync::atomic::AtomicBool;

        use reims_vgpu_vulkan::core::platform::os::Clock as _;
        use reims_vgpu_vulkan::os::OsClock;

        const TEST: &str = "native::sdl_thread::ui::tests::\
                            a_quit_with_no_window_open_is_not_held_by_the_ui_thread_s_wait";
        const CHILD: &str = "RVG_UI_QUIT_CHILD";
        if std::env::var(CHILD).as_deref() == Ok(TEST) {
            let clock = OsClock::new();
            serve_offscreen();
            std::thread::sleep(Duration::from_millis(100));
            let began = clock.now_mono();
            let closed = exit_gate::close_ahead(began.saturating_add(Duration::from_millis(100)));
            let took = clock.now_mono().saturating_duration_since(began);
            say(&format!("the close answered {closed}"));
            say(&format!("the close took us: {}", took.as_micros()));
            let ran = Arc::new(AtomicBool::new(false));
            let after = Arc::clone(&ran);
            post(move || after.store(true, Ordering::SeqCst));
            for _ in 0..300 {
                if ran.load(Ordering::SeqCst) {
                    say("a job ran after the close");
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            // SAFETY: the C library's exit, which never returns.
            unsafe { exit(0) }
        }
        let stderr = offscreen_child(TEST, CHILD);
        assert!(stderr.contains("the close answered true"), "{stderr}");
        let took = figure(&stderr, "the close took us: ");
        assert!(took < 100_000, "the close took {took} us: {stderr}");
        assert!(!stderr.contains("a job ran after the close"), "{stderr}");
    }
}
