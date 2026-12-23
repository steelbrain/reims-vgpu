//! A window's render thread, which draws the display's current frame into the window's swapchain
//! when there is something new to show, the [`Surface`] it shares with the window and the UI
//! thread, and what the display's sink gives it ([`FrameSink`](crate::FrameSink)).
//!
//! One thread per window (`reims-vgpu.window`), started when the window attaches. It waits until
//! there is something to draw: a new guest frame, a new layout (the window resized, or moved to a
//! screen of another scale, or the guest set a mode), the window shown again or exposed
//! ([`Surface::set_visible`]), or a change of
//! the guest's cursor where the window draws it ([`Window::drawn_cursor`], which each draw hands
//! the presenter), whose changes alone are drawn at most once a refresh of the window's screen,
//! where they last put it (`crate::pace`). It draws only
//! while the window is shown, once SDL's window and the layout exist, through a presenter the sink
//! makes over the window ([`FrameSink::presenter`](crate::FrameSink::presenter)), which makes the
//! window's Vulkan surface ([`VulkanTarget`]), as `crate::present` says: made at the first draw,
//! tried again after [`RETRY`](crate::present::RETRY) where no image came in time, made again where
//! one ends, and a frame that did not show is drawn again.
//!
//! Over the frame it draws the window's overlay where the window shows one
//! ([`Surface::set_overlay`]: on Linux the question a close asks, `super::question`), and where
//! the window can draw no more ([`Presenting::is_ended`]) it tells the UI thread, once an overlay,
//! that the overlay does not show (`super::sdl::overlay_unshown`). Where its GPU's device was lost
//! after a frame, the UI thread is told that first, once (`super::gpu_lost`).
//!
//! Requests that come while it draws fold into one: it draws the latest frame once more. It
//! copies the sink out of the window's lock before asking it, and holds no lock of the window's
//! while it draws.
//!
//! It ends at the window's end ([`Surface::close`]): it drops its presenter, which destroys the
//! swapchain and the Vulkan surface, and only then posts to the UI thread that SDL's window may go
//! ([`crate::sdl::shell::released`]), so the surface always goes before the window under it.
//! Nothing joins it, and the window's end waits for nothing.
//!
//! **An opening that does not return.** SDL's opening of the window on the UI thread waits for
//! the window system to show it, with no bound of its own: on X11, `X11_ShowWindow` waits for the
//! window manager's `MapNotify` (SDL 3.4.22's `SDL_x11window.c`). KWin on Wayland maps no X window
//! while every screen is off (docs/lessons.md): with a host's one screen off, its
//! session locked and unlocked, XWayland's window was never mapped and the opening never returned
//! (**measured** 2026-12-04, on an RTX 2080 and on the Radeon 780M KWin composites on, potluck
//! m3-max-87109, m3-max-87121 and m3-max-87130), so the UI thread waited to the process's end and
//! the start said nothing. The render thread, which starts before the opening is posted, waits for
//! SDL's window up to `told::OPEN_WAIT` first; where it has not come, it logs so and tells the host
//! (`crate::told`), with both readings, a screen off or a GPU the window system does not show, then
//! waits on as before. Where the host was told that no window opens at all (`crate::told`'s
//! `none`: SDL's video did not start, `super::ui`), no opening is under way, and it says nothing;
//! where SDL could not make the window ([`Surface::unmade`]), the opening has returned, told so
//! (`super::sdl`), and it says nothing either.

use std::sync::Arc;
use std::time::Duration;

use ash::vk;
use reims_vgpu_vulkan::core::platform::os::MonoTime;
use reims_vgpu_vulkan::core::rt::spawn_named;
use reims_vgpu_vulkan::core::sync::{Condvar, Mutex};
use reims_vgpu_vulkan::exit_gate;
use reims_vgpu_vulkan::os::OsThreads;
use sdl3_sys::everything::{SDL_Vulkan_CreateSurface, SDL_Window};

use crate::geometry::Layout;
use crate::handle::{DrawnCursor, DrawnOverlay, Window};
use crate::pace::{CursorPace, DEFAULT_REFRESH};
use crate::present::{Presenting, VulkanTarget};
use crate::told;

/// The render thread's stack: 8 MiB, as the process's main thread has. The render thread's
/// presenter can be the first to ask for the process's device, which the runtime then makes on
/// this thread: at 512 KiB a device's assembly overflowed the stack, a SIGSEGV in the runtime's
/// `assemble` (**measured** 2026-11-13, an RTX 3090's process making a device on a Radeon 780M).
const STACK: usize = 8 << 20;

/// SDL's window, as its render thread holds it: only to make the window's Vulkan surface of it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Target(pub(super) *mut SDL_Window);

// SAFETY: SDL's thread makes and destroys the window, and destroys it only once the render thread
// has let its surface go ([`crate::sdl::shell::released`]); the render thread, the only other one
// the target reaches, only has SDL make the window's Vulkan surface of it ([`Target`]'s
// `create_surface`), while the window lives.
unsafe impl Send for Target {}

impl VulkanTarget for Target {
    /// SDL's surface of the window: SDL looks the instance's commands up through the loader it
    /// opened, the same library as the runtime's, so the instance's own look-up is not needed.
    fn create_surface(
        &self,
        _get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
        instance: vk::Instance,
    ) -> Option<vk::SurfaceKHR> {
        let mut surface = vk::SurfaceKHR::null();
        // SAFETY: the window is SDL's, made with `SDL_WINDOW_VULKAN`, and lives until the render
        // thread has posted its end ([`crate::sdl::shell::released`]); SDL only reads it here.
        let made =
            unsafe { SDL_Vulkan_CreateSurface(self.0, instance, std::ptr::null(), &mut surface) };
        if made {
            Some(surface)
        } else {
            log::warn!(
                target: "reims_vgpu_window",
                "SDL made no Vulkan surface: {}",
                crate::sdl::sdl_error()
            );
            None
        }
    }

    /// The GPU the OS's compositor composites the window on (`super::super::compositor_device`):
    /// on Linux the main device of the dma-buf feedback of SDL's window's Wayland surface, none on
    /// Windows.
    fn compositor_device(&self) -> Option<(u32, u32)> {
        // SAFETY: the window lives while the render thread holds the target (above).
        unsafe { super::super::compositor_device(self.0) }
    }

    /// The plane over SDL's window's Wayland surface (`super::super::direct_plane`), none on X11:
    /// the presenter that holds it is dropped on the render thread before the window's release is
    /// posted ([`run`]), as its Vulkan surface is.
    #[cfg(target_os = "linux")]
    fn direct_plane(&self) -> Option<Box<dyn crate::direct::DirectPlane>> {
        // SAFETY: the window lives while the render thread holds the target (above), and longer
        // than the presenter that holds the plane.
        unsafe { super::super::direct_plane(self.0) }
    }
}

/// What the render thread draws with, shared with the window and the UI thread.
#[derive(Debug, Default)]
pub(crate) struct Surface {
    state: Mutex<SurfaceState>,
    wake: Condvar,
}

/// The surface's state.
#[derive(Debug)]
struct SurfaceState {
    /// SDL's window, once it has opened on the UI thread.
    target: Option<Target>,
    /// Where the drawable and the image are, once the window has laid out.
    layout: Option<Layout>,
    /// Whether the window is shown.
    visible: bool,
    /// Something new to show: a frame, a layout, the window showing again, the overlay.
    dirty: bool,
    /// A change of the guest's cursor where the window draws it, drawn at most once a
    /// [`SurfaceState::refresh`] (`crate::pace`).
    cursor: CursorPace,
    /// A refresh of the window's screen ([`Surface::set_refresh`]).
    refresh: Duration,
    /// The window has ended: the render thread ends.
    closed: bool,
    /// SDL could not make the window: its opening returned with none.
    unmade: bool,
    /// What the window draws over the frame, while it shows one.
    overlay: Option<DrawnOverlay>,
    /// The UI thread was told this overlay does not show.
    unshown_told: bool,
    /// A look of the presenter's is asked now, with no draw ([`Surface::request_look`]); a draw
    /// taken first answers it, as each draw looks too.
    look: bool,
}

impl Default for SurfaceState {
    fn default() -> SurfaceState {
        SurfaceState {
            target: None,
            layout: None,
            visible: false,
            dirty: false,
            cursor: CursorPace::default(),
            refresh: DEFAULT_REFRESH,
            closed: false,
            unmade: false,
            overlay: None,
            unshown_told: false,
            look: false,
        }
    }
}

/// A draw the render thread takes: SDL's window and the layout.
struct Work {
    target: Target,
    layout: Layout,
}

/// What the render thread does next ([`Surface::next`]).
enum Next {
    /// A draw.
    Draw(Work),
    /// A look of the presenter's, its deadline come with no draw ([`Presenting::look`]).
    Look,
}

impl SurfaceState {
    /// The draw to make now, if any: something new, or a change of the cursor's that is due
    /// (`crate::pace`), the window shown, its window and layout there.
    fn take(&mut self) -> Option<Work> {
        let now = super::now();
        if !((self.dirty || self.cursor.is_due(now, self.refresh)) && self.visible) {
            return None;
        }
        let (Some(target), Some(layout)) = (self.target, self.layout) else {
            return None;
        };
        self.dirty = false;
        self.cursor.drawn(now);
        Some(Work { target, layout })
    }

    /// How long to wait for a change of the cursor's to be due, where one waits and would be
    /// drawn then; else none, and only a request wakes the render thread.
    fn cursor_wait(&self) -> Option<Duration> {
        if !(self.visible && self.target.is_some() && self.layout.is_some()) {
            return None;
        }
        self.cursor.wait(super::now(), self.refresh)
    }

    /// How long the render thread waits for a draw, `look` the presenter's next look
    /// ([`wait_for`]).
    fn wait(&self, look: Option<Duration>) -> Option<Duration> {
        wait_for(self.cursor_wait(), look)
    }

    /// The draw to make again after one that had no image in time: the newest, else the same,
    /// while the window is shown. None while it is hidden: the draw waits for it to show, which
    /// asks for one ([`Surface::set_visible`]).
    fn retake(&mut self, work: Work) -> Option<Work> {
        if !self.visible {
            return None;
        }
        Some(self.take().unwrap_or(work))
    }
}

impl Surface {
    /// An empty surface: no window, no layout, not shown.
    pub(crate) fn new() -> Surface {
        Surface::default()
    }

    /// Changes the state with `f` and wakes the render thread.
    fn update(&self, f: impl FnOnce(&mut SurfaceState)) {
        f(&mut self.state.lock());
        self.wake.notify_all();
    }

    /// SDL's window, from the UI thread as the window opens.
    pub(crate) fn set_target(&self, target: Target) {
        self.update(|s| {
            s.target = Some(target);
            s.dirty = true;
        });
    }

    /// The window's layout: a changed one is drawn.
    pub(crate) fn set_layout(&self, layout: Layout) {
        self.update(|s| {
            if s.layout != Some(layout) {
                s.layout = Some(layout);
                s.dirty = true;
            }
        });
    }

    /// Whether the window is shown: nothing is drawn while it is not, and it is drawn again each
    /// time it is told it shows, hidden before or not. The UI thread tells it so at the window's
    /// opening and for a batch of SDL's events whose last show or hide shows it (shown, exposed
    /// or restored: `crate::sdl::shell::batch_over`), never for another event. An exposure of a
    /// window that stayed shown is drawn: on X11 with no compositing manager, a window partly
    /// covered and uncovered must paint the uncovered part again, and nothing else may draw it
    /// while the guest writes nothing; so is a window hidden or minimized and shown again
    /// within one batch, whose hide the surface was never told.
    pub(crate) fn set_visible(&self, visible: bool) {
        self.update(|s| {
            s.dirty |= visible;
            s.visible = visible;
        });
    }

    /// What the window draws over the frame (the module doc), or none: drawn at once.
    #[cfg_attr(
        not(target_os = "linux"),
        expect(dead_code, reason = "only Linux's window draws an overlay")
    )]
    pub(crate) fn set_overlay(&self, overlay: Option<DrawnOverlay>) {
        self.update(|s| {
            s.overlay = overlay;
            s.unshown_told = false;
            s.dirty = true;
        });
    }

    /// The overlay to draw over the frame, if any.
    fn overlay(&self) -> Option<DrawnOverlay> {
        self.state.lock().overlay.clone()
    }

    /// Whether to tell the UI thread the overlay does not show: once an overlay, while there is
    /// one.
    #[cfg_attr(
        not(target_os = "linux"),
        expect(dead_code, reason = "only Linux's window draws an overlay")
    )]
    fn tell_unshown(&self) -> bool {
        let mut state = self.state.lock();
        let tell = state.overlay.is_some() && !state.unshown_told;
        state.unshown_told |= tell;
        tell
    }

    /// The guest presented a frame: it is drawn.
    pub(crate) fn request_draw(&self) {
        self.update(|s| s.dirty = true);
    }

    /// The presenter is to look now, whether or not the window draws ([`crate::Window::look_now`]):
    /// a hidden window, which draws nothing, looks all the same, and one that draws first looks in
    /// that draw.
    pub(crate) fn request_look(&self) {
        self.update(|s| s.look = true);
    }

    /// The guest's cursor changed where the window draws it: drawn at most once a refresh of
    /// the window's screen (`crate::pace`).
    pub(crate) fn request_cursor_draw(&self) {
        self.update(|s| s.cursor.ask());
    }

    /// The window's screen refreshes every `refresh`: the cursor's changes are drawn at most
    /// that often.
    pub(crate) fn set_refresh(&self, refresh: Duration) {
        self.update(|s| s.refresh = refresh);
    }

    /// The window's end: the render thread ends.
    pub(crate) fn close(&self) {
        self.update(|s| s.closed = true);
    }

    /// SDL could not make the window, from the UI thread as the opening returns: the render
    /// thread does not tell the host the window has not opened (the module doc).
    pub(crate) fn unmade(&self) {
        self.update(|s| s.unmade = true);
    }

    /// Waits up to `wait` for SDL's window, which the UI thread hands over once the window has
    /// opened ([`Surface::set_target`]), for SDL's refusal to make it ([`Surface::unmade`]), or
    /// for the window's end: whether one came.
    pub(super) fn opened_within(&self, wait: Duration) -> bool {
        let until = super::now().saturating_add(wait);
        let mut state = self.state.lock();
        loop {
            if state.target.is_some() || state.closed || state.unmade {
                return true;
            }
            let left = until.saturating_duration_since(super::now());
            if left.is_zero() {
                return false;
            }
            self.wake.wait_for(&mut state, left);
        }
    }

    /// Waits for the next draw, or for the presenter's next look `look` from now where it has
    /// one, or for a look asked with no draw ([`Surface::request_look`]); `None` at the window's
    /// end. `retry` asks for the last draw again after its wait, where nothing newer comes first.
    fn next(&self, retry: Option<(Work, Duration)>, look: Option<Duration>) -> Option<Next> {
        let look_at: Option<MonoTime> = look.map(|look| super::now().saturating_add(look));
        let mut state = self.state.lock();
        if let Some((work, wait)) = retry
            && !state.closed
        {
            self.wake.wait_for(&mut state, wait);
            if state.closed {
                return None;
            }
            if let Some(work) = state.retake(work) {
                state.look = false;
                return Some(Next::Draw(work));
            }
        }
        loop {
            if state.closed {
                return None;
            }
            if let Some(work) = state.take() {
                state.look = false;
                return Some(Next::Draw(work));
            }
            let look = look_at.map(|at| at.saturating_duration_since(super::now()));
            if std::mem::take(&mut state.look) || look.is_some_and(|look| look.is_zero()) {
                return Some(Next::Look);
            }
            match state.wait(look) {
                Some(left) => {
                    self.wake.wait_for(&mut state, left);
                }
                None => self.wake.wait(&mut state),
            }
        }
    }
}

/// How long the render thread waits for a draw: until a change of the cursor's is due
/// (`cursor`, [`SurfaceState::cursor_wait`]), or the presenter's next look is (`look`), the
/// sooner; `None`, untimed, where neither is. With no look it is the cursor's wait alone, as it
/// was before looks.
fn wait_for(cursor: Option<Duration>, look: Option<Duration>) -> Option<Duration> {
    match (cursor, look) {
        (Some(cursor), Some(look)) => Some(cursor.min(look)),
        (cursor, look) => cursor.or(look),
    }
}

/// Starts `window`'s render thread.
pub(crate) fn start(window: Arc<Window>) {
    spawn_named(
        &OsThreads::new(),
        "reims-vgpu.window",
        STACK,
        Box::new(()),
        move || run(&window),
    );
}

/// The render thread's body: draws until the window's end, then lets its presenter go and posts
/// the window's release to the UI thread.
fn run(window: &Window) {
    let surface = window.surface();
    // SDL's opening waits, with no bound of its own, for the window system to show the window (on
    // X11, `X11_ShowWindow` for the window manager to map it): the host is told, rather than a
    // start that says nothing, unless it was told no window opens at all, where none is under way
    // (the module doc, "An opening that does not return").
    if !surface.opened_within(told::OPEN_WAIT) && told::not_opened(window.port()) {
        log::warn!(
            target: "reims_vgpu_window",
            "window {:?} has not opened in {} s: the window system has not shown it (on X11 under \
             KWin, not while every screen is off), and SDL's opening still waits for it",
            window.title(),
            told::OPEN_WAIT.as_secs()
        );
    }
    let mut presenting = Presenting::new(window.port());
    let mut retry = None;
    let mut look = None;
    while let Some(next) = surface.next(retry.take(), look) {
        // A frame, or a look, is a step of the exit gate's: the process's exit waits for the
        // step in progress, and the next one parks the thread for good.
        let Some(_step) = exit_gate::step() else {
            exit_gate::stay()
        };
        let work = match next {
            Next::Draw(work) => work,
            Next::Look => {
                look = looked(&mut presenting, surface);
                continue;
            }
        };
        if presenting.needs_presenter() {
            // The sink is copied out of the window's lock: none is held while it answers.
            let Some(sink) = window.sink() else {
                continue;
            };
            presenting.make(
                || sink.presenter(&work.target),
                || work.target.compositor_device(),
            );
        }
        let cursor = window.drawn_cursor();
        let overlay = surface.overlay();
        let again = draw(
            &mut presenting,
            &work.layout,
            cursor.as_ref(),
            overlay.as_ref(),
        );
        retry = again.map(|wait| (work, wait));
        look = looked(&mut presenting, surface);
        if presenting.shown() {
            window.set_shown();
        }
        if presenting.take_loss() {
            super::gpu_lost(window.id());
        }
        #[cfg(target_os = "linux")]
        if presenting.is_ended() && surface.tell_unshown() {
            let id = window.id();
            super::ui::post(move || super::sdl::overlay_unshown(id));
        }
    }
    drop(presenting);
    let id = window.id();
    super::ui::post(move || crate::sdl::shell::released(id));
}

/// Has `presenting` look ([`Presenting::look`]), asking `surface` for a draw where the look asks
/// for a frame of the window's own: when to look again.
fn looked(presenting: &mut Presenting, surface: &Surface) -> Option<Duration> {
    let look = presenting.look();
    if look.redraw {
        surface.request_draw();
    }
    look.wake_in
}

/// Has `presenting` draw the frame into `layout`'s drawable, over its pixels, at the scale the
/// guest is told of its screen ([`Layout::screen_scale`]), with `cursor` and `overlay` over it:
/// how long to wait before the draw is made again with none asked for ([`Presenting::draw`]).
fn draw(
    presenting: &mut Presenting,
    layout: &Layout,
    cursor: Option<&DrawnCursor>,
    overlay: Option<&DrawnOverlay>,
) -> Option<Duration> {
    presenting.draw(
        layout.drawable,
        layout.screen_scale,
        layout.place(),
        cursor,
        overlay,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{self, Insets};
    use crate::handle::ImagePlace;
    use crate::present::{Drawn, Presenter, RETRY};

    /// The process's device is made and let go on a thread of the render thread's own stack, as
    /// the render thread's presenter can ask for it first: the process's first device, so the
    /// runtime makes it on that thread (a device it made already it hands out again, making
    /// nothing). A host with no Vulkan device makes none, and the thread still ends.
    #[test]
    fn a_device_is_made_on_the_render_threads_stack() {
        let (sent, ended) = std::sync::mpsc::channel();
        spawn_named(
            &OsThreads::new(),
            "reims-vgpu.window",
            STACK,
            Box::new(()),
            move || {
                let device = reims_vgpu_vulkan::RtPlatform::new().system_default_device();
                let made = device.is_some();
                drop(device);
                let _ = sent.send(made);
            },
        );
        assert!(
            ended
                .recv_timeout(std::time::Duration::from_secs(120))
                .is_ok(),
            "the thread ends"
        );
    }

    /// A layout for a 100×50 point window at scale 2.
    fn a_layout() -> Layout {
        geometry::layout((100.0, 50.0), 2.0, Insets::default(), Some((1920, 1080)))
    }

    /// A target that names no window, for the state's logic.
    fn a_target() -> Target {
        Target(std::ptr::null_mut())
    }

    /// Nothing is drawn while the window is hidden, and the window is drawn again as it shows
    #[test]
    fn a_hidden_window_is_drawn_when_it_shows() {
        let mut s = SurfaceState {
            target: Some(a_target()),
            layout: Some(a_layout()),
            dirty: true,
            ..SurfaceState::default()
        };
        assert!(s.take().is_none());
        s.visible = true;
        assert!(s.take().is_some());
        assert!(s.take().is_none(), "one draw per request");
    }

    /// Nothing is drawn before SDL's window and the layout
    #[test]
    fn nothing_is_drawn_before_the_window_and_layout() {
        let mut s = SurfaceState {
            visible: true,
            dirty: true,
            ..SurfaceState::default()
        };
        assert!(s.take().is_none());
        s.layout = Some(a_layout());
        assert!(s.take().is_none());
        s.target = Some(a_target());
        assert_eq!(s.take().map(|w| w.layout), Some(a_layout()));
    }

    /// Showing again, a new layout and a new frame each ask for a draw; an unchanged layout does
    /// not; a draw with no image comes again
    #[test]
    fn what_asks_for_a_draw() {
        let surface = Surface::new();
        surface.set_target(a_target());
        surface.set_layout(a_layout());
        surface.set_visible(true);
        assert!(surface.state.lock().take().is_some());
        surface.set_layout(a_layout());
        assert!(surface.state.lock().take().is_none());
        surface.request_draw();
        let Some(Next::Draw(work)) = surface.next(None, None) else {
            panic!("a draw");
        };
        let Some(Next::Draw(again)) = surface.next(Some((work, RETRY)), None) else {
            panic!("the draw again");
        };
        assert_eq!(
            again.layout,
            a_layout(),
            "the draw with no image comes again"
        );
        surface.set_visible(false);
        surface.set_visible(true);
        assert!(surface.state.lock().take().is_some());
        surface.close();
        assert!(surface.next(None, None).is_none());
    }

    /// A surface shown, laid out with `layout` and drawn once, with no draw left to make.
    fn drawn_with(layout: Layout) -> Surface {
        let surface = Surface::new();
        surface.set_target(a_target());
        surface.set_layout(layout);
        surface.set_visible(true);
        assert!(surface.state.lock().take().is_some(), "the first draw");
        assert!(surface.state.lock().take().is_none(), "nothing left");
        surface
    }

    /// A window resized while the guest presents nothing is drawn at its new size: the new
    /// layout alone asks for the draw, with no new frame, as the device asks for none while the
    /// guest's scanout shows and the host's dirty log saw no write
    #[test]
    fn a_resized_layout_asks_a_draw_with_no_new_frame() {
        let surface = drawn_with(a_layout());
        let resized = geometry::layout((200.0, 120.0), 2.0, Insets::default(), Some((1920, 1080)));
        assert_ne!(resized, a_layout());
        surface.set_layout(resized);
        let work = surface.state.lock().take();
        assert_eq!(
            work.map(|w| w.layout),
            Some(resized),
            "drawn at the new size"
        );
        assert!(surface.state.lock().take().is_none(), "once");
    }

    /// A window moved to a screen of another scale while the guest presents nothing is drawn at
    /// that scale: the layout at the new scale alone asks for the draw, with no new frame
    #[test]
    fn a_layout_at_another_scale_asks_a_draw_with_no_new_frame() {
        let surface = drawn_with(a_layout());
        let rescaled = geometry::layout((100.0, 50.0), 1.5, Insets::default(), Some((1920, 1080)));
        assert_ne!(rescaled, a_layout());
        surface.set_layout(rescaled);
        let work = surface.state.lock().take();
        assert_eq!(
            work.map(|w| w.layout),
            Some(rescaled),
            "drawn at the new scale"
        );
        assert!(surface.state.lock().take().is_none(), "once");
    }

    /// A window exposed while it stays shown (`SDL_EVENT_WINDOW_EXPOSED` with no hide before it:
    /// X11 with no compositing manager, where a window partly covered and uncovered must paint
    /// the uncovered part again) is drawn again with no new frame: the window is told it shows
    /// ([`crate::sdl::shell::batch_over`]), and that alone asks for the draw
    #[test]
    fn an_expose_of_a_shown_window_asks_a_draw() {
        let surface = drawn_with(a_layout());
        surface.set_visible(true);
        assert!(
            surface.state.lock().take().is_some(),
            "an expose of a shown window was not drawn"
        );
        assert!(surface.state.lock().take().is_none(), "once");
    }

    /// A presenter keeping the scale each draw is told.
    struct Told(Arc<Mutex<Vec<f64>>>);

    impl Presenter for Told {
        fn draw(
            &mut self,
            _drawable: (u64, u64),
            scale: f64,
            _place: ImagePlace,
            _cursor: Option<&DrawnCursor>,
            _overlay: Option<&DrawnOverlay>,
        ) -> Drawn {
            self.0.lock().push(scale);
            Drawn::Presented
        }
    }

    /// The guest is told the scale of its window's screen, from SDL's display scale of the
    /// window (`os::screen_scale`, faked here) through the layout to the draw: a window whose
    /// sizes are pixels (Windows, X11) on a screen at 150% tells 1.5, not its density of 1 (a
    /// user's report), and one whose sizes are points (Wayland) still tells its density
    #[test]
    fn the_guest_is_told_its_screen_s_scale() {
        let wayland = 3841.0 / 1829.0;
        for (density, display_scale, told) in [(1.0, 1.5_f32, 1.5), (wayland, 2.1, wayland)] {
            let layout = crate::sdl::shell::window_layout(
                (1829.0, 1000.0),
                density,
                Insets::default(),
                Some((2560, 1600)),
                None,
                false,
                |d| crate::sdl::units::pixels_per_point(d, display_scale),
            );
            let surface = Surface::new();
            surface.set_target(a_target());
            surface.set_visible(true);
            surface.set_layout(layout);
            let Some(Next::Draw(work)) = surface.next(None, None) else {
                panic!("a draw");
            };
            let scales = Arc::new(Mutex::new(Vec::new()));
            let mut presenting = Presenting::default();
            presenting.make(|| Some(Box::new(Told(Arc::clone(&scales)))), || None);
            draw(&mut presenting, &work.layout, None, None);
            assert_eq!(*scales.lock(), [told], "{density} pixels a unit");
        }
    }

    /// An overlay set or taken away asks for a draw; the UI thread is told once an overlay that
    /// it does not show, and not where there is none
    #[cfg(target_os = "linux")]
    #[test]
    fn an_overlay_is_drawn_and_told_unshown_once() {
        let surface = Surface::new();
        surface.set_target(a_target());
        surface.set_layout(a_layout());
        surface.set_visible(true);
        assert!(surface.state.lock().take().is_some());
        assert!(!surface.tell_unshown(), "no overlay");
        let overlay = DrawnOverlay {
            image: Arc::new(crate::handle::Glyph::default()),
            at: (1, 2),
        };
        surface.set_overlay(Some(overlay));
        assert!(surface.state.lock().take().is_some(), "drawn");
        assert_eq!(surface.overlay().map(|o| o.at), Some((1, 2)));
        assert!(surface.tell_unshown());
        assert!(!surface.tell_unshown(), "told once");
        surface.set_overlay(surface.overlay());
        assert!(surface.tell_unshown(), "a new overlay is told again");
        surface.set_overlay(None);
        assert!(surface.state.lock().take().is_some(), "drawn without it");
        assert!(surface.overlay().is_none() && !surface.tell_unshown());
    }

    /// The guest's cursor moved on its own several times inside one refresh of the window's
    /// screen (60 Hz, where the window is told no other rate), where the window draws it: one
    /// draw, at the last place, not one a move. A run whose moves took more than half a
    /// refresh (a loaded host) is tried again
    #[test]
    fn guest_cursor_moves_inside_one_refresh_are_drawn_once() {
        const MOVES: u16 = 8;
        for _ in 0..5 {
            let window = Window::new(
                crate::config::WindowConfig::default(),
                0,
                crate::handle::title(0),
            );
            window.cursor_glyph(1, 1, (0, 0), &[255; 4]);
            window.guest_mode(64, 32);
            window.cursor_show(true);
            window.cursor_at((1, 1));
            window.cursor_at((2, 1));
            assert!(
                window.drawn_cursor().is_some(),
                "the guest leads its cursor"
            );
            let surface = window.surface();
            surface.set_target(a_target());
            surface.set_layout(a_layout());
            surface.set_visible(true);
            assert!(surface.state.lock().take().is_some(), "the first draw");
            let start = super::super::now();
            let mut draws = 0;
            for x in 0..MOVES {
                window.cursor_at((10 + x, 1));
                draws += usize::from(surface.state.lock().take().is_some());
            }
            let took = super::super::now().saturating_duration_since(start);
            std::thread::sleep(Duration::from_millis(40));
            draws += usize::from(surface.state.lock().take().is_some());
            if took > Duration::from_millis(8) {
                window.close();
                continue;
            }
            assert_eq!(draws, 1, "{MOVES} moves inside one refresh");
            assert_eq!(
                window.drawn_cursor().map(|c| c.at),
                Some((10 + MOVES - 1, 1)),
                "drawn at the last place"
            );
            assert!(surface.state.lock().take().is_none(), "nothing more");
            window.close();
            return;
        }
        panic!("every run's moves took more than half a refresh");
    }

    /// A draw that had no image in time is not made again while the window is hidden: it is
    /// made once the window shows
    #[test]
    fn a_hidden_window_takes_no_retry() {
        let mut s = SurfaceState {
            target: Some(a_target()),
            layout: Some(a_layout()),
            visible: true,
            dirty: true,
            ..SurfaceState::default()
        };
        let work = s.take().unwrap();
        assert!(s.retake(work).is_some(), "shown, the draw comes again");
        let work = Work {
            target: a_target(),
            layout: a_layout(),
        };
        s.visible = false;
        assert!(s.retake(work).is_none(), "hidden, it does not");
        let surface = Surface::new();
        surface.set_target(a_target());
        surface.set_layout(a_layout());
        surface.set_visible(false);
        surface.set_visible(true);
        assert!(
            surface.state.lock().take().is_some(),
            "shown again, it is drawn"
        );
    }

    /// With no look of the presenter's due, the render thread waits as it did before looks: the
    /// cursor's wait, with no timeout added, so an idle window waits untimed, until a request; a
    /// look only shortens the wait, to its own deadline, and a look that is due comes with no draw
    #[test]
    fn with_no_look_the_render_thread_waits_as_before() {
        let ms = Duration::from_millis;
        for cursor in [None, Some(ms(3)), Some(ms(16))] {
            assert_eq!(wait_for(cursor, None), cursor, "no timeout added");
        }
        assert_eq!(wait_for(None, Some(ms(5))), Some(ms(5)));
        assert_eq!(wait_for(Some(ms(16)), Some(ms(5))), Some(ms(5)));
        assert_eq!(wait_for(Some(ms(3)), Some(ms(5))), Some(ms(3)));
        let surface = drawn_with(a_layout());
        {
            let state = surface.state.lock();
            assert_eq!(state.cursor_wait(), None);
            assert_eq!(state.wait(None), None, "an idle window waits untimed");
        }
        assert!(
            matches!(surface.next(None, Some(Duration::ZERO)), Some(Next::Look)),
            "a look due, no draw"
        );
        surface.request_draw();
        assert!(
            matches!(
                surface.next(None, Some(Duration::ZERO)),
                Some(Next::Draw(_))
            ),
            "a draw first"
        );
    }

    /// A look asked with no draw ([`Surface::request_look`]) comes at once, with no deadline of the
    /// presenter's, and while the window is hidden, which draws nothing: a frame asked then is not
    /// drawn, and the look still comes. Asked with a draw due, it folds into the draw, which looks
    /// too, and does not come again after it
    #[test]
    fn a_look_asked_comes_with_no_draw_and_folds_into_one() {
        let surface = drawn_with(a_layout());
        surface.request_look();
        assert!(
            matches!(surface.next(None, None), Some(Next::Look)),
            "a look asked, with no deadline"
        );
        assert!(!surface.state.lock().look, "asked once, it comes once");

        surface.set_visible(false);
        surface.request_draw();
        surface.request_look();
        assert!(
            matches!(surface.next(None, None), Some(Next::Look)),
            "hidden, the window draws nothing and looks all the same"
        );

        surface.set_visible(true);
        surface.request_look();
        assert!(
            matches!(surface.next(None, None), Some(Next::Draw(_))),
            "a draw due comes first"
        );
        assert!(!surface.state.lock().look, "and answers the look");
    }
}
