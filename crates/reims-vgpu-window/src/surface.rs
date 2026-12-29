//! What a window's render thread draws with, on every OS ([`Surface`]): shared with the window and
//! the OS's UI thread, which say what there is to draw, on which it waits ([`Surface::next`]). `T`
//! is what the OS's side draws on ([`Target`]): the window's `CAMetalLayer` on macOS
//! (`native/macos/render.rs`), SDL's window on Linux and Windows
//! (`native/sdl_thread/render.rs`), where each OS's render thread is.
//!
//! The thread waits until there is something to draw: a new guest frame, a new layout (the window
//! resized, or moved to a screen of another scale, or the guest set a mode), the window showing
//! again, or a change of the guest's cursor where the window draws it
//! ([`crate::Window::drawn_cursor`]), whose changes alone are drawn at most once a refresh of the
//! window's screen, where they last put it (`crate::pace`). It draws only while the window shows,
//! once its target and layout are there. Requests that come while it draws fold into one: it draws
//! the latest frame once more.

use std::time::Duration;

use reims_vgpu_vulkan::core::platform::os::MonoTime;
use reims_vgpu_vulkan::core::sync::{Condvar, Mutex};

use crate::geometry::Layout;
use crate::handle::DrawnOverlay;
use crate::native::now;
use crate::pace::{CursorPace, DEFAULT_REFRESH};

/// What a window's render thread draws on, on one OS.
pub(crate) trait Target: Clone {
    /// Whether a presenter over it may look ([`crate::Presenter::look`]): not on macOS, as a
    /// window's plane is Linux's, under Wayland. A look asked where none may wakes nothing.
    const LOOKS: bool;
}

/// What the render thread draws with, shared with the window and the UI thread.
#[derive(Debug)]
pub(crate) struct Surface<T> {
    state: Mutex<SurfaceState<T>>,
    wake: Condvar,
}

/// The surface's state.
#[derive(Debug)]
struct SurfaceState<T> {
    /// What the window draws on, once it has opened on the UI thread.
    target: Option<T>,
    /// Where the drawable and the image are, once the window has laid out.
    layout: Option<Layout>,
    /// Whether any part of the window shows.
    visible: bool,
    /// It was hidden since the last draw.
    hidden: bool,
    /// Something new to show, but the display's frames: a layout, the window showing again, the
    /// overlay.
    dirty: bool,
    /// How many frames of the display's the window was asked for, and through which of them its
    /// draws showed ([`Surface::frames_drawn`]).
    frames: u64,
    drawn: u64,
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

impl<T> Default for SurfaceState<T> {
    fn default() -> SurfaceState<T> {
        SurfaceState {
            target: None,
            layout: None,
            visible: false,
            hidden: false,
            dirty: false,
            frames: 0,
            drawn: 0,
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

/// A draw the render thread takes: the target, where it asked for it, and the layout.
#[derive(Debug)]
pub(crate) struct Work<T> {
    pub(crate) target: Option<T>,
    pub(crate) layout: Layout,
    /// The window was hidden since the draw before.
    pub(crate) hidden: bool,
}

/// What the render thread does next ([`Surface::next`]).
#[derive(Debug)]
pub(crate) enum Next<T> {
    /// A draw.
    Draw(Work<T>),
    /// A look of the presenter's, its deadline come or asked with no draw
    /// (`Presenting::look`, on the hosts whose presenter has one).
    Look,
}

impl<T: Target> SurfaceState<T> {
    /// The draw to make now, if any: something new, or a change of the cursor's that is due
    /// (`crate::pace`), the window visible, its target and layout there. `want_target` asks for
    /// the target, which the render thread keeps from its first draw on.
    fn take(&mut self, want_target: bool) -> Option<Work<T>> {
        let now = now();
        let new = self.dirty || self.drawn < self.frames;
        if !((new || self.cursor.is_due(now, self.refresh)) && self.visible) {
            return None;
        }
        let (Some(target), Some(layout)) = (&self.target, self.layout) else {
            return None;
        };
        self.dirty = false;
        self.drawn = self.frames;
        self.cursor.drawn(now);
        Some(Work {
            target: want_target.then(|| target.clone()),
            layout,
            hidden: std::mem::take(&mut self.hidden),
        })
    }

    /// How long to wait for a change of the cursor's to be due, where one waits and would be
    /// drawn then; else none, and only a request wakes the render thread.
    fn cursor_wait(&self) -> Option<Duration> {
        if !(self.visible && self.target.is_some() && self.layout.is_some()) {
            return None;
        }
        self.cursor.wait(now(), self.refresh)
    }

    /// How long the render thread waits for a draw, `look` the presenter's next look
    /// ([`wait_for`]).
    fn wait(&self, look: Option<Duration>) -> Option<Duration> {
        wait_for(self.cursor_wait(), look)
    }

    /// The draw to make again after one that had no image in time (`layout`): the newest, else
    /// the same, while the window is visible. None while it is not: the draw waits for it to
    /// show, which asks for one ([`Surface::set_visible`]).
    fn retake(&mut self, want_target: bool, layout: Layout) -> Option<Work<T>> {
        if !self.visible {
            return None;
        }
        Some(self.take(want_target).unwrap_or(Work {
            target: None,
            layout,
            hidden: false,
        }))
    }
}

impl<T: Target> Surface<T> {
    /// An empty surface: no target, no layout, not visible.
    pub(crate) fn new() -> Surface<T> {
        Surface {
            state: Mutex::new(SurfaceState::default()),
            wake: Condvar::new(),
        }
    }

    /// Changes the state with `f` and wakes the render thread.
    fn update(&self, f: impl FnOnce(&mut SurfaceState<T>)) {
        f(&mut self.state.lock());
        self.wake.notify_all();
    }

    /// What the window draws on, from the UI thread as the window opens.
    pub(crate) fn set_target(&self, target: T) {
        self.update(|s| {
            s.target = Some(target);
            s.dirty = true;
        });
    }

    /// The surface's reference to the target, taken back on the UI thread at the window's end, to
    /// be released there.
    #[cfg(target_os = "macos")]
    pub(crate) fn take_target(&self) -> Option<T> {
        self.state.lock().target.take()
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

    /// Whether any part of the window shows: nothing is drawn while none does, and the window is
    /// drawn again when it shows.
    pub(crate) fn set_visible(&self, visible: bool) {
        self.update(|s| {
            s.dirty |= visible && !s.visible;
            s.hidden |= s.visible && !visible;
            s.visible = visible;
        });
    }

    /// Whether any part of the window shows, as it was last told.
    pub(crate) fn is_visible(&self) -> bool {
        self.state.lock().visible
    }

    /// The window has something new to show that is no frame of the display's: it is drawn.
    pub(crate) fn request_draw(&self) {
        self.update(|s| s.dirty = true);
    }

    /// The display has a frame: it is drawn, unless a draw under way shows it
    /// ([`Surface::frames_drawn`]).
    pub(crate) fn request_frame(&self) {
        self.update(|s| s.frames += 1);
    }

    /// How many frames were asked for ([`Surface::request_frame`]).
    pub(crate) fn frames(&self) -> u64 {
        self.state.lock().frames
    }

    /// How many frames asked for no draw showed yet ([`crate::Window::frames_due`]).
    #[cfg(any(test, feature = "testkit"))]
    pub(crate) fn frames_due(&self) -> u64 {
        let state = self.state.lock();
        state.frames.saturating_sub(state.drawn)
    }

    /// The draw under way showed what the display had once `frames` were asked for: they ask for no
    /// draw after it.
    pub(crate) fn frames_drawn(&self, frames: u64) {
        let mut state = self.state.lock();
        state.drawn = state.drawn.max(frames);
    }

    /// The presenter is to look now, whether or not the window draws ([`crate::Window::look_now`]):
    /// a hidden window, which draws nothing, looks all the same, and one that draws first looks in
    /// that draw. Nothing where no presenter looks ([`Target::LOOKS`]).
    pub(crate) fn request_look(&self) {
        if T::LOOKS {
            self.update(|s| s.look = true);
        }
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

    /// A refresh of the window's screen ([`Surface::set_refresh`]).
    pub(crate) fn refresh(&self) -> Duration {
        self.state.lock().refresh
    }

    /// The window's end: the render thread ends.
    pub(crate) fn close(&self) {
        self.update(|s| s.closed = true);
    }

    /// Waits for the next draw, or for the presenter's next look `look` from now where it has
    /// one, or for a look asked with no draw ([`Surface::request_look`]); `None` at the window's
    /// end. `want_target` asks for the target with the draw. `retry` asks for a draw of that layout
    /// again after its wait, where nothing newer comes first.
    pub(crate) fn next(
        &self,
        want_target: bool,
        retry: Option<(Layout, Duration)>,
        look: Option<Duration>,
    ) -> Option<Next<T>> {
        let look_at: Option<MonoTime> = look.map(|look| now().saturating_add(look));
        let mut state = self.state.lock();
        if let Some((layout, wait)) = retry
            && !state.closed
        {
            self.wake.wait_for(&mut state, wait);
            if state.closed {
                return None;
            }
            if let Some(work) = state.retake(want_target, layout) {
                state.look = false;
                return Some(Next::Draw(work));
            }
        }
        loop {
            if state.closed {
                return None;
            }
            if let Some(work) = state.take(want_target) {
                state.look = false;
                return Some(Next::Draw(work));
            }
            let look = look_at.map(|at| at.saturating_duration_since(now()));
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

/// What SDL's windows alone ask of it: an exposure to draw again, an opening the render thread
/// waits for, and on Linux an overlay over the frame.
#[cfg_attr(
    not(target_os = "linux"),
    allow(
        dead_code,
        reason = "SDL's windows ask these, and Linux's alone draws an overlay"
    )
)]
impl<T: Target> Surface<T> {
    /// The window shows, and what it shows is to be drawn again, hidden before or not. The UI
    /// thread says so for a batch of SDL's events whose last show or hide shows it (shown, exposed
    /// or restored: `crate::sdl::shell::batch_over`), never for another event. An exposure of a
    /// window that stayed shown is drawn: on X11 with no compositing manager, a window partly
    /// covered and uncovered must paint the uncovered part again, and nothing else may draw it
    /// while the guest writes nothing; so is a window hidden or minimized and shown again within
    /// one batch, whose hide the surface was never told. macOS keeps a covered window's contents
    /// and AppKit tells only a change of its occlusion: there [`Surface::set_visible`] is enough.
    pub(crate) fn exposed(&self) {
        self.update(|s| {
            s.visible = true;
            s.dirty = true;
        });
    }

    /// What the window draws over the frame (`native/sdl_thread/render.rs`), or none: drawn at
    /// once.
    pub(crate) fn set_overlay(&self, overlay: Option<DrawnOverlay>) {
        self.update(|s| {
            s.overlay = overlay;
            s.unshown_told = false;
            s.dirty = true;
        });
    }

    /// The overlay to draw over the frame, if any.
    pub(crate) fn overlay(&self) -> Option<DrawnOverlay> {
        self.state.lock().overlay.clone()
    }

    /// Whether to tell the UI thread the overlay does not show: once an overlay, while there is
    /// one.
    pub(crate) fn tell_unshown(&self) -> bool {
        let mut state = self.state.lock();
        let tell = state.overlay.is_some() && !state.unshown_told;
        state.unshown_told |= tell;
        tell
    }

    /// SDL could not make the window, from the UI thread as the opening returns: the render
    /// thread does not tell the host the window has not opened (`native/sdl_thread/render.rs`).
    pub(crate) fn unmade(&self) {
        self.update(|s| s.unmade = true);
    }

    /// Waits up to `wait` for the target, which the UI thread hands over once the window has
    /// opened ([`Surface::set_target`]), for SDL's refusal to make it ([`Surface::unmade`]), or
    /// for the window's end: whether one came.
    pub(crate) fn opened_within(&self, wait: Duration) -> bool {
        let until = now().saturating_add(wait);
        let mut state = self.state.lock();
        loop {
            if state.target.is_some() || state.closed || state.unmade {
                return true;
            }
            let left = until.saturating_duration_since(now());
            if left.is_zero() {
                return false;
            }
            self.wake.wait_for(&mut state, left);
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::geometry::{self, Insets};
    use crate::handle::Window;
    use crate::native;
    use crate::present::RETRY;

    /// What a window draws on, for the state's logic.
    #[derive(Clone, Debug)]
    struct Fake;

    impl Target for Fake {
        const LOOKS: bool = true;
    }

    /// The same, where no presenter looks.
    #[derive(Clone, Debug)]
    struct Blind;

    impl Target for Blind {
        const LOOKS: bool = false;
    }

    /// An empty surface.
    fn shared() -> Surface<Fake> {
        Surface::new()
    }

    /// A layout for a 100×50 point window at scale 2.
    fn a_layout() -> Layout {
        geometry::layout((100.0, 50.0), 2.0, Insets::default(), Some((1920, 1080)))
    }

    /// Nothing is drawn while the window is hidden, and the window is drawn again as it shows
    #[test]
    fn a_hidden_window_is_drawn_when_it_shows() {
        let mut s = SurfaceState::<Fake> {
            target: Some(Fake),
            layout: Some(a_layout()),
            dirty: true,
            ..SurfaceState::default()
        };
        assert!(s.take(false).is_none());
        s.visible = true;
        assert!(s.take(false).is_some());
        assert!(s.take(false).is_none(), "one draw per request");
    }

    /// Nothing is drawn before the window's target and layout, and the target comes with a draw
    /// that asks for it
    #[test]
    fn nothing_is_drawn_before_the_window_and_layout() {
        let mut s = SurfaceState::<Fake> {
            visible: true,
            dirty: true,
            ..SurfaceState::default()
        };
        assert!(s.take(false).is_none());
        s.layout = Some(a_layout());
        assert!(s.take(false).is_none());
        s.target = Some(Fake);
        let work = s.take(true).unwrap();
        assert!(work.target.is_some());
        assert_eq!(work.layout, a_layout());
        s.dirty = true;
        assert!(s.take(false).is_some_and(|w| w.target.is_none()));
    }

    /// Showing again, a new layout and a new frame each ask for a draw; an unchanged layout does
    /// not; a draw with no image comes again
    #[test]
    fn what_asks_for_a_draw() {
        let surface = shared();
        surface.set_target(Fake);
        surface.set_layout(a_layout());
        surface.set_visible(true);
        assert!(surface.state.lock().take(false).is_some());
        surface.set_layout(a_layout());
        assert!(surface.state.lock().take(false).is_none());
        surface.request_draw();
        let Some(Next::Draw(work)) = surface.next(false, None, None) else {
            panic!("a draw");
        };
        let Some(Next::Draw(again)) = surface.next(false, Some((work.layout, RETRY)), None) else {
            panic!("the draw again");
        };
        assert_eq!(
            again.layout,
            a_layout(),
            "the draw with no image comes again"
        );
        assert!(!work.hidden && !again.hidden);
        surface.set_visible(false);
        surface.set_visible(true);
        let shown = surface.state.lock().take(false);
        assert!(shown.is_some_and(|work| work.hidden), "it was hidden");
        surface.request_draw();
        let next = surface.state.lock().take(false);
        assert!(next.is_some_and(|work| !work.hidden), "told once");
        surface.close();
        assert!(surface.next(false, None, None).is_none());
    }

    /// A surface shown, laid out with `layout` and drawn once, with no draw left to make.
    fn drawn_with(layout: Layout) -> Surface<Fake> {
        let surface = shared();
        surface.set_target(Fake);
        surface.set_layout(layout);
        surface.set_visible(true);
        assert!(surface.state.lock().take(false).is_some(), "the first draw");
        assert!(surface.state.lock().take(false).is_none(), "nothing left");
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
        let work = surface.state.lock().take(false);
        assert_eq!(
            work.map(|w| w.layout),
            Some(resized),
            "drawn at the new size"
        );
        assert!(surface.state.lock().take(false).is_none(), "once");
    }

    /// A window moved to a screen of another scale while the guest presents nothing is drawn at
    /// that scale: the layout at the new scale alone asks for the draw, with no new frame
    #[test]
    fn a_layout_at_another_scale_asks_a_draw_with_no_new_frame() {
        for scale in [1.0, 1.5] {
            let surface = drawn_with(a_layout());
            let rescaled =
                geometry::layout((100.0, 50.0), scale, Insets::default(), Some((1920, 1080)));
            assert_ne!(rescaled, a_layout());
            surface.set_layout(rescaled);
            let work = surface.state.lock().take(false);
            assert_eq!(
                work.map(|w| w.layout),
                Some(rescaled),
                "drawn at the new scale"
            );
            assert!(surface.state.lock().take(false).is_none(), "once");
        }
    }

    /// A window uncovered while the guest presents nothing is drawn again with no new frame: on
    /// macOS the window server keeps a window's contents, so one partly covered and uncovered
    /// needs no draw, and AppKit tells only a change of its occlusion state (the view's
    /// `occlusion_changed`): a window fully covered and then uncovered is told it shows, and that
    /// alone asks for the draw. Told so again it asks for none
    #[test]
    fn an_uncovered_window_asks_a_draw_with_no_new_frame() {
        let surface = drawn_with(a_layout());
        surface.set_visible(false);
        assert!(
            surface.state.lock().take(false).is_none(),
            "nothing while covered"
        );
        surface.set_visible(true);
        assert!(
            surface.state.lock().take(false).is_some(),
            "an uncovered window was not drawn"
        );
        assert!(surface.state.lock().take(false).is_none(), "once");
        surface.set_visible(true);
        assert!(surface.state.lock().take(false).is_none(), "no change");
    }

    /// A window exposed while it stays shown (`SDL_EVENT_WINDOW_EXPOSED` with no hide before it:
    /// X11 with no compositing manager, where a window partly covered and uncovered must paint
    /// the uncovered part again) is drawn again with no new frame: `crate::sdl::shell::batch_over`
    /// says so, and that alone asks for the draw. A window hidden is shown by it too
    #[test]
    fn an_expose_of_a_shown_window_asks_a_draw() {
        let surface = drawn_with(a_layout());
        surface.exposed();
        assert!(
            surface.state.lock().take(false).is_some(),
            "an expose of a shown window was not drawn"
        );
        assert!(surface.state.lock().take(false).is_none(), "once");
        surface.set_visible(false);
        assert!(!surface.is_visible());
        surface.exposed();
        assert!(surface.is_visible());
        assert!(surface.state.lock().take(false).is_some(), "shown");
    }

    /// An overlay set or taken away asks for a draw; the UI thread is told once an overlay that
    /// it does not show, and not where there is none
    #[test]
    fn an_overlay_is_drawn_and_told_unshown_once() {
        let surface = shared();
        surface.set_target(Fake);
        surface.set_layout(a_layout());
        surface.set_visible(true);
        assert!(surface.state.lock().take(false).is_some());
        assert!(!surface.tell_unshown(), "no overlay");
        let overlay = DrawnOverlay {
            image: Arc::new(crate::handle::Glyph::default()),
            at: (1, 2),
        };
        surface.set_overlay(Some(overlay));
        assert!(surface.state.lock().take(false).is_some(), "drawn");
        assert_eq!(surface.overlay().map(|o| o.at), Some((1, 2)));
        assert!(surface.tell_unshown());
        assert!(!surface.tell_unshown(), "told once");
        surface.set_overlay(surface.overlay());
        assert!(surface.tell_unshown(), "a new overlay is told again");
        surface.set_overlay(None);
        assert!(
            surface.state.lock().take(false).is_some(),
            "drawn without it"
        );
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
            surface.set_target(native::a_target());
            surface.set_layout(a_layout());
            surface.set_visible(true);
            assert!(surface.state.lock().take(false).is_some(), "the first draw");
            let start = now();
            let mut draws = 0;
            for x in 0..MOVES {
                window.cursor_at((10 + x, 1));
                draws += usize::from(surface.state.lock().take(false).is_some());
            }
            let took = now().saturating_duration_since(start);
            std::thread::sleep(Duration::from_millis(40));
            draws += usize::from(surface.state.lock().take(false).is_some());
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
            assert!(surface.state.lock().take(false).is_none(), "nothing more");
            window.close();
            return;
        }
        panic!("every run's moves took more than half a refresh");
    }

    /// A draw that had no image in time comes again, the newest layout first, while the window is
    /// visible, and is not made again while it is hidden: it is made once the window shows
    #[test]
    fn a_hidden_window_takes_no_retry() {
        let mut s = SurfaceState::<Fake> {
            target: Some(Fake),
            layout: Some(a_layout()),
            ..SurfaceState::default()
        };
        assert!(s.retake(false, a_layout()).is_none(), "hidden, it does not");
        s.visible = true;
        let again = s.retake(false, a_layout()).unwrap();
        assert!(again.target.is_none());
        assert_eq!(
            again.layout,
            a_layout(),
            "visible, the same draw comes again"
        );
        let resized = geometry::layout((200.0, 120.0), 2.0, Insets::default(), Some((1920, 1080)));
        s.layout = Some(resized);
        s.dirty = true;
        let again = s.retake(false, a_layout()).unwrap();
        assert_eq!(again.layout, resized, "the newest first");
        let surface = drawn_with(a_layout());
        surface.set_visible(false);
        surface.set_visible(true);
        assert!(
            surface.state.lock().take(false).is_some(),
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
            matches!(
                surface.next(false, None, Some(Duration::ZERO)),
                Some(Next::Look)
            ),
            "a look due, no draw"
        );
        surface.request_draw();
        assert!(
            matches!(
                surface.next(false, None, Some(Duration::ZERO)),
                Some(Next::Draw(_))
            ),
            "a draw first"
        );
    }

    /// A frame asked for while a draw is under way that shows it asks for no draw after that one; a
    /// frame asked for past what the draw showed does, and so does a draw asked for something else
    #[test]
    fn a_frame_the_draw_under_way_shows_is_drawn_once() {
        let surface = drawn_with(a_layout());
        let taken = || surface.state.lock().take(false).is_some();
        surface.request_frame();
        assert!(taken());
        surface.request_frame();
        surface.frames_drawn(surface.frames());
        assert!(!taken(), "drawn twice");

        surface.request_frame();
        assert!(taken());
        let shows = surface.frames();
        surface.request_frame();
        surface.frames_drawn(shows);
        assert!(taken(), "a frame past the draw was lost");

        surface.request_frame();
        assert!(taken());
        surface.request_frame();
        surface.request_draw();
        surface.frames_drawn(surface.frames());
        assert!(taken(), "the other change was lost");
        assert!(!taken());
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
            matches!(surface.next(false, None, None), Some(Next::Look)),
            "a look asked, with no deadline"
        );
        assert!(!surface.state.lock().look, "asked once, it comes once");

        surface.set_visible(false);
        surface.request_draw();
        surface.request_look();
        assert!(
            matches!(surface.next(false, None, None), Some(Next::Look)),
            "hidden, the window draws nothing and looks all the same"
        );

        surface.set_visible(true);
        surface.request_look();
        assert!(
            matches!(surface.next(false, None, None), Some(Next::Draw(_))),
            "a draw due comes first"
        );
        assert!(!surface.state.lock().look, "and answers the look");
    }

    /// Where no presenter looks, a look asked asks for nothing
    #[test]
    fn a_look_asked_where_none_may_is_none() {
        let surface = Surface::<Blind>::new();
        surface.request_look();
        assert!(!surface.state.lock().look);
    }

    /// The render thread waits for the window's opening up to its bound: a target handed over,
    /// SDL's refusal and the window's end each end the wait
    #[test]
    fn an_opening_is_waited_for_up_to_its_bound() {
        assert!(!shared().opened_within(Duration::ZERO), "none came");
        let ends: [fn(&Surface<Fake>); 3] =
            [|s| s.set_target(Fake), Surface::unmade, Surface::close];
        for end in ends {
            let surface = shared();
            end(&surface);
            assert!(surface.opened_within(Duration::from_secs(60)));
        }
    }
}
