//! What the compositor says of the window's presents (`wp_presentation`, version 1): whether each
//! picture reached the screen and when, or was discarded for a later one, for reims-vgpu's record
//! of late frames ([`crate::PresentTimes`], `graphics::late_frames`). In a present mode that shows
//! the newest frame alone nothing else says so. The protocol's tables, and the reads of its clock
//! and times, are the window's plane's too (`super::plane`).
//!
//! **Which commit an ask is for.** An ask counts for the next commit of its surface. The surface is
//! SDL's window's, which the GPU's driver commits as a frame is presented, so the ask is made on
//! the window's render thread right before its `vkQueuePresentKHR`, inside the lock of the
//! presenting queue ([`PresentTimes::ask`]). libwayland-client sends one connection's requests in
//! the order they are made, whichever thread makes them. Mesa's drivers commit inside the call. A
//! driver that commits on a thread of its own would have two asks fall on one commit: the
//! compositor then answers both with one time, which the record counts. A present the driver
//! refuses made no commit: its ask is taken back ([`PresentTimes::take_back`]), as it would count
//! for the next.
//!
//! **It waits for nothing**, as the plane does not: its queue is its own on SDL's display, whose
//! connection SDL's thread reads, and its events are taken at each frame
//! ([`PresentTimes::take`]). The first take asks for the registry's globals; the first after they
//! are listed binds `wp_presentation`, and the asks begin once its clock came. A compositor that
//! lists it not has no ask made ([`PresentTimes::tells`]).
//!
//! **Its answers** are given in the order of the asks, each once all before it are answered. At most
//! [`PRESENTATIONS_MAX`] asks wait: a window that is hidden has none answered.
//!
//! **Its end.** It goes with the presenter that holds it, on the render thread, before SDL's window
//! goes, its proxies destroyed and then its queue.

use std::collections::VecDeque;
use std::ffi::{CStr, c_char, c_int, c_void};

use sdl3_sys::everything::SDL_Window;

use super::feedback::{
    Argument, BIND, DESTROY, GET_REGISTRY, Interface, MARSHAL_DESTROY, Message, NO_TYPES,
    RegistryListener, Table, global_remove, wayland_of,
};
use super::plane::{CallbackListener, Calls, SYNC, calls};
use crate::present::{PresentTimes, Screened};

/// `wp_presentation.feedback`'s opcode.
pub(super) const PRESENT_FEEDBACK: u32 = 1;

/// The version of `wp_presentation` bound: 1, whose `presented` gives all that is read here.
pub(super) const PRESENTATION_VERSION: u32 = 1;

/// The most feedbacks the plane, or the window's presents, keep waiting for their answers: a commit
/// past them asks none, so a compositor that answers none holds no more.
pub(super) const PRESENTATIONS_MAX: usize = 16;

/// `wp_presentation`'s requests.
pub(super) static PRESENTATION_METHODS: Table<[Message; 2]> = Table([
    Message {
        name: c"destroy".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES.0.as_ptr(),
    },
    Message {
        name: c"feedback".as_ptr(),
        signature: c"on".as_ptr(),
        types: PRESENT_FEEDBACK_TYPES.0.as_ptr(),
    },
]);

/// `feedback`'s argument types: the surface (any), and the new feedback.
pub(super) static PRESENT_FEEDBACK_TYPES: Table<[*const Interface; 2]> =
    Table([std::ptr::null(), &raw const PRESENTATION_FEEDBACK.0]);

/// `wp_presentation`'s one event.
pub(super) static PRESENTATION_EVENTS: Table<[Message; 1]> = Table([Message {
    name: c"clock_id".as_ptr(),
    signature: c"u".as_ptr(),
    types: NO_TYPES.0.as_ptr(),
}]);

/// `wp_presentation`.
pub(super) static PRESENTATION: Table<Interface> = Table(Interface {
    name: c"wp_presentation".as_ptr(),
    version: PRESENTATION_VERSION as c_int,
    method_count: 2,
    methods: PRESENTATION_METHODS.0.as_ptr(),
    event_count: 1,
    events: PRESENTATION_EVENTS.0.as_ptr(),
});

/// `wp_presentation_feedback`'s events.
pub(super) static PRESENTATION_FEEDBACK_EVENTS: Table<[Message; 3]> = Table([
    Message {
        name: c"sync_output".as_ptr(),
        signature: c"o".as_ptr(),
        types: NO_TYPES.0.as_ptr(),
    },
    Message {
        name: c"presented".as_ptr(),
        signature: c"uuuuuuu".as_ptr(),
        types: PRESENTED_TYPES.0.as_ptr(),
    },
    Message {
        name: c"discarded".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES.0.as_ptr(),
    },
]);

/// `presented`'s argument types: seven numbers.
pub(super) static PRESENTED_TYPES: Table<[*const Interface; 7]> = Table([std::ptr::null(); 7]);

/// `wp_presentation_feedback`, which has no request.
pub(super) static PRESENTATION_FEEDBACK: Table<Interface> = Table(Interface {
    name: c"wp_presentation_feedback".as_ptr(),
    version: PRESENTATION_VERSION as c_int,
    method_count: 0,
    methods: std::ptr::null(),
    event_count: 3,
    events: PRESENTATION_FEEDBACK_EVENTS.0.as_ptr(),
});

/// `wp_presentation_listener`.
#[repr(C)]
pub(super) struct PresentationListener {
    pub(super) clock_id: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
}

/// `wp_presentation_feedback_listener`.
#[repr(C)]
pub(super) struct PresentedListener {
    pub(super) sync_output: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void),
    pub(super) presented:
        unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, u32, u32, u32, u32, u32),
    pub(super) discarded: unsafe extern "C" fn(*mut c_void, *mut c_void),
}

/// The time `presented` gives, in nanoseconds: its seconds' high and low words, and its
/// nanoseconds.
pub(super) fn presented_at(sec_hi: u32, sec_lo: u32, nsec: u32) -> u64 {
    let seconds = (u64::from(sec_hi) << 32) | u64::from(sec_lo);
    (seconds.saturating_mul(1_000_000_000)).saturating_add(u64::from(nsec))
}

/// The time on `clock`, a `clockid_t` the compositor named, in nanoseconds; `None` where it cannot
/// be read.
pub(super) fn clock_now(clock: u32) -> Option<u64> {
    let id = libc::clockid_t::try_from(clock).ok()?;
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: a timespec of our own, written by the call.
    if unsafe { libc::clock_gettime(id, &mut now) } != 0 {
        return None;
    }
    let (seconds, nanos) = (
        u64::try_from(now.tv_sec).ok()?,
        u64::try_from(now.tv_nsec).ok()?,
    );
    Some(seconds.saturating_mul(1_000_000_000).saturating_add(nanos))
}

/// An ask for a commit's presentation.
struct Ask {
    /// Its feedback; null once answered.
    feedback: *mut c_void,
    /// The picture the commit shows, and when it was asked for, on the presentation clock.
    picture: u64,
    asked: u64,
    /// Its answer, once it came.
    answer: Option<Screened>,
}

/// What the listeners write.
#[derive(Default)]
struct Heard {
    /// `wp_presentation`'s global name, once listed.
    listed: Option<u32>,
    /// The `sync` asked after the registry is done: every global the registry had is listed.
    all: bool,
    /// The compositor's presentation clock (`clock_id`), once it came.
    clock: Option<u32>,
    /// The asks, the oldest first.
    asks: VecDeque<Ask>,
}

impl Heard {
    /// `feedback` is answered: shown at `shown` with a refresh of the output's of that length, or
    /// discarded.
    fn answered(&mut self, feedback: *mut c_void, shown: Option<(u64, u64)>) {
        if let Some(ask) = self.asks.iter_mut().find(|ask| ask.feedback == feedback) {
            ask.feedback = std::ptr::null_mut();
            ask.answer = Some(Screened {
                picture: ask.picture,
                asked: ask.asked,
                shown,
            });
        }
    }

    /// Gives `each` the answers no ask before them waits for.
    fn take(&mut self, each: &mut dyn FnMut(Screened)) {
        while let Some(&Ask {
            answer: Some(answer),
            ..
        }) = self.asks.front()
        {
            self.asks.pop_front();
            each(answer);
        }
    }
}

/// The `Heard` behind a listener's `data`.
///
/// # Safety
///
/// `data` is the window's presents' `Heard`, which outlives its queue's dispatches, and no other
/// reference to it is live during the event.
unsafe fn heard<'a>(data: *mut c_void) -> &'a mut Heard {
    // SAFETY: the caller's.
    unsafe { &mut *data.cast::<Heard>() }
}

/// A global listed: `wp_presentation`'s name kept.
unsafe extern "C" fn global(
    data: *mut c_void,
    _registry: *mut c_void,
    name: u32,
    interface: *const c_char,
    _version: u32,
) {
    // SAFETY: `data` is the `Heard`; `interface` is the event's string.
    let (heard, interface) = unsafe { (heard(data), CStr::from_ptr(interface)) };
    if interface == c"wp_presentation" {
        heard.listed = Some(name);
    }
}

/// The `sync` asked after the registry is done.
unsafe extern "C" fn listed(data: *mut c_void, _callback: *mut c_void, _serial: u32) {
    // SAFETY: `data` is the `Heard`.
    unsafe { heard(data) }.all = true;
}

/// The compositor's presentation clock.
unsafe extern "C" fn clock_id(data: *mut c_void, _presentation: *mut c_void, clock: u32) {
    // SAFETY: `data` is the `Heard`.
    unsafe { heard(data) }.clock = Some(clock);
}

/// The output a commit is presented on: not read.
unsafe extern "C" fn sync_output(_: *mut c_void, _: *mut c_void, _: *mut c_void) {}

/// A commit is presented, at the time given on the presentation clock, `refresh` nanoseconds before
/// the output's next refresh, 0 where the compositor names none.
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn presented(
    data: *mut c_void,
    feedback: *mut c_void,
    sec_hi: u32,
    sec_lo: u32,
    nsec: u32,
    refresh: u32,
    _seq_hi: u32,
    _seq_lo: u32,
    _flags: u32,
) {
    let shown = (presented_at(sec_hi, sec_lo, nsec), u64::from(refresh));
    // SAFETY: `data` is the `Heard`, and `feedback` its proxy, which the event ends.
    unsafe { answered(data, feedback, Some(shown)) };
}

/// A commit is not presented.
unsafe extern "C" fn discarded(data: *mut c_void, feedback: *mut c_void) {
    // SAFETY: as `presented`'s.
    unsafe { answered(data, feedback, None) };
}

/// `feedback` is answered ([`Heard::answered`]), and its proxy destroyed, as the event ends it.
///
/// # Safety
///
/// `data` is the `Heard`, and `feedback` a proxy of its queue whose answer this is, used no more.
unsafe fn answered(data: *mut c_void, feedback: *mut c_void, shown: Option<(u64, u64)>) {
    // SAFETY: the caller's.
    unsafe { heard(data) }.answered(feedback, shown);
    if let Some(client) = calls() {
        // SAFETY: the caller's; `wp_presentation_feedback` has no destructor request.
        unsafe { (client.proxy_destroy)(feedback) };
    }
}

static REGISTRY_LISTENER: RegistryListener = RegistryListener {
    global,
    global_remove,
};
static CALLBACK_LISTENER: CallbackListener = CallbackListener { done: listed };
static PRESENTATION_LISTENER: PresentationListener = PresentationListener { clock_id };
static PRESENTED_LISTENER: PresentedListener = PresentedListener {
    sync_output,
    presented,
    discarded,
};

/// The window's presents' times (the module doc), over a surface of `display`.
struct WaylandTimes {
    client: &'static Calls,
    display: *mut c_void,
    surface: *mut c_void,
    queue: *mut c_void,
    /// The display on the queue, which the registry and the `sync` are made of.
    wrapper: *mut c_void,
    /// Null until they are asked for.
    registry: *mut c_void,
    sync: *mut c_void,
    /// `wp_presentation`; null until it is bound, and where the compositor lists it not.
    presentation: *mut c_void,
    /// The globals were listed and what is listed was bound, or a step failed.
    settled: bool,
    /// What the listeners write, only inside this queue's dispatches ([`WaylandTimes::take`]).
    heard: *mut Heard,
}

// SAFETY: made and used on the window's render thread alone, and dropped there before SDL's window
// goes (the module doc, "Its end"); libwayland-client's proxies may be used from any thread.
unsafe impl Send for WaylandTimes {}

/// The times of the presents over SDL's `window`'s Wayland surface; `None` where the window is not
/// on Wayland, or libwayland-client lacks a call.
///
/// # Safety
///
/// `window` is SDL's live window, which outlives them.
pub(crate) unsafe fn times_of(window: *mut SDL_Window) -> Option<Box<dyn PresentTimes>> {
    // SAFETY: the caller's.
    let (display, surface) = unsafe { wayland_of(window) }?;
    // SAFETY: SDL's display and its window's surface, which outlive the times (the caller's).
    Some(Box::new(unsafe { WaylandTimes::new(display, surface) }?))
}

impl WaylandTimes {
    /// Those over `surface`, nothing asked of the compositor yet.
    ///
    /// # Safety
    ///
    /// `display` is a live connection and `surface` a surface of it, and both outlive them.
    unsafe fn new(display: *mut c_void, surface: *mut c_void) -> Option<WaylandTimes> {
        let client = calls()?;
        // SAFETY: the caller's live display; the wrapper only names the queue.
        let (queue, wrapper) = unsafe {
            let queue = (client.create_queue)(display);
            if queue.is_null() {
                return None;
            }
            let wrapper = (client.create_wrapper)(display);
            if wrapper.is_null() {
                (client.queue_destroy)(queue);
                return None;
            }
            (client.set_queue)(wrapper, queue);
            (queue, wrapper)
        };
        Some(WaylandTimes {
            client,
            display,
            surface,
            queue,
            wrapper,
            registry: std::ptr::null_mut(),
            sync: std::ptr::null_mut(),
            presentation: std::ptr::null_mut(),
            settled: false,
            heard: Box::into_raw(Box::default()),
        })
    }

    /// What the listeners wrote: none runs while the reference lives.
    fn heard(&mut self) -> &mut Heard {
        // SAFETY: an allocation of its own, live until its drop, written only inside `take`'s
        // dispatch.
        unsafe { &mut *self.heard }
    }

    /// `proxy`'s request `opcode` with `args`, making a proxy of `interface` whose events
    /// `listener` takes; null where none was made.
    ///
    /// # Safety
    ///
    /// `proxy` is a live proxy of the queue, `args` are the request's, and `listener` is
    /// `interface`'s.
    unsafe fn make(
        &self,
        proxy: *mut c_void,
        opcode: u32,
        (interface, version): (*const Interface, u32),
        args: &mut [Argument],
        listener: *const c_void,
    ) -> *mut c_void {
        // SAFETY: the caller's; the listeners' data outlives the queue's dispatches.
        unsafe {
            let made =
                (self.client.marshal)(proxy, opcode, interface, version, 0, args.as_mut_ptr());
            if !made.is_null() {
                (self.client.add_listener)(made, listener, self.heard.cast());
            }
            made
        }
    }

    /// Asks for the registry's globals and a `sync` after them, sent with the next frame.
    fn ask_globals(&mut self) {
        let new = || Argument {
            o: std::ptr::null_mut(),
        };
        let client = self.client;
        // SAFETY: the display's wrapper, whose requests these are.
        unsafe {
            let version = (client.proxy_version)(self.wrapper);
            self.registry = self.make(
                self.wrapper,
                GET_REGISTRY,
                (client.registry, version),
                &mut [new()],
                (&raw const REGISTRY_LISTENER).cast(),
            );
            self.sync = self.make(
                self.wrapper,
                SYNC,
                (client.callback, version),
                &mut [new()],
                (&raw const CALLBACK_LISTENER).cast(),
            );
        }
        self.settled = self.registry.is_null() || self.sync.is_null();
    }

    /// Binds `wp_presentation`, all globals listed, where it is among them.
    fn bind(&mut self) {
        self.settled = true;
        let Some(name) = self.heard().listed else {
            return;
        };
        let mut args = [
            Argument { u: name },
            Argument {
                s: PRESENTATION.0.name,
            },
            Argument {
                u: PRESENTATION_VERSION,
            },
            Argument {
                o: std::ptr::null_mut(),
            },
        ];
        // SAFETY: the registry, whose global `name` the compositor listed.
        self.presentation = unsafe {
            self.make(
                self.registry,
                BIND,
                (&raw const PRESENTATION.0, PRESENTATION_VERSION),
                &mut args,
                (&raw const PRESENTATION_LISTENER).cast(),
            )
        };
    }
}

impl PresentTimes for WaylandTimes {
    fn take(&mut self, each: &mut dyn FnMut(Screened)) {
        if self.registry.is_null() {
            if !self.settled {
                self.ask_globals();
            }
            return;
        }
        // SAFETY: the live display and its queue; no reference to `heard` lives.
        unsafe { (self.client.dispatch_queue_pending)(self.display, self.queue) };
        if !self.settled && self.heard().all {
            self.bind();
        }
        self.heard().take(each);
    }

    fn tells(&self) -> Option<bool> {
        self.settled.then_some(!self.presentation.is_null())
    }

    fn ask(&mut self, picture: u64) -> bool {
        let presentation = self.presentation;
        let heard = self.heard();
        if presentation.is_null() || heard.asks.len() >= PRESENTATIONS_MAX {
            return false;
        }
        let Some(asked) = heard.clock.and_then(clock_now) else {
            return false;
        };
        let mut args = [
            Argument { o: self.surface },
            Argument {
                o: std::ptr::null_mut(),
            },
        ];
        // SAFETY: the bound presentation and the window's live surface.
        let feedback = unsafe {
            self.make(
                presentation,
                PRESENT_FEEDBACK,
                (&raw const PRESENTATION_FEEDBACK.0, PRESENTATION_VERSION),
                &mut args,
                (&raw const PRESENTED_LISTENER).cast(),
            )
        };
        if feedback.is_null() {
            return false;
        }
        self.heard().asks.push_back(Ask {
            feedback,
            picture,
            asked,
            answer: None,
        });
        true
    }

    fn take_back(&mut self) {
        if let Some(ask) = self.heard().asks.pop_back()
            && !ask.feedback.is_null()
        {
            // SAFETY: a proxy of the queue's, used no more: its events are dropped as they come.
            unsafe { (self.client.proxy_destroy)(ask.feedback) };
        }
    }
}

impl Drop for WaylandTimes {
    fn drop(&mut self) {
        let asks = std::mem::take(&mut self.heard().asks);
        let client = self.client;
        // SAFETY: every proxy is its own, destroyed once, the queue after them, then what their
        // listeners write.
        unsafe {
            let asked = asks.iter().map(|ask| ask.feedback);
            for proxy in asked.chain([self.sync, self.registry]) {
                if !proxy.is_null() {
                    (client.proxy_destroy)(proxy);
                }
            }
            if !self.presentation.is_null() {
                (client.marshal)(
                    self.presentation,
                    DESTROY,
                    std::ptr::null(),
                    PRESENTATION_VERSION,
                    MARSHAL_DESTROY,
                    std::ptr::null_mut(),
                );
            }
            (client.wrapper_destroy)(self.wrapper);
            (client.queue_destroy)(self.queue);
            drop(Box::from_raw(self.heard));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::plane::tests::{FarEnd, Wire};
    use super::*;

    /// The times over `far`, their registry asked for, and `globals` listed.
    fn listing(far: &mut FarEnd, globals: &[&str]) -> WaylandTimes {
        let surface = far.parent();
        // SAFETY: the far end's live connection and an object of it, which outlive the times.
        let mut times = unsafe { WaylandTimes::new(far.display, surface) }.expect("the calls");
        times.take(&mut |_| panic!("an answer"));
        assert_eq!(times.tells(), None);
        far.flush();
        let asked = [("display", GET_REGISTRY), ("display", SYNC)];
        assert_eq!(far.requests(), asked.map(|(n, o)| (n.to_owned(), o)));
        let (registry, sync) = (far.id("registry"), far.id("sync"));
        for (name, interface) in (1..).zip(globals) {
            far.event(
                registry,
                0,
                &[Wire::U(name), Wire::S(interface), Wire::U(2)],
            );
        }
        far.event(sync, 0, &[Wire::U(1)]);
        far.pump();
        times.take(&mut |_| panic!("an answer"));
        times
    }

    /// The times over `far`, whose compositor's presentation clock is the monotonic one.
    fn telling(far: &mut FarEnd) -> WaylandTimes {
        let mut times = listing(far, &["wl_compositor", "wp_presentation"]);
        assert_eq!(times.tells(), Some(true));
        assert!(!times.ask(1), "no clock yet");
        far.flush();
        assert_eq!(far.requests(), [("registry".to_owned(), BIND)]);
        let clock = u32::try_from(libc::CLOCK_MONOTONIC).expect("a clock");
        far.event(far.id("wp_presentation"), 0, &[Wire::U(clock)]);
        far.pump();
        times.take(&mut |_| panic!("an answer"));
        times
    }

    /// The ids of the feedbacks asked for, in their order.
    fn asked(far: &mut FarEnd) -> Vec<u32> {
        far.flush();
        let requests = far.requests();
        (requests.iter()).for_each(|r| assert_eq!(r, &("wp_presentation".to_owned(), 1)));
        far.asks()
    }

    /// The far end shows `feedback` at `seconds` and 5 ns, a refresh being 16,666,667 ns.
    fn shows(far: &mut FarEnd, feedback: u32, seconds: u32) {
        let args = [0, seconds, 5, 16_666_667, 0, 0, 1].map(Wire::U);
        far.event(feedback, 1, &args);
    }

    /// What was taken: each picture and when it was shown.
    fn taken(times: &mut WaylandTimes) -> Vec<(u64, Option<(u64, u64)>)> {
        let mut taken = Vec::new();
        times.take(&mut |s| taken.push((s.picture, s.shown)));
        taken
    }

    /// Each ask's answer is given once those before it are: a picture shown, with its time and the
    /// refresh the compositor names, or discarded
    #[test]
    fn the_answers_come_in_the_order_of_the_asks() {
        let mut far = FarEnd::new();
        let mut times = telling(&mut far);
        assert!((7..10).all(|picture| times.ask(picture)));
        let asks = asked(&mut far);
        assert_eq!(asks.len(), 3);
        far.event(asks[1], 2, &[]);
        far.pump();
        assert_eq!(taken(&mut times), []);
        shows(&mut far, asks[0], 3);
        far.pump();
        let at = |seconds: u64| Some((seconds * 1_000_000_000 + 5, 16_666_667));
        assert_eq!(taken(&mut times), [(7, at(3)), (8, None)]);
        shows(&mut far, asks[2], 4);
        far.pump();
        assert_eq!(taken(&mut times), [(9, at(4))]);
        drop(times);
        far.flush();
        assert_eq!(far.requests(), [("wp_presentation".to_owned(), DESTROY)]);
    }

    /// An ask whose present made no commit is taken back: what the compositor answers it, for a
    /// later commit, is dropped
    #[test]
    fn a_refused_present_s_ask_is_taken_back() {
        let mut far = FarEnd::new();
        let mut times = telling(&mut far);
        assert!(times.ask(1));
        times.take_back();
        assert!(times.ask(2));
        let asks = asked(&mut far);
        shows(&mut far, asks[0], 3);
        shows(&mut far, asks[1], 3);
        far.pump();
        let pictures: Vec<u64> = taken(&mut times).iter().map(|t| t.0).collect();
        assert_eq!(pictures, [2]);
    }

    /// A compositor that answers nothing, as for a hidden window, is asked [`PRESENTATIONS_MAX`]
    /// times and no more; the times go with asks unanswered
    #[test]
    fn a_compositor_that_answers_nothing_is_asked_no_more() {
        let mut far = FarEnd::new();
        let mut times = telling(&mut far);
        let made = (0..100).filter(|&picture| times.ask(picture)).count();
        assert_eq!(made, PRESENTATIONS_MAX);
        assert_eq!(taken(&mut times), []);
    }

    /// A compositor that lists no `wp_presentation` is asked nothing, and that is told
    #[test]
    fn a_compositor_without_the_protocol_is_asked_nothing() {
        let mut far = FarEnd::new();
        let mut times = listing(&mut far, &["wl_compositor"]);
        assert_eq!(times.tells(), Some(false));
        assert!(!times.ask(1));
        far.flush();
        assert_eq!(far.requests(), []);
    }

    /// The time `presented` gives is its seconds' words and its nanoseconds, and a clock the
    /// compositor names is read where it is one
    #[test]
    fn a_time_is_its_seconds_words_and_its_nanoseconds() {
        assert_eq!(presented_at(1, 2, 3), ((1 << 32) | 2) * 1_000_000_000 + 3);
        assert_eq!(presented_at(u32::MAX, u32::MAX, 5), u64::MAX);
        assert!(clock_now(libc::CLOCK_MONOTONIC as u32).is_some());
        assert_eq!(clock_now(u32::MAX), None);
    }
}
