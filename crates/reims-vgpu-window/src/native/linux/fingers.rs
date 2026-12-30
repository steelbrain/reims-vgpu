//! Where a touchpad's scrolling is in its gesture, on Wayland. SDL 3.4.22 gives each scroll's
//! distance and leaves out the two events that say so (read from its code,
//! `src/video/wayland/SDL_waylandevents.c`): which device it comes from (`wl_pointer.axis_source`)
//! and that the fingers lifted (`wl_pointer.axis_stop`), which the protocol sends for a client to
//! coast on from.
//!
//! This listens to the seat's pointer beside SDL, on the UI thread: a `wl_seat` and a `wl_pointer`
//! of its own on an event queue of its own on SDL's display, the calls and the interfaces
//! libwayland-client's, as the other readers of SDL's connection here (`super::feedback`,
//! `super::plane`). SDL's thread reads the connection, which queues each event on its proxy's
//! queue, this one's among them; [`take`] hands them to [`Fingers`] and waits for none. Where a
//! step has no answer (SDL is not on Wayland, a call is missing, the seat's version is below 5),
//! nothing is known of fingers here. An X server's scrolling is `super::x11_fingers`'s.
//!
//! What else the compositor tells of the seat's fingers is `super::gestures`', which this binds
//! from its registry and gives the pointer.

use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::OnceLock;

use sdl3_sys::everything::{
    SDL_GetPointerProperty, SDL_GetTicksNS, SDL_GetWindowProperties,
    SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER, SDL_Window,
};

use super::feedback::{
    Argument, BIND, Client, Interface, RegistryListener, client, global_remove, library,
    own_registry,
};
use super::gestures::{Gestures, Side, Told, shell_swipes};

/// The version both are bound at: the first with `axis_source`, `axis_stop` and `frame`, and
/// before 8, which sends other events for a wheel's clicks.
const VERSION: u32 = 5;
/// `wl_seat.get_pointer`'s opcode.
const GET_POINTER: u32 = 0;
/// `wl_seat.capability`'s `pointer`.
const POINTER: u32 = 1;
/// `wl_pointer.axis_source`'s `finger`.
const FINGER: u32 = 1;

/// What the pointer's events say of a touchpad's fingers.
#[derive(Debug, Default)]
pub(crate) struct Fingers {
    /// The frame's axes that scrolled and that stopped, a bit each, and its source.
    moved: u8,
    stopped: u8,
    stopped_at: u32,
    source: Option<u32>,
    /// The axes the fingers scroll in the gesture they are in.
    scrolling: u8,
    /// Whether the last frame that scrolled was the fingers'.
    last: bool,
    /// When they last scrolled, on the compositor's clock, in ms.
    at: u32,
    /// They lifted since it was last asked, so many ms after they last scrolled.
    lifted: Option<u32>,
}

impl Fingers {
    /// `axis_source`.
    fn source(&mut self, source: u32) {
        self.source = Some(source);
    }

    /// `axis`: scrolling on `axis` at `time`.
    fn axis(&mut self, time: u32, axis: u32) {
        self.at = time;
        self.moved |= 1 << (axis & 1);
    }

    /// `axis_stop`: none more on `axis`, at `time`.
    fn stop(&mut self, time: u32, axis: u32) {
        self.stopped |= 1 << (axis & 1);
        self.stopped_at = time;
    }

    /// `frame`: the events since the last one are one.
    fn frame(&mut self) {
        let (moved, stopped) = (
            std::mem::take(&mut self.moved),
            std::mem::take(&mut self.stopped),
        );
        let source = self.source.take();
        if moved != 0 {
            self.last = source == Some(FINGER);
            if self.last {
                self.scrolling |= moved;
                self.lifted = None;
            }
        }
        if self.scrolling != 0 && stopped != 0 {
            self.scrolling &= !stopped;
            if self.scrolling == 0 {
                // A clock that went back says nothing.
                let after = self.stopped_at.wrapping_sub(self.at).cast_signed();
                self.lifted = Some(after.max(0).cast_unsigned());
            }
        }
    }

    /// `leave`: the pointer left the window, or the seat lost it, and no `axis_stop` comes for the
    /// axes scrolling. The window ends the guest's gesture as SDL says the pointer left it.
    fn left(&mut self) {
        *self = Fingers {
            last: self.last,
            at: self.at,
            lifted: self.lifted,
            ..Fingers::default()
        };
    }

    /// Whether the last scroll was the fingers'.
    fn scrolled(&self) -> bool {
        self.last
    }

    /// How many ms after they last scrolled they lifted, where they did since it was last asked.
    fn take_lifted(&mut self) -> Option<u32> {
        std::mem::take(&mut self.lifted)
    }
}

/// `wl_display_dispatch_queue_pending`.
type DispatchQueuePending = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;

/// The calls this makes beyond [`Client`]'s, and the library's interfaces.
struct Calls {
    client: &'static Client,
    dispatch_queue_pending: DispatchQueuePending,
    seat: *const Interface,
    pointer: *const Interface,
}

// SAFETY: function pointers and the library's own interfaces, never written.
unsafe impl Send for Calls {}
// SAFETY: as above.
unsafe impl Sync for Calls {}

/// The calls, looked up once: `None` where the library or any is missing.
fn calls() -> Option<&'static Calls> {
    static CALLS: OnceLock<Option<Calls>> = OnceLock::new();
    CALLS
        .get_or_init(|| {
            let client = client()?;
            let lib = library()?;
            // SAFETY: each symbol is libwayland-client's call or interface of that name, of the C
            // type it is read as here (wayland-client-core.h, wayland-client-protocol.h).
            unsafe {
                Some(Calls {
                    client,
                    dispatch_queue_pending: std::mem::transmute::<
                        *mut c_void,
                        DispatchQueuePending,
                    >(
                        lib.symbol(c"wl_display_dispatch_queue_pending")?
                    ),
                    seat: lib.symbol(c"wl_seat_interface")?.cast(),
                    pointer: lib.symbol(c"wl_pointer_interface")?.cast(),
                })
            }
        })
        .as_ref()
}

/// `wl_seat_listener`, to version 5.
#[repr(C)]
struct SeatListener {
    capabilities: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
    name: unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_char),
}

/// `wl_pointer_listener`, to version 5.
#[repr(C)]
struct PointerListener {
    enter: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *mut c_void, i32, i32),
    leave: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *mut c_void),
    motion: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, i32, i32),
    button: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, u32, u32),
    axis: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, i32),
    frame: unsafe extern "C" fn(*mut c_void, *mut c_void),
    axis_source: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
    axis_stop: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32),
    axis_discrete: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, i32),
}

/// The listener's own objects on SDL's connection, for the process, as SDL's connection is.
struct Listener {
    calls: &'static Calls,
    display: *mut c_void,
    queue: *mut c_void,
    /// The seat's pointer, once it has one. It stays through the seat's losing its pointer: a
    /// pointer it gains again is another one, and this one says no more.
    pointer: *mut c_void,
    fingers: Fingers,
    /// The pointer's gestures, where the compositor lists them, and the window's side of them.
    gestures: Option<*mut Gestures>,
    side: Side,
}

/// A listener not looked for yet, or looked for: `None` where there is none to have.
type Sought = Option<Option<Box<Listener>>>;

thread_local! {
    /// The UI thread's.
    static LISTENER: RefCell<Sought> = const { RefCell::new(None) };
}

/// The listener a callback's `data` is.
///
/// # Safety
///
/// `data` is a listener's own, on the thread that dispatches its queue, which holds no other
/// reference to it while it does ([`take`]).
unsafe fn listener<'a>(data: *mut c_void) -> &'a mut Listener {
    // SAFETY: the caller's.
    unsafe { &mut *data.cast::<Listener>() }
}

/// A global listed: a seat is bound, and the first to have a pointer is the one listened to; so are
/// its gestures.
unsafe extern "C" fn global(
    data: *mut c_void,
    registry: *mut c_void,
    name: u32,
    interface: *const c_char,
    version: u32,
) {
    // SAFETY: `data` is the listener's ([`listener`]), `interface` the event's string, and the
    // seat's proxy is on the registry's queue, the listener's.
    unsafe {
        let this = listener(data);
        if CStr::from_ptr(interface) == c"zwp_pointer_gestures_v1" && this.gestures.is_none() {
            let client = this.calls.client;
            this.gestures = Gestures::bind(client, registry, name, version, this.side);
            if let (Some(gestures), false) = (this.gestures, this.pointer.is_null()) {
                Gestures::listen(gestures, this.pointer);
            }
            return;
        }
        if version < VERSION || CStr::from_ptr(interface) != c"wl_seat" {
            return;
        }
        let mut args = [
            Argument { u: name },
            Argument { s: interface },
            Argument { u: VERSION },
            Argument {
                o: std::ptr::null_mut(),
            },
        ];
        let client = this.calls.client;
        let seat = (client.marshal)(
            registry,
            BIND,
            this.calls.seat,
            VERSION,
            0,
            args.as_mut_ptr(),
        );
        if !seat.is_null() {
            (client.add_listener)(seat, (&raw const SEAT_LISTENER).cast(), data);
        }
    }
}

/// The seat has a pointer, or has none any more.
unsafe extern "C" fn capabilities(data: *mut c_void, seat: *mut c_void, capabilities: u32) {
    // SAFETY: as `global`'s; the seat is live.
    unsafe {
        let this = listener(data);
        if capabilities & POINTER == 0 {
            this.pointer = std::ptr::null_mut();
            this.fingers.left();
            return;
        }
        if !this.pointer.is_null() {
            return;
        }
        let client = this.calls.client;
        let mut args = [Argument {
            o: std::ptr::null_mut(),
        }];
        this.pointer = (client.marshal)(
            seat,
            GET_POINTER,
            this.calls.pointer,
            VERSION,
            0,
            args.as_mut_ptr(),
        );
        if !this.pointer.is_null() {
            (client.add_listener)(this.pointer, (&raw const POINTER_LISTENER).cast(), data);
            if let Some(gestures) = this.gestures {
                Gestures::listen(gestures, this.pointer);
            }
        }
    }
}

unsafe extern "C" fn seat_name(_data: *mut c_void, _seat: *mut c_void, _name: *const c_char) {}

unsafe extern "C" fn enter(
    _data: *mut c_void,
    _pointer: *mut c_void,
    _serial: u32,
    _surface: *mut c_void,
    _x: i32,
    _y: i32,
) {
}

unsafe extern "C" fn leave(
    data: *mut c_void,
    _pointer: *mut c_void,
    _serial: u32,
    _surface: *mut c_void,
) {
    // SAFETY: `data` is the listener's ([`listener`]).
    unsafe { listener(data) }.fingers.left();
}

unsafe extern "C" fn motion(
    _data: *mut c_void,
    _pointer: *mut c_void,
    _time: u32,
    _x: i32,
    _y: i32,
) {
}

unsafe extern "C" fn button(
    _data: *mut c_void,
    _pointer: *mut c_void,
    _serial: u32,
    _time: u32,
    _button: u32,
    _state: u32,
) {
}

unsafe extern "C" fn axis(
    data: *mut c_void,
    _pointer: *mut c_void,
    time: u32,
    axis: u32,
    _value: i32,
) {
    // SAFETY: `data` is the listener's ([`listener`]).
    unsafe { listener(data) }.fingers.axis(time, axis);
}

unsafe extern "C" fn frame(data: *mut c_void, _pointer: *mut c_void) {
    // SAFETY: `data` is the listener's ([`listener`]).
    unsafe { listener(data) }.fingers.frame();
}

unsafe extern "C" fn axis_source(data: *mut c_void, _pointer: *mut c_void, source: u32) {
    // SAFETY: `data` is the listener's ([`listener`]).
    unsafe { listener(data) }.fingers.source(source);
}

unsafe extern "C" fn axis_stop(data: *mut c_void, _pointer: *mut c_void, time: u32, axis: u32) {
    // SAFETY: `data` is the listener's ([`listener`]).
    unsafe { listener(data) }.fingers.stop(time, axis);
}

unsafe extern "C" fn axis_discrete(
    _data: *mut c_void,
    _pointer: *mut c_void,
    _axis: u32,
    _discrete: i32,
) {
}

static REGISTRY_LISTENER: RegistryListener = RegistryListener {
    global,
    global_remove,
};

static SEAT_LISTENER: SeatListener = SeatListener {
    capabilities,
    name: seat_name,
};

static POINTER_LISTENER: PointerListener = PointerListener {
    enter,
    leave,
    motion,
    button,
    axis,
    frame,
    axis_source,
    axis_stop,
    axis_discrete,
};

/// Listens to the seat's pointer on `window`'s connection, for the process, the first time it is
/// asked for a window on Wayland. On the UI thread.
///
/// # Safety
///
/// `window` is SDL's live window.
pub(crate) unsafe fn listen(window: *mut SDL_Window) {
    LISTENER.with(|kept| {
        let mut kept = kept.borrow_mut();
        if kept.is_none() {
            // SAFETY: the caller's.
            *kept = Some(unsafe { start(window) });
        }
    });
}

/// [`listen`]'s listener: `None` where a step has no answer.
///
/// # Safety
///
/// As [`listen`]'s.
unsafe fn start(window: *mut SDL_Window) -> Option<Box<Listener>> {
    // SAFETY: SDL's live window; its properties are read only.
    let display = unsafe {
        SDL_GetPointerProperty(
            SDL_GetWindowProperties(window),
            SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER,
            std::ptr::null_mut(),
        )
    };
    if display.is_null() {
        return None;
    }
    // SAFETY: SDL's live display. The two round trips, of the listener's queue alone, bring the seat,
    // then its pointer.
    unsafe {
        let desktop = std::env::var("XDG_CURRENT_DESKTOP").unwrap_or_default();
        let side = Side {
            pass: super::super::sdl_thread::make_a_pass,
            now: || SDL_GetTicksNS(),
            shell_swipes: shell_swipes(&desktop),
        };
        let this = made(display, side)?;
        for _ in 0..2 {
            (this.calls.client.roundtrip_queue)(display, this.queue);
        }
        log::info!("{}", heard_of(&this));
        Some(this)
    }
}

/// The log's line of what the compositor of `this` tells the window of a touchpad, once a process.
fn heard_of(this: &Listener) -> String {
    let gestures = match this.gestures {
        None => "no gesture but scrolling".to_owned(),
        // SAFETY: it lives as long as the process, and only this thread refers to it.
        Some(gestures) => unsafe { &*gestures }.heard_of(),
    };
    format!("the compositor's touchpad gestures: {gestures}")
}

/// A listener on `display`, its registry asked for and nothing read yet, whose gestures are
/// told to `side`: `None` where a step has no answer.
///
/// # Safety
///
/// `display` is a live connection.
unsafe fn made(display: *mut c_void, side: Side) -> Option<Box<Listener>> {
    let calls = calls()?;
    let client = calls.client;
    // SAFETY: the caller's connection, with an event queue and proxies of this listener's own; the
    // listener they are given stays where it is, boxed, for as long as they are dispatched.
    unsafe {
        let (queue, registry) = own_registry(client, display)?;
        let mut this = Box::new(Listener {
            calls,
            display,
            queue,
            pointer: std::ptr::null_mut(),
            fingers: Fingers::default(),
            gestures: None,
            side,
        });
        let data = (&raw mut *this).cast::<c_void>();
        (client.add_listener)(registry, (&raw const REGISTRY_LISTENER).cast(), data);
        Some(this)
    }
}

/// `ask` of the fingers, once the pointer's events read so far are taken, waiting for none: `None`
/// where nothing is known of them. On the UI thread.
fn take<R>(ask: impl FnOnce(&mut Fingers) -> R) -> Option<R> {
    LISTENER.with(|kept| {
        let mut kept = kept.borrow_mut();
        let this: *mut Listener = &raw mut **kept.as_mut()?.as_mut()?;
        // SAFETY: the box lives as long as the thread's cell; its queue's events call back into it
        // through the same pointer, with no other reference to it held meanwhile.
        unsafe {
            let (calls, display, queue) = ((*this).calls, (*this).display, (*this).queue);
            (calls.dispatch_queue_pending)(display, queue);
            Some(ask(&mut (*this).fingers))
        }
    })
}

/// Whether the scroll SDL hands over now is a touchpad's fingers'.
pub(crate) fn scrolled() -> bool {
    take(|fingers| fingers.scrolled()).unwrap_or(false)
}

/// How many ms after they last scrolled the fingers lifted, where they did since it was last asked.
pub(crate) fn lifted() -> Option<u32> {
    take(Fingers::take_lifted).flatten()
}

/// `ask` of the pointer's gestures: `None` where the compositor tells of none. On the UI thread,
/// outside SDL's pump.
fn gestures<R>(ask: impl FnOnce(&mut Gestures) -> R) -> Option<R> {
    LISTENER.with(|kept| {
        let gestures = kept.borrow().as_ref()?.as_ref()?.gestures?;
        // SAFETY: it lives as long as the process, and only this thread's callbacks refer to it
        // besides, while SDL pumps.
        Some(ask(unsafe { &mut *gestures }))
    })
}

/// What the compositor said of the touchpad's fingers since it was last asked, in order.
pub(crate) fn told() -> Vec<Told> {
    gestures(Gestures::take).unwrap_or_default()
}

/// How far the pinch under way has turned, in degrees with the clock.
pub(crate) fn around() -> f64 {
    gestures(|gestures| gestures.around()).unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::super::plane::tests::{FarEnd, Wire};
    use super::*;

    /// `wl_pointer.axis_source`'s `wheel`.
    const WHEEL: u32 = 0;

    /// A frame of `source`'s scrolling on `axes`.
    fn scroll(fingers: &mut Fingers, source: u32, axes: &[u32]) {
        fingers.source(source);
        axes.iter().for_each(|&axis| fingers.axis(100, axis));
        fingers.frame();
    }

    /// Whether they lifted, asked once.
    fn lifted(fingers: &mut Fingers) -> bool {
        fingers.take_lifted().is_some()
    }

    /// The fingers lift once every axis they scrolled has stopped, once; a wheel never does, and
    /// a frame of motion says nothing.
    #[test]
    fn the_fingers_lift_once_all_they_scrolled_has_stopped() {
        let mut fingers = Fingers::default();
        scroll(&mut fingers, WHEEL, &[0]);
        assert!(!fingers.scrolled() && !lifted(&mut fingers));
        scroll(&mut fingers, FINGER, &[0]);
        scroll(&mut fingers, FINGER, &[1]);
        fingers.frame();
        assert!(fingers.scrolled() && !lifted(&mut fingers));
        fingers.stop(108, 0);
        fingers.frame();
        assert!(!lifted(&mut fingers));
        fingers.source(FINGER);
        fingers.stop(108, 1);
        fingers.frame();
        assert!(lifted(&mut fingers));
        assert!(!lifted(&mut fingers));
        fingers.stop(108, 0);
        fingers.frame();
        assert!(!lifted(&mut fingers));
    }

    /// Fingers whose pointer left the window mid-gesture scroll no axis there: the next gesture
    /// lifts by its own axis alone.
    #[test]
    fn a_pointer_that_left_leaves_no_gesture_behind() {
        let mut fingers = Fingers::default();
        scroll(&mut fingers, FINGER, &[0]);
        fingers.left();
        assert!(!lifted(&mut fingers));
        scroll(&mut fingers, FINGER, &[1]);
        fingers.stop(108, 1);
        fingers.frame();
        assert!(lifted(&mut fingers));
    }

    /// Fingers back before it was asked have not lifted: the scrolling goes on.
    #[test]
    fn fingers_that_scroll_again_have_not_lifted() {
        let mut fingers = Fingers::default();
        scroll(&mut fingers, FINGER, &[0]);
        fingers.stop(108, 0);
        fingers.frame();
        scroll(&mut fingers, FINGER, &[0]);
        assert!(!lifted(&mut fingers));
        fingers.stop(108, 0);
        fingers.frame();
        assert!(lifted(&mut fingers));
    }

    /// How long after its last scroll a gesture lifted is told by the compositor's own times, also
    /// over its clock's wrap, whenever it is asked
    #[test]
    fn a_lift_says_how_long_after_the_last_scroll_it_came() {
        for (scrolled, stopped, after) in [(100, 107, 7), (u32::MAX - 2, 5, 8), (100, 90, 0)] {
            let mut fingers = Fingers::default();
            fingers.source(FINGER);
            fingers.axis(scrolled, 0);
            fingers.frame();
            fingers.stop(stopped, 0);
            fingers.frame();
            assert_eq!(fingers.take_lifted(), Some(after));
            assert_eq!(fingers.take_lifted(), None);
        }
    }

    /// A listener over a compositor the test stands for (`super::super::plane`), whose seat has a
    /// pointer and which lists the pointer's gestures at `version`, and whose shell acts on swipes
    /// itself where `shell_swipes`; and a surface of the connection's. The window's clock stands
    /// at 1 s.
    fn heard(version: u32, shell_swipes: bool) -> (FarEnd, Box<Listener>, *mut c_void) {
        let mut far = FarEnd::new();
        let surface = far.parent();
        let side = Side {
            pass: || {},
            now: || 1_000_000_000,
            shell_swipes,
        };
        // SAFETY: the far end's live connection, which outlives the listener.
        let this = unsafe { made(far.display, side) }.expect("a listener");
        far.flush();
        far.requests();
        let registry = far.id("registry");
        for (name, interface, version) in
            [(1, "wl_seat", 9), (2, "zwp_pointer_gestures_v1", version)]
        {
            let args = [Wire::U(name), Wire::S(interface), Wire::U(version)];
            far.event(registry, 0, &args);
        }
        dispatched(&mut far, &this);
        far.event(far.id("wl_seat"), 0, &[Wire::U(POINTER)]);
        dispatched(&mut far, &this);
        (far, this, surface)
    }

    /// What the far end wrote is read and handed over, on the listener's queue and on SDL's.
    fn dispatched(far: &mut FarEnd, this: &Listener) {
        far.pump();
        // SAFETY: the listener's live queue, whose box nothing else refers to.
        unsafe { (this.calls.dispatch_queue_pending)(this.display, this.queue) };
        far.dispatch();
        far.flush();
        far.requests();
    }

    /// The compositor's own events reach the listener as they are on the wire: a scroll's device and
    /// lift, a pinch's turn, counted from its beginning, and fingers that rest, with the surface
    /// they rest over
    #[test]
    fn a_compositor_s_events_are_heard() {
        let (mut far, mut this, surface) = heard(3, false);
        let (pointer, over) = (far.id("pointer"), far.id("parent"));
        far.event(pointer, 6, &[Wire::U(FINGER)]);
        far.event(pointer, 4, &[Wire::U(1000), Wire::U(1), Wire::U(256)]);
        far.event(pointer, 5, &[]);
        far.event(pointer, 7, &[Wire::U(1009), Wire::U(1)]);
        far.event(pointer, 5, &[]);
        dispatched(&mut far, &this);
        assert!(this.fingers.scrolled());
        assert_eq!(this.fingers.take_lifted(), Some(9));

        // SAFETY: the listener's own, which only this thread refers to, one at a time.
        let gestures = || unsafe { &mut *this.gestures.expect("the gestures") };
        let (pinch, hold) = (far.id("pinch"), far.id("hold"));
        let begin = |time| [Wire::U(1), Wire::U(time), Wire::U(over), Wire::U(2)];
        let turn = |degrees: i32| {
            let turned = (degrees * 256).cast_unsigned();
            [
                Wire::U(20),
                Wire::U(0),
                Wire::U(0),
                Wire::U(300),
                Wire::U(turned),
            ]
        };
        for _ in 0..2 {
            far.event(pinch, 0, &begin(10));
            far.event(pinch, 1, &turn(20));
            far.event(pinch, 1, &turn(-5));
            dispatched(&mut far, &this);
            assert_eq!(gestures().around(), 15.0);
            far.event(pinch, 2, &[Wire::U(2), Wire::U(30), Wire::U(0)]);
        }
        far.event(hold, 0, &begin(40));
        far.event(hold, 1, &[Wire::U(3), Wire::U(50), Wire::U(1)]);
        dispatched(&mut far, &this);
        assert_eq!(gestures().take(), [Told::Rests(surface)]);
        assert_eq!(gestures().take(), []);
    }

    /// A compositor whose gestures are from before the hold is asked for none, which it would end
    /// the connection for
    #[test]
    fn a_compositor_with_no_hold_is_asked_for_none() {
        for (version, holds) in [(1, false), (2, false), (3, true)] {
            let (far, _this, _) = heard(version, false);
            assert!(far.has("pinch"));
            assert_eq!(far.has("hold"), holds, "version {version}");
        }
    }

    /// A swipe is told from its beginning to its end, each distance by the compositor's own times on
    /// the window's clock, also over the wrap of the compositor's, and a cancelled one ends too
    #[test]
    fn a_swipe_is_told_to_its_end() {
        let (mut far, mut this, over) = heard(3, false);
        let (swipe, surface) = (far.id("swipe"), far.id("parent"));
        let part = |value: f64| Wire::U(((value * 256.0) as i32).cast_unsigned());
        let from = u32::MAX - 3;
        for (cancelled, fingers) in [(0, 3), (1, 4)] {
            let begin = [
                Wire::U(1),
                Wire::U(from),
                Wire::U(surface),
                Wire::U(fingers),
            ];
            far.event(swipe, 0, &begin);
            far.event(swipe, 1, &[Wire::U(4), part(1.5), part(-2.0)]);
            far.event(swipe, 2, &[Wire::U(2), Wire::U(14), Wire::U(cancelled)]);
            dispatched(&mut far, &this);
            // SAFETY: the listener's own, which only this thread refers to.
            let told = unsafe { &mut *this.gestures.expect("the gestures") }.take();
            let ms = |ms: u64| 1_000_000_000 + ms * 1_000_000;
            assert_eq!(
                told,
                [
                    Told::Swipe {
                        over,
                        fingers,
                        at: ms(0)
                    },
                    Told::Swiped {
                        by: (1.5, -2.0),
                        at: ms(8)
                    },
                    Told::SwipeEnded { at: ms(18) },
                ]
            );
        }
        this.fingers.left();
    }

    /// The log says which gestures the compositor tells of, and that the desktop keeps the swipes
    #[test]
    fn the_log_says_which_gestures_are_heard() {
        for (version, shell_swipes, line) in [
            (
                3,
                false,
                "pinches, resting fingers, swipes of three fingers and more",
            ),
            (1, false, "pinches, swipes of three fingers and more"),
            (
                3,
                true,
                "pinches, resting fingers; the desktop's shell has the swipes of three fingers and more",
            ),
        ] {
            let (_far, this, _) = heard(version, shell_swipes);
            let said = heard_of(&this);
            assert!(said.ends_with(line), "{said}");
        }
    }

    /// Swipes that the desktop's shell acts on are not asked for, and the other gestures are
    #[test]
    fn a_shell_s_swipes_are_not_asked_for() {
        for shell_swipes in [false, true] {
            let (far, _this, _) = heard(3, shell_swipes);
            assert_eq!(far.has("swipe"), !shell_swipes);
            assert!(far.has("pinch") && far.has("hold"));
        }
    }
}
