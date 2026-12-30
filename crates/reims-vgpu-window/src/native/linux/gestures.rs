//! A touchpad's gestures as a Wayland compositor tells its client of them
//! (`zwp_pointer_gestures_v1`), beside what SDL takes of them. SDL 3.4.22 listens to the pinch and
//! passes on its scale alone (read from its code, `src/video/wayland/SDL_waylandevents.c`); this
//! hears how far a pinch turned ([`Gestures::around`]), and that fingers came to rest on the touchpad
//! ([`Told::Rests`]), which the protocol sends for a client to stop what it coasts, and swipes of
//! three fingers and more ([`Told::Swipe`] and what follows it), of which SDL takes nothing.
//!
//! A compositor's shell keeps the gestures it acts on itself, or passes them on. GNOME's acts on
//! swipes whatever window is under them, so they are not asked for there ([`shell_swipes`]): the
//! guest would do something of its own beside it. Other desktops' are asked for, and come where the
//! compositor sends them.
//!
//! The objects are this module's own, made for the seat's pointer that `super::fingers` listens
//! to, on SDL's connection, by the calls the other readers of it make (`super::feedback`). They
//! are on the connection's default queue, which SDL dispatches as it pumps its events on the UI
//! thread, so what they say is in the order of SDL's own events. SDL makes no event of them, so
//! each asks the UI thread for a pass, which takes them ([`Gestures::take`]). The protocol's text is the
//! source for what each event means (wayland-protocols, `pointer-gestures-unstable-v1.xml`). A
//! compositor that lists no such global tells of none.

use std::ffi::{c_char, c_int, c_void};

use super::feedback::{Argument, BIND, Client, Interface, Message, Table};

/// The version the global is bound at, at most: the first with the hold.
const VERSION: u32 = 3;
/// `zwp_pointer_gestures_v1`'s requests' opcodes.
const GET_SWIPE: u32 = 0;
const GET_PINCH: u32 = 1;
const GET_HOLD: u32 = 3;
/// The first version with `get_hold_gesture`.
const HOLD_SINCE: u32 = 3;

/// The types of a message's five arguments, none of an interface it names.
static FIVE: Table<[*const Interface; 5]> = Table([std::ptr::null(); 5]);

/// A message `name` of `signature`, whose arguments name no interface.
const fn message(name: &'static std::ffi::CStr, signature: &'static std::ffi::CStr) -> Message {
    Message {
        name: name.as_ptr(),
        signature: signature.as_ptr(),
        types: (&raw const FIVE.0).cast(),
    }
}

/// `zwp_pointer_gestures_v1`'s requests.
static MANAGER_METHODS: Table<[Message; 4]> = Table([
    message(c"get_swipe_gesture", c"no"),
    message(c"get_pinch_gesture", c"no"),
    message(c"release", c"2"),
    message(c"get_hold_gesture", c"3no"),
]);

/// The one request of a swipe, a pinch and a hold.
static DESTROY: Table<[Message; 1]> = Table([message(c"destroy", c"")]);

static SWIPE_EVENTS: Table<[Message; 3]> = Table([
    message(c"begin", c"uuou"),
    message(c"update", c"uff"),
    message(c"end", c"uui"),
]);

static PINCH_EVENTS: Table<[Message; 3]> = Table([
    message(c"begin", c"uuou"),
    message(c"update", c"uffff"),
    message(c"end", c"uui"),
]);

static HOLD_EVENTS: Table<[Message; 2]> =
    Table([message(c"begin", c"uuou"), message(c"end", c"uui")]);

/// An interface of the protocol's, `name`, of `methods` and `events`.
const fn interface(
    name: &'static std::ffi::CStr,
    methods: &'static [Message],
    events: &'static [Message],
) -> Table<Interface> {
    Table(Interface {
        name: name.as_ptr() as *const c_char,
        version: VERSION as c_int,
        method_count: methods.len() as c_int,
        methods: methods.as_ptr(),
        event_count: events.len() as c_int,
        events: events.as_ptr(),
    })
}

static MANAGER: Table<Interface> = interface(c"zwp_pointer_gestures_v1", &MANAGER_METHODS.0, &[]);
static SWIPE: Table<Interface> =
    interface(c"zwp_pointer_gesture_swipe_v1", &DESTROY.0, &SWIPE_EVENTS.0);
static PINCH: Table<Interface> =
    interface(c"zwp_pointer_gesture_pinch_v1", &DESTROY.0, &PINCH_EVENTS.0);
static HOLD: Table<Interface> =
    interface(c"zwp_pointer_gesture_hold_v1", &DESTROY.0, &HOLD_EVENTS.0);

/// `zwp_pointer_gesture_swipe_v1_listener`.
#[repr(C)]
struct SwipeListener {
    begin: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, *mut c_void, u32),
    update: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, i32, i32),
    end: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, i32),
}

/// `zwp_pointer_gesture_pinch_v1_listener`.
#[repr(C)]
struct PinchListener {
    begin: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, *mut c_void, u32),
    update: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, i32, i32, i32, i32),
    end: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, i32),
}

/// `zwp_pointer_gesture_hold_v1_listener`.
#[repr(C)]
struct HoldListener {
    begin: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, *mut c_void, u32),
    end: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, i32),
}

static SWIPE_LISTENER: SwipeListener = SwipeListener {
    begin: swipe_begin,
    update: swipe_update,
    end: swipe_end,
};

static PINCH_LISTENER: PinchListener = PinchListener {
    begin: pinch_begin,
    update: pinch_update,
    end: ended,
};

static HOLD_LISTENER: HoldListener = HoldListener {
    begin: hold_begin,
    end: ended,
};

/// What the compositor says of the fingers on the touchpad.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Told {
    /// Fingers rest on it, still, with the pointer over this `wl_surface`.
    Rests(*mut c_void),
    /// `fingers` of them, three or more, begin to move together at `at`, in ns on the window's clock,
    /// with the pointer over the `wl_surface` `over`.
    Swipe {
        over: *mut c_void,
        fingers: u32,
        at: u64,
    },
    /// They went `by`, right and down, in the units of a scroll's distance.
    Swiped { by: (f64, f64), at: u64 },
    /// They lifted, or go on as another gesture.
    SwipeEnded { at: u64 },
}

/// The window's side of the gestures: how they ask for a pass and what time it is there.
#[derive(Clone, Copy)]
pub(super) struct Side {
    /// Asks the UI thread for a pass.
    pub(super) pass: fn(),
    /// Its clock, in ns.
    pub(super) now: fn() -> u64,
    /// Whether the desktop's shell acts on swipes itself ([`shell_swipes`]).
    pub(super) shell_swipes: bool,
}

/// Whether the shell of `desktop`, the session's `XDG_CURRENT_DESKTOP`, acts on a swipe of three
/// fingers or four over any window: GNOME's does, also under a desktop that names itself first.
pub(super) fn shell_swipes(desktop: &str) -> bool {
    desktop
        .split(':')
        .any(|name| name.eq_ignore_ascii_case("GNOME"))
}

/// The global, and what its objects have said.
pub(super) struct Gestures {
    client: &'static Client,
    manager: *mut c_void,
    version: u32,
    side: Side,
    told: Vec<Told>,
    /// When the swipe under way began: on the compositor's clock, in ms, and on the window's, in ns.
    swipe_began: (u32, u64),
    /// How far the last pinch has turned since it began, in degrees with the clock.
    around: f64,
}

impl Gestures {
    /// The global `name`, listed at `version` by `registry`, bound for the process; none where the
    /// connection gives none.
    ///
    /// # Safety
    ///
    /// `registry` is a live `wl_registry` that listed the global.
    pub(super) unsafe fn bind(
        client: &'static Client,
        registry: *mut c_void,
        name: u32,
        version: u32,
        side: Side,
    ) -> Option<*mut Gestures> {
        let version = version.min(VERSION);
        let mut args = [
            Argument { u: name },
            Argument { s: MANAGER.0.name },
            Argument { u: version },
            Argument {
                o: std::ptr::null_mut(),
            },
        ];
        // SAFETY: the caller's; the global has no event, so its queue matters to its objects
        // alone, which are made on it: the default one.
        let manager = unsafe {
            let manager = (client.marshal)(
                registry,
                BIND,
                &raw const MANAGER.0,
                version,
                0,
                args.as_mut_ptr(),
            );
            if manager.is_null() {
                return None;
            }
            (client.set_queue)(manager, std::ptr::null_mut());
            manager
        };
        Some(Box::into_raw(Box::new(Gestures {
            client,
            manager,
            version,
            side,
            told: Vec::new(),
            swipe_began: (0, 0),
            around: 0.0,
        })))
    }

    /// Listens to the gestures of `pointer`, a `wl_pointer`.
    ///
    /// # Safety
    ///
    /// `this` is [`Self::bind`]'s, on the UI thread, and `pointer` is live.
    pub(super) unsafe fn listen(this: *mut Gestures, pointer: *mut c_void) {
        // SAFETY: the caller's; the listeners and what they are given live as long as the process.
        unsafe {
            Gestures::make(
                this,
                pointer,
                GET_PINCH,
                &PINCH,
                (&raw const PINCH_LISTENER).cast(),
            );
            if !(*this).side.shell_swipes {
                Gestures::make(
                    this,
                    pointer,
                    GET_SWIPE,
                    &SWIPE,
                    (&raw const SWIPE_LISTENER).cast(),
                );
            }
            if (*this).version >= HOLD_SINCE {
                Gestures::make(
                    this,
                    pointer,
                    GET_HOLD,
                    &HOLD,
                    (&raw const HOLD_LISTENER).cast(),
                );
            }
        }
    }

    /// Makes the object `request` gives for `pointer`, of `interface`, with `listener`.
    ///
    /// # Safety
    ///
    /// As [`Self::listen`]'s; `listener` is `interface`'s.
    unsafe fn make(
        this: *mut Gestures,
        pointer: *mut c_void,
        request: u32,
        interface: &'static Table<Interface>,
        listener: *const c_void,
    ) {
        let mut args = [
            Argument {
                o: std::ptr::null_mut(),
            },
            Argument { o: pointer },
        ];
        // SAFETY: the caller's.
        unsafe {
            let (client, manager, version) = ((*this).client, (*this).manager, (*this).version);
            let made = (client.marshal)(
                manager,
                request,
                &raw const interface.0,
                version,
                0,
                args.as_mut_ptr(),
            );
            if !made.is_null() {
                (client.add_listener)(made, listener, this.cast());
            }
        }
    }

    /// The gestures that are listened to, as the log says them.
    pub(super) fn heard_of(&self) -> String {
        let mut heard = "pinches".to_owned();
        if self.version >= HOLD_SINCE {
            heard += ", resting fingers";
        }
        heard += if self.side.shell_swipes {
            "; the desktop's shell has the swipes of three fingers and more"
        } else {
            ", swipes of three fingers and more"
        };
        heard
    }

    /// What was told since it was last taken, in order.
    pub(super) fn take(&mut self) -> Vec<Told> {
        std::mem::take(&mut self.told)
    }

    /// How far the last pinch has turned since it began, in degrees with the clock.
    pub(super) fn around(&self) -> f64 {
        self.around
    }

    /// `told`, for the UI thread's next pass.
    fn tell(&mut self, told: Told) {
        self.told.push(told);
        (self.side.pass)();
    }

    /// The compositor's `time` in the swipe under way, on the window's clock.
    fn at(&self, time: u32) -> u64 {
        let (began, there) = self.swipe_began;
        // A clock that went back says nothing.
        let ms = time.wrapping_sub(began).cast_signed().max(0);
        there + u64::from(ms.cast_unsigned()) * 1_000_000
    }
}

/// The gestures a callback's `data` is.
///
/// # Safety
///
/// `data` is [`Gestures::bind`]'s, on the UI thread as SDL dispatches its queue, when nothing else
/// refers to it.
unsafe fn gestures<'a>(data: *mut c_void) -> &'a mut Gestures {
    // SAFETY: the caller's.
    unsafe { &mut *data.cast::<Gestures>() }
}

/// A `wl_fixed_t`.
fn fixed(value: i32) -> f64 {
    f64::from(value) / 256.0
}

unsafe extern "C" fn swipe_begin(
    data: *mut c_void,
    _swipe: *mut c_void,
    _serial: u32,
    time: u32,
    over: *mut c_void,
    fingers: u32,
) {
    // SAFETY: `data` is the gestures' ([`gestures`]).
    let this = unsafe { gestures(data) };
    let at = (this.side.now)();
    this.swipe_began = (time, at);
    this.tell(Told::Swipe { over, fingers, at });
}

unsafe extern "C" fn swipe_update(
    data: *mut c_void,
    _swipe: *mut c_void,
    time: u32,
    dx: i32,
    dy: i32,
) {
    // SAFETY: `data` is the gestures' ([`gestures`]).
    let this = unsafe { gestures(data) };
    let (by, at) = ((fixed(dx), fixed(dy)), this.at(time));
    this.tell(Told::Swiped { by, at });
}

/// Its fingers lifted, or the compositor cancelled it, as it does where a finger more or less makes
/// another gesture of it.
unsafe extern "C" fn swipe_end(
    data: *mut c_void,
    _swipe: *mut c_void,
    _serial: u32,
    time: u32,
    _cancelled: i32,
) {
    // SAFETY: `data` is the gestures' ([`gestures`]).
    let this = unsafe { gestures(data) };
    let at = this.at(time);
    this.tell(Told::SwipeEnded { at });
}

unsafe extern "C" fn pinch_begin(
    data: *mut c_void,
    _pinch: *mut c_void,
    _serial: u32,
    _time: u32,
    _surface: *mut c_void,
    _fingers: u32,
) {
    // SAFETY: `data` is the gestures' ([`gestures`]).
    unsafe { gestures(data) }.around = 0.0;
}

unsafe extern "C" fn pinch_update(
    data: *mut c_void,
    _pinch: *mut c_void,
    _time: u32,
    _dx: i32,
    _dy: i32,
    _scale: i32,
    rotation: i32,
) {
    // SAFETY: `data` is the gestures' ([`gestures`]).
    unsafe { gestures(data) }.around += fixed(rotation);
}

unsafe extern "C" fn hold_begin(
    data: *mut c_void,
    _hold: *mut c_void,
    _serial: u32,
    _time: u32,
    surface: *mut c_void,
    _fingers: u32,
) {
    // SAFETY: `data` is the gestures' ([`gestures`]).
    unsafe { gestures(data) }.tell(Told::Rests(surface));
}

/// A pinch's end, which SDL tells of, and a hold's, which nothing follows from.
unsafe extern "C" fn ended(
    _data: *mut c_void,
    _gesture: *mut c_void,
    _serial: u32,
    _time: u32,
    _cancelled: i32,
) {
}

#[cfg(test)]
mod tests {
    use super::*;

    /// GNOME's shell is told by its name among the session's desktops, as its own and as another's
    /// base
    #[test]
    fn gnome_s_swipes_are_its_shell_s() {
        for (desktop, shell) in [
            ("GNOME", true),
            ("ubuntu:GNOME", true),
            ("Budgie:gnome", true),
            ("KDE", false),
            ("sway:wlroots", false),
            ("GNOME-Like", false),
            ("", false),
        ] {
            assert_eq!(shell_swipes(desktop), shell, "{desktop}");
        }
    }
}
