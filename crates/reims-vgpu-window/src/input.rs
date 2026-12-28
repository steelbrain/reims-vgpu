//! What a window has told the guest is down and tells it next, on every OS ([`Guest`]): its
//! pointer and buttons, and how they go to the guest's own mouse in a game (`crate::game`) or on
//! past the image's edge in a drag (`crate::beyond`). Each OS's side (`native/macos/input.rs`,
//! `native/sdl_thread/input.rs`) reads its events' values into plain ones, decides what is its
//! own (its keys, its wheel, what it holds) and calls this for the rest.
//!
//! What it queues ([`Guest::out`]) goes to the host's callbacks in order ([`send`]), and what the
//! window is to do with the host's pointer ([`Guest::take_hold`]) is each OS's to do.

use std::sync::Arc;

use reims_vgpu_vulkan::core::platform::os::{Clock as _, MonoTime};
use reims_vgpu_vulkan::os::OsClock;

use crate::beyond::{Back, Beyond, Hold, point_of};
use crate::config::{PointerBeyond, PointerMotion, ScrollEvent, WindowCallbacks};
use crate::game::Game;
use crate::geometry::{self, Rect};
use crate::grab;
use crate::keys::{self, KeyEvent, KeyState};

/// What the window knows when an event reaches it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct At {
    /// The event's point in the window, in points (y down), for a pointer or wheel event.
    pub(crate) point: Option<(f64, f64)>,
    /// The image's rectangle in the window, in points.
    pub(crate) image: Rect,
    /// The guest's mode, once it has set one.
    pub(crate) guest: Option<(u16, u16)>,
    /// The guest's cursor, in its mode's pixels, where it shows over the window's display.
    pub(crate) cursor: Option<(u16, u16)>,
}

impl At {
    /// The guest's mode, where it has one with pixels: the pointer is sent only then, since the
    /// host scales it by the mode.
    pub(crate) fn mode(&self) -> Option<(u16, u16)> {
        self.guest
            .filter(|&(width, height)| width > 0 && height > 0)
    }

    /// The event's point over the image, and the guest's mode, where it is over it.
    pub(crate) fn over_image(&self) -> Option<((f64, f64), (u16, u16))> {
        let (point, mode) = (self.point?, self.mode()?);
        geometry::contains(self.image, point).then_some((point, mode))
    }

    /// The window's point over the guest's cursor, where it shows over the window's display.
    fn cursor_point(&self) -> Option<(f64, f64)> {
        let mode = self.mode()?;
        let cursor = self.cursor?;
        let inside = (cursor.0.min(mode.0 - 1), cursor.1.min(mode.1 - 1));
        Some(point_of(inside, self.image, mode))
    }
}

/// What the input sends the host, in the order it is sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ToHost {
    /// `pointer(x, y, width, height, buttons)`.
    Pointer(PointerAt),
    /// `scroll(event)`.
    Scroll(ScrollEvent),
    /// `key(usage, down)`.
    Key(KeyEvent),
}

/// A pointer event: where, in which mode, with which buttons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PointerAt {
    /// The guest pixel, `x` then `y`.
    pub(crate) at: (u16, u16),
    /// The guest's mode, width then height, neither 0.
    pub(crate) mode: (u16, u16),
    /// The `BUTTON_*` bits held.
    pub(crate) buttons: u32,
}

/// Hands `event` to the host's `callbacks`; one the host did not give takes nothing.
pub(crate) fn send(callbacks: &WindowCallbacks, event: ToHost) {
    match event {
        ToHost::Pointer(PointerAt { at, mode, buttons }) => {
            if let Some(pointer) = &callbacks.pointer {
                pointer(at.0, at.1, mode.0, mode.1, buttons);
            }
        }
        ToHost::Scroll(event) => {
            if let Some(scroll) = &callbacks.scroll {
                scroll(event);
            }
        }
        ToHost::Key(KeyEvent { usage, down }) => {
            if let Some(key) = &callbacks.key {
                key(usage, down);
            }
        }
    }
}

/// What one window has told the guest is down, and what it does next (the module doc).
#[derive(Debug, Default)]
pub(crate) struct Guest {
    /// The keys the guest was told are down.
    pub(crate) keys: KeyState,
    /// The `BUTTON_*` bits of the buttons the guest was told are down.
    buttons: u32,
    /// The pointer event last sent.
    last: Option<PointerAt>,
    /// What to send, in order, since the host's callbacks last took it.
    pub(crate) out: Vec<ToHost>,
    /// The guest's own mouse, where the host gives it.
    pub(crate) motion: Option<Arc<dyn PointerMotion>>,
    /// Whether the host's pointer drives it.
    pub(crate) game: Game,
    /// The guest's desktop past the image's edges, where the host gives it
    /// ([`crate::PointerBeyond`]).
    beyond: Option<Arc<dyn PointerBeyond>>,
    /// Whether a drag has gone past the image's edge ([`crate::beyond`]).
    away: Beyond,
    /// Whether a drag that went past the edge and ended over another display keeps the pointer
    /// gone there ([`Self::staying_away_after_drops`]).
    stays_away: bool,
    /// What the window does with the host's pointer next, since [`Self::take_hold`] last took it.
    hold: Option<Hold>,
    /// The VM or its picture stands: the host's pointer is not held ([`Self::stands`]).
    stands: bool,
}

impl Guest {
    /// Nothing held; a drag going past the image's edge through `beyond`, and the pointer driving
    /// the guest's own mouse `motion` while the guest hides its cursor, where the host gives each.
    pub(crate) fn with_links(
        beyond: Option<Arc<dyn PointerBeyond>>,
        motion: Option<Arc<dyn PointerMotion>>,
    ) -> Guest {
        Guest {
            beyond,
            motion,
            ..Guest::default()
        }
    }

    /// `self`, a drag's end over another display keeping the pointer gone there where `on`: where
    /// no warp can move the host's pointer onto that display's window (a Wayland session,
    /// `native::sdl_thread::sdl::warp_moves_the_pointer`), the locked pointer goes on driving the
    /// guest's cursor over the guest's desktop, its buttons with it, until the cursor comes back
    /// over this window's display, where the host's pointer is let go over it.
    #[cfg_attr(
        target_os = "macos",
        allow(dead_code, reason = "a warp always moves macOS's pointer")
    )]
    pub(crate) fn staying_away_after_drops(mut self, on: bool) -> Guest {
        self.stays_away = on;
        self
    }

    /// Whether a drag has gone past the image's edge.
    pub(crate) fn is_away(&self) -> bool {
        self.away.is_away()
    }

    /// Whether the host's pointer is held still: gone past the image's edge, or driving the
    /// guest's mouse. Its moves are its device's motion alone ([`Self::drive`],
    /// [`Self::moved_away`]).
    pub(crate) fn is_locked(&self) -> bool {
        self.away.is_away() || self.game.is_on()
    }

    /// Whether a drag with the left button alone is under way over this window's display: not one
    /// gone past the image's edge, nor in a game.
    #[cfg(any(target_os = "windows", target_os = "linux", test))]
    pub(crate) fn drags(&self) -> bool {
        self.buttons == crate::config::BUTTON_LEFT && !self.is_locked()
    }

    /// Whether the guest's pointer is at an edge of `image`, showing `mode`, that no other display
    /// of the guest's meets: within one of the window's points of it, where a pointer past the
    /// image is held too.
    #[cfg(any(target_os = "windows", target_os = "linux", test))]
    pub(crate) fn at_outer_edge(&self, image: Rect, mode: (u16, u16)) -> bool {
        let Some(at) = self.last.map(|last| last.at) else {
            return false;
        };
        let point =
            |pixels: u16, points: f64| (f64::from(pixels) / points).ceil().clamp(1.0, 64.0) as u16;
        let reach = (point(mode.0, image.width), point(mode.1, image.height));
        let near = |at: u16, pixels: u16, reach: u16| {
            at < reach || u32::from(at) + u32::from(reach) >= u32::from(pixels)
        };
        (near(at.0, mode.0, reach.0) || near(at.1, mode.1, reach.1))
            && !self
                .beyond
                .as_deref()
                .is_some_and(|beyond| crate::beyond::at_shared_edge(beyond, at, mode, reach, None))
    }

    /// The host's own drag takes the guest's over: every key held is lifted, as the host's drag
    /// takes the keys' ups, and Escape is pressed, which ends a drag in macOS with nothing dropped.
    /// The button stays down until [`Self::drag_out_ended`].
    #[cfg(any(target_os = "windows", target_os = "linux", test))]
    pub(crate) fn drag_out_starts(&mut self) {
        self.lift_keys();
        self.send_keys([
            KeyEvent::down(keys::USAGE_ESCAPE),
            KeyEvent::up(keys::USAGE_ESCAPE),
        ]);
    }

    /// The host's own drag took the guest's over and ended: the button goes up where the guest
    /// last had it.
    #[cfg(any(target_os = "windows", target_os = "linux", test))]
    pub(crate) fn drag_out_ended(&mut self) {
        self.lift_buttons();
    }

    /// What the window does with the host's pointer next, taken: hold it still as it goes past the
    /// edge or drives the guest's mouse, or let it go where it comes back.
    pub(crate) fn take_hold(&mut self) -> Option<Hold> {
        self.hold.take()
    }

    /// Queues the pointer at `at` in `mode`, with the buttons held.
    fn pointer_at(&mut self, at: (u16, u16), mode: (u16, u16)) {
        let event = PointerAt {
            at,
            mode,
            buttons: self.buttons,
        };
        self.last = Some(event);
        self.out.push(ToHost::Pointer(event));
    }

    /// Queues the pointer at the guest pixel under `point` over `image` in `mode`, unless it was
    /// last sent there with the same buttons.
    pub(crate) fn place(&mut self, point: (f64, f64), image: Rect, mode: (u16, u16)) {
        let at = geometry::pointer_to_guest(point, image, mode);
        let event = PointerAt {
            at,
            mode,
            buttons: self.buttons,
        };
        if self.last != Some(event) {
            self.pointer_at(at, mode);
        }
    }

    /// Queues the pointer where it was last sent, with the buttons held now.
    fn resend_buttons(&mut self) {
        if let Some(last) = self.last {
            self.pointer_at(last.at, last.mode);
        }
    }

    /// Queues `events`, keys down and up: every key the guest is told of goes through here, so the
    /// game's lock knows of each that types ([`Game::typed`]).
    pub(crate) fn send_keys(&mut self, events: impl IntoIterator<Item = KeyEvent>) {
        let held = self.keys.held_modifiers();
        for event in events {
            if event.down && !held.command && !held.control && keys::types(event.usage) {
                self.game.typed(OsClock::new().now_mono());
            }
            self.out.push(ToHost::Key(event));
        }
    }

    /// The buttons changed while away: the guest's desktop sends them where the pointer is.
    fn away_buttons(&mut self) {
        if let Some(beyond) = self.beyond.clone() {
            self.away.buttons(beyond.as_ref(), self.buttons);
        }
    }

    /// The pointer came back to the window at `back`: the host's pointer is let go there, and the
    /// guest pixel is the last sent.
    fn came_back(&mut self, back: Back) {
        self.hold = Some(Hold::Unlock(back.point));
        if let Some(last) = &mut self.last {
            last.at = back.at;
            last.buttons = self.buttons;
        }
    }

    /// Button `bit` went down, its `BUTTON_*` bit, 0 for one past the guest tablet's five: sent
    /// over the image, the click that gives the window the keyboard too; one outside the image
    /// starts nothing. Driving the guest's mouse, it goes down there; past the image's edge, where
    /// the guest's desktop has the pointer. Before a click the tablet sends, the guest's modifiers
    /// are brought into line with `modifiers`, the event's own, where the OS's events carry them.
    pub(crate) fn button_down(&mut self, bit: u32, modifiers: Option<u64>, at: &At) {
        if self.game.press(self.motion.as_deref(), bit) || bit == 0 {
            return;
        }
        let over = at.over_image();
        if !self.away.is_away() && over.is_none() {
            return;
        }
        if let Some(flags) = modifiers {
            let events = self.keys.sync_modifiers(flags);
            self.send_keys(events);
        }
        self.buttons |= bit;
        if self.away.is_away() {
            self.away_buttons();
        } else if let Some((point, mode)) = over {
            let pixel = geometry::pointer_to_guest(point, at.image, mode);
            self.pointer_at(pixel, mode);
        }
    }

    /// Button `bit` went up: sent only for one the guest was told is down, wherever the pointer
    /// is, by the route it went down by (the guest's mouse, or the tablet, where it last was while
    /// the pointer drives the mouse, or where the event has no point the guest could be given).
    /// Past the image's edge it comes up where the guest's desktop has the pointer, and the last
    /// button up ends the drag there: the host's pointer is let go where it is, moved nowhere
    /// ([`Hold::Free`]), and the guest's cursor stays where the drag left it, so the window's next
    /// move over the image is sent wherever it is.
    pub(crate) fn button_up(&mut self, bit: u32, at: &At) {
        if self.game.release(self.motion.as_deref(), bit) || self.buttons & bit == 0 {
            return;
        }
        self.buttons &= !bit;
        if self.away.is_away() {
            self.away_buttons();
            if self.buttons != 0 {
                return;
            }
            if self.stays_away {
                log::debug!(
                    "the drag ended past the image's edge: the pointer stays on the guest's desktop until it comes back over this display"
                );
                return;
            }
            let beyond = self.beyond.clone();
            if self.away.dropped(beyond.as_deref()) {
                self.hold = Some(Hold::Free);
                self.last = None;
            }
            return;
        }
        match (at.point, at.mode()) {
            (Some(point), Some(mode)) if !self.game.is_on() => {
                let pixel = geometry::pointer_to_guest(point, at.image, mode);
                self.pointer_at(pixel, mode);
            }
            _ => self.resend_buttons(),
        }
    }

    /// The pointer moved to `at`, the window having the keyboard or not. Over the image with the
    /// keyboard, the guest's cursor hidden, it drives the guest's mouse from here
    /// ([`crate::game`]); in a drag moving toward an edge another display meets and within reach
    /// of it, it goes past it ([`crate::beyond`]); else the tablet goes where it is, outside the
    /// image only in a drag ([`grab::pointer_outside_image`]). A place said while the pointer is
    /// held still is not the person's, and moves nothing.
    pub(crate) fn moved(&mut self, at: &At, keyboard: bool) {
        self.moved_at(at, keyboard, OsClock::new().now_mono());
    }

    /// [`Self::moved`], at `now`.
    fn moved_at(&mut self, at: &At, keyboard: bool, now: MonoTime) {
        if self.is_locked() {
            return;
        }
        let (Some(point), Some(mode)) = (at.point, at.mode()) else {
            return;
        };
        let over = geometry::contains(at.image, point);
        self.game.swept(point, now);
        if keyboard
            && over
            && !self.stands
            && let Some(motion) = self.motion.clone()
            && let Some(hold) = self.game.begin_at(motion.as_ref(), point, now)
        {
            self.hold = Some(hold);
            return;
        }
        if self.buttons != 0
            && !self.stands
            && let Some(beyond) = self.beyond.clone()
            && let Some(hold) = self.away.reached(
                beyond.as_ref(),
                point,
                at.image,
                mode,
                self.buttons,
                self.last.map(|last| last.at),
            )
        {
            self.hold = Some(hold);
            return;
        }
        if over || grab::pointer_outside_image(self.buttons != 0) {
            self.place(point, at.image, mode);
        }
    }

    /// The pointer driving the guest's mouse moved by `by`, its device's counts, until the guest
    /// shows its cursor.
    pub(crate) fn drive(&mut self, by: (f64, f64), at: &At) {
        if let Some(motion) = self.motion.clone()
            && let Some(hold) = self.game.moved(motion.as_ref(), by, at.cursor_point())
        {
            self.game_ended(hold);
        }
    }

    /// The pointer drives the guest's mouse no longer, however that ended: it is let go as `hold`
    /// says, and the motion the guest has yet to be sent is not to move its cursor away from it.
    fn game_ended(&mut self, hold: Hold) {
        if let Some(motion) = &self.motion {
            motion.end();
        }
        self.hold = Some(hold);
    }

    /// The pointer gone past the image's edge moved by `by`, in the window's points as the host
    /// moves its pointer, y down: the guest's desktop takes it on, until it lands back over the
    /// window's display, away from the edge ([`Beyond::moved`]).
    pub(crate) fn moved_away(&mut self, by: (f64, f64), at: &At) {
        let Some(beyond) = self.beyond.clone() else {
            return;
        };
        if let Some(back) = self.away.moved(beyond.as_ref(), by, at.image, self.buttons) {
            self.came_back(back);
        }
    }

    /// The pointer gone past the image's edge drives the guest's mouse from where it is held, where
    /// the guest has hidden its cursor there: whether it does.
    #[cfg_attr(
        target_os = "macos",
        allow(
            dead_code,
            reason = "AppKit's window leaves a drag past the edge the desktop's"
        )
    )]
    pub(crate) fn away_into_game(&mut self) -> bool {
        let (Some(motion), Some(back)) = (self.motion.clone(), self.away.held()) else {
            return false;
        };
        let Some(hold) = self.game.begin(motion.as_ref(), back) else {
            return false;
        };
        // The host's pointer stays held still, its motion now raw.
        let beyond = self.beyond.clone();
        self.away.let_go(beyond.as_deref());
        self.hold = Some(hold);
        true
    }

    /// The guest showed or hid its cursor: driving the guest's mouse, the pointer is the window's
    /// again once the guest shows it, the host's pointer let go over it.
    pub(crate) fn cursor_changed(&mut self, at: &At) {
        if let Some(motion) = self.motion.clone()
            && let Some(hold) = self.game.shown(motion.as_ref(), at.cursor_point())
        {
            self.game_ended(hold);
        }
    }

    /// The OS would not hold the host's pointer still: the pointer is the window's again, where it
    /// was held.
    pub(crate) fn lock_refused(&mut self) {
        if let Some(hold) = self.game.refused() {
            self.game_ended(hold);
            return;
        }
        self.let_go_away();
    }

    /// Lets go of a drag gone past the edge: the pointer is the window's again, where it was held.
    fn let_go_away(&mut self) {
        let beyond = self.beyond.clone();
        if let Some(back) = self.away.let_go(beyond.as_deref()) {
            self.came_back(back);
        }
    }

    /// Lifts every key held.
    pub(crate) fn lift_keys(&mut self) {
        let ups = self.keys.release_all();
        self.send_keys(ups);
    }

    /// Lifts every button held, where the pointer was last sent; gone past the edge, where the
    /// guest's desktop has it.
    fn lift_buttons(&mut self) {
        if self.buttons == 0 {
            return;
        }
        self.buttons = 0;
        if self.away.is_away() {
            self.away_buttons();
        } else {
            self.resend_buttons();
        }
    }

    /// Lifts every key and button held, those held through the guest's mouse too.
    pub(crate) fn lift(&mut self) {
        self.lift_keys();
        self.lift_buttons();
        self.game.lift(self.motion.as_deref());
    }

    /// The keyboard is lost, or the window ends: every key and button held is lifted, and the
    /// pointer driving the guest's mouse, or gone past the edge, is the window's again where it was
    /// held.
    pub(crate) fn let_go(&mut self) {
        self.lift();
        if let Some(hold) = self.game.end() {
            self.game_ended(hold);
        }
        self.let_go_away();
    }

    /// The VM or its picture stands (`stands`), or goes on (`crate::close`): as it begins, what is
    /// held is let go as at the loss of the keyboard ([`Self::let_go`]), and meanwhile the pointer
    /// neither drives the guest's mouse nor goes past the edge. A game under way has it again at the
    /// moves after.
    pub(crate) fn stands(&mut self, stands: bool) {
        if stands && !self.stands {
            self.let_go();
        }
        self.stands = stands;
    }

    /// The person pressed the release chord: every key held is lifted, and the pointer driving the
    /// guest's mouse, or gone past the edge, is the window's again where it was held; the rest of a
    /// hide it drove the guest's mouse in is the tablet's ([`Game::released`]).
    pub(crate) fn release(&mut self) {
        self.lift_keys();
        if let Some(hold) = self.game.released(self.motion.as_deref()) {
            self.game_ended(hold);
        }
        self.let_go_away();
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::atomic::Ordering;

    use reims_vgpu_vulkan::core::sync::Mutex;

    use super::*;
    use crate::config::{BUTTON_LEFT, BUTTON_RIGHT, MomentumPhase, ScrollPhase};
    use crate::game::SETTLE_NS;
    use crate::game::tests::Mouse;
    use crate::keys::FLAG_COMMAND;
    use crate::shake::tests::sweep;

    /// A 100×50 image at the window's origin, a 200×100 guest mode, the pointer at `point`.
    fn at(point: (f64, f64)) -> At {
        At {
            point: Some(point),
            image: Rect {
                x: 0.0,
                y: 0.0,
                width: 100.0,
                height: 50.0,
            },
            guest: Some((200, 100)),
            cursor: None,
        }
    }

    /// The pointer event at guest pixel `(x, y)` with `buttons`.
    fn pointer(x: u16, y: u16, buttons: u32) -> ToHost {
        ToHost::Pointer(PointerAt {
            at: (x, y),
            mode: (200, 100),
            buttons,
        })
    }

    /// What the events so far sent, taken.
    fn sent(input: &mut Guest) -> Vec<ToHost> {
        std::mem::take(&mut input.out)
    }

    /// A drag may leave the guest while the left button alone is held, at the image's edges alone,
    /// where a pointer past the image is held too; as the host's drag takes it over the keys held go
    /// up and Escape is pressed, and as that ends the button goes up where the guest last had it,
    /// and its own up sends nothing after
    #[test]
    fn a_drag_may_leave_the_guest_at_an_edge_with_the_left_button_alone() {
        let image = at((0.0, 0.0)).image;
        let mut input = Guest::default();
        input.moved(&at((99.9, 25.0)), true);
        assert!(!input.drags());
        input.button_down(BUTTON_LEFT, None, &at((50.0, 25.0)));
        assert!(input.drags());
        for (point, leaves) in [
            ((50.0, 25.0), false),
            ((97.0, 25.0), false),
            ((99.0, 25.0), true),
            ((150.0, 25.0), true),
            ((0.5, 25.0), true),
            ((50.0, 0.0), true),
            ((50.0, 49.5), true),
        ] {
            input.moved(&at(point), true);
            assert_eq!(input.at_outer_edge(image, (200, 100)), leaves, "{point:?}");
        }
        input.button_down(BUTTON_RIGHT, None, &at((50.0, 25.0)));
        assert!(!input.drags());
        input.button_up(BUTTON_RIGHT, &at((99.9, 25.0)));
        assert!(input.drags());
        input.keys.key_down(0xE2, false);
        sent(&mut input);
        input.drag_out_starts();
        assert_eq!(
            sent(&mut input),
            vec![
                ToHost::Key(KeyEvent::up(0xE2)),
                ToHost::Key(KeyEvent::down(0x29)),
                ToHost::Key(KeyEvent::up(0x29)),
            ]
        );
        assert!(input.drags(), "the button stays down");
        input.drag_out_ended();
        assert_eq!(sent(&mut input), vec![pointer(199, 50, 0)]);
        assert!(!input.drags());
        input.button_up(BUTTON_LEFT, &at((50.0, 25.0)));
        assert_eq!(sent(&mut input), vec![]);
    }

    /// At an edge another display of the guest's meets the drag stays the guest's, and at the
    /// other edges it may leave
    #[test]
    fn a_drag_toward_another_display_stays_in_the_guest() {
        let mut input = beside(&Arc::new(RightOfIt::default()));
        let image = at((0.0, 0.0)).image;
        input.last = Some(PointerAt {
            at: (199, 50),
            mode: (200, 100),
            buttons: BUTTON_LEFT,
        });
        assert!(!input.at_outer_edge(image, (200, 100)));
        input.last = Some(PointerAt {
            at: (0, 50),
            mode: (200, 100),
            buttons: BUTTON_LEFT,
        });
        assert!(input.at_outer_edge(image, (200, 100)));
    }

    /// Before the guest has a mode, or with a mode of no pixels, the pointer sends nothing
    #[test]
    fn before_the_guest_has_a_mode_the_pointer_sends_nothing() {
        for guest in [None, Some((0, 768)), Some((1024, 0))] {
            let mut input = Guest::default();
            let no_mode = At {
                guest,
                ..at((10.0, 10.0))
            };
            input.moved(&no_mode, true);
            input.button_down(BUTTON_LEFT, None, &no_mode);
            input.button_up(BUTTON_LEFT, &no_mode);
            assert_eq!(sent(&mut input), vec![], "{guest:?}");
        }
    }

    /// Moves are sent where the guest pixel changes, over the image alone: outside it only in a
    /// drag, held at the edge
    #[test]
    fn moves_are_sent_where_the_guest_pixel_changes() {
        let mut input = Guest::default();
        input.moved(&at((10.0, 10.0)), true);
        input.moved(&at((10.2, 10.2)), true);
        input.moved(&at((11.0, 10.0)), true);
        input.moved(&at((150.0, 10.0)), true);
        assert_eq!(
            sent(&mut input),
            vec![pointer(20, 20, 0), pointer(22, 20, 0)]
        );
        input.button_down(BUTTON_LEFT, None, &at((11.0, 10.0)));
        input.moved(&at((150.0, 10.0)), true);
        input.button_up(BUTTON_LEFT, &at((160.0, -5.0)));
        assert_eq!(
            sent(&mut input),
            vec![
                pointer(22, 20, BUTTON_LEFT),
                pointer(199, 20, BUTTON_LEFT),
                pointer(199, 0, 0)
            ]
        );
    }

    /// A button's up is sent though the event has no point the guest could be given, or the guest's
    /// mode has no pixels meanwhile: where the pointer was last sent, so the guest holds no button
    #[test]
    fn a_button_s_up_is_never_lost() {
        let no_point = At {
            point: None,
            ..at((0.0, 0.0))
        };
        let no_pixels = At {
            guest: Some((0, 100)),
            ..at((30.0, 10.0))
        };
        for lost in [no_point, no_pixels] {
            let mut input = Guest::default();
            input.button_down(BUTTON_LEFT, None, &at((20.0, 10.0)));
            input.button_up(BUTTON_LEFT, &lost);
            assert_eq!(
                sent(&mut input),
                vec![pointer(40, 20, BUTTON_LEFT), pointer(40, 20, 0)]
            );
        }
    }

    /// The modifiers an event carries reach the guest before the click it sends, and with none sent
    /// none do
    #[test]
    fn a_click_brings_the_modifiers_its_event_carries() {
        let mut input = Guest::default();
        let command = Some(FLAG_COMMAND);
        input.button_down(BUTTON_LEFT, command, &at((150.0, 10.0)));
        assert_eq!(sent(&mut input), vec![], "outside the image");
        input.button_down(BUTTON_LEFT, command, &at((20.0, 10.0)));
        assert_eq!(
            sent(&mut input),
            vec![
                ToHost::Key(KeyEvent::down(0xE3)),
                pointer(40, 20, BUTTON_LEFT)
            ]
        );
    }

    /// A drag past the image's edge drives the guest's mouse from where it is held once the guest
    /// hides its cursor there, where the window asks for it, and the desktop is told it is back
    #[test]
    fn a_drag_past_the_edge_goes_into_a_game_where_asked() {
        let (desktop, mouse) = (Arc::new(RightOfIt::default()), Arc::new(Mouse::default()));
        let mut input = Guest::with_links(
            Some(Arc::clone(&desktop) as Arc<dyn PointerBeyond>),
            Some(Arc::clone(&mouse) as Arc<dyn PointerMotion>),
        );
        assert!(!input.away_into_game(), "not away");
        input.button_down(BUTTON_LEFT, None, &at((90.0, 25.0)));
        input.moved(&at((99.9, 25.0)), true);
        assert_eq!(input.take_hold(), Some(Hold::Lock));
        assert!(!input.away_into_game(), "the guest shows its cursor");
        mouse.hide_for(0);
        input.away_into_game();
        mouse.hide_for(SETTLE_NS);
        assert!(input.away_into_game());
        assert_eq!(input.take_hold(), Some(Hold::Raw));
        assert!(!input.is_away() && input.game.is_on());
    }

    /// Each event goes to its callback, and a callback the host did not give takes nothing
    #[test]
    fn each_event_goes_to_its_callback() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let (p, k, s) = (Arc::clone(&log), Arc::clone(&log), Arc::clone(&log));
        let callbacks = WindowCallbacks {
            pointer: Some(Arc::new(move |x, y, width, height, buttons| {
                p.lock()
                    .push(format!("pointer {x} {y} {width} {height} {buttons}"));
            })),
            key: Some(Arc::new(move |usage, down| {
                k.lock().push(format!("key {usage:#x} {down}"));
            })),
            scroll: Some(Arc::new(move |e: ScrollEvent| {
                s.lock().push(format!(
                    "scroll {} {} {:?} {:?} {:?}",
                    e.dy, e.dx, e.phase, e.momentum, e.notches
                ));
            })),
            ..WindowCallbacks::default()
        };
        let scrolled = ToHost::Scroll(ScrollEvent {
            dy: 256,
            dx: -3,
            phase: ScrollPhase::Changed,
            momentum: MomentumPhase::None,
            notches: (1, 0),
        });
        let events = [
            pointer(3, 4, BUTTON_RIGHT),
            scrolled,
            ToHost::Key(KeyEvent::down(0x04)),
        ];
        for event in events {
            send(&callbacks, event);
            send(&WindowCallbacks::default(), event);
        }
        assert_eq!(
            *log.lock(),
            [
                "pointer 3 4 200 100 2",
                "scroll 256 -3 Changed None (1, 0)",
                "key 0x4 true",
            ]
        );
    }

    /// A guest desktop of display 0, the window's, and display 1 right of it, in the same mode,
    /// recording what it is told.
    #[derive(Default)]
    pub(crate) struct RightOfIt {
        /// The mode of both, the window's as the drag left it.
        mode: Mutex<(u16, u16)>,
        /// The pointer's column across both, and its row, while away.
        at: Mutex<Option<(f64, f64)>>,
        /// What it was told.
        told: Mutex<Vec<String>>,
    }

    impl RightOfIt {
        /// What it was told since it was last asked.
        pub(crate) fn told(&self) -> Vec<String> {
            std::mem::take(&mut *self.told.lock())
        }
    }

    impl PointerBeyond for RightOfIt {
        fn adjoins(&self, _at: (u16, u16), _mode: (u16, u16), outward: (i8, i8)) -> bool {
            outward == (1, 0)
        }

        fn leave(&self, at: (u16, u16), mode: (u16, u16)) -> bool {
            *self.mode.lock() = mode;
            *self.at.lock() = Some((f64::from(at.0) + 0.5, f64::from(at.1) + 0.5));
            true
        }

        fn moved(&self, by: (f64, f64), buttons: u32) -> crate::config::Landed {
            let mut at = self.at.lock();
            let Some(point) = at.as_mut() else {
                return crate::config::Landed::Lost;
            };
            *point = (point.0 + by.0, point.1 + by.1);
            let (x, y) = (point.0.floor() as u16, point.1.floor() as u16);
            let mode = *self.mode.lock();
            if x < mode.0 {
                self.told.lock().push(format!("0 {x},{y} {buttons}"));
                crate::config::Landed::Here { at: (x, y), mode }
            } else {
                let x = x - mode.0;
                self.told.lock().push(format!("1 {x},{y} {buttons}"));
                crate::config::Landed::Elsewhere
            }
        }

        fn come_back(&self) {
            self.told.lock().push("back".into());
        }

        fn dropped(&self) {
            self.told.lock().push("dropped".into());
        }
    }

    /// `desktop` past the image's edges.
    fn beside(desktop: &Arc<RightOfIt>) -> Guest {
        let beyond: Arc<dyn PointerBeyond> = desktop.clone();
        Guest::with_links(Some(beyond), None)
    }

    /// A drag toward the image's edge where the guest's desktop puts another display, within
    /// reach of it, goes on past it, the host's pointer held still: its motion and its button go to
    /// the desktop. A move with no button held stays the
    /// window's. Back over the window's display, out of reach of the edge, the drag is the
    /// window's again, the host's pointer let go there; its last button up while away lets the
    /// host's pointer go where it is ([`Hold::Free`]) and tells the desktop the drag dropped,
    /// which has the window under the guest's cursor put the host's pointer over it (where the
    /// window system lets it: not on Wayland), and the guest's cursor stays where the drag left
    /// it, so the window's next move is sent
    #[test]
    fn a_drag_at_a_shared_edge_goes_on_past_it_and_its_end_drops_there() {
        let desktop = Arc::new(RightOfIt::default());
        let mut input = beside(&desktop);
        input.moved(&at((99.9, 25.0)), true);
        assert_eq!(input.take_hold(), None, "no button held: the window's");
        assert!(!input.is_away());
        input.moved(&at((60.0, 25.0)), true);
        assert_eq!(input.take_hold(), None, "out of reach of the edge");
        assert_eq!(
            sent(&mut input),
            vec![pointer(199, 50, 0), pointer(120, 50, 0)]
        );
        input.button_down(BUTTON_LEFT, None, &at((60.0, 25.0)));
        input.moved(&at((75.0, 25.0)), true);
        assert_eq!(input.take_hold(), Some(Hold::Lock));
        assert!(input.is_away());
        assert_eq!(sent(&mut input), vec![pointer(120, 50, BUTTON_LEFT)]);
        assert_eq!(desktop.told(), ["0 150,50 1"]);
        // The motion, in points: two pixels each. A place the OS reports itself is ignored.
        input.moved_away((30.0, 1.0), &at((75.0, 25.0)));
        input.moved(&at((50.0, 25.0)), true);
        assert_eq!(desktop.told(), ["1 10,52 1"]);
        assert_eq!(sent(&mut input), vec![], "the window sends none of it");
        assert_eq!(input.take_hold(), None);
        // Back across the edge, then in, the button held: the host's pointer goes where the
        // guest's cursor is, and the drag is the window's.
        input.moved_away((-10.0, 0.0), &at((75.0, 25.0)));
        assert_eq!(input.take_hold(), None, "within reach of the edge");
        input.moved_away((-30.0, 0.0), &at((75.0, 25.0)));
        assert_eq!(desktop.told(), ["0 190,52 1", "0 130,52 1", "back"]);
        assert_eq!(input.take_hold(), Some(Hold::Unlock((65.25, 26.25))));
        assert!(!input.is_away());
        input.button_up(BUTTON_LEFT, &at((65.25, 26.25)));
        assert_eq!(sent(&mut input), vec![pointer(130, 52, 0)]);
        // Away again, the button comes up there: let go where it is, moved nowhere.
        input.button_down(BUTTON_LEFT, None, &at((90.0, 25.0)));
        input.moved(&at((99.9, 25.0)), true);
        assert_eq!(input.take_hold(), Some(Hold::Lock));
        input.moved_away((10.0, 0.0), &at((99.9, 25.0)));
        input.button_up(BUTTON_LEFT, &at((99.9, 25.0)));
        assert_eq!(
            desktop.told(),
            ["0 199,50 1", "1 19,50 1", "1 19,50 0", "dropped"]
        );
        assert_eq!(input.take_hold(), Some(Hold::Free));
        assert!(!input.is_away());
        assert_eq!(sent(&mut input), vec![pointer(180, 50, BUTTON_LEFT)]);
        input.moved(&at((65.25, 26.25)), true);
        assert_eq!(
            sent(&mut input),
            vec![pointer(130, 52, 0)],
            "the guest's cursor is elsewhere: sent"
        );
    }

    /// Driving `motion`, where there is one, once the guest hides its cursor.
    fn linked(motion: Option<Arc<Mouse>>) -> Guest {
        Guest::with_links(None, motion.map(|m| m as Arc<dyn PointerMotion>))
    }

    /// Moves and a drag past the image's edge, as the tablet hears them.
    fn desk_work(input: &mut Guest) -> Vec<ToHost> {
        input.moved(&at((20.0, 10.0)), true);
        input.moved(&at((40.0, 20.0)), true);
        input.button_down(BUTTON_RIGHT, None, &at((40.0, 20.0)));
        input.moved(&at((150.0, 10.0)), true);
        input.button_up(BUTTON_RIGHT, &at((150.0, 10.0)));
        input.moved(&at((60.0, 30.0)), true);
        sent(input)
    }

    /// Outside a game the tablet hears exactly what it hears with no guest's mouse, and the
    /// guest's mouse nothing: with the keyboard while the guest shows its cursor, or hides it for
    /// less than the settle past the hide's first move, however long the hide, and without the
    /// keyboard however long it hides it
    #[test]
    fn the_tablet_s_events_are_unchanged_outside_a_game() {
        let plain = desk_work(&mut linked(None));
        assert!(!plain.is_empty());
        for hidden in [None, Some(SETTLE_NS - 1), Some(20 * SETTLE_NS)] {
            let mouse = Arc::new(Mouse::default());
            *mouse.hidden.lock() = hidden;
            let mut input = linked(Some(Arc::clone(&mouse)));
            assert_eq!(desk_work(&mut input), plain, "hidden for {hidden:?}");
            assert_eq!(input.take_hold(), None);
            assert_eq!(mouse.take(), vec![]);
        }
        // Without the keyboard: moves alone, as a click gives the window the keyboard; the hide
        // outlives its first move by the settle and more.
        let mouse = Arc::new(Mouse::default());
        let mut input = linked(Some(Arc::clone(&mouse)));
        for (n, x) in [(0, 20.0), (2, 150.0), (40, 60.0)] {
            mouse.hide_for(n * SETTLE_NS);
            input.moved(&at((x, 10.0)), false);
        }
        assert_eq!(
            sent(&mut input),
            vec![pointer(40, 20, 0), pointer(120, 20, 0)]
        );
        assert_eq!(input.take_hold(), None);
        assert_eq!(mouse.take(), vec![]);
    }

    /// With the keyboard, once the guest's hide of its cursor has outlived the hide's first move,
    /// which the tablet takes, by the settle, the host's pointer is held still where it is, and its
    /// motion, by whole counts, drives the guest's mouse, however far: the tablet hears nothing.
    /// Once the guest shows its cursor the pointer is the window's again, let go over the guest's
    /// cursor on the window's display, else where it was held
    #[test]
    fn a_hidden_cursor_s_motion_drives_the_guest_s_mouse_until_it_shows() {
        let mouse = Arc::new(Mouse::default());
        let mut input = linked(Some(Arc::clone(&mouse)));
        mouse.hide_for(0);
        input.moved(&at((98.0, 10.0)), true);
        assert_eq!(input.take_hold(), None, "the hide's first move");
        assert_eq!(sent(&mut input), vec![pointer(196, 20, 0)], "the tablet's");
        mouse.hide_for(SETTLE_NS);
        input.moved(&at((99.0, 10.0)), true);
        assert_eq!(input.take_hold(), Some(Hold::Raw));
        assert!(input.is_locked() && input.game.is_on());
        input.drive((500.0, 0.0), &at((99.0, 10.0)));
        input.drive((300.5, -2.0), &at((99.0, 10.0)));
        input.drive((0.5, 0.0), &at((99.0, 10.0)));
        input.moved(&at((10.0, 10.0)), true);
        assert_eq!(
            mouse.take(),
            vec![((500, 0), 0, 0), ((300, -2), 0, 0), ((1, 0), 0, 0)]
        );
        assert_eq!(sent(&mut input), vec![], "the tablet hears nothing");
        // The guest shows its cursor at pixel (50, 40) of the window's display.
        mouse.show();
        input.cursor_changed(&At {
            cursor: Some((50, 40)),
            ..at((99.0, 10.0))
        });
        assert_eq!(input.take_hold(), Some(Hold::Unlock((25.25, 20.25))));
        assert!(!input.is_locked());
        input.moved(&at((25.25, 20.25)), true);
        input.moved(&at((30.0, 20.25)), true);
        assert_eq!(
            sent(&mut input),
            vec![pointer(50, 40, 0), pointer(60, 40, 0)]
        );
        // Hidden again, then shown on another display, seen at the next motion.
        mouse.hide_for(0);
        input.moved(&at((30.0, 21.0)), true);
        assert_eq!(
            sent(&mut input),
            vec![pointer(60, 42, 0)],
            "the hide's first move"
        );
        mouse.hide_for(SETTLE_NS);
        input.moved(&at((30.0, 20.0)), true);
        assert_eq!(input.take_hold(), Some(Hold::Raw));
        mouse.show();
        input.drive((3.0, 0.0), &at((30.0, 20.0)));
        assert_eq!(mouse.take(), vec![((3, 0), 0, 0)]);
        assert_eq!(input.take_hold(), Some(Hold::Unlock((30.0, 20.0))));
        assert!(!input.game.is_on());
    }

    /// A key that types makes the hide after it wait for longer, whichever way the window heard of
    /// it: a letter does, a modifier, Caps Lock, Escape, a function key, a key's up and one with
    /// Command or Control held do not
    #[test]
    fn a_key_that_types_makes_the_hide_after_it_wait() {
        const A: u16 = 0x04;
        for (keys, waits) in [
            (vec![KeyEvent::down(A), KeyEvent::up(A)], true),
            (vec![KeyEvent::up(A)], false),
            (vec![KeyEvent::down(0xE1), KeyEvent::up(0xE1)], false),
            (KeyEvent::caps_lock_pressed().to_vec(), false),
            (vec![KeyEvent::down(0x50)], true),
            (vec![KeyEvent::down(keys::USAGE_ESCAPE)], false),
            (vec![KeyEvent::down(0x3A), KeyEvent::down(0x45)], false),
            (vec![KeyEvent::down(0x68), KeyEvent::down(0x73)], false),
            (vec![], false),
        ] {
            let mouse = Arc::new(Mouse::default());
            let mut input = linked(Some(Arc::clone(&mouse)));
            input.send_keys(keys.clone());
            mouse.hide_for(0);
            input.moved(&at((30.0, 10.0)), true);
            mouse.hide_for(SETTLE_NS);
            input.moved(&at((31.0, 10.0)), true);
            assert_eq!(input.take_hold().is_none(), waits, "{keys:?}");
        }
        for held in [0xE0, 0xE3, 0xE4, 0xE7] {
            let mouse = Arc::new(Mouse::default());
            let mut input = linked(Some(Arc::clone(&mouse)));
            let modifier = input.keys.key_down(held, false);
            input.send_keys(modifier);
            let key = input.keys.key_down(A, false);
            input.send_keys(key);
            mouse.hide_for(0);
            input.moved(&at((30.0, 10.0)), true);
            mouse.hide_for(SETTLE_NS);
            input.moved(&at((31.0, 10.0)), true);
            assert_eq!(input.take_hold(), Some(Hold::Raw), "{held:#x} held");
        }
    }

    /// `input`'s pointer moves each ms from `from` to `to` ms into a hide of the guest's cursor, one
    /// point a move there and back, or drives `mouse` where it does; whether it drove it at any.
    fn moves_at_1000_hz(input: &mut Guest, mouse: &Mouse, from: u64, to: u64) -> bool {
        let mut drove = false;
        for ms in from..to {
            mouse.hide_for(ms * 1_000_000);
            let at = at((20.0 + (ms % 40) as f64, 10.0));
            if input.game.is_on() {
                drove = true;
                input.drive((1.0, 0.0), &at);
            } else {
                input.moved(&at, true);
            }
        }
        drove
    }

    /// The person shakes the pointer to find it, and the guest hides its cursor for the large one it
    /// draws: every place goes to the tablet, and nothing to the guest's mouse, for as long as the
    /// shake lasts, 11 s here, a click or a step of the wheel each 25 ms meanwhile
    #[test]
    fn a_shaken_pointer_stays_the_tablet_s() {
        let mouse = Arc::new(Mouse::default());
        let mut input = linked(Some(Arc::clone(&mouse)));
        for ms in 0..11_000 {
            if ms >= 1_000 {
                mouse.hide_for((ms - 1_000) * 1_000_000);
            }
            let (at, now) = (
                at(sweep(ms, 50.0, 100)),
                MonoTime::from_nanos((1_000 + ms) * 1_000_000),
            );
            input.moved_at(&at, true, now);
            match ms % 50 {
                10 => input.button_down(BUTTON_LEFT, None, &at),
                20 => input.button_up(BUTTON_LEFT, &at),
                // A wheel's step says where the pointer is once more.
                35 => input.moved_at(&at, true, now),
                _ => {}
            }
            assert_eq!(input.take_hold(), None, "{ms} ms");
        }
        mouse.show();
        input.cursor_changed(&at((30.0, 25.0)));
        assert_eq!(input.take_hold(), None, "the pointer was never held");
        assert_eq!(mouse.take(), vec![]);
        let sent = sent(&mut input);
        assert_eq!(sent.last(), Some(&pointer(41, 50, 0)));
        let downs = |event: &ToHost| matches!(event, ToHost::Pointer(p) if p.buttons != 0);
        let clicks = sent.windows(2).filter(|w| !downs(&w[0]) && downs(&w[1]));
        assert_eq!(clicks.count(), 220, "each click the tablet's");
    }

    /// The person types, the guest hides its cursor for it and takes nothing for 5.6 s, the mouse
    /// moving 1,000 times a second all the while; then it goes on and shows the cursor. Nothing
    /// locks the pointer: each place goes to the tablet, the last the host's own, and the guest's
    /// mouse is sent nothing
    #[test]
    fn a_guest_gone_for_seconds_after_typing_takes_no_pointer() {
        let mouse = Arc::new(Mouse::default());
        let mut input = linked(Some(Arc::clone(&mouse)));
        input.send_keys([KeyEvent::down(0x04), KeyEvent::up(0x04)]);
        mouse.stands.store(true, Ordering::Relaxed);
        assert!(!moves_at_1000_hz(&mut input, &mouse, 0, 5_600));
        // It goes on, and shows the cursor within the second an answering guest may take.
        mouse.stands.store(false, Ordering::Relaxed);
        assert!(!moves_at_1000_hz(&mut input, &mouse, 5_600, 5_700));
        mouse.show();
        input.cursor_changed(&at((39.0, 10.0)));
        assert_eq!(input.take_hold(), None, "the pointer was never held");
        assert_eq!(mouse.take(), vec![]);
        let places = sent(&mut input);
        assert_eq!(places.last(), Some(&pointer(2 * (20 + 5_699 % 40), 20, 0)));
    }

    /// A guest that takes nothing any more while the pointer drives its mouse has it let go 5 s
    /// later, and what it was not sent of the motion forgotten; the tablet has the pointer from
    /// there, for the rest of that hide, the guest standing or going on, to the host's own place.
    /// The guest's next hide is a game's
    #[test]
    fn a_guest_gone_for_seconds_in_a_lock_gives_the_pointer_back() {
        let mouse = Arc::new(Mouse::default());
        let mut input = linked(Some(Arc::clone(&mouse)));
        assert!(!moves_at_1000_hz(&mut input, &mouse, 0, 50));
        assert!(moves_at_1000_hz(&mut input, &mouse, 50, 100));
        assert_eq!(input.take_hold(), Some(Hold::Raw));
        mouse.stands.store(true, Ordering::Relaxed);
        for ms in 0..5_000 {
            mouse.unanswered.store(ms * 1_000_000, Ordering::Relaxed);
            moves_at_1000_hz(&mut input, &mouse, 100 + ms, 101 + ms);
            assert_eq!(input.take_hold(), None, "{ms} ms");
        }
        mouse.unanswered.store(5_000_000_000, Ordering::Relaxed);
        moves_at_1000_hz(&mut input, &mouse, 5_100, 5_101);
        assert!(matches!(input.take_hold(), Some(Hold::Unlock(_))));
        assert_eq!(mouse.motion_ended.load(Ordering::Relaxed), 1);
        sent(&mut input);
        mouse.take();
        assert!(!moves_at_1000_hz(&mut input, &mouse, 5_101, 5_700));
        // It goes on and keeps its cursor hidden for a while.
        mouse.stands.store(false, Ordering::Relaxed);
        mouse.unanswered.store(0, Ordering::Relaxed);
        assert!(!moves_at_1000_hz(&mut input, &mouse, 5_700, 8_000));
        let places = sent(&mut input);
        assert_eq!(places.last(), Some(&pointer(2 * (20 + 7_999 % 40), 20, 0)));
        mouse.show();
        input.cursor_changed(&at((59.0, 10.0)));
        assert_eq!(input.take_hold(), None);
        assert_eq!(mouse.take(), vec![], "nothing for its mouse to jump by");
        assert!(
            moves_at_1000_hz(&mut input, &mouse, 0, 100),
            "the next hide"
        );
    }

    /// However a lock ends, the motion the guest was not sent is forgotten: at its show, the
    /// release chord, a refused lock and the keyboard's loss
    #[test]
    fn every_end_of_a_lock_ends_the_motion() {
        let ends: [fn(&mut Guest, &Mouse); 4] = [
            |input, mouse| {
                mouse.show();
                input.cursor_changed(&at((30.0, 10.0)));
            },
            |input, _| input.release(),
            |input, _| input.lock_refused(),
            |input, _| input.let_go(),
        ];
        for (n, end) in ends.into_iter().enumerate() {
            let mouse = Arc::new(Mouse::default());
            let mut input = linked(Some(Arc::clone(&mouse)));
            assert!(moves_at_1000_hz(&mut input, &mouse, 0, 100));
            assert_eq!(mouse.motion_ended.load(Ordering::Relaxed), 0);
            end(&mut input, &mouse);
            assert!(!input.is_locked());
            assert_eq!(mouse.motion_ended.load(Ordering::Relaxed), 1, "end {n}");
        }
    }

    /// A game's lock ends as the VM or its picture stands, a key held then lifted, the pointer let go
    /// where it was held; neither the game nor a drag takes it meanwhile, and the game has it again
    /// once the VM goes on
    #[test]
    fn a_vm_that_stands_holds_no_pointer() {
        let mouse = Arc::new(Mouse::default());
        let desktop = Arc::new(RightOfIt::default());
        let mut input = Guest::with_links(
            Some(Arc::clone(&desktop) as Arc<dyn PointerBeyond>),
            Some(Arc::clone(&mouse) as Arc<dyn PointerMotion>),
        );
        let into_the_game = |input: &mut Guest| {
            mouse.hide_for(0);
            input.moved(&at((30.0, 10.0)), true);
            mouse.hide_for(SETTLE_NS);
            input.moved(&at((31.0, 10.0)), true);
            input.take_hold()
        };
        assert_eq!(into_the_game(&mut input), Some(Hold::Raw));
        let down = input.keys.key_down(0x04, false);
        assert!(down.is_some());
        input.stands(true);
        assert_eq!(input.take_hold(), Some(Hold::Unlock((31.0, 10.0))));
        assert!(!input.is_locked() && !input.keys.is_held(0x04));
        assert_eq!(into_the_game(&mut input), None);
        input.button_down(BUTTON_LEFT, None, &at((90.0, 25.0)));
        input.moved(&at((99.9, 25.0)), true);
        assert_eq!(input.take_hold(), None);
        input.button_up(BUTTON_LEFT, &at((99.9, 25.0)));
        input.stands(true);
        input.stands(false);
        assert_eq!(into_the_game(&mut input), Some(Hold::Raw));
    }

    /// A button comes up by the route it went down by, held across either switch: one pressed on
    /// the tablet before the guest's mouse is driven comes up on the tablet where it last was; one
    /// pressed through the guest's mouse comes up through it after the guest shows its cursor
    #[test]
    fn a_button_held_across_the_switch_comes_up_by_its_own_route() {
        let mouse = Arc::new(Mouse::default());
        let mut input = linked(Some(Arc::clone(&mouse)));
        input.button_down(BUTTON_RIGHT, None, &at((20.0, 10.0)));
        assert_eq!(sent(&mut input), vec![pointer(40, 20, BUTTON_RIGHT)]);
        mouse.hide_for(0);
        input.moved(&at((21.0, 10.0)), true);
        assert_eq!(
            sent(&mut input),
            vec![pointer(42, 20, BUTTON_RIGHT)],
            "the hide's first move, the tablet's drag"
        );
        mouse.hide_for(SETTLE_NS);
        input.moved(&at((21.0, 10.0)), true);
        assert_eq!(input.take_hold(), Some(Hold::Raw));
        input.drive((4.0, 0.0), &at((21.0, 10.0)));
        input.button_down(BUTTON_LEFT, None, &at((21.0, 10.0)));
        input.drive((1.0, 1.0), &at((21.0, 10.0)));
        input.button_up(BUTTON_RIGHT, &at((21.0, 10.0)));
        assert_eq!(
            mouse.take(),
            vec![
                ((4, 0), 0, 0),
                ((0, 0), 0, BUTTON_LEFT),
                ((1, 1), 0, BUTTON_LEFT)
            ]
        );
        assert_eq!(
            sent(&mut input),
            vec![pointer(42, 20, 0)],
            "the tablet's comes up there"
        );
        mouse.show();
        input.cursor_changed(&at((21.0, 10.0)));
        assert_eq!(input.take_hold(), Some(Hold::Unlock((21.0, 10.0))));
        input.button_up(BUTTON_LEFT, &at((21.0, 10.0)));
        assert_eq!(
            mouse.take(),
            vec![((0, 0), 0, 0)],
            "the mouse's comes up there"
        );
        assert_eq!(sent(&mut input), vec![]);
        input.button_down(BUTTON_LEFT, None, &at((21.0, 10.0)));
        assert_eq!(sent(&mut input), vec![pointer(42, 20, BUTTON_LEFT)]);
        assert_eq!(mouse.take(), vec![]);
    }

    /// A cursor hidden until the mouse moves, as macOS hides it while text is typed, shows at the
    /// hide's first move, which the tablet takes: the guest's mouse is never driven and the
    /// tablet hears every move, however long each hide
    #[test]
    fn a_cursor_hidden_until_the_mouse_moves_drives_nothing() {
        let mouse = Arc::new(Mouse::default());
        let mut input = linked(Some(Arc::clone(&mouse)));
        for (typed, x, pixel) in [(2, 20.0, 40), (9, 40.0, 80)] {
            mouse.hide_for(typed * 1_000_000_000);
            input.moved(&at((x, 10.0)), true);
            // The guest shows its cursor at that move.
            mouse.show();
            input.cursor_changed(&at((x, 10.0)));
            input.moved(&at((x + 1.0, 10.0)), true);
            assert_eq!(input.take_hold(), None, "typed for {typed} s");
            assert!(!input.is_locked() && !input.game.is_on());
            assert_eq!(
                sent(&mut input),
                vec![pointer(pixel, 20, 0), pointer(pixel + 2, 20, 0)],
                "every move the tablet's"
            );
        }
        assert_eq!(mouse.take(), vec![]);
    }
}
