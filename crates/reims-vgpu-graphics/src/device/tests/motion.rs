//! A pointer for games (docs/graphics-kext/design.md, "A pointer for games"): the offer of
//! `POINTER_MOTION`, the guest's cursor hidden on every display it sees (but on its way to the
//! next), and the `POINTER_MOTION`s a window's captured pointer sends, in their order, joined
//! while the ring has no room, a press or a release never lost; and the `SCROLL`s a window sends
//! the guest's devices that scroll (docs/graphics-kext/design.md, "Scrolling").

use super::*;

/// A host that offers `POINTER_MOTION`, as one with a window does, and records what the device
/// told it of the control completion ring.
struct MotionHost {
    degraded: Arc<Mutex<Vec<RingDegradation>>>,
    /// The guest's CPU is emulated.
    emulated: bool,
}

impl Host for MotionHost {
    fn raise_interrupt(&self, _vector: u32) {}
    fn features(&self) -> u64 {
        RGFX_FEATURE_POINTER_MOTION
    }
    fn ring_degraded(&self, kind: RingDegradation) {
        self.degraded.lock().push(kind);
    }
    fn guest_cpu_emulated(&self) -> bool {
        self.emulated
    }
}

/// A rig of `count` displays whose host offers `POINTER_MOTION`.
fn motion_rig(count: usize) -> Rig {
    motion_rig_of(count, false)
}

/// [`motion_rig`], its guest's CPU `emulated` or the host's own.
fn motion_rig_of(count: usize, emulated: bool) -> Rig {
    let degraded = Arc::new(Mutex::new(Vec::new()));
    let host = MotionHost {
        degraded: Arc::clone(&degraded),
        emulated,
    };
    let mut rig = Rig::with_displays(Box::new(host), Lanes::default(), count);
    rig.degraded = degraded;
    rig
}

/// The guest's driver takes the bits `bits` of `FEATURES_HI` and starts the device.
fn take_and_start(rig: &Rig, bits: u64) {
    rig.device
        .mmio_write(RGFX_REG_DRIVER_FEATURES_HI.into(), (bits >> 32) as u32);
    rig.start();
}

/// A `MOVE_CURSOR` of `display` to (`x`, `y`), shown or hidden.
fn cursor_of(display: u32, x: i32, y: i32, visible: bool) -> Vec<u8> {
    RgfxMoveCursor {
        header: RgfxMsgHeader {
            r#type: RGFX_CMD_MOVE_CURSOR,
            ..Default::default()
        },
        display,
        x,
        y,
        visible: u32::from(visible),
    }
    .as_bytes()
    .to_vec()
}

/// Sends `command`, a `MOVE_CURSOR`, and waits for the control thread to have carried it out: it
/// carries out the answered `GET_DISPLAYS` after it.
fn moved(rig: &mut Rig, command: Vec<u8>) {
    rig.send(command);
    rig.send(get_displays());
    rig.event().expect("DISPLAYS");
}

/// The next event, as a `POINTER_MOTION`: its motion, wheel and buttons.
fn motion(rig: &mut Rig) -> (i32, i32, i32, u32) {
    let m = RgfxPointerMotion::read_from_bytes(&rig.event().expect("a POINTER_MOTION")).unwrap();
    assert_eq!(
        (m.header.r#type, m.header.size, m.header.seqno),
        (RGFX_EVT_POINTER_MOTION, 32, 0)
    );
    (m.dx, m.dy, m.wheel, m.buttons)
}

/// `POINTER_MOTION` (`FEATURES_HI` bit 19) is offered where the host offers it, on a device of one
/// display as of several, and only there can the guest take it
#[test]
fn pointer_motion_is_offered_where_the_host_offers_it() {
    let rig = motion_rig(1);
    let hi = rig.device.mmio_read(RGFX_REG_FEATURES_HI.into());
    assert_eq!(hi, (RGFX_FEATURE_POINTER_MOTION >> 32) as u32);
    let plain = Rig::new();
    assert_eq!(plain.device.mmio_read(RGFX_REG_FEATURES_HI.into()), 0);
    take_and_start(&plain, RGFX_FEATURE_POINTER_MOTION);
    assert_eq!(
        plain.device.mmio_read(RGFX_REG_DRIVER_FEATURES_HI.into()),
        0,
        "a host that does not offer it gives it to no guest"
    );
}

/// A guest that did not take `POINTER_MOTION` (a kext built before it, the option ROM,
/// Ambrosia's module) is sent no `POINTER_MOTION`, and its hidden cursor drives nothing: the
/// window's pointer stays the tablet's, as before
#[test]
fn a_guest_that_did_not_take_pointer_motion_gets_none() {
    let mut rig = motion_rig(1);
    rig.start();
    let link = rig.device.pointer_link();
    moved(&mut rig, cursor_of(0, 10, 10, false));
    assert_eq!(link.cursor_hidden_for(), None);
    assert!(!link.motion(5, 6, 0, 0), "the guest takes no motion");
    assert!(rig.quiet_for(200), "nothing sent");
}

/// The guest's hidden cursor drives the motion only once it hides it on every display it sees:
/// not before it has moved it, not while any display shows it, and from the first show on, a
/// hide starts the count again, so a hide and show in a row (WindowServer at its start, or the
/// cursor going from one display to the next) never holds for long
#[test]
fn the_cursor_is_hidden_once_every_display_it_sees_hides_it() {
    let mut rig = motion_rig(2);
    take_and_start(
        &rig,
        RGFX_FEATURE_POINTER_MOTION | RGFX_FEATURE_MULTI_DISPLAY,
    );
    let link = rig.device.pointer_link();
    assert_eq!(link.cursor_hidden_for(), None, "never moved");
    moved(&mut rig, cursor_of(0, 10, 10, true));
    assert_eq!(link.cursor_hidden_for(), None, "shown on display 0");
    // Onto display 1: hidden on 0, shown on 1.
    moved(&mut rig, cursor_of(0, 10, 10, false));
    let flicker = link.cursor_hidden_for();
    assert!(flicker.is_some(), "hidden between the two");
    moved(&mut rig, cursor_of(1, 5, 5, true));
    assert_eq!(link.cursor_hidden_for(), None, "shown on display 1");
    // A game hides it.
    moved(&mut rig, cursor_of(1, 5, 5, false));
    std::thread::sleep(Duration::from_millis(60));
    let hidden = link.cursor_hidden_for().expect("hidden on both");
    assert!(hidden >= 60_000_000, "counted from the hide: {hidden} ns");
    // Hidden again on display 1 keeps the count.
    moved(&mut rig, cursor_of(1, 6, 6, false));
    assert!(link.cursor_hidden_for().unwrap() >= hidden);
    moved(&mut rig, cursor_of(0, 1, 1, true));
    assert_eq!(link.cursor_hidden_for(), None, "shown on display 0");
    // Hidden again after the show: counted from this hide, however long a busy host takes over it.
    let before = now_ns();
    moved(&mut rig, cursor_of(0, 1, 1, false));
    let again = link.cursor_hidden_for().expect("hidden on both again");
    let most = now_ns() - before;
    assert!(
        again <= most,
        "counted from the new hide: {again} of {most} ns"
    );
}

/// Checks that `link`'s cursor is hidden and that the hide counts as a crossing's does, from
/// [`CROSSING_HIDE_NS`] after its `POINTER_OVER`, told after `before`: nothing, but where a busy
/// host took longer than that to get here.
#[track_caller]
fn assert_counts_from_the_crossing(link: &PointerLink, before: u64, why: &str) {
    let hidden = link.cursor_hidden_for();
    let most = (now_ns() - before).saturating_sub(CROSSING_HIDE_NS);
    assert!(
        hidden.is_some_and(|ns| ns <= most),
        "{why}: {hidden:?} of {most} ns"
    );
}

/// A crossing's hide is the cursor going from one display to the next: while a `POINTER_OVER`
/// has yet to show the cursor on the pointer's display, the cursor hidden on every display counts
/// from a second after it at the earliest, so a slow guest's crossing (an arm64 guest under TCG
/// shows it up to half a second later) never drives the guest's mouse mid-drag; once the cursor
/// shows there, a hide counts from itself again; and a crossing that never shows it holds the
/// count off for that second alone
#[test]
fn a_crossing_s_hide_is_not_a_game_s() {
    let mut rig = motion_rig(2);
    take_and_start(
        &rig,
        RGFX_FEATURE_POINTER_MOTION | RGFX_FEATURE_MULTI_DISPLAY | RGFX_FEATURE_POINTER_OVER,
    );
    let link = rig.device.pointer_link();
    moved(&mut rig, cursor_of(0, 10, 10, true));
    let over = |rig: &mut Rig| {
        let event = rig.event().expect("a POINTER_OVER");
        let p = RgfxPointerOver::read_from_bytes(&event).unwrap();
        assert_eq!(p.header.r#type, RGFX_EVT_POINTER_OVER);
    };
    // The pointer over display 1: the guest hides its cursor on display 0 on its way there.
    let before = now_ns();
    assert!(!link.pointer_at(1, 5, 5, 0), "held for the crossing");
    over(&mut rig);
    moved(&mut rig, cursor_of(0, 10, 10, false));
    std::thread::sleep(Duration::from_millis(60));
    assert_counts_from_the_crossing(&link, before, "hidden, but on its way to display 1");
    moved(&mut rig, cursor_of(1, 5, 5, true));
    assert_eq!(link.cursor_hidden_for(), None, "shown on display 1");
    // A game hides it there, no crossing under way: counted from the hide.
    moved(&mut rig, cursor_of(1, 5, 5, false));
    std::thread::sleep(Duration::from_millis(60));
    assert!(
        link.cursor_hidden_for().unwrap() >= 60_000_000,
        "a game's hide counts from itself"
    );
    // A crossing onto display 0 that never shows the cursor there: the count waits a second.
    let before = now_ns();
    assert!(!link.pointer_at(0, 7, 7, 0), "held for the crossing");
    over(&mut rig);
    assert_counts_from_the_crossing(&link, before, "a crossing under way");
    std::thread::sleep(Duration::from_millis(1060));
    assert!(
        link.cursor_hidden_for().unwrap() >= 50_000_000,
        "counted from a second after the POINTER_OVER"
    );
}

/// A guest that sees display 0 alone (it did not take `MULTI_DISPLAY`) hides its cursor where
/// display 0 hides it
#[test]
fn a_guest_that_sees_one_display_hides_its_cursor_there() {
    let mut rig = motion_rig(2);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    let link = rig.device.pointer_link();
    moved(&mut rig, cursor_of(0, 10, 10, false));
    assert!(link.cursor_hidden_for().is_some());
}

/// A `HIDDEN_PLACES` saying the guest reports where its hidden cursor goes (`reports`), or not,
/// carried out: it carries out the answered `GET_DISPLAYS` after it.
fn hidden_places(rig: &mut Rig, reports: bool) {
    let command = RgfxHiddenPlaces {
        header: RgfxMsgHeader {
            r#type: RGFX_CMD_HIDDEN_PLACES,
            ..Default::default()
        },
        reports: u32::from(reports),
        reserved_14: 0,
    };
    moved(rig, command.as_bytes().to_vec());
}

/// The next event, as a `POINTER_LOOK`: its display.
fn look(rig: &mut Rig) -> u32 {
    let l = RgfxPointerLook::read_from_bytes(&rig.event().expect("a POINTER_LOOK")).unwrap();
    assert_eq!(
        (
            l.header.r#type,
            l.header.size,
            l.header.seqno,
            l.reserved_14
        ),
        (RGFX_EVT_POINTER_LOOK, 24, 0, 0)
    );
    l.display
}

/// A guest that reports where its hidden cursor goes (`HIDDEN_PLACES`) has a hide counted as a
/// game's only once it reports its hidden cursor at a new place (a `MOVE_CURSOR` of the cursor
/// still hidden): the tablet's moves of a game's hidden cursor move it (lane sharecur, potluck
/// jobs 78716 and 78811). Until then the window's pointer is the tablet's, and each
/// move of it over the window sends `POINTER_LOOK`, one every 50 ms at most, which has the guest
/// read where its hidden cursor went; none goes while the cursor shows, nor once it followed.
/// A show, and the next hide, count afresh
#[test]
fn a_hide_whose_cursor_follows_the_tablet_is_a_games() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    let link = rig.device.pointer_link();
    hidden_places(&mut rig, true);
    link.tablet_moved(0);
    assert!(
        rig.quiet_for(20),
        "no look before the guest moved its cursor"
    );
    moved(&mut rig, cursor_of(0, 100, 100, true));
    link.tablet_moved(0);
    assert!(rig.quiet_for(20), "no look while it shows");
    moved(&mut rig, cursor_of(0, 100, 100, false));
    assert_eq!(
        link.cursor_hidden_for(),
        None,
        "a hide the tablet has not moved"
    );
    let before = now_ns();
    link.tablet_moved(0);
    assert_eq!(look(&mut rig), 0);
    link.tablet_moved(0);
    // On a busy host the second move can come once the next look is due.
    let soon = now_ns() - before < LOOK_EVERY_NS;
    assert!(rig.quiet_for(20) || !soon, "one look every 50 ms at most");
    moved(&mut rig, cursor_of(0, 100, 100, false));
    assert_eq!(
        link.cursor_hidden_for(),
        None,
        "reported where the hide left it"
    );
    moved(&mut rig, cursor_of(0, 130, 115, false));
    assert!(
        link.cursor_hidden_for().is_some(),
        "reported where the tablet put it: a game's"
    );
    std::thread::sleep(Duration::from_millis(60));
    link.tablet_moved(0);
    assert!(rig.quiet_for(20), "no look once it followed");
    moved(&mut rig, cursor_of(0, 140, 120, true));
    assert_eq!(link.cursor_hidden_for(), None, "shown");
    moved(&mut rig, cursor_of(0, 140, 120, false));
    assert_eq!(link.cursor_hidden_for(), None, "a new hide counts afresh");
    link.tablet_moved(0);
    assert_eq!(look(&mut rig), 0, "and looks at its first move");
}

/// A hide whose cursor stays where the hide left it while the tablet moves is a system
/// recording's: macOS draws the cursor into the recording and leaves the hidden cursor's place
/// alone (lane sharecur, potluck job 78811, x86-64 26.7.2). It is never counted a game's,
/// so the window's pointer stays the tablet's, absolute, and the guest is asked again every 50 ms
/// while the tablet moves
#[test]
fn a_hide_whose_cursor_stays_put_under_the_tablet_is_no_games() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    let link = rig.device.pointer_link();
    hidden_places(&mut rig, true);
    moved(&mut rig, cursor_of(0, 2922, 1952, true));
    moved(&mut rig, cursor_of(0, 2922, 1952, false));
    for _ in 0..3 {
        link.tablet_moved(0);
        assert_eq!(look(&mut rig), 0);
        assert_eq!(link.cursor_hidden_for(), None, "never a game's");
        std::thread::sleep(Duration::from_millis(60));
    }
}

/// The next event, as a `POINTER_OVER`: its display.
fn told(rig: &mut Rig) -> u32 {
    let p = RgfxPointerOver::read_from_bytes(&rig.event().expect("a POINTER_OVER")).unwrap();
    assert_eq!(p.header.r#type, RGFX_EVT_POINTER_OVER);
    p.display
}

/// A rig of `count` displays whose guest took `POINTER_MOTION`, `MULTI_DISPLAY` and
/// `POINTER_OVER`, reports where its hidden cursor goes, and showed its cursor on display 0, then
/// hid it there: the hide of a recording of its screen, as no report has shown its hidden cursor
/// following the tablet.
fn recording_rig(count: usize) -> Rig {
    let mut rig = motion_rig(count);
    take_and_start(
        &rig,
        RGFX_FEATURE_POINTER_MOTION | RGFX_FEATURE_MULTI_DISPLAY | RGFX_FEATURE_POINTER_OVER,
    );
    hidden_places(&mut rig, true);
    moved(&mut rig, cursor_of(0, 10, 10, true));
    moved(&mut rig, cursor_of(0, 10, 10, false));
    rig
}

/// macOS hides the cursor on every display for as long as it records or shares the screen, so
/// no `MOVE_CURSOR` shows it on the display a `POINTER_OVER` takes it to. For a guest that
/// reports where its hidden cursor goes, in a hide that is no game's, the `POINTER_OVER` posted
/// is the crossing carried out: each display the pointer comes over is told, the one the cursor
/// last showed on too, the crossing's own position is held as any crossing's, and the next goes
/// on; where the cursor shows next is where it is
#[test]
fn a_recording_s_hidden_cursor_crosses_to_every_display() {
    let mut rig = recording_rig(3);
    let link = rig.device.pointer_link();
    for display in [1, 0, 2, 0, 1] {
        assert!(
            !link.pointer_at(display, 5, 5, 0),
            "the crossing's own position over display {display}"
        );
        assert_eq!(told(&mut rig), display);
        assert!(
            link.pointer_at(display, 6, 6, 0),
            "the next position over display {display} goes on"
        );
        assert!(rig.quiet_for(20), "told once");
    }
    assert_eq!(
        link.cursor_hidden_for(),
        None,
        "a recording's hide, no game's"
    );
    moved(&mut rig, cursor_of(2, 5, 5, true));
    assert!(
        link.pointer_at(2, 6, 6, 0),
        "shown on display 2: the cursor is there"
    );
    assert!(rig.quiet_for(20), "nothing told");
}

/// A recording's crossing whose `POINTER_OVER` finds the control completion ring full is owed,
/// and the pointer's positions over the new display are held until it goes at the next refresh,
/// which carries the crossing out
#[test]
fn a_recording_s_owed_crossing_is_carried_out_once_posted() {
    let mut rig = recording_rig(2);
    // 24-byte answers: the 32 KiB ring holds 1365 of them.
    let count = 1400;
    for _ in 0..count {
        rig.send(vblank(0));
    }
    assert!(
        eventually(|| !rig.degraded.lock().is_empty()),
        "the ring never filled"
    );
    let link = rig.device.pointer_link();
    assert!(!link.pointer_at(1, 3, 4, 0), "the crossing's own position");
    for _ in 0..count {
        assert_eq!(rig.complete().1, RGFX_STATUS_OK);
    }
    assert!(rig.quiet_for(20), "owed until a refresh");
    rig.refresh();
    assert_eq!(told(&mut rig), 1);
    assert!(link.pointer_at(1, 6, 6, 0), "posted: the next goes on");
}

/// A game's hide (its hidden cursor followed the tablet) keeps a crossing's hold: the positions
/// over the new display are held until the cursor shows there, and the hide counts from a second
/// after the `POINTER_OVER` at the earliest, as before
#[test]
fn a_game_s_hidden_cursor_keeps_the_crossing_s_hold() {
    let mut rig = recording_rig(2);
    let link = rig.device.pointer_link();
    moved(&mut rig, cursor_of(0, 40, 30, false));
    assert!(
        link.cursor_hidden_for().is_some(),
        "its hidden cursor followed the tablet: a game's"
    );
    let before = now_ns();
    assert!(!link.pointer_at(1, 5, 5, 0), "the crossing's own position");
    assert_eq!(told(&mut rig), 1);
    assert!(
        held(before, link.pointer_at(1, 6, 6, 0)),
        "held until the cursor shows there"
    );
    assert_counts_from_the_crossing(&link, before, "a crossing under way");
    moved(&mut rig, cursor_of(1, 6, 6, true));
    assert!(link.pointer_at(1, 7, 7, 0), "shown there: goes on");
}

/// A guest that reports no hidden places (the arm64e kext, or a kext built before
/// `HIDDEN_PLACES`) keeps a crossing's hold while it hides its cursor on every display: nothing
/// tells its hide from a game's, and the arm64e kext's crossing takes up to four posts
#[test]
fn a_guest_that_reports_no_hidden_places_keeps_the_crossing_s_hold() {
    let mut rig = motion_rig(2);
    take_and_start(
        &rig,
        RGFX_FEATURE_POINTER_MOTION | RGFX_FEATURE_MULTI_DISPLAY | RGFX_FEATURE_POINTER_OVER,
    );
    let link = rig.device.pointer_link();
    moved(&mut rig, cursor_of(0, 10, 10, true));
    moved(&mut rig, cursor_of(0, 10, 10, false));
    let before = now_ns();
    assert!(!link.pointer_at(1, 5, 5, 0), "the crossing's own position");
    assert_eq!(told(&mut rig), 1);
    assert!(
        held(before, link.pointer_at(1, 6, 6, 0)),
        "held until the cursor shows there"
    );
    moved(&mut rig, cursor_of(1, 6, 6, true));
    assert!(link.pointer_at(1, 7, 7, 0), "shown there: goes on");
}

/// A guest that reports no hidden places (a kext built before `HIDDEN_PLACES`, which sends none,
/// or one that says 0) hides as before: its hide counts from the hide, and it is sent no
/// `POINTER_LOOK`; a reset forgets a guest's report, until it sends another
#[test]
fn a_guest_that_reports_no_hidden_places_hides_as_before() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    let link = rig.device.pointer_link();
    moved(&mut rig, cursor_of(0, 100, 100, true));
    moved(&mut rig, cursor_of(0, 100, 100, false));
    assert!(link.cursor_hidden_for().is_some(), "no HIDDEN_PLACES");
    link.tablet_moved(0);
    assert!(rig.quiet_for(20), "no look");
    hidden_places(&mut rig, false);
    moved(&mut rig, cursor_of(0, 120, 110, true));
    moved(&mut rig, cursor_of(0, 120, 110, false));
    assert!(link.cursor_hidden_for().is_some(), "HIDDEN_PLACES of 0");
    link.tablet_moved(0);
    assert!(rig.quiet_for(20), "no look");
    hidden_places(&mut rig, true);
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    (rig.produced, rig.consumed, rig.seqno) = (0, 0, 0);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    moved(&mut rig, cursor_of(0, 130, 115, true));
    moved(&mut rig, cursor_of(0, 130, 115, false));
    assert!(
        link.cursor_hidden_for().is_some(),
        "the reset forgot the report"
    );
    link.tablet_moved(0);
    assert!(rig.quiet_for(20), "no look");
}

/// A move of a cursor the guest hid already shows nothing: it is the device's alone (the guest's
/// report of its hidden cursor), and the display's screen is told of the hide and the show, not
/// of the moves between
#[test]
fn a_hidden_cursors_moves_are_not_the_screens() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    moved(&mut rig, cursor_of(0, 100, 100, true));
    moved(&mut rig, cursor_of(0, 100, 100, false));
    moved(&mut rig, cursor_of(0, 130, 115, false));
    moved(&mut rig, cursor_of(0, 160, 130, false));
    moved(&mut rig, cursor_of(0, 170, 135, true));
    let moves: Vec<Told> = rig
        .told()
        .into_iter()
        .filter(|told| matches!(told, Told::Moved(..)))
        .collect();
    assert_eq!(
        moves,
        [
            Told::Moved(100, 100, true),
            Told::Moved(100, 100, false),
            Told::Moved(170, 135, true),
        ]
    );
}

/// Each `POINTER_MOTION` the window sends reaches the guest that took it as it was sent: motion,
/// wheel and buttons
#[test]
fn motion_reaches_a_guest_that_took_it() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    let link = rig.device.pointer_link();
    assert!(link.motion(5, -6, 0, 0));
    assert_eq!(motion(&mut rig), (5, -6, 0, 0));
    assert!(link.motion(0, 0, 0, RGFX_POINTER_BUTTON_LEFT));
    assert_eq!(motion(&mut rig), (0, 0, 0, RGFX_POINTER_BUTTON_LEFT));
    assert!(link.motion(-3, 2, 1, RGFX_POINTER_BUTTON_LEFT));
    assert_eq!(motion(&mut rig), (-3, 2, 1, RGFX_POINTER_BUTTON_LEFT));
    assert!(link.motion(0, 0, -2, 0));
    assert_eq!(motion(&mut rig), (0, 0, -2, 0));
}

/// Motion that finds the control completion ring full is owed: motion of the same buttons joins
/// the last owed, a press or a release is owed after it, and the next refresh, once the guest has
/// taken room, sends them in their order, so no press or release is lost
#[test]
fn owed_motion_joins_and_a_press_never_does() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    // 24-byte answers: the 32 KiB ring holds 1365 of them.
    let count = 1400u64;
    for _ in 0..count {
        rig.send(vblank(0));
    }
    assert!(
        eventually(|| !rig.degraded.lock().is_empty()),
        "the ring never filled"
    );
    let link = rig.device.pointer_link();
    assert!(link.motion(1, 2, 0, 0));
    assert!(link.motion(3, 4, 1, 0));
    assert!(link.motion(0, 0, 0, RGFX_POINTER_BUTTON_LEFT));
    assert!(link.motion(5, 0, 0, RGFX_POINTER_BUTTON_LEFT));
    assert!(link.motion(0, 0, 0, 0));
    assert!(link.motion(0, 7, 0, 0));
    for seqno in 1..=count {
        assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    }
    rig.refresh();
    assert_eq!(motion(&mut rig), (1, 2, 0, 0));
    assert_eq!(motion(&mut rig), (3, 4, 1, 0));
    assert_eq!(motion(&mut rig), (5, 0, 0, RGFX_POINTER_BUTTON_LEFT));
    assert_eq!(motion(&mut rig), (0, 7, 0, 0));
    assert!(rig.quiet_for(100), "nothing more");
}

/// A rig whose guest took `POINTER_MOTION`, hides its cursor and has its `VBLANK` on.
fn hidden_rig() -> Rig {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    let seqno = rig.send(vblank(1));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    moved(&mut rig, cursor_of(0, 1, 1, false));
    rig
}

/// The types of the events the guest takes now.
fn types_now(rig: &mut Rig) -> Vec<u32> {
    std::iter::from_fn(|| rig.event_now())
        .map(|event| RgfxMsgHeader::read_from_prefix(&event).unwrap().0.r#type)
        .collect()
}

/// However fast and long a mouse moves while the guest takes nothing, the control completion ring
/// keeps its room: [`POINTER_POSTED_MAX`] motions lie there, the later ones of the same buttons
/// are owed as one, a press and a release each stay their own, and each `VBLANK` goes. The guest
/// that takes again gets every count moved, the press and the release where they were
#[test]
fn a_mouse_never_fills_the_ring_of_a_guest_that_takes_nothing() {
    let mut rig = hidden_rig();
    let link = rig.device.pointer_link();
    // 4 s of a mouse at 1,000 Hz: 125 KiB of events, for the 32 KiB ring.
    let refreshes = 240;
    for n in 0..4000 {
        assert!(link.motion(1, -1, 0, 0));
        if n % 1000 == 999 {
            assert!(link.motion(0, 0, 0, RGFX_POINTER_BUTTON_LEFT));
            assert!(link.motion(0, 0, 0, 0));
        }
        if n * refreshes / 4000 != (n + 1) * refreshes / 4000 {
            rig.refresh();
        }
    }
    assert_eq!(*rig.degraded.lock(), [], "the ring had room for all of it");
    let untaken = rig
        .device
        .shared
        .completion
        .lock()
        .untaken_types(rig.region());
    assert_eq!(
        untaken,
        [
            (RGFX_EVT_VBLANK, refreshes),
            (RGFX_EVT_POINTER_MOTION, POINTER_POSTED_MAX as u32)
        ]
    );
    let (mut right, mut down, mut edges, mut buttons) = (0, 0, Vec::new(), 0);
    while edges.len() < 8 || right < 4000 {
        let Some(event) = rig.event_now() else {
            rig.refresh();
            continue;
        };
        let (header, _) = RgfxMsgHeader::read_from_prefix(&event).unwrap();
        if header.r#type != RGFX_EVT_POINTER_MOTION {
            continue;
        }
        let m = RgfxPointerMotion::read_from_bytes(&event).unwrap();
        (right, down) = (right + m.dx, down + m.dy);
        if m.buttons != buttons {
            edges.push((right, m.buttons));
            buttons = m.buttons;
        }
    }
    let left = RGFX_POINTER_BUTTON_LEFT;
    // A release's event takes the motion of the same buttons made after it.
    let pressed: Vec<i32> = (edges.iter())
        .filter(|&&(_, buttons)| buttons == left)
        .map(|&(at, _)| at)
        .collect();
    assert_eq!(pressed, [1000, 2000, 3000, 4000]);
    assert_eq!((right, down, buttons), (4000, -4000, 0));
}

/// Moves held back are summed and keep their order against clicks and the wheel: what was moved
/// before a click or a notch is told before it, what was moved after, after it
#[test]
fn held_back_motion_keeps_its_order_against_clicks_and_the_wheel() {
    let mut rig = hidden_rig();
    let link = rig.device.pointer_link();
    for _ in 0..POINTER_POSTED_MAX {
        assert!(link.motion(1, 0, 0, 0));
    }
    let left = RGFX_POINTER_BUTTON_LEFT;
    for (by, wheel, buttons) in [
        ((10, 0), 0, 0),
        ((20, 5), 0, 0),
        ((0, 0), 0, left),
        ((3, 0), 0, left),
        ((4, 0), 0, left),
        ((0, 0), 0, 0),
        ((7, 0), 0, 0),
        ((0, 0), 1, 0),
        ((0, 0), 1, 0),
        ((8, 0), 0, 0),
        ((9, 0), 0, 0),
    ] {
        assert!(link.motion(by.0, by.1, wheel, buttons));
    }
    for _ in 0..POINTER_POSTED_MAX {
        assert_eq!(motion(&mut rig), (1, 0, 0, 0));
    }
    rig.refresh();
    let told: Vec<_> = std::iter::from_fn(|| rig.event_now())
        .filter_map(|event| RgfxPointerMotion::read_from_bytes(&event).ok())
        .filter(|m| m.header.r#type == RGFX_EVT_POINTER_MOTION)
        .map(|m| (m.dx, m.dy, m.wheel, m.buttons))
        .collect();
    assert_eq!(
        told,
        [
            (30, 5, 0, 0),
            (7, 0, 0, left),
            (7, 0, 0, 0),
            (0, 0, 2, 0),
            (17, 0, 0, 0)
        ]
    );
}

/// A rig whose guest's CPU is emulated, or the host's own, and took `POINTER_MOTION`. The guest
/// has been sent one move, whose hold a slow test does not outlive.
fn sent_one(emulated: bool) -> Rig {
    let mut rig = motion_rig_of(1, emulated);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    assert!(rig.device.pointer_link().motion(1, 1, 0, 0));
    assert_eq!(motion(&mut rig), (1, 1, 0, 0), "the first goes at once");
    sent_at(&rig, now_ns() + 60_000_000_000, 0);
    rig
}

/// Has the last `POINTER_MOTION` posted at `at`, with `buttons`.
fn sent_at(rig: &Rig, at: u64, buttons: u32) {
    let shared = &rig.device.shared;
    let epoch = shared.epoch.load(Ordering::Acquire);
    shared.pointer.lock().at(epoch).motion_sent = Some((at, buttons));
}

/// An emulated guest is sent a fast mouse's moves joined, their sum exact, with the first after
/// [`MOTION_HOLD_NS`], and what no move follows at the next refresh; one on the host's own CPU is
/// sent each as it comes
#[test]
fn an_emulated_guest_is_sent_a_fast_mouses_moves_joined() {
    let mut rig = sent_one(true);
    let link = rig.device.pointer_link();
    for by in [(3, -1), (-7, 2), (11, 5)] {
        assert!(link.motion(by.0, by.1, 0, 0));
    }
    assert!(rig.event_now().is_none(), "held");
    sent_at(&rig, now_ns().saturating_sub(MOTION_HOLD_NS), 0);
    assert!(link.motion(100, 0, 0, 0));
    assert_eq!(motion(&mut rig), (107, 6, 0, 0), "the hold is over");
    sent_at(&rig, now_ns() + 60_000_000_000, 0);
    assert!(link.motion(2, 0, 0, 0));
    assert!(link.motion(3, 9, 0, 0));
    assert!(rig.event_now().is_none(), "held again");
    rig.refresh();
    assert_eq!(motion(&mut rig), (5, 9, 0, 0), "the last");
    assert!(rig.event_now().is_none(), "nothing more");

    let mut rig = sent_one(false);
    let link = rig.device.pointer_link();
    for by in [(3, -1), (-7, 2), (11, 5)] {
        assert!(link.motion(by.0, by.1, 0, 0));
        assert_eq!(motion(&mut rig), (by.0, by.1, 0, 0), "each as it comes");
    }
}

/// A press, a release, a notch and a trackpad's scrolling go to an emulated guest at once, each
/// after the moves held before it
#[test]
fn what_an_emulated_guest_is_not_kept_from_sends_the_held_moves_first() {
    let mut rig = sent_one(true);
    let link = rig.device.pointer_link();
    let left = RGFX_POINTER_BUTTON_LEFT;
    let far = || now_ns() + 60_000_000_000;
    assert!(link.motion(5, 6, 0, 0));
    assert!(link.motion(0, 0, 0, left));
    assert_eq!(motion(&mut rig), (5, 6, 0, 0));
    assert_eq!(motion(&mut rig), (0, 0, 0, left), "a press");
    sent_at(&rig, far(), left);
    assert!(link.motion(7, 0, 0, left));
    assert!(link.motion(8, 0, 0, left));
    assert!(rig.event_now().is_none(), "a drag is held too");
    assert!(link.motion(0, 0, 0, 0));
    assert_eq!(motion(&mut rig), (15, 0, 0, left));
    assert_eq!(motion(&mut rig), (0, 0, 0, 0), "a release");
    sent_at(&rig, far(), 0);
    assert!(link.motion(9, 0, 0, 0));
    assert!(link.motion(0, 0, 1, 0));
    assert_eq!(motion(&mut rig), (9, 0, 0, 0));
    assert_eq!(motion(&mut rig), (0, 0, 1, 0), "a notch");
    moved(&mut rig, scroll_devices(ALL_SCROLL_DEVICES));
    sent_at(&rig, far(), 0);
    assert!(link.motion(4, 0, 0, 0));
    assert!(rig.event_now().is_none(), "held");
    assert!(link.scroll(swiped((256, 0))));
    assert_eq!(motion(&mut rig), (4, 0, 0, 0));
    assert_eq!(
        stepped(&mut rig).0,
        (0, 0, 256, 0),
        "a trackpad's scrolling"
    );
}

/// The last moves before a pause reach an emulated guest with nothing after them, on a display that
/// refreshes for nothing else, its `VBLANK` off and its refresh thread asleep with no timer: the
/// held moves wake it, each time
#[test]
fn the_last_held_moves_before_a_pause_wake_an_idle_display() {
    let host = Box::new(MotionHost {
        degraded: Arc::default(),
        emulated: true,
    });
    let mode = Mode {
        refresh_mhz: 60_000,
        ..MODE
    };
    let mut rig = Rig::made_of(host, Lanes::default(), 1, None, mode);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    let link = rig.device.pointer_link();
    assert!(link.motion(1, 0, 0, 0));
    assert_eq!(motion(&mut rig), (1, 0, 0, 0));
    for n in 1..=5 {
        let asleep = || rig.device.shared.displays[0].idle.load(Ordering::SeqCst) != 0;
        assert!(eventually(asleep), "the display is idle");
        sent_at(&rig, now_ns() + 60_000_000_000, 0);
        assert!(link.motion(n, -n, 0, 0));
        assert_eq!(motion(&mut rig), (n, -n, 0, 0), "pause {n}");
        assert!(eventually(|| !rig.device.shared.pointer_owed()));
    }
}

/// A window that lets the pointer go sends an emulated guest what is held first, so no motion is
/// lost to the hold; what waits for the ring's room is forgotten, as for any guest
#[test]
fn the_pointer_let_go_sends_the_held_moves() {
    let mut rig = sent_one(true);
    let link = rig.device.pointer_link();
    assert!(link.motion(5, 6, 0, 0));
    assert!(rig.event_now().is_none(), "held");
    link.end_motion();
    assert_eq!(motion(&mut rig), (5, 6, 0, 0));
    link.end_motion();
    rig.refresh();
    assert!(rig.event_now().is_none(), "nothing more");
}

/// A mouse moved at 1,000 Hz for seconds reaches an emulated guest whole, however the hold's end,
/// the refreshes and the guest's reads fall between the moves
#[test]
fn no_count_is_lost_to_the_hold() {
    let mut rig = motion_rig_of(1, true);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    let link = rig.device.pointer_link();
    let (mut sent, mut got, mut events) = ((0, 0), (0, 0), 0);
    let mut take = |rig: &mut Rig| {
        while let Some(event) = rig.event_now() {
            let m = RgfxPointerMotion::read_from_bytes(&event).unwrap();
            got = (got.0 + m.dx, got.1 + m.dy);
            events += 1;
        }
    };
    for n in 0..2000 {
        let by = (n % 7 - 2, 3 - n % 11);
        assert!(link.motion(by.0, by.1, 0, 0));
        sent = (sent.0 + by.0, sent.1 + by.1);
        // 8 moves to each hold, however long the test takes over them.
        let at = if n % 8 == 7 { 0 } else { now_ns() };
        sent_at(&rig, at, 0);
        if n % 100 == 99 {
            rig.refresh();
        }
        if n % 3 == 0 {
            take(&mut rig);
        }
    }
    rig.refresh();
    take(&mut rig);
    assert_eq!(got, sent);
    assert!(events < 600, "{events} events of 2000 moves");
}

/// What was held back goes once the guest has taken what lay on the ring, at display 0's next
/// refresh, with no further move and with a display that is idle otherwise, its `VBLANK` off: its
/// refresh thread keeps its beat while something is owed, and waits again once nothing is
#[test]
fn held_back_motion_goes_with_no_further_move() {
    let host = Box::new(MotionHost {
        degraded: Arc::default(),
        emulated: false,
    });
    let mode = Mode {
        refresh_mhz: 60_000,
        ..MODE
    };
    let mut rig = Rig::made_of(host, Lanes::default(), 1, None, mode);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    let link = rig.device.pointer_link();
    for _ in 0..1000 {
        assert!(link.motion(1, 0, 0, 0));
    }
    std::thread::sleep(Duration::from_millis(50));
    assert!(rig.device.shared.pointer_owed(), "the guest took nothing");
    let mut moved = 0;
    while moved < 1000 {
        moved += motion(&mut rig).0;
    }
    assert_eq!(moved, 1000);
    assert!(eventually(|| !rig.device.shared.pointer_owed()));
    assert!(rig.quiet_for(50), "nothing more");
}

/// A guest that took nothing for 5.6 s of a mouse at 1,000 Hz, each of its `VBLANK`s posted, and
/// whose window then let the pointer go: it gets the motions that lay on the ring, no distance
/// besides, so its cursor goes nowhere by what the pointer did meanwhile, and every one of 200
/// presses and releases in their order
#[test]
fn motion_ended_moves_a_guest_that_goes_on_no_further() {
    let mut rig = hidden_rig();
    let link = rig.device.pointer_link();
    let (left, right) = (RGFX_POINTER_BUTTON_LEFT, RGFX_POINTER_BUTTON_RIGHT);
    let mut pressed = Vec::new();
    for ms in 0..5_600 {
        assert!(link.motion(7, -3, 0, 0) && link.motion(0, 0, 1, 0));
        if ms % 56 == 55 {
            let button = [left, right][pressed.len() / 2 % 2];
            assert!(link.motion(0, 0, 0, button) && link.motion(0, 0, 0, 0));
            pressed.extend([button, 0]);
        }
        if ms * 60 / 1000 != (ms + 1) * 60 / 1000 {
            rig.refresh();
        }
    }
    assert_eq!(pressed.len(), 200);
    assert_eq!(*rig.degraded.lock(), [], "the ring had room for all of it");
    link.end_motion();
    let (mut moved, mut buttons, mut edges, mut blanks) = ((0, 0, 0), 0, Vec::new(), 0);
    let mut drained = 0;
    while drained < 3 {
        let Some(event) = rig.event_now() else {
            let owed = !rig.device.shared.pointer.lock().motion.is_empty();
            drained = if owed { 0 } else { drained + 1 };
            rig.refresh();
            continue;
        };
        let (header, _) = RgfxMsgHeader::read_from_prefix(&event).unwrap();
        blanks += u32::from(header.r#type == RGFX_EVT_VBLANK);
        if let Ok(m) = RgfxPointerMotion::read_from_bytes(&event)
            && header.r#type == RGFX_EVT_POINTER_MOTION
        {
            moved = (moved.0 + m.dx, moved.1 + m.dy, moved.2 + m.wheel);
            if m.buttons != buttons {
                buttons = m.buttons;
                edges.push(buttons);
            }
        }
    }
    // Some of the posted ones may hold two moves, where another thread had the ring.
    let most = 2 * POINTER_POSTED_MAX as i32;
    assert!((7..=7 * most).contains(&moved.0), "{} right", moved.0);
    assert_eq!(moved.1 * 7, moved.0 * -3);
    assert!((0..=most).contains(&moved.2), "{} notches", moved.2);
    assert_eq!(edges, pressed);
    assert!(blanks >= 336, "{blanks} of 336 VBLANKs");
}

/// Scrolling, a look at the hidden cursor's place and a crossing share the motion's bound: each
/// is the host's pointer's
#[test]
fn every_event_of_the_pointer_s_is_bounded() {
    let mut rig = hidden_rig();
    moved(&mut rig, scroll_devices(ALL_SCROLL_DEVICES));
    let link = rig.device.pointer_link();
    for n in 0..200u32 {
        // Each a step of its own: a gesture's begin or end joins no other.
        let phase = [RGFX_SCROLL_PHASE_BEGAN, RGFX_SCROLL_PHASE_ENDED][(n % 2) as usize];
        assert!(link.scroll(ScrollStep {
            phase,
            ..swiped((1, 0))
        }));
    }
    let look = sized(&event_header(RGFX_EVT_POINTER_LOOK));
    let shared = &rig.device.shared;
    let epoch = shared.epoch.load(Ordering::SeqCst);
    assert_eq!(
        shared.post_from_pointer(&look, epoch, false),
        Post::NoRoom,
        "no room for a look beside them"
    );
    assert_eq!(types_now(&mut rig).len(), POINTER_POSTED_MAX);
    assert_eq!(*rig.degraded.lock(), []);
}

/// The settle counts the time from each ask to the look that finds it taken, a part of it alone
/// where the guest took it late, and asks one at a time: a guest that stands still for any length
/// has still to answer for most of the settle once it goes on, and one that answers at once
/// settles in the settle's own time
#[test]
fn a_settle_counts_the_time_the_guest_answers() {
    const MS: u64 = 1_000_000;
    let fresh = Settle {
        wanted: 50 * MS,
        ..Settle::default()
    };
    // A guest that answers at once, looked at every ms.
    let mut settle = fresh;
    let mut settled_at = None;
    for ms in 0..100 {
        if settle.look(ms, ms * MS) {
            assert_eq!(settle.asked, None, "one ask at a time");
            settle.asked = Some((ms + 1, ms * MS));
        } else if settled_at.is_none() && settle.is_done() {
            settled_at = Some(ms);
        }
    }
    assert_eq!(settled_at, Some(50));
    // One that stands still for 4 s from the first ask on.
    let mut settle = fresh;
    assert!(settle.look(0, 0));
    settle.asked = Some((1, 0));
    for ms in 1..4000 {
        assert!(!settle.look(0, ms * MS), "asked again before it took one");
        assert!(!settle.is_done());
    }
    assert!(settle.look(1, 4000 * MS));
    assert_eq!(settle.answered, ANSWER_COUNTS_NS);
    assert!(!settle.is_done(), "it has only just gone on");
}

/// No lock's settle is over while the guest takes nothing, however long it hides its cursor; once
/// it takes the asks it is, with nothing else on the ring, its `VBLANK` off and its pointer still
/// (the refreshes look), and the device then asks no more. A show of the cursor ends it
#[test]
fn a_settle_waits_for_a_guest_that_takes_nothing() {
    let mut rig = hidden_rig();
    let seqno = rig.send(vblank(0));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    let link = rig.device.pointer_link();
    let (ask, wanted) = (RGFX_EVT_SUBMIT_ROOM, 50_000_000);
    link.settle(wanted);
    let end = now_ns() + 4 * wanted;
    while now_ns() < end {
        assert!(!link.settled(), "the guest has taken nothing");
        rig.refresh();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(link.cursor_hidden_for().unwrap() > 3 * wanted);
    let from = now_ns();
    assert_eq!(types_now(&mut rig), [ask], "one ask at a time");
    let settle = |rig: &Rig| rig.device.shared.pointer.lock().settle;
    assert!(
        eventually(|| {
            rig.refresh();
            types_now(&mut rig);
            settle(&rig).unwrap().is_done()
        }),
        "never settled by the refreshes alone"
    );
    assert!(
        now_ns() - from >= wanted - ANSWER_COUNTS_NS,
        "it stood still for most of the settle"
    );
    assert!(link.settled());
    assert!(!rig.device.shared.pointer_owed());
    assert!(rig.quiet_for(50), "no ask once settled");

    link.settle(wanted);
    moved_past_asks(&mut rig, cursor_of(0, 1, 1, true));
    assert!(!link.settled() && settle(&rig).is_none(), "shown");
    link.settle(wanted);
    assert!(settle(&rig).is_none(), "nothing to settle while it shows");
}

/// [`moved`], with a settle's asks among the events.
fn moved_past_asks(rig: &mut Rig, command: Vec<u8>) {
    rig.send(command);
    rig.send(get_displays());
    loop {
        let event = rig.event().expect("DISPLAYS");
        let (header, _) = RgfxMsgHeader::read_from_prefix(&event).unwrap();
        if header.r#type != RGFX_EVT_SUBMIT_ROOM {
            return;
        }
    }
}

/// How long the guest has taken nothing is counted from the first motion it did not take, not
/// from the last thing it took, and is nothing again once it takes any
#[test]
fn how_long_the_guest_takes_no_motion_is_counted_from_the_motion() {
    let mut rig = hidden_rig();
    let link = rig.device.pointer_link();
    assert_eq!(link.unanswered_for(), 0, "none moved");
    std::thread::sleep(Duration::from_millis(60));
    let before = now_ns();
    assert!(link.motion(1, 0, 0, 0));
    assert!(link.unanswered_for() <= now_ns() - before);
    std::thread::sleep(Duration::from_millis(30));
    for _ in 0..2 * POINTER_POSTED_MAX {
        assert!(link.motion(1, 0, 0, 0));
    }
    assert!(link.unanswered_for() >= 30_000_000);
    assert_eq!(motion(&mut rig), (1, 0, 0, 0));
    assert_eq!(link.unanswered_for(), 0, "it takes them again");
    // All taken, and a while with no motion: none of it counts.
    let shared = Arc::clone(&rig.device.shared);
    assert!(eventually(|| {
        rig.refresh();
        while rig.event_now().is_some() {}
        shared.pointer.lock().motion.is_empty()
    }));
    std::thread::sleep(Duration::from_millis(30));
    let before = now_ns();
    assert!(link.motion(1, 0, 0, 0));
    assert!(link.unanswered_for() <= now_ns() - before);
}

/// The line of a full ring names what the guest has yet to take, the three most common types each
/// with its number and the others with one
#[test]
fn a_full_ring_s_line_names_the_most_common_types() {
    assert_eq!(named_untaken(&[]), "none");
    assert_eq!(named_untaken(&[(0x105, 7)]), "7 of type 0x105");
    assert_eq!(
        named_untaken(&[(0x105, 990), (0x103, 40), (0x1, 3), (0x2, 1), (0x4, 1)]),
        "990 of type 0x105, 40 of type 0x103, 3 of type 0x1, 2 of others"
    );
}

/// A reset forgets the hidden cursor and the owed motion, and sends the next driver none until it
/// takes `POINTER_MOTION` again
#[test]
fn a_reset_forgets_the_hidden_cursor_and_the_motion() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    let link = rig.device.pointer_link();
    moved(&mut rig, cursor_of(0, 1, 1, false));
    assert!(link.cursor_hidden_for().is_some());
    for _ in 0..3 * POINTER_POSTED_MAX {
        assert!(link.motion(1, 0, 0, 0));
    }
    assert!(rig.device.shared.pointer_owed(), "some is owed");
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    (rig.produced, rig.consumed, rig.seqno) = (0, 0, 0);
    assert_eq!(link.cursor_hidden_for(), None);
    rig.start();
    assert!(!link.motion(1, 1, 0, 0), "not taken since the reset");
    assert!(rig.quiet_for(100));
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    assert_eq!(link.cursor_hidden_for(), None, "never moved since");
    assert!(link.motion(2, 3, 0, 0));
    assert_eq!(motion(&mut rig), (2, 3, 0, 0));
}

/// A `SCROLL_DEVICES` naming `devices`.
fn scroll_devices(devices: u32) -> Vec<u8> {
    RgfxScrollDevices {
        header: RgfxMsgHeader {
            r#type: RGFX_CMD_SCROLL_DEVICES,
            ..Default::default()
        },
        devices,
        reserved_14: 0,
    }
    .as_bytes()
    .to_vec()
}

/// A wheel's notches, up then right.
fn turned(notches: (i32, i32)) -> ScrollStep {
    ScrollStep {
        notches,
        ..ScrollStep::default()
    }
}

/// A precise device's distance, up then right.
fn swiped(fine: (i32, i32)) -> ScrollStep {
    ScrollStep {
        fine,
        ..ScrollStep::default()
    }
}

/// The guest's devices of a kext that glides and takes a gesture's phases.
const ALL_SCROLL_DEVICES: u32 = RGFX_SCROLL_DEVICE_WHEEL
    | RGFX_SCROLL_DEVICE_PRECISE
    | RGFX_SCROLL_DEVICE_GLIDE
    | RGFX_SCROLL_DEVICE_PHASES;

/// A `SCROLL_STEP`'s notches and distance, each up then right, then its flags, phase and momentum.
type Stepped = ((i32, i32, i32, i32), (u32, u32, u32));

/// The next event, as a `SCROLL_STEP`.
fn stepped(rig: &mut Rig) -> Stepped {
    let s = RgfxScrollStep::read_from_bytes(&rig.event().expect("a SCROLL_STEP")).unwrap();
    assert_eq!(
        (
            s.header.r#type,
            s.header.size,
            s.header.seqno,
            s.reserved_2c
        ),
        (RGFX_EVT_SCROLL_STEP, 48, 0, 0)
    );
    (
        (s.notches_up, s.notches_right, s.fine_up, s.fine_right),
        (s.flags, s.phase, s.momentum),
    )
}

/// The next event, as a `SCROLL`: its notches up and right, then its distance up and right.
fn scrolled(rig: &mut Rig) -> (i32, i32, i32, i32) {
    let s = RgfxScroll::read_from_bytes(&rig.event().expect("a SCROLL")).unwrap();
    assert_eq!(
        (s.header.r#type, s.header.size, s.header.seqno),
        (RGFX_EVT_SCROLL, 32, 0)
    );
    (s.notches_up, s.notches_right, s.fine_up, s.fine_right)
}

/// Scrolling goes to the guest's own devices from its `SCROLL_DEVICES` on, and until one that
/// names none or a reset: a wheel's notches as notches, a precise device's distance where the
/// guest has a precise device, else the notches in it, one per 10 points counted on. Before it, or
/// after, nothing is sent, and the host's own pointing device scrolls
#[test]
fn scrolling_goes_to_the_devices_the_guest_names() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    let link = rig.device.pointer_link();
    assert!(!link.scroll(turned((1, 0))), "no devices named");
    moved(&mut rig, scroll_devices(RGFX_SCROLL_DEVICE_WHEEL));
    assert!(link.scroll(turned((2, -3))));
    assert_eq!(scrolled(&mut rig), (2, -3, 0, 0));
    moved(
        &mut rig,
        scroll_devices(RGFX_SCROLL_DEVICE_WHEEL | RGFX_SCROLL_DEVICE_PRECISE),
    );
    assert!(link.scroll(swiped((100, -200))));
    assert_eq!(scrolled(&mut rig), (0, 0, 100, -200));
    assert!(link.scroll(turned((0, 1))), "a wheel's notch stays a notch");
    assert_eq!(scrolled(&mut rig), (0, 1, 0, 0));
    moved(&mut rig, scroll_devices(0));
    assert!(!link.scroll(turned((1, 0))), "none named");
    moved(&mut rig, scroll_devices(RGFX_SCROLL_DEVICE_WHEEL));
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    (rig.produced, rig.consumed, rig.seqno) = (0, 0, 0);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    assert!(!link.scroll(turned((1, 0))), "none named since the reset");
    assert!(rig.quiet_for(100));
}

/// While the device is quiesced no event reaches the control completion ring, which the host that
/// saves the VM may have written already: the snapshot counts the ring as the quiesce left it.
/// Once the device goes on, the guest gets the buttons as they were left and the gesture's
/// beginning and end, each once, and none of the distance moved and scrolled meanwhile
#[test]
fn a_quiesced_device_posts_no_event_and_forgets_the_distances() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    moved(&mut rig, scroll_devices(ALL_SCROLL_DEVICES));
    let link = rig.device.pointer_link();
    assert!(link.motion(1, 2, 0, 0));
    assert_eq!(motion(&mut rig), (1, 2, 0, 0));
    let published =
        |rig: &Rig| (rig.region().atomic_u64(RGFX_CONTROL_COMPLETE_OFFSET)).load(Ordering::SeqCst);

    rig.device.quiesce().unwrap();
    let saved = published(&rig);
    let gesture = |fine, phase| ScrollStep {
        phase,
        ..swiped(fine)
    };
    assert!(link.motion(5, 6, 1, 0));
    assert!(link.motion(0, 0, 0, RGFX_POINTER_BUTTON_LEFT));
    assert!(link.motion(700, 0, 0, RGFX_POINTER_BUTTON_LEFT));
    assert!(link.scroll(turned((3, 0))));
    assert!(link.scroll(gesture((10, 0), RGFX_SCROLL_PHASE_BEGAN)));
    assert!(link.scroll(gesture((900, 0), RGFX_SCROLL_PHASE_CHANGED)));
    assert!(link.scroll(gesture((0, 0), RGFX_SCROLL_PHASE_ENDED)));
    rig.refresh();
    // One of a thread already past its own look at the quiesce.
    let event = sized(&RgfxVblank {
        header: event_header(RGFX_EVT_VBLANK),
        ..Default::default()
    });
    let epoch = rig.device.shared.epoch.load(Ordering::SeqCst);
    assert_eq!(
        rig.device.shared.post_event(&event, epoch, true),
        Post::Busy
    );
    assert_eq!(published(&rig), saved, "an event posted while quiesced");
    assert_eq!(rig.device.export_snapshot().control_completion_count, saved);

    rig.device.unquiesce();
    rig.refresh();
    assert_eq!(motion(&mut rig), (0, 0, 0, RGFX_POINTER_BUTTON_LEFT));
    for phase in [RGFX_SCROLL_PHASE_BEGAN, RGFX_SCROLL_PHASE_ENDED] {
        assert_eq!(
            stepped(&mut rig),
            ((0, 0, 0, 0), (0, phase, RGFX_SCROLL_PHASE_NONE))
        );
    }
    assert!(rig.quiet_for(100), "nothing more");
    assert!(link.motion(4, 0, 0, RGFX_POINTER_BUTTON_LEFT));
    assert_eq!(motion(&mut rig), (4, 0, 0, RGFX_POINTER_BUTTON_LEFT));
}

/// A guest with a mouse and no precise device gets a precise device's distance as notches, one
/// per 10 points (a line of SDL's) each way, the rest counted on and counted afresh where the
/// scrolling turns back; a distance of i32's range overruns nothing
#[test]
fn a_mouse_alone_gets_a_notch_per_10_points() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    moved(&mut rig, scroll_devices(RGFX_SCROLL_DEVICE_WHEEL));
    let link = rig.device.pointer_link();
    assert_eq!(FINE_PER_NOTCH, 2560);
    assert!(
        link.scroll(swiped((1280, -640))),
        "taken, though no notch yet"
    );
    assert!(rig.quiet_for(100), "no notch yet");
    assert!(link.scroll(swiped((1280, -1920))));
    assert_eq!(scrolled(&mut rig), (1, -1, 0, 0));
    assert!(link.scroll(swiped((6000, 0))));
    assert_eq!(scrolled(&mut rig), (2, 0, 0, 0));
    assert!(
        link.scroll(swiped((-1000, 0))),
        "back the other way: counted afresh"
    );
    assert!(link.scroll(swiped((-1600, 0))));
    assert_eq!(scrolled(&mut rig), (-1, 0, 0, 0));
    assert!(link.scroll(swiped((i32::MAX, i32::MIN))));
    assert_eq!(scrolled(&mut rig), (i32::MAX / 2560, i32::MIN / 2560, 0, 0));
}

/// Scrolling that finds the control completion ring full is owed, joined into one `SCROLL` to
/// the field, saturating, and the next refresh sends it after the owed motion
#[test]
fn owed_scrolling_joins_after_the_motion() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    moved(
        &mut rig,
        scroll_devices(RGFX_SCROLL_DEVICE_WHEEL | RGFX_SCROLL_DEVICE_PRECISE),
    );
    let count = 1400u64;
    for _ in 0..count {
        rig.send(vblank(0));
    }
    assert!(
        eventually(|| !rig.degraded.lock().is_empty()),
        "the ring never filled"
    );
    let link = rig.device.pointer_link();
    assert!(link.motion(1, 2, 0, 0));
    assert!(link.scroll(turned((1, 2))));
    assert!(link.scroll(swiped((300, -5))));
    assert!(link.scroll(turned((3, 0))));
    assert!(link.scroll(turned((i32::MAX, 0))));
    for seqno in 3..=count + 2 {
        assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    }
    rig.refresh();
    assert_eq!(motion(&mut rig), (1, 2, 0, 0));
    assert_eq!(scrolled(&mut rig), (i32::MAX, 2, 300, -5));
    assert!(rig.quiet_for(100), "nothing more");
}

/// A guest whose devices glide is sent `SCROLL_STEP`, with whether a wheel's notches glide and a
/// gesture's phases, those that scroll nothing too; one whose devices do not is sent `SCROLL`, and
/// of a phase that scrolls nothing, nothing
#[test]
fn a_guest_that_glides_gets_the_glide() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    let link = rig.device.pointer_link();
    let glide = ScrollStep {
        glide: true,
        ..turned((1, -2))
    };
    let ended = ScrollStep {
        phase: RGFX_SCROLL_PHASE_ENDED,
        ..ScrollStep::default()
    };
    let coasts = ScrollStep {
        momentum: RGFX_SCROLL_PHASE_BEGAN,
        ..swiped((5, 6))
    };
    let both = RGFX_SCROLL_DEVICE_WHEEL | RGFX_SCROLL_DEVICE_PRECISE;
    moved(&mut rig, scroll_devices(both));
    assert!(link.scroll(ended), "taken, though it scrolls nothing");
    assert!(link.scroll(glide));
    assert_eq!(scrolled(&mut rig), (1, -2, 0, 0));
    moved(&mut rig, scroll_devices(both | RGFX_SCROLL_DEVICE_GLIDE));
    assert!(link.scroll(ended), "a kext that takes no phases");
    assert!(link.scroll(coasts));
    assert_eq!(stepped(&mut rig), ((0, 0, 5, 6), (0, 0, 0)));
    moved(&mut rig, scroll_devices(ALL_SCROLL_DEVICES));
    assert!(link.scroll(glide));
    assert_eq!(
        stepped(&mut rig),
        ((1, -2, 0, 0), (RGFX_SCROLL_STEP_GLIDE, 0, 0))
    );
    assert!(link.scroll(turned((3, 0))));
    assert_eq!(stepped(&mut rig), ((3, 0, 0, 0), (0, 0, 0)), "whole");
    assert!(link.scroll(ended));
    assert_eq!(
        stepped(&mut rig),
        ((0, 0, 0, 0), (0, RGFX_SCROLL_PHASE_ENDED, 0))
    );
    assert!(link.scroll(coasts));
    assert_eq!(
        stepped(&mut rig),
        ((0, 0, 5, 6), (0, 0, RGFX_SCROLL_PHASE_BEGAN))
    );
    assert!(link.scroll(ScrollStep::default()));
    assert!(rig.quiet_for(100), "nothing of nothing");
}

/// A key or a button ends a glide once, where a notch that glides was sent a moment ago, and
/// sends nothing after a whole notch, a second time, or to a guest whose devices do not glide
#[test]
fn a_press_ends_a_glide_once() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    let link = rig.device.pointer_link();
    let both = RGFX_SCROLL_DEVICE_WHEEL | RGFX_SCROLL_DEVICE_PRECISE;
    let glide = ScrollStep {
        glide: true,
        ..turned((1, 0))
    };
    moved(&mut rig, scroll_devices(both));
    assert!(link.scroll(glide));
    assert_eq!(scrolled(&mut rig), (1, 0, 0, 0));
    link.end_glide();
    assert!(rig.quiet_for(100), "a guest that glides nothing");
    moved(&mut rig, scroll_devices(both | RGFX_SCROLL_DEVICE_GLIDE));
    assert!(link.scroll(turned((1, 0))));
    assert_eq!(stepped(&mut rig), ((1, 0, 0, 0), (0, 0, 0)));
    link.end_glide();
    assert!(rig.quiet_for(100), "a whole notch glides nothing");
    // A glide is ended for [`GLIDE_NS`] from its notch: where a busy host took longer to press, the
    // glide it may have ended is over, and another is sent.
    let in_time = (0..100).any(|_| {
        let before = now_ns();
        assert!(link.scroll(glide));
        assert_eq!(
            stepped(&mut rig),
            ((1, 0, 0, 0), (RGFX_SCROLL_STEP_GLIDE, 0, 0))
        );
        link.end_glide();
        link.end_glide();
        now_ns() - before < GLIDE_NS || {
            let _ = rig.quiet_for(100);
            false
        }
    });
    assert!(in_time, "the host never pressed within {GLIDE_NS} ns");
    assert_eq!(
        stepped(&mut rig),
        ((0, 0, 0, 0), (RGFX_SCROLL_STEP_END, 0, 0))
    );
    assert!(rig.quiet_for(100), "once");
}

/// A gesture's end that coasts goes with the speed it ended at to a guest whose devices glide, and
/// a press ends the coast once. A guest that does not, or has no precise device, is sent nothing of
/// it: the speed is no distance
#[test]
fn a_gesture_coasts_only_where_the_guest_takes_phases() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    let link = rig.device.pointer_link();
    let coast = ScrollStep {
        coast: true,
        phase: RGFX_SCROLL_PHASE_ENDED,
        ..swiped((-256_000, 512))
    };
    for devices in [
        RGFX_SCROLL_DEVICE_WHEEL,
        RGFX_SCROLL_DEVICE_WHEEL | RGFX_SCROLL_DEVICE_PRECISE,
        RGFX_SCROLL_DEVICE_WHEEL | RGFX_SCROLL_DEVICE_PRECISE | RGFX_SCROLL_DEVICE_GLIDE,
    ] {
        moved(&mut rig, scroll_devices(devices));
        assert!(link.scroll(coast));
        link.end_glide();
        assert!(rig.quiet_for(100), "no distance, and nothing to end");
    }
    moved(&mut rig, scroll_devices(ALL_SCROLL_DEVICES));
    assert!(link.scroll(coast));
    assert_eq!(
        stepped(&mut rig),
        (
            (0, 0, -256_000, 512),
            (RGFX_SCROLL_STEP_COAST, RGFX_SCROLL_PHASE_ENDED, 0)
        )
    );
    link.end_glide();
    link.end_glide();
    assert_eq!(
        stepped(&mut rig),
        ((0, 0, 0, 0), (RGFX_SCROLL_STEP_END, 0, 0))
    );
    assert!(rig.quiet_for(100), "once");
}

/// The next event, as a `TOUCHES`: its fingers.
fn touched(rig: &mut Rig) -> Vec<(u32, i32, i32)> {
    let t = RgfxTouches::read_from_bytes(&rig.event().expect("a TOUCHES")).unwrap();
    assert_eq!(
        (t.header.r#type, t.header.size, t.header.seqno),
        (RGFX_EVT_TOUCHES, 88, 0)
    );
    let (on, off) = t.fingers.split_at(t.count as usize);
    assert!(off.iter().all(|f| *f == RgfxTouch::default()));
    on.iter().map(|f| (f.finger, f.x, f.y)).collect()
}

/// `n` fingers `up` above the middle of the guest's trackpad.
fn fingers(n: u32, up: i32) -> Vec<Touch> {
    (0..n)
        .map(|finger| Touch {
            finger,
            x: 100 * finger as i32,
            y: up,
        })
        .collect()
}

/// The fingers of a gesture on the host's touchpad go to a guest whose devices name a trackpad, and
/// to no other: a guest set from before the trackpad is sent none, and its host scrolls it as
/// before. No event holds more than five fingers, nor one off the trackpad
#[test]
fn fingers_go_to_a_guest_with_a_trackpad_alone() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    let link = rig.device.pointer_link();
    for devices in [0, ALL_SCROLL_DEVICES] {
        moved(&mut rig, scroll_devices(devices));
        assert!(!link.takes_touches());
        assert!(!link.touches(&fingers(2, 0), 0));
    }
    assert!(rig.quiet_for(100));
    moved(
        &mut rig,
        scroll_devices(ALL_SCROLL_DEVICES | RGFX_SCROLL_DEVICE_TOUCHES),
    );
    assert!(link.takes_touches());
    assert!(link.touches(&fingers(2, -7), 0));
    assert_eq!(touched(&mut rig), vec![(0, 0, -7), (1, 100, -7)]);
    assert!(link.touches(&fingers(7, i32::MAX), 0));
    let on = touched(&mut rig);
    assert_eq!(on.len(), 5);
    assert!(on.iter().all(|f| f.2 == RGFX_TOUCH_HALF_HEIGHT));
    assert!(link.touches(&[], 0));
    assert_eq!(touched(&mut rig), vec![]);
    assert!(link.touches(&fingers(2, 0), 0));
    touched(&mut rig);
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert!(!link.takes_touches(), "none named since the reset");
    assert!(!link.touches(&fingers(2, 1), 0));
}

/// A guest whose own devices are a trackpad alone, an arm64 one, gets the fingers and none of the
/// scrolling, which the host's tablet carries: the device refuses it, so the window sends it there
#[test]
fn a_guest_of_a_trackpad_alone_scrolls_by_the_tablet() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    moved(&mut rig, scroll_devices(RGFX_SCROLL_DEVICE_TOUCHES));
    let link = rig.device.pointer_link();
    assert!(!link.scroll(turned((1, 0))));
    assert!(!link.scroll(swiped((256, 0))));
    link.end_glide();
    assert!(link.touches(&fingers(2, 3), 0));
    assert_eq!(touched(&mut rig), vec![(0, 0, 3), (1, 100, 3)]);
    assert!(rig.quiet_for(100), "the fingers alone");
}

/// A guest whose mouse takes a wheel's notches alone, an arm64 one, gets them as glides or whole,
/// and the glide's end; a trackpad's distance and phases, and notches the host accelerated itself,
/// the device refuses, so the window sends them to the tablet. A host that knows only the older
/// bits sees such a guest as one of a trackpad alone
#[test]
fn a_guest_whose_tablet_scrolls_takes_a_wheel_s_notches_alone() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    let named = RGFX_SCROLL_DEVICE_NOTCHES | RGFX_SCROLL_DEVICE_TOUCHES;
    assert_eq!(
        named & (ALL_SCROLL_DEVICES | RGFX_SCROLL_DEVICE_TOUCHES),
        RGFX_SCROLL_DEVICE_TOUCHES,
        "what an older host reads"
    );
    moved(&mut rig, scroll_devices(named));
    let link = rig.device.pointer_link();
    let glide = ScrollStep {
        glide: true,
        ..turned((2, -1))
    };
    assert!(!link.scroll(swiped((256, 0))));
    assert!(!link.scroll(ScrollStep {
        phase: RGFX_SCROLL_PHASE_ENDED,
        ..ScrollStep::default()
    }));
    assert!(!link.scroll(ScrollStep {
        accelerated: true,
        ..glide
    }));
    assert!(rig.quiet_for(100), "the tablet's");
    assert!(link.scroll(turned((1, 0))));
    assert_eq!(stepped(&mut rig), ((1, 0, 0, 0), (0, 0, 0)), "whole");
    assert!(link.scroll(glide));
    assert_eq!(
        stepped(&mut rig),
        ((2, -1, 0, 0), (RGFX_SCROLL_STEP_GLIDE, 0, 0))
    );
    assert!(link.scroll(ScrollStep {
        end: true,
        ..ScrollStep::default()
    }));
    assert_eq!(
        stepped(&mut rig),
        ((0, 0, 0, 0), (RGFX_SCROLL_STEP_END, 0, 0))
    );
}

/// A guest that starts again while fingers are on its trackpad hears of none of them: not of those
/// owed to it before its reset, and of the host's touchpad alone once it has a trackpad again
#[test]
fn a_guest_that_starts_again_has_no_finger_down() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    let link = rig.device.pointer_link();
    let named = scroll_devices(ALL_SCROLL_DEVICES | RGFX_SCROLL_DEVICE_TOUCHES);
    moved(&mut rig, named.clone());
    assert!(link.has_touchpad());
    rig.refresh();
    assert_eq!(touched(&mut rig), vec![]);
    assert!(link.touches(&fingers(2, 5), 0));
    assert_eq!(touched(&mut rig).len(), 2);
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    (rig.produced, rig.consumed, rig.seqno) = (0, 0, 0);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    assert!(!link.touches(&fingers(2, 6), 0), "no trackpad yet");
    moved(&mut rig, named);
    rig.refresh();
    assert_eq!(touched(&mut rig), vec![], "the touchpad's word, no finger");
    assert!(rig.quiet_for(100));
}

/// A thread that read the reset count before the guest's reset and asks for the pointer's state after
/// it, as the refresh thread can where it stands between the two, finds nothing there and takes
/// nothing from the guest that started again: its trackpad, and what is owed to it, stay
#[test]
fn a_look_from_before_a_reset_leaves_the_new_guest_s_trackpad() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    let link = rig.device.pointer_link();
    let named = scroll_devices(ALL_SCROLL_DEVICES | RGFX_SCROLL_DEVICE_TOUCHES);
    moved(&mut rig, named.clone());
    let before = rig.device.shared.epoch.load(Ordering::SeqCst);
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    (rig.produced, rig.consumed, rig.seqno) = (0, 0, 0);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    moved(&mut rig, named);
    assert!(link.has_touchpad());
    {
        let mut pointer = rig.device.shared.pointer.lock();
        let late = pointer.at(before);
        assert!(late.touches.is_empty() && late.scroll_devices == 0);
        late.scroll_devices = RGFX_SCROLL_DEVICE_WHEEL;
    }
    assert!(link.takes_touches());
    rig.refresh();
    assert_eq!(touched(&mut rig), vec![], "the touchpad's word");
}

/// A host with a touchpad has the guest make its trackpad before the first gesture, by a `TOUCHES` of
/// no finger: at once where the guest's devices name one already, and else as they do, at each start
/// of the guest's. A guest that names none is told nothing, and a second word of the touchpad says
/// nothing more
#[test]
fn a_host_s_touchpad_has_the_guest_make_its_trackpad() {
    let with_a_trackpad = scroll_devices(ALL_SCROLL_DEVICES | RGFX_SCROLL_DEVICE_TOUCHES);
    for before in [true, false] {
        let mut rig = motion_rig(1);
        take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
        let link = rig.device.pointer_link();
        if before {
            assert!(link.has_touchpad());
            moved(&mut rig, scroll_devices(ALL_SCROLL_DEVICES));
            rig.refresh();
            assert!(rig.quiet_for(100), "no trackpad to make");
            moved(&mut rig, with_a_trackpad.clone());
        } else {
            moved(&mut rig, with_a_trackpad.clone());
            rig.refresh();
            assert!(rig.quiet_for(100), "no touchpad");
            assert!(link.has_touchpad());
        }
        rig.refresh();
        assert_eq!(touched(&mut rig), vec![]);
        assert!(link.has_touchpad());
        rig.refresh();
        assert!(rig.quiet_for(100), "once");
    }
}

/// Fingers that find the ring full are owed in order. Past the first few, one place of the same
/// fingers takes the last one's, so the guest goes on from where they are now; a finger more or less,
/// and the lift, keep a place of their own
#[test]
fn owed_fingers_keep_every_touch_and_lift() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    moved(
        &mut rig,
        scroll_devices(ALL_SCROLL_DEVICES | RGFX_SCROLL_DEVICE_TOUCHES),
    );
    let count = 1400u64;
    for _ in 0..count {
        rig.send(vblank(0));
    }
    assert!(
        eventually(|| !rig.degraded.lock().is_empty()),
        "the ring never filled"
    );
    let link = rig.device.pointer_link();
    for up in 0..40 {
        assert!(link.touches(&fingers(2, up), 0));
    }
    assert!(link.touches(&fingers(3, 40), 0));
    assert!(link.touches(&fingers(3, 41), 0));
    assert!(link.touches(&[], 0));
    for seqno in 3..=count + 2 {
        assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    }
    rig.refresh();
    let mut got = Vec::new();
    while got.last().is_none_or(|&(_, on)| on != 0) {
        let on = touched(&mut rig);
        got.push((on.first().map_or(0, |f| f.2), on.len()));
    }
    let two = [0, 1, 2, 3, 4, 5, 6, 39].map(|up| (up, 2));
    let then = [(41, 3), (0, 0)];
    assert_eq!(got, [&two[..], &then[..]].concat());
    assert!(rig.quiet_for(100), "nothing more");
}

/// Steps that find the ring full are owed in order: alike ones in the middle of a gesture or in
/// none join, and a gesture's beginning and end, a glide's end and a whole notch among gliding
/// ones each keep a step of their own
#[test]
fn owed_steps_join_only_what_loses_nothing() {
    let mut rig = motion_rig(1);
    take_and_start(&rig, RGFX_FEATURE_POINTER_MOTION);
    moved(&mut rig, scroll_devices(ALL_SCROLL_DEVICES));
    let count = 1400u64;
    for _ in 0..count {
        rig.send(vblank(0));
    }
    assert!(
        eventually(|| !rig.degraded.lock().is_empty()),
        "the ring never filled"
    );
    let link = rig.device.pointer_link();
    let glide = |up| ScrollStep {
        glide: true,
        ..turned((up, 0))
    };
    let phased = |up, phase| ScrollStep {
        phase,
        ..swiped((up, 0))
    };
    for step in [
        glide(1),
        glide(2),
        turned((4, 0)),
        phased(8, RGFX_SCROLL_PHASE_BEGAN),
        phased(16, RGFX_SCROLL_PHASE_CHANGED),
        phased(32, RGFX_SCROLL_PHASE_CHANGED),
        ScrollStep {
            coast: true,
            ..phased(2560, RGFX_SCROLL_PHASE_ENDED)
        },
        glide(64),
    ] {
        assert!(link.scroll(step));
    }
    link.end_glide();
    for seqno in 3..=count + 2 {
        assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    }
    rig.refresh();
    for sent in [
        ((3, 0, 0, 0), (RGFX_SCROLL_STEP_GLIDE, 0, 0)),
        ((4, 0, 0, 0), (0, 0, 0)),
        ((0, 0, 8, 0), (0, RGFX_SCROLL_PHASE_BEGAN, 0)),
        ((0, 0, 48, 0), (0, RGFX_SCROLL_PHASE_CHANGED, 0)),
        (
            (0, 0, 2560, 0),
            (RGFX_SCROLL_STEP_COAST, RGFX_SCROLL_PHASE_ENDED, 0),
        ),
        ((64, 0, 0, 0), (RGFX_SCROLL_STEP_GLIDE, 0, 0)),
        ((0, 0, 0, 0), (RGFX_SCROLL_STEP_END, 0, 0)),
    ] {
        assert_eq!(stepped(&mut rig), sent);
    }
    assert!(rig.quiet_for(100), "nothing more");
}
