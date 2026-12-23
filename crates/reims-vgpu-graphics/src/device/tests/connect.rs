//! A device whose displays have a connected state, which the host plugs in and out while it runs
//! (`RGFX_FEATURE_EXT_DISPLAY_CONNECT`, docs/graphics-kext/design.md, "Multiple displays"): the
//! offer and the take, what a guest that takes the bit and one that does not see, the rooms of
//! the displays after display 0 in the scanouts' tail (BAR 5), a plug's and an unplug's
//! `DISPLAY_CHANGED`, and the reset.

use std::sync::Barrier;

use super::*;

/// The guest's driver takes `MULTI_DISPLAY`, before it starts the device.
fn take_multi_display(rig: &Rig) {
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_MULTI_DISPLAY >> 32) as u32,
    );
}

/// The guest's driver takes every bit of 64 to 95 offered that is taken, `DISPLAY_CONNECT`
/// among them where the device offers it, before it starts the device.
fn take_ext(rig: &Rig) {
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_EXT.into(),
        rig.device.mmio_read(RGFX_REG_FEATURES_EXT.into()),
    );
}

/// A `SET_SCANOUT` of `display`, `width` x 4 pixels with rows of `stride` bytes at `offset`.
fn scanout_on(display: u32, width: u32, stride: u32, offset: u64) -> Vec<u8> {
    let mut c = RgfxSetScanout::read_from_bytes(&scanout(width, 4, stride, offset)).unwrap();
    c.display = display;
    c.as_bytes().to_vec()
}

/// A `SET_SCANOUT` of `display` of `rows` rows of 4096 pixels at `offset`: `rows` * 16 KiB.
fn tall_scanout_on(display: u32, rows: u32, offset: u64) -> Vec<u8> {
    let mut c = RgfxSetScanout::read_from_bytes(&scanout(4096, rows, 16384, offset)).unwrap();
    c.display = display;
    c.as_bytes().to_vec()
}

/// A `SET_VBLANK` of `display`.
fn vblank_on(display: u32, enabled: u32) -> Vec<u8> {
    let mut c = RgfxSetVblank::read_from_bytes(&vblank(enabled)).unwrap();
    c.display = display;
    c.as_bytes().to_vec()
}

/// Each display of a `DISPLAYS` answer without scales: its id, whether it is connected, and how
/// many modes follow it.
fn connected_of(bytes: &[u8]) -> Vec<(u32, u32, u32)> {
    let header = RgfxMsgHeader::read_from_prefix(bytes).unwrap().0;
    assert_eq!(header.r#type, RGFX_EVT_DISPLAYS);
    let words: Vec<u32> = bytes[16..]
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut at = 1;
    let mut displays = Vec::new();
    for _ in 0..words[0] {
        let (id, connected, count) = (words[at], words[at + 1], words[at + 3]);
        displays.push((id, connected, count));
        at += 4 + 3 * count as usize;
    }
    displays
}

/// A device of four displays with a connected state, display `i` plugged in where bit `i` of
/// `connected` is set.
fn connected_rig(connected: u32) -> Rig {
    Rig::of_displays_connected(4, Some(connected))
}

/// `DISPLAY_CONNECT` (`FEATURES_EXT` bit 4) is offered only by a device with a connected state,
/// whatever the host offers, and only there can the guest take it; its take opens the region's
/// scanouts' tail, and a reset clears the take and closes the tail
#[test]
fn display_connect_is_offered_only_by_a_device_with_a_connected_state() {
    let bit = RGFX_FEATURE_EXT_DISPLAY_CONNECT;
    for count in 1..=RGFX_DISPLAYS_MAX as usize {
        let rig = Rig::of_displays(count);
        assert_eq!(rig.device.mmio_read(RGFX_REG_FEATURES_EXT.into()) & bit, 0);
        rig.device
            .mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), bit);
        assert_eq!(
            rig.device.mmio_read(RGFX_REG_DRIVER_FEATURES_EXT.into()) & bit,
            0
        );
        assert!(rig.device.scanouts().is_none());
        assert_eq!(
            rig.device.set_connected(1, true),
            Err(ConnectRefusal::NoConnectedState)
        );
    }
    let rig = connected_rig(0b0001);
    assert_eq!(
        rig.device.mmio_read(RGFX_REG_FEATURES_EXT.into()) & bit,
        bit
    );
    let (tail, length) = rig.device.scanouts().unwrap();
    assert_eq!(length, RGFX_SCANOUTS_SPAN);
    assert_eq!(
        tail as usize - rig.device.region_base() as usize,
        REGION_SIZE as usize
    );
    assert!(!rig.device.scanouts_open());
    take_ext(&rig);
    assert_eq!(
        rig.device.mmio_read(RGFX_REG_DRIVER_FEATURES_EXT.into()) & bit,
        bit
    );
    assert!(rig.device.scanouts_open());
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(rig.device.mmio_read(RGFX_REG_DRIVER_FEATURES_EXT.into()), 0);
    assert!(!rig.device.scanouts_open());
    // A write without the bit, after one with it, closes the tail again.
    take_ext(&rig);
    assert!(rig.device.scanouts_open());
    rig.device
        .mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), 0);
    assert!(!rig.device.scanouts_open());
}

/// The scanouts read open the moment the write that takes `DISPLAY_CONNECT` returns, and closed
/// before it, after a write without the bit and after a reset; the tail's pages stay committed
/// across a close, so a second take reads what the host wrote before the reset
#[test]
fn the_scanouts_open_with_the_take_and_keep_their_pages_across_a_reset() {
    let rig = connected_rig(0b0011);
    let bit = RGFX_FEATURE_EXT_DISPLAY_CONNECT;
    assert!(!rig.device.scanouts_open());
    rig.device
        .mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), bit);
    assert!(rig.device.scanouts_open());
    let at = REGION_SIZE + RGFX_SCANOUTS_SPAN - 8;
    assert!(rig.region().write(at, &[1, 2, 3, 4, 5, 6, 7, 8]));
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert!(!rig.device.scanouts_open());
    assert!(rig.region().read(at, 8).is_none(), "closed to every span");
    rig.device
        .mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), bit);
    assert!(rig.device.scanouts_open());
    assert_eq!(rig.region().read(at, 8).unwrap(), [1, 2, 3, 4, 5, 6, 7, 8]);
    rig.device
        .mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), 0);
    assert!(!rig.device.scanouts_open());
    let plain = Rig::of_displays(4);
    plain
        .device
        .mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), bit);
    assert!(!plain.device.scanouts_open());
}

/// A device with a connected state is made only with display 0 plugged in, no bit at or past its
/// count, two displays or more, and a region of `REGION_SIZE` bytes with the scanouts' tail
#[test]
fn a_connected_state_needs_display_0_plugged_in_and_the_tail() {
    let screens = |n: usize| -> Vec<Arc<dyn Screen>> {
        (0..n)
            .map(|_| Arc::new(crate::display::FixedScreen(MODE)) as Arc<dyn Screen>)
            .collect()
    };
    struct Quiet;
    impl Host for Quiet {
        fn raise_interrupt(&self, _vector: u32) {}
    }
    let tailed =
        || Arc::new(Region::with_tail(REGION_SIZE as usize, RGFX_SCANOUTS_SPAN as usize).unwrap());
    let make = |region: Arc<Region>, n: usize, mask: u32| {
        Device::with_connected_screens(region, Box::new(Quiet), screens(n), mask).is_some()
    };
    assert!(make(tailed(), 4, 0b0001));
    assert!(make(tailed(), 4, 0b1111));
    assert!(make(tailed(), 2, 0b11));
    assert!(!make(tailed(), 4, 0b0010), "display 0 unplugged");
    assert!(!make(tailed(), 4, 0b1_0001), "a bit past the count");
    assert!(!make(tailed(), 2, 0b101), "a bit past the count");
    assert!(!make(tailed(), 1, 0b1), "one display");
    let plain = Arc::new(Region::new(REGION_SIZE as usize).unwrap());
    assert!(!make(plain, 4, 0b0001), "no tail");
    let short = Arc::new(Region::with_tail(REGION_SIZE as usize, 1 << 20).unwrap());
    assert!(!make(short, 4, 0b0001), "a tail of another size");
}

/// A guest that took `MULTI_DISPLAY` and `DISPLAY_CONNECT` is told every display, ids 0 to 3,
/// each connected or not as the host plugged it, each with the modes its screen offers: a
/// display unplugged keeps them
#[test]
fn a_guest_that_took_display_connect_is_told_each_display_connected_or_not() {
    let mut rig = connected_rig(0b0101);
    take_multi_display(&rig);
    take_ext(&rig);
    rig.start();
    rig.send(get_displays());
    let displays = connected_of(&rig.event().unwrap());
    assert_eq!(displays, [(0, 1, 4), (1, 0, 4), (2, 1, 4), (3, 0, 4)]);
}

/// A guest that took `MULTI_DISPLAY` and not `DISPLAY_CONNECT`, on a device with a connected
/// state, sees display 0 alone, connected, as from a device of one display: `DISPLAYS` lists it
/// alone, another display's commands are refused `NO_DISPLAY`, display 0's scanout room is the
/// whole span, and the scanouts' tail is no span it may name
#[test]
fn a_guest_that_did_not_take_display_connect_sees_display_0_alone() {
    let mut rig = connected_rig(0b1111);
    take_multi_display(&rig);
    rig.start();
    assert!(!rig.device.scanouts_open());
    rig.send(get_displays());
    assert_eq!(connected_of(&rig.event().unwrap()), [(0, 1, 4)]);
    for display in 1..4 {
        let s = rig.send(scanout_on(display, 16, 128, RGFX_SCANOUTS_OFFSET));
        assert_eq!(
            rig.complete(),
            (s, RGFX_STATUS_NO_DISPLAY),
            "display {display}"
        );
    }
    // 100 MiB at the span's start: past a quarter of it, inside the whole.
    let s = rig.send(tall_scanout_on(0, 6400, RGFX_ALLOCATIONS_OFFSET));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    let s = rig.send(scanout_on(0, 16, 128, RGFX_SCANOUTS_OFFSET));
    assert_eq!(
        rig.complete(),
        (s, RGFX_STATUS_INVALID_ARGUMENT),
        "the tail"
    );
    assert!(!rig.region().contains(RGFX_SCANOUTS_OFFSET, 4));
}

/// With `DISPLAY_CONNECT` taken, display 0's room is the whole scanout span, and display `i` of 1
/// to 3 scans out in its own room of the scanouts' tail, `RGFX_SCANOUTS_ROOM` bytes at
/// `RGFX_SCANOUTS_OFFSET + (i - 1) * RGFX_SCANOUTS_ROOM`, plugged in or not: a scanout outside
/// its own room is refused
#[test]
fn later_displays_scan_out_in_their_rooms_of_bar_5() {
    let mut rig = connected_rig(0b0011);
    take_multi_display(&rig);
    take_ext(&rig);
    rig.start();
    let s = rig.send(tall_scanout_on(0, 6400, RGFX_ALLOCATIONS_OFFSET));
    assert_eq!(
        rig.complete(),
        (s, RGFX_STATUS_OK),
        "display 0's whole span"
    );
    for display in 1..4u32 {
        let start = RGFX_SCANOUTS_OFFSET + u64::from(display - 1) * RGFX_SCANOUTS_ROOM;
        let s = rig.send(scanout_on(display, 16, 128, start));
        assert_eq!(rig.complete(), (s, RGFX_STATUS_OK), "display {display}");
        // Its room's last 16 KiB, then 4 KiB more.
        let rows = (RGFX_SCANOUTS_ROOM / 16384) as u32;
        let s = rig.send(tall_scanout_on(display, rows, start));
        assert_eq!(
            rig.complete(),
            (s, RGFX_STATUS_OK),
            "display {display}'s whole room"
        );
        let s = rig.send(tall_scanout_on(
            display,
            1,
            start + RGFX_SCANOUTS_ROOM - 4096,
        ));
        assert_eq!(
            rig.complete(),
            (s, RGFX_STATUS_INVALID_ARGUMENT),
            "display {display} past its room"
        );
        let s = rig.send(scanout_on(display, 16, 128, RGFX_ALLOCATIONS_OFFSET));
        assert_eq!(
            rig.complete(),
            (s, RGFX_STATUS_INVALID_ARGUMENT),
            "display {display} in display 0's room"
        );
    }
    let s = rig.send(scanout_on(0, 16, 128, RGFX_SCANOUTS_OFFSET));
    assert_eq!(
        rig.complete(),
        (s, RGFX_STATUS_INVALID_ARGUMENT),
        "display 0 in the tail"
    );
}

/// A host whose next interrupt, once `hold` is set, holds the thread that raises it between two
/// waits at the barrier.
struct HoldingHost(Arc<(AtomicBool, Barrier)>);

impl Host for HoldingHost {
    fn raise_interrupt(&self, _vector: u32) {
        let (hold, barrier) = &*self.0;
        if hold.swap(false, Ordering::SeqCst) {
            barrier.wait();
            barrier.wait();
        }
    }
}

/// An unplug that comes as a refresh tells of the plug before it, once the guest can read that
/// `DISPLAY_CHANGED` and before the refresh is done with it, is told at the next refresh
#[test]
fn an_unplug_as_the_plug_is_told_is_told_next() {
    let held = Arc::new((AtomicBool::new(false), Barrier::new(2)));
    let host = Box::new(HoldingHost(Arc::clone(&held)));
    let mut rig = Rig::made(host, Lanes::default(), 4, Some(0b0001));
    take_multi_display(&rig);
    take_ext(&rig);
    rig.start();
    rig.send(get_displays());
    rig.event().unwrap();
    rig.arm();
    held.0.store(true, Ordering::SeqCst);
    assert_eq!(rig.device.set_connected(1, true), Ok(true));
    let shared = Arc::clone(&rig.device.shared);
    std::thread::scope(|scope| {
        scope.spawn(|| shared.refresh(1, 99));
        held.1.wait();
        while rig.event_now().is_some() {}
        assert_eq!(rig.device.set_connected(1, false), Ok(true));
        held.1.wait();
    });
    shared.refresh(1, 100);
    let changed = RgfxDisplayChanged::read_from_bytes(&rig.event().unwrap()).unwrap();
    assert_eq!(
        (changed.header.r#type, changed.display),
        (RGFX_EVT_DISPLAY_CHANGED, 1)
    );
}

/// A plug and an unplug each tell the guest with one `DISPLAY_CHANGED` of the display, at its
/// next refresh, after which `GET_DISPLAYS` answers the new state; a plug of a display plugged
/// in tells nothing, and display 0 is never unplugged
#[test]
fn a_plug_and_an_unplug_are_told_with_display_changed() {
    let mut rig = connected_rig(0b0001);
    take_multi_display(&rig);
    take_ext(&rig);
    rig.start();
    rig.send(get_displays());
    rig.event().unwrap();
    assert_eq!(rig.device.connected(1), Some(false));
    assert_eq!(rig.device.set_connected(1, true), Ok(true));
    assert_eq!(rig.device.connected(1), Some(true));
    rig.device.shared.refresh(1, 99);
    let changed = RgfxDisplayChanged::read_from_bytes(&rig.event().unwrap()).unwrap();
    assert_eq!(
        (changed.header.r#type, changed.display),
        (RGFX_EVT_DISPLAY_CHANGED, 1)
    );
    rig.device.shared.refresh(1, 100);
    assert!(rig.quiet_for(200), "told once");
    rig.send(get_displays());
    assert_eq!(
        connected_of(&rig.event().unwrap()),
        [(0, 1, 4), (1, 1, 4), (2, 0, 4), (3, 0, 4)]
    );
    assert_eq!(rig.device.set_connected(1, true), Ok(false));
    rig.device.shared.refresh(1, 101);
    assert!(rig.quiet_for(200), "no change, nothing told");
    assert_eq!(rig.device.set_connected(1, false), Ok(true));
    rig.device.shared.refresh(1, 102);
    let changed = RgfxDisplayChanged::read_from_bytes(&rig.event().unwrap()).unwrap();
    assert_eq!(changed.display, 1);
    rig.send(get_displays());
    assert_eq!(
        connected_of(&rig.event().unwrap()),
        [(0, 1, 4), (1, 0, 4), (2, 0, 4), (3, 0, 4)]
    );
    assert_eq!(
        rig.device.set_connected(0, false),
        Err(ConnectRefusal::DisplayZero)
    );
    assert_eq!(rig.device.set_connected(0, true), Ok(false));
    assert_eq!(
        rig.device.set_connected(4, true),
        Err(ConnectRefusal::NoSuchDisplay)
    );
    assert_eq!(rig.device.connected(4), None);
}

/// A plug while the guest has not taken `DISPLAY_CONNECT` is refused, as the guest would not see
/// the display: before its driver's take, after a driver that does not take the bit, and after
/// a reset clears the take; nothing is told. An unplug is carried out without the take.
#[test]
fn a_plug_waits_for_the_guests_take_of_display_connect() {
    let mut rig = connected_rig(0b0101);
    assert_eq!(
        rig.device.set_connected(1, true),
        Err(ConnectRefusal::NotTaken),
        "before any driver"
    );
    take_multi_display(&rig);
    rig.start();
    assert_eq!(
        rig.device.set_connected(1, true),
        Err(ConnectRefusal::NotTaken),
        "a driver without the bit"
    );
    assert_eq!(rig.device.connected(1), Some(false));
    assert_eq!(
        rig.device.set_connected(2, true),
        Ok(false),
        "a display plugged in stays so"
    );
    rig.device.shared.refresh(1, 99);
    assert!(rig.quiet_for(300), "no event of another display");
    assert_eq!(rig.device.set_connected(2, false), Ok(true), "an unplug");
    assert_eq!(rig.device.connected(2), Some(false));
    // A driver that takes the bit does so before it is ready, as the kext does.
    let taken = connected_rig(0b0001);
    take_ext(&taken);
    assert_eq!(
        taken.device.set_connected(1, true),
        Ok(true),
        "after the take"
    );
    taken
        .device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(
        taken.device.set_connected(3, true),
        Err(ConnectRefusal::NotTaken),
        "after a reset"
    );
}

/// A display unplugged carries out what the guest sends it, as it may send it before it learns
/// of the unplug: its scanout is set and its `VBLANK` turned on. It raises no `VBLANK` while
/// unplugged, as a panel that is not there has no vblank, and from its plug it does
#[test]
fn an_unplugged_display_carries_out_its_commands_and_raises_no_vblank() {
    let mut rig = connected_rig(0b0001);
    take_multi_display(&rig);
    take_ext(&rig);
    rig.start();
    let s = rig.send(scanout_on(
        2,
        16,
        128,
        RGFX_SCANOUTS_OFFSET + RGFX_SCANOUTS_ROOM,
    ));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    let s = rig.send(vblank_on(2, 1));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    rig.device.shared.refresh(2, 99);
    assert!(rig.quiet_for(300), "a VBLANK of display 2 unplugged");
    assert_eq!(rig.device.set_connected(2, true), Ok(true));
    rig.device.shared.refresh(2, 100);
    let v = RgfxVblank::read_from_bytes(&rig.event().unwrap()).unwrap();
    assert_eq!((v.header.r#type, v.display), (RGFX_EVT_VBLANK, 2));
    let changed = RgfxDisplayChanged::read_from_bytes(&rig.event().unwrap()).unwrap();
    assert_eq!(
        (changed.header.r#type, changed.display),
        (RGFX_EVT_DISPLAY_CHANGED, 2)
    );
}

/// A display unplugged has no refresh: its refresh thread wakes for nothing, where display 0's,
/// its `VBLANK` on, wakes at each `REFRESH_SLEEP_PART` of its sleep, until the plug wakes it; its
/// refreshes then tell the guest of the plug and, with a scanout its screen shows, run on its
/// timer, and once one has told it of the unplug the thread waits again, with no timer
#[test]
fn an_unplugged_display_s_refresh_thread_waits_for_its_plug_with_no_timer() {
    let mut rig = connected_rig(0b0001);
    // Display 1 refreshes at 1 kHz from its thread's next look at its mode.
    rig.more[0].0.lock().refresh_mhz = 1_000_000;
    take_multi_display(&rig);
    take_ext(&rig);
    rig.start();
    // A display plugged in with nothing to refresh waits with no timer too (`idle`'s tests):
    // display 0 sends `VBLANK`s, at none of its refreshes in the test, and display 1's screen
    // shows its scanout, which its refreshes watch.
    let s = rig.send(vblank_on(0, 1));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    let s = rig.send(scanout_on(1, 16, 128, RGFX_SCANOUTS_OFFSET));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    let shared = Arc::clone(&rig.device.shared);
    let wakes = |i: usize| shared.displays[i].wakes.load(Ordering::SeqCst);
    let waits = || shared.displays[1].waiting.load(Ordering::SeqCst);
    let (zero, one) = (wakes(0), wakes(1));
    assert!(
        eventually(|| wakes(0) >= zero + 3),
        "display 0's thread sleeps in parts"
    );
    assert_eq!(wakes(1), one, "display 1's thread woke unplugged");
    assert!(waits());
    assert_eq!(rig.device.set_connected(1, true), Ok(true));
    let changed = RgfxDisplayChanged::read_from_bytes(&rig.event().unwrap()).unwrap();
    assert_eq!(
        changed.display, 1,
        "the plug, told at a refresh after its wake"
    );
    assert!(
        eventually(|| wakes(1) >= one + 3),
        "plugged in, it refreshes on its timer"
    );
    assert_eq!(rig.device.set_connected(1, false), Ok(true));
    let changed = RgfxDisplayChanged::read_from_bytes(&rig.event().unwrap()).unwrap();
    assert_eq!(changed.display, 1, "the unplug, told");
    assert!(eventually(waits), "then it waits");
    let waited = wakes(1);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(wakes(1), waited, "a hundred of its periods, and no wake");
}

/// A host that holds each present's answer until a refresh of its display, as reims-vgpu's does
/// ([`Host::refreshed`]), and counts each display's refreshes.
struct AnswersAtRefresh {
    held: Arc<Mutex<Vec<(u32, PresentAnswer)>>>,
    refreshes: Arc<Mutex<[u32; 4]>>,
}

impl Host for AnswersAtRefresh {
    fn raise_interrupt(&self, _vector: u32) {}
    fn present_surface(
        &self,
        display: u32,
        _iosurface_id: u32,
        _generation: Option<u64>,
        answer: PresentAnswer,
    ) {
        self.held.lock().push((display, answer));
    }
    fn refreshed(&self, display: u32, _period_ns: u64) {
        self.refreshes.lock()[display as usize] += 1;
        let (mine, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut *self.held.lock())
            .into_iter()
            .partition(|(of, _)| *of == display);
        self.held.lock().extend(rest);
        for (_, answer) in mine {
            answer.answer(RGFX_STATUS_OK);
        }
    }
}

/// A present of a display unplugged is answered at the display's refreshes, as a present of one
/// plugged in: its refresh thread wakes for it and refreshes, raising no `VBLANK`, while the host
/// holds the answer, then waits again with no timer
#[test]
fn a_present_of_an_unplugged_display_has_its_refreshes_until_its_answer() {
    let refreshes = Arc::new(Mutex::new([0; 4]));
    let host = AnswersAtRefresh {
        held: Arc::default(),
        refreshes: Arc::clone(&refreshes),
    };
    let mut rig = Rig::made(Box::new(host), Lanes::default(), 4, Some(0b0001));
    rig.more[0].0.lock().refresh_mhz = 1_000_000;
    take_multi_display(&rig);
    take_ext(&rig);
    rig.start();
    let shared = Arc::clone(&rig.device.shared);
    let waits = || shared.displays[1].waiting.load(Ordering::SeqCst);
    let s = rig.send(vblank_on(1, 1));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    assert!(waits());
    assert_eq!(refreshes.lock()[1], 0);
    let s = rig.send(present_surface(1, HELD_SURFACE));
    assert_eq!(
        rig.complete(),
        (s, RGFX_STATUS_OK),
        "answered at a refresh of display 1, with no VBLANK before it"
    );
    assert!(refreshes.lock()[1] >= 1);
    assert!(eventually(waits), "then it waits");
    let waited = shared.displays[1].wakes.load(Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(shared.displays[1].wakes.load(Ordering::SeqCst), waited);
    assert!(rig.quiet_for(50), "no VBLANK of display 1 unplugged");
}

/// A reset keeps each display's connected state, as a cable stays plugged in across a restart
#[test]
fn a_reset_keeps_the_connected_state() {
    let rig = connected_rig(0b0011);
    take_ext(&rig);
    assert_eq!(rig.device.set_connected(3, true), Ok(true));
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    let states: Vec<_> = (0..4).map(|i| rig.device.connected(i)).collect();
    assert_eq!(states, [Some(true), Some(true), Some(false), Some(true)]);
}

/// A snapshot holds which displays are plugged in, and says that the scanouts' tail may hold the
/// guest's bytes from the first time a display after display 0 was plugged in while the guest held
/// it, across an unplug and a reset; a tail the guest took alone, or that a display was plugged in
/// beside before any take, holds none
#[test]
fn a_snapshot_holds_the_connected_state_and_whether_the_tail_was_used() {
    let states = |rig: &Rig| {
        let snap = rig.device.export_snapshot();
        let connected: Vec<bool> = snap.displays.iter().map(|d| d.connected).collect();
        (snap.connect, connected, snap.scanouts_used)
    };
    let all = Rig::of_displays(4);
    assert_eq!(states(&all), (false, vec![true; 4], false));
    let rig = connected_rig(0b0001);
    let first = vec![true, false, false, false];
    assert_eq!(states(&rig), (true, first.clone(), false));
    take_ext(&rig);
    assert_eq!(states(&rig), (true, first.clone(), false), "the take alone");
    assert_eq!(rig.device.set_connected(2, true), Ok(true));
    assert_eq!(states(&rig), (true, vec![true, false, true, false], true));
    assert_eq!(rig.device.set_connected(2, false), Ok(true));
    assert_eq!(states(&rig), (true, first.clone(), true), "unplugged");
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(states(&rig), (true, first.clone(), true), "reset");
    // Plugged in at the make, and out before any take.
    let rig = connected_rig(0b0011);
    assert!(!states(&rig).2);
    assert_eq!(rig.device.set_connected(1, false), Ok(true));
    assert!(!states(&rig).2, "never held by the guest");
    // A take with display 1 plugged in uses its room.
    let rig = connected_rig(0b0011);
    take_ext(&rig);
    assert_eq!(rig.device.set_connected(1, false), Ok(true));
    assert!(states(&rig).2);
}

/// A load plugs each display in or out as the snapshot's was, whatever the device was made with,
/// and opens the scanouts' tail its guest held, so the guest goes on plugging displays; the tail's
/// use goes on being known
#[test]
fn a_load_plugs_the_displays_as_they_were_and_opens_the_tail() {
    let saver = connected_rig(0b0001);
    take_ext(&saver);
    assert_eq!(saver.device.set_connected(2, true), Ok(true));
    saver.device.quiesce().unwrap();
    let snap = saver.device.export_snapshot();

    let loader = connected_rig(0b1011);
    assert_eq!(loader.device.snapshot_other_displays(&snap), None);
    assert!(!loader.device.scanouts_open());
    assert_eq!(loader.device.import_snapshot(&snap), Ok(()));
    let states: Vec<_> = (0..4).map(|i| loader.device.connected(i)).collect();
    assert_eq!(states, [Some(true), Some(false), Some(true), Some(false)]);
    assert!(loader.device.scanouts_open());
    let again = loader.device.export_snapshot();
    assert_eq!(again.displays, snap.displays);
    assert!(again.connect && again.scanouts_used);
    loader.device.unquiesce();
    assert_eq!(loader.device.set_connected(3, true), Ok(true));
}

/// A snapshot of a device with another count of displays, or whose displays have a connected state
/// where the loading device's have none, is refused, in words that say both, the device as it was
#[test]
fn a_snapshot_of_other_displays_is_refused() {
    let snap = connected_rig(0b0011).device.export_snapshot();
    for (loader, here) in [
        (Rig::of_displays(4), "this one has 4 display(s)"),
        (
            Rig::of_displays_connected(3, Some(0b001)),
            "this one has 3 display(s), which can be plugged in and out",
        ),
    ] {
        let why = loader.device.snapshot_other_displays(&snap).unwrap();
        assert_eq!(
            why,
            format!(
                "the VM was saved with 4 display(s), which can be plugged in and out, and {here}"
            )
        );
        assert!(loader.device.import_snapshot(&snap).is_err());
        assert!(!loader.device.is_quiesced());
        assert!(!loader.device.scanouts_open());
    }
}
