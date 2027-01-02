//! The device as a guest drives it: a stand-in guest writes commands into the control submission
//! ring, rings the doorbell, and reads the completion ring, with a host that records its
//! interrupts and a screen that records what it is told.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use parking_lot::Mutex;
use zerocopy::{FromBytes, FromZeros, IntoBytes};

use super::*;
use crate::display::CursorImage;

mod battery;
mod connect;
mod cursor_color;
mod displays;
mod idle;
mod motion;
mod posting;
mod redraws;
mod resumed;
mod stop;
mod suspended;
mod vt;

/// How many times [`eventually`] polls, a millisecond's sleep apart, for a state the device's own
/// threads reach: a minute at least, as a loaded host starves those threads for seconds. A test
/// that passes polls only until the state holds; the bound guards against a hang alone.
pub(super) const PATIENCE: u32 = 60_000;

/// Polls `done` until it holds, [`PATIENCE`] times at most: whether it held.
pub(super) fn eventually(mut done: impl FnMut() -> bool) -> bool {
    for _ in 0..PATIENCE {
        if done() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    done()
}

/// Whether a crossing's hold kept back a position that `went_on` or not, over a display told of
/// after `before`: the hold is [`CROSSING_HOLD_NS`] from there, and where the host took that long
/// over the check, either is right.
fn held(before: u64, went_on: bool) -> bool {
    !went_on || now_ns() - before >= CROSSING_HOLD_NS
}

/// A refresh rate at which the refresh thread never runs during a test: a period of 1000 s. The
/// tests run each refresh themselves ([`Shared::refresh`]). A refresh thread reads its screen's
/// mode for its next refresh's time and sleeps to it, so a rig hands its device over only once
/// each display's thread has read this rate ([`TestScreen::paced`]): a rate a test sets after,
/// as [`rig_of_rates`] does, never paces it, and no refresh of the thread's runs beside the
/// test's own. The thread of a display unplugged, which waits for its plug with no timer
/// ([`Shared::wait_unplugged`]), reads no rate until its wake: the rig hands it over once it
/// waits.
const NEVER_MHZ: u32 = 1;

/// The time of a rig's first refresh ([`Rig::refresh`]), on the monotonic clock.
const RIG_FIRST_REFRESH: u64 = 1234;

/// The time from one of a rig's refreshes to the next ([`Rig::refresh`]): a 60 Hz panel's period,
/// rounded up, so each refresh lies in a sixtieth of a second of its own, and the cap on the
/// scanout's redraws (`SCANOUT_REDRAWS_A_SECOND`) holds none back.
const RIG_REFRESH_STEP: u64 = 16_666_667;

/// The prefix of the names of the device's refresh threads (`reims-vgpu.graphics-refresh` and
/// `reims-vgpu.graphics-refresh-<i>`).
const REFRESH_THREAD: &str = "reims-vgpu.graphics-refresh";

/// What the screen was told, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Told {
    Scanout(Option<Scanout>),
    Present,
    Cursor(Option<CursorImage>),
    Moved(i32, i32, bool),
    Power(bool),
}

/// A screen with a mode, other rates and a set rate the test sets, recording what it is told.
struct TestScreen {
    mode: Arc<Mutex<Mode>>,
    rates: Arc<Mutex<Vec<u32>>>,
    fixed: Arc<Mutex<Option<u32>>>,
    told: Arc<Mutex<Vec<Told>>>,
    /// Its display's refresh thread has read its mode, and so paced its next refresh by it.
    paced: Arc<AtomicBool>,
    /// It shows the scanout (`Screen::shows_scanout`), which the test sets: true at first.
    shows: Arc<AtomicBool>,
    /// Its modes are its own (`Screen::settled`), which the test sets: true at first.
    settled: Arc<AtomicBool>,
}

impl Screen for TestScreen {
    fn mode(&self) -> Mode {
        let mode = *self.mode.lock();
        if (std::thread::current().name()).is_some_and(|name| name.starts_with(REFRESH_THREAD)) {
            self.paced.store(true, Ordering::SeqCst);
        }
        mode
    }
    fn rates(&self) -> Vec<u32> {
        self.rates.lock().clone()
    }
    fn fixed_rate(&self) -> Option<u32> {
        *self.fixed.lock()
    }
    fn host_rate(&self) -> Option<u32> {
        Some(self.mode.lock().refresh_mhz)
    }
    fn scanout(&self, scanout: Option<Scanout>) {
        self.told.lock().push(Told::Scanout(scanout));
    }
    fn shows_scanout(&self) -> bool {
        self.shows.load(Ordering::SeqCst)
    }
    fn settled(&self) -> bool {
        self.settled.load(Ordering::SeqCst)
    }
    fn present(&self) {
        self.told.lock().push(Told::Present);
    }
    fn cursor_image(&self, image: Option<CursorImage>) {
        self.told.lock().push(Told::Cursor(image));
    }
    fn cursor_moved(&self, x: i32, y: i32, visible: bool) {
        self.told.lock().push(Told::Moved(x, y, visible));
    }
    fn power(&self, on: bool) {
        self.told.lock().push(Told::Power(on));
    }
}

/// The surfaces a host was asked to show, each with the CPU generation its present carried.
type Presented = Arc<Mutex<Vec<(u32, Option<u64>)>>>;

/// What a host was handed on the presents' lane, in order: a present of a surface, a kept
/// present, and a colour part (its stage, first entry, entries carried and the first's red).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seen {
    Present(u32),
    Keep,
    Color {
        stage: u32,
        first: u32,
        entries: usize,
        red: u32,
    },
}

/// What a [`TestHost`] was asked of the scanout's pages (`Host::scanout_written`), and, where it
/// keeps a dirty log, whether the guest wrote them since the last ask, as the test sets it.
#[derive(Debug, Default)]
struct ScanoutLog {
    /// The host keeps a log. One that keeps none answers every ask that the guest wrote the
    /// scanout, as a host with no log does.
    kept: bool,
    /// The guest wrote the scanout since the last ask: the next ask of a span answers so, and
    /// clears it.
    written: bool,
    /// The asks, in order: the display, and the span asked, or `None` for a watch's end.
    asks: Vec<(u32, Option<(u64, u64)>)>,
}

/// A host that counts its interrupts and records the presents and refreshes it is told of, what
/// the device told it of the control completion ring, and what it was asked of the scanout.
struct TestHost {
    interrupts: Arc<AtomicU32>,
    presented: Presented,
    refreshes: Arc<AtomicU32>,
    seen: Arc<Mutex<Vec<Seen>>>,
    degraded: Arc<Mutex<Vec<RingDegradation>>>,
    /// The types of the commands whose answers the device told as late.
    late: Arc<Mutex<Vec<u32>>>,
    by_display: ByDisplay,
    scanout_log: Arc<Mutex<ScanoutLog>>,
}

/// What a host was handed, by display: each present, kept present and colour part
/// (`Some`), and each refresh (`None`), with the display it names.
type ByDisplay = Arc<Mutex<Vec<(u32, Option<Seen>)>>>;

/// The one IOSurface the test host holds a texture over.
const HELD_SURFACE: u32 = 0x77;

impl Host for TestHost {
    fn raise_interrupt(&self, vector: u32) {
        assert_eq!(vector, 0);
        self.interrupts.fetch_add(1, Ordering::SeqCst);
    }
    fn refreshed(&self, display: u32, _period_ns: u64) {
        self.refreshes.fetch_add(1, Ordering::SeqCst);
        self.by_display.lock().push((display, None));
    }
    fn scanout_written(&self, display: u32, span: Option<(u64, u64)>) -> bool {
        let mut log = self.scanout_log.lock();
        log.asks.push((display, span));
        // A watch's end reads nothing of the log, so it leaves a write for the next watch's ask.
        !log.kept || (span.is_some() && std::mem::take(&mut log.written))
    }
    fn ring_degraded(&self, kind: RingDegradation) {
        self.degraded.lock().push(kind);
    }
    fn answer_late(&self, kind: u32, _took_ns: u64) {
        self.late.lock().push(kind);
    }
    fn present_surface(
        &self,
        display: u32,
        iosurface_id: u32,
        generation: Option<u64>,
        answer: PresentAnswer,
    ) {
        self.presented.lock().push((iosurface_id, generation));
        self.seen.lock().push(Seen::Present(iosurface_id));
        (self.by_display.lock()).push((display, Some(Seen::Present(iosurface_id))));
        answer.answer(if iosurface_id == 0 || iosurface_id == HELD_SURFACE {
            RGFX_STATUS_OK
        } else {
            RGFX_STATUS_INVALID_ARGUMENT
        });
    }
    fn present_keep(&self, display: u32, answer: PresentAnswer) {
        self.seen.lock().push(Seen::Keep);
        self.by_display.lock().push((display, Some(Seen::Keep)));
        answer.answer(RGFX_STATUS_OK);
    }
    fn display_color(&self, color: &RgfxDisplayColor, entries: &[RgfxColorEntry]) {
        let seen = Seen::Color {
            stage: color.stage,
            first: color.first_entry,
            entries: entries.len(),
            red: entries.first().map_or(0, |e| e.x),
        };
        self.seen.lock().push(seen);
        self.by_display.lock().push((color.display, Some(seen)));
    }
}

/// A test screen's mode, and what it was told.
type ScreenRecord = (Arc<Mutex<Mode>>, Arc<Mutex<Vec<Told>>>);

/// A device, its stand-in guest, and what its host and screens saw.
struct Rig {
    device: Device,
    /// Display 0's screen's mode.
    mode: Arc<Mutex<Mode>>,
    /// Display 0's screen's other rates (`Screen::rates`), none at first.
    rates: Arc<Mutex<Vec<u32>>>,
    /// Display 0's set rate (`Screen::fixed_rate`), none at first.
    fixed: Arc<Mutex<Option<u32>>>,
    /// What display 0's screen was told.
    told: Arc<Mutex<Vec<Told>>>,
    /// The screens of displays 1 and up, on a device of more than one display.
    more: Vec<ScreenRecord>,
    interrupts: Arc<AtomicU32>,
    presented: Presented,
    /// The refreshes the host was told of.
    refreshes: Arc<AtomicU32>,
    /// What the host was handed on the presents' lane.
    seen: Arc<Mutex<Vec<Seen>>>,
    /// What the device told the host of the control completion ring.
    degraded: Arc<Mutex<Vec<RingDegradation>>>,
    /// The types of the commands whose answers the device told as late.
    late: Arc<Mutex<Vec<u32>>>,
    /// What the host was handed, by display.
    by_display: ByDisplay,
    /// Display 0's screen shows the scanout (`Screen::shows_scanout`): true at first.
    shows: Arc<AtomicBool>,
    /// Display 0's screen's modes are its own (`Screen::settled`): true at first.
    settled: Arc<AtomicBool>,
    /// What the host was asked of the scanout's pages, and its log, which a test keeps.
    scanout_log: Arc<Mutex<ScanoutLog>>,
    /// The time of its next refresh ([`Self::refresh`]).
    clock: AtomicU64,
    /// The guest's count of the submission ring.
    produced: u64,
    /// The guest's count of the completion ring.
    consumed: u64,
    seqno: u64,
}

const MODE: Mode = Mode {
    width: 1280,
    height: 800,
    refresh_mhz: NEVER_MHZ,
    scale_120ths: 240,
};

impl Rig {
    fn new() -> Rig {
        Rig::of_displays(1)
    }

    /// [`Self::new`], for a device of `count` displays.
    fn of_displays(count: usize) -> Rig {
        Rig::of_displays_connected(count, None)
    }

    /// [`Self::of_displays`], the device's displays with a connected state where `connected`
    /// gives them one (`Device::with_connected_screens`), display `i` plugged in at the start
    /// where its bit `i` is set.
    fn of_displays_connected(count: usize, connected: Option<u32>) -> Rig {
        Rig::of_mode(count, connected, MODE)
    }

    /// A rig of one display whose screen's mode is [`MODE`] at `refresh_mhz` from the device's
    /// make: its refresh thread runs at that rate, not [`NEVER_MHZ`], beside the test's own
    /// refreshes.
    fn at_rate(refresh_mhz: u32) -> Rig {
        Rig::of_mode(
            1,
            None,
            Mode {
                refresh_mhz,
                ..MODE
            },
        )
    }

    /// [`Self::of_displays_connected`], each screen's mode `mode`.
    fn of_mode(count: usize, connected: Option<u32>, mode: Mode) -> Rig {
        let interrupts = Arc::new(AtomicU32::new(0));
        let presented = Arc::new(Mutex::new(Vec::new()));
        let refreshes = Arc::new(AtomicU32::new(0));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let degraded = Arc::new(Mutex::new(Vec::new()));
        let late = Arc::new(Mutex::new(Vec::new()));
        let by_display = Arc::new(Mutex::new(Vec::new()));
        let scanout_log = Arc::new(Mutex::new(ScanoutLog::default()));
        let host = TestHost {
            interrupts: Arc::clone(&interrupts),
            presented: Arc::clone(&presented),
            refreshes: Arc::clone(&refreshes),
            seen: Arc::clone(&seen),
            degraded: Arc::clone(&degraded),
            late: Arc::clone(&late),
            by_display: Arc::clone(&by_display),
            scanout_log: Arc::clone(&scanout_log),
        };
        let mut rig = Rig::made_of(Box::new(host), Lanes::default(), count, connected, mode);
        rig.interrupts = interrupts;
        rig.presented = presented;
        rig.refreshes = refreshes;
        rig.seen = seen;
        rig.degraded = degraded;
        rig.late = late;
        rig.by_display = by_display;
        rig.scanout_log = scanout_log;
        rig
    }

    /// A rig whose device has `host` (what the rig records of the host's stays empty).
    fn with_host(host: Box<dyn Host>) -> Rig {
        Rig::with_lanes(host, Lanes::default())
    }

    /// [`Self::with_host`], the device's ring 0's lanes `lanes`.
    fn with_lanes(host: Box<dyn Host>, lanes: Lanes) -> Rig {
        Rig::with_displays(host, lanes, 1)
    }

    /// [`Self::with_lanes`], for a device of `count` displays, each screen's mode [`MODE`],
    /// handed over once each display's refresh thread has paced its next refresh by it
    /// ([`NEVER_MHZ`]), or waits unplugged.
    fn with_displays(host: Box<dyn Host>, lanes: Lanes, count: usize) -> Rig {
        Rig::made(host, lanes, count, None)
    }

    /// [`Self::with_displays`], with a connected state where `connected` gives one: the region
    /// then has the scanouts' tail.
    fn made(host: Box<dyn Host>, lanes: Lanes, count: usize, connected: Option<u32>) -> Rig {
        Rig::made_of(host, lanes, count, connected, MODE)
    }

    /// [`Self::made`], each screen's mode `mode`.
    fn made_of(
        host: Box<dyn Host>,
        lanes: Lanes,
        count: usize,
        connected: Option<u32>,
        mode: Mode,
    ) -> Rig {
        let mut screens: Vec<ScreenRecord> = (0..count)
            .map(|_| (Arc::new(Mutex::new(mode)), Arc::new(Mutex::new(Vec::new()))))
            .collect();
        let paced: Vec<Arc<AtomicBool>> = (0..count).map(|_| Arc::default()).collect();
        let interrupts = Arc::new(AtomicU32::new(0));
        let presented = Arc::new(Mutex::new(Vec::new()));
        let tail = if connected.is_some() {
            RGFX_SCANOUTS_SPAN as usize
        } else {
            0
        };
        let region = Arc::new(Region::with_tail(REGION_SIZE as usize, tail).unwrap());
        let rates = Arc::new(Mutex::new(Vec::new()));
        let fixed = Arc::new(Mutex::new(None));
        let shows = Arc::new(AtomicBool::new(true));
        let settled = Arc::new(AtomicBool::new(true));
        let shown = (screens.iter().enumerate())
            .map(|(i, (mode, told))| {
                let screen: Arc<dyn Screen> = Arc::new(TestScreen {
                    mode: Arc::clone(mode),
                    rates: if i == 0 {
                        Arc::clone(&rates)
                    } else {
                        Arc::default()
                    },
                    fixed: if i == 0 {
                        Arc::clone(&fixed)
                    } else {
                        Arc::default()
                    },
                    told: Arc::clone(told),
                    paced: Arc::clone(&paced[i]),
                    shows: if i == 0 {
                        Arc::clone(&shows)
                    } else {
                        Arc::new(AtomicBool::new(true))
                    },
                    settled: if i == 0 {
                        Arc::clone(&settled)
                    } else {
                        Arc::new(AtomicBool::new(true))
                    },
                });
                screen
            })
            .collect();
        let device = Device::with_lanes(region, host, shown, connected, lanes).unwrap();
        for (i, paced) in paced.iter().enumerate() {
            let waits = || device.shared.displays[i].waiting.load(Ordering::SeqCst);
            assert!(
                eventually(|| paced.load(Ordering::SeqCst) || waits()),
                "display {i}'s refresh thread neither read its screen's mode nor waits unplugged"
            );
        }
        let (mode, told) = screens.remove(0);
        Rig {
            device,
            mode,
            rates,
            fixed,
            told,
            more: screens,
            interrupts,
            presented,
            refreshes: Arc::new(AtomicU32::new(0)),
            seen: Arc::new(Mutex::new(Vec::new())),
            degraded: Arc::new(Mutex::new(Vec::new())),
            late: Arc::new(Mutex::new(Vec::new())),
            by_display: Arc::new(Mutex::new(Vec::new())),
            shows,
            settled,
            scanout_log: Arc::default(),
            clock: AtomicU64::new(RIG_FIRST_REFRESH),
            produced: 0,
            consumed: 0,
            seqno: 0,
        }
    }

    fn region(&self) -> &Region {
        &self.device.shared.region
    }

    /// The guest starts the device.
    fn start(&self) {
        self.device
            .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    }

    /// Writes `bytes` (a whole message, its size set) into the submission ring and publishes it,
    /// without a doorbell.
    fn publish(&mut self, bytes: &[u8]) {
        let data = RGFX_CONTROL_RING_DATA_SIZE as u64;
        let at = |count: u64| RGFX_CONTROL_SUBMIT_OFFSET + 256 + (count % data);
        let left = data - self.produced % data;
        let needed = bytes.len() as u64 + if left < bytes.len() as u64 { left } else { 0 };
        let mut waited = 0;
        while self.produced + needed
            - self
                .region()
                .atomic_u64(RGFX_CONTROL_SUBMIT_OFFSET + 0x40)
                .load(Ordering::SeqCst)
            > data
        {
            waited += 1;
            assert!(waited < 5000, "the host took nothing for 5 s");
            std::thread::sleep(Duration::from_millis(1));
        }
        if left < bytes.len() as u64 {
            let mut pad = [0u8; 8];
            pad[4..8].copy_from_slice(&(left as u32).to_le_bytes());
            self.region().write(at(self.produced), &pad);
            self.produced += left;
        }
        self.region().write(at(self.produced), bytes);
        self.produced += bytes.len() as u64;
        self.region()
            .atomic_u64(RGFX_CONTROL_SUBMIT_OFFSET)
            .store(self.produced, Ordering::SeqCst);
    }

    /// Sends a command: its `seqno` the next, its size its length; rings the doorbell where
    /// the host sleeps. The command's `seqno`.
    fn send(&mut self, mut command: Vec<u8>) -> u64 {
        self.seqno += 1;
        command[8..16].copy_from_slice(&self.seqno.to_le_bytes());
        set_size_of(&mut command);
        self.publish(&command);
        std::sync::atomic::fence(Ordering::SeqCst);
        let idle = self
            .region()
            .atomic_u32(RGFX_CONTROL_SUBMIT_OFFSET + 0x80)
            .load(Ordering::SeqCst);
        if idle == 1 {
            self.device
                .mmio_write(RGFX_REG_DOORBELL.into(), RGFX_CONTROL_RING_ID);
        }
        self.seqno
    }

    /// The next event of the completion ring where one is there now, past its padding; `None`
    /// otherwise, waiting for none.
    fn event_now(&mut self) -> Option<Vec<u8>> {
        let data = RGFX_CONTROL_RING_DATA_SIZE as u64;
        let at = |count: u64| RGFX_CONTROL_COMPLETE_OFFSET + 256 + (count % data);
        loop {
            let produced = self
                .region()
                .atomic_u64(RGFX_CONTROL_COMPLETE_OFFSET)
                .load(Ordering::SeqCst);
            if produced == self.consumed {
                return None;
            }
            let start = self.region().read(at(self.consumed), 8).unwrap();
            let size = u32::from_le_bytes(start[4..8].try_into().unwrap()) as usize;
            let r#type = u32::from_le_bytes(start[0..4].try_into().unwrap());
            let bytes = self.region().read(at(self.consumed), size).unwrap();
            self.consumed += size as u64;
            self.region()
                .atomic_u64(RGFX_CONTROL_COMPLETE_OFFSET + 0x40)
                .store(self.consumed, Ordering::SeqCst);
            if r#type != RGFX_MSG_PAD {
                return Some(bytes);
            }
        }
    }

    /// The next event of the completion ring, waiting for it [`PATIENCE`] polls at most; `None`
    /// where none came.
    fn event(&mut self) -> Option<Vec<u8>> {
        for _ in 0..PATIENCE {
            if let Some(bytes) = self.event_now() {
                return Some(bytes);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        self.event_now()
    }

    /// Whether no event comes for `ms` milliseconds of the clock: what a check that the host
    /// posts nothing waits, a span of its own, as the device's threads may take that long to
    /// post one.
    #[allow(clippy::disallowed_methods)] // test scaffolding: real time ends the wait
    fn quiet_for(&mut self, ms: u64) -> bool {
        let end = std::time::Instant::now() + Duration::from_millis(ms);
        while std::time::Instant::now() < end {
            if self.event_now().is_some() {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        self.event_now().is_none()
    }

    /// The next event, as a `COMPLETE`: its seqno and status.
    fn complete(&mut self) -> (u64, u32) {
        let bytes = self.event().expect("an answer");
        let c = RgfxComplete::read_from_bytes(&bytes).unwrap();
        assert_eq!(c.header.r#type, RGFX_EVT_COMPLETE);
        assert_eq!(c.header.size, 24);
        (c.header.seqno, c.status)
    }

    /// Waits, [`PATIENCE`] polls at most, for the lanes to have carried out every message handed
    /// to them: a message of one context's answered says nothing of another's.
    fn lanes_done(&self) {
        assert!(
            eventually(|| self.device.shared.lanes.idle()),
            "the lanes never carried out what they were handed"
        );
    }

    fn arm(&self) {
        self.region()
            .atomic_u32(RGFX_CONTROL_COMPLETE_OFFSET + 0xc0)
            .store(1, Ordering::SeqCst);
    }

    /// Waits, [`PATIENCE`] polls at most, for the host to have counted `count` interrupts, and
    /// fails where it never does or counts more (a rig whose host is the [`TestHost`]). The device
    /// raises after it publishes the event, on the thread that posts it
    /// ([`Host::raise_interrupt`]), so a guest that looks at the ring may find the event before
    /// the raise: a guest that armed the ring waits for the interrupt, and takes the event only
    /// then. One that takes it inside the post, between its publish and its look at `consumer`,
    /// is a guest awake that took every record, for which the post arms the ring again and raises
    /// nothing ([`crate::ring::rearm_or_raise`]).
    fn interrupts_reach(&self, count: u32) {
        let seen = || self.interrupts.load(Ordering::SeqCst);
        assert!(
            eventually(|| seen() >= count),
            "the host counted {} interrupts, never {count}",
            seen()
        );
        assert_eq!(
            seen(),
            count,
            "the host counted more interrupts than {count}"
        );
    }

    /// Whether the host's count of interrupts stays `count` over `polls` polls a millisecond's
    /// sleep apart: what a check that the device raises nothing waits, a span of its own, as a
    /// raise comes after the event it is for ([`Self::interrupts_reach`]).
    fn interrupts_stay(&self, count: u32, polls: u32) -> bool {
        let seen = || self.interrupts.load(Ordering::SeqCst);
        for _ in 0..polls {
            if seen() != count {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        seen() == count
    }

    fn told(&self) -> Vec<Told> {
        std::mem::take(&mut *self.told.lock())
    }

    /// One refresh of display 0: the first at [`RIG_FIRST_REFRESH`], each later one
    /// [`RIG_REFRESH_STEP`] after the one before.
    fn refresh(&self) {
        let now = self.clock.fetch_add(RIG_REFRESH_STEP, Ordering::SeqCst);
        self.device.shared.refresh(0, now);
    }
}

/// The device of `loader`, which nothing has used yet, takes the state of `saver`'s, written and
/// read as a suspended VM's snapshot, and the guest goes on there: the control rings are BAR 2's
/// bytes, which the host moves.
fn load(saver: &Rig, loader: &mut Rig) {
    saver.device.quiesce().unwrap();
    let mut bytes = Vec::new();
    saver.device.export_snapshot().encode(&mut bytes);
    let mut left = bytes.as_slice();
    let snap = DeviceSnapshot::decode(&mut left).unwrap();
    assert!(left.is_empty());
    let rings = (saver.region())
        .read(0, RGFX_ALLOCATIONS_OFFSET as usize)
        .unwrap();
    assert!(loader.region().write(0, &rings));
    assert_eq!(loader.device.import_snapshot(&snap), Ok(()));
    loader.device.unquiesce();
    (loader.produced, loader.consumed, loader.seqno) =
        (saver.produced, saver.consumed, saver.seqno);
}

fn set_size_of(bytes: &mut [u8]) {
    let len = bytes.len() as u32;
    bytes[4..8].copy_from_slice(&len.to_le_bytes());
}

fn get_displays() -> Vec<u8> {
    let c = RgfxGetDisplays {
        header: RgfxMsgHeader {
            r#type: RGFX_CMD_GET_DISPLAYS,
            ..Default::default()
        },
    };
    c.as_bytes().to_vec()
}

fn scanout(width: u32, height: u32, stride: u32, offset: u64) -> Vec<u8> {
    let c = RgfxSetScanout {
        header: RgfxMsgHeader {
            r#type: RGFX_CMD_SET_SCANOUT,
            ..Default::default()
        },
        display: 0,
        width,
        height,
        stride,
        offset,
    };
    c.as_bytes().to_vec()
}

fn vblank(enabled: u32) -> Vec<u8> {
    let c = RgfxSetVblank {
        header: RgfxMsgHeader {
            r#type: RGFX_CMD_SET_VBLANK,
            ..Default::default()
        },
        display: 0,
        enabled,
    };
    c.as_bytes().to_vec()
}

fn display_rate(display: u32, refresh_mhz: u32) -> Vec<u8> {
    let c = RgfxSetDisplayRate {
        header: RgfxMsgHeader {
            r#type: RGFX_CMD_SET_DISPLAY_RATE,
            ..Default::default()
        },
        display,
        refresh_mhz,
    };
    c.as_bytes().to_vec()
}

/// A host that offers `DISPLAY_RATE` ([`RGFX_FEATURE_EXT_DISPLAY_RATE`]), as every host of the
/// library's does.
struct RatesHost;

impl Host for RatesHost {
    fn raise_interrupt(&self, _vector: u32) {}
    fn features_ext(&self) -> u32 {
        RGFX_FEATURE_EXT_DISPLAY_RATE
    }
}

/// A rig whose host offers `DISPLAY_RATE`, its display 0's screen at 120 Hz, and whose guest takes
/// the bit where `takes` (a kext that knows it) before it starts the device.
fn rig_of_rates(takes: bool) -> Rig {
    let rig = Rig::with_host(Box::new(RatesHost));
    *rig.mode.lock() = Mode {
        refresh_mhz: 120_000,
        ..MODE
    };
    if takes {
        rig.device.mmio_write(
            RGFX_REG_DRIVER_FEATURES_EXT.into(),
            rig.device.mmio_read(RGFX_REG_FEATURES_EXT.into()),
        );
    }
    rig.start();
    rig
}

fn display_power(display: u32, on: u32) -> Vec<u8> {
    let c = RgfxSetDisplayPower {
        header: RgfxMsgHeader {
            r#type: RGFX_CMD_SET_DISPLAY_POWER,
            ..Default::default()
        },
        display,
        on,
    };
    c.as_bytes().to_vec()
}

fn present_surface(display: u32, iosurface_id: u32) -> Vec<u8> {
    let c = RgfxPresentSurface {
        header: RgfxMsgHeader {
            r#type: RGFX_CMD_PRESENT_SURFACE,
            ..Default::default()
        },
        display,
        iosurface_id,
        transaction_id: 9,
        flags: 0,
    };
    c.as_bytes().to_vec()
}

/// A `PRESENT_SURFACE` of display 0 with `flags`.
fn present_with_flags(iosurface_id: u32, flags: u32) -> Vec<u8> {
    let mut c = RgfxPresentSurface::read_from_bytes(&present_surface(0, iosurface_id)).unwrap();
    c.flags = flags;
    c.as_bytes().to_vec()
}

/// A `DISPLAY_COLOR` of `display`'s `stage`, entries `first` on of `count`, carrying `part`
/// entries, entry `k`'s red `first + k` as bits.
fn display_color(display: u32, stage: u32, count: u32, first: u32, part: u32) -> Vec<u8> {
    let c = RgfxDisplayColor {
        header: RgfxMsgHeader {
            r#type: RGFX_CMD_DISPLAY_COLOR,
            ..Default::default()
        },
        display,
        transaction_id: 9,
        stage,
        entry_count: count,
        first_entry: first,
        part_entries: part,
    };
    let mut bytes = c.as_bytes().to_vec();
    for k in 0..part {
        let entry = RgfxColorEntry {
            x: first + k,
            ..Default::default()
        };
        bytes.extend_from_slice(entry.as_bytes());
    }
    bytes
}

/// A table's `DISPLAY_COLOR`s reach the host in ring order, unanswered, on the presents' lane
/// before the present after them, and a kept present (`RGFX_PRESENT_KEEP`) is the host's
/// `present_keep`, answered with its word, as a present of a surface is.
#[test]
fn display_colors_reach_the_host_before_the_present_after_them() {
    let mut rig = Rig::new();
    rig.start();
    rig.send(display_color(0, RGFX_COLOR_POST_GAMMA, 300, 0, 256));
    rig.send(display_color(0, RGFX_COLOR_POST_GAMMA, 300, 256, 44));
    let seqno = rig.send(present_with_flags(0, RGFX_PRESENT_KEEP));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    rig.send(display_color(0, RGFX_COLOR_MATRIX, 3, 0, 3));
    let seqno = rig.send(present_surface(0, HELD_SURFACE));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    let color = |stage, first, entries| Seen::Color {
        stage,
        first,
        entries,
        red: first,
    };
    assert_eq!(
        *rig.seen.lock(),
        [
            color(RGFX_COLOR_POST_GAMMA, 0, 256),
            color(RGFX_COLOR_POST_GAMMA, 256, 44),
            Seen::Keep,
            color(RGFX_COLOR_MATRIX, 0, 3),
            Seen::Present(HELD_SURFACE),
        ]
    );
}

/// A kept present that names a surface, and a present with a flag the wire does not name, are
/// refused before the host is asked; a `DISPLAY_COLOR` of another display, one shorter than the
/// entries it names, and one naming more than a part may carry, are dropped unanswered.
#[test]
fn malformed_colors_and_kept_presents_are_refused() {
    let mut rig = Rig::new();
    rig.start();
    let seqno = rig.send(present_with_flags(HELD_SURFACE, RGFX_PRESENT_KEEP));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_INVALID_ARGUMENT));
    let seqno = rig.send(present_with_flags(0, 1 << 1));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_INVALID_ARGUMENT));
    rig.send(display_color(1, RGFX_COLOR_POST_GAMMA, 2, 0, 2));
    let mut short = display_color(0, RGFX_COLOR_POST_GAMMA, 2, 0, 2);
    short.truncate(size_of::<RgfxDisplayColor>() + size_of::<RgfxColorEntry>());
    rig.send(short);
    rig.send(display_color(
        0,
        RGFX_COLOR_POST_GAMMA,
        1024,
        0,
        RGFX_COLOR_PART_ENTRIES + 1,
    ));
    let seqno = rig.send(present_with_flags(0, RGFX_PRESENT_KEEP));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    assert_eq!(*rig.seen.lock(), [Seen::Keep]);
}

/// `PRESENT_SURFACE` hands display 0's surface to the host and answers whether it shows it: a
/// surface it holds, and 0 (the scanout again), succeed; one it holds no texture over is an
/// invalid argument; another display is refused before the host is asked. A present that carries
/// the surface's CPU generation hands it to the host
#[test]
fn present_surface_asks_the_host_and_answers_its_word() {
    let mut rig = Rig::new();
    rig.start();
    let seqno = rig.send(present_surface(0, HELD_SURFACE));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    let seqno = rig.send(present_surface(0, 5));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_INVALID_ARGUMENT));
    let seqno = rig.send(present_surface(1, HELD_SURFACE));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_NO_DISPLAY));
    let seqno = rig.send(present_surface(0, 0));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    let mut with_generation = present_surface(0, HELD_SURFACE);
    with_generation.extend_from_slice(RgfxPresentSurfaceGen { cpu_gen: 12 }.as_bytes());
    let seqno = rig.send(with_generation);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    assert_eq!(
        *rig.presented.lock(),
        [
            (HELD_SURFACE, None),
            (5, None),
            (0, None),
            (HELD_SURFACE, Some(12))
        ]
    );
}

/// A host whose interrupt resets the device, as a host's `raise_interrupt` may (it may call the
/// device), and which answers a present at once, inside [`Host::present_surface`]; it counts the
/// settles the device's resets ask of it ([`Host::reset_settles`]).
struct ResettingHost {
    shared: Arc<OnceLock<Weak<Shared>>>,
    resets: Arc<AtomicU32>,
    settles: Arc<AtomicU32>,
}

impl Host for ResettingHost {
    fn raise_interrupt(&self, _vector: u32) {
        if let Some(shared) = self.shared.get().and_then(Weak::upgrade) {
            shared.reset();
            self.resets.fetch_add(1, Ordering::SeqCst);
        }
    }
    fn reset_settles(&self) {
        self.settles.fetch_add(1, Ordering::SeqCst);
    }
    fn present_surface(
        &self,
        _display: u32,
        _iosurface_id: u32,
        _generation: Option<u64>,
        answer: PresentAnswer,
    ) {
        answer.answer(RGFX_STATUS_OK);
    }
}

/// A present the host answers at once raises the interrupt with no lock of the device's held: an
/// interrupt that resets the device returns
#[test]
fn a_present_answered_at_once_raises_with_no_lock_held() {
    let shared = Arc::new(OnceLock::new());
    let resets = Arc::new(AtomicU32::new(0));
    let mut rig = Rig::with_host(Box::new(ResettingHost {
        shared: Arc::clone(&shared),
        resets: Arc::clone(&resets),
        settles: Arc::default(),
    }));
    shared.set(Arc::downgrade(&rig.device.shared)).unwrap();
    rig.start();
    rig.arm();
    rig.send(present_surface(0, HELD_SURFACE));
    eventually(|| resets.load(Ordering::SeqCst) != 0);
    assert_eq!(
        resets.load(Ordering::SeqCst),
        1,
        "the reset inside the interrupt never returned"
    );
    assert_eq!(
        rig.device.mmio_read(RGFX_REG_STATUS.into()),
        RGFX_STATUS_RESET
    );
}

/// A reset made inside the device's raise asks the host for no settle ([`Host::reset_settles`]):
/// the host may hold around its raise what its settle takes, and the work the raise is part of
/// began before the reset and ends only once the reset returns. A reset made outside one, the
/// host's and the guest's `STATUS` 0, asks for it, once each
#[test]
fn a_reset_inside_a_raise_asks_for_no_settle() {
    let shared = Arc::new(OnceLock::new());
    let resets = Arc::new(AtomicU32::new(0));
    let settles = Arc::new(AtomicU32::new(0));
    let mut rig = Rig::with_host(Box::new(ResettingHost {
        shared: Arc::clone(&shared),
        resets: Arc::clone(&resets),
        settles: Arc::clone(&settles),
    }));
    shared.set(Arc::downgrade(&rig.device.shared)).unwrap();
    rig.start();
    rig.arm();
    rig.send(present_surface(0, HELD_SURFACE));
    eventually(|| resets.load(Ordering::SeqCst) != 0);
    assert_eq!(resets.load(Ordering::SeqCst), 1);
    assert_eq!(
        settles.load(Ordering::SeqCst),
        0,
        "the reset inside the raise asked for a settle"
    );
    rig.device.reset();
    assert_eq!(settles.load(Ordering::SeqCst), 1);
    rig.device.mmio_write(RGFX_REG_STATUS.into(), 0);
    assert_eq!(settles.load(Ordering::SeqCst), 2);
}

/// The registers read as the wire says, and `STATUS` follows the guest's writes
#[test]
fn the_registers_read_as_the_wire_says() {
    let rig = Rig::new();
    let read = |offset: u32| rig.device.mmio_read(offset.into());
    assert_eq!(read(RGFX_REG_MAGIC), 0x5846_4752);
    assert_eq!(read(RGFX_REG_VERSION), 3);
    assert_eq!(read(RGFX_REG_FEATURES_LO), 0);
    assert_eq!(read(RGFX_REG_FEATURES_HI), 0);
    assert_eq!(read(RGFX_REG_FEATURES_EXT), 0, "a host that offers none");
    assert_eq!(read(RGFX_REG_STATUS), 0);
    assert_eq!(
        read(RGFX_REG_REGION_SIZE_LO),
        (REGION_SIZE & 0xffff_ffff) as u32
    );
    assert_eq!(read(RGFX_REG_REGION_SIZE_HI), (REGION_SIZE >> 32) as u32);
    assert_eq!(read(RGFX_REG_DOORBELL), 0);
    // No `SURFACE_DEFERRED`, so no budget.
    assert_eq!(read(RGFX_REG_DEFERRED_BUDGET_LO), 0);
    assert_eq!(read(RGFX_REG_DEFERRED_BUDGET_HI), 0);
    assert_eq!(rig.device.region_size(), REGION_SIZE);
    rig.start();
    assert_eq!(read(RGFX_REG_STATUS), 1);
    rig.device.mmio_write(RGFX_REG_STATUS.into(), 7);
    assert_eq!(read(RGFX_REG_STATUS), 1, "other values are ignored");
    rig.device.mmio_write(RGFX_REG_STATUS.into(), 0);
    assert_eq!(read(RGFX_REG_STATUS), 0);
}

/// `FEATURES_EXT` reads the host's bits 64 to 95 with no take, before the driver starts and
/// after, across a reset, and a write there changes nothing
#[test]
fn features_ext_reads_the_host_s_bits_with_no_take() {
    struct Ext;
    impl Host for Ext {
        fn raise_interrupt(&self, _vector: u32) {}
        fn features_ext(&self) -> u32 {
            RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES
        }
    }
    let rig = Rig::with_host(Box::new(Ext));
    let read = || rig.device.mmio_read(RGFX_REG_FEATURES_EXT.into());
    assert_eq!(read(), RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES);
    rig.device.mmio_write(RGFX_REG_FEATURES_EXT.into(), 0);
    assert_eq!(read(), RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES);
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    assert_eq!(read(), RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES);
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(read(), RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES);
}

/// `GET_DISPLAYS` answers display 0, connected, with the screen's mode first, which it prefers,
/// then its smaller modes (`display::offered_modes`), each at the screen's rate; the interrupt is
/// raised only where the guest armed the ring, and clears `armed`
#[test]
fn get_displays_answers_the_screen_s_mode() {
    let mut rig = Rig::new();
    rig.start();
    let seqno = rig.send(get_displays());
    let bytes = rig.event().unwrap();
    assert_eq!(bytes.len(), 88);
    let header = RgfxMsgHeader::read_from_prefix(&bytes).unwrap().0;
    assert_eq!(
        (header.r#type, header.size, header.seqno),
        (RGFX_EVT_DISPLAYS, 88, seqno)
    );
    let words: Vec<u32> = bytes[16..]
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let n = NEVER_MHZ;
    assert_eq!(
        words,
        [
            1, 0, 1, 0, 4, 1280, 800, n, 1120, 700, n, 992, 620, n, 960, 600, n, 0
        ]
    );
    assert!(rig.interrupts_stay(0, 200), "not armed: nothing raised");
    rig.arm();
    rig.send(get_displays());
    rig.interrupts_reach(1);
    rig.event().unwrap();
    let armed = rig
        .region()
        .atomic_u32(RGFX_CONTROL_COMPLETE_OFFSET + 0xc0)
        .load(Ordering::SeqCst);
    assert_eq!(armed, 0);
}

/// A guest that took `DISPLAY_SCALE` is told the screen's scale between the display's record and
/// its modes, and on a screen above 1x is offered the larger mode after the others; one that did
/// not gets the answer without either (`get_displays_answers_the_screen_s_mode`)
#[test]
fn a_guest_that_took_display_scale_is_told_the_screen_s_scale() {
    struct Scales;
    impl Host for Scales {
        fn raise_interrupt(&self, _vector: u32) {}
        fn features(&self) -> u64 {
            RGFX_FEATURE_DISPLAY_SCALE
        }
    }
    let mut rig = Rig::with_host(Box::new(Scales));
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_DISPLAY_SCALE >> 32) as u32,
    );
    rig.start();
    let seqno = rig.send(get_displays());
    let bytes = rig.event().unwrap();
    let header = RgfxMsgHeader::read_from_prefix(&bytes).unwrap().0;
    assert_eq!(
        (header.r#type, header.size, header.seqno),
        (RGFX_EVT_DISPLAYS, 104, seqno)
    );
    let words: Vec<u32> = bytes[16..104]
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let n = NEVER_MHZ;
    assert_eq!(
        words,
        [
            1, 0, 1, 0, 5, 240, 0, 1280, 800, n, 1120, 700, n, 992, 620, n, 960, 600, n, 1696,
            1060, n
        ]
    );
}

/// A post whose guest took the record and armed the ring again before the post cleared `armed`
/// (a consumer already awake) raises nothing and leaves the ring armed; with the record not taken
/// the arm is cleared and the vector raised
#[test]
fn a_record_taken_before_the_clear_leaves_the_ring_armed() {
    let mut rig = Rig::new();
    rig.start();
    let take = Arc::new(AtomicBool::new(true));
    let t = Arc::clone(&take);
    rig.device
        .shared
        .completion
        .lock()
        .set_between(move |region, count| {
            if t.load(Ordering::SeqCst) {
                region
                    .atomic_u64(RGFX_CONTROL_COMPLETE_OFFSET + 0x40)
                    .store(count, Ordering::SeqCst);
            }
            region
                .atomic_u32(RGFX_CONTROL_COMPLETE_OFFSET + 0xc0)
                .store(1, Ordering::SeqCst);
        });
    let armed = |rig: &Rig| {
        rig.region()
            .atomic_u32(RGFX_CONTROL_COMPLETE_OFFSET + 0xc0)
            .load(Ordering::SeqCst)
    };
    rig.send(get_displays());
    rig.event().unwrap();
    // The post publishes the record, then clears `armed` and arms it again, all under the ring's
    // lock: once the lock is free, the post is over.
    drop(rig.device.shared.completion.lock());
    assert_eq!(armed(&rig), 1, "the guest's arm stands");
    assert!(rig.interrupts_stay(0, 200), "taken: nothing raised");
    take.store(false, Ordering::SeqCst);
    rig.send(get_displays());
    // The guest that armed and did not take waits for the interrupt (`Rig::interrupts_reach`).
    rig.interrupts_reach(1);
    rig.event().unwrap();
    assert_eq!(armed(&rig), 0);
}

/// Before the guest writes `STATUS` 1 nothing is taken; once it does, what it published is
#[test]
fn commands_wait_for_the_driver_s_start() {
    let mut rig = Rig::new();
    rig.send(get_displays());
    assert!(rig.quiet_for(200));
    rig.start();
    assert!(rig.event().is_some());
}

/// `SET_SCANOUT` shows pixels inside the guest's allocations, blanks with width 0, and refuses
/// a display, a range or a stride the device does not take, changing nothing
#[test]
fn set_scanout_checks_its_range() {
    let mut rig = Rig::new();
    rig.start();
    let alloc = RGFX_ALLOCATIONS_OFFSET;
    let s = rig.send(scanout(640, 480, 2560, alloc));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    let shown = Scanout {
        width: 640,
        height: 480,
        stride: 2560,
        offset: alloc,
    };
    assert_eq!(rig.told(), [Told::Scanout(Some(shown))]);
    for bytes in [
        scanout(640, 480, 2556, alloc),
        scanout(640, 480, 2562, alloc),
        scanout(640, 0, 2560, alloc),
        scanout(640, 480, 2560, alloc - 4096),
        scanout(640, 480, 2560, alloc + 2),
        scanout(640, 480, 2560, REGION_SIZE - 2560 * 479),
        scanout(640, 480, 2560, u64::MAX - 100),
    ] {
        let s = rig.send(bytes);
        assert_eq!(rig.complete(), (s, RGFX_STATUS_INVALID_ARGUMENT));
    }
    let mut bytes = scanout(640, 480, 2560, alloc);
    bytes[16] = 1;
    let s = rig.send(bytes);
    assert_eq!(rig.complete(), (s, RGFX_STATUS_NO_DISPLAY));
    assert_eq!(rig.told(), []);
    assert_eq!(
        rig.device.shared.displays[0].state.lock().scanout,
        Some(shown)
    );
    let s = rig.send(scanout(0, 0, 0, 0));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    assert_eq!(rig.told(), [Told::Scanout(None)]);
}

/// `SET_SCANOUT` keeps to the scanout's room, the `RGFX_SCANOUT_SPAN` bytes before the processes'
/// blocks: a scanout that ends at the room's end is shown, and one that reaches past it, or lies
/// in the blocks, is refused, changing nothing
#[test]
fn set_scanout_keeps_to_the_scanout_s_room() {
    let mut rig = Rig::new();
    rig.start();
    let span = 2560 * 479 + 2560;
    let end = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    let s = rig.send(scanout(640, 480, 2560, end - span));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    let shown = Scanout {
        width: 640,
        height: 480,
        stride: 2560,
        offset: end - span,
    };
    assert_eq!(rig.told(), [Told::Scanout(Some(shown))]);
    for bytes in [
        scanout(640, 480, 2560, end - span + 4),
        scanout(640, 480, 2560, end),
        scanout(640, 480, 2560, end + 0x10_0000),
        scanout(7680, 4400, 30720, RGFX_ALLOCATIONS_OFFSET),
    ] {
        let s = rig.send(bytes);
        assert_eq!(rig.complete(), (s, RGFX_STATUS_INVALID_ARGUMENT));
    }
    assert_eq!(rig.told(), []);
    assert_eq!(
        rig.device.shared.displays[0].state.lock().scanout,
        Some(shown)
    );
}

/// `SET_CURSOR` hands the screen the guest's image as straight RGBA, and `MOVE_CURSOR` its
/// position, unanswered; an image past the largest, or a hot spot outside it, is refused
#[test]
fn the_cursor_reaches_the_screen() {
    let mut rig = Rig::new();
    rig.start();
    let offset = RGFX_ALLOCATIONS_OFFSET + 0x1000;
    rig.region()
        .write(offset, &[0, 0, 128, 128, 10, 20, 30, 255]);
    let cursor = |width, height, hot_x, hot_y| {
        let c = RgfxSetCursor {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_SET_CURSOR,
                ..Default::default()
            },
            display: 0,
            width,
            height,
            hot_x,
            hot_y,
            reserved_24: 0,
            offset,
        };
        c.as_bytes().to_vec()
    };
    let s = rig.send(cursor(2, 1, 1, 0));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    let moved = RgfxMoveCursor {
        header: RgfxMsgHeader {
            r#type: RGFX_CMD_MOVE_CURSOR,
            ..Default::default()
        },
        display: 0,
        x: -3,
        y: 7,
        visible: 1,
    };
    rig.send(moved.as_bytes().to_vec());
    for bad in [
        cursor(257, 1, 0, 0),
        cursor(1, 257, 0, 0),
        cursor(2, 1, 2, 0),
        cursor(2, 1, 0, 1),
    ] {
        let s = rig.send(bad);
        assert_eq!(rig.complete(), (s, RGFX_STATUS_INVALID_ARGUMENT));
    }
    let s = rig.send(cursor(0, 0, 0, 0));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    assert_eq!(
        rig.told(),
        [
            Told::Cursor(Some(CursorImage {
                width: 2,
                height: 1,
                hot_spot: (1, 0),
                rgba: vec![255, 0, 0, 128, 30, 20, 10, 255],
            })),
            Told::Moved(-3, 7, true),
            Told::Cursor(None),
        ]
    );
}

/// An image taller than it is wide, 128 x 256, and the largest image there is, from the slot a kext
/// keeps for it at the region's end, reach the screen whole
#[test]
fn the_largest_pointers_reach_the_screen() {
    let mut rig = Rig::new();
    rig.start();
    let offset = REGION_SIZE - RGFX_CURSOR_SPAN;
    for (width, height) in [(128, 256), (RGFX_CURSOR_MAX_SIZE, RGFX_CURSOR_MAX_SIZE)] {
        let len = (width * height * 4) as usize;
        // Opaque, so that the image's straight colours are its premultiplied ones.
        let bgra: Vec<u8> = (0..len)
            .map(|i| if i % 4 == 3 { 255 } else { (i / 4 % 251) as u8 })
            .collect();
        rig.region().write(offset, &bgra);
        let command = RgfxSetCursor {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_SET_CURSOR,
                ..Default::default()
            },
            display: 0,
            width,
            height,
            hot_x: 40,
            hot_y: height - 1,
            reserved_24: 0,
            offset,
        };
        let s = rig.send(command.as_bytes().to_vec());
        assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
        // Grey pixels: BGRA and RGBA are the same bytes.
        assert_eq!(
            rig.told(),
            [Told::Cursor(Some(CursorImage {
                width,
                height,
                hot_spot: (40, height - 1),
                rgba: bgra,
            }))]
        );
    }
}

/// A type the device has no command for, and a message shorter than its command, are answered
/// with their statuses
#[test]
fn unknown_and_short_commands_are_answered() {
    let mut rig = Rig::new();
    rig.start();
    let unknown = RgfxMsgHeader {
        r#type: 0x77,
        ..Default::default()
    };
    let s = rig.send(unknown.as_bytes().to_vec());
    assert_eq!(rig.complete(), (s, RGFX_STATUS_UNKNOWN_COMMAND));
    let short = RgfxMsgHeader {
        r#type: RGFX_CMD_SET_SCANOUT,
        ..Default::default()
    };
    let s = rig.send(short.as_bytes().to_vec());
    assert_eq!(rig.complete(), (s, RGFX_STATUS_INVALID_ARGUMENT));
}

/// The refreshes' times keep to their grid, a period apart from the first, as a panel's vblanks
/// do: a thread that wakes late for a tick still stamps the tick's time, and one held over
/// periods skips to the grid's last tick not after now, then goes on a period at a time; the grid
/// counts every tick it moves on by, skipped or not, as a panel's vblank counter counts them
#[test]
fn refresh_times_keep_to_their_grid_under_a_late_wake() {
    const PERIOD: u64 = 8_333_333;
    let start = 1_000_000_000;
    let mut grid = super::RefreshGrid::new(start);
    // On time: the thread asks before the tick, and sleeps to it.
    assert_eq!(grid.advance(PERIOD, start + 10), (start + PERIOD, 1));
    // Asked 400 us after that tick (it woke late, and the refresh took its time): the next is
    // still a period after the tick, not after the wake.
    assert_eq!(
        grid.advance(PERIOD, start + PERIOD + 400_000),
        (start + 2 * PERIOD, 1)
    );
    // Held 2.5 periods past the tick it slept to: no burst, the grid's last tick before now,
    // and the ticks at 3 and 4 periods both count.
    let now = start + 2 * PERIOD + 5 * PERIOD / 2;
    assert_eq!(grid.advance(PERIOD, now), (start + 4 * PERIOD, 2));
    assert_eq!(grid.advance(PERIOD, now + 1), (start + 5 * PERIOD, 1));
    // A new mode's period runs from the last tick, and its ticks count in that period.
    assert_eq!(
        grid.advance(2 * PERIOD, start + 5 * PERIOD),
        (start + 7 * PERIOD, 1)
    );
    // Asked exactly on a tick past the next: that tick is the grid's, and both count.
    assert_eq!(
        grid.advance(2 * PERIOD, start + 11 * PERIOD),
        (start + 11 * PERIOD, 2)
    );
}

/// A late wake counts a tick that preceded the enable and tells the host of the refresh.
/// Only a tick at or after the enable sends the guest a `VBLANK`.
#[test]
fn enabling_vblank_does_not_replay_an_earlier_tick() {
    let mut rig = Rig::new();
    rig.start();
    rig.send(scanout(16, 4, 128, RGFX_ALLOCATIONS_OFFSET));
    rig.complete();
    let set = |rig: &mut Rig, at, enabled| {
        rig.device.shared.displays[0].state.lock().vblank_time = at;
        let seq = rig.send(vblank(enabled));
        assert_eq!(rig.complete(), (seq, RGFX_STATUS_OK));
    };
    set(&mut rig, 200, 1);
    rig.device.shared.refresh(0, 100);
    assert!(rig.event_now().is_none());
    assert_eq!(rig.refreshes.load(Ordering::SeqCst), 1);
    // The second enable leaves the first one's tick eligible.
    set(&mut rig, 210, 2);
    rig.device.shared.refresh(0, 200);
    let v = RgfxVblank::read_from_bytes(&rig.event().unwrap()).unwrap();
    assert_eq!((v.count, v.host_time_ns), (2, 200));
    set(&mut rig, 250, 0);
    rig.device.shared.refresh(0, 300);
    set(&mut rig, 401, 1);
    rig.device.shared.refresh(0, 400);
    assert!(rig.event_now().is_none());
    rig.device.shared.refresh(0, 500);
    let v = RgfxVblank::read_from_bytes(&rig.event().unwrap()).unwrap();
    assert_eq!((v.count, v.host_time_ns), (5, 500));
    assert_eq!(rig.refreshes.load(Ordering::SeqCst), 5);
}

/// A saved display keeps its enable and count across a change of the host's clock.
#[test]
fn a_restored_vblank_does_not_inherit_the_old_host_clock() {
    let mut saver = Rig::new();
    saver.start();
    saver.send(scanout(16, 4, 128, RGFX_ALLOCATIONS_OFFSET));
    saver.complete();
    saver.device.shared.displays[0].state.lock().vblank_time = 50_000;
    let seq = saver.send(vblank(1));
    assert_eq!(saver.complete(), (seq, RGFX_STATUS_OK));
    saver.device.shared.refresh(0, 51_000);
    let first = RgfxVblank::read_from_bytes(&saver.event().unwrap()).unwrap();
    let mut loader = Rig::new();
    load(&saver, &mut loader);
    loader.device.shared.refresh(0, 200);
    let resumed = RgfxVblank::read_from_bytes(&loader.event().unwrap()).unwrap();
    assert_eq!(resumed.count, first.count + 1);
    assert_eq!(resumed.host_time_ns, 200);
}

/// A refresh after skipped ticks moves `VBLANK`'s count on by every tick, so the guest's period
/// (time over count between two `VBLANK`s) stays the display's, not a multiple of it
#[test]
fn a_vblank_after_skipped_ticks_counts_each() {
    let mut rig = Rig::new();
    rig.start();
    rig.send(scanout(16, 4, 128, RGFX_ALLOCATIONS_OFFSET));
    rig.complete();
    let s = rig.send(vblank(1));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    rig.told();
    rig.device.shared.refresh_ticks(0, 1000, 1, 16_666_667);
    let first = RgfxVblank::read_from_bytes(&rig.event().unwrap())
        .unwrap()
        .count;
    rig.device.shared.refresh_ticks(0, 4000, 3, 16_666_667);
    let v = RgfxVblank::read_from_bytes(&rig.event().unwrap()).unwrap();
    assert_eq!((v.count.wrapping_sub(first), v.host_time_ns), (3, 4000));
}

/// The host is told the grid's period at each refresh, the one the refresh thread stepped by,
/// not the time since the refresh before: a refresh three and a half periods late, and one just
/// after it, each tell the period
#[test]
fn a_refresh_tells_the_host_its_grid_s_period() {
    const PERIOD: u64 = 16_666_667;
    /// A host that records each refresh's display and period.
    struct Periods(Arc<Mutex<Vec<(u32, u64)>>>);
    impl Host for Periods {
        fn raise_interrupt(&self, _vector: u32) {}
        fn refreshed(&self, display: u32, period_ns: u64) {
            self.0.lock().push((display, period_ns));
        }
    }
    let told = Arc::new(Mutex::new(Vec::new()));
    let rig = Rig::with_host(Box::new(Periods(Arc::clone(&told))));
    let shared = Arc::clone(&rig.device.shared);
    let start = 1_000_000_000;
    let mut grid = super::RefreshGrid::new(start);
    for now in [
        start + 10,
        start + PERIOD + 7 * PERIOD / 2,
        start + 5 * PERIOD - 10,
    ] {
        assert!(shared.refresh_on_grid(0, &mut grid, PERIOD, now, |_| true));
    }
    assert_eq!(*told.lock(), [(0, PERIOD); 3]);
}

/// The refresh thread's step (`Shared::refresh_on_grid`) hands its grid's ticks to the refresh:
/// asked three and a half periods after the grid's last tick, it refreshes once, stamped with the
/// grid's last tick not after the ask, and that one `VBLANK`'s count moves on by the three ticks
/// the grid passed; asked before the next tick, it waits to it, and the count moves on by one
#[test]
fn a_refresh_three_periods_late_is_one_vblank_counting_three_ticks() {
    const PERIOD: u64 = 16_666_667;
    let mut rig = Rig::new();
    rig.start();
    rig.send(scanout(16, 4, 128, RGFX_ALLOCATIONS_OFFSET));
    rig.complete();
    let s = rig.send(vblank(1));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    rig.told();
    let shared = Arc::clone(&rig.device.shared);
    let start = 1_000_000_000;
    let mut grid = super::RefreshGrid::new(start);
    let mut waits = Vec::new();
    let mut wait = |tick: u64| {
        waits.push(tick);
        true
    };
    let mut refresh = |now| shared.refresh_on_grid(0, &mut grid, PERIOD, now, &mut wait);
    assert!(refresh(start + 10));
    let first = RgfxVblank::read_from_bytes(&rig.event().unwrap()).unwrap();
    assert_eq!(first.host_time_ns, start + PERIOD);
    // Three and a half periods after that tick: the ticks at 2, 3 and 4 periods have passed.
    let late = start + PERIOD + 7 * PERIOD / 2;
    assert!(refresh(late));
    let v = RgfxVblank::read_from_bytes(&rig.event().unwrap()).unwrap();
    assert_eq!(
        (v.count.wrapping_sub(first.count), v.host_time_ns),
        (3, start + 4 * PERIOD)
    );
    assert!(rig.quiet_for(5), "one VBLANK for the three ticks");
    assert!(refresh(late + 10));
    let w = RgfxVblank::read_from_bytes(&rig.event().unwrap()).unwrap();
    assert_eq!(
        (w.count.wrapping_sub(v.count), w.host_time_ns),
        (1, start + 5 * PERIOD)
    );
    assert_eq!(
        waits,
        [start + PERIOD, start + 4 * PERIOD, start + 5 * PERIOD]
    );
}

/// A refresh shows nothing again before the guest has a scanout, and the scanout at each refresh
/// once it has one; `VBLANK` carries the refresh count while it is on; the host is told of each
/// refresh
#[test]
fn a_refresh_presents_the_scanout_and_sends_vblank() {
    let mut rig = Rig::new();
    rig.start();
    rig.refresh();
    assert_eq!(rig.told(), []);
    assert_eq!(rig.refreshes.load(Ordering::SeqCst), 1);
    rig.send(scanout(16, 4, 128, RGFX_ALLOCATIONS_OFFSET));
    rig.complete();
    rig.told();
    rig.refresh();
    assert_eq!(rig.told(), [Told::Present]);
    let s = rig.send(vblank(1));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    rig.refresh();
    let bytes = rig.event().unwrap();
    let v = RgfxVblank::read_from_bytes(&bytes).unwrap();
    assert_eq!(
        (v.header.r#type, v.header.size, v.header.seqno, v.count),
        (RGFX_EVT_VBLANK, 40, 0, 3)
    );
    assert_eq!(v.host_time_ns, RIG_FIRST_REFRESH + 2 * RIG_REFRESH_STEP);
    rig.send(vblank(0));
    rig.complete();
    rig.refresh();
    assert!(rig.quiet_for(200));
    assert_eq!(rig.refreshes.load(Ordering::SeqCst), 4);
}

/// Where the host keeps a dirty log of the scanout's pages, a refresh shows the scanout again only
/// where the log says the guest wrote it since the last ask, which names the scanout's span: a
/// refresh over unwritten pages shows nothing, while `VBLANK` carries every refresh's count as
/// before, and a write shows once. Once the screen shows no scanout the watch ends, told to the
/// host once, and nothing more is asked until the screen shows the scanout again, which starts a
/// new watch; a blanked scanout ends it too
#[test]
fn a_refresh_presents_the_scanout_only_when_the_host_saw_it_written() {
    const REFRESHES: u64 = 10;
    let mut rig = Rig::new();
    rig.scanout_log.lock().kept = true;
    rig.start();
    let alloc = RGFX_ALLOCATIONS_OFFSET;
    rig.send(scanout(16, 4, 128, alloc));
    rig.complete();
    rig.told();
    let s = rig.send(vblank(1));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    let mut counts = Vec::new();
    let mut refresh = |rig: &mut Rig| {
        rig.refresh();
        let bytes = rig.event().expect("a VBLANK");
        let v = RgfxVblank::read_from_bytes(&bytes).unwrap();
        assert_eq!(v.header.r#type, RGFX_EVT_VBLANK);
        counts.push(v.count);
    };
    for _ in 0..REFRESHES {
        refresh(&mut rig);
    }
    assert_eq!(
        rig.told(),
        [],
        "a refresh over unwritten pages showed the scanout"
    );
    let span = Some((alloc, 128 * 3 + 16 * 4));
    assert_eq!(
        std::mem::take(&mut rig.scanout_log.lock().asks),
        vec![(0, span); REFRESHES as usize]
    );

    // A write, as the log saw it: the next refresh shows the scanout, once.
    rig.scanout_log.lock().written = true;
    refresh(&mut rig);
    assert_eq!(rig.told(), [Told::Present]);
    refresh(&mut rig);
    assert_eq!(rig.told(), []);

    // The screen shows something else: the watch ends, told once, and nothing is asked after.
    rig.shows.store(false, Ordering::SeqCst);
    rig.scanout_log.lock().asks.clear();
    rig.scanout_log.lock().written = true;
    refresh(&mut rig);
    refresh(&mut rig);
    assert_eq!(rig.told(), []);
    assert_eq!(
        std::mem::take(&mut rig.scanout_log.lock().asks),
        [(0, None)]
    );

    // It shows the scanout again: a new watch asks, and shows what the log saw.
    rig.shows.store(true, Ordering::SeqCst);
    refresh(&mut rig);
    assert_eq!(rig.told(), [Told::Present]);
    assert_eq!(
        std::mem::take(&mut rig.scanout_log.lock().asks),
        [(0, span)]
    );
    assert_eq!(
        counts,
        (1..=REFRESHES + 5).collect::<Vec<_>>(),
        "a refresh posted no VBLANK"
    );

    // A blanked scanout ends the watch, told once.
    rig.send(scanout(0, 0, 0, 0));
    rig.complete();
    rig.told();
    rig.refresh();
    rig.refresh();
    assert_eq!(
        std::mem::take(&mut rig.scanout_log.lock().asks),
        [(0, None)]
    );
    assert_eq!(rig.told(), []);
}

/// Once the guest has been told the display's mode, a change of the screen's mode is told
/// once with `DISPLAY_CHANGED`, and `GET_DISPLAYS` then answers the new one
#[test]
fn a_new_mode_is_told_with_display_changed() {
    let mut rig = Rig::new();
    rig.start();
    *rig.mode.lock() = Mode { width: 800, ..MODE };
    rig.refresh();
    assert!(rig.quiet_for(200), "the guest was told no mode yet");
    rig.send(get_displays());
    rig.event().unwrap();
    *rig.mode.lock() = MODE;
    rig.refresh();
    let bytes = rig.event().unwrap();
    let c = RgfxDisplayChanged::read_from_bytes(&bytes).unwrap();
    assert_eq!(
        (c.header.r#type, c.header.size, c.display),
        (RGFX_EVT_DISPLAY_CHANGED, 24, 0)
    );
    rig.refresh();
    assert!(rig.quiet_for(200), "told once");
    rig.send(get_displays());
    let bytes = rig.event().unwrap();
    assert_eq!(u32::from_le_bytes(bytes[36..40].try_into().unwrap()), 1280);
}

/// A change of the screen's scale alone, the window moved to a screen of another scale, is a new
/// mode: told once with `DISPLAY_CHANGED`
#[test]
fn a_new_scale_is_told_with_display_changed() {
    let mut rig = Rig::new();
    rig.start();
    rig.send(get_displays());
    rig.event().unwrap();
    *rig.mode.lock() = Mode {
        scale_120ths: 120,
        ..MODE
    };
    rig.refresh();
    let bytes = rig.event().unwrap();
    let c = RgfxDisplayChanged::read_from_bytes(&bytes).unwrap();
    assert_eq!((c.header.r#type, c.display), (RGFX_EVT_DISPLAY_CHANGED, 0));
    rig.refresh();
    assert!(rig.quiet_for(200), "told once");
}

/// The modes of display 0 in a `DISPLAYS` answer with no scale, each `[width, height,
/// refresh_mhz]`.
fn modes_of_display_0(bytes: &[u8]) -> Vec<[u32; 3]> {
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    (0..word(32) as usize)
        .map(|i| {
            let at = 36 + i * 12;
            [word(at), word(at + 4), word(at + 8)]
        })
        .collect()
}

/// For a guest that took `DISPLAY_RATE`, a change of the screen's other rates alone, a borderless
/// window moved to a screen of its size that lists other rates, changes the modes the display
/// offers: told once with `DISPLAY_CHANGED`, and `GET_DISPLAYS` then answers every size again at
/// each rate below the screen's
#[test]
fn a_screen_s_new_rates_are_told_with_display_changed() {
    let mut rig = rig_of_rates(true);
    rig.send(get_displays());
    let alone = modes_of_display_0(&rig.event().unwrap());
    assert!(alone.iter().all(|m| m[2] == 120_000), "{alone:?}");
    *rig.rates.lock() = vec![120_000, 60_000];
    rig.refresh();
    let bytes = rig.event().unwrap();
    let c = RgfxDisplayChanged::read_from_bytes(&bytes).unwrap();
    assert_eq!((c.header.r#type, c.display), (RGFX_EVT_DISPLAY_CHANGED, 0));
    rig.refresh();
    assert!(rig.quiet_for(200), "told once");
    rig.send(get_displays());
    let modes = modes_of_display_0(&rig.event().unwrap());
    let again: Vec<[u32; 3]> = (alone.iter()).map(|m| [m[0], m[1], 60_000]).collect();
    assert_eq!(modes, [alone.clone(), again].concat());
    // The rates gone again: told again, and the display offers its sizes at 120 alone.
    rig.rates.lock().clear();
    rig.refresh();
    let bytes = rig.event().unwrap();
    let c = RgfxDisplayChanged::read_from_bytes(&bytes).unwrap();
    assert_eq!((c.header.r#type, c.display), (RGFX_EVT_DISPLAY_CHANGED, 0));
    rig.send(get_displays());
    assert_eq!(modes_of_display_0(&rig.event().unwrap()), alone);
}

/// The next event: display 0's `DISPLAY_CHANGED`.
fn changed(rig: &mut Rig) {
    let bytes = rig.event().unwrap();
    let c = RgfxDisplayChanged::read_from_bytes(&bytes).unwrap();
    assert_eq!((c.header.r#type, c.display), (RGFX_EVT_DISPLAY_CHANGED, 0));
}

/// The period of display 0's refreshes, in nanoseconds.
fn refresh_period(rig: &Rig) -> u64 {
    let shared = &rig.device.shared;
    shared.refresh_period_ns(&shared.displays[0])
}

/// A guest that took `DISPLAY_RATE` and set a mode at a rate its display offers below the
/// screen's (`SET_DISPLAY_RATE`) has the display's refreshes, its `VBLANK`s and the presents
/// answered at them, run at that rate; at the screen's again where it sets the screen's, where
/// the display stops offering the rate (the window moved to a screen that lists it not), and
/// after a reset; a rate the display does not offer leaves them at the screen's
#[test]
fn a_display_s_refreshes_run_at_the_rate_the_guest_set() {
    const AT_120: u64 = 8_333_333;
    const AT_60: u64 = 16_666_666;
    let mut rig = rig_of_rates(true);
    *rig.rates.lock() = vec![60_000];
    rig.send(get_displays());
    rig.event().unwrap();
    assert_eq!(
        refresh_period(&rig),
        AT_120,
        "the screen's until the guest sets a rate"
    );
    let s = rig.send(display_rate(0, 60_000));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    assert_eq!(refresh_period(&rig), AT_60);
    let s = rig.send(display_rate(0, 120_000));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    assert_eq!(refresh_period(&rig), AT_120);
    // A rate the display does not offer.
    let s = rig.send(display_rate(0, 50_000));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    assert_eq!(refresh_period(&rig), AT_120);
    // The rate gone from the screen's list: the screen's at the refresh that finds it gone.
    let s = rig.send(display_rate(0, 60_000));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    assert_eq!(refresh_period(&rig), AT_60);
    rig.rates.lock().clear();
    rig.refresh();
    assert_eq!(refresh_period(&rig), AT_120);
    changed(&mut rig);
    *rig.rates.lock() = vec![60_000];
    rig.refresh();
    assert_eq!(refresh_period(&rig), AT_60, "offered again");
    changed(&mut rig);
    // A display the guest does not see.
    let s = rig.send(display_rate(1, 60_000));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_NO_DISPLAY));
    // A reset forgets the rate.
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(refresh_period(&rig), AT_120);
}

/// The log has a display's rate once the guest sets one, with who chose it and its screen's, and
/// each change of either: nothing before the guest set it, nor at a refresh that changes nothing,
/// nor at a guest that starts again at the same rate
#[test]
fn the_log_has_the_rate_a_display_refreshes_at_and_each_change() {
    let mut rig = rig_of_rates(true);
    *rig.rates.lock() = vec![60_000];
    rig.send(get_displays());
    rig.event().unwrap();
    // Refreshes a while on, twice, and the lines said since the last such.
    let said = |rig: &Rig| {
        let log = &rig.device.shared.displays[0].rate_log;
        log.let_go();
        refresh_period(rig);
        log.let_go();
        refresh_period(rig);
        std::mem::take(&mut *log.lines.lock())
    };
    let set = |rig: &mut Rig, rate: u32| {
        let s = rig.send(display_rate(0, rate));
        assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    };
    assert_eq!(said(&rig), [""; 0], "no rate set yet");
    set(&mut rig, 120_000);
    let at_120 = "display 0 refreshes at 120.00 Hz, which the guest chose (its screen's is \
                  120.00 Hz)";
    assert_eq!(said(&rig), [at_120]);
    set(&mut rig, 120_000);
    assert_eq!(said(&rig), [""; 0], "the same again");
    set(&mut rig, 60_000);
    let at_60 = "display 0 refreshes at 60.00 Hz, which the guest chose (its screen's is 120.00 \
                 Hz)";
    assert_eq!(said(&rig), [at_60]);
    // The window moves to a screen that lists the rate not. The refresh that finds it there still
    // has the modes of the screen before: its rates are not said.
    rig.rates.lock().clear();
    rig.mode.lock().refresh_mhz = 144_000;
    rig.refresh();
    changed(&mut rig);
    let moved = "display 0 refreshes at 144.00 Hz, as it doesn't offer the 60.00 Hz the guest set \
                 (its screen's is 144.00 Hz)";
    assert_eq!(said(&rig), [moved]);
    // The VM's settings set one, which the guest then sets.
    *rig.fixed.lock() = Some(60_000);
    rig.refresh();
    changed(&mut rig);
    let settings = "display 0 refreshes at 60.00 Hz, which the VM's settings set (its screen's is \
                    144.00 Hz)";
    assert_eq!(said(&rig), [settings]);
    // A screen whose modes are not its own yet says nothing.
    rig.settled.store(false, Ordering::SeqCst);
    rig.mode.lock().refresh_mhz = 120_000;
    assert_eq!(said(&rig), [""; 0], "not settled");
    rig.settled.store(true, Ordering::SeqCst);
    let settled = "display 0 refreshes at 60.00 Hz, which the VM's settings set (its screen's is \
                   120.00 Hz)";
    assert_eq!(said(&rig), [settled]);
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(said(&rig), [""; 0], "a reset");
}

/// The log has the size of what a display shows once the guest drives it, and each change of it or
/// of its window's: nothing before the guest set a rate, as the firmware's drivers never do, nor
/// while its screen's modes are not its own
#[test]
fn the_log_has_the_size_a_display_shows_and_each_change() {
    let mut rig = rig_of_rates(true);
    rig.send(get_displays());
    rig.event().unwrap();
    // Refreshes at sizes that have stood long enough, and the lines said since the last such.
    let said = |rig: &Rig| {
        let log = &rig.device.shared.displays[0].size_log;
        refresh_period(rig);
        log.let_stand();
        refresh_period(rig);
        std::mem::take(&mut *log.lines.lock())
    };
    let set = |rig: &mut Rig, message: Vec<u8>| {
        let s = rig.send(message);
        assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    };
    let show = |rig: &mut Rig, width: u32, height: u32| {
        set(
            rig,
            scanout(width, height, width * 4, RGFX_ALLOCATIONS_OFFSET),
        );
    };
    let window = |rig: &Rig, width: u32, height: u32| {
        let mut mode = rig.mode.lock();
        (mode.width, mode.height) = (width, height);
    };
    window(&rig, 1280, 720);
    show(&mut rig, 1280, 720);
    assert_eq!(said(&rig), [""; 0], "no rate set yet");
    set(&mut rig, display_rate(0, 120_000));
    assert_eq!(said(&rig), ["display 0 shows the guest's 1280x720"]);
    assert_eq!(said(&rig), [""; 0], "the same");
    window(&rig, 1920, 1080);
    rig.settled.store(false, Ordering::SeqCst);
    assert_eq!(said(&rig), [""; 0], "not settled");
    rig.settled.store(true, Ordering::SeqCst);
    let scaled = "display 0 shows the guest's 1280x720, scaled to 1920x1080";
    assert_eq!(said(&rig), [scaled]);
    show(&mut rig, 1920, 1080);
    assert_eq!(said(&rig), ["display 0 shows the guest's 1920x1080"]);
}

/// The option ROM and Ambrosia's module, which never take `DISPLAY_RATE`, are offered each size at
/// the screen's rate alone, whatever other rates the screen lists, and their display refreshes at
/// the screen's rate
#[test]
fn a_firmware_driver_is_offered_the_screen_s_rate_alone() {
    let mut rig = rig_of_rates(false);
    *rig.rates.lock() = vec![60_000];
    assert_eq!(rig.device.mmio_read(RGFX_REG_DRIVER_FEATURES_EXT.into()), 0);
    rig.send(get_displays());
    let modes = modes_of_display_0(&rig.event().unwrap());
    assert!(!modes.is_empty());
    assert!(modes.iter().all(|m| m[2] == 120_000), "{modes:?}");
    rig.refresh();
    assert!(rig.quiet_for(200), "no change told");
    assert_eq!(refresh_period(&rig), 8_333_333);
}

/// A display whose rate is set (`Screen::fixed_rate`, a VM's refresh rate) offers a guest that
/// took `DISPLAY_RATE` every size at that one rate alone, whatever other rates its screen lists,
/// and its refreshes run at it once the guest sets it; unset again, the display offers the
/// screen's rates as before, told with `DISPLAY_CHANGED`
#[test]
fn a_display_of_a_set_rate_offers_every_size_at_it_alone() {
    const AT_60: u64 = 16_666_666;
    let mut rig = rig_of_rates(true);
    *rig.rates.lock() = vec![60_000, 50_000];
    rig.send(get_displays());
    let all = modes_of_display_0(&rig.event().unwrap());
    let sizes: Vec<[u32; 2]> = (all.iter().filter(|m| m[2] == 120_000))
        .map(|m| [m[0], m[1]])
        .collect();
    assert!(all.iter().any(|m| m[2] == 60_000) && all.iter().any(|m| m[2] == 50_000));
    *rig.fixed.lock() = Some(60_000);
    rig.refresh();
    changed(&mut rig);
    rig.send(get_displays());
    let set = modes_of_display_0(&rig.event().unwrap());
    let want: Vec<[u32; 3]> = sizes.iter().map(|s| [s[0], s[1], 60_000]).collect();
    assert_eq!(set, want, "every size at 60 alone");
    let s = rig.send(display_rate(0, 60_000));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    assert_eq!(refresh_period(&rig), AT_60);
    // Unset: the screen's rates again.
    *rig.fixed.lock() = None;
    rig.refresh();
    changed(&mut rig);
    rig.send(get_displays());
    assert_eq!(modes_of_display_0(&rig.event().unwrap()), all);
}

/// A set rate above the screen's is lowered to the screen's: every size at the screen's rate
/// alone, none above it, as the host's screen shows no frame faster than it runs
#[test]
fn a_set_rate_above_the_screen_s_is_lowered_to_it() {
    let mut rig = rig_of_rates(true);
    *rig.rates.lock() = vec![60_000];
    *rig.fixed.lock() = Some(144_000);
    rig.send(get_displays());
    let modes = modes_of_display_0(&rig.event().unwrap());
    assert!(!modes.is_empty());
    assert!(modes.iter().all(|m| m[2] == 120_000), "{modes:?}");
    let (mode, lowered) = fixed_rate_mode(*rig.mode.lock(), 144_000);
    assert_eq!((mode.refresh_mhz, lowered), (120_000, true));
    let (mode, lowered) = fixed_rate_mode(*rig.mode.lock(), 50_000);
    assert_eq!((mode.refresh_mhz, lowered), (50_000, false));
    let unknown = Mode {
        refresh_mhz: 0,
        ..MODE
    };
    assert_eq!(fixed_rate_mode(unknown, 50_000).0.refresh_mhz, 50_000);
}

/// The option ROM and Ambrosia's module send no rate, so their display's refreshes run at the
/// screen's: a set rate leaves its modes at the screen's rate alone
#[test]
fn a_firmware_driver_is_offered_the_screen_s_rate_whatever_rate_is_set() {
    let mut rig = rig_of_rates(false);
    *rig.fixed.lock() = Some(60_000);
    rig.send(get_displays());
    let modes = modes_of_display_0(&rig.event().unwrap());
    assert!(!modes.is_empty());
    assert!(modes.iter().all(|m| m[2] == 120_000), "{modes:?}");
}

/// A rig's refresh threads run no refresh by themselves, though a test sets its screen a rate they
/// would run at (as [`rig_of_rates`] does, 120 Hz): each paced its next refresh 1000 s out
/// ([`NEVER_MHZ`]) before the rig was handed over, so the refreshes a test runs
/// ([`Rig::refresh`]) are its display's only ones, and none runs beside them: two refreshes of
/// one display at once may tell the guest one change twice with `DISPLAY_CHANGED`
#[test]
fn a_rig_s_refresh_threads_run_no_refresh_at_a_rate_a_test_sets() {
    let rig = Rig::of_displays(2);
    let at_120 = Mode {
        refresh_mhz: 120_000,
        ..MODE
    };
    *rig.mode.lock() = at_120;
    *rig.more[0].0.lock() = at_120;
    rig.start();
    // Twelve periods at 120 Hz.
    std::thread::sleep(Duration::from_millis(100));
    for display in &rig.device.shared.displays {
        assert_eq!(display.state.lock().refreshes, 0);
    }
    assert_eq!(rig.refreshes.load(Ordering::SeqCst), 0);
}

/// A dropped device lets its region go once its threads see the end, though its refresh comes
/// once in 1000 s ([`NEVER_MHZ`]) and its refresh thread was asleep for it: the thread sleeps
/// that wait in parts ([`REFRESH_SLEEP_PART`]). Windows charges each region to the host's commit
/// limit whole while it lives, so a test that makes many devices would otherwise hold every
/// region it made. The device lives twice a part first, so the thread is asleep at its drop
#[test]
fn a_dropped_device_lets_its_region_go() {
    let rig = Rig::new();
    rig.start();
    let region = Arc::downgrade(&rig.device.shared.region);
    std::thread::sleep(2 * REFRESH_SLEEP_PART);
    drop(rig);
    assert!(
        eventually(|| region.upgrade().is_none()),
        "the region outlived its device"
    );
}

/// A reset stops the device, puts both rings back as new and the display with no cursor or
/// `VBLANK`, its scanout kept, and the guest starts again from its first command
#[test]
fn a_reset_puts_the_device_back_as_new() {
    let mut rig = Rig::new();
    rig.start();
    rig.send(scanout(16, 4, 64, RGFX_ALLOCATIONS_OFFSET));
    rig.complete();
    rig.send(vblank(1));
    rig.complete();
    rig.told();
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(rig.told(), [Told::Cursor(None), Told::Moved(0, 0, true)]);
    for header in [RGFX_CONTROL_SUBMIT_OFFSET, RGFX_CONTROL_COMPLETE_OFFSET] {
        assert_eq!(rig.region().atomic_u64(header).load(Ordering::SeqCst), 0);
        assert_eq!(
            rig.region()
                .atomic_u64(header + 0x40)
                .load(Ordering::SeqCst),
            0
        );
    }
    let idle = rig
        .region()
        .atomic_u32(RGFX_CONTROL_SUBMIT_OFFSET + 0x80)
        .load(Ordering::SeqCst);
    assert_eq!(idle, 1, "the guest rings for its first message");
    assert_eq!(
        rig.device.shared.displays[0].state.lock().scanout,
        Some(Scanout {
            width: 16,
            height: 4,
            stride: 64,
            offset: RGFX_ALLOCATIONS_OFFSET,
        })
    );
    rig.refresh();
    (rig.produced, rig.consumed, rig.seqno) = (0, 0, 0);
    rig.start();
    let s = rig.send(get_displays());
    assert_eq!(s, 1);
    let bytes = rig.event().unwrap();
    assert_eq!(
        RgfxMsgHeader::read_from_prefix(&bytes).unwrap().0.r#type,
        RGFX_EVT_DISPLAYS
    );
    assert!(rig.quiet_for(200), "no VBLANK after the reset");
}

/// `SET_DISPLAY_POWER` turns the panel off and on: the screen is told each change, once, and
/// the scanout, its refreshes and `VBLANK` go on while it is off; a display other than 0 is
/// refused with nothing told
#[test]
fn set_display_power_turns_the_panel_off_and_on() {
    let mut rig = Rig::new();
    rig.start();
    rig.send(scanout(16, 4, 64, RGFX_ALLOCATIONS_OFFSET));
    rig.complete();
    rig.send(vblank(1));
    rig.complete();
    rig.told();
    let s = rig.send(display_power(0, 0));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    assert_eq!(rig.told(), [Told::Power(false)]);
    assert!(rig.device.shared.displays[0].state.lock().asleep);
    let s = rig.send(display_power(0, 0));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    assert_eq!(
        rig.told(),
        [],
        "an off panel turned off again tells nothing"
    );
    rig.refresh();
    assert_eq!(
        rig.told(),
        [Told::Present],
        "the scanout refreshes while the panel is off"
    );
    let bytes = rig.event().expect("a VBLANK while the panel is off");
    assert_eq!(
        RgfxMsgHeader::read_from_prefix(&bytes).unwrap().0.r#type,
        RGFX_EVT_VBLANK
    );
    let s = rig.send(display_power(1, 1));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_NO_DISPLAY));
    assert_eq!(rig.told(), []);
    let s = rig.send(display_power(0, 1));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    assert_eq!(rig.told(), [Told::Power(true)]);
    assert!(!rig.device.shared.displays[0].state.lock().asleep);
}

/// A reset turns an off panel on, telling the screen after the cursor's removal; a reset of a
/// device whose panel is on tells it nothing of the panel
#[test]
fn a_reset_turns_an_off_panel_on() {
    let mut rig = Rig::new();
    rig.start();
    rig.send(display_power(0, 0));
    rig.complete();
    rig.told();
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(
        rig.told(),
        [
            Told::Cursor(None),
            Told::Moved(0, 0, true),
            Told::Power(true)
        ]
    );
    assert!(!rig.device.shared.displays[0].state.lock().asleep);
    (rig.produced, rig.consumed, rig.seqno) = (0, 0, 0);
    rig.start();
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(rig.told(), [Told::Cursor(None), Told::Moved(0, 0, true)]);
}

/// A reset keeps the display's scanout, as a display engine goes on scanning out across its
/// GPU driver's reset: the firmware's scanout outlives the kext's reset that takes the device,
/// its start, and its reset on the way out where it then fails, the screen told nothing, and a
/// refresh after each shows what the guest writes there (the OS's fallback to the firmware's
/// framebuffer). Only `SET_SCANOUT` changes it: another scanout, or none for width 0
#[test]
fn a_reset_keeps_the_scanout_and_what_the_guest_writes_there_shows() {
    let mut rig = Rig::new();
    let alloc = RGFX_ALLOCATIONS_OFFSET;
    // The firmware's scanout.
    rig.start();
    rig.send(scanout(16, 4, 64, alloc));
    rig.complete();
    rig.told();
    let restart = |rig: &mut Rig| {
        (rig.produced, rig.consumed, rig.seqno) = (0, 0, 0);
        rig.start();
    };
    // The kext's take, its start and its GET_DISPLAYS, and its reset on the way out.
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    restart(&mut rig);
    rig.send(get_displays());
    rig.event().expect("DISPLAYS");
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert!(
        !rig.told().iter().any(|t| matches!(t, Told::Scanout(_))),
        "a reset told the screen of the scanout"
    );
    rig.refresh();
    assert_eq!(rig.told(), [Told::Present]);
    assert_eq!(
        rig.device.shared.displays[0]
            .state
            .lock()
            .scanout
            .map(|s| (s.offset, s.span())),
        Some((alloc, 64 * 3 + 16 * 4))
    );

    // The guest's next driver sets another scanout, and then blanks the display.
    restart(&mut rig);
    rig.send(scanout(8, 2, 64, alloc + 0x1000));
    rig.complete();
    rig.told();
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    rig.told();
    rig.refresh();
    assert_eq!(rig.told(), [Told::Present]);
    assert_eq!(
        rig.device.shared.displays[0]
            .state
            .lock()
            .scanout
            .map(|s| (s.offset, s.span())),
        Some((alloc + 0x1000, 64 + 8 * 4))
    );
    restart(&mut rig);
    rig.send(scanout(0, 0, 0, 0));
    rig.complete();
    assert_eq!(rig.told(), [Told::Scanout(None)]);
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    rig.told();
    rig.refresh();
    assert_eq!(rig.told(), []);
}

/// The host's doorbell file wakes the control thread as a `DOORBELL` write does
#[test]
fn the_host_s_doorbell_file_wakes_the_device() {
    let mut rig = Rig::new();
    let bell = Wake::new().unwrap();
    assert!(rig.device.set_doorbell(bell.raw()));
    assert!(!rig.device.set_doorbell(bell.raw()), "one doorbell file");
    assert!(!rig.device.set_doorbell(wake::not_open()));
    rig.start();
    // The control thread sleeps on the empty ring, so the bell is what wakes it.
    wait_control_parked(&rig);
    rig.seqno += 1;
    let mut bytes = get_displays();
    bytes[8..16].copy_from_slice(&rig.seqno.to_le_bytes());
    set_size_of(&mut bytes);
    rig.publish(&bytes);
    bell.wake();
    assert!(rig.event().is_some());
}

/// A message size the protocol refuses breaks the ring: nothing more is taken until a reset
#[test]
fn a_broken_ring_is_left_until_a_reset() {
    let mut rig = Rig::new();
    rig.start();
    let mut bytes = get_displays();
    bytes.extend_from_slice(&[0; 4]);
    rig.seqno += 1;
    bytes[8..16].copy_from_slice(&rig.seqno.to_le_bytes());
    set_size_of(&mut bytes);
    rig.publish(&bytes);
    rig.device
        .mmio_write(RGFX_REG_DOORBELL.into(), RGFX_CONTROL_RING_ID);
    assert!(rig.quiet_for(200));
    rig.send(get_displays());
    assert!(rig.quiet_for(200), "still broken");
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    (rig.produced, rig.consumed, rig.seqno) = (0, 0, 0);
    rig.start();
    rig.send(get_displays());
    assert!(rig.event().is_some());
}

/// While the completion ring is full the device waits, taking no command, and answers the rest
/// in order once the guest takes events
#[test]
fn a_full_completion_ring_holds_the_commands_back() {
    let mut rig = Rig::new();
    rig.start();
    // 24-byte answers: the 32 KiB ring holds 1365 of them.
    let count = 1500u64;
    for _ in 0..count {
        rig.send(vblank(0));
    }
    std::thread::sleep(Duration::from_millis(100));
    let produced = rig
        .region()
        .atomic_u64(RGFX_CONTROL_COMPLETE_OFFSET)
        .load(Ordering::SeqCst);
    assert!(produced <= u64::from(RGFX_CONTROL_RING_DATA_SIZE));
    for seqno in 1..=count {
        assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    }
}

/// The control completion ring's full spell is told to the host once, at its first post that
/// found no room, a `VBLANK` it has no room for is dropped and told, and the post that waited is
/// told once it goes on; a ring with room tells nothing, and each later spell is told again. The
/// spell keeps when it began and how many `VBLANK`s it dropped for the log's line of its end, and
/// is over once a post found room
#[test]
fn a_full_control_ring_tells_its_spell_its_waited_posts_and_its_dropped_vblanks() {
    use RingDegradation::{ControlPostWaited, ControlRingFull, VblankDropped};
    let mut rig = Rig::new();
    rig.start();
    let s = rig.send(vblank(1));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    rig.refresh();
    assert!(rig.event().is_some(), "a VBLANK");
    assert_eq!(*rig.degraded.lock(), []);
    let full_since = |rig: &Rig| {
        let shared = &rig.device.shared;
        shared.control_full_since.load(Ordering::Relaxed)
    };
    assert_eq!(full_since(&rig), 0);

    // 24-byte answers: the 32 KiB ring holds 1365 of them.
    let count = 1400u64;
    for _ in 0..count {
        rig.send(vblank(1));
    }
    assert!(
        eventually(|| !rig.degraded.lock().is_empty()),
        "the ring never filled"
    );
    // The control thread waits for room for its answer: the spell is told, no waited post yet.
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(*rig.degraded.lock(), [ControlRingFull]);
    let since = full_since(&rig);
    assert!(since != 0 && since <= now_ns(), "the spell's beginning");
    rig.refresh();
    rig.refresh();
    let dropped = &rig.device.shared.control_full_dropped;
    assert_eq!(dropped.load(Ordering::Relaxed), 2);
    assert_eq!(full_since(&rig), since, "one spell");
    assert_eq!(
        *rig.degraded.lock(),
        [ControlRingFull, VblankDropped, VblankDropped]
    );

    // The guest takes every answer: the waiting posts go on, each spell told at its start.
    for seqno in 2..=count + 1 {
        assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    }
    rig.lanes_done();
    let told = rig.degraded.lock().clone();
    let spells = told.iter().filter(|&&k| k == ControlRingFull).count();
    let waited = told.iter().filter(|&&k| k == ControlPostWaited).count();
    assert_eq!(told.iter().filter(|&&k| k == VblankDropped).count(), 2);
    assert!(
        spells >= 1 && waited >= spells,
        "every spell after the refreshes began with a post that waited: {told:?}"
    );
    assert_eq!(told.len(), spells + waited + 2);

    // Room again: a VBLANK is posted, with the count of its refresh, and nothing is told.
    rig.refresh();
    let v = RgfxVblank::read_from_bytes(&rig.event().unwrap()).unwrap();
    assert_eq!((v.header.r#type, v.count), (RGFX_EVT_VBLANK, 4));
    assert_eq!(rig.degraded.lock().len(), told.len());
    assert_eq!(full_since(&rig), 0, "the spell is over");
}

/// A command answered as it is taken is timed from its take to its answer's post: none is late, and
/// with nothing in time, each one's type is told to the host, once, and no event's
#[test]
fn a_late_answer_is_told_to_the_host() {
    let mut rig = Rig::new();
    rig.start();
    let s = rig.send(vblank(1));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    assert_eq!(*rig.late.lock(), []);
    let times = &rig.device.shared.control_times;
    times.late_ns.store(0, Ordering::Relaxed);
    let s = rig.send(vblank(0));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    assert!(eventually(|| !rig.late.lock().is_empty()), "none told");
    assert_eq!(*rig.late.lock(), [RGFX_CMD_SET_VBLANK]);
}

/// The log's line of a full spell says how the control completion ring stands: the guest's `armed`,
/// both counts, and how long ago the guest last took from it and its interrupt was last raised
#[test]
fn a_full_control_ring_says_how_it_stands() {
    let mut rig = Rig::new();
    rig.start();
    let stands = |rig: &Rig| {
        let shared = &rig.device.shared;
        let completion = shared.completion.lock();
        (shared.control_seen).stands(&shared.region, completion.produced())
    };
    assert_eq!(
        stands(&rig).to_string(),
        "armed 0, producer 0, consumer 0, no take yet, no interrupt yet"
    );

    // An answer that raises, taken; then nothing is taken nor armed, and the ring fills.
    rig.arm();
    let s = rig.send(vblank(1));
    assert_eq!(rig.complete(), (s, RGFX_STATUS_OK));
    for _ in 0..1400u64 {
        rig.send(vblank(1));
    }
    assert!(
        eventually(|| !rig.degraded.lock().is_empty()),
        "the ring never filled"
    );
    let full = stands(&rig);
    assert_eq!((full.armed, full.consumer), (0, rig.consumed));
    // Less room left than an answer's 24 bytes.
    let used = full.producer - full.consumer;
    assert!(used + 24 > RGFX_CONTROL_RING_DATA_SIZE as u64, "{used}");
    // The next post saw the take, after the first one raised.
    let (taken, raised) = (full.taken_ago.unwrap(), full.raised_ago.unwrap());
    assert!(raised >= taken, "raised {raised}, taken {taken}");

    let said = ControlRingStands {
        armed: 0,
        producer: 65_536,
        consumer: 32_792,
        taken_ago: Some(5_012_300_000),
        raised_ago: Some(5_012_900_000),
    };
    assert_eq!(
        said.to_string(),
        "armed 0, producer 65536, consumer 32792, last take 5012.3 ms ago, last interrupt \
         5012.9 ms ago"
    );
}

/// A post waiting for room on ring 0's full completion ring, driven as the guest's kext drives
/// ring 0, looks again at its poll and stops waiting at a reset: the kext's work loop takes the
/// answers and rings nothing, and its posts ring the doorbell only where `consumer_idle` reads 1,
/// which it never does while the control thread, the waiting poster, is awake. The control thread,
/// holding back the commands behind an answer the full ring has no room for, answers each once the
/// guest has taken an event and the poll comes; with the poll long, waiting at a reset, it answers
/// the guest's first command after it
#[test]
fn a_post_waiting_for_room_looks_again_at_its_poll_and_stops_at_a_reset() {
    let mut rig = Rig::new();
    rig.start();
    // 24-byte answers: the 32 KiB ring holds 1365 of them.
    let count = 1400u64;
    // Full: less room left than one answer's 24 bytes.
    let full = |rig: &Rig| {
        let posted = rig
            .region()
            .atomic_u64(RGFX_CONTROL_COMPLETE_OFFSET)
            .load(Ordering::SeqCst);
        posted - rig.consumed + 24 > RGFX_CONTROL_RING_DATA_SIZE as u64
    };
    for _ in 0..count {
        rig.send(vblank(0));
    }
    // The host has answered what the ring holds and waits for room for the next answer.
    assert!(eventually(|| full(&rig)), "the ring never filled");
    for seqno in 1..=count {
        assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    }

    // Full again, the poll long, then a reset: the waiting answer is dropped, and the next command
    // is answered.
    rig.device
        .shared
        .room_poll_ns
        .store(60_000_000_000, Ordering::Relaxed);
    for _ in 0..count {
        rig.send(vblank(0));
    }
    assert!(eventually(|| full(&rig)), "the ring never filled again");
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    let full_since = &rig.device.shared.control_full_since;
    assert_eq!(full_since.load(Ordering::Relaxed), 0, "the reset ends it");
    (rig.produced, rig.consumed, rig.seqno) = (0, 0, 0);
    rig.start();
    let seqno = rig.send(vblank(0));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
}

/// Each queue a [`QueueTestHost`] was told is made, with what its ring had published then.
type Made = Arc<Mutex<Vec<(u64, Option<u64>)>>>;

/// A host that records the vectors it raises and the types of the Metal messages it is handed,
/// and posts what a decoder would: a command buffer's completion through the queue's poster, and a
/// render pipeline's reflection through ring 0's. A buffer create waits while `gate` is shut: a
/// stand-in for the Metal decoder, so the device's rings can be exercised on their own.
struct QueueTestHost {
    vectors: Arc<Mutex<Vec<u32>>>,
    handed: Arc<Mutex<Vec<u32>>>,
    buffers: Arc<Mutex<Vec<Vec<u8>>>>,
    closed: Arc<Mutex<Vec<u32>>>,
    made: Made,
    gate: Arc<AtomicBool>,
}

/// What a [`QueueTestHost`] records (the command buffers' whole messages among it), and its gate,
/// open.
#[derive(Default)]
struct QueueTestSeen {
    vectors: Arc<Mutex<Vec<u32>>>,
    handed: Arc<Mutex<Vec<u32>>>,
    buffers: Arc<Mutex<Vec<Vec<u8>>>>,
    closed: Arc<Mutex<Vec<u32>>>,
    made: Made,
    gate: Arc<AtomicBool>,
}

impl QueueTestSeen {
    fn new() -> QueueTestSeen {
        let seen = QueueTestSeen::default();
        seen.gate.store(true, Ordering::SeqCst);
        seen
    }

    fn host(&self) -> Box<dyn Host> {
        Box::new(QueueTestHost {
            vectors: Arc::clone(&self.vectors),
            handed: Arc::clone(&self.handed),
            buffers: Arc::clone(&self.buffers),
            closed: Arc::clone(&self.closed),
            made: Arc::clone(&self.made),
            gate: Arc::clone(&self.gate),
        })
    }

    /// Waits, [`PATIENCE`] polls at most, for `done` to hold.
    fn wait(&self, what: &str, done: impl Fn(&QueueTestSeen) -> bool) {
        assert!(eventually(|| done(self)), "{what}");
    }
}

impl Host for QueueTestHost {
    fn features(&self) -> u64 {
        RGFX_FEATURE_SCHEDULED_ASK
    }
    fn features_ext(&self) -> u32 {
        RGFX_FEATURE_EXT_COMMAND_BUFFER_PIECES
    }
    fn raise_interrupt(&self, vector: u32) {
        self.vectors.lock().push(vector);
    }
    fn scheduled_ask(&self, _completion: &crate::device::CompletionPoster, message: &[u8]) {
        let (ask, _) = RgfxScheduledAsk::read_from_prefix(message).unwrap();
        self.handed.lock().push(ask.header.r#type);
        self.buffers.lock().push(message.to_vec());
    }
    fn command_buffer_piece(
        &self,
        _completion: &crate::device::CompletionPoster,
        piece: &RgfxCommandBufferPiece,
        ops: Vec<u8>,
    ) {
        self.handed.lock().push(piece.header.r#type);
        self.buffers.lock().push(ops);
    }
    fn context_closed(&self, context: u32, answer: crate::device::CompleteAnswer) {
        self.closed.lock().push(context);
        answer.answer(RGFX_STATUS_OK);
    }
    fn queue_made(&self, completion: &crate::device::CompletionPoster) {
        let queue = completion.queue_obj_id().expect("a queue's poster");
        self.made.lock().push((queue, completion.published_seqno()));
    }
    fn surface_download(&self, _block_offset: u64, answer: crate::device::CompleteAnswer) {
        self.handed.lock().push(RGFX_CMD_SURFACE_DOWNLOAD);
        while !self.gate.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        answer.answer(RGFX_STATUS_OK);
    }
    fn surface_pages(
        &self,
        _pages: &RgfxSurfacePages,
        _runs: Vec<RgfxPageRun>,
        _flags: u32,
        _layout: Option<RgfxSurfacePagesLayout>,
        answer: crate::device::CompleteAnswer,
    ) {
        self.handed.lock().push(RGFX_CMD_SURFACE_PAGES);
        while !self.gate.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        answer.answer(RGFX_STATUS_OK);
    }
    fn metal_message(&self, completion: &crate::device::CompletionPoster, message: &[u8]) {
        let (header, _) = RgfxMsgHeader::read_from_prefix(message).unwrap();
        self.handed.lock().push(header.r#type);
        match header.r#type {
            r#type if HELD.contains(&r#type) => {
                while !self.gate.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            RGFX_CMD_RENDER_PIPELINE_CREATE => {
                let mut reflection = RgfxPipelineReflection::new_zeroed();
                reflection.header = RgfxMsgHeader::of(
                    RGFX_EVT_PIPELINE_REFLECTION,
                    size_of::<RgfxPipelineReflection>(),
                    header.seqno,
                );
                completion.post(reflection.as_bytes());
            }
            RGFX_CMD_COMMAND_BUFFER => {
                self.buffers.lock().push(message.to_vec());
                let (cb, _) = crate::ops::RgfxCommandBuffer::read_from_prefix(message).unwrap();
                let done = RgfxCbComplete {
                    header: RgfxMsgHeader::of(
                        RGFX_EVT_CB_COMPLETE,
                        size_of::<RgfxCbComplete>(),
                        header.seqno,
                    ),
                    cb_obj_id: cb.cb_obj_id,
                    gpu_start_ns: 0,
                    gpu_end_ns: 0,
                    status: RGFX_CB_OK,
                    error_code: 0,
                };
                completion.post(done.as_bytes());
            }
            _ => {}
        }
    }
}

/// Where the tests' queue rings are, and their size.
const QUEUE_SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
const QUEUE_COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
const QUEUE_RING_DATA: u32 = 0x1_0000;

/// A `QUEUE_CREATE` of queue `obj_id` over the tests' rings, raising MSI-X vector 3.
fn queue_create(obj_id: u64) -> Vec<u8> {
    RgfxQueueCreate {
        header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, 0, 0),
        obj_id,
        submit_offset: QUEUE_SUBMIT,
        complete_offset: QUEUE_COMPLETE,
        submit_data_size: QUEUE_RING_DATA,
        complete_data_size: QUEUE_RING_DATA,
        priority: 2,
        vector: 3,
    }
    .as_bytes()
    .to_vec()
}

/// Sends the `QUEUE_CREATE` of queue `obj_id` over the tests' rings as the guest's kext does: each
/// ring's block granted to the queue's process first. The create's seqno.
fn send_queue_create(rig: &mut Rig, obj_id: u64) -> u64 {
    let context = (obj_id >> RGFX_CONTEXT_OBJ_ID_SHIFT) as u32;
    let span = u64::from(RGFX_RING_HEADER_SIZE + QUEUE_RING_DATA);
    for ring in [QUEUE_SUBMIT, QUEUE_COMPLETE] {
        rig.send(block_message(RGFX_CMD_BLOCK_GRANT, context, ring, span));
    }
    rig.send(queue_create(obj_id))
}

/// A ring-0 message of `type` whose payload is `obj_id`: an `OBJECT_DESTROY`, or a create the
/// test host does not read.
fn object_message(r#type: u32, obj_id: u64) -> Vec<u8> {
    RgfxObjectDestroy {
        header: RgfxMsgHeader::of(r#type, 0, 0),
        obj_id,
    }
    .as_bytes()
    .to_vec()
}

/// A `CONTEXT_CLOSE` of `context`.
fn context_close(context: u32) -> Vec<u8> {
    RgfxContextClose {
        header: RgfxMsgHeader::of(RGFX_CMD_CONTEXT_CLOSE, 0, 0),
        context,
        reserved_14: 0,
    }
    .as_bytes()
    .to_vec()
}

/// Publishes an empty `COMMAND_BUFFER` `cb_obj_id` of queue `queue` at the start of the tests'
/// queue submission ring, with seqno `seqno`, ringing its doorbell where `doorbell`.
fn publish_command_buffer(rig: &Rig, queue: u64, cb_obj_id: u64, seqno: u64, doorbell: bool) {
    use crate::ops::{RGFX_COMMAND_BUFFER_OPS_OFFSET, RgfxCommandBuffer};
    let cb = RgfxCommandBuffer {
        header: RgfxMsgHeader::of(
            RGFX_CMD_COMMAND_BUFFER,
            RGFX_COMMAND_BUFFER_OPS_OFFSET as usize,
            seqno,
        ),
        queue_obj_id: queue,
        cb_obj_id,
        op_bytes: 0,
    };
    let bytes = cb.as_bytes();
    rig.region().write(QUEUE_SUBMIT + 256, bytes);
    rig.region()
        .atomic_u64(QUEUE_SUBMIT)
        .store(bytes.len() as u64, Ordering::SeqCst);
    if doorbell {
        rig.device
            .mmio_write(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
    }
}

/// The first message of the tests' queue completion ring, waiting for it [`PATIENCE`] polls at
/// most.
fn first_queue_completion(rig: &Rig) -> Option<RgfxCbComplete> {
    for _ in 0..PATIENCE {
        if rig
            .region()
            .atomic_u64(QUEUE_COMPLETE)
            .load(Ordering::SeqCst)
            != 0
        {
            let header = rig.region().read(QUEUE_COMPLETE + 256, 8).unwrap();
            let size = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
            let msg = rig.region().read(QUEUE_COMPLETE + 256, size).unwrap();
            rig.region()
                .atomic_u64(QUEUE_COMPLETE + 0x40)
                .store(size as u64, Ordering::SeqCst);
            return Some(RgfxCbComplete::read_from_bytes(&msg).unwrap());
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    None
}

/// A `COMMAND_BUFFER_IN_REGION` naming `byte_length` bytes at `region_offset`.
fn command_buffer_in_region(region_offset: u64, byte_length: u64) -> Vec<u8> {
    RgfxCommandBufferInRegion {
        header: RgfxMsgHeader::of(
            RGFX_CMD_COMMAND_BUFFER_IN_REGION,
            size_of::<RgfxCommandBufferInRegion>(),
            0,
        ),
        region_offset,
        byte_length,
    }
    .as_bytes()
    .to_vec()
}

/// Publishes `message` at the tests' queue submission ring's count `at` with seqno `seqno`, and
/// rings its doorbell; returns the count past it.
fn publish_queue_message(rig: &Rig, at: u64, seqno: u64, mut message: Vec<u8>) -> u64 {
    message[8..16].copy_from_slice(&seqno.to_le_bytes());
    rig.region().write(QUEUE_SUBMIT + 256 + at, &message);
    let end = at + message.len() as u64;
    rig.region()
        .atomic_u64(QUEUE_SUBMIT)
        .store(end, Ordering::SeqCst);
    rig.device
        .mmio_write(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
    end
}

/// Waits, [`PATIENCE`] polls at most, for the tests' queue submission ring to go idle: its
/// thread sleeps, so the guest rings for its next message.
fn wait_queue_idle(rig: &Rig) {
    for _ in 0..PATIENCE {
        if rig
            .region()
            .atomic_u32(QUEUE_SUBMIT + 0x80)
            .load(Ordering::SeqCst)
            == 1
        {
            return;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("the queue's submission ring never went idle");
}

/// A command buffer the guest publishes on a queue's submission ring before the queue is created,
/// with no doorbell since the ring's `consumer_idle` was still the 0 the guest zeroed it to, is
/// still taken and completed: the create keeps the guest's producer count.
#[test]
fn a_command_buffer_published_before_its_queue_create_completes() {
    let seen = QueueTestSeen::new();
    let mut rig = Rig::with_host(seen.host());
    rig.start();
    const QUEUE: u64 = (3 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;

    // The guest's first command buffer, published on the queue's zeroed submission ring with no
    // doorbell; then the queue's create.
    publish_command_buffer(&rig, QUEUE, 100, 1, false);
    let seqno = send_queue_create(&mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));

    // The command buffer completes on the queue's completion ring.
    let done = first_queue_completion(&rig)
        .expect("the command buffer published before its queue's create completed");
    assert_eq!(done.header.r#type, RGFX_EVT_CB_COMPLETE);
    assert_eq!(done.cb_obj_id, 100);
    // The queue's create, then the buffer.
    assert_eq!(
        *seen.handed.lock(),
        vec![RGFX_CMD_QUEUE_CREATE, RGFX_CMD_COMMAND_BUFFER]
    );
}

/// A `SCHEDULED_ASK` on a queue's ring is handed to the host, after the command buffer it names
#[test]
fn a_scheduled_ask_reaches_the_host() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let ask = RgfxScheduledAsk {
        header: RgfxMsgHeader::of(RGFX_CMD_SCHEDULED_ASK, size_of::<RgfxScheduledAsk>(), 0),
        cb_obj_id: 100,
        cb_seqno: 1,
    };
    let seen = QueueTestSeen::new();
    let mut rig = Rig::with_host(seen.host());
    rig.start();
    let seqno = send_queue_create(&mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    wait_queue_idle(&rig);
    let mut at = publish_queue_message(&rig, 0, 1, command_buffer(QUEUE, 100, 1));
    at = publish_queue_message(&rig, at, 2, ask.as_bytes().to_vec());
    publish_queue_message(&rig, at, 3, command_buffer(QUEUE, 101, 3));
    let events = queue_events(&rig, 2);
    assert_eq!(
        events.iter().map(|e| (e.1, e.2)).collect::<Vec<_>>(),
        [(1, 100), (3, 101)]
    );
    wait_queue_idle(&rig);
    assert_eq!(
        *seen.handed.lock(),
        [
            RGFX_CMD_QUEUE_CREATE,
            RGFX_CMD_COMMAND_BUFFER,
            RGFX_CMD_SCHEDULED_ASK,
            RGFX_CMD_COMMAND_BUFFER
        ]
    );
    let asked = seen.buffers.lock()[1].clone();
    let (asked, _) = RgfxScheduledAsk::read_from_prefix(&asked).unwrap();
    assert_eq!(
        (asked.header.seqno, asked.cb_obj_id, asked.cb_seqno),
        (2, 100, 1)
    );
}

/// The host is told of a queue the device makes before its create is answered, so a buffer of
/// another queue that names the queue's buffers from the answer on finds it known, however late
/// the queue's thread hands the host the queue's create: with its ring's poster, which reads what
/// the ring has published, a command buffer published before the create among it. A create the
/// device refuses tells the host of nothing
#[test]
fn the_host_is_told_of_a_queue_before_its_create_is_answered() {
    let seen = QueueTestSeen::new();
    let mut rig = Rig::with_host(seen.host());
    rig.start();
    const QUEUE: u64 = (6 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;

    // Refused: no block holds the rings.
    let seqno = rig.send(queue_create(QUEUE));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_INVALID_ARGUMENT));
    assert!(
        seen.made.lock().is_empty(),
        "a refused create told the host"
    );

    // The guest's first buffer, published with no doorbell before the create.
    publish_command_buffer(&rig, QUEUE, 100, 1, false);
    let seqno = send_queue_create(&mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    assert_eq!(
        *seen.made.lock(),
        [(QUEUE, Some(1))],
        "the host was not told of the queue, and its ring's buffer, by the answer"
    );
    let done = first_queue_completion(&rig).expect("the buffer's CB_COMPLETE");
    assert_eq!(done.cb_obj_id, 100);
    assert_eq!(seen.made.lock().len(), 1, "told twice");
}

/// A `QUEUE_CREATE` is refused, making no rings, where either ring lies whole in no block its
/// process holds: in no block, in another process's, or across two of its own; with each ring in
/// one of its own blocks, it is made
#[test]
fn a_queue_s_rings_lie_in_its_process_s_blocks() {
    let seen = QueueTestSeen::new();
    let mut rig = Rig::with_host(seen.host());
    rig.start();
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let span = u64::from(RGFX_RING_HEADER_SIZE + QUEUE_RING_DATA);
    let refused = |rig: &mut Rig, what: &str| {
        let seqno = rig.send(queue_create(QUEUE));
        assert_eq!(
            rig.complete(),
            (seqno, RGFX_STATUS_INVALID_ARGUMENT),
            "{what}"
        );
        assert_eq!(rig.device.queue_count(), 0, "{what}");
    };
    refused(&mut rig, "no block");
    // Another process's blocks.
    for ring in [QUEUE_SUBMIT, QUEUE_COMPLETE] {
        rig.send(block_message(RGFX_CMD_BLOCK_GRANT, 3, ring, span));
    }
    refused(&mut rig, "another process's blocks");
    // The grants to the other process are carried out on its lane: the kext grants a block
    // another process holds only once that process's release of it is answered, so they come
    // before the grant below.
    rig.lanes_done();
    // Its own submission ring, and another's completion ring.
    rig.send(block_message(RGFX_CMD_BLOCK_GRANT, 5, QUEUE_SUBMIT, span));
    refused(&mut rig, "the completion ring in another's block");
    // Its completion ring across two blocks of its own.
    rig.send(block_message(
        RGFX_CMD_BLOCK_GRANT,
        5,
        QUEUE_COMPLETE,
        span / 2,
    ));
    rig.send(block_message(
        RGFX_CMD_BLOCK_GRANT,
        5,
        QUEUE_COMPLETE + span / 2,
        span / 2,
    ));
    refused(&mut rig, "a ring across two blocks");
    // Each in one of its own.
    rig.send(block_message(RGFX_CMD_BLOCK_GRANT, 5, QUEUE_COMPLETE, span));
    let seqno = rig.send(queue_create(QUEUE));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    assert_eq!(rig.device.queue_count(), 1);
    // The queue's service thread hands the host its create, which may come after the answer.
    seen.wait("the queue's create was never handed to the host", |seen| {
        !seen.handed.lock().is_empty()
    });
    assert_eq!(*seen.handed.lock().first().unwrap(), RGFX_CMD_QUEUE_CREATE);
}

/// A queue's service thread hands the host nothing, its `QUEUE_CREATE` included, before the host's
/// [`Host::queue_made`] for the queue has returned, however long that takes.
#[test]
fn a_queue_s_service_hands_over_nothing_before_the_host_is_told_of_the_queue() {
    use std::sync::mpsc::{Receiver, Sender, channel};
    struct AnnouncementHost {
        entered: Sender<()>,
        release: Mutex<Option<Receiver<()>>>,
        created: Sender<()>,
        order: Arc<Mutex<Vec<&'static str>>>,
    }
    impl Host for AnnouncementHost {
        fn raise_interrupt(&self, _: u32) {}
        fn queue_made(&self, _: &CompletionPoster) {
            let release = { self.release.lock().take() }.expect("one queue announcement");
            let _ = self.entered.send(());
            let _ = release.recv_timeout(Duration::from_secs(3));
            self.order.lock().push("announcement returned");
        }
        fn metal_message(&self, _: &CompletionPoster, message: &[u8]) {
            let (header, _) = RgfxMsgHeader::read_from_prefix(message).unwrap();
            if header.r#type == RGFX_CMD_QUEUE_CREATE {
                self.order.lock().push("service create");
                let _ = self.created.send(());
            }
        }
    }
    let (entered_tx, entered) = channel();
    let (release, release_rx) = channel();
    let (created_tx, created) = channel();
    let order = Arc::new(Mutex::new(Vec::new()));
    let mut rig = Rig::with_host(Box::new(AnnouncementHost {
        entered: entered_tx,
        release: Mutex::new(Some(release_rx)),
        created: created_tx,
        order: Arc::clone(&order),
    }));
    rig.start();
    const QUEUE: u64 = (7 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let seq = send_queue_create(&mut rig, QUEUE);
    let announced = entered.recv_timeout(Duration::from_secs(2)).is_ok();
    // `queue_made` has not returned: a service thread that doesn't wait for it hands the create over
    // now.
    let overtook = created.recv_timeout(Duration::from_millis(50)).is_ok();
    let _ = release.send(()); // before any assertion, which would leave the host's thread waiting
    assert!(announced, "the host was never told of the queue");
    assert_eq!(rig.complete(), (seq, RGFX_STATUS_OK));
    assert!(
        !overtook,
        "the create was handed over before the host was told of the queue"
    );
    assert!(created.recv_timeout(Duration::from_secs(2)).is_ok());
    assert_eq!(*order.lock(), ["announcement returned", "service create"]);
}

/// A `QUEUE_CREATE` on ring 0 with valid ring parameters makes a command queue's own submission and
/// completion rings and a service thread before it is answered, and the host is handed the
/// queue's `QUEUE_CREATE` first; a `COMMAND_BUFFER` published on the queue's submission ring
/// reaches [`Host::metal_message`], whose completion lands on the queue's own completion ring and
/// raises that queue's MSI-X vector; a `QUEUE_CREATE` with no ring parameters is refused; a
/// pipeline create's reflection comes back on ring 0's completion ring; and an `OBJECT_DESTROY` of
/// the queue and a `CONTEXT_CLOSE` end its service, the close answered once the host has dropped
/// the context's objects.
#[test]
fn a_command_queue_gets_its_own_ring_loop() {
    let seen = QueueTestSeen::new();
    let mut rig = Rig::with_host(seen.host());
    rig.start();
    const QUEUE: u64 = (7 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;

    // A QUEUE_CREATE with no ring parameters is refused.
    let seqno = rig.send(
        object_message(RGFX_CMD_QUEUE_CREATE, QUEUE)
            .into_iter()
            .chain([0; 32])
            .collect(),
    );
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_INVALID_ARGUMENT));
    assert_eq!(rig.device.queue_count(), 0);

    // A QUEUE_CREATE with valid rings in the guest's allocations and MSI-X vector 3: the queue is
    // there when it is answered.
    let seqno = send_queue_create(&mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    assert_eq!(rig.device.queue_count(), 1);
    wait_queue_idle(&rig);

    // Arm the queue's completion ring and publish a COMMAND_BUFFER on its submission ring.
    rig.region()
        .atomic_u32(QUEUE_COMPLETE + 0xc0)
        .store(1, Ordering::SeqCst);
    publish_command_buffer(&rig, QUEUE, 100, 55, true);

    // The guest that armed waits for the interrupt, then takes the record
    // (`Rig::interrupts_reach`).
    seen.wait("no vector was raised", |seen| {
        !seen.vectors.lock().is_empty()
    });
    // The completion lands on the queue's completion ring, with the submission seqno.
    let done = first_queue_completion(&rig).expect("a CB_COMPLETE on the queue ring");
    assert_eq!(done.header.r#type, RGFX_EVT_CB_COMPLETE);
    assert_eq!(done.header.seqno, 55);
    assert_eq!(done.cb_obj_id, 100);
    // The queue's create, then the buffer.
    assert_eq!(
        *seen.handed.lock(),
        vec![RGFX_CMD_QUEUE_CREATE, RGFX_CMD_COMMAND_BUFFER]
    );
    // The queue's own vector was raised, not the control vector.
    assert_eq!(*seen.vectors.lock(), vec![3]);

    // A pipeline create's reflection comes back on ring 0's completion ring, with its seqno.
    let seqno = rig.send(object_message(RGFX_CMD_RENDER_PIPELINE_CREATE, QUEUE + 1));
    let reflection = rig.event().expect("a reflection on ring 0");
    let (header, _) = RgfxMsgHeader::read_from_prefix(&reflection).unwrap();
    assert_eq!(header.r#type, RGFX_EVT_PIPELINE_REFLECTION);
    assert_eq!(header.seqno, seqno);

    // An OBJECT_DESTROY of the queue ends its service, and the host drops its handle.
    rig.send(object_message(RGFX_CMD_OBJECT_DESTROY, QUEUE));
    seen.wait("the queue's destroy never reached the host", |seen| {
        seen.handed.lock().last() == Some(&RGFX_CMD_OBJECT_DESTROY)
    });
    assert_eq!(rig.device.queue_count(), 0);

    // CONTEXT_CLOSE ends the context's queues and has the host drop its objects, then is answered.
    let seqno = send_queue_create(&mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    assert_eq!(rig.device.queue_count(), 1);
    let seqno = rig.send(context_close(7));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    assert_eq!(rig.device.queue_count(), 0);
    assert_eq!(*seen.closed.lock(), vec![7]);
}

/// A host that records, in order, the messages it is handed, each with the id at its offset 16
/// (an object's, or a command buffer's queue), and the contexts it closes, and holds a
/// `COMMAND_BUFFER` while its gate is shut.
#[derive(Default)]
struct CloseOrderHost {
    log: Arc<Mutex<Vec<(u32, u64)>>>,
    gate: Arc<AtomicBool>,
    in_buffer: Arc<AtomicBool>,
}

impl Host for CloseOrderHost {
    fn raise_interrupt(&self, _vector: u32) {}
    fn context_closed(&self, context: u32, answer: CompleteAnswer) {
        self.log
            .lock()
            .push((RGFX_CMD_CONTEXT_CLOSE, u64::from(context)));
        answer.answer(RGFX_STATUS_OK);
    }
    fn metal_message(&self, _completion: &CompletionPoster, message: &[u8]) {
        let (header, _) = RgfxMsgHeader::read_from_prefix(message).unwrap();
        let id = RgfxObjectDestroy::read_from_prefix(message).map_or(0, |(m, _)| m.obj_id);
        self.log.lock().push((header.r#type, id));
        if header.r#type == RGFX_CMD_COMMAND_BUFFER {
            self.in_buffer.store(true, Ordering::SeqCst);
            while !self.gate.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

/// A queue's service thread hands the host the queue's `OBJECT_DESTROY` before its context's
/// `CONTEXT_CLOSE` reaches the host, or not at all: a thread held in a command buffer while the
/// guest destroys the queue and its process closes hands none after the close, which the host
/// carries out dropping the queue with the context's objects. So no late destroy reaches a later
/// process's queue of the same id once the kext gives the context's number out again
#[test]
fn a_closed_context_s_queue_hands_no_destroy_after_the_close() {
    let host = CloseOrderHost::default();
    let (log, gate, in_buffer) = (
        Arc::clone(&host.log),
        Arc::clone(&host.gate),
        Arc::clone(&host.in_buffer),
    );
    let mut rig = Rig::with_host(Box::new(host));
    rig.start();
    let seqno = send_queue_create(&mut rig, CLOSED_QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    hands_no_destroy_after_the_close(&mut rig, &log, &gate, &in_buffer);
}

/// A queue a load made again ends as one the guest created here does: destroyed while its thread
/// is held in a command buffer, and its process closed, it hands no destroy after the close
#[test]
fn a_closed_context_s_loaded_queue_hands_no_destroy_after_the_close() {
    let mut saver = Rig::new();
    saver.start();
    let seqno = send_queue_create(&mut saver, CLOSED_QUEUE);
    assert_eq!(saver.complete(), (seqno, RGFX_STATUS_OK));
    wait_queue_idle(&saver);
    saver.device.quiesce().unwrap();
    let snap = saver.device.export_snapshot();

    let host = CloseOrderHost::default();
    let (log, gate, in_buffer) = (
        Arc::clone(&host.log),
        Arc::clone(&host.gate),
        Arc::clone(&host.in_buffer),
    );
    let mut rig = Rig::with_host(Box::new(host));
    load_guest(&saver, &mut rig);
    assert_eq!(rig.device.import_snapshot(&snap), Ok(()));
    rig.device.unquiesce();
    assert_eq!(rig.device.queues_serving(), 1, "the loaded queue's thread");
    hands_no_destroy_after_the_close(&mut rig, &log, &gate, &in_buffer);
}

/// `to`'s guest is `from`'s, as the host's load of the VM leaves it before the device's: the
/// control rings' bytes, and where the guest stands in them.
fn load_guest(from: &Rig, to: &mut Rig) {
    for ring in [RGFX_CONTROL_SUBMIT_OFFSET, RGFX_CONTROL_COMPLETE_OFFSET] {
        let span = (RGFX_RING_HEADER_SIZE + RGFX_CONTROL_RING_DATA_SIZE) as usize;
        let bytes = from.region().read(ring, span).unwrap();
        assert!(to.region().write(ring, &bytes));
    }
    (to.produced, to.consumed, to.seqno) = (from.produced, from.consumed, from.seqno);
}

/// The queue the tests of a closed context's queue make, in context 7.
const CLOSED_QUEUE: u64 = (7 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;

/// The guest of `rig`, whose host is a [`CloseOrderHost`] of `log`, `gate` and `in_buffer`,
/// destroys [`CLOSED_QUEUE`] and closes its context while the queue's thread is in a command
/// buffer: no destroy follows the close, and the thread ends.
fn hands_no_destroy_after_the_close(
    rig: &mut Rig,
    log: &Mutex<Vec<(u32, u64)>>,
    gate: &AtomicBool,
    in_buffer: &AtomicBool,
) {
    const QUEUE: u64 = CLOSED_QUEUE;
    wait_queue_idle(rig);
    // Its thread in a command buffer the host holds.
    publish_command_buffer(rig, QUEUE, 100, 55, true);
    assert!(
        eventually(|| in_buffer.load(Ordering::SeqCst)),
        "the buffer never reached the host"
    );
    // The guest destroys the queue, and its process closes: the close is carried out, and
    // answered, while the queue's thread is still in the buffer.
    rig.send(object_message(RGFX_CMD_OBJECT_DESTROY, QUEUE));
    let seqno = rig.send(context_close(7));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    assert_eq!(
        rig.device.queues_serving(),
        1,
        "the queue's thread is still in the buffer"
    );
    // The thread goes on, and ends.
    gate.store(true, Ordering::SeqCst);
    assert!(
        eventually(|| rig.device.queues_serving() == 0),
        "the queue's thread never ended"
    );
    let log = log.lock().clone();
    let closed = (log.iter())
        .position(|&e| e == (RGFX_CMD_CONTEXT_CLOSE, 7))
        .expect("the context closed");
    assert!(
        !log[closed..].contains(&(RGFX_CMD_OBJECT_DESTROY, QUEUE)),
        "a destroy handed after the close: {log:?}"
    );
}

/// A `COMMAND_BUFFER_PIECE` hands the host the ops in the block it names, in its place among the
/// queue's command buffers, and one that abandons its buffer none, reading no block. One that
/// names no whole ops, or no block its process holds, is refused, and so is every piece of a guest
/// that did not take `COMMAND_BUFFER_PIECES`; the ring goes on each time, and nothing is posted.
#[test]
fn a_command_buffer_s_pieces_are_taken_from_their_blocks() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    const BLOCK: u64 = QUEUE_COMPLETE + 0x10_0000;
    const OTHER: u64 = BLOCK + 0x10_0000;
    let piece = |region_offset, op_bytes, flags| {
        let size = size_of::<RgfxCommandBufferPiece>();
        RgfxCommandBufferPiece {
            header: RgfxMsgHeader::of(RGFX_CMD_COMMAND_BUFFER_PIECE, size, 0),
            cb_obj_id: 100,
            region_offset,
            before: 0,
            op_bytes,
            flags,
        }
        .as_bytes()
        .to_vec()
    };
    for took in [true, false] {
        let seen = QueueTestSeen::new();
        let mut rig = Rig::with_host(seen.host());
        if took {
            (rig.device).mmio_write(
                RGFX_REG_DRIVER_FEATURES_EXT.into(),
                RGFX_FEATURE_EXT_COMMAND_BUFFER_PIECES,
            );
        }
        rig.start();
        let seqno = send_queue_create(&mut rig, QUEUE);
        assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
        rig.send(block_message(RGFX_CMD_BLOCK_GRANT, 5, BLOCK, 0x1_0000));
        rig.send(block_message(RGFX_CMD_BLOCK_GRANT, 6, OTHER, 0x1_0000));
        let ops: Vec<u8> = (0..32).collect();
        rig.region().write(BLOCK + 64, &ops);
        rig.region().write(OTHER, &ops);
        let mut at = publish_queue_message(&rig, 0, 1, piece(BLOCK + 64, 32, 0));
        for (n, refused) in [(BLOCK + 60, 32), (BLOCK, 0), (BLOCK, 12), (OTHER, 32)]
            .into_iter()
            .enumerate()
        {
            at = publish_queue_message(&rig, at, 2 + n as u64, piece(refused.0, refused.1, 0));
        }
        at = publish_queue_message(&rig, at, 6, command_buffer(QUEUE, 100, 6));
        publish_queue_message(&rig, at, 7, piece(0, 0, RGFX_PIECE_ABANDONED));
        let events = queue_events(&rig, 1);
        assert_eq!((events[0].1, events[0].2), (6, 100));
        wait_queue_idle(&rig);
        let handed = seen.handed.lock().clone();
        let (piece, buffer) = (RGFX_CMD_COMMAND_BUFFER_PIECE, RGFX_CMD_COMMAND_BUFFER);
        if took {
            assert_eq!(handed, [RGFX_CMD_QUEUE_CREATE, piece, buffer, piece]);
            assert_eq!(seen.buffers.lock()[0], ops);
            assert_eq!(seen.buffers.lock()[2], Vec::<u8>::new());
        } else {
            assert_eq!(handed, [RGFX_CMD_QUEUE_CREATE, buffer]);
        }
    }
}

/// A `COMMAND_BUFFER_IN_REGION` hands the host the whole `COMMAND_BUFFER` message in the block it
/// names, with the reference's seqno, and the completion names that seqno; a reference to no
/// block its process holds (none granted, another process's, its own once released), or to bytes
/// that are not a `COMMAND_BUFFER` of its length, is refused, and the ring goes on.
#[test]
fn a_command_buffer_in_region_is_taken_from_its_block() {
    use crate::ops::{RGFX_COMMAND_BUFFER_OPS_OFFSET, RgfxCommandBuffer};
    let seen = QueueTestSeen::new();
    let mut rig = Rig::with_host(seen.host());
    rig.start();
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let seqno = send_queue_create(&mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    wait_queue_idle(&rig);

    // The buffer's whole message in a block past the rings: its header, then 64 bytes of ops.
    // The kext granted the block to the queue's context, and another to context 6.
    const BLOCK: u64 = QUEUE_COMPLETE + 0x10_0000;
    const OTHER: u64 = BLOCK + 0x10_0000;
    rig.send(block_message(RGFX_CMD_BLOCK_GRANT, 5, BLOCK, 0x1_0000));
    rig.send(block_message(RGFX_CMD_BLOCK_GRANT, 6, OTHER, 0x1_0000));
    let mut message = RgfxCommandBuffer {
        header: RgfxMsgHeader::of(
            RGFX_CMD_COMMAND_BUFFER,
            RGFX_COMMAND_BUFFER_OPS_OFFSET as usize + 64,
            0,
        ),
        queue_obj_id: QUEUE,
        cb_obj_id: 200,
        op_bytes: 64,
    }
    .as_bytes()
    .to_vec();
    message.extend((0..64u8).map(|i| i ^ 0x5a));
    rig.region().write(BLOCK, &message);
    rig.region().write(OTHER, &message);
    let len = message.len() as u64;

    // Refused: in no granted block, a length past the message, bytes that are not a
    // COMMAND_BUFFER, and another process's block. Then the good one, taken with the reference's
    // seqno.
    let mut at = publish_queue_message(&rig, 0, 70, command_buffer_in_region(0x1000, len));
    at = publish_queue_message(&rig, at, 71, command_buffer_in_region(BLOCK, len + 8));
    at = publish_queue_message(&rig, at, 72, command_buffer_in_region(BLOCK + 8, len - 8));
    at = publish_queue_message(&rig, at, 73, command_buffer_in_region(OTHER, len));
    at = publish_queue_message(&rig, at, 77, command_buffer_in_region(BLOCK, len));

    let done = first_queue_completion(&rig).expect("a CB_COMPLETE for the buffer in its block");
    assert_eq!(done.header.seqno, 77);
    assert_eq!(done.cb_obj_id, 200);
    let mut want = message.clone();
    want[8..16].copy_from_slice(&77u64.to_le_bytes());
    assert_eq!(*seen.buffers.lock(), vec![want.clone()]);

    // Released, the block is no longer the process's to name.
    let seqno = rig.send(block_message(RGFX_CMD_BLOCK_RELEASE, 5, BLOCK, 0x1_0000));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    publish_queue_message(&rig, at, 78, command_buffer_in_region(BLOCK, len));
    std::thread::sleep(Duration::from_millis(50));
    wait_queue_idle(&rig);
    assert_eq!(*seen.buffers.lock(), vec![want]);
    assert_eq!(
        *seen.handed.lock(),
        vec![RGFX_CMD_QUEUE_CREATE, RGFX_CMD_COMMAND_BUFFER]
    );
}

/// A `MESSAGE_IN_BLOCK` naming `message`, which lies at `region_offset`, as the guest's kext posts it.
fn message_in_block(region_offset: u64, message: &[u8]) -> RgfxMessageInBlock {
    let (header, rest) = RgfxMsgHeader::read_from_prefix(message).unwrap();
    RgfxMessageInBlock {
        header: RgfxMsgHeader::of(
            RGFX_CMD_MESSAGE_IN_BLOCK,
            size_of::<RgfxMessageInBlock>(),
            0,
        ),
        obj_id: u64::from_le_bytes(rest[..8].try_into().unwrap()),
        region_offset,
        byte_length: message.len() as u64,
        reply_offset: 0,
        reply_length: 0,
        message_type: header.r#type,
        reserved_3c: 0,
    }
}

/// A host that keeps every Metal message it is handed, whole.
struct KeepsMessages(Arc<Mutex<Vec<Vec<u8>>>>);

impl Host for KeepsMessages {
    fn raise_interrupt(&self, _vector: u32) {}
    fn metal_message(&self, _completion: &crate::device::CompletionPoster, message: &[u8]) {
        self.0.lock().push(message.to_vec());
    }
}

/// A `MESSAGE_IN_BLOCK` hands the host the whole message in the block it names, larger than the ring
/// itself, with the reference's seqno, right behind the block's grant and with its release behind
/// it. One that names no whole message of what it says in a block of its process's hands the host a
/// message of its type cut off after its object's id, which the host refuses and answers; one of a
/// type no block holds stays a reference, which the host does not know.
#[test]
fn a_message_in_a_block_is_carried_out_as_if_the_ring_had_carried_it() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut rig = Rig::with_host(Box::new(KeepsMessages(Arc::clone(&seen))));
    rig.start();
    const OBJECT: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 9;
    const BLOCK: u64 = QUEUE_COMPLETE + 0x10_0000;
    const OTHER: u64 = BLOCK + 0x10_0000;
    const SIZE: u64 = 0x10_0000;
    let of_type = |r#type: u32, obj_id: u64, length: usize| {
        let mut message = RgfxMsgHeader::of(r#type, length, 0).as_bytes().to_vec();
        message.extend_from_slice(&obj_id.to_le_bytes());
        message.extend((message.len()..length).map(|i| i as u8 ^ 0x5a));
        message
    };
    let large = 3 * RGFX_CONTROL_RING_DATA_SIZE as usize;
    let cut_off = |r#type: u32, seqno: u64| {
        let mut bytes = RgfxMsgHeader::of(r#type, 24, seqno).as_bytes().to_vec();
        bytes.extend_from_slice(&OBJECT.to_le_bytes());
        bytes
    };
    rig.send(block_message(RGFX_CMD_BLOCK_GRANT, 6, OTHER, SIZE));

    // Each type a block holds, its block granted right before it and released right behind it.
    let mut want = Vec::new();
    for r#type in [
        RGFX_CMD_RENDER_PIPELINE_CREATE,
        RGFX_CMD_MESH_RENDER_PIPELINE_CREATE,
        RGFX_CMD_COMPUTE_PIPELINE_CREATE,
        RGFX_CMD_FUNCTION_HANDLE_CREATE,
        RGFX_CMD_RATE_MAP_CREATE,
        RGFX_CMD_RATE_MAP_RESET,
        RGFX_CMD_ARGUMENT_LAYOUT,
    ] {
        let mut whole = of_type(r#type, OBJECT, large);
        let mut reference = message_in_block(BLOCK, &whole);
        if r#type == RGFX_CMD_ARGUMENT_LAYOUT {
            (reference.reply_offset, reference.reply_length) = (BLOCK + 0x8_0000, 0x100);
            whole[24..32].copy_from_slice(&reference.reply_offset.to_le_bytes());
            whole[32..40].copy_from_slice(&reference.reply_length.to_le_bytes());
        }
        rig.region().write(BLOCK, &whole);
        rig.send(block_message(RGFX_CMD_BLOCK_GRANT, 5, BLOCK, SIZE));
        let seqno = rig.send(reference.as_bytes().to_vec());
        let release = rig.send(block_message(RGFX_CMD_BLOCK_RELEASE, 5, BLOCK, SIZE));
        assert_eq!(rig.complete(), (release, RGFX_STATUS_OK));
        whole[8..16].copy_from_slice(&seqno.to_le_bytes());
        want.push(whole);
    }
    assert_eq!(*seen.lock(), want);
    seen.lock().clear();

    // What names no whole message of what it says.
    let pipeline = of_type(RGFX_CMD_RENDER_PIPELINE_CREATE, OBJECT, large);
    let good = message_in_block(BLOCK, &pipeline);
    rig.send(block_message(RGFX_CMD_BLOCK_GRANT, 5, BLOCK, SIZE));
    rig.region().write(BLOCK, &pipeline);
    rig.region().write(OTHER, &pipeline);
    let mut wants = Vec::new();
    for bad in [
        RgfxMessageInBlock {
            region_offset: 0x1000,
            ..good
        },
        RgfxMessageInBlock {
            region_offset: OTHER,
            ..good
        },
        RgfxMessageInBlock {
            region_offset: BLOCK + 4,
            ..good
        },
        RgfxMessageInBlock {
            region_offset: u64::MAX - 7,
            ..good
        },
        RgfxMessageInBlock {
            byte_length: good.byte_length + 8,
            ..good
        },
        RgfxMessageInBlock {
            byte_length: 16,
            ..good
        },
        RgfxMessageInBlock {
            byte_length: SIZE + 8,
            ..good
        },
        RgfxMessageInBlock {
            byte_length: RGFX_MESSAGE_IN_BLOCK_MAX + 8,
            ..good
        },
        RgfxMessageInBlock {
            byte_length: u64::MAX - 7,
            ..good
        },
        RgfxMessageInBlock {
            message_type: RGFX_CMD_COMPUTE_PIPELINE_CREATE,
            ..good
        },
        RgfxMessageInBlock {
            reply_length: 8,
            ..good
        },
    ] {
        let seqno = rig.send(bad.as_bytes().to_vec());
        wants.push(cut_off(bad.message_type, seqno));
    }
    // Another object's message, of the same process's.
    rig.region().write(
        BLOCK,
        &of_type(RGFX_CMD_RENDER_PIPELINE_CREATE, OBJECT + 1, large),
    );
    let seqno = rig.send(good.as_bytes().to_vec());
    wants.push(cut_off(RGFX_CMD_RENDER_PIPELINE_CREATE, seqno));
    // A type no block holds.
    let mut unknown = RgfxMessageInBlock {
        message_type: RGFX_CMD_OBJECT_DESTROY,
        ..good
    };
    unknown.header.seqno = rig.send(unknown.as_bytes().to_vec());
    wants.push(unknown.as_bytes().to_vec());
    let release = rig.send(block_message(RGFX_CMD_BLOCK_RELEASE, 5, BLOCK, SIZE));
    assert_eq!(rig.complete(), (release, RGFX_STATUS_OK));
    assert_eq!(*seen.lock(), wants);
}

/// A `BLOCK_GRANT` is kept where it lies in the processes' blocks, or in the scanout's span (the
/// kext grants it to the context that draws the display into it), and ignored where it reaches
/// the device info before the scanout, crosses from the scanout into the blocks, or reaches the
/// cursor's span. A grant of a span another context holds takes it from that context.
#[test]
fn a_block_grant_is_kept_in_the_blocks_or_the_scanout() {
    let mut rig = Rig::new();
    rig.start();
    const SCANOUT: u64 = RGFX_ALLOCATIONS_OFFSET;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    let cursor = REGION_SIZE - RGFX_CURSOR_SPAN;
    let grants = [
        (5, SCANOUT, 0x87_0000),
        (6, BLOCK, 0x1_0000),
        (7, SCANOUT - 0x1000, 0x2000),
        (8, RGFX_CONTEXT_ALLOCATIONS_OFFSET - 0x1000, 0x2000),
        (9, cursor - 0x1000, 0x2000),
    ];
    for (context, offset, size) in grants {
        rig.send(block_message(RGFX_CMD_BLOCK_GRANT, context, offset, size));
    }
    // A grant is not answered: the close after them is, once the ring has taken them, and their
    // lanes then carry them out.
    let seqno = rig.send(context_close(99));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    rig.lanes_done();

    let region = rig.region();
    assert!(region.held_by(5, SCANOUT, 0x87_0000));
    assert!(region.held_by(5, SCANOUT + 0x1000, 0x8000));
    assert!(!region.held_by(6, SCANOUT, 0x1000));
    assert!(region.held_by(6, BLOCK, 0x1_0000));
    assert!(!region.held_by(7, SCANOUT - 0x1000, 0x1000));
    assert!(!region.held_by(8, RGFX_CONTEXT_ALLOCATIONS_OFFSET - 0x1000, 0x1000));
    assert!(!region.held_by(8, RGFX_CONTEXT_ALLOCATIONS_OFFSET, 0x1000));
    assert!(!region.held_by(9, cursor - 0x1000, 0x1000));

    // A new process drawing the display: the scanout is its context's, no longer the old one's.
    rig.send(block_message(RGFX_CMD_BLOCK_GRANT, 10, SCANOUT, 0x87_0000));
    let seqno = rig.send(context_close(99));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    rig.lanes_done();
    assert!(rig.region().held_by(10, SCANOUT, 0x87_0000));
    assert!(!rig.region().held_by(5, SCANOUT, 0x1000));

    // Its context's close ends its grant.
    let seqno = rig.send(context_close(10));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    assert!(!rig.region().held_by(10, SCANOUT, 0x1000));
}

/// A `BLOCK_SHARE` makes each context it names a holder of the shared block, in the processes'
/// blocks only; a `BLOCK_UNSHARE` ends one context's hold and leaves the others', and the block's
/// `BLOCK_RELEASE` ends every hold.
#[test]
fn a_shared_block_is_held_by_each_context_it_is_shared_with() {
    let mut rig = Rig::new();
    rig.start();
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x40_0000;
    const SCANOUT: u64 = RGFX_ALLOCATIONS_OFFSET;
    for context in [5, 6] {
        rig.send(block_message(
            RGFX_CMD_BLOCK_SHARE,
            context,
            BLOCK,
            0x2_0000,
        ));
    }
    rig.send(block_message(RGFX_CMD_BLOCK_SHARE, 7, SCANOUT, 0x1000));
    let seqno = rig.send(context_close(99));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    rig.lanes_done();
    let region = rig.region();
    assert!(region.held_by(5, BLOCK, 0x2_0000));
    assert!(region.held_by(6, BLOCK + 0x1_0000, 0x1_0000));
    assert!(!region.held_by(7, SCANOUT, 0x1000));

    rig.send(block_message(RGFX_CMD_BLOCK_UNSHARE, 5, BLOCK, 0x2_0000));
    let seqno = rig.send(context_close(99));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    rig.lanes_done();
    assert!(!rig.region().held_by(5, BLOCK, 0x1000));
    assert!(rig.region().held_by(6, BLOCK, 0x1000));

    let seqno = rig.send(block_message(RGFX_CMD_BLOCK_RELEASE, 6, BLOCK, 0x2_0000));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    assert!(!rig.region().held_by(6, BLOCK, 0x1000));
}

/// A host that records the holds it is told end ([`Host::block_unshared`]), the releases and the
/// closes, in order, each as its message type, context and offset (0 for a close).
#[derive(Clone, Default)]
struct HoldsHost {
    seen: Arc<Mutex<Vec<(u32, u32, u64)>>>,
    /// While set, a `BUFFER_CREATE` the host carries out waits: its context's lane is in it.
    hold: Arc<AtomicBool>,
    /// Set once such a create is being carried out.
    holding: Arc<AtomicBool>,
}

impl HoldsHost {
    /// Holds `context`'s lane in a buffer create until [`Self::hold`] is cleared, and waits for
    /// the host to be in it.
    fn hold_lane(&self, rig: &mut Rig, context: u32) {
        self.hold.store(true, Ordering::SeqCst);
        rig.send(object_message(
            RGFX_CMD_BUFFER_CREATE,
            (u64::from(context) << RGFX_CONTEXT_OBJ_ID_SHIFT) | 0xfff,
        ));
        assert!(
            eventually(|| self.holding.load(Ordering::SeqCst)),
            "the create was not carried out"
        );
    }
}

impl Host for HoldsHost {
    fn raise_interrupt(&self, _vector: u32) {}
    fn context_closed(&self, context: u32, answer: CompleteAnswer) {
        self.seen.lock().push((RGFX_CMD_CONTEXT_CLOSE, context, 0));
        answer.answer(RGFX_STATUS_OK);
    }
    fn block_released(&self, release: &RgfxBlockRelease, answer: CompleteAnswer) {
        (self.seen.lock()).push((RGFX_CMD_BLOCK_RELEASE, release.context, release.offset));
        answer.answer(RGFX_STATUS_OK);
    }
    fn block_unshared(&self, unshare: &RgfxBlockGrant) {
        (self.seen.lock()).push((RGFX_CMD_BLOCK_UNSHARE, unshare.context, unshare.offset));
    }
    fn metal_message(&self, _completion: &CompletionPoster, message: &[u8]) {
        let (header, _) = RgfxMsgHeader::read_from_prefix(message).unwrap();
        if header.r#type == RGFX_CMD_BUFFER_CREATE {
            self.holding.store(true, Ordering::SeqCst);
            while self.hold.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

/// The host learns that each holder of a shared block let it go before the block's release, by
/// whatever came first of its `BLOCK_UNSHARE`, its close and the release, so the release's answer
/// waits for every holder's command buffers: the kext posts an unshare out of its lock, so another
/// holder's release may overtake it, and may let go of a closing context's wire before the close
/// is answered. Once only: an unshare behind the release or the close is not handed on.
#[test]
fn every_holder_s_end_is_told_before_its_shared_block_s_release() {
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x40_0000;
    const OTHER: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x80_0000;
    const ALONE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0xc0_0000;
    let host = HoldsHost::default();
    let mut rig = Rig::with_host(Box::new(host.clone()));
    rig.start();
    fn sync(rig: &mut Rig) {
        let seqno = rig.send(context_close(99));
        assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
        rig.lanes_done();
    }
    for context in [5, 6] {
        rig.send(block_message(
            RGFX_CMD_BLOCK_SHARE,
            context,
            BLOCK,
            0x2_0000,
        ));
    }
    // 6's release overtakes 5's unshare.
    let seqno = rig.send(block_message(RGFX_CMD_BLOCK_RELEASE, 6, BLOCK, 0x2_0000));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    rig.send(block_message(RGFX_CMD_BLOCK_UNSHARE, 5, BLOCK, 0x2_0000));
    sync(&mut rig);
    assert_eq!(
        std::mem::take(&mut *host.seen.lock()),
        [
            (RGFX_CMD_BLOCK_UNSHARE, 5, BLOCK),
            (RGFX_CMD_BLOCK_RELEASE, 6, BLOCK),
            (RGFX_CMD_CONTEXT_CLOSE, 99, 0),
        ],
        "a holder's end after the release, or none before it"
    );

    // 7 closes holding a block 8 holds too, and one it alone holds; its unshare comes behind
    // the close.
    for context in [7, 8] {
        rig.send(block_message(
            RGFX_CMD_BLOCK_SHARE,
            context,
            OTHER,
            0x1_0000,
        ));
    }
    rig.send(block_message(RGFX_CMD_BLOCK_SHARE, 7, ALONE, 0x1_0000));
    let seqno = rig.send(context_close(7));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    rig.send(block_message(RGFX_CMD_BLOCK_UNSHARE, 7, OTHER, 0x1_0000));
    let seqno = rig.send(block_message(RGFX_CMD_BLOCK_RELEASE, 8, OTHER, 0x1_0000));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    assert_eq!(
        std::mem::take(&mut *host.seen.lock()),
        [
            (RGFX_CMD_BLOCK_UNSHARE, 7, OTHER),
            (RGFX_CMD_BLOCK_UNSHARE, 7, ALONE),
            (RGFX_CMD_CONTEXT_CLOSE, 7, 0),
            (RGFX_CMD_BLOCK_RELEASE, 8, OTHER),
        ],
        "a closed holder's end not told before the block's release, or told twice"
    );

    // An unshare in time is told once, and the release by the last holder after it tells none.
    for context in [5, 6] {
        rig.send(block_message(
            RGFX_CMD_BLOCK_SHARE,
            context,
            BLOCK,
            0x2_0000,
        ));
    }
    rig.send(block_message(RGFX_CMD_BLOCK_UNSHARE, 5, BLOCK, 0x2_0000));
    let seqno = rig.send(block_message(RGFX_CMD_BLOCK_RELEASE, 6, BLOCK, 0x2_0000));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    assert_eq!(
        std::mem::take(&mut *host.seen.lock()),
        [
            (RGFX_CMD_BLOCK_UNSHARE, 5, BLOCK),
            (RGFX_CMD_BLOCK_RELEASE, 6, BLOCK),
        ]
    );
}

/// A close tells the end of its context's hold of every shared block it held, whether or not
/// another holder's `BLOCK_SHARE` was carried out before it: another context's share runs on that
/// context's lane, which a close does not wait for, so a close may find its context the block's
/// only holder while a later holder's share is still on its way, and that holder's release must
/// still wait for the closed context's command buffers.
#[test]
fn a_close_tells_its_hold_s_end_before_another_holder_s_share_is_carried_out() {
    const OTHER: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x80_0000;
    let host = HoldsHost::default();
    let mut rig = Rig::with_host(Box::new(host.clone()));
    rig.start();
    // 8's share of the block waits on its lane, behind a create the host holds.
    host.hold_lane(&mut rig, 8);
    for context in [7, 8] {
        rig.send(block_message(
            RGFX_CMD_BLOCK_SHARE,
            context,
            OTHER,
            0x1_0000,
        ));
    }
    let seqno = rig.send(context_close(7));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    host.hold.store(false, Ordering::SeqCst);
    let seqno = rig.send(block_message(RGFX_CMD_BLOCK_RELEASE, 8, OTHER, 0x1_0000));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    assert_eq!(
        std::mem::take(&mut *host.seen.lock()),
        [
            (RGFX_CMD_BLOCK_UNSHARE, 7, OTHER),
            (RGFX_CMD_CONTEXT_CLOSE, 7, 0),
            (RGFX_CMD_BLOCK_RELEASE, 8, OTHER),
        ],
        "a close that overtook another holder's share did not tell its hold's end"
    );
}

/// A `BLOCK_GRANT`, `BLOCK_SHARE`, `BLOCK_UNSHARE` or `BLOCK_RELEASE` (their layouts are one) of
/// `type` for `context`'s block of `size` bytes at `offset`.
fn block_message(r#type: u32, context: u32, offset: u64, size: u64) -> Vec<u8> {
    RgfxBlockGrant {
        header: RgfxMsgHeader::of(r#type, size_of::<RgfxBlockGrant>(), 0),
        context,
        reserved_14: 0,
        offset,
        size,
    }
    .as_bytes()
    .to_vec()
}

/// A command buffer is decoded only once the creates published on ring 0 before it are carried
/// out, though the control thread is still in one when the buffer's queue takes it.
#[test]
fn a_command_buffer_waits_for_the_creates_before_it() {
    let seen = QueueTestSeen::new();
    let mut rig = Rig::with_host(seen.host());
    rig.start();
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let seqno = send_queue_create(&mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    wait_queue_idle(&rig);

    // A buffer create the host is slow to carry out, then a command buffer that uses it.
    seen.gate.store(false, Ordering::SeqCst);
    rig.send(object_message(RGFX_CMD_BUFFER_CREATE, QUEUE + 1));
    seen.wait("the buffer create never reached the host", |seen| {
        seen.handed.lock().last() == Some(&RGFX_CMD_BUFFER_CREATE)
    });
    publish_command_buffer(&rig, QUEUE, 100, 1, true);
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(
        *seen.handed.lock(),
        vec![RGFX_CMD_QUEUE_CREATE, RGFX_CMD_BUFFER_CREATE],
        "the command buffer ran before the create it follows was carried out"
    );

    // Once the create is carried out, the buffer runs.
    seen.gate.store(true, Ordering::SeqCst);
    let done = first_queue_completion(&rig).expect("the command buffer completed");
    assert_eq!(done.cb_obj_id, 100);
    assert_eq!(
        *seen.handed.lock(),
        vec![
            RGFX_CMD_QUEUE_CREATE,
            RGFX_CMD_BUFFER_CREATE,
            RGFX_CMD_COMMAND_BUFFER
        ]
    );
}

/// A command buffer waits for no ring-0 message of another process's: it is decoded while the
/// control thread is still in another process's create published before it.
#[test]
fn a_command_buffer_waits_for_no_other_process_s_creates() {
    let seen = QueueTestSeen::new();
    let mut rig = Rig::with_host(seen.host());
    rig.start();
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    const OTHER: u64 = (6 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let seqno = send_queue_create(&mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    wait_queue_idle(&rig);

    seen.gate.store(false, Ordering::SeqCst);
    rig.send(object_message(RGFX_CMD_BUFFER_CREATE, OTHER));
    seen.wait("the buffer create never reached the host", |seen| {
        seen.handed.lock().last() == Some(&RGFX_CMD_BUFFER_CREATE)
    });
    publish_command_buffer(&rig, QUEUE, 100, 1, true);
    let done = first_queue_completion(&rig).expect("held up by another process's create");
    assert_eq!(done.cb_obj_id, 100);
    assert_eq!(
        *seen.handed.lock(),
        vec![
            RGFX_CMD_QUEUE_CREATE,
            RGFX_CMD_BUFFER_CREATE,
            RGFX_CMD_COMMAND_BUFFER
        ]
    );
    seen.gate.store(true, Ordering::SeqCst);
}

/// A process's ring-0 messages and command buffers go on while another process's create is
/// carried out: each context's messages are carried out on its own lane, so the other process's
/// create holds up only that process's later messages. The command buffer still waits for its
/// own process's create before it.
#[test]
fn a_process_s_messages_go_on_while_another_s_create_is_carried_out() {
    let seen = QueueTestSeen::new();
    let mut rig = Rig::with_host(seen.host());
    rig.start();
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    const OTHER: u64 = (6 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let seqno = send_queue_create(&mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    wait_queue_idle(&rig);

    seen.gate.store(false, Ordering::SeqCst);
    rig.send(object_message(RGFX_CMD_BUFFER_CREATE, OTHER));
    seen.wait("the buffer create never reached the host", |seen| {
        seen.handed.lock().last() == Some(&RGFX_CMD_BUFFER_CREATE)
    });
    rig.send(object_message(RGFX_CMD_SAMPLER_CREATE, QUEUE + 1));
    publish_command_buffer(&rig, QUEUE, 100, 1, true);
    let done = first_queue_completion(&rig);
    seen.gate.store(true, Ordering::SeqCst);
    assert_eq!(
        done.expect("held up by another process's create").cb_obj_id,
        100
    );
    assert_eq!(
        *seen.handed.lock(),
        vec![
            RGFX_CMD_QUEUE_CREATE,
            RGFX_CMD_BUFFER_CREATE,
            RGFX_CMD_SAMPLER_CREATE,
            RGFX_CMD_COMMAND_BUFFER
        ]
    );
}

/// The ring-0 messages a [`QueueTestHost`] holds while its gate is shut: a buffer create, and the
/// object messages past `BUFFER_OVER_PAGES`, a type the host does not know among them.
const HELD: [u32; 5] = [
    RGFX_CMD_BUFFER_CREATE,
    RGFX_CMD_ICB_CREATE,
    RGFX_CMD_ICB_WRITE,
    RGFX_CMD_ICB_SLOTS,
    RGFX_CMD_BUFFER_OVER_PAGES + 1,
];

/// A command buffer waits for no object message of another process's past `BUFFER_OVER_PAGES`
/// either: an indirect command buffer's create, write or slots, or a type the host does not know,
/// each its object's context's, as the kext takes it from a process only with an object id of the
/// process's. The buffer is decoded while the control thread is still in one published before it.
#[test]
fn a_command_buffer_waits_for_no_other_process_s_later_object_messages() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    const OTHER: u64 = (6 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    for &kind in &HELD[1..] {
        let seen = QueueTestSeen::new();
        let mut rig = Rig::with_host(seen.host());
        rig.start();
        let seqno = send_queue_create(&mut rig, QUEUE);
        assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
        wait_queue_idle(&rig);

        seen.gate.store(false, Ordering::SeqCst);
        rig.send(object_message(kind, OTHER));
        seen.wait("the message never reached the host", |seen| {
            seen.handed.lock().last() == Some(&kind)
        });
        publish_command_buffer(&rig, QUEUE, 100, 1, true);
        let done = first_queue_completion(&rig);
        seen.gate.store(true, Ordering::SeqCst);
        let done = done
            .unwrap_or_else(|| panic!("held up by another process's message of type {kind:#x}"));
        assert_eq!(done.cb_obj_id, 100);
        assert_eq!(
            *seen.handed.lock(),
            vec![RGFX_CMD_QUEUE_CREATE, kind, RGFX_CMD_COMMAND_BUFFER],
            "type {kind:#x}"
        );
    }
}

/// A command buffer waits for no `SURFACE_DOWNLOAD`: one published after a download the host is
/// still carrying out is handed to the host meanwhile. So a buffer that writes the surface and is
/// taken first is among the users the download waits for, as one published before it is; only a
/// guest that writes a surface while racing its CPU lock of it can tell.
#[test]
fn a_command_buffer_is_handed_over_while_a_download_published_ahead_of_it_is_carried_out() {
    let seen = QueueTestSeen::new();
    let mut rig = Rig::with_host(seen.host());
    rig.start();
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let seqno = send_queue_create(&mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    wait_queue_idle(&rig);

    seen.gate.store(false, Ordering::SeqCst);
    rig.send(
        RgfxSurfaceDownload {
            header: RgfxMsgHeader::of(RGFX_CMD_SURFACE_DOWNLOAD, 0, 0),
            block_offset: RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000,
        }
        .as_bytes()
        .to_vec(),
    );
    seen.wait("the download never reached the host", |seen| {
        seen.handed.lock().last() == Some(&RGFX_CMD_SURFACE_DOWNLOAD)
    });
    publish_command_buffer(&rig, QUEUE, 100, 1, true);
    let done = first_queue_completion(&rig);
    seen.gate.store(true, Ordering::SeqCst);
    assert_eq!(done.expect("held up by the download").cb_obj_id, 100);
    assert_eq!(
        *seen.handed.lock(),
        vec![
            RGFX_CMD_QUEUE_CREATE,
            RGFX_CMD_SURFACE_DOWNLOAD,
            RGFX_CMD_COMMAND_BUFFER
        ]
    );
}

/// A command buffer waits for its context's `SURFACE_PAGES` published before it, which the
/// block's lane carries out, as it waited when the context's lane did: woken once that lane has
/// carried it out.
#[test]
fn a_command_buffer_waits_for_its_context_s_pages_on_the_block_s_lane() {
    let seen = QueueTestSeen::new();
    let mut rig = Rig::with_host(seen.host());
    rig.start();
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let seqno = send_queue_create(&mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    wait_queue_idle(&rig);

    seen.gate.store(false, Ordering::SeqCst);
    let pages = rig.send(surface_pages_message(
        5,
        RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000,
        RGFX_SURFACE_PAGES_CACHED,
    ));
    seen.wait("the pages never reached the host", |seen| {
        seen.handed.lock().last() == Some(&RGFX_CMD_SURFACE_PAGES)
    });
    publish_command_buffer(&rig, QUEUE, 100, 1, true);
    settle();
    assert_eq!(
        *seen.handed.lock(),
        vec![RGFX_CMD_QUEUE_CREATE, RGFX_CMD_SURFACE_PAGES],
        "the buffer went before its context's pages"
    );
    seen.gate.store(true, Ordering::SeqCst);
    assert_eq!(rig.complete(), (pages, RGFX_STATUS_OK));
    let done = first_queue_completion(&rig);
    assert_eq!(done.expect("never woken").cb_obj_id, 100);
    assert_eq!(
        *seen.handed.lock(),
        vec![
            RGFX_CMD_QUEUE_CREATE,
            RGFX_CMD_SURFACE_PAGES,
            RGFX_CMD_COMMAND_BUFFER
        ]
    );
}

/// Process B learns of process A's surface over IPC after A's messages were posted, which may be
/// before they are carried out: B's buffer waits for the share of the surface's block the kext
/// posts for B's context before B learns of it, its own context's message, and not for A's
/// messages before it. B's buffer names only B's objects, and what it reads of A's surface the
/// host made at the surface's `SURFACE_PAGES`, which the kext waits for before it posts the share.
#[test]
fn a_command_buffer_waits_for_its_share_of_another_process_s_surface_not_for_that_process() {
    let seen = QueueTestSeen::new();
    let mut rig = Rig::with_host(seen.host());
    rig.start();
    const B: u32 = 5;
    const QUEUE: u64 = ((B as u64) << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    const A_OBJECT: u64 = (6 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    const SURFACE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    let seqno = send_queue_create(&mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    wait_queue_idle(&rig);

    seen.gate.store(false, Ordering::SeqCst);
    rig.send(object_message(RGFX_CMD_BUFFER_CREATE, A_OBJECT));
    seen.wait("A's create never reached the host", |seen| {
        seen.handed.lock().last() == Some(&RGFX_CMD_BUFFER_CREATE)
    });
    rig.send(block_message(RGFX_CMD_BLOCK_SHARE, B, SURFACE, 0x1000));
    publish_command_buffer(&rig, QUEUE, 100, 1, true);
    let done = first_queue_completion(&rig);
    let shared = rig.region().held_by(B, SURFACE, 0x1000);
    seen.gate.store(true, Ordering::SeqCst);
    assert_eq!(done.expect("held up by A's create").cb_obj_id, 100);
    assert!(shared, "B's buffer ran before its share");
}

/// A reset wakes a command buffer's wait for the creates before it, though the control thread is
/// still in one: its queue's thread stops waiting and ends, handing the host nothing more of the
/// queue's, neither the buffer nor the queue's destroy, which the host's reset stands for.
#[test]
fn a_reset_wakes_a_command_buffer_waiting_for_the_creates_before_it() {
    let seen = QueueTestSeen::new();
    let mut rig = Rig::with_host(seen.host());
    rig.start();
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let seqno = send_queue_create(&mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    wait_queue_idle(&rig);

    seen.gate.store(false, Ordering::SeqCst);
    rig.send(object_message(RGFX_CMD_BUFFER_CREATE, QUEUE + 1));
    seen.wait("the buffer create never reached the host", |seen| {
        seen.handed.lock().last() == Some(&RGFX_CMD_BUFFER_CREATE)
    });
    publish_command_buffer(&rig, QUEUE, 100, 1, true);
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(
        *seen.handed.lock(),
        vec![RGFX_CMD_QUEUE_CREATE, RGFX_CMD_BUFFER_CREATE]
    );

    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    // The queue's thread holds the device's shared state while it lives; the device, its control
    // thread, its refresh thread and the context's lane, in the create, hold the rest.
    eventually(|| Arc::strong_count(&rig.device.shared) == 4);
    assert_eq!(
        Arc::strong_count(&rig.device.shared),
        4,
        "the queue's thread still waits for ring 0 past a reset"
    );
    seen.gate.store(true, Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(
        *seen.handed.lock(),
        vec![RGFX_CMD_QUEUE_CREATE, RGFX_CMD_BUFFER_CREATE]
    );
}

/// What a [`ResetTellingHost`] records: each message's type, or [`RESET_TOLD`], with its thread.
type TypesTold = Arc<Mutex<Vec<(u32, Option<String>)>>>;

/// A host that records, with each one's thread, the Metal messages it is handed and the
/// device's resets it is told of ([`RESET_TOLD`] in place of a type).
struct ResetTellingHost(TypesTold);

/// What a [`ResetTellingHost`] records for a reset.
const RESET_TOLD: u32 = u32::MAX;

impl Host for ResetTellingHost {
    fn raise_interrupt(&self, _vector: u32) {}
    fn metal_message(&self, _completion: &CompletionPoster, message: &[u8]) {
        let (header, _) = RgfxMsgHeader::read_from_prefix(message).unwrap();
        self.0.lock().push((header.r#type, thread_name()));
    }
    fn device_reset(&self) {
        self.0.lock().push((RESET_TOLD, thread_name()));
    }
}

/// A reset has the host drop what it made ([`Host::device_reset`]) once, on the control thread,
/// before the host is handed anything the guest published after the reset (an object's create on
/// its context's lane); the reset ends its
/// queues, which hand the host no destroy of theirs, and no block is any process's, the scanout's
/// span's among them.
#[test]
fn a_reset_is_told_to_the_host_before_the_messages_after_it() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut rig = Rig::with_host(Box::new(ResetTellingHost(Arc::clone(&seen))));
    rig.start();
    const QUEUE: u64 = (4 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    const SCANOUT: u64 = RGFX_ALLOCATIONS_OFFSET;
    rig.send(block_message(
        RGFX_CMD_BLOCK_GRANT,
        4,
        QUEUE_SUBMIT,
        QUEUE_COMPLETE + 0x2_0000 - QUEUE_SUBMIT,
    ));
    rig.send(block_message(RGFX_CMD_BLOCK_GRANT, 4, SCANOUT, 0x1000));
    let seqno = rig.send(queue_create(QUEUE));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    wait_queue_idle(&rig);
    assert!(rig.region().held_by(4, QUEUE_SUBMIT, 0x1000));
    assert!(rig.region().held_by(4, SCANOUT, 0x1000));

    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(rig.device.queue_count(), 0);
    assert!(!rig.region().held_by(4, QUEUE_SUBMIT, 0x1000));
    assert!(!rig.region().held_by(4, SCANOUT, 0x1000));
    eventually(|| seen.lock().iter().any(|&(t, _)| t == RESET_TOLD));

    // The guest starts again, from its first command.
    (rig.produced, rig.consumed, rig.seqno) = (0, 0, 0);
    rig.start();
    rig.send(object_message(RGFX_CMD_EVENT_CREATE, QUEUE + 1));
    eventually(|| seen.lock().iter().any(|&(t, _)| t == RGFX_CMD_EVENT_CREATE));
    std::thread::sleep(Duration::from_millis(50));
    let control = Some("reims-vgpu.graphics-control".to_owned());
    let queue = Some(format!("reims-vgpu.graphics-queue-{QUEUE:#x}"));
    let lane = Some(RING0.to_owned());
    assert_eq!(
        *seen.lock(),
        [
            (RGFX_CMD_QUEUE_CREATE, queue),
            (RESET_TOLD, control),
            (RGFX_CMD_EVENT_CREATE, lane),
        ]
    );
}

/// A reset that comes after the control thread found that none had since it handed a message to
/// its lane, and before it moved `control_done` past that message, leaves the count at the
/// reset's 0: the look and the move are one step to a reset. A count left past the reset's would
/// let a buffer of a queue made after it go to the host before the creates it waits for were
/// handed on (a lane with nothing handed has carried everything out).
#[test]
fn a_reset_between_the_control_thread_s_look_and_its_count_leaves_the_count_at_0() {
    use std::sync::mpsc;
    let mut rig = Rig::new();
    rig.start();
    let (at_stop, stopped) = mpsc::channel();
    let (go, wait_go) = mpsc::channel::<()>();
    let wait_go = Mutex::new(wait_go);
    *rig.device.shared.before_count.lock() = Some(Arc::new(move |through| {
        let _ = at_stop.send(through);
        let _ = wait_go.lock().recv();
    }));
    const EVENT: u64 = (4 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    rig.send(object_message(RGFX_CMD_EVENT_CREATE, EVENT));
    let through = (stopped.recv_timeout(Duration::from_secs(5)))
        .expect("the control thread never handed the create on");
    assert!(through > 0);
    *rig.device.shared.before_count.lock() = None;
    let device = &rig.device;
    std::thread::scope(|scope| {
        let (reset_done, reset_waited) = mpsc::channel();
        scope.spawn(move || {
            device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
            let _ = reset_done.send(());
        });
        // A reset that need not wait for the control thread's step ends well within this.
        let _ = reset_waited.recv_timeout(Duration::from_millis(100));
        go.send(()).unwrap();
    });
    for _ in 0..200 {
        if rig.device.shared.control_done.load(Ordering::Acquire) != 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        rig.device.shared.control_done.load(Ordering::Acquire),
        0,
        "the control thread moved the count past {through} after the reset set it to 0"
    );
}

/// The control completion ring takes posts from several threads at once (the control thread's
/// answers and the host's compile threads' replies): each lands whole, once, in its thread's order.
#[test]
fn control_completion_posts_from_several_threads_land_whole() {
    const THREADS: u64 = 8;
    const EACH: u64 = 100;
    let mut rig = Rig::new();
    rig.start();
    let posters: Vec<_> = (0..THREADS)
        .map(|t| {
            let poster = rig.device.shared.control_poster(0);
            let thread = std::thread::Builder::new().name(format!("poster-{t}"));
            thread
                .spawn(move || {
                    for i in 0..EACH {
                        let mut reflection = RgfxPipelineReflection::new_zeroed();
                        reflection.header = RgfxMsgHeader::of(
                            RGFX_EVT_PIPELINE_REFLECTION,
                            size_of::<RgfxPipelineReflection>(),
                            t * EACH + i + 1,
                        );
                        reflection.obj_id = t;
                        poster.post(reflection.as_bytes());
                    }
                })
                .expect("a poster thread")
        })
        .collect();
    let mut next = [0u64; THREADS as usize];
    for _ in 0..THREADS * EACH {
        let bytes = rig.event().expect("a reply");
        let reflection = RgfxPipelineReflection::read_from_bytes(&bytes).unwrap();
        assert_eq!(reflection.header.r#type, RGFX_EVT_PIPELINE_REFLECTION);
        let t = reflection.obj_id;
        assert_eq!(reflection.header.seqno, t * EACH + next[t as usize] + 1);
        next[t as usize] += 1;
    }
    for poster in posters {
        poster.join().unwrap();
    }
    assert_eq!(next, [EACH; THREADS as usize]);
}

/// A host that offers `SURFACE_DEFERRED` reads its budget in `DEFERRED_BUDGET_LO` and `_HI`, the
/// same before the driver is ready, after and across a reset, and the driver may take the bit
#[test]
fn the_deferred_budget_reads_as_the_host_gives_it() {
    struct Budget;
    impl Host for Budget {
        fn raise_interrupt(&self, _vector: u32) {}
        fn features(&self) -> u64 {
            u64::from(RGFX_FEATURE_SURFACE_CACHE | RGFX_FEATURE_SURFACE_DEFERRED)
        }
        fn deferred_budget(&self) -> u64 {
            0x1_2345_6000
        }
    }
    let rig = Rig::with_host(Box::new(Budget));
    let read = |offset: u32| rig.device.mmio_read(offset.into());
    let budget = || {
        (
            read(RGFX_REG_DEFERRED_BUDGET_LO),
            read(RGFX_REG_DEFERRED_BUDGET_HI),
        )
    };
    assert_eq!(budget(), (0x2345_6000, 1));
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_LO.into(),
        RGFX_FEATURE_SURFACE_DEFERRED,
    );
    assert_eq!(
        read(RGFX_REG_DRIVER_FEATURES_LO),
        RGFX_FEATURE_SURFACE_DEFERRED
    );
    rig.start();
    assert_eq!(budget(), (0x2345_6000, 1));
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(budget(), (0x2345_6000, 1));
}

/// A host that offers `PAGES_16K` offers its features over the guest's RAM only to a driver that
/// took it. A driver that never takes it, as an x86-64 guest's kext, reads every feature register
/// and the deferred budget as from the host without them, `PAGES_16K` alone added, and cannot
/// take them. A write of `DRIVER_FEATURES_HI` that takes it shows them in `FEATURES_LO` and `_HI`;
/// a write of `_LO` then takes them, as does one write of the two halves' bits once `_HI` took
/// it; a write that lets `PAGES_16K` go lets them go; and a reset hides them again.
#[test]
fn the_pages_16k_features_are_offered_only_once_taken() {
    const PLAIN: u64 = RGFX_FEATURE_SCHEDULED_ASK | RGFX_FEATURE_PAGES_16K;
    const OVER_RAM: u64 = (RGFX_FEATURE_SURFACE_PAGES
        | RGFX_FEATURE_PAGES_BUFFERS
        | RGFX_FEATURE_SURFACE_CACHE
        | RGFX_FEATURE_SURFACE_DEFERRED) as u64
        | RGFX_FEATURE_SURFACE_DEFERRED_CARRY;
    struct Mac;
    impl Host for Mac {
        fn raise_interrupt(&self, _vector: u32) {}
        fn features(&self) -> u64 {
            PLAIN
        }
        fn features_with_16k_pages(&self) -> u64 {
            OVER_RAM
        }
        fn deferred_budget(&self) -> u64 {
            0x4000_0000
        }
    }
    let rig = Rig::with_host(Box::new(Mac));
    let read = |offset: u32| rig.device.mmio_read(offset.into());
    let write = |offset: u32, value: u32| rig.device.mmio_write(offset.into(), value);
    let word = |lo: u32, hi: u32| (u64::from(read(hi)) << 32) | u64::from(read(lo));
    let offered = || word(RGFX_REG_FEATURES_LO, RGFX_REG_FEATURES_HI);
    let taken = || word(RGFX_REG_DRIVER_FEATURES_LO, RGFX_REG_DRIVER_FEATURES_HI);
    let budget = || word(RGFX_REG_DEFERRED_BUDGET_LO, RGFX_REG_DEFERRED_BUDGET_HI);
    let take = |bits: u64| {
        write(RGFX_REG_DRIVER_FEATURES_LO, bits as u32);
        write(RGFX_REG_DRIVER_FEATURES_HI, (bits >> 32) as u32);
    };
    // Untaken: the plain offer, no budget, and a driver that asks for everything gets the plain
    // bits it asked for alone.
    assert_eq!((offered(), budget()), (PLAIN, 0));
    write(RGFX_REG_STATUS, RGFX_STATUS_RESET);
    take(OVER_RAM | RGFX_FEATURE_SCHEDULED_ASK);
    assert_eq!(taken(), RGFX_FEATURE_SCHEDULED_ASK);
    assert_eq!((offered(), budget()), (PLAIN, 0));
    // `_HI` takes `PAGES_16K` first (the low half's bits written before it were not offered);
    // the offer and the budget follow, and `_LO`'s next write takes the low half's.
    take(OVER_RAM | PLAIN);
    assert_eq!(taken(), PLAIN | (OVER_RAM & !0xffff_ffff));
    assert_eq!((offered(), budget()), (PLAIN | OVER_RAM, 0x4000_0000));
    take(OVER_RAM | PLAIN);
    assert_eq!(taken(), PLAIN | OVER_RAM);
    // Letting `PAGES_16K` go lets the rest go with it.
    write(
        RGFX_REG_DRIVER_FEATURES_HI,
        (RGFX_FEATURE_SCHEDULED_ASK >> 32) as u32,
    );
    assert_eq!(taken(), RGFX_FEATURE_SCHEDULED_ASK);
    assert_eq!((offered(), budget()), (PLAIN, 0));
    // Taken again and started, then reset: the reset hides them.
    take(OVER_RAM | PLAIN);
    take(OVER_RAM | PLAIN);
    rig.start();
    assert_eq!((taken(), offered()), (PLAIN | OVER_RAM, PLAIN | OVER_RAM));
    write(RGFX_REG_STATUS, RGFX_STATUS_RESET);
    assert_eq!((taken(), offered(), budget()), (0, PLAIN, 0));
}

/// A host that offers `PRIVATE_RENDER_STATE` lets the driver take it: the driver's write reads
/// back
#[test]
fn the_driver_takes_private_render_state_where_offered() {
    struct Private;
    impl Host for Private {
        fn raise_interrupt(&self, _vector: u32) {}
        fn features(&self) -> u64 {
            u64::from(RGFX_FEATURE_PRIVATE_RENDER_STATE)
        }
    }
    let rig = Rig::with_host(Box::new(Private));
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_LO.into(),
        RGFX_FEATURE_PRIVATE_RENDER_STATE,
    );
    assert_eq!(
        rig.device.mmio_read(RGFX_REG_DRIVER_FEATURES_LO.into()),
        RGFX_FEATURE_PRIVATE_RENDER_STATE
    );
}

/// A host that offers `OPENCL_MODE` lets the driver take it: the driver's write reads back
#[test]
fn the_driver_takes_opencl_mode_where_offered() {
    struct OpenCl;
    impl Host for OpenCl {
        fn raise_interrupt(&self, _vector: u32) {}
        fn features(&self) -> u64 {
            u64::from(RGFX_FEATURE_OPENCL_MODE)
        }
    }
    let rig = Rig::with_host(Box::new(OpenCl));
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    rig.device
        .mmio_write(RGFX_REG_DRIVER_FEATURES_LO.into(), RGFX_FEATURE_OPENCL_MODE);
    assert_eq!(
        rig.device.mmio_read(RGFX_REG_DRIVER_FEATURES_LO.into()),
        RGFX_FEATURE_OPENCL_MODE
    );
}

/// `HOST_TIME_LO` and `_HI` read the host's monotonic clock, the one each `VBLANK` is stamped on,
/// once the driver took `HOST_TIME`: a read of `HI`, `LO` and `HI` again lies between two of the
/// host's own. They read 0 before the driver took it, and again after a reset
#[test]
fn the_host_time_reads_the_vblank_clock_once_taken() {
    struct Clock;
    impl Host for Clock {
        fn raise_interrupt(&self, _vector: u32) {}
        fn features(&self) -> u64 {
            u64::from(RGFX_FEATURE_HOST_TIME)
        }
    }
    let rig = Rig::with_host(Box::new(Clock));
    let read = |offset: u32| rig.device.mmio_read(offset.into());
    let registers = || (read(RGFX_REG_HOST_TIME_LO), read(RGFX_REG_HOST_TIME_HI));
    let host_time = || {
        let hi = read(RGFX_REG_HOST_TIME_HI);
        let lo = read(RGFX_REG_HOST_TIME_LO);
        let again = read(RGFX_REG_HOST_TIME_HI);
        (u64::from(if lo < 0x8000_0000 { again } else { hi }) << 32) | u64::from(lo)
    };
    assert_eq!(
        rig.device.mmio_read(RGFX_REG_FEATURES_LO.into()),
        RGFX_FEATURE_HOST_TIME
    );
    assert_eq!(registers(), (0, 0));
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    rig.device
        .mmio_write(RGFX_REG_DRIVER_FEATURES_LO.into(), RGFX_FEATURE_HOST_TIME);
    assert_eq!(read(RGFX_REG_DRIVER_FEATURES_LO), RGFX_FEATURE_HOST_TIME);
    rig.start();
    let before = super::now_ns();
    let time = host_time();
    let after = super::now_ns();
    assert!(
        before <= time && time <= after,
        "{before} <= {time} <= {after}"
    );
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(registers(), (0, 0));
}

/// The device's feature bits are its host's; a `SURFACE_PAGES` hands the host the runs it lists
/// in its block, read out of the region, the flags the message gives the block, and, where they
/// mark it cached, the surface's layout, and is answered with the host's answer; one whose runs lie
/// past the block, or a block outside the processes' blocks, hands nothing and is refused. A
/// `SURFACE_DOWNLOAD` hands the host its block and is answered with the host's answer
#[test]
fn surface_pages_hand_the_host_their_runs() {
    type Seen = Arc<
        Mutex<
            Vec<(
                RgfxSurfacePages,
                Vec<RgfxPageRun>,
                u32,
                Option<RgfxSurfacePagesLayout>,
            )>,
        >,
    >;
    struct Pages(Seen);
    impl Host for Pages {
        fn raise_interrupt(&self, _vector: u32) {}
        fn features(&self) -> u64 {
            u64::from(RGFX_FEATURE_SURFACE_PAGES) | (1 << 40)
        }
        fn surface_pages(
            &self,
            pages: &RgfxSurfacePages,
            runs: Vec<RgfxPageRun>,
            flags: u32,
            layout: Option<RgfxSurfacePagesLayout>,
            answer: CompleteAnswer,
        ) {
            self.0.lock().push((*pages, runs, flags, layout));
            answer.answer(if layout.is_some() {
                RGFX_STATUS_REFUSED
            } else {
                RGFX_STATUS_OK
            });
        }
        fn surface_download(&self, block_offset: u64, answer: CompleteAnswer) {
            let runs = vec![];
            let pages = RgfxSurfacePages {
                block_offset,
                ..Default::default()
            };
            self.0.lock().push((pages, runs, u32::MAX, None));
            answer.answer(RGFX_STATUS_NOT_FOUND);
        }
    }
    let seen: Seen = Arc::default();
    let mut rig = Rig::with_host(Box::new(Pages(Arc::clone(&seen))));
    assert_eq!(
        rig.device.mmio_read(RGFX_REG_FEATURES_LO.into()),
        RGFX_FEATURE_SURFACE_PAGES
    );
    assert_eq!(rig.device.mmio_read(RGFX_REG_FEATURES_HI.into()), 1 << 8);
    rig.start();

    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x4000;
    let runs = [
        RgfxPageRun {
            address: 0x9000,
            length: 0x1000,
        },
        RgfxPageRun {
            address: 0x3000,
            length: 0x2000,
        },
    ];
    rig.region().write(BLOCK + 0x1000, runs.as_bytes());
    let pages = |block_offset: u64, runs_offset: u64, run_count: u32| RgfxSurfacePages {
        header: RgfxMsgHeader {
            r#type: RGFX_CMD_SURFACE_PAGES,
            ..Default::default()
        },
        context: 3,
        run_count,
        block_offset,
        block_size: 0x2000,
        runs_offset,
        length: 0x3000,
    };
    let seqno = rig.send(pages(BLOCK, BLOCK + 0x1000, 2).as_bytes().to_vec());
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    // The same, marked cached.
    let mut cached = pages(BLOCK, BLOCK + 0x1000, 2).as_bytes().to_vec();
    cached.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_CACHED,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    let seqno = rig.send(cached.clone());
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    // A process's pages block: its flags as they are.
    let mut private = pages(BLOCK, BLOCK + 0x1000, 2).as_bytes().to_vec();
    private.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_PRIVATE,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    let seqno = rig.send(private);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    // A cached block's message that carries its surface's layout: the layout handed with it, and
    // the host's answer. One not cached: its layout not handed.
    let mut layout = RgfxSurfacePagesLayout {
        plane_count: 1,
        ..Default::default()
    };
    layout.planes[0] = RgfxSurfacePlaneLayout {
        offset: 0,
        bytes_per_row: 0x1100,
        row_bytes: 0x10f0,
        rows: 2,
    };
    let mut laid_out = cached.clone();
    laid_out.extend_from_slice(layout.as_bytes());
    let seqno = rig.send(laid_out);
    assert_eq!(
        rig.complete(),
        (seqno, RGFX_STATUS_REFUSED),
        "the host's answer"
    );
    let mut uncached = pages(BLOCK, BLOCK + 0x1000, 2).as_bytes().to_vec();
    uncached.extend_from_slice(RgfxSurfacePagesCache::default().as_bytes());
    uncached.extend_from_slice(layout.as_bytes());
    let seqno = rig.send(uncached);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    let seqno = rig.send(
        RgfxSurfaceDownload {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_SURFACE_DOWNLOAD,
                ..Default::default()
            },
            block_offset: BLOCK,
        }
        .as_bytes()
        .to_vec(),
    );
    assert_eq!(
        rig.complete(),
        (seqno, RGFX_STATUS_NOT_FOUND),
        "the host's answer"
    );
    // Runs past the block, and a block outside the processes' blocks: refused, nothing handed.
    let seqno = rig.send(pages(BLOCK, BLOCK + 0x1ff0, 2).as_bytes().to_vec());
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_INVALID_ARGUMENT));
    let seqno = rig.send(
        pages(RGFX_ALLOCATIONS_OFFSET, RGFX_ALLOCATIONS_OFFSET, 0)
            .as_bytes()
            .to_vec(),
    );
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_INVALID_ARGUMENT));
    let seen = seen.lock();
    assert_eq!(
        seen.len(),
        6,
        "only the SURFACE_PAGES whose runs lie in its block, and the download"
    );
    assert_eq!(seen[0].0.block_offset, BLOCK);
    assert_eq!(seen[0].0.context, 3);
    assert_eq!(seen[0].1, runs);
    assert_eq!(
        (seen[0].2, seen[0].3),
        (0, None),
        "a message without the flags"
    );
    assert_eq!(
        (seen[1].1.as_slice(), seen[1].2, seen[1].3),
        (&runs[..], RGFX_SURFACE_PAGES_CACHED, None)
    );
    assert_eq!(
        (seen[2].1.as_slice(), seen[2].2, seen[2].3),
        (&runs[..], RGFX_SURFACE_PAGES_PRIVATE, None)
    );
    assert_eq!(
        (seen[3].1.as_slice(), seen[3].2, seen[3].3),
        (&runs[..], RGFX_SURFACE_PAGES_CACHED, Some(layout)),
        "a cached block's layout"
    );
    assert_eq!(
        (seen[4].1.as_slice(), seen[4].2, seen[4].3),
        (&runs[..], 0, None),
        "the layout of a block not cached"
    );
    assert_eq!((seen[5].0.block_offset, seen[5].1.len()), (BLOCK, 0));
}

/// Where the driver took `IMPORT_ADDRESSES`, a pages block's `SURFACE_PAGES` hands the host an
/// answer that wants an address, and is answered as an `RgfxPagesAnswer` of 32 bytes: the host's
/// address where it answers OK, 0 where it refuses, and 0 where the device refuses the message
/// itself (runs past the block); any other block's is answered a `COMPLETE` of 24 bytes. Where
/// the driver did not take it, a pages block's is answered a `COMPLETE` of 24 bytes too, and its
/// answer wants no address.
#[test]
fn a_pages_block_s_answer_carries_its_address_where_the_driver_took_import_addresses() {
    const AT: u64 = 1 << 43;
    #[derive(Clone, Default)]
    struct Pages(Arc<Mutex<Vec<bool>>>);
    impl Host for Pages {
        fn raise_interrupt(&self, _vector: u32) {}
        fn features(&self) -> u64 {
            u64::from(RGFX_FEATURE_SURFACE_PAGES) | RGFX_FEATURE_IMPORT_ADDRESSES
        }
        fn surface_pages(
            &self,
            pages: &RgfxSurfacePages,
            _runs: Vec<RgfxPageRun>,
            _flags: u32,
            _layout: Option<RgfxSurfacePagesLayout>,
            answer: CompleteAnswer,
        ) {
            self.0.lock().push(answer.wants_address());
            // A context of 9 is refused, with an address the answer drops.
            let status = if pages.context == 9 {
                RGFX_STATUS_REFUSED
            } else {
                RGFX_STATUS_OK
            };
            answer.answer_at(status, AT);
        }
    }
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x4000;
    let runs = [RgfxPageRun {
        address: 0x9000,
        length: 0x1000,
    }];
    let message = |context: u32, runs_offset: u64, flags: Option<u32>| {
        let mut bytes = RgfxSurfacePages {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_SURFACE_PAGES,
                ..Default::default()
            },
            context,
            run_count: 1,
            block_offset: BLOCK,
            block_size: 0x2000,
            runs_offset,
            length: 0x1000,
        }
        .as_bytes()
        .to_vec();
        if let Some(flags) = flags {
            bytes.extend_from_slice(
                RgfxSurfacePagesCache {
                    flags,
                    reserved_04: 0,
                }
                .as_bytes(),
            );
        }
        bytes
    };
    let answer = |rig: &mut Rig| {
        let bytes = rig.event().expect("an answer");
        let header = RgfxMsgHeader::read_from_prefix(&bytes).unwrap().0;
        assert_eq!(header.r#type, RGFX_EVT_COMPLETE);
        match header.size {
            24 => {
                let c = RgfxComplete::read_from_bytes(&bytes).unwrap();
                (c.header.seqno, c.status, None)
            }
            32 => {
                let a = RgfxPagesAnswer::read_from_bytes(&bytes).unwrap();
                assert_eq!(a.reserved_14, 0);
                (a.header.seqno, a.status, Some(a.gpu_address))
            }
            size => panic!("an answer of {size} bytes"),
        }
    };
    let private = Some(RGFX_SURFACE_PAGES_PRIVATE);

    let host = Pages::default();
    let mut rig = Rig::with_host(Box::new(host.clone()));
    assert_eq!(
        u64::from(rig.device.mmio_read(RGFX_REG_FEATURES_HI.into())) << 32,
        RGFX_FEATURE_IMPORT_ADDRESSES
    );
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_IMPORT_ADDRESSES >> 32) as u32,
    );
    rig.start();
    rig.region().write(BLOCK + 0x1000, runs.as_bytes());
    let seqno = rig.send(message(3, BLOCK + 0x1000, private));
    assert_eq!(answer(&mut rig), (seqno, RGFX_STATUS_OK, Some(AT)));
    let seqno = rig.send(message(9, BLOCK + 0x1000, private));
    assert_eq!(answer(&mut rig), (seqno, RGFX_STATUS_REFUSED, Some(0)));
    // Runs past the block: the device's own refusal, as a pages answer still.
    let seqno = rig.send(message(3, BLOCK + 0x1ff8, private));
    assert_eq!(
        answer(&mut rig),
        (seqno, RGFX_STATUS_INVALID_ARGUMENT, Some(0))
    );
    // A block that is no pages block, with flags and without.
    let seqno = rig.send(message(3, BLOCK + 0x1000, Some(RGFX_SURFACE_PAGES_CACHED)));
    assert_eq!(answer(&mut rig), (seqno, RGFX_STATUS_OK, None));
    let seqno = rig.send(message(3, BLOCK + 0x1000, None));
    assert_eq!(answer(&mut rig), (seqno, RGFX_STATUS_OK, None));
    assert_eq!(*host.0.lock(), [true, true, false, false]);

    let host = Pages::default();
    let mut rig = Rig::with_host(Box::new(host.clone()));
    rig.start();
    rig.region().write(BLOCK + 0x1000, runs.as_bytes());
    let seqno = rig.send(message(3, BLOCK + 0x1000, private));
    assert_eq!(answer(&mut rig), (seqno, RGFX_STATUS_OK, None));
    assert_eq!(*host.0.lock(), [false]);
}

/// Where the driver took `IMPORT_ADDRESSES_LATER` beside `IMPORT_ADDRESSES`, a pages block's
/// `SURFACE_PAGES` hands the host an answer that wants an address and is given later, before the
/// block's view has one; any other block's wants neither. A driver that took
/// `IMPORT_ADDRESSES_LATER` alone, or `IMPORT_ADDRESSES` alone, has its pages blocks answered
/// as before, with no answer given later
#[test]
fn a_pages_block_s_answer_is_given_later_where_the_driver_took_import_addresses_later() {
    #[derive(Clone, Default)]
    struct Pages(Arc<Mutex<Vec<(bool, bool)>>>);
    impl Host for Pages {
        fn raise_interrupt(&self, _vector: u32) {}
        fn features(&self) -> u64 {
            u64::from(RGFX_FEATURE_SURFACE_PAGES | RGFX_FEATURE_IMPORT_ADDRESSES_LATER)
                | RGFX_FEATURE_IMPORT_ADDRESSES
        }
        fn surface_pages(
            &self,
            _pages: &RgfxSurfacePages,
            _runs: Vec<RgfxPageRun>,
            _flags: u32,
            _layout: Option<RgfxSurfacePagesLayout>,
            answer: CompleteAnswer,
        ) {
            self.0
                .lock()
                .push((answer.wants_address(), answer.answers_later()));
            answer.answer_at(RGFX_STATUS_OK, 0);
        }
    }
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x4000;
    let runs = [RgfxPageRun {
        address: 0x9000,
        length: 0x1000,
    }];
    let message = |flags: u32| {
        let mut bytes = RgfxSurfacePages {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_SURFACE_PAGES,
                ..Default::default()
            },
            context: 3,
            run_count: 1,
            block_offset: BLOCK,
            block_size: 0x2000,
            runs_offset: BLOCK + 0x1000,
            length: 0x1000,
        }
        .as_bytes()
        .to_vec();
        bytes.extend_from_slice(
            RgfxSurfacePagesCache {
                flags,
                reserved_04: 0,
            }
            .as_bytes(),
        );
        bytes
    };
    let taking = |features: u64| {
        let host = Pages::default();
        let mut rig = Rig::with_host(Box::new(host.clone()));
        assert_eq!(
            rig.device.mmio_read(RGFX_REG_FEATURES_LO.into()) & RGFX_FEATURE_IMPORT_ADDRESSES_LATER,
            RGFX_FEATURE_IMPORT_ADDRESSES_LATER
        );
        rig.device
            .mmio_write(RGFX_REG_DRIVER_FEATURES_LO.into(), features as u32);
        rig.device
            .mmio_write(RGFX_REG_DRIVER_FEATURES_HI.into(), (features >> 32) as u32);
        rig.start();
        rig.region().write(BLOCK + 0x1000, runs.as_bytes());
        for flags in [RGFX_SURFACE_PAGES_PRIVATE, RGFX_SURFACE_PAGES_CACHED] {
            rig.send(message(flags));
            rig.event().expect("an answer");
        }
        host.0.lock().clone()
    };
    let later = u64::from(RGFX_FEATURE_IMPORT_ADDRESSES_LATER);
    assert_eq!(
        taking(RGFX_FEATURE_IMPORT_ADDRESSES | later),
        [(true, true), (false, false)]
    );
    assert_eq!(taking(later), [(false, false), (false, false)]);
    assert_eq!(
        taking(RGFX_FEATURE_IMPORT_ADDRESSES),
        [(true, false), (false, false)]
    );
}

/// What a [`TakingHost`] records, and what it is set to do.
#[derive(Default)]
struct Taking {
    /// Answer command buffers on a doorbell's thread ([`Host::answer_command_buffer`]).
    takes: AtomicBool,
    /// Each command buffer answered on a doorbell's thread, by seqno: whether its `CB_SUBMITTED`
    /// was posted there.
    answered: Mutex<HashMap<u64, bool>>,
    /// The command buffers that gave their places there ahead of one answered, in order.
    ahead: Mutex<Vec<u64>>,
    /// Give command buffers their places as their queue's thread takes them
    /// ([`Host::place_command_buffer`]).
    places: AtomicBool,
    /// The command buffers offered a place there, in order.
    placed: Mutex<Vec<u64>>,
    /// While set, a `BUFFER_CREATE` or a `COMMAND_BUFFER` handed to the host waits.
    shut: AtomicBool,
    /// While set, a `BUFFER_CREATE` handed to the host waits.
    hold_creates: AtomicBool,
    /// Called inside the next answer on a doorbell's thread.
    on_answer: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    /// Each raise: its vector, and the name of the thread it ran on.
    raised: Mutex<Vec<(u32, Option<String>)>>,
    /// The types of the messages handed to [`Host::metal_message`], in order.
    handed: Mutex<Vec<u32>>,
    /// Each command buffer carried out, and the name of the thread it was carried out on.
    carried: Mutex<Vec<(u64, Option<String>)>>,
    /// Offer `DOORBELL_ASKS`.
    asks: AtomicBool,
    /// Offer `QUIET_SCHEDULED`.
    quiet: AtomicBool,
    /// Refuse every doorbell's route ([`Host::route_doorbell`]).
    refuses_routes: AtomicBool,
    /// Offer `DOORBELL_PAGES`, the host mapping BAR 4.
    pages: AtomicBool,
    /// Where each route taken is, in the order of `routes`.
    routed_at: Mutex<Vec<DoorbellAt>>,
    /// Each doorbell route taken: its number, its ring's id, and a copy of its bell, which the
    /// test writes as KVM's `ioeventfd` would.
    routes: Mutex<Vec<(u64, u32, wake::Doorbell)>>,
    /// Each route dropped ([`Host::unroute_doorbell`]), in order.
    unrouted: Mutex<Vec<u64>>,
    /// The host's own lock around its calls into the device, as QEMU's BQL is, which its route
    /// functions take where their thread does not hold it ([`Taking::host_locked`]).
    host_lock: Mutex<()>,
    /// The thread that holds `host_lock`, as QEMU's `bql_locked()` tells it.
    host_lock_owner: Mutex<Option<std::thread::ThreadId>>,
    /// The route calls waiting for `host_lock`.
    waiting_for_host_lock: AtomicU32,
    /// While set, a route's drop ([`Host::unroute_doorbell`]) waits before it takes the host's
    /// lock, the route still taken: KVM's `ioeventfd` still writes its bell.
    hold_unroutes: AtomicBool,
    /// The drops waiting on `hold_unroutes`.
    unroutes_held: AtomicU32,
    /// Each queue's route as told to the host ([`Host::queue_routed`]), in order: whether the
    /// host took it, and the plain doorbells the device's write took for the queue before its
    /// thread had the answer.
    routed_told: Mutex<Vec<(bool, u64)>>,
    /// The routes the host holds, each its ring, place and number: a route of a ring at a place
    /// replaces the one there, as QEMU's does, and the drop of a route replaced does nothing.
    live: Mutex<Vec<(u32, DoorbellAt, u64)>>,
}

impl Taking {
    /// Takes the host's lock where this thread does not hold it, as QEMU's `route_doorbell`
    /// takes the BQL: `None` where it holds it already.
    fn host_locked(&self) -> Option<parking_lot::MutexGuard<'_, ()>> {
        if *self.host_lock_owner.lock() == Some(std::thread::current().id()) {
            return None;
        }
        self.waiting_for_host_lock.fetch_add(1, Ordering::SeqCst);
        let held = self.host_lock.lock();
        self.waiting_for_host_lock.fetch_sub(1, Ordering::SeqCst);
        Some(held)
    }
}

/// A host whose command buffers post a `CB_SUBMITTED` and then a `CB_COMPLETE`, as the decoder's
/// do, and which answers them on a doorbell's thread where it is set to: the `CB_SUBMITTED`
/// posted there, the buffer carried out on the queue's thread, which posts the `CB_SUBMITTED`
/// where the doorbell's thread did not.
struct TakingHost(Arc<Taking>);

/// The calling thread's name, any of ring 0's threads' as [`RING0`]: which of them serves a lane
/// is theirs to choose.
fn thread_name() -> Option<String> {
    (std::thread::current().name()).map(|name| match name.strip_prefix(RING0_PREFIX) {
        Some(_) => RING0.to_owned(),
        None => name.to_owned(),
    })
}

/// What [`thread_name`] answers on any of ring 0's threads, which serve the lanes.
const RING0: &str = "reims-vgpu.graphics-ring0-*";

/// The names of ring 0's threads begin so.
const RING0_PREFIX: &str = "reims-vgpu.graphics-ring0-";

/// Command buffer `cb_obj_id`'s `CB_SUBMITTED` at `seqno`.
fn cb_submitted(seqno: u64, cb_obj_id: u64) -> RgfxCbSubmitted {
    RgfxCbSubmitted {
        header: RgfxMsgHeader::of(RGFX_EVT_CB_SUBMITTED, size_of::<RgfxCbSubmitted>(), seqno),
        cb_obj_id,
    }
}

/// Command buffer `cb_obj_id`'s `CB_COMPLETE` at `seqno`.
fn cb_complete(seqno: u64, cb_obj_id: u64) -> RgfxCbComplete {
    RgfxCbComplete {
        header: RgfxMsgHeader::of(RGFX_EVT_CB_COMPLETE, size_of::<RgfxCbComplete>(), seqno),
        cb_obj_id,
        gpu_start_ns: 0,
        gpu_end_ns: 0,
        status: RGFX_CB_OK,
        error_code: 0,
    }
}

impl Host for TakingHost {
    fn raise_interrupt(&self, vector: u32) {
        self.0.raised.lock().push((vector, thread_name()));
    }
    fn features(&self) -> u64 {
        let asks = if self.0.asks.load(Ordering::SeqCst) {
            RGFX_FEATURE_DOORBELL_ASKS
        } else {
            0
        };
        let pages = if self.0.pages.load(Ordering::SeqCst) {
            RGFX_FEATURE_DOORBELL_PAGES
        } else {
            0
        };
        let quiet = if self.0.quiet.load(Ordering::SeqCst) {
            u64::from(RGFX_FEATURE_QUIET_SCHEDULED)
        } else {
            0
        };
        asks | pages | quiet
    }
    fn route_doorbell(&self, route: u64, at: DoorbellAt, ring_id: u32, bell: RawDoorbell) -> bool {
        let _host = self.0.host_locked();
        if self.0.refuses_routes.load(Ordering::SeqCst) {
            return false;
        }
        let copy = wake::duplicate(bell).expect("the bell is open");
        self.0.routes.lock().push((route, ring_id, copy));
        let mut live = self.0.live.lock();
        live.retain(|held| (held.0, held.1) != (ring_id, at));
        live.push((ring_id, at, route));
        drop(live);
        self.0.routed_at.lock().push(at);
        true
    }
    fn unroute_doorbell(&self, route: u64, _at: DoorbellAt, ring_id: u32) {
        self.0.unroutes_held.fetch_add(1, Ordering::SeqCst);
        while self.0.hold_unroutes.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        self.0.unroutes_held.fetch_sub(1, Ordering::SeqCst);
        let _host = self.0.host_locked();
        assert!(
            ring_id == QUEUE_SUBMIT as u32 || ring_id == pages::OTHER_SUBMIT as u32,
            "the route's ring"
        );
        self.0.unrouted.lock().push(route);
        self.0.live.lock().retain(|held| held.2 != route);
    }
    fn queue_routed(&self, routed: bool, bells_before: u64) {
        self.0.routed_told.lock().push((routed, bells_before));
    }
    fn metal_message(&self, completion: &CompletionPoster, message: &[u8]) {
        let (header, _) = RgfxMsgHeader::read_from_prefix(message).unwrap();
        self.0.handed.lock().push(header.r#type);
        if matches!(
            header.r#type,
            RGFX_CMD_BUFFER_CREATE | RGFX_CMD_COMMAND_BUFFER
        ) {
            while self.0.shut.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        while header.r#type == RGFX_CMD_BUFFER_CREATE && self.0.hold_creates.load(Ordering::SeqCst)
        {
            std::thread::sleep(Duration::from_millis(1));
        }
        if header.r#type == RGFX_CMD_COMMAND_BUFFER {
            let (cb, _) = RgfxCommandBuffer::read_from_prefix(message).unwrap();
            if self.0.answered.lock().get(&header.seqno) != Some(&true) {
                completion.post(cb_submitted(header.seqno, cb.cb_obj_id).as_bytes());
            }
            self.0.carried.lock().push((cb.cb_obj_id, thread_name()));
            completion.post(cb_complete(header.seqno, cb.cb_obj_id).as_bytes());
        }
    }
    fn answer_command_buffer(&self, completion: &CompletionPoster, messages: &[&[u8]]) -> usize {
        if !self.0.takes.load(Ordering::SeqCst) {
            return 0;
        }
        let (asker, ahead) = messages.split_last().unwrap();
        for message in ahead {
            let (cb, _) = RgfxCommandBuffer::read_from_prefix(message).unwrap();
            self.0.ahead.lock().push(cb.cb_obj_id);
        }
        let (cb, _) = RgfxCommandBuffer::read_from_prefix(asker).unwrap();
        let seqno = cb.header.seqno;
        let posted = completion.try_post(cb_submitted(seqno, cb.cb_obj_id).as_bytes());
        let first = self.0.answered.lock().insert(seqno, posted).is_none();
        assert!(first, "buffer {seqno} was answered twice");
        if let Some(hook) = self.0.on_answer.lock().take() {
            hook();
        }
        messages.len()
    }
    fn place_command_buffer(&self, _completion: &CompletionPoster, message: &[u8]) -> bool {
        let (cb, _) = RgfxCommandBuffer::read_from_prefix(message).unwrap();
        self.0.placed.lock().push(cb.cb_obj_id);
        self.0.places.load(Ordering::SeqCst)
    }
}

/// A `COMMAND_BUFFER` `cb_obj_id` of queue `queue`, with seqno `seqno`, that asks for its
/// `CB_SUBMITTED` and does nothing else.
fn command_buffer(queue: u64, cb_obj_id: u64, seqno: u64) -> Vec<u8> {
    use crate::ops::{RGFX_OP_BODY_OFFSET, RGFX_OP_SUBMITTED, RgfxOpHeader};
    let ask = RgfxOpHeader {
        tag: RGFX_OP_SUBMITTED,
        flags: 0,
        len: RGFX_OP_BODY_OFFSET,
    };
    let mut message = plain_buffer(queue, cb_obj_id, seqno);
    let (mut cb, _) = RgfxCommandBuffer::read_from_prefix(&message).unwrap();
    cb.op_bytes = size_of_val(&ask) as u64;
    message[..size_of::<RgfxCommandBuffer>()].copy_from_slice(cb.as_bytes());
    message.extend_from_slice(ask.as_bytes());
    set_size_of(&mut message);
    message
}

/// An empty `COMMAND_BUFFER` `cb_obj_id` of queue `queue`, with seqno `seqno`: it asks for nothing.
fn plain_buffer(queue: u64, cb_obj_id: u64, seqno: u64) -> Vec<u8> {
    use crate::ops::RGFX_COMMAND_BUFFER_OPS_OFFSET;
    RgfxCommandBuffer {
        header: RgfxMsgHeader::of(
            RGFX_CMD_COMMAND_BUFFER,
            RGFX_COMMAND_BUFFER_OPS_OFFSET as usize,
            seqno,
        ),
        queue_obj_id: queue,
        cb_obj_id,
        op_bytes: 0,
    }
    .as_bytes()
    .to_vec()
}

/// Publishes `messages` at the tests' queue submission ring's count `at`, without a doorbell;
/// returns the count past them.
fn publish_unrung(rig: &Rig, mut at: u64, messages: &[Vec<u8>]) -> u64 {
    for message in messages {
        rig.region().write(QUEUE_SUBMIT + 256 + at, message);
        at += message.len() as u64;
    }
    rig.region()
        .atomic_u64(QUEUE_SUBMIT)
        .store(at, Ordering::SeqCst);
    at
}

/// The events on the tests' queue completion ring, each one's type, seqno and the command buffer
/// it names, once `count` of them are there or [`PATIENCE`] polls have passed.
fn queue_events(rig: &Rig, count: usize) -> Vec<(u32, u64, u64)> {
    let mut events = Vec::new();
    let mut at = 0;
    for _ in 0..PATIENCE {
        let produced = rig
            .region()
            .atomic_u64(QUEUE_COMPLETE)
            .load(Ordering::SeqCst);
        while at < produced {
            let head = rig.region().read(QUEUE_COMPLETE + 256 + at, 24).unwrap();
            let word = |from: usize| u64::from_le_bytes(head[from..from + 8].try_into().unwrap());
            let size = u64::from(u32::from_le_bytes(head[4..8].try_into().unwrap()));
            events.push((word(0) as u32, word(8), word(16)));
            at += size;
        }
        if events.len() >= count {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    events
}

/// A rig over a [`TakingHost`], started, with queue `queue` made and its completion ring armed.
fn taking_rig(taking: &Arc<Taking>, queue: u64) -> Rig {
    let mut rig = Rig::with_host(Box::new(TakingHost(Arc::clone(taking))));
    rig.start();
    let seqno = send_queue_create(&mut rig, queue);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    wait_queue_idle(&rig);
    rig.region()
        .atomic_u32(QUEUE_COMPLETE + 0xc0)
        .store(1, Ordering::SeqCst);
    rig
}

/// A doorbell write through `mmio_write_taking` answers the queue's next command buffer on the
/// writing thread: its `CB_SUBMITTED` is on the queue's completion ring, its vector raised on
/// that thread, before the write returns; the buffer stays on the ring, and the queue's thread
/// takes it and carries it out, then the buffer published after it, so the queue's events keep
/// its order.
#[test]
fn a_doorbell_write_answers_a_command_buffer_on_its_thread() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let taking = Arc::new(Taking::default());
    taking.takes.store(true, Ordering::SeqCst);
    let rig = taking_rig(&taking, QUEUE);

    wait_parked(&rig);
    publish_unrung(
        &rig,
        0,
        &[command_buffer(QUEUE, 100, 1), command_buffer(QUEUE, 101, 2)],
    );
    rig.device
        .mmio_write_taking(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
    let here = thread_name();
    assert_eq!(
        queue_events(&rig, 0).first(),
        Some(&(RGFX_EVT_CB_SUBMITTED, 1, 100)),
        "the CB_SUBMITTED is posted before the doorbell write returns"
    );
    assert_eq!(taking.raised.lock().first(), Some(&(3, here.clone())));

    assert_eq!(
        queue_events(&rig, 4),
        vec![
            (RGFX_EVT_CB_SUBMITTED, 1, 100),
            (RGFX_EVT_CB_COMPLETE, 1, 100),
            (RGFX_EVT_CB_SUBMITTED, 2, 101),
            (RGFX_EVT_CB_COMPLETE, 2, 101),
        ]
    );
    let carried = taking.carried.lock();
    assert_eq!(
        carried.iter().map(|c| c.0).collect::<Vec<_>>(),
        vec![100, 101]
    );
    assert!(
        carried.iter().all(|c| c
            .1
            .as_deref()
            .is_some_and(|n| n.starts_with("reims-vgpu.graphics-queue-"))),
        "both carried out on the queue's thread: {carried:?}"
    );
    // Both handed over on the queue's thread, the first answered before.
    assert_eq!(
        *taking.handed.lock(),
        vec![
            RGFX_CMD_QUEUE_CREATE,
            RGFX_CMD_COMMAND_BUFFER,
            RGFX_CMD_COMMAND_BUFFER
        ]
    );
    assert_eq!(*taking.answered.lock(), HashMap::from([(1, true)]));
}

/// A command buffer answered on a doorbell's thread is handed over by its queue's thread without
/// waiting for ring 0 again: a create of its process's published after the answer, which the
/// host is still carrying out, does not hold it up, as the doorbell's thread found every ring-0
/// message the buffer waits for carried out.
#[test]
fn an_answered_command_buffer_waits_for_no_later_ring_0_message() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let taking = Arc::new(Taking::default());
    taking.takes.store(true, Ordering::SeqCst);
    let mut rig = taking_rig(&taking, QUEUE);
    taking.hold_creates.store(true, Ordering::SeqCst);
    wait_parked(&rig);
    // The create, published on ring 0 inside the answer: after it, and before the queue's thread
    // takes the buffer.
    let mut create = object_message(RGFX_CMD_BUFFER_CREATE, QUEUE + 1);
    let seqno = rig.seqno + 1;
    create[8..16].copy_from_slice(&seqno.to_le_bytes());
    set_size_of(&mut create);
    let data = u64::from(RGFX_CONTROL_RING_DATA_SIZE);
    let at = RGFX_CONTROL_SUBMIT_OFFSET + 256 + rig.produced % data;
    let produced = rig.produced + create.len() as u64;
    let region = Arc::clone(&rig.device.shared.region);
    *taking.on_answer.lock() = Some(Box::new(move || {
        region.write(at, &create);
        (region.atomic_u64(RGFX_CONTROL_SUBMIT_OFFSET)).store(produced, Ordering::SeqCst);
    }));
    publish_unrung(&rig, 0, &[command_buffer(QUEUE, 100, 1)]);
    rig.device
        .mmio_write_taking(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
    assert_eq!(*taking.answered.lock(), HashMap::from([(1, true)]));
    (rig.produced, rig.seqno) = (produced, seqno);
    rig.device
        .mmio_write(RGFX_REG_DOORBELL.into(), RGFX_CONTROL_RING_ID);
    let created = |taking: &Taking| taking.handed.lock().contains(&RGFX_CMD_BUFFER_CREATE);
    eventually(|| created(&taking));
    assert!(created(&taking), "the create never reached the host");
    assert_eq!(
        queue_events(&rig, 2),
        vec![
            (RGFX_EVT_CB_SUBMITTED, 1, 100),
            (RGFX_EVT_CB_COMPLETE, 1, 100),
        ],
        "carried out while the create is held"
    );
    taking.hold_creates.store(false, Ordering::SeqCst);
}

/// A command buffer the host gives its place as its queue's thread takes it leaves the queue's
/// claim free before it is handed over: a doorbell write for the queue's next buffer, which asks,
/// answers that one while the first is still being begun. One the host gives none holds the claim
/// until then, and the next waits for its take. Each is offered its place once, in ring order,
/// ahead of its hand-over.
#[test]
fn a_buffer_given_its_place_at_its_take_holds_up_no_answer() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    for places in [true, false] {
        let taking = Arc::new(Taking::default());
        taking.takes.store(true, Ordering::SeqCst);
        taking.places.store(places, Ordering::SeqCst);
        let rig = taking_rig(&taking, QUEUE);
        wait_parked(&rig);
        taking.shut.store(true, Ordering::SeqCst);
        let at = publish_unrung(&rig, 0, &[plain_buffer(QUEUE, 100, 1)]);
        rig.device
            .mmio_write(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
        let handed = |taking: &Taking| taking.handed.lock().contains(&RGFX_CMD_COMMAND_BUFFER);
        assert!(eventually(|| handed(&taking)), "handed over, and held");
        publish_unrung(&rig, at, &[command_buffer(QUEUE, 101, 2)]);
        rig.device
            .mmio_write_taking(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
        let answered = taking.answered.lock().clone();
        taking.shut.store(false, Ordering::SeqCst);
        assert_eq!(
            answered,
            HashMap::from_iter(places.then_some((2, true))),
            "answered while the first is held, given its place: {places}"
        );
        let carried = || -> Vec<u64> { taking.carried.lock().iter().map(|c| c.0).collect() };
        assert!(eventually(|| carried() == [100, 101]), "{:?}", carried());
        assert_eq!(*taking.placed.lock(), [100, 101]);
    }
}

/// A doorbell write through `mmio_write_taking` for a command buffer that asks answers it on the
/// writing thread behind buffers of its queue that do not ask, still on the ring: the host is
/// offered them with it, in ring order, and the queue's thread then hands each over, in order,
/// waiting for no ring-0 message published after the answer; the next buffer that asks, behind
/// them, is offered once they are taken. Behind as many as [`DOORBELL_BUFFERS`] it is left to the
/// queue's thread, and so is one behind another kind of message.
#[test]
fn a_doorbell_write_answers_a_command_buffer_behind_ones_that_do_not_ask() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let taking = Arc::new(Taking::default());
    taking.takes.store(true, Ordering::SeqCst);
    let mut rig = taking_rig(&taking, QUEUE);
    taking.hold_creates.store(true, Ordering::SeqCst);
    wait_parked(&rig);
    // A create of its process's, published on ring 0 inside the answer.
    let mut create = object_message(RGFX_CMD_BUFFER_CREATE, QUEUE + 1);
    let seqno = rig.seqno + 1;
    create[8..16].copy_from_slice(&seqno.to_le_bytes());
    set_size_of(&mut create);
    let data = u64::from(RGFX_CONTROL_RING_DATA_SIZE);
    let at = RGFX_CONTROL_SUBMIT_OFFSET + 256 + rig.produced % data;
    let produced = rig.produced + create.len() as u64;
    let region = Arc::clone(&rig.device.shared.region);
    *taking.on_answer.lock() = Some(Box::new(move || {
        region.write(at, &create);
        (region.atomic_u64(RGFX_CONTROL_SUBMIT_OFFSET)).store(produced, Ordering::SeqCst);
    }));
    let at = publish_unrung(
        &rig,
        0,
        &[
            plain_buffer(QUEUE, 100, 1),
            plain_buffer(QUEUE, 101, 2),
            command_buffer(QUEUE, 102, 3),
        ],
    );
    let ring = |rig: &Rig| {
        rig.device
            .mmio_write_taking(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
    };
    ring(&rig);
    assert_eq!(
        queue_events(&rig, 0).first(),
        Some(&(RGFX_EVT_CB_SUBMITTED, 3, 102)),
        "the CB_SUBMITTED is posted before the doorbell write returns"
    );
    assert_eq!(*taking.answered.lock(), HashMap::from([(3, true)]));
    assert_eq!(*taking.ahead.lock(), [100, 101]);
    // Carried out while the create, handed to the host now, is held there.
    (rig.produced, rig.seqno) = (produced, seqno);
    rig.device
        .mmio_write(RGFX_REG_DOORBELL.into(), RGFX_CONTROL_RING_ID);
    let carried = |taking: &Taking| -> Vec<u64> {
        let carried = taking.carried.lock();
        carried.iter().map(|c| c.0).collect()
    };
    assert!(
        eventually(|| carried(&taking) == [100, 101, 102]),
        "in ring order: {:?}",
        carried(&taking)
    );
    taking.hold_creates.store(false, Ordering::SeqCst);
    assert!(eventually(|| taking
        .handed
        .lock()
        .contains(&RGFX_CMD_BUFFER_CREATE)));

    // As many plain ones ahead as an offer holds buffers.
    wait_control_parked(&rig);
    wait_parked(&rig);
    let mut full: Vec<Vec<u8>> = (0..DOORBELL_BUFFERS as u64)
        .map(|n| plain_buffer(QUEUE, 110 + n, 4 + n))
        .collect();
    full.push(command_buffer(QUEUE, 120, 9));
    let at = publish_unrung(&rig, at, &full);
    ring(&rig);
    assert!(eventually(|| carried(&taking).last() == Some(&120)));
    assert_eq!(
        taking.answered.lock().len(),
        1,
        "left to the queue's thread"
    );

    // Behind a message that is no command buffer, which the queue's thread hands on first.
    wait_parked(&rig);
    let mut ask = vec![0; size_of::<RgfxScheduledAsk>()];
    ask[..4].copy_from_slice(&RGFX_CMD_SCHEDULED_ASK.to_le_bytes());
    ask[8..16].copy_from_slice(&10u64.to_le_bytes());
    set_size_of(&mut ask);
    publish_unrung(&rig, at, &[ask, command_buffer(QUEUE, 121, 11)]);
    ring(&rig);
    assert!(eventually(|| carried(&taking).last() == Some(&121)));
    assert_eq!(
        taking.answered.lock().len(),
        1,
        "left to the queue's thread"
    );
}

/// A doorbell write through `mmio_write_taking` leaves the buffer to the queue's thread where the
/// host does not answer it, where the queue's thread holds a message of the queue's, and where a
/// ring-0 message of its process's published before it is not yet carried out: the queue's thread
/// hands it to the host as it hands any, in the queue's order and after the ring-0 message.
#[test]
fn a_doorbell_write_leaves_a_command_buffer_to_its_queue_s_thread() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let on_queue_thread = |taking: &Taking, ids: &[u64]| {
        let carried = taking.carried.lock();
        assert_eq!(carried.iter().map(|c| c.0).collect::<Vec<_>>(), ids);
        assert!(
            carried.iter().all(|c| {
                c.1.as_deref()
                    .is_some_and(|n| n.starts_with("reims-vgpu.graphics-queue-"))
            }),
            "{carried:?}"
        );
    };

    // The host does not answer it.
    let taking = Arc::new(Taking::default());
    let rig = taking_rig(&taking, QUEUE);
    publish_unrung(&rig, 0, &[command_buffer(QUEUE, 100, 1)]);
    rig.device
        .mmio_write_taking(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
    assert_eq!(queue_events(&rig, 2).len(), 2);
    on_queue_thread(&taking, &[100]);
    let raised = taking.raised.lock().clone();
    assert!(
        raised[0]
            .1
            .as_deref()
            .is_some_and(|n| n.starts_with("reims-vgpu.graphics-queue-")),
        "{raised:?}"
    );
    drop(rig);

    // The queue's thread holds a buffer of the queue's.
    let taking = Arc::new(Taking::default());
    taking.takes.store(true, Ordering::SeqCst);
    let rig = taking_rig(&taking, QUEUE);
    taking.shut.store(true, Ordering::SeqCst);
    let at = publish_unrung(&rig, 0, &[command_buffer(QUEUE, 100, 1)]);
    rig.device
        .mmio_write(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
    let handed = |taking: &Taking| taking.handed.lock().len() == 2;
    eventually(|| handed(&taking));
    assert!(handed(&taking), "the first buffer never reached the host");
    publish_unrung(&rig, at, &[command_buffer(QUEUE, 101, 2)]);
    rig.device
        .mmio_write_taking(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
    assert!(queue_events(&rig, 0).is_empty() && taking.carried.lock().is_empty());
    taking.shut.store(false, Ordering::SeqCst);
    assert_eq!(
        queue_events(&rig, 4),
        vec![
            (RGFX_EVT_CB_SUBMITTED, 1, 100),
            (RGFX_EVT_CB_COMPLETE, 1, 100),
            (RGFX_EVT_CB_SUBMITTED, 2, 101),
            (RGFX_EVT_CB_COMPLETE, 2, 101),
        ]
    );
    on_queue_thread(&taking, &[100, 101]);
    drop(rig);

    // A ring-0 create of its process's published before it is not yet carried out.
    let taking = Arc::new(Taking::default());
    taking.takes.store(true, Ordering::SeqCst);
    let mut rig = taking_rig(&taking, QUEUE);
    taking.shut.store(true, Ordering::SeqCst);
    rig.send(object_message(RGFX_CMD_BUFFER_CREATE, QUEUE + 1));
    let created = |taking: &Taking| taking.handed.lock().last() == Some(&RGFX_CMD_BUFFER_CREATE);
    eventually(|| created(&taking));
    assert!(created(&taking), "the create never reached the host");
    publish_unrung(&rig, 0, &[command_buffer(QUEUE, 100, 1)]);
    rig.device
        .mmio_write_taking(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
    assert!(queue_events(&rig, 0).is_empty() && taking.carried.lock().is_empty());
    taking.shut.store(false, Ordering::SeqCst);
    assert_eq!(queue_events(&rig, 2).len(), 2);
    on_queue_thread(&taking, &[100]);
    assert_eq!(
        *taking.handed.lock(),
        vec![
            RGFX_CMD_QUEUE_CREATE,
            RGFX_CMD_BUFFER_CREATE,
            RGFX_CMD_COMMAND_BUFFER
        ]
    );
}

/// A doorbell write through `mmio_write_taking` answers a command buffer on its thread while the
/// control thread is still in another process's create published before it.
#[test]
fn a_doorbell_write_answers_a_command_buffer_behind_another_process_s_create() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    const OTHER: u64 = (6 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let taking = Arc::new(Taking::default());
    taking.takes.store(true, Ordering::SeqCst);
    let mut rig = taking_rig(&taking, QUEUE);
    taking.hold_creates.store(true, Ordering::SeqCst);
    wait_parked(&rig);
    rig.send(object_message(RGFX_CMD_BUFFER_CREATE, OTHER));
    let created = |taking: &Taking| taking.handed.lock().last() == Some(&RGFX_CMD_BUFFER_CREATE);
    eventually(|| created(&taking));
    assert!(created(&taking), "the create never reached the host");
    // The create's lane's thread waits in the host, holding no lock of the device's; the rest
    // parked before the create, and the control thread sleeps again past its hand of it.
    wait_control_parked(&rig);
    publish_unrung(&rig, 0, &[command_buffer(QUEUE, 100, 1)]);
    rig.device
        .mmio_write_taking(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
    assert_eq!(
        queue_events(&rig, 0).first(),
        Some(&(RGFX_EVT_CB_SUBMITTED, 1, 100)),
        "the CB_SUBMITTED is posted before the doorbell write returns"
    );
    assert_eq!(queue_events(&rig, 2).len(), 2);
    taking.hold_creates.store(false, Ordering::SeqCst);
}

/// A command buffer behind its process's create, which the doorbell leaves to the queue's thread,
/// is offered to the host on the context's lane's thread as the lane carries the create out,
/// before the queue's thread wakes: its `CB_SUBMITTED` is posted and its vector raised there, and
/// the queue's thread then hands it over as one answered, so it is answered once and its events
/// keep their order.
#[test]
fn a_buffer_behind_its_process_s_create_is_answered_on_the_lane_s_thread() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let taking = Arc::new(Taking::default());
    taking.takes.store(true, Ordering::SeqCst);
    let mut rig = taking_rig(&taking, QUEUE);
    taking.hold_creates.store(true, Ordering::SeqCst);
    rig.send(object_message(RGFX_CMD_BUFFER_CREATE, QUEUE + 1));
    let created = |taking: &Taking| taking.handed.lock().last() == Some(&RGFX_CMD_BUFFER_CREATE);
    eventually(|| created(&taking));
    assert!(created(&taking), "the create never reached the host");
    publish_unrung(&rig, 0, &[command_buffer(QUEUE, 100, 1)]);
    rig.device
        .mmio_write_taking(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
    assert!(queue_events(&rig, 0).is_empty(), "answered at the doorbell");
    // The queue's thread took it and waits at the gate for the create.
    eventually(|| rig.device.shared.gate.counts().1 == 1);
    assert_eq!(
        rig.device.shared.gate.counts().1,
        1,
        "no thread waits at the gate"
    );
    taking.raised.lock().clear();
    taking.hold_creates.store(false, Ordering::SeqCst);
    assert_eq!(
        queue_events(&rig, 2),
        vec![
            (RGFX_EVT_CB_SUBMITTED, 1, 100),
            (RGFX_EVT_CB_COMPLETE, 1, 100),
        ]
    );
    assert_eq!(*taking.answered.lock(), HashMap::from([(1, true)]));
    let raised = taking.raised.lock().clone();
    assert_eq!(
        raised.first(),
        Some(&(3, Some(RING0.to_owned()))),
        "the CB_SUBMITTED is raised on the lane's thread: {raised:?}"
    );
    let carried = taking.carried.lock();
    assert_eq!(carried.len(), 1);
    assert!(
        carried[0]
            .1
            .as_deref()
            .is_some_and(|n| n.starts_with("reims-vgpu.graphics-queue-")),
        "{carried:?}"
    );
}

/// A rig over a [`TakingHost`] that offers `DOORBELL_ASKS`, which the guest takes, started, with
/// queue `queue` made, its ring asleep and its completion ring armed.
fn asking_rig(taking: &Arc<Taking>, queue: u64) -> Rig {
    taking.asks.store(true, Ordering::SeqCst);
    let mut rig = Rig::with_host(Box::new(TakingHost(Arc::clone(taking))));
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_DOORBELL_ASKS >> 32) as u32,
    );
    rig.start();
    let seqno = send_queue_create(&mut rig, queue);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    wait_queue_idle(&rig);
    rig.region()
        .atomic_u32(QUEUE_COMPLETE + 0xc0)
        .store(1, Ordering::SeqCst);
    rig
}

/// Where the guest took `DOORBELL_ASKS`, a plain doorbell write offers the host nothing on the
/// writing thread, and the queue's thread takes the buffer as it takes any; the write that holds
/// `RGFX_DOORBELL_ASKS` beside the ring's id is answered there, as every write was before.
#[test]
fn only_an_asking_doorbell_write_is_answered_at_the_doorbell() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let taking = Arc::new(Taking::default());
    taking.takes.store(true, Ordering::SeqCst);
    let rig = asking_rig(&taking, QUEUE);

    let at = publish_unrung(&rig, 0, &[command_buffer(QUEUE, 100, 1)]);
    rig.device
        .mmio_write_taking(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
    assert!(
        taking.answered.lock().is_empty(),
        "a plain doorbell's write offered the buffer"
    );
    assert_eq!(
        queue_events(&rig, 2),
        vec![
            (RGFX_EVT_CB_SUBMITTED, 1, 100),
            (RGFX_EVT_CB_COMPLETE, 1, 100),
        ],
        "the queue's thread took the buffer"
    );
    wait_queue_idle(&rig);

    wait_parked(&rig);
    publish_unrung(&rig, at, &[command_buffer(QUEUE, 101, 2)]);
    rig.device.mmio_write_taking(
        RGFX_REG_DOORBELL.into(),
        QUEUE_SUBMIT as u32 | RGFX_DOORBELL_ASKS,
    );
    assert_eq!(*taking.answered.lock(), HashMap::from([(2, true)]));
    assert_eq!(
        queue_events(&rig, 0).get(2),
        Some(&(RGFX_EVT_CB_SUBMITTED, 2, 101)),
        "the CB_SUBMITTED is posted before the asking write returns"
    );
    assert_eq!(
        queue_events(&rig, 4),
        vec![
            (RGFX_EVT_CB_SUBMITTED, 1, 100),
            (RGFX_EVT_CB_COMPLETE, 1, 100),
            (RGFX_EVT_CB_SUBMITTED, 2, 101),
            (RGFX_EVT_CB_COMPLETE, 2, 101),
        ]
    );
}

/// A guest that did not take `DOORBELL_ASKS` writes the ring's id alone for every doorbell, and
/// each write is offered to the host as before; its queues' doorbells are not routed.
#[test]
fn a_guest_without_doorbell_asks_is_answered_at_any_doorbell_and_not_routed() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let taking = Arc::new(Taking::default());
    taking.takes.store(true, Ordering::SeqCst);
    taking.asks.store(true, Ordering::SeqCst);
    let rig = taking_rig(&taking, QUEUE);
    assert!(taking.routes.lock().is_empty(), "a route was asked");

    wait_parked(&rig);
    publish_unrung(&rig, 0, &[command_buffer(QUEUE, 100, 1)]);
    rig.device
        .mmio_write_taking(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
    assert_eq!(*taking.answered.lock(), HashMap::from([(1, true)]));
}

/// Waits, [`PATIENCE`] polls at most, for queue `obj_id`'s service thread to have asked for its
/// doorbell's route and had the host's answer, taken or not: the route is its thread's, after
/// the create's answer.
#[cfg(target_os = "linux")]
fn wait_route_asked(rig: &Rig, obj_id: u64) {
    assert!(
        eventually(|| (rig.device.shared.queues.lock().by_obj.get(&obj_id))
            .is_some_and(|queue| queue.route_asked.load(Ordering::Acquire))),
        "queue {obj_id:#x}'s route was never asked for"
    );
}

/// Writes `count` to the bell `fd` as KVM's `ioeventfd` does for that many doorbell writes: an
/// eventfd's count, which one read takes whole.
#[cfg(target_os = "linux")]
fn ring_bell(fd: &wake::Doorbell, count: u64) {
    use std::os::fd::AsRawFd as _;
    let bytes = count.to_ne_bytes();
    // SAFETY: 8 bytes from a local to an eventfd the test holds a copy of.
    let wrote = unsafe { libc::write(fd.as_raw_fd(), bytes.as_ptr().cast(), bytes.len()) };
    assert_eq!(wrote, 8, "the bell took the write");
}

/// Whether the bell `fd` holds a count: false once the thread that sleeps on it took it.
#[cfg(target_os = "linux")]
fn bell_holds(fd: &wake::Doorbell) -> bool {
    use std::os::fd::AsRawFd as _;
    let mut fds = [libc::pollfd {
        fd: fd.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    }];
    // SAFETY: one pollfd; a timeout of 0 never blocks.
    unsafe { libc::poll(fds.as_mut_ptr(), 1, 0) == 1 }
}

/// Where the guest took `DOORBELL_ASKS`, the host is asked to route the queue's plain doorbell
/// into the queue's bell as the queue is made: a write the host takes there (KVM's `ioeventfd`)
/// wakes the queue's thread with nothing run on the writing thread. Writes that coalesce into one
/// wake lose nothing: the thread takes every buffer published, in order, takes the bell's whole
/// count and sleeps again. The queue's destroy drops the route.
#[cfg(target_os = "linux")]
#[test]
fn a_routed_doorbell_wakes_its_queue_which_takes_every_buffer_published() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let taking = Arc::new(Taking::default());
    taking.takes.store(true, Ordering::SeqCst);
    let mut rig = asking_rig(&taking, QUEUE);
    let route = {
        let routes = taking.routes.lock();
        assert_eq!(
            routes.iter().map(|r| (r.0, r.1)).collect::<Vec<_>>(),
            vec![(1, QUEUE_SUBMIT as u32)]
        );
        routes[0].0
    };
    assert_eq!(rig.device.shared.routes.load(Ordering::SeqCst), 1);

    // Three buffers, each one's doorbell taken by the host's route; the three writes coalesce
    // into one count, and one wake.
    publish_unrung(
        &rig,
        0,
        &[
            command_buffer(QUEUE, 100, 1),
            command_buffer(QUEUE, 101, 2),
            command_buffer(QUEUE, 102, 3),
        ],
    );
    ring_bell(&taking.routes.lock()[0].2, 3);
    assert_eq!(
        queue_events(&rig, 6),
        vec![
            (RGFX_EVT_CB_SUBMITTED, 1, 100),
            (RGFX_EVT_CB_COMPLETE, 1, 100),
            (RGFX_EVT_CB_SUBMITTED, 2, 101),
            (RGFX_EVT_CB_COMPLETE, 2, 101),
            (RGFX_EVT_CB_SUBMITTED, 3, 102),
            (RGFX_EVT_CB_COMPLETE, 3, 102),
        ]
    );
    assert!(taking.answered.lock().is_empty(), "nothing was offered");
    wait_queue_idle(&rig);
    assert!(
        eventually(|| !bell_holds(&taking.routes.lock()[0].2)),
        "the thread left the bell's count"
    );

    rig.send(object_message(RGFX_CMD_OBJECT_DESTROY, QUEUE));
    assert!(
        eventually(|| *taking.unrouted.lock() == vec![route]),
        "the destroy dropped the route"
    );
    assert_eq!(rig.device.shared.routes.load(Ordering::SeqCst), 0);
}

/// A queue made while the device routes `MAX_DOORBELL_ROUTES` queues' doorbells, and one whose
/// route the host refuses, keeps its doorbell on the device's write, which wakes its thread as
/// before; the route count is back where it was. One made below the bound is routed again.
#[cfg(target_os = "linux")]
#[test]
fn a_queue_past_the_routes_or_refused_keeps_its_doorbell_on_the_write() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let taking = Arc::new(Taking::default());
    taking.refuses_routes.store(true, Ordering::SeqCst);
    let mut rig = asking_rig(&taking, QUEUE);
    assert!(taking.routes.lock().is_empty());
    assert_eq!(rig.device.shared.routes.load(Ordering::SeqCst), 0);
    publish_unrung(&rig, 0, &[command_buffer(QUEUE, 100, 1)]);
    rig.device
        .mmio_write_taking(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
    assert_eq!(queue_events(&rig, 2).len(), 2, "the refused queue's buffer");

    // The table full: the queue made again (a create under the same id ends the old one) asks
    // for no route, and its doorbell's write still wakes it.
    taking.refuses_routes.store(false, Ordering::SeqCst);
    let shared = Arc::clone(&rig.device.shared);
    let routes = &shared.routes;
    routes.store(MAX_DOORBELL_ROUTES, Ordering::SeqCst);
    let seqno = send_queue_create(&mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    wait_route_asked(&rig, QUEUE);
    assert!(taking.routes.lock().is_empty(), "a route past the bound");
    assert_eq!(routes.load(Ordering::SeqCst), MAX_DOORBELL_ROUTES);

    // One below the bound: routed, the count at the bound again, and back down at the destroy.
    routes.store(MAX_DOORBELL_ROUTES - 1, Ordering::SeqCst);
    let seqno = send_queue_create(&mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    wait_route_asked(&rig, QUEUE);
    assert_eq!(taking.routes.lock().len(), 1);
    assert_eq!(routes.load(Ordering::SeqCst), MAX_DOORBELL_ROUTES);
    rig.send(object_message(RGFX_CMD_OBJECT_DESTROY, QUEUE));
    assert!(eventually(|| taking.unrouted.lock().len() == 1));
    assert_eq!(routes.load(Ordering::SeqCst), MAX_DOORBELL_ROUTES - 1);
}

/// A reset ends every queue and drops each one's route, on the thread that resets.
#[cfg(target_os = "linux")]
#[test]
fn a_reset_drops_the_queues_routes() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let taking = Arc::new(Taking::default());
    let rig = asking_rig(&taking, QUEUE);
    let route = taking.routes.lock()[0].0;
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(*taking.unrouted.lock(), vec![route]);
    assert_eq!(rig.device.shared.routes.load(Ordering::SeqCst), 0);
}

/// The host's lock around its calls into the device (QEMU's BQL), which its route functions
/// take: while a queue's thread waits for it inside `route_doorbell`, holding the queue's
/// `routing`, the thread that holds it reads and writes the registers, rings ring 0's and the
/// queue's doorbells and resets the device, and each call returns: the reset takes no `routing`.
/// The device calls the route functions with no lock of its own held but `routing`, and none of
/// its functions a host calls under its lock waits for a thread inside one (the module doc,
/// "Routed doorbells"). The route the queue took meanwhile goes once the lock is let go, the
/// reset having ended its queue. A deadlock ends the test process after 20 s rather than hanging
/// it.
#[cfg(target_os = "linux")]
#[test]
fn the_host_s_lock_held_around_its_calls_while_a_route_waits_for_it_holds_up_nothing() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let taking = Arc::new(Taking::default());
    taking.takes.store(true, Ordering::SeqCst);
    taking.asks.store(true, Ordering::SeqCst);
    let mut rig = Rig::with_host(Box::new(TakingHost(Arc::clone(&taking))));
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_DOORBELL_ASKS >> 32) as u32,
    );
    rig.start();
    let (done, finished) = std::sync::mpsc::channel::<()>();
    let watchdog = std::thread::Builder::new()
        .name("watchdog".to_owned())
        .spawn(move || {
            if finished.recv_timeout(Duration::from_secs(20)).is_err() {
                eprintln!("the calls under the host's lock never returned: a deadlock");
                std::process::exit(1);
            }
        })
        .expect("the watchdog starts");

    let held = taking.host_lock.lock();
    *taking.host_lock_owner.lock() = Some(std::thread::current().id());
    send_queue_create(&mut rig, QUEUE);
    assert!(
        eventually(|| taking.waiting_for_host_lock.load(Ordering::SeqCst) == 1),
        "the queue's route waits for the host's lock"
    );
    // What a host calls holding its lock, each while the route waits for it.
    assert_eq!(
        rig.device.mmio_read(RGFX_REG_STATUS.into()),
        RGFX_STATUS_DRIVER_READY
    );
    rig.device
        .mmio_write_taking(RGFX_REG_DOORBELL.into(), RGFX_CONTROL_RING_ID);
    rig.device.mmio_write_taking(
        RGFX_REG_DOORBELL.into(),
        QUEUE_SUBMIT as u32 | RGFX_DOORBELL_ASKS,
    );
    rig.device
        .mmio_write_taking(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
    rig.device.reset();
    assert_eq!(
        taking.waiting_for_host_lock.load(Ordering::SeqCst),
        1,
        "the route still waits"
    );
    *taking.host_lock_owner.lock() = None;
    drop(held);
    done.send(()).expect("the watchdog waits");
    watchdog.join().expect("the watchdog ends");

    assert!(
        eventually(|| taking.unrouted.lock().len() == 1),
        "the route the ended queue took is dropped"
    );
    assert_eq!(taking.routes.lock().len(), 1);
    assert_eq!(*taking.unrouted.lock(), vec![taking.routes.lock()[0].0]);
    assert_eq!(rig.device.shared.routes.load(Ordering::SeqCst), 0);
}

/// A guest that took `DOORBELL_ASKS` with its queue `QUEUE`'s create sent while the test holds
/// the host's lock (QEMU's BQL), so the queue's route waits for it inside `route_doorbell` on the
/// queue's own thread; the test thread is the lock's owner, as the BQL's holder is. A watchdog
/// ends the test process where the calls under the lock have not returned within 20 s: a
/// deadlock. The lock, the create's seqno, and the watchdog's word to stop.
#[cfg(target_os = "linux")]
fn routing_under_the_host_s_lock<'a>(
    taking: &'a Arc<Taking>,
    rig: &mut Rig,
    queue: u64,
) -> (
    parking_lot::MutexGuard<'a, ()>,
    u64,
    std::sync::mpsc::Sender<()>,
    std::thread::JoinHandle<()>,
) {
    let (done, finished) = std::sync::mpsc::channel::<()>();
    let watchdog = std::thread::Builder::new()
        .name("watchdog".to_owned())
        .spawn(move || {
            if finished.recv_timeout(Duration::from_secs(20)).is_err() {
                eprintln!("the calls under the host's lock never returned: a deadlock");
                std::process::exit(1);
            }
        })
        .expect("the watchdog starts");
    let held = taking.host_lock.lock();
    *taking.host_lock_owner.lock() = Some(std::thread::current().id());
    let seqno = send_queue_create(rig, queue);
    assert!(
        eventually(|| taking.waiting_for_host_lock.load(Ordering::SeqCst) == 1),
        "the queue's route waits for the host's lock"
    );
    (held, seqno, done, watchdog)
}

/// A queue's doorbell is routed on its own thread, which waits for the host's lock (QEMU's BQL)
/// inside `route_doorbell`, not on the lane that made it: the create is answered while the route
/// waits, and so is another context's control message. The route is taken once the host lets its
/// lock go.
#[cfg(target_os = "linux")]
#[test]
fn a_queue_s_create_is_answered_while_its_route_waits_for_the_host_s_lock() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let taking = Arc::new(Taking::default());
    taking.asks.store(true, Ordering::SeqCst);
    let mut rig = Rig::with_host(Box::new(TakingHost(Arc::clone(&taking))));
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_DOORBELL_ASKS >> 32) as u32,
    );
    rig.start();
    let (held, seqno, done, watchdog) = routing_under_the_host_s_lock(&taking, &mut rig, QUEUE);

    assert_eq!(
        rig.complete(),
        (seqno, RGFX_STATUS_OK),
        "the create's answer"
    );
    let close = rig.send(context_close(6));
    assert_eq!(rig.complete(), (close, RGFX_STATUS_OK), "another context's");
    assert_eq!(
        taking.waiting_for_host_lock.load(Ordering::SeqCst),
        1,
        "the route still waits"
    );
    assert!(taking.routes.lock().is_empty());
    *taking.host_lock_owner.lock() = None;
    drop(held);
    done.send(()).expect("the watchdog waits");
    watchdog.join().expect("the watchdog ends");

    assert!(
        eventually(|| taking.routes.lock().len() == 1),
        "the route is taken"
    );
    assert_eq!(rig.device.shared.routes.load(Ordering::SeqCst), 1);
}

/// The plain doorbells the device's write takes for a queue before its thread has the host's
/// answer to its route are counted, and the host is told them with the answer
/// ([`Host::queue_routed`]): a walk reads from them how long each queue ran unrouted. A write that
/// asks, which no route takes, is not counted.
#[cfg(target_os = "linux")]
#[test]
fn a_queue_s_doorbells_before_its_route_are_told_to_the_host_with_the_route() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let taking = Arc::new(Taking::default());
    taking.asks.store(true, Ordering::SeqCst);
    let mut rig = Rig::with_host(Box::new(TakingHost(Arc::clone(&taking))));
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_DOORBELL_ASKS >> 32) as u32,
    );
    rig.start();
    let (held, seqno, done, watchdog) = routing_under_the_host_s_lock(&taking, &mut rig, QUEUE);
    assert_eq!(
        rig.complete(),
        (seqno, RGFX_STATUS_OK),
        "the create's answer"
    );
    for _ in 0..3 {
        rig.device
            .mmio_write(RGFX_REG_DOORBELL.into(), QUEUE_SUBMIT as u32);
    }
    rig.device.mmio_write(
        RGFX_REG_DOORBELL.into(),
        QUEUE_SUBMIT as u32 | RGFX_DOORBELL_ASKS,
    );
    assert!(
        taking.routed_told.lock().is_empty(),
        "nothing is told while the route waits"
    );
    *taking.host_lock_owner.lock() = None;
    drop(held);
    done.send(()).expect("the watchdog waits");
    watchdog.join().expect("the watchdog ends");

    assert!(
        eventually(|| !taking.routed_told.lock().is_empty()),
        "the route is told"
    );
    assert_eq!(*taking.routed_told.lock(), [(true, 3)]);
}

/// A queue destroyed while its thread's route waits for the host's lock: the destroy's lane waits
/// for that route, and the route goes before the lane's job ends, so before the context's next
/// message, which may make a queue over the same ring: that queue gets every write of its own.
/// The lane waits for the host's lock through the queue's route alone.
#[cfg(target_os = "linux")]
#[test]
fn a_queue_destroyed_while_its_route_waits_loses_the_route_within_the_destroy() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let taking = Arc::new(Taking::default());
    taking.asks.store(true, Ordering::SeqCst);
    let mut rig = Rig::with_host(Box::new(TakingHost(Arc::clone(&taking))));
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_DOORBELL_ASKS >> 32) as u32,
    );
    rig.start();
    let (held, seqno, done, watchdog) = routing_under_the_host_s_lock(&taking, &mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));

    rig.send(object_message(RGFX_CMD_OBJECT_DESTROY, QUEUE));
    assert!(
        eventually(|| !(rig.device.shared.queues.lock().by_obj).contains_key(&QUEUE)),
        "the destroy began"
    );
    assert!(rig.quiet_for(100));
    assert!(
        !rig.device.shared.lanes.idle(),
        "the destroy waits for the route under way"
    );
    *taking.host_lock_owner.lock() = None;
    drop(held);
    done.send(()).expect("the watchdog waits");
    watchdog.join().expect("the watchdog ends");

    rig.lanes_done();
    let routes: Vec<u64> = taking.routes.lock().iter().map(|r| r.0).collect();
    assert_eq!(routes.len(), 1, "the route landed");
    assert_eq!(
        *taking.unrouted.lock(),
        routes,
        "and went within the destroy's job"
    );
    assert_eq!(rig.device.shared.routes.load(Ordering::SeqCst), 0);
}

/// A reset while a queue's thread waits for the host's lock inside `route_doorbell` ends the
/// queue on the thread that holds the lock, which drops no route the queue has yet to take. The
/// route lands once the lock goes, with the guest's queue made again over the same ring: until
/// the queue's thread drops it, a doorbell of the ring (KVM's write) reaches the ended queue's
/// bell, and none is lost: the drop wakes the ring's new queue, which takes the buffer.
#[cfg(target_os = "linux")]
#[test]
fn a_route_that_lands_after_a_reset_loses_no_doorbell_of_the_ring_s_new_queue() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let taking = Arc::new(Taking::default());
    taking.takes.store(true, Ordering::SeqCst);
    taking.asks.store(true, Ordering::SeqCst);
    let mut rig = Rig::with_host(Box::new(TakingHost(Arc::clone(&taking))));
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_DOORBELL_ASKS >> 32) as u32,
    );
    rig.start();
    let (held, seqno, done, watchdog) = routing_under_the_host_s_lock(&taking, &mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));

    // The reset, on the thread that holds the host's lock, as QEMU's runs under the BQL; then
    // the guest starts the device again and makes its queue over the same ring, zeroed.
    rig.device.reset();
    for ring in [QUEUE_SUBMIT, QUEUE_COMPLETE] {
        rig.region()
            .write(ring, &[0; RGFX_RING_HEADER_SIZE as usize]);
    }
    (rig.produced, rig.consumed, rig.seqno) = (0, 0, 0);
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_DOORBELL_ASKS >> 32) as u32,
    );
    rig.start();
    let seqno = send_queue_create(&mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));

    // The lock let go: the ended queue's route lands, and its drop is held, the route still
    // taken; the new queue's lands too, and its thread sleeps.
    taking.hold_unroutes.store(true, Ordering::SeqCst);
    *taking.host_lock_owner.lock() = None;
    drop(held);
    done.send(()).expect("the watchdog waits");
    watchdog.join().expect("the watchdog ends");
    assert!(
        eventually(|| taking.unroutes_held.load(Ordering::SeqCst) == 1),
        "the ended queue's route landed, and its drop waits"
    );
    assert!(eventually(|| taking.routes.lock().len() == 2));
    wait_queue_idle(&rig);
    rig.region()
        .atomic_u32(QUEUE_COMPLETE + 0xc0)
        .store(1, Ordering::SeqCst);

    // A buffer of the new queue, its doorbell taken by the ended queue's route (route 1).
    publish_unrung(&rig, 0, &[command_buffer(QUEUE, 100, 1)]);
    let old = (taking.routes.lock().iter())
        .find(|r| r.0 == 1)
        .map(|r| wake::duplicate(wake::raw(&r.2)).expect("the bell is open"))
        .expect("the ended queue's route");
    ring_bell(&old, 1);
    taking.hold_unroutes.store(false, Ordering::SeqCst);
    assert!(
        eventually(|| taking.unrouted.lock().contains(&1)),
        "the ended queue's route went"
    );
    assert_eq!(
        queue_events(&rig, 2),
        vec![
            (RGFX_EVT_CB_SUBMITTED, 1, 100),
            (RGFX_EVT_CB_COMPLETE, 1, 100),
        ],
        "the new queue took the buffer its doorbell rang for"
    );
    // The ended queue's route may have replaced the new queue's at the host before its drop: the
    // new queue's route is asked for again (route 3), and the host holds it.
    let again = (QUEUE_SUBMIT as u32, DoorbellAt::Register, 3);
    assert!(
        eventually(|| *taking.live.lock() == [again]),
        "the ring's new queue holds a route at the host"
    );
    assert_eq!(rig.device.shared.routes.load(Ordering::SeqCst), 1);
}

/// A quiesce the host calls under its lock (QEMU's migration notifier, under the BQL) while a
/// queue's thread waits for that lock inside `route_doorbell` waits for no lane: the create was
/// answered, and the quiesce stops the device. Once the host lets its lock go the route is
/// taken, and the queue's thread sleeps with the device quiesced.
#[cfg(target_os = "linux")]
#[test]
fn a_quiesce_while_a_queue_s_route_waits_for_the_host_s_lock_stops_the_device() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let taking = Arc::new(Taking::default());
    taking.asks.store(true, Ordering::SeqCst);
    let mut rig = Rig::with_host(Box::new(TakingHost(Arc::clone(&taking))));
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_DOORBELL_ASKS >> 32) as u32,
    );
    rig.start();
    let (held, seqno, done, watchdog) = routing_under_the_host_s_lock(&taking, &mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));

    assert_eq!(rig.device.quiesce(), Ok(()));
    assert!(rig.device.is_quiesced());
    assert_eq!(taking.waiting_for_host_lock.load(Ordering::SeqCst), 1);
    *taking.host_lock_owner.lock() = None;
    drop(held);
    done.send(()).expect("the watchdog waits");
    watchdog.join().expect("the watchdog ends");

    assert!(eventually(|| taking.routes.lock().len() == 1));
    assert!(rig.device.is_quiesced());
    rig.device.unquiesce();
    assert!(!rig.device.is_quiesced());
}

/// A reset that comes while a queue's thread waits for the host's lock inside `route_doorbell`
/// waits for no lane, and neither does a quiesce the host calls under that lock after it: the
/// device stops. Once the host lets its lock go the ended queue's route lands and goes.
#[cfg(target_os = "linux")]
#[test]
fn a_quiesce_after_a_reset_while_a_queue_s_route_waits_stops_the_device() {
    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let taking = Arc::new(Taking::default());
    taking.asks.store(true, Ordering::SeqCst);
    let mut rig = Rig::with_host(Box::new(TakingHost(Arc::clone(&taking))));
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_DOORBELL_ASKS >> 32) as u32,
    );
    rig.start();
    let (held, _, done, watchdog) = routing_under_the_host_s_lock(&taking, &mut rig, QUEUE);
    rig.device.reset();

    assert_eq!(rig.device.quiesce(), Ok(()));
    assert!(rig.device.is_quiesced());
    *taking.host_lock_owner.lock() = None;
    drop(held);
    done.send(()).expect("the watchdog waits");
    watchdog.join().expect("the watchdog ends");

    assert!(
        eventually(|| taking.unrouted.lock().len() == 1),
        "the route the ended queue took is dropped"
    );
    assert_eq!(*taking.unrouted.lock(), vec![taking.routes.lock()[0].0]);
    assert_eq!(rig.device.shared.routes.load(Ordering::SeqCst), 0);
    rig.device.unquiesce();
}

/// Gives answers of seqnos from 1 on, as the host's threads give them, until the control
/// completion ring has no room for one, and two more: how many it gave.
fn answers_past_the_ring_s_room(rig: &Rig) -> u64 {
    let shared = &rig.device.shared;
    let epoch = shared.epoch.load(Ordering::SeqCst);
    let mut given = 0;
    let mut give = || {
        given += 1;
        shared.post_unwaiting(&crate::control::complete(given, RGFX_STATUS_OK), epoch);
    };
    while !shared.control_handing.load(Ordering::SeqCst) {
        give();
    }
    give();
    give();
    given
}

/// The device's quiesce, on a thread of its own: its answer, or `None` where it had not ended in
/// 10 s, when the guest empties the control completion ring so that it ends.
fn quiesce_in_time(rig: &Rig) -> Option<Result<(), QuiesceRefused>> {
    std::thread::scope(|scope| {
        let quiesce = scope.spawn(|| rig.device.quiesce());
        let ended = (0..10_000).any(|_| {
            std::thread::sleep(Duration::from_millis(1));
            quiesce.is_finished()
        });
        while !quiesce.is_finished() {
            let count = |at: u64| rig.region().atomic_u64(RGFX_CONTROL_COMPLETE_OFFSET + at);
            count(0x40).store(count(0).load(Ordering::SeqCst), Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(1));
        }
        let answer = quiesce.join().unwrap();
        ended.then_some(answer)
    })
}

/// A quiesce while an answer waits for room on the full control completion ring, on the control
/// thread, is refused at its bound: the answer would else reach the ring after the host wrote its
/// page. The device goes on, and the guest gets every answer in its order, each once; then a
/// quiesce stops the device, with the ring as the snapshot counts it
#[test]
fn a_quiesce_with_an_answer_waiting_for_room_is_refused_and_none_is_lost() {
    const WITHIN: Duration = Duration::from_millis(200);
    let mut rig = Rig::new();
    rig.start();
    *rig.device.shared.quiesce_within.lock() = WITHIN;
    let given = answers_past_the_ring_s_room(&rig);
    let refused = Err(QuiesceRefused { within: WITHIN });
    assert_eq!(quiesce_in_time(&rig), Some(refused));
    assert!(!rig.device.is_quiesced());
    for seqno in 1..=given {
        assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    }
    assert!(rig.quiet_for(100), "an answer posted twice");
    rig.device.set_quiesce_within(QUIESCE_WITHIN);
    assert_eq!(rig.device.quiesce(), Ok(()));
    let snap = rig.device.export_snapshot();
    assert_eq!(snap.control_completion_count, rig.consumed);
    rig.device.unquiesce();
}

/// A second quiesce of a stopped device, a save's, with answers given since that found no room,
/// is refused at its bound and leaves the device stopped: its own thread, which posts them, waits
/// for no guest. Once the device goes on the guest gets every answer in its order, each once
#[test]
fn a_quiesce_of_a_stopped_device_waits_for_no_room_past_its_bound() {
    const WITHIN: Duration = Duration::from_millis(200);
    let mut rig = Rig::new();
    rig.start();
    assert_eq!(rig.device.quiesce(), Ok(()));
    *rig.device.shared.quiesce_within.lock() = WITHIN;
    let given = answers_past_the_ring_s_room(&rig);
    let refused = Err(QuiesceRefused { within: WITHIN });
    assert_eq!(quiesce_in_time(&rig), Some(refused));
    assert!(rig.device.is_quiesced());
    rig.device.unquiesce();
    for seqno in 1..=given {
        assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    }
    assert!(rig.quiet_for(100), "an answer posted twice");
}

/// `mmio_write_taking` writes every register but `DOORBELL` as `mmio_write` does.
#[test]
fn a_taking_write_starts_and_resets_as_a_plain_one() {
    let rig = Rig::new();
    rig.device
        .mmio_write_taking(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    assert_eq!(
        rig.device.mmio_read(RGFX_REG_STATUS.into()),
        RGFX_STATUS_DRIVER_READY
    );
    rig.device
        .mmio_write_taking(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(
        rig.device.mmio_read(RGFX_REG_STATUS.into()),
        RGFX_STATUS_RESET
    );
}

/// The guest's times of its command buffers (`guest_times.rs`).
mod guest_times;
/// A command buffer's thread carries out the creates and destroys it waits for (`help.rs`).
mod help;
/// A fuzz of ring 0's lanes (`lanes_fuzz.rs`).
mod lanes_fuzz;
/// The doorbell pages: a page wakes only its context's rings (`pages.rs`).
mod pages;
/// The wire round trip with a fake peer (`peer.rs`).
mod peer;
/// Ring 0's threads: kept through a steady load's pauses, gone after a burst (`threads.rs`).
mod threads;

// ---------------------------------------------------------------------------------------------
// Ring 0's lanes (`device::lanes`): what crosses contexts waits for the lanes it reads.

/// What an [`OrderHost`] records, in the order it carries each out: a Metal message's type, a
/// present (`PRESENT_SURFACE`), a block's release (`BLOCK_RELEASE`), pages (`SURFACE_PAGES`) and
/// download (`SURFACE_DOWNLOAD`), and a context's close (`CONTEXT_CLOSE`), each with the count of
/// the control completion ring's records published as it began; and its gates, open.
#[derive(Default)]
struct OrderSeen {
    order: Arc<Mutex<Vec<(u32, u64)>>>,
    gate: Arc<AtomicBool>,
    /// While shut, a `SURFACE_PAGES` the host carries out waits.
    pages: Arc<AtomicBool>,
    named: Arc<Mutex<Vec<u64>>>,
    region: Arc<OnceLock<Arc<Region>>>,
    /// While set, the host carries a download out where the control thread offers it
    /// ([`Host::try_surface_download`]); else it leaves each to the block's lane.
    here: Arc<AtomicBool>,
    /// The thread each download was carried out on, in order.
    downloaded_on: Arc<Mutex<Vec<Option<String>>>>,
    /// While set, the host has carried out a download offered on a doorbell's thread already
    /// ([`Host::surface_downloaded`]); else it leaves each to the control thread.
    at_doorbell: Arc<AtomicBool>,
    /// While set, a download the control thread offers waits there, the thread awake.
    hold_here: Arc<AtomicBool>,
    offered: Arc<Mutex<Option<Vec<CompleteAnswer>>>>,
}

impl OrderSeen {
    fn new() -> OrderSeen {
        let seen = OrderSeen::default();
        seen.gate.store(true, Ordering::SeqCst);
        seen.pages.store(true, Ordering::SeqCst);
        seen
    }

    /// A rig over an [`OrderHost`] of these, started.
    fn rig(&self) -> Rig {
        let rig = self.rig_of_displays(1);
        rig.start();
        rig
    }

    /// [`Self::rig`], of a device of `count` displays, not started yet.
    fn rig_of_displays(&self, count: usize) -> Rig {
        let host = OrderHost {
            order: Arc::clone(&self.order),
            gate: Arc::clone(&self.gate),
            pages: Arc::clone(&self.pages),
            named: Arc::clone(&self.named),
            region: Arc::clone(&self.region),
            here: Arc::clone(&self.here),
            downloaded_on: Arc::clone(&self.downloaded_on),
            at_doorbell: Arc::clone(&self.at_doorbell),
            offered: Arc::clone(&self.offered),
            hold_here: Arc::clone(&self.hold_here),
        };
        let rig = Rig::with_displays(Box::new(host), Lanes::default(), count);
        let _ = self.region.set(Arc::clone(&rig.device.shared.region));
        rig
    }

    /// The types carried out so far, and the resets told ([`RESET_TOLD`]), with no held create's
    /// end ([`HELD_ENDED`]).
    fn types(&self) -> Vec<u32> {
        (self.order.lock().iter())
            .map(|&(t, _)| t)
            .filter(|&t| t != HELD_ENDED)
            .collect()
    }

    /// Waits, [`PATIENCE`] polls at most, for `type` to be carried out `n` times.
    fn wait_for(&self, r#type: u32, n: usize) {
        if eventually(|| self.types().iter().filter(|&&t| t == r#type).count() >= n) {
            return;
        }
        panic!(
            "type {:#x} was not carried out {n} times: {:x?}",
            r#type,
            self.types()
        );
    }

    /// Shuts the gate, sends `context`'s buffer create the host then holds, and waits for the host
    /// to hold it: the context's lane is in it.
    fn hold(&self, rig: &mut Rig, context: u32) {
        self.gate.store(false, Ordering::SeqCst);
        let held = self.types().len();
        rig.send(object_message(
            RGFX_CMD_BUFFER_CREATE,
            (u64::from(context) << RGFX_CONTEXT_OBJ_ID_SHIFT) | 0xfff,
        ));
        assert!(
            eventually(|| self.types().len() > held),
            "the create was not carried out"
        );
    }

    /// Opens the gate.
    fn release(&self) {
        self.gate.store(true, Ordering::SeqCst);
    }

    /// How many times `type` was carried out so far.
    fn count(&self, r#type: u32) -> usize {
        self.types().iter().filter(|&&t| t == r#type).count()
    }

    /// Shuts the pages' gate, sends `context`'s `SURFACE_PAGES` of `block` the host then holds,
    /// and waits for the host to hold it: the block's lane is in it. Its seqno.
    fn hold_pages(&self, rig: &mut Rig, context: u32, block: u64) -> u64 {
        self.pages.store(false, Ordering::SeqCst);
        let held = self.count(RGFX_CMD_SURFACE_PAGES);
        let seqno = rig.send(surface_pages_message(
            context,
            block,
            RGFX_SURFACE_PAGES_CACHED,
        ));
        self.wait_for(RGFX_CMD_SURFACE_PAGES, held + 1);
        seqno
    }

    /// Opens the pages' gate.
    fn release_pages(&self) {
        self.pages.store(true, Ordering::SeqCst);
    }
}

/// A host that records what it carries out ([`OrderSeen`]), holds a `BUFFER_CREATE` while its gate
/// is shut, answers a render pipeline's create, a present, a release and a close at once, and
/// names an IOSurface by the objects `named` holds.
struct OrderHost {
    order: Arc<Mutex<Vec<(u32, u64)>>>,
    gate: Arc<AtomicBool>,
    pages: Arc<AtomicBool>,
    named: Arc<Mutex<Vec<u64>>>,
    region: Arc<OnceLock<Arc<Region>>>,
    here: Arc<AtomicBool>,
    downloaded_on: Arc<Mutex<Vec<Option<String>>>>,
    at_doorbell: Arc<AtomicBool>,
    hold_here: Arc<AtomicBool>,
    offered: Arc<Mutex<Option<Vec<CompleteAnswer>>>>,
}

/// What an [`OrderHost`] records as a held `BUFFER_CREATE` ends.
const HELD_ENDED: u32 = u32::MAX - 1;

impl OrderHost {
    fn record(&self, r#type: u32) {
        let published = self.region.get().map_or(0, |region| {
            region
                .atomic_u64(RGFX_CONTROL_COMPLETE_OFFSET)
                .load(Ordering::SeqCst)
        });
        self.order.lock().push((r#type, published));
    }
}

impl OrderSeen {
    fn accept_private_pages(&self) {
        *self.offered.lock() = Some(Vec::new());
    }

    fn offered_answer(&self) -> CompleteAnswer {
        assert!(eventually(|| self
            .offered
            .lock()
            .as_ref()
            .is_some_and(|v| !v.is_empty())));
        self.offered.lock().as_mut().unwrap().remove(0)
    }
}

impl Host for OrderHost {
    fn try_hand_off_pages(
        &self,
        pages: &RgfxSurfacePages,
        runs: Vec<RgfxPageRun>,
        answer: CompleteAnswer,
    ) -> bool {
        let mut offered = self.offered.lock();
        let Some(answers) = offered.as_mut() else {
            return false;
        };
        assert_eq!(pages.run_count as usize, runs.len());
        assert_eq!(pages.length, runs.iter().map(|run| run.length).sum::<u64>());
        answers.push(answer);
        true
    }

    fn raise_interrupt(&self, _vector: u32) {}
    fn context_closed(&self, _context: u32, answer: CompleteAnswer) {
        self.record(RGFX_CMD_CONTEXT_CLOSE);
        answer.answer(RGFX_STATUS_OK);
    }
    fn block_released(&self, _release: &RgfxBlockRelease, answer: CompleteAnswer) {
        self.record(RGFX_CMD_BLOCK_RELEASE);
        answer.answer(RGFX_STATUS_OK);
    }
    fn surface_pages(
        &self,
        _pages: &RgfxSurfacePages,
        _runs: Vec<RgfxPageRun>,
        _flags: u32,
        _layout: Option<RgfxSurfacePagesLayout>,
        answer: CompleteAnswer,
    ) {
        self.record(RGFX_CMD_SURFACE_PAGES);
        while !self.pages.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        answer.answer(RGFX_STATUS_OK);
    }
    fn surface_download(&self, _block_offset: u64, answer: CompleteAnswer) {
        self.record(RGFX_CMD_SURFACE_DOWNLOAD);
        let thread = thread_name();
        self.downloaded_on.lock().push(thread);
        answer.answer(RGFX_STATUS_OK);
    }
    fn try_surface_download(
        &self,
        block_offset: u64,
        answer: CompleteAnswer,
    ) -> Result<(), CompleteAnswer> {
        if !self.here.load(Ordering::SeqCst) {
            return Err(answer);
        }
        while self.hold_here.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        self.surface_download(block_offset, answer);
        Ok(())
    }
    fn surface_downloaded(&self, _block_offset: u64) -> bool {
        if !self.at_doorbell.load(Ordering::SeqCst) {
            return false;
        }
        self.record(RGFX_CMD_SURFACE_DOWNLOAD);
        let thread = std::thread::current().name().map(str::to_owned);
        self.downloaded_on.lock().push(thread);
        true
    }
    fn present_surface(
        &self,
        _display: u32,
        _iosurface_id: u32,
        _generation: Option<u64>,
        answer: PresentAnswer,
    ) {
        self.record(RGFX_CMD_PRESENT_SURFACE);
        answer.answer(RGFX_STATUS_OK);
    }
    fn surface_textures(&self, _iosurface_id: u32) -> Vec<u64> {
        self.named.lock().clone()
    }
    fn metal_message(&self, completion: &CompletionPoster, message: &[u8]) {
        let (header, _) = RgfxMsgHeader::read_from_prefix(message).unwrap();
        self.record(header.r#type);
        match header.r#type {
            RGFX_CMD_BUFFER_CREATE => {
                while !self.gate.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                self.record(HELD_ENDED);
            }
            RGFX_CMD_RENDER_PIPELINE_CREATE => {
                let mut reflection = RgfxPipelineReflection::new_zeroed();
                reflection.header = RgfxMsgHeader::of(
                    RGFX_EVT_PIPELINE_REFLECTION,
                    size_of::<RgfxPipelineReflection>(),
                    header.seqno,
                );
                completion.post(reflection.as_bytes());
            }
            _ => {}
        }
    }
    fn device_reset(&self) {
        self.record(RESET_TOLD);
    }
}

/// A `TEXTURE_FROM_IOSURFACE` of texture `obj_id` over plane `plane` of IOSurface `iosurface_id`.
fn texture_from_iosurface(obj_id: u64, iosurface_id: u32, plane: u32) -> Vec<u8> {
    let mut m = RgfxTextureFromIOSurface::new_zeroed();
    m.header.r#type = RGFX_CMD_TEXTURE_FROM_IOSURFACE;
    m.obj_id = obj_id;
    m.iosurface_id = iosurface_id;
    m.plane = plane;
    m.as_bytes().to_vec()
}

/// A `PRESENT_SURFACE` of IOSurface `iosurface_id` on display 0.
fn present(iosurface_id: u32) -> Vec<u8> {
    let mut m = RgfxPresentSurface::new_zeroed();
    m.header.r#type = RGFX_CMD_PRESENT_SURFACE;
    m.iosurface_id = iosurface_id;
    m.as_bytes().to_vec()
}

/// A `RESOURCE_ID_SMALL_CHUNK` of chunk `chunk` for `context`.
fn id_chunk(context: u32, chunk: u32) -> Vec<u8> {
    RgfxResourceIdChunk {
        header: RgfxMsgHeader::of(RGFX_CMD_RESOURCE_ID_SMALL_CHUNK, 0, 0),
        context,
        chunk,
    }
    .as_bytes()
    .to_vec()
}

/// A `SURFACE_PAGES` of `block` for `context`, listing no runs, with `flags`.
fn surface_pages_message(context: u32, block: u64, flags: u32) -> Vec<u8> {
    let mut bytes = RgfxSurfacePages {
        header: RgfxMsgHeader::of(RGFX_CMD_SURFACE_PAGES, 0, 0),
        context,
        run_count: 0,
        block_offset: block,
        block_size: 0x1000,
        runs_offset: block,
        length: 0,
    }
    .as_bytes()
    .to_vec();
    bytes.extend_from_slice(
        RgfxSurfacePagesCache {
            flags,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    bytes
}

/// A `SURFACE_DOWNLOAD` of `block`.
fn download_message(block: u64) -> Vec<u8> {
    RgfxSurfaceDownload {
        header: RgfxMsgHeader::of(RGFX_CMD_SURFACE_DOWNLOAD, 0, 0),
        block_offset: block,
    }
    .as_bytes()
    .to_vec()
}

/// A make of `type` over `block` (`BUFFER_OVER_PAGES` or `BUFFER_OVER_SURFACE_PAGES`) of object
/// `obj_id`.
fn over_block(r#type: u32, obj_id: u64, block: u64) -> Vec<u8> {
    let header = RgfxMsgHeader::of(r#type, 0, 0);
    match r#type {
        RGFX_CMD_BUFFER_OVER_PAGES => RgfxBufferOverPages {
            header,
            obj_id,
            block_offset: block,
            block_size: 0x1000,
            ..Default::default()
        }
        .as_bytes()
        .to_vec(),
        RGFX_CMD_BUFFER_OVER_SURFACE_PAGES => RgfxBufferOverSurfacePages {
            header,
            obj_id,
            block_offset: block,
            block_size: 0x1000,
            ..Default::default()
        }
        .as_bytes()
        .to_vec(),
        _ => panic!("no make over a block of type {type:#x}"),
    }
}

/// Waits 50 ms, the time a message not held up takes many times over.
fn settle() {
    std::thread::sleep(Duration::from_millis(50));
}

/// A present of a surface waits for another context's `TEXTURE_FROM_IOSURFACE` of the surface's
/// plane 0 published before it, which a lane is still behind: the host shows the newest live
/// texture over the surface, and refuses a present of a surface it holds none over.
#[test]
fn a_present_waits_for_another_context_s_texture_over_its_surface() {
    const A: u32 = 6;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    seen.hold(&mut rig, A);
    rig.send(texture_from_iosurface(
        (6 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1,
        7,
        0,
    ));
    rig.send(present(7));
    settle();
    assert_eq!(
        seen.types(),
        [RGFX_CMD_BUFFER_CREATE],
        "the present overtook the texture"
    );
    seen.release();
    seen.wait_for(RGFX_CMD_PRESENT_SURFACE, 1);
    assert_eq!(
        seen.types(),
        [
            RGFX_CMD_BUFFER_CREATE,
            RGFX_CMD_TEXTURE_FROM_IOSURFACE,
            RGFX_CMD_PRESENT_SURFACE
        ]
    );
}

/// A present of a surface waits for another context's destroy of a texture the host names the
/// surface by, and for the close of a context that holds one, each published before it.
#[test]
fn a_present_waits_for_a_destroy_or_a_close_of_a_texture_over_its_surface() {
    const A: u32 = 6;
    const TEXTURE: u64 = (6 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    for gone in [
        object_message(RGFX_CMD_OBJECT_DESTROY, TEXTURE),
        context_close(A),
    ] {
        let r#type = u32::from_le_bytes(gone[0..4].try_into().unwrap());
        let seen = OrderSeen::new();
        seen.named.lock().push(TEXTURE);
        let mut rig = seen.rig();
        seen.hold(&mut rig, A);
        rig.send(gone);
        rig.send(present(7));
        settle();
        assert_eq!(
            seen.types(),
            [RGFX_CMD_BUFFER_CREATE],
            "the present overtook type {type:#x}"
        );
        seen.release();
        seen.wait_for(RGFX_CMD_PRESENT_SURFACE, 1);
        assert_eq!(
            seen.types(),
            [RGFX_CMD_BUFFER_CREATE, r#type, RGFX_CMD_PRESENT_SURFACE]
        );
    }
}

/// A present waits for no message that leaves its surface's textures as they are: a destroy of
/// an object the host does not name the surface by, a texture over another surface or another
/// plane, another context's close, or a create; it is carried out while those wait.
#[test]
fn a_present_waits_for_no_message_that_leaves_its_surface_s_textures() {
    const A: u32 = 6;
    const B: u32 = 5;
    let seen = OrderSeen::new();
    seen.named
        .lock()
        .push((u64::from(B) << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1);
    let mut rig = seen.rig();
    seen.hold(&mut rig, A);
    let obj = |n: u64| (u64::from(A) << RGFX_CONTEXT_OBJ_ID_SHIFT) | n;
    rig.send(object_message(RGFX_CMD_OBJECT_DESTROY, obj(2)));
    rig.send(texture_from_iosurface(obj(3), 8, 0));
    rig.send(texture_from_iosurface(obj(4), 7, 1));
    rig.send(context_close(A));
    rig.send(present(7));
    seen.wait_for(RGFX_CMD_PRESENT_SURFACE, 1);
    assert_eq!(
        seen.types(),
        [RGFX_CMD_BUFFER_CREATE, RGFX_CMD_PRESENT_SURFACE]
    );
    seen.release();
}

/// The release of a block shared with other contexts waits for each other holder's messages
/// published before it (its destroy of an object over the block, its unshare): the host refuses a
/// release while an object of any context lies in the block.
#[test]
fn a_shared_block_s_release_waits_for_its_other_holders() {
    const A: u32 = 6;
    const B: u32 = 5;
    const SURFACE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    rig.send(block_message(RGFX_CMD_BLOCK_SHARE, A, SURFACE, 0x1000));
    rig.send(block_message(RGFX_CMD_BLOCK_SHARE, B, SURFACE, 0x1000));
    seen.hold(&mut rig, A);
    rig.send(object_message(
        RGFX_CMD_OBJECT_DESTROY,
        (u64::from(A) << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1,
    ));
    rig.send(block_message(RGFX_CMD_BLOCK_UNSHARE, A, SURFACE, 0x1000));
    let seqno = rig.send(block_message(RGFX_CMD_BLOCK_RELEASE, B, SURFACE, 0x1000));
    settle();
    assert_eq!(
        seen.types(),
        [RGFX_CMD_BUFFER_CREATE],
        "the release overtook its other holder's messages"
    );
    seen.release();
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    assert_eq!(
        seen.types(),
        [
            RGFX_CMD_BUFFER_CREATE,
            RGFX_CMD_OBJECT_DESTROY,
            RGFX_CMD_BLOCK_RELEASE
        ]
    );
}

/// A load keeps who held each shared block: its release after the load waits for its other
/// holders' messages published before it, as before the save.
#[test]
fn a_shared_block_s_release_waits_for_its_other_holders_after_a_load() {
    const A: u32 = 6;
    const B: u32 = 5;
    const SURFACE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    let mut saver = OrderSeen::new().rig();
    saver.send(block_message(RGFX_CMD_BLOCK_SHARE, A, SURFACE, 0x1000));
    saver.send(block_message(RGFX_CMD_BLOCK_SHARE, B, SURFACE, 0x1000));
    saver.device.quiesce().unwrap();
    let snap = saver.device.export_snapshot();

    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    rig.device.quiesce().unwrap();
    load_guest(&saver, &mut rig);
    assert_eq!(rig.device.import_snapshot(&snap), Ok(()));
    rig.device.unquiesce();
    seen.hold(&mut rig, A);
    rig.send(object_message(
        RGFX_CMD_OBJECT_DESTROY,
        (u64::from(A) << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1,
    ));
    let release = rig.send(block_message(RGFX_CMD_BLOCK_RELEASE, B, SURFACE, 0x1000));
    settle();
    assert_eq!(
        seen.types(),
        [RGFX_CMD_BUFFER_CREATE],
        "the release overtook its other holder's messages"
    );
    seen.release();
    assert_eq!(rig.complete(), (release, RGFX_STATUS_OK));
}

/// A lane that stands behind another is said in the log while it does, with the lane it waits for
/// and the command that one carries out, and once more at its end; and so is a queue whose command
/// buffer stands behind its context's lane.
#[test]
fn a_lane_and_a_queue_that_stand_are_said_in_the_log() {
    const A: u32 = 6;
    const B: u32 = 5;
    const SURFACE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    // Asserted on only once the lanes go on, as a rig with one held never ends.
    let said = |site: &str, n: usize| {
        eventually(|| crate::open_wait::lines(site).len() >= n);
        crate::open_wait::lines(site)
    };
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    rig.send(block_message(RGFX_CMD_BLOCK_SHARE, A, SURFACE, 0x1000));
    rig.send(block_message(RGFX_CMD_BLOCK_SHARE, B, SURFACE, 0x1000));
    seen.hold(&mut rig, A);
    rig.send(block_message(RGFX_CMD_BLOCK_UNSHARE, A, SURFACE, 0x1000));
    let release = rig.send(block_message(RGFX_CMD_BLOCK_RELEASE, B, SURFACE, 0x1000));
    let what = format!(
        "block {SURFACE:#x}'s lane, at a command of type {RGFX_CMD_BLOCK_RELEASE:#x}, waits for \
         context {A}'s lane, which carries out a command of type {RGFX_CMD_BUFFER_CREATE:#x}"
    );
    let open = said("ring-0 lane", 1);
    seen.release();
    assert_eq!(rig.complete(), (release, RGFX_STATUS_OK));
    assert!(open.len() == 1 && open[0].contains(&what), "{open:?}");
    let ended = said("ring-0 lane", 2);
    assert_eq!(ended.len(), 2, "{ended:?}");
    assert!(ended[1].starts_with("a wait ended after "), "{ended:?}");
    assert!(ended[1].ends_with(&what), "{ended:?}");

    const QUEUE: u64 = (5 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    let seen = QueueTestSeen::new();
    let mut rig = Rig::with_host(seen.host());
    rig.start();
    let seqno = send_queue_create(&mut rig, QUEUE);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    wait_queue_idle(&rig);
    seen.gate.store(false, Ordering::SeqCst);
    rig.send(object_message(RGFX_CMD_BUFFER_CREATE, QUEUE + 1));
    seen.wait("the buffer create never reached the host", |seen| {
        seen.handed.lock().last() == Some(&RGFX_CMD_BUFFER_CREATE)
    });
    publish_command_buffer(&rig, QUEUE, 100, 1, true);
    let open = said("queue's gate", 1);
    seen.gate.store(true, Ordering::SeqCst);
    let done = first_queue_completion(&rig).expect("the command buffer never ran");
    assert_eq!(done.cb_obj_id, 100);
    assert_eq!(open.len(), 1, "{open:?}");
    assert!(
        open[0].contains(&format!(
            "context 5's queue {QUEUE:#x} waits, on ring 0, for context 5's lane, which carries \
             out a command of type {RGFX_CMD_BUFFER_CREATE:#x}"
        )),
        "{open:?}"
    );
}

/// The release of a shared block whose other holder's lane is behind a slow message holds up none
/// of its own context's later messages, nor its command buffers: an app stuck in a pipeline's
/// compile let the block go, WindowServer releases it last, and WindowServer's next create is
/// answered. The release still comes after everything both posted before it, and its context's
/// close after the release.
#[test]
fn a_context_goes_on_while_its_shared_block_s_release_waits_for_another_holder() {
    const A: u32 = 6;
    const B: u32 = 5;
    const SURFACE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    let obj = |context: u32, n: u64| (u64::from(context) << RGFX_CONTEXT_OBJ_ID_SHIFT) | n;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    rig.send(block_message(RGFX_CMD_BLOCK_SHARE, A, SURFACE, 0x1000));
    rig.send(block_message(RGFX_CMD_BLOCK_SHARE, B, SURFACE, 0x1000));
    seen.hold(&mut rig, A);
    rig.send(object_message(RGFX_CMD_OBJECT_DESTROY, obj(A, 1)));
    rig.send(block_message(RGFX_CMD_BLOCK_UNSHARE, A, SURFACE, 0x1000));
    let release = rig.send(block_message(RGFX_CMD_BLOCK_RELEASE, B, SURFACE, 0x1000));
    let create = rig.send(object_message(RGFX_CMD_RENDER_PIPELINE_CREATE, obj(B, 2)));
    let answer = rig.event().expect("the release held up its context");
    let (header, _) = RgfxMsgHeader::read_from_prefix(&answer).unwrap();
    assert_eq!(
        (header.r#type, header.seqno),
        (RGFX_EVT_PIPELINE_REFLECTION, create)
    );
    assert!(
        eventually(|| rig.device.shared.lanes.through(B, create)),
        "the release held up its context's command buffers"
    );
    let close = rig.send(context_close(B));
    settle();
    assert_eq!(
        seen.types(),
        [RGFX_CMD_BUFFER_CREATE, RGFX_CMD_RENDER_PIPELINE_CREATE],
        "the release overtook its other holder's messages, or the close the release"
    );
    seen.release();
    assert_eq!(rig.complete(), (release, RGFX_STATUS_OK));
    assert_eq!(rig.complete(), (close, RGFX_STATUS_OK));
    assert_eq!(
        seen.types()[2..],
        [
            RGFX_CMD_OBJECT_DESTROY,
            RGFX_CMD_BLOCK_RELEASE,
            RGFX_CMD_CONTEXT_CLOSE
        ]
    );
}

/// The release of a block only its context held waits for no other context.
#[test]
fn an_unshared_block_s_release_waits_for_no_other_context() {
    const A: u32 = 6;
    const B: u32 = 5;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    rig.send(block_message(RGFX_CMD_BLOCK_GRANT, B, BLOCK, 0x1000));
    seen.hold(&mut rig, A);
    let seqno = rig.send(block_message(RGFX_CMD_BLOCK_RELEASE, B, BLOCK, 0x1000));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    assert_eq!(
        seen.types(),
        [RGFX_CMD_BUFFER_CREATE, RGFX_CMD_BLOCK_RELEASE]
    );
    seen.release();
}

/// A grant of the scanout's span waits for the messages published before it of the context it takes
/// the span from, so the last one published holds it, as WindowServer's contexts are granted it in
/// turn.
#[test]
fn a_scanout_grant_waits_for_the_context_it_takes_the_span_from() {
    const A: u32 = 6;
    const B: u32 = 5;
    const SCANOUT: u64 = RGFX_ALLOCATIONS_OFFSET;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    seen.hold(&mut rig, A);
    rig.send(block_message(RGFX_CMD_BLOCK_GRANT, A, SCANOUT, 0x1000));
    rig.send(block_message(RGFX_CMD_BLOCK_GRANT, B, SCANOUT, 0x1000));
    settle();
    assert!(
        !rig.region().held_by(B, SCANOUT, 0x1000),
        "the later grant overtook the earlier one"
    );
    seen.release();
    rig.lanes_done();
    assert!(rig.region().held_by(B, SCANOUT, 0x1000));
    assert!(!rig.region().held_by(A, SCANOUT, 0x1000));
}

/// A grant of the scanout's span is carried out while a context that held none of it is behind a
/// slow message: a new WindowServer draws while an app is stuck in a pipeline's compile.
#[test]
fn a_scanout_grant_waits_for_no_context_that_held_none_of_it() {
    const APP: u32 = 7;
    const A: u32 = 6;
    const B: u32 = 5;
    const SCANOUT: u64 = RGFX_ALLOCATIONS_OFFSET;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    seen.hold(&mut rig, APP);
    rig.send(block_message(RGFX_CMD_BLOCK_GRANT, A, SCANOUT, 0x1000));
    rig.send(block_message(RGFX_CMD_BLOCK_GRANT, B, SCANOUT, 0x1000));
    assert!(
        eventually(|| rig.region().held_by(B, SCANOUT, 0x1000)),
        "the grant waited for a context that held none of the span"
    );
    seen.release();
    rig.lanes_done();
}

/// A resource id chunk granted to a context after another held it waits for that context's close
/// published before it: until the close is carried out, the host may still hold textures at the
/// chunk's ids.
#[test]
fn a_chunk_waits_for_the_close_of_the_context_that_held_it() {
    const A: u32 = 6;
    const B: u32 = 5;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    rig.send(id_chunk(A, 3));
    seen.wait_for(RGFX_CMD_RESOURCE_ID_SMALL_CHUNK, 1);
    seen.hold(&mut rig, A);
    let held = seen.types();
    rig.send(context_close(A));
    rig.send(id_chunk(B, 3));
    settle();
    assert_eq!(seen.types(), held, "the grant overtook the close");
    seen.release();
    seen.wait_for(RGFX_CMD_RESOURCE_ID_SMALL_CHUNK, 2);
    assert_eq!(
        seen.types()[held.len()..],
        [RGFX_CMD_CONTEXT_CLOSE, RGFX_CMD_RESOURCE_ID_SMALL_CHUNK]
    );
}

/// A new context's first messages are carried out and answered while another context's close waits
/// behind that context's slow message, whichever of them has the higher number: the kext gives
/// nothing of a closed context to another before the close is answered, so a process that ends in
/// a long compile holds up none started after it.
#[test]
fn a_new_context_s_first_message_waits_for_no_close() {
    const A: u32 = 6;
    let obj = |context: u32| u64::from(context) << RGFX_CONTEXT_OBJ_ID_SHIFT;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    seen.hold(&mut rig, A);
    let held = seen.types();
    let close = rig.send(context_close(A));
    for new in [8, 5] {
        rig.send(id_chunk(new, new));
        let create = rig.send(object_message(RGFX_CMD_RENDER_PIPELINE_CREATE, obj(new)));
        let answer = rig.event().expect("a new context waited for the close");
        let (header, _) = RgfxMsgHeader::read_from_prefix(&answer).unwrap();
        assert_eq!(
            (header.r#type, header.seqno),
            (RGFX_EVT_PIPELINE_REFLECTION, create)
        );
    }
    let new = [
        RGFX_CMD_RESOURCE_ID_SMALL_CHUNK,
        RGFX_CMD_RENDER_PIPELINE_CREATE,
    ];
    assert_eq!(seen.types()[held.len()..], [new, new].concat());
    seen.release();
    assert_eq!(rig.complete(), (close, RGFX_STATUS_OK));
}

/// A context's synchronous create is answered while another context's create is carried out, and
/// before its own context's later messages are: its lane posts the answer before it takes the
/// next.
#[test]
fn a_sync_create_is_answered_before_its_context_s_later_messages_are_carried_out() {
    const A: u32 = 6;
    const B: u32 = 5;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    seen.hold(&mut rig, A);
    let obj = |n: u64| (u64::from(B) << RGFX_CONTEXT_OBJ_ID_SHIFT) | n;
    let seqno = rig.send(object_message(RGFX_CMD_RENDER_PIPELINE_CREATE, obj(1)));
    rig.send(object_message(RGFX_CMD_EVENT_CREATE, obj(2)));
    let answer = rig.event().expect("the create was answered");
    let (header, _) = RgfxMsgHeader::read_from_prefix(&answer).unwrap();
    assert_eq!(
        (header.r#type, header.seqno),
        (RGFX_EVT_PIPELINE_REFLECTION, seqno)
    );
    seen.wait_for(RGFX_CMD_EVENT_CREATE, 1);
    let order = seen.order.lock().clone();
    assert_eq!(
        order.iter().map(|&(t, _)| t).collect::<Vec<_>>(),
        [
            RGFX_CMD_BUFFER_CREATE,
            RGFX_CMD_RENDER_PIPELINE_CREATE,
            RGFX_CMD_EVENT_CREATE
        ]
    );
    assert!(
        order[2].1 > order[1].1,
        "the event's create was carried out before the pipeline's answer was posted"
    );
    seen.release();
}

/// Answers of two contexts' messages come in the order each context's are carried out, not ring
/// 0's: the kext matches each answer by its seqno.
#[test]
fn a_context_s_answer_comes_before_one_published_ahead_of_it_by_another_context() {
    const A: u32 = 6;
    const B: u32 = 5;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    seen.hold(&mut rig, A);
    let first = rig.send(object_message(
        RGFX_CMD_RENDER_PIPELINE_CREATE,
        (u64::from(A) << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1,
    ));
    let second = rig.send(object_message(
        RGFX_CMD_RENDER_PIPELINE_CREATE,
        (u64::from(B) << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1,
    ));
    let seqno = |bytes: Vec<u8>| RgfxMsgHeader::read_from_prefix(&bytes).unwrap().0.seqno;
    assert_eq!(seqno(rig.event().expect("B's answer")), second);
    seen.release();
    assert_eq!(seqno(rig.event().expect("A's answer")), first);
}

/// A surface's pages the kext hands over from another process's CPU lock, for a maker that has
/// closed, and the download the lock posts right after them without waiting for their answer, are
/// carried out in that order on the block's lane, while the maker's lane is still behind a held
/// message and its close.
#[test]
fn a_closed_maker_s_pages_then_a_download_go_in_order_past_its_held_lane() {
    const MAKER: u32 = 6;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    seen.hold(&mut rig, MAKER);
    let close = rig.send(context_close(MAKER));
    // A flag the lanes do not read rides along, as the kext's hand-over of put-off pages carries
    // one.
    seen.pages.store(false, Ordering::SeqCst);
    let pages = rig.send(surface_pages_message(
        MAKER,
        BLOCK,
        RGFX_SURFACE_PAGES_CACHED | (1 << 7),
    ));
    let download = rig.send(download_message(BLOCK));
    seen.wait_for(RGFX_CMD_SURFACE_PAGES, 1);
    settle();
    assert_eq!(
        seen.types(),
        [RGFX_CMD_BUFFER_CREATE, RGFX_CMD_SURFACE_PAGES],
        "the download overtook the pages"
    );
    seen.release_pages();
    assert_eq!(rig.complete(), (pages, RGFX_STATUS_OK));
    assert_eq!(rig.complete(), (download, RGFX_STATUS_OK));
    assert_eq!(
        seen.types(),
        [
            RGFX_CMD_BUFFER_CREATE,
            RGFX_CMD_SURFACE_PAGES,
            RGFX_CMD_SURFACE_DOWNLOAD
        ],
        "the maker's lane is still behind its held message"
    );
    seen.release();
    assert_eq!(rig.complete(), (close, RGFX_STATUS_OK));
    assert_eq!(seen.count(RGFX_CMD_CONTEXT_CLOSE), 1);
}

/// Waits, [`PATIENCE`] polls at most, for the lane of the block at `block` to have nothing left to
/// carry out: a message answered inside the host's call is still running there until the call
/// returns.
fn wait_block_lane_idle(rig: &Rig, block: u64) {
    assert!(
        eventually(|| rig.device.shared.lanes.lane_idle(Key::Block(block))),
        "the block's lane did not go idle"
    );
}

/// A download of a block whose lane has nothing left to carry out is offered to the host on the
/// control thread, which carries it out there where the host takes it, and on the block's lane
/// where the host leaves it
#[test]
fn a_download_of_a_block_whose_lane_is_idle_is_carried_out_on_the_control_thread() {
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    let seen = OrderSeen::new();
    seen.here.store(true, Ordering::SeqCst);
    let mut rig = seen.rig();
    let pages = rig.send(surface_pages_message(5, BLOCK, RGFX_SURFACE_PAGES_CACHED));
    assert_eq!(rig.complete(), (pages, RGFX_STATUS_OK));
    wait_block_lane_idle(&rig, BLOCK);
    let download = rig.send(download_message(BLOCK));
    assert_eq!(rig.complete(), (download, RGFX_STATUS_OK));
    seen.here.store(false, Ordering::SeqCst);
    let download = rig.send(download_message(BLOCK));
    assert_eq!(rig.complete(), (download, RGFX_STATUS_OK));
    assert_eq!(
        *seen.downloaded_on.lock(),
        [
            Some("reims-vgpu.graphics-control".to_owned()),
            Some(RING0.to_owned())
        ]
    );
}

/// A download of a block whose lane is still carrying out the block's `SURFACE_PAGES` goes to
/// the lane, behind them, though the host would carry it out on the control thread; a download
/// of another block, whose lane is idle, is carried out there meanwhile
#[test]
fn a_download_behind_its_block_s_pages_on_the_lane_is_carried_out_after_them_there() {
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    const OTHER: u64 = BLOCK + 0x10_0000;
    let seen = OrderSeen::new();
    seen.here.store(true, Ordering::SeqCst);
    let mut rig = seen.rig();
    let pages = seen.hold_pages(&mut rig, 5, BLOCK);
    let behind = rig.send(download_message(BLOCK));
    let other = rig.send(download_message(OTHER));
    seen.wait_for(RGFX_CMD_SURFACE_DOWNLOAD, 1);
    settle();
    assert_eq!(
        seen.types(),
        [RGFX_CMD_SURFACE_PAGES, RGFX_CMD_SURFACE_DOWNLOAD],
        "the other block's download alone"
    );
    seen.release_pages();
    let answers = [rig.complete(), rig.complete(), rig.complete()];
    let mut answered: Vec<u64> = answers.iter().map(|&(seqno, _)| seqno).collect();
    answered.sort_unstable();
    assert_eq!(answered, [pages, behind, other]);
    assert!(answers.iter().all(|&(_, status)| status == RGFX_STATUS_OK));
    assert_eq!(
        seen.types(),
        [
            RGFX_CMD_SURFACE_PAGES,
            RGFX_CMD_SURFACE_DOWNLOAD,
            RGFX_CMD_SURFACE_DOWNLOAD
        ]
    );
    assert_eq!(
        *seen.downloaded_on.lock(),
        [
            Some("reims-vgpu.graphics-control".to_owned()),
            Some(RING0.to_owned())
        ],
        "the other block's on the control thread, then this block's on its lane"
    );
}

/// Waits, [`PATIENCE`] polls at most, for the control thread to sleep with nothing in flight
/// (`Submit::asleep`) and no wake pending ([`Device::control_parked`]): it takes no lock a
/// doorbell's thread tries until it is woken. `asleep` alone is set before the thread's look at
/// its wake, which may find one pending and wake it at once, its ring then held.
fn wait_control_parked(rig: &Rig) {
    assert!(
        eventually(|| rig.device.shared.submit.lock().asleep && rig.device.control_parked()),
        "the control thread did not go to sleep"
    );
}

/// Waits, [`PATIENCE`] polls at most, for the control thread to sleep with nothing in flight
/// (`Submit::asleep`) and every thread of the device's to be parked ([`Device::parked`]): until
/// the test rings, none takes a message published after this, or a lock a doorbell's thread
/// tries, so the doorbell's thread takes the message and finds each lock free. What a test saw
/// before comes before its thread lets go: a lane's thread posts its answer, then takes the
/// lanes' lock twice more before it waits for a lane ([`Lanes::parked`]), and the control thread
/// sets `asleep`, and a queue's thread `consumer_idle`, before its look at its wake, which may
/// find one pending and have it take the ring again. Under load, a message published as soon as
/// the test saw those was taken by its ring's thread, or the write found a lock held.
fn wait_parked(rig: &Rig) {
    assert!(
        eventually(|| rig.device.shared.submit.lock().asleep && rig.device.parked()),
        "the device's threads did not park"
    );
}

/// Publishes `command` on the control ring, its seqno the next, without a doorbell: the seqno.
fn publish_next(rig: &mut Rig, mut command: Vec<u8>) -> u64 {
    rig.seqno += 1;
    command[8..16].copy_from_slice(&rig.seqno.to_le_bytes());
    set_size_of(&mut command);
    rig.publish(&command);
    rig.seqno
}

/// Whether the control completion ring holds a record the guest has not taken.
fn answer_waiting(rig: &Rig) -> bool {
    rig.region()
        .atomic_u64(RGFX_CONTROL_COMPLETE_OFFSET)
        .load(Ordering::SeqCst)
        != rig.consumed
}

/// A ring-0 doorbell write through `mmio_write_taking` answers a download at the ring's head on
/// the writing thread, where the host has carried it out already and the control thread sleeps:
/// its `COMPLETE` is on the completion ring before the write returns, and ring 0's count moves
/// past it, so the control thread takes the message after it next, in order;
/// a plain `mmio_write` of the doorbell leaves it to the control thread
#[test]
fn a_landed_download_is_answered_on_its_doorbell_s_thread() {
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    let seen = OrderSeen::new();
    seen.at_doorbell.store(true, Ordering::SeqCst);
    let mut rig = seen.rig();
    let pages = rig.send(surface_pages_message(5, BLOCK, RGFX_SURFACE_PAGES_CACHED));
    assert_eq!(rig.complete(), (pages, RGFX_STATUS_OK));
    wait_block_lane_idle(&rig, BLOCK);
    wait_parked(&rig);
    let download = publish_next(&mut rig, download_message(BLOCK));
    rig.device
        .mmio_write_taking(RGFX_REG_DOORBELL.into(), RGFX_CONTROL_RING_ID);
    assert!(answer_waiting(&rig), "no answer when the write returned");
    assert_eq!(rig.complete(), (download, RGFX_STATUS_OK));
    assert_eq!(*seen.downloaded_on.lock(), [thread_name()]);
    let through = rig
        .region()
        .atomic_u64(RGFX_CONTROL_SUBMIT_OFFSET + 0x40)
        .load(Ordering::SeqCst);
    assert_eq!(through, rig.produced, "ring 0's count is past the download");
    // The next message goes to the control thread, in order, and so does a download rung by the
    // plain write.
    let present = rig.send(present(0));
    assert_eq!(rig.complete(), (present, RGFX_STATUS_OK));
    wait_parked(&rig);
    let plain = publish_next(&mut rig, download_message(BLOCK));
    rig.device
        .mmio_write(RGFX_REG_DOORBELL.into(), RGFX_CONTROL_RING_ID);
    assert_eq!(rig.complete(), (plain, RGFX_STATUS_OK));
    assert_eq!(seen.count(RGFX_CMD_SURFACE_DOWNLOAD), 2);
    assert_ne!(seen.downloaded_on.lock()[1], thread_name());
}

/// A ring-0 doorbell's thread takes no download the control thread must take: one the host has
/// not carried out yet goes to the control thread; so does one behind another message at the
/// ring's head; and one published while the control thread is awake, carrying out a download it
/// was offered, waits for it, though the host would answer it at the doorbell
#[test]
fn a_doorbell_s_thread_leaves_a_download_the_control_thread_must_take() {
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    let seen = OrderSeen::new();
    seen.here.store(true, Ordering::SeqCst);
    let mut rig = seen.rig();
    let control = Some("reims-vgpu.graphics-control".to_owned());

    // Not carried out yet.
    wait_parked(&rig);
    let first = publish_next(&mut rig, download_message(BLOCK));
    rig.device
        .mmio_write_taking(RGFX_REG_DOORBELL.into(), RGFX_CONTROL_RING_ID);
    assert_eq!(rig.complete(), (first, RGFX_STATUS_OK));
    assert_eq!(*seen.downloaded_on.lock(), std::slice::from_ref(&control));

    // Behind a present at the head.
    seen.at_doorbell.store(true, Ordering::SeqCst);
    wait_parked(&rig);
    let shown = publish_next(&mut rig, present(0));
    let behind = publish_next(&mut rig, download_message(BLOCK));
    rig.device
        .mmio_write_taking(RGFX_REG_DOORBELL.into(), RGFX_CONTROL_RING_ID);
    let answers = [rig.complete(), rig.complete()];
    assert!(answers.contains(&(shown, RGFX_STATUS_OK)), "{answers:?}");
    assert!(answers.contains(&(behind, RGFX_STATUS_OK)), "{answers:?}");
    assert_eq!(seen.downloaded_on.lock().last(), Some(&control));

    // The control thread awake in a download it was offered: the next waits for it.
    seen.at_doorbell.store(false, Ordering::SeqCst);
    seen.hold_here.store(true, Ordering::SeqCst);
    wait_parked(&rig);
    let held = rig.send(download_message(BLOCK));
    eventually(|| !rig.device.shared.submit.lock().asleep);
    settle();
    seen.at_doorbell.store(true, Ordering::SeqCst);
    let next = publish_next(&mut rig, download_message(BLOCK));
    rig.device
        .mmio_write_taking(RGFX_REG_DOORBELL.into(), RGFX_CONTROL_RING_ID);
    assert!(
        !answer_waiting(&rig),
        "answered while the control thread held one before it"
    );
    seen.hold_here.store(false, Ordering::SeqCst);
    assert_eq!(rig.complete(), (held, RGFX_STATUS_OK));
    assert_eq!(rig.complete(), (next, RGFX_STATUS_OK));
    let on = seen.downloaded_on.lock();
    assert_eq!(on[on.len() - 2..], [control.clone(), control]);
}

/// Each message that reads what a block's lane makes of the block waits for the lane through its
/// position, whichever context posts it: a buffer over a pages block, a buffer over a surface's
/// pages, a download and a release. A message of another context's, or one over another block, goes
/// meanwhile.
#[test]
fn what_reads_a_block_s_pages_waits_for_the_block_s_lane() {
    const MAKER: u32 = 6;
    const OTHER: u32 = 4;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    const ELSEWHERE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x30_0000;
    let obj = |context: u32, n: u64| (u64::from(context) << RGFX_CONTEXT_OBJ_ID_SHIFT) | n;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    seen.hold_pages(&mut rig, MAKER, BLOCK);
    // Each on a context's lane of its own, so none waits behind another.
    let kinds = [
        RGFX_CMD_BUFFER_OVER_PAGES,
        RGFX_CMD_BUFFER_OVER_SURFACE_PAGES,
    ];
    for (n, &kind) in kinds.iter().enumerate() {
        rig.send(over_block(kind, obj(10 + n as u32, 1), BLOCK));
    }
    let release = rig.send(block_message(RGFX_CMD_BLOCK_RELEASE, 13, BLOCK, 0x1000));
    let download = rig.send(download_message(BLOCK));
    rig.send(over_block(
        RGFX_CMD_BUFFER_OVER_PAGES,
        obj(OTHER, 1),
        ELSEWHERE,
    ));
    rig.send(object_message(RGFX_CMD_EVENT_CREATE, obj(OTHER, 2)));
    seen.wait_for(RGFX_CMD_EVENT_CREATE, 1);
    settle();
    assert_eq!(
        seen.types(),
        [
            RGFX_CMD_SURFACE_PAGES,
            RGFX_CMD_BUFFER_OVER_PAGES,
            RGFX_CMD_EVENT_CREATE
        ],
        "a message that reads the block went before its pages, or another waited"
    );
    seen.release_pages();
    let mut answered: Vec<(u64, u32)> = (0..3).map(|_| rig.complete()).collect();
    answered.sort_unstable();
    assert_eq!(
        answered,
        [
            (1, RGFX_STATUS_OK),
            (release, RGFX_STATUS_OK),
            (download, RGFX_STATUS_OK)
        ]
    );
    rig.lanes_done();
    let types = seen.types();
    let pages_done = types
        .iter()
        .position(|&t| t == RGFX_CMD_EVENT_CREATE)
        .unwrap();
    let mut after: Vec<u32> = types[pages_done + 1..].to_vec();
    after.sort_unstable();
    let mut want = vec![
        RGFX_CMD_BUFFER_OVER_PAGES,
        RGFX_CMD_BUFFER_OVER_SURFACE_PAGES,
        RGFX_CMD_BLOCK_RELEASE,
        RGFX_CMD_SURFACE_DOWNLOAD,
    ];
    want.sort_unstable();
    assert_eq!(after, want);
}

/// A context's later messages wait for its `SURFACE_PAGES` on the block's lane, as when they
/// shared the context's lane; another context's do not.
#[test]
fn a_context_s_later_messages_wait_for_its_pages_on_the_block_s_lane() {
    const MAKER: u32 = 6;
    const OTHER: u32 = 4;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    let obj = |context: u32, n: u64| (u64::from(context) << RGFX_CONTEXT_OBJ_ID_SHIFT) | n;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    seen.hold_pages(&mut rig, MAKER, BLOCK);
    rig.send(object_message(RGFX_CMD_SAMPLER_CREATE, obj(MAKER, 1)));
    rig.send(object_message(RGFX_CMD_EVENT_CREATE, obj(OTHER, 1)));
    seen.wait_for(RGFX_CMD_EVENT_CREATE, 1);
    settle();
    assert_eq!(
        seen.types(),
        [RGFX_CMD_SURFACE_PAGES, RGFX_CMD_EVENT_CREATE],
        "the maker's later message went before its pages"
    );
    seen.release_pages();
    seen.wait_for(RGFX_CMD_SAMPLER_CREATE, 1);
    assert_eq!(
        seen.types(),
        [
            RGFX_CMD_SURFACE_PAGES,
            RGFX_CMD_EVENT_CREATE,
            RGFX_CMD_SAMPLER_CREATE
        ]
    );
}

/// A lane behind a block's held pages is woken once, by their carrying out: never by the jobs other
/// processes' lanes finish meanwhile, which move nothing it waits for.
#[test]
fn a_lane_behind_a_block_s_pages_is_woken_only_by_their_carrying_out() {
    const MAKER: u32 = 6;
    const OTHER: u32 = 4;
    const OTHERS: usize = 20;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    let obj = |context: u32, n: u64| (u64::from(context) << RGFX_CONTEXT_OBJ_ID_SHIFT) | n;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    seen.hold_pages(&mut rig, MAKER, BLOCK);
    rig.send(object_message(RGFX_CMD_SAMPLER_CREATE, obj(MAKER, 1)));
    let lanes = Arc::clone(&rig.device.shared.lanes);
    let blocked = || lanes.blocked(Key::Context(MAKER));
    eventually(|| blocked().0);
    let (waits, before) = blocked();
    assert!(waits, "the maker's lane never waited for its pages");
    for n in 0..OTHERS as u64 {
        rig.send(object_message(RGFX_CMD_EVENT_CREATE, obj(OTHER, n + 1)));
    }
    seen.wait_for(RGFX_CMD_EVENT_CREATE, OTHERS);
    settle();
    assert_eq!(
        blocked(),
        (true, before),
        "another process's {OTHERS} jobs woke the lane behind the pages"
    );
    seen.release_pages();
    seen.wait_for(RGFX_CMD_SAMPLER_CREATE, 1);
    assert_eq!(blocked(), (false, before + 1));
}

/// A block's `SURFACE_PAGES` waits for its context's messages published before it that name the
/// block, which its context's lane is still behind; not for one over another block, nor for the
/// lane's other messages.
#[test]
fn a_block_s_pages_wait_for_what_their_context_made_over_the_block_before() {
    const MAKER: u32 = 6;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    const ELSEWHERE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x30_0000;
    let obj = |n: u64| (u64::from(MAKER) << RGFX_CONTEXT_OBJ_ID_SHIFT) | n;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    seen.hold(&mut rig, MAKER);
    rig.send(over_block(RGFX_CMD_BUFFER_OVER_PAGES, obj(1), BLOCK));
    let pages = rig.send(surface_pages_message(
        MAKER,
        BLOCK,
        RGFX_SURFACE_PAGES_PRIVATE,
    ));
    let elsewhere = rig.send(surface_pages_message(
        MAKER,
        ELSEWHERE,
        RGFX_SURFACE_PAGES_PRIVATE,
    ));
    assert_eq!(rig.complete(), (elsewhere, RGFX_STATUS_OK));
    settle();
    assert_eq!(
        seen.types(),
        [RGFX_CMD_BUFFER_CREATE, RGFX_CMD_SURFACE_PAGES],
        "the block's pages went before what was made over the block"
    );
    seen.release();
    assert_eq!(rig.complete(), (pages, RGFX_STATUS_OK));
    assert_eq!(
        seen.types(),
        [
            RGFX_CMD_BUFFER_CREATE,
            RGFX_CMD_SURFACE_PAGES,
            RGFX_CMD_BUFFER_OVER_PAGES,
            RGFX_CMD_SURFACE_PAGES
        ]
    );
}

/// A `SURFACE_PAGES` of `block`, of 0x2000 bytes, for `context`, with `flags`, listing `runs`,
/// which it writes into the block's second page in `rig`'s region.
fn pages_over(rig: &Rig, context: u32, block: u64, runs: &[RgfxPageRun], flags: u32) -> Vec<u8> {
    rig.region().write(block + 0x1000, runs.as_bytes());
    let mut bytes = surface_pages_message(context, block, flags);
    let mut pages = RgfxSurfacePages::read_from_prefix(&bytes).unwrap().0;
    pages.run_count = runs.len() as u32;
    pages.block_size = 0x2000;
    pages.runs_offset = block + 0x1000;
    pages.length = runs.iter().map(|run| run.length).sum();
    bytes[..size_of::<RgfxSurfacePages>()].copy_from_slice(pages.as_bytes());
    bytes
}

fn private_pages_offer(rig: &Rig, context: u32, block: u64, physical: u64) -> Vec<u8> {
    pages_over(
        rig,
        context,
        block,
        &[RgfxPageRun {
            address: physical,
            length: 0x1000,
        }],
        RGFX_SURFACE_PAGES_PRIVATE,
    )
}

/// A command taken before the lanes ended may still arrive at hand(). It must
/// not bypass next()'s end check by going directly to the surface worker.
#[test]
fn small_pages_offer_skips_a_late_hand_after_the_lanes_end() {
    const BASE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    let seen = OrderSeen::new();
    let rig = seen.rig();
    seen.accept_private_pages();
    let bytes = private_pages_offer(&rig, 6, BASE, 0x8000);
    let header = RgfxMsgHeader::read_from_prefix(&bytes).unwrap().0;
    let shared = &rig.device.shared;
    let epoch = shared.epoch.load(Ordering::Acquire);
    shared.lanes.end();
    shared.hand(Key::Block(BASE), Message { header, bytes }, 1, epoch);
    assert!(seen.offered.lock().as_ref().unwrap().is_empty());
    assert!(shared.lanes.idle());
}

/// The lanes lock was dropped for the offer. A reset or the device's end in
/// that gap must not call the host, even with valid runs and a willing worker.
#[test]
fn small_pages_offer_checks_the_epoch_and_device_end_after_unlock() {
    const BASE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    let seen = OrderSeen::new();
    let rig = seen.rig();
    seen.accept_private_pages();
    let bytes = private_pages_offer(&rig, 6, BASE, 0x8000);
    let pages = RgfxSurfacePages::read_from_prefix(&bytes).unwrap().0;
    let shared = &rig.device.shared;
    let epoch = shared.epoch.load(Ordering::Acquire);
    assert!(!shared.offer_pages(pages, epoch.wrapping_sub(1)));
    shared.end();
    assert!(!shared.offer_pages(pages, epoch));
    assert!(seen.offered.lock().as_ref().unwrap().is_empty());
}

#[test]
fn small_pages_offer_keeps_the_context_and_block_dependencies() {
    const A: u32 = 6;
    const BASE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    seen.accept_private_pages();
    seen.hold(&mut rig, A);
    let object = (u64::from(A) << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1;
    rig.send(over_block(RGFX_CMD_BUFFER_OVER_PAGES, object, BASE));
    let blocked = rig.send(private_pages_offer(&rig, A, BASE, 0x8000));
    let independent = rig.send(private_pages_offer(&rig, A, BASE + 0x4000, 0x9000));
    // If the blocked offer incorrectly ran first, its seqno would be returned.
    let answer = seen.offered_answer();
    assert!(rig.event_now().is_none());
    answer.answer(RGFX_STATUS_REFUSED);
    let first = rig.complete();
    seen.release();
    assert_eq!(first, (independent, RGFX_STATUS_REFUSED));
    assert_eq!(rig.complete(), (blocked, RGFX_STATUS_OK));
    assert_eq!(seen.count(RGFX_CMD_SURFACE_PAGES), 1);
    let held = seen.hold_pages(&mut rig, A, BASE);
    let behind = rig.send(private_pages_offer(&rig, A, BASE, 0x8000));
    let free = rig.send(private_pages_offer(&rig, A, BASE + 0x8000, 0xa000));
    seen.offered_answer().answer(RGFX_STATUS_OK);
    let next = rig.complete();
    seen.release_pages();
    assert_eq!(next, (free, RGFX_STATUS_OK));
    assert_eq!(rig.complete(), (held, RGFX_STATUS_OK));
    assert_eq!(rig.complete(), (behind, RGFX_STATUS_OK));
}

#[test]
fn small_pages_offer_cannot_bypass_release_of_overlapping_cached_pages() {
    const BASE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    seen.accept_private_pages();
    let old = rig.send(pages_over(
        &rig,
        6,
        BASE,
        &[RgfxPageRun {
            address: 0x9000,
            length: 0x2000,
        }],
        RGFX_SURFACE_PAGES_CACHED,
    ));
    assert_eq!(rig.complete(), (old, RGFX_STATUS_OK));
    seen.hold(&mut rig, 6);
    let release = rig.send(block_message(RGFX_CMD_BLOCK_RELEASE, 6, BASE, 0x2000));
    let blocked = rig.send(private_pages_offer(&rig, 5, BASE + 0x4000, 0xa000));
    let free = rig.send(private_pages_offer(&rig, 5, BASE + 0x8000, 0xb000));
    seen.offered_answer().answer(RGFX_STATUS_OK);
    let first = rig.complete();
    seen.release();
    assert_eq!(first, (free, RGFX_STATUS_OK));
    let mut rest = [rig.complete(), rig.complete()];
    rest.sort_unstable();
    assert_eq!(rest, [(release, RGFX_STATUS_OK), (blocked, RGFX_STATUS_OK)]);
    let seen = seen.types();
    assert_eq!(
        seen.iter()
            .filter(|&&t| t == RGFX_CMD_SURFACE_PAGES)
            .count(),
        2
    );
}

#[test]
fn small_pages_offer_falls_back_once_and_drops_an_answer_after_reset() {
    const BASE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    let fallback = rig.send(private_pages_offer(&rig, 6, BASE, 0x8000));
    assert_eq!(rig.complete(), (fallback, RGFX_STATUS_OK));
    rig.lanes_done();
    seen.accept_private_pages();
    let mut malformed = private_pages_offer(&rig, 6, BASE, 0x8000);
    let mut head = RgfxSurfacePages::read_from_prefix(&malformed).unwrap().0;
    head.runs_offset = BASE + 0x1ff8;
    malformed[..size_of::<RgfxSurfacePages>()].copy_from_slice(head.as_bytes());
    let bad = rig.send(malformed);
    assert_eq!(rig.complete(), (bad, RGFX_STATUS_INVALID_ARGUMENT));
    let long = rig.send(pages_over(
        &rig,
        6,
        BASE,
        &[RgfxPageRun {
            address: 0x9000,
            length: 0x11000,
        }],
        RGFX_SURFACE_PAGES_PRIVATE,
    ));
    assert_eq!(rig.complete(), (long, RGFX_STATUS_OK));
    rig.lanes_done();
    assert_eq!(seen.count(RGFX_CMD_SURFACE_PAGES), 2);
    rig.send(private_pages_offer(&rig, 6, BASE, 0x8000));
    let stale = seen.offered_answer();
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    seen.wait_for(RESET_TOLD, 1);
    (rig.produced, rig.consumed, rig.seqno) = (0, 0, 0);
    rig.start();
    stale.answer(RGFX_STATUS_OK);
    let current = rig.send(private_pages_offer(&rig, 6, BASE, 0x8000));
    seen.offered_answer().answer(RGFX_STATUS_REFUSED);
    assert_eq!(rig.complete(), (current, RGFX_STATUS_REFUSED));
    assert!(rig.event_now().is_none());
}

/// A block's `SURFACE_PAGES` waits for a cached block's `BLOCK_RELEASE` published before it over
/// a page of its own, which its context's lane is still behind, whichever context's lane it is:
/// the release copies the cache into the pages, and the kext makes a surface's new block over
/// them once it has waited 10 s for the release's answer. Not for the release of a block over
/// other pages, nor of one never described cached, which copies nothing.
#[test]
fn a_block_s_pages_wait_for_a_cached_block_s_release_over_their_pages() {
    const OWNER: u32 = 6;
    const MAKER: u32 = 5;
    const OLD: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    const PLAIN: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x30_0000;
    const NEW: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x40_0000;
    const ELSEWHERE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x50_0000;
    let run = |address: u64, length: u64| RgfxPageRun { address, length };
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    let old_runs = [run(0x10_0000, 0x2000), run(0x20_0000, 0x1000)];
    let old = rig.send(pages_over(
        &rig,
        OWNER,
        OLD,
        &old_runs,
        RGFX_SURFACE_PAGES_CACHED,
    ));
    assert_eq!(rig.complete(), (old, RGFX_STATUS_OK));
    let plain = rig.send(pages_over(&rig, OWNER, PLAIN, &[run(0x30_0000, 0x1000)], 0));
    assert_eq!(rig.complete(), (plain, RGFX_STATUS_OK));
    seen.hold(&mut rig, OWNER);
    let released = rig.send(block_message(RGFX_CMD_BLOCK_RELEASE, OWNER, OLD, 0x2000));
    let plain_released = rig.send(block_message(RGFX_CMD_BLOCK_RELEASE, OWNER, PLAIN, 0x2000));
    // Over the old block's last page, uncached, for another context: the kext's new block of the
    // surface past its wait.
    let new_runs = [run(0x40_0000, 0x1000), run(0x20_0000, 0x1000)];
    let new = rig.send(pages_over(&rig, MAKER, NEW, &new_runs, 0));
    // Over the page right past the old block's first run, and the uncached block's page.
    let other_runs = [run(0x30_0000, 0x1000), run(0x10_2000, 0x1000)];
    let elsewhere = rig.send(pages_over(&rig, MAKER, ELSEWHERE, &other_runs, 0));
    assert_eq!(rig.complete(), (elsewhere, RGFX_STATUS_OK));
    settle();
    assert_eq!(
        seen.types(),
        [
            RGFX_CMD_SURFACE_PAGES,
            RGFX_CMD_SURFACE_PAGES,
            RGFX_CMD_BUFFER_CREATE,
            RGFX_CMD_SURFACE_PAGES
        ],
        "the new block's pages overtook the release of the cached block over them"
    );
    seen.release();
    let mut answered = [rig.complete(), rig.complete(), rig.complete()];
    answered.sort_unstable();
    assert_eq!(
        answered,
        [
            (released, RGFX_STATUS_OK),
            (plain_released, RGFX_STATUS_OK),
            (new, RGFX_STATUS_OK)
        ]
    );
    // The old block's release is the owner's first; the release of the uncached block may come
    // before or after the new block's pages.
    let types = seen.types();
    let first_release = types.iter().position(|&t| t == RGFX_CMD_BLOCK_RELEASE);
    let new_pages = types.iter().rposition(|&t| t == RGFX_CMD_SURFACE_PAGES);
    assert!(
        first_release.zip(new_pages).is_some_and(|(r, p)| r < p) && types.len() == 7,
        "the new block's pages went before the release over them: {types:x?}"
    );
}

/// A shared block's release waits for the lanes of its holders also where the kext hands the
/// block's pages over after the shares: the pages leave the block's holders as they are.
#[test]
fn pages_handed_over_leave_a_shared_block_s_holders() {
    const A: u32 = 6;
    const B: u32 = 5;
    const SURFACE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    rig.send(block_message(RGFX_CMD_BLOCK_SHARE, A, SURFACE, 0x1000));
    rig.send(block_message(RGFX_CMD_BLOCK_SHARE, B, SURFACE, 0x1000));
    seen.hold(&mut rig, A);
    let pages = rig.send(surface_pages_message(B, SURFACE, RGFX_SURFACE_PAGES_CACHED));
    assert_eq!(rig.complete(), (pages, RGFX_STATUS_OK));
    let release = rig.send(block_message(RGFX_CMD_BLOCK_RELEASE, B, SURFACE, 0x1000));
    settle();
    assert_eq!(
        seen.types(),
        [RGFX_CMD_BUFFER_CREATE, RGFX_CMD_SURFACE_PAGES],
        "the release overtook its other holder's messages"
    );
    seen.release();
    assert_eq!(rig.complete(), (release, RGFX_STATUS_OK));
}

/// A reset drops what the lanes have not begun: a lane's message begun before it goes on, the
/// host is told of the reset only once that message has ended, and the messages behind it, in its
/// context's lane or in another lane waiting for it, are never carried out.
#[test]
fn a_reset_drops_what_the_lanes_have_not_begun() {
    const A: u32 = 6;
    let seen = OrderSeen::new();
    let mut rig = seen.rig();
    seen.hold(&mut rig, A);
    rig.send(object_message(
        RGFX_CMD_RENDER_PIPELINE_CREATE,
        (u64::from(A) << RGFX_CONTEXT_OBJ_ID_SHIFT) | 1,
    ));
    // The present's lane waits for the texture, in A's.
    rig.send(texture_from_iosurface(
        (u64::from(A) << RGFX_CONTEXT_OBJ_ID_SHIFT) | 2,
        7,
        0,
    ));
    rig.send(present(7));
    settle();
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    settle();
    assert_eq!(
        seen.types(),
        [RGFX_CMD_BUFFER_CREATE],
        "told before the create ended"
    );
    seen.release();
    seen.wait_for(RESET_TOLD, 1);
    settle();
    let order: Vec<u32> = seen.order.lock().iter().map(|&(t, _)| t).collect();
    assert_eq!(order, [RGFX_CMD_BUFFER_CREATE, HELD_ENDED, RESET_TOLD]);
}

/// The pool a [`PoolHost`] offers: 4 GiB at 52 GiB.
const POOL_RANGE: (u64, u64) = (52 << 30, 4 << 30);

/// A host with a Shared pool, which records the takes and gives it is handed, `(type, context,
/// length or offset)`, and the messages its decoder is: it answers each take with a block at the
/// pool offset its length is, and each give OK. It counts the driver's takes of the pool.
#[derive(Clone, Default)]
struct PoolHost {
    seen: Arc<Mutex<Vec<(u32, u32, u64)>>>,
    taken: Arc<AtomicU32>,
}

impl Host for PoolHost {
    fn raise_interrupt(&self, _vector: u32) {}
    fn features(&self) -> u64 {
        RGFX_FEATURE_POOL | RGFX_FEATURE_POOL_ADDRESSES
    }
    fn pool_range(&self) -> (u64, u64) {
        POOL_RANGE
    }
    fn pool_taken(&self) {
        self.taken.fetch_add(1, Ordering::SeqCst);
    }
    fn pool_take(&self, take: &RgfxPoolTake, answer: PoolAnswer) {
        (self.seen.lock()).push((RGFX_CMD_POOL_TAKE, take.context, take.length));
        answer.answer(
            RGFX_STATUS_OK,
            take.length,
            take.length,
            POOL_GPU_ADDRESS + take.length,
        );
    }
    fn pool_give(&self, give: &RgfxPoolGive, answer: CompleteAnswer) {
        (self.seen.lock()).push((RGFX_CMD_POOL_GIVE, give.context, give.pool_offset));
        answer.answer(RGFX_STATUS_OK);
    }
    fn metal_message(&self, _completion: &CompletionPoster, message: &[u8]) {
        let (header, _) = RgfxMsgHeader::read_from_prefix(message).unwrap();
        self.seen.lock().push((header.r#type, 0, 0));
    }
}

/// Where [`PoolHost`]'s blocks lie in the GPU's address space: a block of `n` bytes at this plus
/// `n`.
const POOL_GPU_ADDRESS: u64 = 1 << 45;

/// A `POOL_TAKE` of `length` bytes for `context`.
fn pool_take(context: u32, length: u64) -> Vec<u8> {
    RgfxPoolTake {
        header: RgfxMsgHeader::of(RGFX_CMD_POOL_TAKE, size_of::<RgfxPoolTake>(), 0),
        context,
        reserved_14: 0,
        length,
    }
    .as_bytes()
    .to_vec()
}

/// A `POOL_GIVE` of `context`'s block of `length` bytes at `pool_offset`.
fn pool_give(context: u32, pool_offset: u64, length: u64) -> Vec<u8> {
    RgfxPoolGive {
        header: RgfxMsgHeader::of(RGFX_CMD_POOL_GIVE, size_of::<RgfxPoolGive>(), 0),
        context,
        reserved_14: 0,
        pool_offset,
        length,
    }
    .as_bytes()
    .to_vec()
}

/// The pool's range reads in `POOL_BASE_LO` to `POOL_LENGTH_HI` only where the guest's driver took
/// `POOL`, from the take on, and reads 0 before it and after a reset.
#[test]
fn the_pool_s_range_reads_only_where_the_driver_took_the_pool() {
    let rig = Rig::with_host(Box::new(PoolHost::default()));
    let read = |offset: u32| rig.device.mmio_read(offset.into());
    let word = |lo: u32, hi: u32| (u64::from(read(hi)) << 32) | u64::from(read(lo));
    let range = || {
        (
            word(RGFX_REG_POOL_BASE_LO, RGFX_REG_POOL_BASE_HI),
            word(RGFX_REG_POOL_LENGTH_LO, RGFX_REG_POOL_LENGTH_HI),
        )
    };
    assert_eq!(
        word(RGFX_REG_FEATURES_LO, RGFX_REG_FEATURES_HI) & RGFX_FEATURE_POOL,
        RGFX_FEATURE_POOL
    );
    assert_eq!(range(), (0, 0));
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_POOL >> 32) as u32,
    );
    assert_eq!(range(), POOL_RANGE);
    rig.start();
    assert_eq!(range(), POOL_RANGE);
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(range(), (0, 0));
}

/// The host is told each time the guest's driver takes `POOL` ([`Host::pool_taken`]), so its
/// pool makes room ahead of the first take: at the write that takes it, not at a later write that
/// keeps it, and again after a reset; never at a write that takes other features
#[test]
fn the_host_is_told_each_time_the_driver_takes_the_pool() {
    let host = PoolHost::default();
    let rig = Rig::with_host(Box::new(host.clone()));
    let taken = || host.taken.load(Ordering::SeqCst);
    let write_hi = |bits: u64| {
        rig.device
            .mmio_write(RGFX_REG_DRIVER_FEATURES_HI.into(), (bits >> 32) as u32);
    };
    write_hi(RGFX_FEATURE_POOL_ADDRESSES);
    assert_eq!(taken(), 0);
    write_hi(RGFX_FEATURE_POOL | RGFX_FEATURE_POOL_ADDRESSES);
    assert_eq!(taken(), 1);
    write_hi(RGFX_FEATURE_POOL);
    assert_eq!(taken(), 1, "kept, not taken anew");
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(taken(), 1);
    write_hi(RGFX_FEATURE_POOL);
    assert_eq!(taken(), 2);
}

/// A host that offers `MANAGED_AT_COPY` and records the features it is told the driver took
/// as it became ready ([`Host::driver_ready`]).
#[derive(Clone, Default)]
struct ReadyHost {
    ready: Arc<Mutex<Vec<u64>>>,
    ready_ext: Arc<Mutex<Vec<u32>>>,
}

impl Host for ReadyHost {
    fn raise_interrupt(&self, _vector: u32) {}
    fn features(&self) -> u64 {
        RGFX_FEATURE_MANAGED_AT_COPY | RGFX_FEATURE_POOL
    }
    fn driver_ready(&self, taken: u64, taken_ext: u32) {
        self.ready.lock().push(taken);
        self.ready_ext.lock().push(taken_ext);
    }
    fn features_ext(&self) -> u32 {
        RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES | RGFX_FEATURE_EXT_SURFACE_HOLD
    }
}

/// The host is told the features the guest's driver took as it becomes ready
/// ([`Host::driver_ready`]): at the `STATUS` write that makes it ready, not at a write of
/// `DRIVER_FEATURES` nor at another such write while it is ready, and again after a reset, with
/// the features taken since.
#[test]
fn the_host_is_told_the_driver_s_features_as_it_becomes_ready() {
    let host = ReadyHost::default();
    let rig = Rig::with_host(Box::new(host.clone()));
    let ready = || host.ready.lock().clone();
    let write_hi = |bits: u64| {
        rig.device
            .mmio_write(RGFX_REG_DRIVER_FEATURES_HI.into(), (bits >> 32) as u32);
    };
    write_hi(RGFX_FEATURE_MANAGED_AT_COPY);
    assert_eq!(ready(), Vec::<u64>::new());
    rig.start();
    assert_eq!(ready(), vec![RGFX_FEATURE_MANAGED_AT_COPY]);
    rig.start();
    assert_eq!(
        ready(),
        vec![RGFX_FEATURE_MANAGED_AT_COPY],
        "once while ready"
    );
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    write_hi(RGFX_FEATURE_POOL);
    rig.start();
    assert_eq!(
        ready(),
        vec![RGFX_FEATURE_MANAGED_AT_COPY, RGFX_FEATURE_POOL]
    );
}

/// `DRIVER_FEATURES_EXT` takes, before the driver is ready, the bits written that
/// `FEATURES_EXT` offers and that are taken (`SURFACE_HOLD`, bit 2), never one used with no take
/// (`SHARED_TEXTURE_NAMES`) nor one the host does not offer (bit 1, `SURFACE_HOLD` with its word
/// in the block's header, which kexts built before the word moved take); a read answers the bits
/// taken; a write while ready is ignored; the host is told them as the driver becomes ready
/// ([`Host::driver_ready`]); a reset clears them
#[test]
fn driver_features_ext_takes_the_offered_taken_bits() {
    let host = ReadyHost::default();
    let rig = Rig::with_host(Box::new(host.clone()));
    let read = || rig.device.mmio_read(RGFX_REG_DRIVER_FEATURES_EXT.into());
    let write = |bits: u32| {
        rig.device
            .mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), bits);
    };
    assert_eq!(read(), 0);
    write(u32::MAX);
    assert_eq!(read(), RGFX_FEATURE_EXT_SURFACE_HOLD, "the taken bit alone");
    write(RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES);
    assert_eq!(read(), 0, "a bit used with no take is not taken");
    assert_eq!(RGFX_FEATURE_EXT_SURFACE_HOLD, 1 << 2);
    write(1 << 1);
    assert_eq!(
        read(),
        0,
        "the hold in the block's header, which an older kext takes: none"
    );
    write(RGFX_FEATURE_EXT_SURFACE_HOLD);
    rig.start();
    assert_eq!(*host.ready_ext.lock(), vec![RGFX_FEATURE_EXT_SURFACE_HOLD]);
    write(0);
    assert_eq!(read(), RGFX_FEATURE_EXT_SURFACE_HOLD, "fixed while ready");
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(read(), 0, "a reset clears it");
    rig.start();
    assert_eq!(
        *host.ready_ext.lock(),
        vec![RGFX_FEATURE_EXT_SURFACE_HOLD, 0]
    );

    // A host that offers nothing there takes nothing.
    let plain = Rig::new();
    plain
        .device
        .mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), u32::MAX);
    assert_eq!(
        plain.device.mmio_read(RGFX_REG_DRIVER_FEATURES_EXT.into()),
        0
    );
}

/// The hold's waker posts a `SURFACE_HOLD_LOWERED` of the block onto the control completion
/// ring, `seqno` 0, once the driver is ready, and nothing before (`HoldWaker::lowered`)
#[test]
fn the_hold_waker_posts_the_block_s_lowered_hold() {
    let mut rig = Rig::new();
    let waker = rig.device.hold_waker();
    waker.lowered(0x4000);
    rig.start();
    waker.lowered(0x8000);
    let event = rig.event().expect("a SURFACE_HOLD_LOWERED");
    let lowered = RgfxSurfaceHoldLowered::read_from_bytes(&event).unwrap();
    assert_eq!(
        (
            lowered.header.r#type,
            lowered.header.size,
            lowered.header.seqno
        ),
        (RGFX_EVT_SURFACE_HOLD_LOWERED, 24, 0)
    );
    assert_eq!(
        lowered.block_offset, 0x8000,
        "the one posted once ready alone"
    );
    assert!(rig.quiet_for(200));
}

/// A `POOL_TAKE`'s `POOL_BLOCK` on `rig`: its status, offset, length and GPU address.
fn pool_block(rig: &mut Rig, bytes: Vec<u8>) -> (u32, u64, u64, u64) {
    let seqno = rig.send(bytes);
    let event = rig.event().expect("a POOL_BLOCK");
    let block = RgfxPoolBlock::read_from_bytes(&event).unwrap();
    assert_eq!(
        (block.header.r#type, block.header.size, block.header.seqno),
        (RGFX_EVT_POOL_BLOCK, 48, seqno)
    );
    (
        block.status,
        block.pool_offset,
        block.length,
        block.gpu_address,
    )
}

/// Where the driver took `POOL`, a `POOL_TAKE` goes to the host, which answers it with a
/// `POOL_BLOCK` of its seqno, and a `POOL_GIVE` goes to the host, which answers it with a
/// `COMPLETE`; a take too short to read is answered `INVALID_ARGUMENT` by the device. Where the
/// driver did not take `POOL_ADDRESSES`, the block's GPU address reads 0.
#[test]
fn a_pool_take_and_give_go_to_the_host_where_the_driver_took_the_pool() {
    let host = PoolHost::default();
    let mut rig = Rig::with_host(Box::new(host.clone()));
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_POOL >> 32) as u32,
    );
    rig.start();
    assert_eq!(
        pool_block(&mut rig, pool_take(5, 0x3_0000)),
        (RGFX_STATUS_OK, 0x3_0000, 0x3_0000, 0)
    );
    let seqno = rig.send(pool_give(5, 0x3_0000, 0x3_0000));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    let mut short = pool_take(6, 0x1_0000);
    short.truncate(24);
    assert_eq!(
        pool_block(&mut rig, short),
        (RGFX_STATUS_INVALID_ARGUMENT, 0, 0, 0)
    );
    assert_eq!(
        *host.seen.lock(),
        [
            (RGFX_CMD_POOL_TAKE, 5, 0x3_0000),
            (RGFX_CMD_POOL_GIVE, 5, 0x3_0000)
        ]
    );
}

/// Where the driver took `POOL_ADDRESSES` beside `POOL`, a `POOL_BLOCK` carries the GPU address
/// the host gave the block, and a refused take's reads 0, as its offset and length do.
#[test]
fn a_pool_block_carries_its_gpu_address_where_the_driver_took_pool_addresses() {
    let host = PoolHost::default();
    let mut rig = Rig::with_host(Box::new(host.clone()));
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        ((RGFX_FEATURE_POOL | RGFX_FEATURE_POOL_ADDRESSES) >> 32) as u32,
    );
    rig.start();
    assert_eq!(
        pool_block(&mut rig, pool_take(5, 0x3_0000)),
        (
            RGFX_STATUS_OK,
            0x3_0000,
            0x3_0000,
            POOL_GPU_ADDRESS + 0x3_0000
        )
    );
    let mut short = pool_take(6, 0x1_0000);
    short.truncate(24);
    assert_eq!(
        pool_block(&mut rig, short),
        (RGFX_STATUS_INVALID_ARGUMENT, 0, 0, 0)
    );
}

/// Where the driver did not take `POOL`, a `POOL_TAKE` and a `POOL_GIVE` go to the host's decoder,
/// as messages it does not know, and the host's pool sees neither.
#[test]
fn pool_messages_go_to_the_decoder_where_the_driver_did_not_take_the_pool() {
    let host = PoolHost::default();
    let mut rig = Rig::with_host(Box::new(host.clone()));
    rig.start();
    rig.send(pool_take(5, 0x1_0000));
    rig.send(pool_give(5, 0, 0x1_0000));
    assert!(
        eventually(|| host.seen.lock().len() == 2),
        "{:?}",
        host.seen.lock()
    );
    assert_eq!(
        *host.seen.lock(),
        [(RGFX_CMD_POOL_TAKE, 0, 0), (RGFX_CMD_POOL_GIVE, 0, 0)]
    );
}

/// A host that gives Private blocks, which records the takes and gives it is handed, `(type,
/// context, length or address)`, and the messages its decoder is: it answers each take with a
/// block at [`PRIVATE_GPU_ADDRESS`] plus its length, its length the take's rounded up to 64 KiB,
/// and each give OK.
#[derive(Clone, Default)]
struct PrivateHost {
    seen: Arc<Mutex<Vec<(u32, u32, u64)>>>,
}

/// Where [`PrivateHost`]'s blocks lie: a block of `n` bytes at this plus `n`.
const PRIVATE_GPU_ADDRESS: u64 = 1 << 44;

impl Host for PrivateHost {
    fn raise_interrupt(&self, _vector: u32) {}
    fn features(&self) -> u64 {
        RGFX_FEATURE_PRIVATE_BLOCKS
    }
    fn private_take(&self, take: &RgfxPrivateTake, answer: PrivateAnswer) {
        (self.seen.lock()).push((RGFX_CMD_PRIVATE_TAKE, take.context, take.length));
        let length = take.length.next_multiple_of(RGFX_PRIVATE_BLOCK_ALIGN);
        // It mixes for a take that says it is for buffers alone, so a test sees both answers.
        let mixes = take.holds == RGFX_PRIVATE_HOLDS_BUFFERS;
        answer.answer(RGFX_STATUS_OK, PRIVATE_GPU_ADDRESS + length, length, mixes);
    }
    fn private_give(&self, give: &RgfxPrivateGive, answer: CompleteAnswer) {
        (self.seen.lock()).push((RGFX_CMD_PRIVATE_GIVE, give.context, give.gpu_address));
        answer.answer(RGFX_STATUS_OK);
    }
    fn metal_message(&self, _completion: &CompletionPoster, message: &[u8]) {
        let (header, _) = RgfxMsgHeader::read_from_prefix(message).unwrap();
        self.seen.lock().push((header.r#type, 0, 0));
    }
}

/// A `PRIVATE_TAKE` of `length` bytes for `context`.
fn private_take(context: u32, length: u64) -> Vec<u8> {
    RgfxPrivateTake {
        header: RgfxMsgHeader::of(RGFX_CMD_PRIVATE_TAKE, size_of::<RgfxPrivateTake>(), 0),
        context,
        holds: 0,
        length,
    }
    .as_bytes()
    .to_vec()
}

/// A `PRIVATE_GIVE` of `context`'s block of `length` bytes at `gpu_address`.
fn private_give(context: u32, gpu_address: u64, length: u64) -> Vec<u8> {
    RgfxPrivateGive {
        header: RgfxMsgHeader::of(RGFX_CMD_PRIVATE_GIVE, size_of::<RgfxPrivateGive>(), 0),
        context,
        reserved_14: 0,
        gpu_address,
        length,
    }
    .as_bytes()
    .to_vec()
}

/// A `PRIVATE_TAKE`'s `PRIVATE_BLOCK` on `rig`: its status, GPU address and length.
fn private_block(rig: &mut Rig, bytes: Vec<u8>) -> (u32, u64, u64) {
    let seqno = rig.send(bytes);
    let event = rig.event().expect("a PRIVATE_BLOCK");
    let block = RgfxPrivateBlock::read_from_bytes(&event).unwrap();
    assert_eq!(
        (block.header.r#type, block.header.size, block.header.seqno),
        (RGFX_EVT_PRIVATE_BLOCK, 40, seqno)
    );
    (block.status, block.gpu_address, block.length)
}

/// Where the driver took `PRIVATE_BLOCKS`, a `PRIVATE_TAKE` goes to the host, which answers it
/// with a `PRIVATE_BLOCK` of its seqno, and a `PRIVATE_GIVE` goes to the host, which answers it
/// with a `COMPLETE`; a take too short to read is answered `INVALID_ARGUMENT` by the device, and
/// a give too short to read is too.
#[test]
fn a_private_take_and_give_go_to_the_host_where_the_driver_took_private_blocks() {
    let host = PrivateHost::default();
    let mut rig = Rig::with_host(Box::new(host.clone()));
    assert_eq!(
        rig.device.mmio_read(RGFX_REG_FEATURES_HI.into()) as u64,
        RGFX_FEATURE_PRIVATE_BLOCKS >> 32
    );
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_PRIVATE_BLOCKS >> 32) as u32,
    );
    rig.start();
    assert_eq!(
        private_block(&mut rig, private_take(5, 0x2_8000)),
        (RGFX_STATUS_OK, PRIVATE_GPU_ADDRESS + 0x3_0000, 0x3_0000)
    );
    // Whether the host mixes heaps and buffers is said in the answer.
    for (holds, mixes) in [
        (RGFX_PRIVATE_HOLDS_ANYTHING, 0),
        (RGFX_PRIVATE_HOLDS_BUFFERS, RGFX_PRIVATE_MIXES),
    ] {
        let mut take = RgfxPrivateTake::read_from_bytes(&private_take(5, 0x1_0000)).unwrap();
        take.holds = holds;
        rig.send(take.as_bytes().to_vec());
        let event = rig.event().expect("a PRIVATE_BLOCK");
        let block = RgfxPrivateBlock::read_from_bytes(&event).unwrap();
        assert_eq!((block.status, block.mixes), (RGFX_STATUS_OK, mixes));
        (host.seen.lock()).pop();
    }
    let seqno = rig.send(private_give(5, PRIVATE_GPU_ADDRESS + 0x3_0000, 0x3_0000));
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_OK));
    let mut short = private_take(6, 0x1_0000);
    short.truncate(24);
    assert_eq!(
        private_block(&mut rig, short),
        (RGFX_STATUS_INVALID_ARGUMENT, 0, 0)
    );
    let mut short = private_give(6, PRIVATE_GPU_ADDRESS, 0x1_0000);
    short.truncate(32);
    let seqno = rig.send(short);
    assert_eq!(rig.complete(), (seqno, RGFX_STATUS_INVALID_ARGUMENT));
    assert_eq!(
        *host.seen.lock(),
        [
            (RGFX_CMD_PRIVATE_TAKE, 5, 0x2_8000),
            (RGFX_CMD_PRIVATE_GIVE, 5, PRIVATE_GPU_ADDRESS + 0x3_0000)
        ]
    );
}

/// A refused `PRIVATE_TAKE`'s `PRIVATE_BLOCK` reads 0 for its address and length, whatever the
/// host passed with the refusal; and a host that gives no Private blocks refuses every take.
#[test]
fn a_refused_private_take_reads_no_block() {
    struct Refusing;
    impl Host for Refusing {
        fn raise_interrupt(&self, _vector: u32) {}
        fn features(&self) -> u64 {
            RGFX_FEATURE_PRIVATE_BLOCKS
        }
        fn private_take(&self, take: &RgfxPrivateTake, answer: PrivateAnswer) {
            answer.answer(RGFX_STATUS_REFUSED, 1 << 44, take.length, true);
        }
    }
    struct NoBlocks;
    impl Host for NoBlocks {
        fn raise_interrupt(&self, _vector: u32) {}
        fn features(&self) -> u64 {
            RGFX_FEATURE_PRIVATE_BLOCKS
        }
    }
    for host in [Box::new(Refusing) as Box<dyn Host>, Box::new(NoBlocks)] {
        let mut rig = Rig::with_host(host);
        rig.device.mmio_write(
            RGFX_REG_DRIVER_FEATURES_HI.into(),
            (RGFX_FEATURE_PRIVATE_BLOCKS >> 32) as u32,
        );
        rig.start();
        assert_eq!(
            private_block(&mut rig, private_take(5, 0x1_0000)),
            (RGFX_STATUS_REFUSED, 0, 0)
        );
        let seqno = rig.send(private_give(5, 1 << 44, 0x1_0000));
        let status = rig.complete();
        assert_eq!(status.0, seqno);
    }
}

/// A host that records what the device tells it of the guest's drivers: how many drivers left at
/// `VERSION` ([`Host::guest_driver_left`]), each `GUEST_BUNDLE` ([`Host::guest_bundle`]) and each
/// `GUEST_CLOCK` ([`Host::guest_clock`], [`Host::guest_sets_clock`]).
#[derive(Clone, Default)]
struct DriversHost {
    left: Arc<AtomicU32>,
    bundles: Arc<Mutex<Vec<GuestBundle>>>,
    clocks: Arc<Mutex<Vec<bool>>>,
    sets_clock: Arc<Mutex<Vec<bool>>>,
}

impl Host for DriversHost {
    fn raise_interrupt(&self, _vector: u32) {}
    fn guest_driver_left(&self) {
        self.left.fetch_add(1, Ordering::SeqCst);
    }
    fn guest_bundle(&self, bundle: GuestBundle) {
        self.bundles.lock().push(bundle);
    }
    fn guest_clock(&self, set: bool) {
        self.clocks.lock().push(set);
    }
    fn guest_sets_clock(&self, sets: bool) {
        self.sets_clock.lock().push(sets);
    }
}

/// `secs` seconds after now, on the device's clock.
fn secs_on(secs: u64) -> u64 {
    now_ns() + secs * 1_000_000_000
}

/// A driver that reads `VERSION` after the firmware started the device (`STATUS` 1), and reads
/// or writes no other register in the 60 s after, left at its version check, as a kext of another
/// wire version does: it reads `MAGIC`, `VERSION`, and `VERSION` again for its log line. The host
/// is told on display 0's refresh once those 60 s have passed, not before, and once a reset: the
/// next boot's, after the host's reset of the device and the firmware's start, is told again.
#[test]
fn a_driver_that_leaves_at_version_is_told_once_a_reset() {
    let host = DriversHost::default();
    let rig = Rig::with_host(Box::new(host.clone()));
    let left = || host.left.load(Ordering::SeqCst);
    let read = |offset: u32| rig.device.mmio_read(offset.into());
    let refresh = |secs: u64| rig.device.shared.refresh(0, secs_on(secs));
    // The option ROM: its reads come before its reset and start.
    read(RGFX_REG_MAGIC);
    read(RGFX_REG_VERSION);
    read(RGFX_REG_REGION_SIZE_LO);
    rig.start();
    // The old kext's framebuffer and accelerator.
    for _ in 0..2 {
        read(RGFX_REG_MAGIC);
        read(RGFX_REG_VERSION);
        read(RGFX_REG_VERSION);
    }
    refresh(59);
    assert_eq!(left(), 0, "not before 60 s");
    refresh(61);
    assert_eq!(left(), 1);
    refresh(200);
    read(RGFX_REG_VERSION);
    refresh(61);
    assert_eq!(left(), 1, "once a reset");
    // The guest's reboot: QEMU resets the device, and the firmware starts it again.
    rig.device.reset();
    rig.start();
    read(RGFX_REG_MAGIC);
    read(RGFX_REG_VERSION);
    refresh(61);
    assert_eq!(left(), 2);
    assert!(host.bundles.lock().is_empty());
}

/// A driver of the host's version goes on after `VERSION`, its framebuffer reading
/// `REGION_SIZE_HI` and its accelerator `REGION_SIZE_HI` too, as each one's start does
/// (`start_order_test.cpp`), and is never told as one that left, however long the refreshes run;
/// nor is a read of `VERSION` while the device is not started, as the option ROM's and Ambrosia's
/// module's are, before their reset, nor one the host's reset of the device ends.
#[test]
fn a_driver_that_goes_on_after_version_is_not_told() {
    let host = DriversHost::default();
    let rig = Rig::with_host(Box::new(host.clone()));
    let left = || host.left.load(Ordering::SeqCst);
    let read = |offset: u32| rig.device.mmio_read(offset.into());
    let refresh = |secs: u64| rig.device.shared.refresh(0, secs_on(secs));
    // Not started: the firmware's reads.
    read(RGFX_REG_MAGIC);
    read(RGFX_REG_VERSION);
    refresh(120);
    assert_eq!(left(), 0);
    rig.start();
    // The framebuffer: on at once to the region's size, then its reset and start.
    read(RGFX_REG_MAGIC);
    read(RGFX_REG_VERSION);
    read(RGFX_REG_REGION_SIZE_HI);
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    rig.start();
    // The accelerator, after the framebuffer's start.
    read(RGFX_REG_MAGIC);
    read(RGFX_REG_VERSION);
    read(RGFX_REG_REGION_SIZE_HI);
    refresh(120);
    assert_eq!(left(), 0);
    // A write after the read counts as going on as well, and so does a doorbell.
    read(RGFX_REG_VERSION);
    rig.device
        .mmio_write(RGFX_REG_GUEST_BUNDLE.into(), RGFX_GUEST_BUNDLE_OURS);
    read(RGFX_REG_VERSION);
    rig.device
        .mmio_write_taking(RGFX_REG_DOORBELL.into(), RGFX_CONTROL_RING_ID);
    refresh(120);
    assert_eq!(left(), 0);
    // The host's reset ends a watched read: the device is no longer started.
    read(RGFX_REG_VERSION);
    rig.device.reset();
    refresh(120);
    assert_eq!(left(), 0);
}

/// `GUEST_BUNDLE` hands the host what the accelerator found, each field from its bits, at each
/// write, and reads 0.
#[test]
fn guest_bundle_tells_the_host_what_the_accelerator_found() {
    let host = DriversHost::default();
    let rig = Rig::with_host(Box::new(host.clone()));
    let write = |value: u32| {
        rig.device.mmio_write(RGFX_REG_GUEST_BUNDLE.into(), value);
    };
    write(
        RGFX_GUEST_BUNDLE_OTHER_VERSION
            | 2 << RGFX_GUEST_BUNDLE_VERSION_SHIFT
            | RGFX_GATE_NO_DATA_VOLUME << RGFX_GUEST_BUNDLE_GATE_SHIFT,
    );
    write(
        RGFX_GUEST_BUNDLE_OTHER_VERSION
            | RGFX_GATE_FAILED << RGFX_GUEST_BUNDLE_GATE_SHIFT
            | 28 << RGFX_GUEST_BUNDLE_ERRNO_SHIFT,
    );
    write(RGFX_GUEST_BUNDLE_OURS | RGFX_GATE_PRESENT << RGFX_GUEST_BUNDLE_GATE_SHIFT);
    assert_eq!(
        *host.bundles.lock(),
        [
            GuestBundle {
                found: RGFX_GUEST_BUNDLE_OTHER_VERSION,
                version: 2,
                gate: RGFX_GATE_NO_DATA_VOLUME,
                errno: 0,
            },
            GuestBundle {
                found: RGFX_GUEST_BUNDLE_OTHER_VERSION,
                version: 0,
                gate: RGFX_GATE_FAILED,
                errno: 28,
            },
            GuestBundle {
                found: RGFX_GUEST_BUNDLE_OURS,
                version: 0,
                gate: RGFX_GATE_PRESENT,
                errno: 0,
            },
        ]
    );
    assert_eq!(rig.device.mmio_read(RGFX_REG_GUEST_BUNDLE.into()), 0);
}

/// A guest whose driver left, or that found another version's bundle, says so no more once its VM
/// comes back: the host it comes back on is told as the VM is loaded, once, and at each later load
/// too, but not of what a boot before the last reset found
#[test]
fn a_resumed_vm_s_host_is_told_what_its_guest_s_drivers_are() {
    let told = |host: &DriversHost| (host.left.load(Ordering::SeqCst), host.bundles.lock().len());
    let after = |rig: &Rig| {
        let host = DriversHost::default();
        let mut next = Rig::with_host(Box::new(host.clone()));
        load(rig, &mut next);
        (next, host)
    };
    let refresh = |rig: &Rig| rig.device.shared.refresh(0, secs_on(61));

    let rig = Rig::with_host(Box::new(DriversHost::default()));
    rig.start();
    rig.device.mmio_read(RGFX_REG_VERSION.into());
    refresh(&rig);
    let (rig, _) = after(&rig);
    let (rig, host) = after(&rig);
    assert_eq!(told(&host), (1, 0));
    rig.device.mmio_read(RGFX_REG_VERSION.into());
    refresh(&rig);
    assert_eq!(told(&host), (1, 0), "once a reset");
    rig.device.reset();
    rig.start();
    let (_, host) = after(&rig);
    assert_eq!(told(&host), (0, 0), "a new boot");

    let found = RGFX_GUEST_BUNDLE_OTHER_VERSION | 2 << RGFX_GUEST_BUNDLE_VERSION_SHIFT;
    let rig = Rig::with_host(Box::new(DriversHost::default()));
    rig.start();
    rig.device.mmio_write(RGFX_REG_GUEST_BUNDLE.into(), found);
    let (rig, _) = after(&rig);
    let (rig, host) = after(&rig);
    assert_eq!(told(&host), (0, 1));
    assert_eq!(host.bundles.lock()[0], GuestBundle::from_register(found));
    rig.device.reset();
    rig.start();
    let (_, host) = after(&rig);
    assert_eq!(told(&host), (0, 0), "a new boot");
}

/// `GUEST_CLOCK` tells the host whether the kext set the guest's clock, at each write of a value it
/// knows, and reads 0.
#[test]
fn guest_clock_tells_the_host_whether_the_clock_was_set() {
    let host = DriversHost::default();
    let rig = Rig::with_host(Box::new(host.clone()));
    for value in [
        RGFX_GUEST_CLOCK_NOT_SET,
        0,
        RGFX_GUEST_CLOCK_SET,
        RGFX_GUEST_CLOCK_SET,
        RGFX_GUEST_CLOCK_SETS,
        4,
    ] {
        rig.device.mmio_write(RGFX_REG_GUEST_CLOCK.into(), value);
    }
    assert_eq!(*host.clocks.lock(), [false, true, true]);
    assert_eq!(rig.device.mmio_read(RGFX_REG_GUEST_CLOCK.into()), 0);
}

/// The host is told that the guest sets its clock itself where the guest says so, and no longer at
/// each reset, the guest's own and the host's, and where the guest found its clock not set: a guest
/// that says nothing after a restart is one whose clock the host's counter has to keep right.
#[test]
fn a_guest_sets_its_clock_from_its_word_until_a_reset() {
    let host = DriversHost::default();
    let rig = Rig::with_host(Box::new(host.clone()));
    let told = |write: &dyn Fn()| {
        host.sets_clock.lock().clear();
        write();
        host.sets_clock.lock().clone()
    };
    let write = |register: u32, value| rig.device.mmio_write(register.into(), value);
    let says = || write(RGFX_REG_GUEST_CLOCK, RGFX_GUEST_CLOCK_SETS);
    assert_eq!(told(&says), [true]);
    let set = || write(RGFX_REG_GUEST_CLOCK, RGFX_GUEST_CLOCK_SET);
    assert_eq!(told(&set), [false; 0], "one step taken changes nothing");
    assert_eq!(told(&|| rig.device.reset()), [false]);
    assert_eq!(told(&says), [true]);
    assert_eq!(told(&|| write(RGFX_REG_STATUS, RGFX_STATUS_RESET)), [false]);
    assert_eq!(told(&says), [true]);
    let not_set = || write(RGFX_REG_GUEST_CLOCK, RGFX_GUEST_CLOCK_NOT_SET);
    assert_eq!(told(&not_set), [false]);
}
