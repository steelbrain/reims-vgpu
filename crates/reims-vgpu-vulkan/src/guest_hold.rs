//! The guest held still for a moment, over what writes bytes of its memory back as it found them.
//!
//! Two things the platform does write bytes of the host memory they are given back as they found
//! them, so that a write of the guest's in between is lost:
//! - rt's make of a texture in place over an import of host memory by its pointer, on a GPU that
//!   shares the CPU's memory: it copies the texture's bytes out, has the image take the memory,
//!   and copies them back (rt's `RestoreFence`);
//! - on Windows, an import of host memory by its pointer, whose pages' first bytes the kernel
//!   reads and writes back as it probes them.
//!
//! The memory is an app's own, which it writes with no lock the host could wait on. So the host
//! that runs the guest gives the library a way to stop it ([`HoldFn`], the C API's `guest_hold`),
//! and [`hold`] stops every guest of the process around such a span: a guest that does not run
//! writes nothing. Protecting the pages against writes instead costs a call into the hypervisor
//! for each run of pages: 41 to 48 ms for the 703 runs of a 1920 by 1080 picture on a Windows PC
//! with an Intel UHD 630, where stopping its 8 vCPUs took 0.06 to 0.08 ms (**measured**
//! 2026-12-24).
//!
//! - **What a hold does not cover**: writes that are not a vCPU's, those of the host's own devices
//!   (a disk's read into the pages) and the GPU's.
//! - **No guest**: a process with no graphics device holds none, and nothing is lost ([`NoHold`]'s
//!   `NoGuest`).
//! - **A host with no way to hold it** ([`NoHold`]'s `NoWay`): it gave no `guest_hold`, as QEMU
//!   does where its accelerator has no gate (KVM, TCG). The guest runs on, and each step that writes
//!   bytes back meanwhile is counted and logged ([`UNHELD_CODE`]): an import on Windows, where TCG
//!   runs arm64 guests, and a texture's make in place. A copy of an app's memory in the import's
//!   place would lose nothing, but costs the bytes at each commit that uses them: 16 ms a frame for
//!   the 88 MB of 36 moving pictures (**measured** on that Windows PC, 2026-12-24), for a loss that
//!   no app has shown.
//! - **A host that refused** ([`NoHold`]'s `Refused`), asked again for [`ASK_MOST`], as where the
//!   vCPUs' threads get no CPU: an import on Windows is a copy then, which writes nothing back. A
//!   texture's make in place goes on with the guest running, counted as above: the runtime has no
//!   other texture over an import, and an app has no way on from one that is refused.
//! - **A hold that ran out**: the host lets the guest run on where a hold lasts too long (QEMU: 5 s
//!   for an x86-64 guest), and says so at the hold's end. By then a write may be lost: the kernel's
//!   write-back leaves the bytes as if the guest had not written, so nothing can find it, and a
//!   second import brings nothing back. So it is counted and logged ([`RAN_OUT_CODE`]).
//! - **A moment between two** ([`REST_LEAST`]). Holds one after the other would stop the guest
//!   for their sum. So one that would begin sooner after the last than that one lasted waits
//!   until the guest ran for as long, from [`REST_LEAST`] to [`REST_MOST`]. Holds that overlap are
//!   one: the guest runs again as the last ends. One waits rather than overlap a hold that has
//!   lasted [`JOIN_MOST`]. No wait lasts longer than [`WAIT_MOST`], so none can hang on a thread
//!   that waits for its own: then the hold begins over the others, as a write would be lost
//!   without it.
//!
//! Counted: the holds ([`HOLDS_CODE`]), their time ([`HELD_CODE`]), the longest
//! ([`HELD_MOST_CODE`]), those longer than [`LONG`] ([`LONG_CODE`]), the most holds and the most
//! time held in a second ([`HOLDS_A_SECOND_CODE`], [`HELD_A_SECOND_CODE`]), the holds whose turn
//! did not come ([`NO_TURN_CODE`]), those the host refused ([`REFUSED_CODE`]), those that ran out
//! ([`RAN_OUT_CODE`]) and the steps done with the guest running ([`UNHELD_CODE`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use metal2vulkan_runtime as rt;

use crate::core::platform::os::clock::{Clock, Deadline, MonoTime};
use crate::core::sync::{Condvar, Mutex};
use crate::counted;
use crate::os::OsClock;

/// The code whose count is the times the guest was held.
pub const HOLDS_CODE: &str = "guest-holds";

/// The code whose count is the microseconds the guest was held, summed.
pub const HELD_CODE: &str = "guest-held-us";

/// The code whose count is the microseconds of the longest hold.
pub const HELD_MOST_CODE: &str = "guest-held-most-us";

/// The code whose count is the holds longer than [`LONG`].
pub const LONG_CODE: &str = "guest-held-long";

/// The code whose count is the holds of the second with the most, the seconds told off from the
/// first hold of each.
pub const HOLDS_A_SECOND_CODE: &str = "guest-holds-most-a-second";

/// The code whose count is the microseconds the guest was held in the second with the most.
pub const HELD_A_SECOND_CODE: &str = "guest-held-most-a-second-us";

/// The code whose count is the holds whose turn did not come.
pub const NO_TURN_CODE: &str = "guest-holds-no-turn";

/// The code whose count is the holds the host refused, or could not carry out.
pub const REFUSED_CODE: &str = "guest-holds-refused";

/// The code whose count is the holds past whose limit the host let the guest run on.
pub const RAN_OUT_CODE: &str = "guest-holds-ran-out";

/// The code whose count is the imports and the textures' makes that wrote bytes of the guest's memory
/// back while it ran.
pub const UNHELD_CODE: &str = "guest-not-held";

/// How long a hold the host refuses is asked for again: a vCPU that was late to leave the guest, or
/// to get back into it after other holds, is on time at the next. QEMU waits 50 ms for the vCPUs at
/// each. On a PC with its CPUs full they took up to 49 ms (**measured** 2026-12-29).
const ASK_MOST: Duration = Duration::from_millis(300);

/// How long after a host refused for [`ASK_MOST`] each further hold is asked for once: many imports in
/// a row would each wait for the same late vCPU.
const REFUSES_FOR: Duration = Duration::from_secs(1);

/// The pause before a refused hold is asked for again, in which the vCPUs run.
const ASK_PAUSE: Duration = Duration::from_millis(5);

/// A hold longer than this is counted by itself: a quarter of a 60 Hz frame.
const LONG: Duration = Duration::from_millis(4);

/// A hold longer than this has a line in the log: the guest's clocks begin to leave one out there
/// (QEMU's `vcpu-gate.h`), and an arm64 macOS panics at 125 ms by them.
const VERY_LONG: Duration = Duration::from_millis(50);

/// How many very long holds, and how many that ran out, have a line each. One that ran out may have
/// cost a write, so a log has more than the first: what each was over and how long it took.
const SAID_MOST: u64 = 16;

/// The least time the guest runs between two holds.
const REST_LEAST: Duration = Duration::from_millis(1);

/// The most time a hold waits after the last for: a 60 Hz frame.
const REST_MOST: Duration = Duration::from_millis(16);

/// The age past which a hold is not overlapped by another.
const JOIN_MOST: Duration = Duration::from_millis(4);

/// The longest a hold waits for its turn.
const WAIT_MOST: Duration = Duration::from_millis(50);

/// A host's way to hold its guest: `true` stops every vCPU of it and answers whether it did, and
/// `false`, after a `true` it answered yes to, lets them go and answers whether none ran since.
/// Holds may overlap, from any threads; the guest runs once every one is let go.
pub type HoldFn = Arc<dyn Fn(bool) -> bool + Send + Sync>;

/// The guests of the process, and the holds of them.
struct Guests {
    /// Each guest's number and its host's way to hold it, `None` where the host has none.
    known: Vec<(u64, Option<HoldFn>)>,
    /// The next guest's number.
    next: u64,
    /// The holds that last.
    held: u32,
    /// When the first of the holds that last began, or the last one's end.
    since: Option<MonoTime>,
    /// How long the guest runs from the end of the last hold before another begins.
    rest: Duration,
    /// When a host last refused for [`ASK_MOST`].
    refused: Option<MonoTime>,
    /// The second the holds are counted in: when it began, its holds and their microseconds.
    second: Option<(MonoTime, u64, u64)>,
    /// The most holds, and the most microseconds held, of a second so far.
    most: (u64, u64),
}

static GUESTS: Mutex<Guests> = Mutex::new(Guests {
    known: Vec::new(),
    next: 0,
    held: 0,
    since: None,
    rest: Duration::ZERO,
    refused: None,
    second: None,
    most: (0, 0),
});

/// A hold ended.
static ENDED: Condvar = Condvar::new();

/// The microseconds of the longest hold so far.
static MOST_US: AtomicU64 = AtomicU64::new(0);

/// A guest of the process, known to [`hold`] until this drops.
#[must_use]
pub struct Guest(u64);

/// Makes a guest known, with its host's way to hold it, where it has one.
pub fn guest(hold: Option<HoldFn>) -> Guest {
    let mut guests = GUESTS.lock();
    let id = guests.next;
    guests.next += 1;
    guests.known.push((id, hold));
    Guest(id)
}

impl Drop for Guest {
    fn drop(&mut self) {
        GUESTS.lock().known.retain(|(id, _)| *id != self.0);
    }
}

/// Whether the process has a guest, and each of them can be held.
fn can_hold() -> bool {
    let guests = GUESTS.lock();
    !guests.known.is_empty() && guests.known.iter().all(|(_, hold)| hold.is_some())
}

/// What the guest is held over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Over {
    /// An import of so many bytes of host memory by their pointer.
    #[cfg(any(windows, test))]
    Import(u64),
    /// The make of a texture in place over such an import.
    Texture,
}

impl std::fmt::Display for Over {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            #[cfg(any(windows, test))]
            Over::Import(len) => write!(f, "an import of {} KiB of its memory", len.div_ceil(1024)),
            Over::Texture => f.write_str("the make of a texture over its memory"),
        }
    }
}

/// The guests held, until this drops.
#[must_use]
pub(crate) struct Held {
    /// What it is held over.
    over: Over,
    /// What lets each go.
    holds: Vec<HoldFn>,
    /// When it began.
    began: MonoTime,
}

/// Why no guest is held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NoHold {
    /// The process has none.
    NoGuest,
    /// The host has no way to hold one.
    NoWay,
    /// The host refused.
    Refused,
}

/// Holds every guest of the process over `over`, until the answer drops: from here on none of their
/// vCPUs writes a byte. It waits for its turn first (the module's docs, "A moment between two"), and
/// asks a host that refuses for [`ASK_MOST`]. Else none is held.
pub(crate) fn hold(over: Over) -> Result<Held, NoHold> {
    if GUESTS.lock().known.is_empty() {
        return Err(NoHold::NoGuest);
    }
    if !can_hold() {
        return Err(NoHold::NoWay);
    }
    let clock = OsClock::new();
    let until = clock.now_mono().saturating_add(WAIT_MOST);
    let holds: Vec<HoldFn> = {
        let mut guests = GUESTS.lock();
        while let Some(turn) = guests.turn(clock.now_mono(), until) {
            if clock.now_mono() >= until {
                crate::answer::count_measure(NO_TURN_CODE);
                break;
            }
            if guests.held > 0 {
                clock.wait_until(&ENDED, &mut guests, Deadline::Mono(turn));
            } else {
                parking_lot::MutexGuard::unlocked(&mut guests, || {
                    clock.sleep_until(Deadline::Mono(turn));
                });
            }
        }
        guests.held += 1;
        if guests.held == 1 {
            guests.since = Some(clock.now_mono());
        }
        (guests.known.iter())
            .filter_map(|(_, hold)| hold.clone())
            .collect()
    };
    let mut held = Held {
        over,
        holds: Vec::with_capacity(holds.len()),
        began: clock.now_mono(),
    };
    for hold in holds {
        let asked = clock.now_mono();
        let refused = GUESTS.lock().refused;
        let once = refused.is_some_and(|at| asked.saturating_duration_since(at) < REFUSES_FOR);
        let until = asked.saturating_add(if once { Duration::ZERO } else { ASK_MOST });
        while !hold(true) {
            if clock.now_mono() >= until {
                if !once {
                    GUESTS.lock().refused = Some(clock.now_mono());
                }
                counted!(
                    warn,
                    REFUSED_CODE,
                    "the guest did not stand still in time for {over} ({REFUSED_CODE}), counted \
                     from here"
                );
                return Err(NoHold::Refused);
            }
            clock.sleep_until(Deadline::Mono(clock.now_mono().saturating_add(ASK_PAUSE)));
        }
        held.holds.push(hold);
    }
    crate::answer::count_measure(HOLDS_CODE);
    Ok(held)
}

/// Counts `over`, done while the guest ran, as the host refused to hold it or has no way to.
fn unheld(over: Over, why: NoHold) {
    let why = match why {
        NoHold::Refused => "did not stand still in time",
        NoHold::NoGuest | NoHold::NoWay => "can't be held still on this host",
    };
    counted!(
        warn,
        UNHELD_CODE,
        "the guest {why}, so a write of its own during {over} may be lost ({UNHELD_CODE}), counted \
         from here"
    );
}

/// Holds the guests over an import by their pointer of the `len` bytes of whole pages at `at`, on
/// Windows, whose kernel writes some of them back: as [`over_import`] answers. What of the pages is
/// not in memory, or not in this view of it yet, comes before the guest is asked to stand still
/// ([`crate::os::bring_in`]), as else the guest stands still while the import brings it in.
///
/// # Safety
///
/// The bytes are mapped and readable until this returns.
#[cfg(windows)]
pub(crate) unsafe fn hold_over_import(
    at: std::ptr::NonNull<u8>,
    len: u64,
) -> Result<Option<Held>, &'static str> {
    // SAFETY: the caller's.
    unsafe { crate::os::bring_in(at, len) };
    over_import(len)
}

/// The hold over an import of `len` bytes, or none where the process has no guest, or one that the
/// host has no way to hold, which is counted. `Err`, why in words, where the host refused and the
/// import is to be a copy instead.
#[cfg(any(windows, test))]
fn over_import(len: u64) -> Result<Option<Held>, &'static str> {
    match hold(Over::Import(len)) {
        Ok(held) => Ok(Some(held)),
        Err(NoHold::NoGuest) => Ok(None),
        Err(NoHold::NoWay) => {
            unheld(Over::Import(len), NoHold::NoWay);
            Ok(None)
        }
        Err(NoHold::Refused) => Err("the guest did not stand still for an import by their pointer"),
    }
}

impl Guests {
    /// Until when a hold that would begin at `now` and waits no longer than `until` waits, a hold's
    /// end first where one lasts; `None` where it may begin.
    fn turn(&self, now: MonoTime, until: MonoTime) -> Option<MonoTime> {
        let since = self.since?;
        let turn = match self.held {
            0 => since.saturating_add(self.rest),
            _ if now.saturating_duration_since(since) < JOIN_MOST => return None,
            _ => return Some(until),
        };
        (turn > now).then_some(turn.min(until))
    }

    /// Counts a hold of `us` microseconds that ended at `now` in its second, and a new most.
    fn count_in_second(&mut self, now: MonoTime, us: u64) {
        const SECOND: Duration = Duration::from_secs(1);
        let (began, holds, held) = (self.second)
            .filter(|(began, ..)| now.saturating_duration_since(*began) < SECOND)
            .unwrap_or((now, 0, 0));
        let (holds, held) = (holds + 1, held.saturating_add(us));
        self.second = Some((began, holds, held));
        let most = (self.most.0.max(holds), self.most.1.max(held));
        crate::answer::count_measure_by(HOLDS_A_SECOND_CODE, most.0 - self.most.0);
        crate::answer::count_measure_by(HELD_A_SECOND_CODE, most.1 - self.most.1);
        self.most = most;
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        let any = !self.holds.is_empty();
        let mut ran_out = false;
        for hold in self.holds.drain(..) {
            ran_out |= !hold(false);
        }
        let now = OsClock::new().now_mono();
        let lasted = now.saturating_duration_since(self.began);
        if ran_out {
            crate::answer::count_kind(RAN_OUT_CODE);
        }
        if let Some((level, line)) = said_of(self.over, lasted, ran_out) {
            log::log!(level, "{line}");
        }
        let mut guests = GUESTS.lock();
        guests.held = guests.held.saturating_sub(1);
        if guests.held == 0 {
            let began = guests.since.unwrap_or(self.began);
            guests.rest = now
                .saturating_duration_since(began)
                .clamp(REST_LEAST, REST_MOST);
            guests.since = Some(now);
        }
        if any {
            guests.count_in_second(now, us(lasted));
        }
        drop(guests);
        ENDED.notify_all();
        if any {
            count(lasted);
        }
    }
}

/// `lasted` in microseconds.
fn us(lasted: Duration) -> u64 {
    u64::try_from(lasted.as_micros()).unwrap_or(u64::MAX)
}

/// The line on a hold over `over` that lasted `lasted`, where it has one, and its level: one that
/// `ran_out`, or a very long one, each until there were [`SAID_MOST`] of its kind. Only the first that
/// ran out is a warning, as the logger writes one a kind.
fn said_of(over: Over, lasted: Duration, ran_out: bool) -> Option<(log::Level, String)> {
    static RAN_OUT: AtomicU64 = AtomicU64::new(0);
    static LASTED: AtomicU64 = AtomicU64::new(0);
    if !ran_out && lasted < VERY_LONG {
        return None;
    }
    let said = if ran_out { &RAN_OUT } else { &LASTED };
    let before = said.fetch_add(1, Ordering::Relaxed);
    if before >= SAID_MOST {
        return None;
    }
    let level = if ran_out && before == 0 {
        log::Level::Warn
    } else {
        log::Level::Info
    };
    let ms = lasted.as_millis();
    let line = if ran_out {
        format!(
            "the guest could not be held still to the end of {over}: a write of its own in the \
             {ms} ms before this may be lost ({RAN_OUT_CODE}; the first {SAID_MOST} have a line)"
        )
    } else {
        format!(
            "the guest stood still for {ms} ms, for {over} ({HELD_MOST_CODE}; the first \
             {SAID_MOST} so long have a line)"
        )
    };
    Some((level, line))
}

/// Counts a hold that lasted `lasted`.
fn count(lasted: Duration) {
    let us = us(lasted);
    crate::answer::count_measure_by(HELD_CODE, us);
    let most = MOST_US.fetch_max(us, Ordering::Relaxed);
    crate::answer::count_measure_by(HELD_MOST_CODE, us.saturating_sub(most));
    if lasted > LONG {
        crate::answer::count_measure(LONG_CODE);
    }
}

/// The fence of a make in place that holds the guest over the copy of the texture's bytes out and
/// back. Where the guest can't be held the make goes on, counted ([`UNHELD_CODE`]).
#[derive(Default)]
pub(crate) struct HoldFence {
    held: Option<Held>,
}

impl rt::RestoreFence for HoldFence {
    fn before(&mut self) -> Result<(), &'static str> {
        self.held = match hold(Over::Texture) {
            Ok(held) => Some(held),
            Err(NoHold::NoGuest) => None,
            Err(why @ (NoHold::NoWay | NoHold::Refused)) => {
                unheld(Over::Texture, why);
                None
            }
        };
        Ok(())
    }

    fn after(&mut self) {
        self.held = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::answer::counted;
    use std::sync::atomic::AtomicI64;

    /// The tests share the process's guests: one at a time.
    static ONE: Mutex<()> = Mutex::new(());

    /// A guest whose holds are counted, `answers` its host's answer to each.
    fn counting(answers: bool) -> (Guest, Arc<AtomicI64>) {
        let depth = Arc::new(AtomicI64::new(0));
        let told = Arc::clone(&depth);
        let hold: HoldFn = Arc::new(move |on| {
            if on && !answers {
                return false;
            }
            told.fetch_add(if on { 1 } else { -1 }, Ordering::SeqCst);
            true
        });
        (guest(Some(hold)), depth)
    }

    /// The log says of each hold that ran out what it was over and how long it took, and of each very
    /// long one, up to so many of each kind, and nothing of a short one.
    #[test]
    fn a_hold_that_ran_out_says_over_what_and_how_long() {
        let _one = ONE.lock();
        let ms = Duration::from_millis;
        assert_eq!(said_of(Over::Import(1 << 26), ms(49), false), None);
        for n in 0..SAID_MOST {
            let (level, line) = said_of(Over::Import(1 << 26), ms(262), true).expect("said");
            let first = n == 0;
            assert_eq!(level == log::Level::Warn, first, "{line}");
            assert!(line.contains("an import of 65536 KiB"), "{line}");
            assert!(
                line.contains("262 ms") && line.contains(RAN_OUT_CODE),
                "{line}"
            );
        }
        assert_eq!(said_of(Over::Import(1 << 26), ms(262), true), None);
        let (level, line) = said_of(Over::Texture, ms(60), false).expect("of another kind");
        assert_eq!(level, log::Level::Info);
        assert!(line.contains("60 ms, for the make of a texture"), "{line}");
    }

    /// A host that refuses at first is asked again, and one that goes on refusing is counted and
    /// leaves the guest running.
    #[test]
    fn a_refused_hold_is_asked_for_again() {
        let _one = ONE.lock();
        let refusals = Arc::new(AtomicI64::new(3));
        let left = Arc::clone(&refusals);
        let hold_fn: HoldFn = Arc::new(move |on| !on || left.fetch_sub(1, Ordering::SeqCst) <= 0);
        let _guest = guest(Some(hold_fn));
        let refused = counted(REFUSED_CODE);
        assert!(hold(Over::Texture).is_ok(), "held at the fourth try");
        assert_eq!(counted(REFUSED_CODE), refused);
        refusals.store(i64::MAX, Ordering::SeqCst);
        assert_eq!(hold(Over::Texture).err(), Some(NoHold::Refused));
        assert_eq!(counted(REFUSED_CODE), refused + 1);
        refusals.store(1, Ordering::SeqCst);
        assert_eq!(hold(Over::Texture).err(), Some(NoHold::Refused));
        assert!(hold(Over::Texture).is_ok(), "asked once each, for a while");
        GUESTS.lock().refused = None;
    }

    /// A hold past whose limit the host let the guest run on is counted, once each, and one that
    /// lasted is not.
    #[test]
    fn a_hold_that_ran_out_is_counted() {
        let _one = ONE.lock();
        let lasts = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let answer = Arc::clone(&lasts);
        let _guest = guest(Some(Arc::new(move |on| {
            on || answer.load(Ordering::SeqCst)
        })));
        let ran_out = counted(RAN_OUT_CODE);
        drop(hold(Over::Texture).expect("held"));
        assert_eq!(counted(RAN_OUT_CODE), ran_out);
        lasts.store(false, Ordering::SeqCst);
        drop(hold(Over::Texture).expect("held"));
        assert_eq!(counted(RAN_OUT_CODE), ran_out + 1);
    }

    /// Every guest is held while a hold lasts and none after it; one the host cannot hold leaves
    /// every one running; and a process with none, or with one of no way to hold it, holds none.
    #[test]
    fn a_hold_holds_every_guest_or_none() {
        let _one = ONE.lock();
        assert_eq!(hold(Over::Texture).err(), Some(NoHold::NoGuest));
        let (first, one) = counting(true);
        let (second, two) = counting(true);
        let depths = || (one.load(Ordering::SeqCst), two.load(Ordering::SeqCst));
        let held = hold(Over::Texture).expect("both held");
        assert_eq!(depths(), (1, 1));
        drop(held);
        assert_eq!(depths(), (0, 0));
        let (refuses, three) = counting(false);
        assert!(can_hold() && hold(Over::Texture).is_err(), "one refused");
        assert_eq!((depths(), three.load(Ordering::SeqCst)), ((0, 0), 0));
        drop(refuses);
        let unheld = guest(None);
        assert!(!can_hold(), "one has no way");
        assert_eq!(hold(Over::Texture).err(), Some(NoHold::NoWay));
        drop(unheld);
        assert!(hold(Over::Texture).is_ok());
        drop((first, second));
        assert!(!can_hold());
    }

    /// Over an import of any size the guest is held. Where the host refuses the answer is a copy;
    /// where it has no way to hold the guest the import goes on, counted.
    #[test]
    fn an_import_is_held_over_or_copied_or_counted() {
        let _one = ONE.lock();
        let unheld = counted(UNHELD_CODE);
        assert!(matches!(over_import(1), Ok(None)));
        let (first, depth) = counting(true);
        let held = over_import(8 << 30).expect("held over");
        assert_eq!(depth.load(Ordering::SeqCst), 1);
        drop(held);
        assert_eq!(depth.load(Ordering::SeqCst), 0);
        drop(first);
        let (refuses, _) = counting(false);
        assert!(over_import(1).is_err());
        assert_eq!(counted(UNHELD_CODE), unheld);
        drop(refuses);
        let _no_way = guest(None);
        assert!(matches!(over_import(1), Ok(None)));
        assert_eq!(counted(UNHELD_CODE), unheld + 1);
    }

    /// Between two holds the guest runs for as long as the first held it.
    #[test]
    fn the_guest_runs_between_two_holds() {
        let _one = ONE.lock();
        let (_guest, _) = counting(true);
        let first = hold(Over::Texture).expect("held");
        std::thread::sleep(Duration::from_millis(10));
        // Read before each end: a thread that loses its CPU after one would read it late.
        let clock = OsClock::new();
        let ended = clock.now_mono();
        drop(first);
        let second = hold(Over::Texture).expect("held again");
        let ran = clock.now_mono().saturating_duration_since(ended);
        assert!(ran >= Duration::from_millis(9), "no rest: {ran:?}");
        std::thread::sleep(REST_MOST * 3);
        let ended = clock.now_mono();
        drop(second);
        drop(hold(Over::Texture).expect("its turn came, however long the last one was"));
        let ran = clock.now_mono().saturating_duration_since(ended);
        assert!(ran >= REST_MOST, "{ran:?}");
    }

    /// A hold does not overlap one that has lasted long, but where that one does not end.
    #[test]
    #[allow(clippy::disallowed_methods)] // a test's helper thread, which calls no driver
    fn a_hold_waits_for_a_long_one_and_not_for_ever() {
        let _one = ONE.lock();
        let (_guest, depth) = counting(true);
        let first = hold(Over::Texture).expect("held");
        std::thread::sleep(JOIN_MOST * 2);
        let asked = OsClock::new().now_mono();
        let second = hold(Over::Texture).expect("held over the long one");
        let waited = OsClock::new().now_mono().saturating_duration_since(asked);
        assert!(waited >= WAIT_MOST, "it waited {waited:?} for its turn");
        assert_eq!(depth.load(Ordering::SeqCst), 2);
        drop(second);
        assert_eq!(depth.load(Ordering::SeqCst), 1, "the first still holds");
        drop(first);
        // The other thread may get no CPU for a while on a busy machine, and is late then with no
        // fault of the hold's: one that never hears of the end is late each time.
        let on_time = (0..20).any(|_| {
            let first = hold(Over::Texture).expect("held");
            std::thread::sleep(JOIN_MOST * 2);
            let other = std::thread::spawn(|| {
                let asked = OsClock::new().now_mono();
                drop(hold(Over::Texture).expect("held"));
                OsClock::new().now_mono().saturating_duration_since(asked)
            });
            std::thread::sleep(WAIT_MOST / 5);
            drop(first);
            other.join().expect("joined") < WAIT_MOST
        });
        assert!(on_time, "its turn never came as the long one ended");
        assert_eq!(depth.load(Ordering::SeqCst), 0);
    }

    /// The most holds of a second, and the most time held in one, are of one second each.
    #[test]
    fn the_busiest_second_is_counted() {
        let mut guests = Guests {
            known: Vec::new(),
            next: 0,
            held: 0,
            since: None,
            rest: Duration::ZERO,
            refused: None,
            second: None,
            most: (0, 0),
        };
        let at = |ms: u64| MonoTime::from_nanos(ms * 1_000_000);
        for (ms, us) in [(0, 100), (10, 100), (999, 100), (1_000, 700), (1_001, 50)] {
            guests.count_in_second(at(ms), us);
        }
        assert_eq!(guests.most, (3, 750));
    }

    /// The fence holds the guest from its opening to its close, and lets the make go on and counts
    /// it where a guest runs meanwhile.
    #[test]
    fn the_fence_holds_the_guest_or_counts_the_make() {
        use rt::RestoreFence as _;
        let _one = ONE.lock();
        let unheld = counted(UNHELD_CODE);
        let mut fence = HoldFence::default();
        assert_eq!(fence.before(), Ok(()), "no guest writes");
        let (held, depth) = counting(true);
        assert_eq!(fence.before(), Ok(()));
        assert_eq!(depth.load(Ordering::SeqCst), 1);
        fence.after();
        assert_eq!(depth.load(Ordering::SeqCst), 0);
        assert_eq!(counted(UNHELD_CODE), unheld);
        drop(held);
        let _runs = guest(None);
        assert_eq!(fence.before(), Ok(()));
        fence.after();
        assert_eq!(counted(UNHELD_CODE), unheld + 1);
    }
}
