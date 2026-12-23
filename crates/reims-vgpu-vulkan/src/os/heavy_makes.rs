//! The driver's compiles in the VM's process that may take much of the host's memory: beside one
//! of them another begins only where the host's free memory holds both ([`HeavyMakes`]).
//!
//! A pipeline's driver compile runs in the process on a compile thread, or on a command buffer's
//! walk, up to the compile helper's bound. Below that bound one compile can still take hundreds of
//! MiB while it runs: opening a picture in a guest's viewer took QEMU's private memory from 508 to
//! 2,597 MiB within 4 s, with three compiles of a machine learning framework's kernels running at
//! once, and back to 551 MiB once they had ended (**measured** on a Radeon 780M, RADV). The
//! compile threads run up to six at once. On a host short of memory its OOM killer then takes the
//! largest process, which is the VM.
//!
//! **What counts.** A make names the bytes its driver compile may take ([`HeavyMakes::make`]). One
//! under [`HEAVY`] is not held, counted or locked for.
//!
//! **What is admitted** ([`admits`]). With no heavy make running, always, so one always runs and
//! nothing deadlocks: a heavy make waits for nothing but other heavy makes' ends and the host's
//! room. Beside others, where the room holds what they may take and what it may take. What they
//! took so far is out of the room already and counted again, as how much of it is theirs is not
//! known: near the limit a make may wait that would have fit. Where the OS does not say the room,
//! one runs at a time.
//!
//! **The room** is the one the compile helper's processes are admitted by
//! ([`super::compile_helper::room_of_host`]), read again every [`ROOM_POLL`] while a make waits. A
//! heavy make alone reads nothing.
//!
//! **In order.** Makes that wait begin in the order they asked. One waits on its own thread, as it
//! would for a longer compile, so what the compile pool leaves free for other work stays free.
//!
//! **At the exit.** Once the process's exit began ([`crate::exit_gate`]), the makes that wait begin
//! at once, as the exit waits for each make in progress.

use std::collections::VecDeque;
use std::time::Duration;

use crate::core::platform::os::{Clock as _, Deadline, MonoTime};
use crate::core::sync::{Condvar, Mutex};
use crate::os::OsClock;

/// The least a driver compile may take to be held to the host's room: under it, six at once are
/// under 768 MiB.
const HEAVY: u64 = 128 << 20;

/// How often a make that waits looks for the process's exit.
const POLL: Duration = Duration::from_millis(100);

/// How often the first make that waits reads the host's room again: a read walks the guest's
/// RAM's pages.
const ROOM_POLL: Duration = Duration::from_secs(1);

/// The counts line's code for the heavy makes. No degradation.
const MAKES: &str = "heavy-makes";
/// The counts line's code for the heavy makes that waited for the host's room.
const WAITED: &str = "heavy-makes-waited";
/// The counts line's code for the time they waited, in milliseconds.
const WAITED_MS: &str = "heavy-makes-waited-ms";

/// The process's heavy makes.
pub(crate) static HEAVY_MAKES: HeavyMakes = HeavyMakes::new(super::compile_helper::room_of_host);

/// The heavy makes running and waiting, and how the host's room is read (the module docs).
pub(crate) struct HeavyMakes {
    state: Mutex<State>,
    /// A make ended, or the first that waited began.
    changed: Condvar,
    room: fn() -> Option<u64>,
}

/// What the makes share.
struct State {
    /// How many run, and the bytes they may take together.
    running: usize,
    bytes: u64,
    /// Those that wait, by the number each took, in order.
    waiting: VecDeque<u64>,
    next: u64,
}

/// A heavy make running, until this drops, its compile returned or unwound.
struct Running<'a> {
    makes: &'a HeavyMakes,
    bytes: u64,
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        {
            let mut state = self.makes.state.lock();
            state.running -= 1;
            state.bytes -= self.bytes;
        }
        self.makes.changed.notify_all();
    }
}

/// Whether a make that may take `bytes` begins beside `running` others that may take `held`
/// together, where the host has `room` free: always beside none, else where the room holds them all.
/// No room said is none.
fn admits(running: usize, held: u64, bytes: u64, room: impl FnOnce() -> Option<u64>) -> bool {
    running == 0 || room().is_some_and(|room| held.saturating_add(bytes) <= room)
}

impl HeavyMakes {
    const fn new(room: fn() -> Option<u64>) -> HeavyMakes {
        HeavyMakes {
            state: Mutex::new(State {
                running: 0,
                bytes: 0,
                waiting: VecDeque::new(),
                next: 0,
            }),
            changed: Condvar::new(),
            room,
        }
    }

    /// Runs `make`, whose driver compile may take `bytes` of the host's memory, on this thread:
    /// at once where that is under [`HEAVY`], else once it is admitted (the module docs).
    pub(crate) fn make<R>(&self, bytes: u64, make: impl FnOnce() -> R) -> R {
        let _running = (bytes >= HEAVY).then(|| self.begin(bytes));
        make()
    }

    /// Waits until a make of `bytes` is admitted, and counts it running.
    fn begin(&self, bytes: u64) -> Running<'_> {
        crate::answer::count_kind(MAKES);
        let mut state = self.state.lock();
        if !state.waiting.is_empty() || !admits(state.running, state.bytes, bytes, self.room) {
            let clock = OsClock::new();
            let began = clock.now_mono();
            let number = state.next;
            state.next += 1;
            state.waiting.push_back(number);
            let mut read = (began, state.running);
            loop {
                let now = clock.now_mono();
                let poll = Deadline::Mono(now.saturating_add(POLL));
                clock.wait_until(&self.changed, &mut state, poll);
                if crate::exit_gate::closed() {
                    break;
                }
                if state.waiting.front() != Some(&number) {
                    continue;
                }
                let now = clock.now_mono();
                if !due(read, state.running, now) {
                    continue;
                }
                read = (now, state.running);
                if admits(state.running, state.bytes, bytes, self.room) {
                    break;
                }
            }
            state.waiting.retain(|&n| n != number);
            let waited = clock.now_mono().saturating_duration_since(began);
            waited_line(bytes, waited, state.running);
        }
        state.running += 1;
        state.bytes += bytes;
        drop(state);
        // The next that waits is first now.
        self.changed.notify_all();
        Running { makes: self, bytes }
    }
}

/// Whether the first make that waits asks for the room again at `now`, with `running` makes
/// running: [`ROOM_POLL`] after its last read, or as soon as a make ended since.
fn due((at, ran): (MonoTime, usize), running: usize, now: MonoTime) -> bool {
    running < ran || now.saturating_duration_since(at) >= ROOM_POLL
}

/// Counts a make's wait, and logs it, the first of the process at info.
fn waited_line(bytes: u64, waited: Duration, running: usize) {
    crate::answer::count_kind(WAITED);
    let ms = u64::try_from(waited.as_millis()).unwrap_or(u64::MAX);
    crate::answer::count_kind_by(WAITED_MS, ms);
    log::info!(
        kind:% = WAITED;
        "a pipeline's driver compile that may take {} MiB waited {ms} ms for the host's free \
         memory, and begins beside {running} others",
        bytes >> 20,
    );
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, mpsc};

    use super::*;

    const MIB: u64 = 1 << 20;

    /// `threads` makes of `bytes` handed over at once: the most that ran together.
    fn most_at_once(makes: &HeavyMakes, threads: usize, bytes: u64) -> usize {
        let (running, most, ready) = (
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            Barrier::new(threads),
        );
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    ready.wait();
                    makes.make(bytes, || {
                        let now = running.fetch_add(1, Ordering::SeqCst) + 1;
                        most.fetch_max(now, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(30));
                        running.fetch_sub(1, Ordering::SeqCst);
                    });
                });
            }
        });
        most.into_inner()
    }

    /// Six heavy makes at once on a host with room for one run one after another, each of them,
    /// and with room for two never three at once.
    #[test]
    fn heavy_makes_run_side_by_side_only_as_the_room_holds_them() {
        let one = HeavyMakes::new(|| Some(800 * MIB));
        assert_eq!(most_at_once(&one, 6, 700 * MIB), 1);
        let two = HeavyMakes::new(|| Some(1500 * MIB));
        assert!(most_at_once(&two, 6, 700 * MIB) <= 2);
    }

    /// With no room at all, and where the OS says none, each make runs still, one at a time.
    #[test]
    fn a_heavy_make_alone_always_runs() {
        let rooms: [fn() -> Option<u64>; 2] = [|| Some(0), || None];
        for room in rooms {
            assert_eq!(most_at_once(&HeavyMakes::new(room), 3, 700 * MIB), 1);
        }
    }

    /// Where the room is ample no make waits: all six are inside their makes together, which each
    /// waits for before it ends.
    #[test]
    fn with_ample_room_no_heavy_make_waits() {
        let makes = HeavyMakes::new(|| Some(64 << 30));
        let together = Barrier::new(6);
        std::thread::scope(|scope| {
            for _ in 0..6 {
                scope.spawn(|| makes.make(700 * MIB, || together.wait()));
            }
        });
        assert_eq!(makes.state.lock().next, 0, "a make took a number to wait");
    }

    /// A light make runs beside a heavy one with no room, and reads no room.
    #[test]
    fn a_light_make_never_waits_and_reads_no_room() {
        let makes = HeavyMakes::new(|| panic!("the room was read"));
        makes.make(700 * MIB, || {
            let ran = Cell::new(0);
            makes.make(HEAVY - 1, || ran.set(ran.get() + 1));
            makes.make(0, || ran.set(ran.get() + 1));
            assert_eq!(ran.get(), 2);
        });
    }

    /// A make that waits begins once another process gives memory back, with no make ended.
    #[test]
    fn a_make_that_waits_reads_the_room_again() {
        static ROOM: AtomicU64 = AtomicU64::new(0);
        let makes = HeavyMakes::new(|| Some(ROOM.load(Ordering::SeqCst)));
        let (began, begins) = mpsc::channel();
        makes.make(700 * MIB, || {
            std::thread::scope(|scope| {
                scope.spawn(|| makes.make(700 * MIB, || began.send(()).unwrap()));
                assert!(begins.recv_timeout(Duration::from_millis(300)).is_err());
                ROOM.store(4096 * MIB, Ordering::SeqCst);
                begins.recv_timeout(Duration::from_secs(20)).unwrap();
            });
        });
    }

    /// A make that unwinds leaves its place, so the next is alone.
    #[test]
    fn a_make_that_unwinds_ends() {
        let makes = Arc::new(HeavyMakes::new(|| Some(0)));
        let inner = Arc::clone(&makes);
        let unwound = std::thread::spawn(move || inner.make(700 * MIB, || panic!("a compile")));
        assert!(unwound.join().is_err());
        makes.make(700 * MIB, || {});
        assert_eq!(makes.state.lock().running, 0);
    }
}
