//! What a slow guest answer or a window's late frame ran over, for reims-vgpu's
//! `graphics::slow_answers`, which is told of each ring-0 answer the host gave a frame or more after
//! its make (reims-vgpu-graphics' `Host::answer_slow`), and its `graphics::late_frames` ([`met`]).
//! A diagnostic: which lines the host writes is free under the contract.
//!
//! - **The makes of rt's pool.** rt tells the device's `BlockMappings` (`super::fault`'s
//!   `Allocations`) of each allocation of its pool right after it made it, on the thread that made
//!   it: the block-maker thread's makes ahead of need, a take's make on the take's thread, and
//!   each class's first in the device's make. [`pool_made`] keeps the last [`KEPT`]
//!   ([`PoolMake`]): when each began and ended, on rt's host clock (`rt::host_time`), from the
//!   start and the length of its make that rt's `AllocationInfo` gives with its allocation's
//!   length and storage mode, the thread rt told it on, the one that made it, and how long of it
//!   that thread was on a CPU at most ([`PoolMake::cpu`]); a clone of the thread's handle, a read
//!   of its CPU time and an uncontended lock a make. An answer counts as over a make where the
//!   make ran during it, from its start to its end ([`pool_makes_met`]): one that began before
//!   the ask, or ended inside the answer, among them. rt tells of a make only once it ended, so a
//!   make still running when the answer is read is not among them.
//! - **A slow make by itself.** A make of [`SLOW_MAKE_NS`] or more, whether an answer ran over it
//!   or not, is counted with its nanoseconds, by its storage mode and by whether it took
//!   [`LONG_MAKE_NS`] ([`SLOW_MAKES_CODES`]), and logged at info: the first, every tenth after it,
//!   and each of [`LONG_MAKE_NS`] or more, which a guest's user sees as a stop ([`slow_line`]). The
//!   line goes on with why rt made it and what its pool held then ([`Why`]), and ends with who
//!   asked rt for memory last before the make began, and with the memory the host has available
//!   after it.
//! - **Who asked.** rt says why it made an allocation, and not whose take left none ready or
//!   found no room. So the library notes each block it asks rt for just before the call
//!   ([`asking`]): for what, its length and when, the last [`ASKS`] of each storage mode. A make's
//!   line names the last one of its storage mode from before its start and how long before that
//!   was: one within a fraction of a millisecond set the make off, and one long before it says that
//!   rt asked for memory of its own, as for a command buffer's staging.
//! - **Reading a make's time on a CPU.** It is an upper bound: it holds what the thread did since
//!   its make before too, on rt's block-maker thread the frees between the two. A make that was
//!   hardly on a CPU waited for something; one that was on a CPU for most of its length worked,
//!   unless a long free came just before it. On Windows the time counts in steps of 15.6 ms, so a
//!   make of a few steps says little.
//! - **The first-use waits of compute pipelines.** rt keeps its last 256 ended makes of a compute
//!   kernel's `VkPipeline` for a dispatch's variant, whoever started it (a state's create, its
//!   finish, a make ahead or a dispatch's first use), with when each began and ended, how many
//!   dispatches waited for it (its first-use waits) and when the earliest of them began (rt's
//!   `Counters::variant_makes`). A compute state's main pipeline is one of those variants: the
//!   dispatches that waited for it, for the make its finish started or for one of their own, are
//!   among rt's `Metrics::first_use_unfinished_waits`, and those that waited for any other variant
//!   are its `Metrics::first_use_variant_waits`. [`first_use_waits_met`] reads them, only for a
//!   slow answer, and counts each make's waits once: the compute dispatches' share of the two.
//!   A draw that waits for a render state's main pipeline waits for no variant make, and is not
//!   among them.
//! - **The makes of render pipelines and of textures.** The platform times each of its makes of a
//!   render state (`super::render_pipeline`) and of a texture (`super::texture`), of which
//!   [`render_made`] keeps the last [`KEPT`]'s start and end in atomics, and [`texture_made`] the
//!   last [`TEXTURES`]', with about their bytes, for [`met`] alone. A make a state finishes later, on rt's thread, is not among them.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::Thread;

use metal2vulkan_runtime as rt;

use crate::answer::Counter;
use crate::core::num::{ToU64 as _, ToUsize as _};
use crate::core::sync::Mutex;

/// The log target of a slow make's line.
const TARGET: &str = "reims_vgpu_vulkan::rt_platform";

/// The codes of the makes of rt's pool that took 20 to 100 ms and those that took longer, each of
/// a Shared and of a Private allocation: how many, and their nanoseconds in all. No degradation.
pub const SLOW_MAKES_CODES: [[&str; 2]; 4] = [
    ["rt-pool-makes-20ms-shared", "rt-pool-makes-20ms-shared-ns"],
    [
        "rt-pool-makes-20ms-private",
        "rt-pool-makes-20ms-private-ns",
    ],
    [
        "rt-pool-makes-100ms-shared",
        "rt-pool-makes-100ms-shared-ns",
    ],
    [
        "rt-pool-makes-100ms-private",
        "rt-pool-makes-100ms-private-ns",
    ],
];

/// The asks for a block of rt's that [`asking`] keeps of each storage mode.
const ASKS: usize = 256;

/// The makes of rt's pool [`pool_made`] keeps: the last 16.
pub const KEPT: usize = 16;

/// How long a make of rt's pool takes, in nanoseconds, to be logged by itself: 20 ms.
const SLOW_MAKE_NS: u64 = 20_000_000;

/// How long a make of rt's pool takes, in nanoseconds, to be logged whatever its number: 100 ms.
const LONG_MAKE_NS: u64 = 100_000_000;

/// How a line names a thread that has no name.
pub const UNNAMED: &str = "an unnamed thread";

/// A make of rt's pool, as [`pool_made`] keeps it.
#[derive(Clone, Debug)]
pub struct PoolMake {
    /// When it began, on rt's host clock (rt's `AllocationInfo::make_start`).
    pub began: u64,
    /// When it ended, on rt's host clock: its start and its length (rt's
    /// `AllocationInfo::make_nanos`), just before rt told the device's `BlockMappings` of it.
    pub ended: u64,
    /// Its allocation's length, in bytes.
    pub len: u64,
    /// The storage mode of its blocks.
    pub class: rt::MemoryClass,
    /// The thread that made it, which rt told it on.
    pub thread: Thread,
    /// The most of its nanoseconds its thread can have been on a CPU (the module's docs): what the
    /// thread's CPU time grew since rt told it of its make before, or since it started, as rt
    /// tells of a make only once it ended, and no more than the make's length, which it is where
    /// the OS gives no CPU time.
    pub cpu: u64,
}

impl PoolMake {
    /// Its length, its time on a CPU, its storage mode, its bytes and its thread, as a line gives
    /// them.
    pub fn words(&self) -> String {
        format!(
            "{:.3} ms, at most {:.3} of them on a CPU, a {:?} {:.3} MiB on {}",
            self.ended.saturating_sub(self.began) as f64 / 1e6,
            self.cpu as f64 / 1e6,
            self.class,
            self.len as f64 / f64::from(1u32 << 20),
            self.thread.name().unwrap_or(UNNAMED)
        )
    }
}

/// Why rt made an allocation of its pool, and what the pool held as the make began.
#[derive(Clone, Copy, Debug)]
pub(super) struct Why {
    /// What asked for it (rt's `AllocationInfo::make_cause`).
    pub cause: rt::MakeCause,
    /// How many allocations of its storage mode the pool held, it not among them (rt's
    /// `AllocationInfo::held`).
    pub held: u64,
    /// Their bytes (rt's `AllocationInfo::held_len`).
    pub held_len: u64,
}

impl Why {
    /// It as a line gives it.
    fn words(&self) -> String {
        let cause = match self.cause {
            rt::MakeCause::DeviceMade => "as the device was made",
            rt::MakeCause::Ahead => "ahead of need",
            rt::MakeCause::Awaited => "for a take that waited for it",
            rt::MakeCause::Take => "in a take, on its thread",
            rt::MakeCause::Replay => "for a replay",
            _ => "for a cause this library does not know",
        };
        format!(
            "made {cause}, with {} of its storage mode held, {:.3} MiB",
            self.held,
            self.held_len as f64 / f64::from(1u32 << 20)
        )
    }
}

thread_local! {
    /// This thread's CPU time, in nanoseconds, as rt last told it of a make of its own.
    static CPU_TOLD: Cell<u64> = const { Cell::new(0) };
}

/// The makes of textures kept: more than a frame of a guest's desktop makes.
const TEXTURES: usize = 128;

/// The last `N` makes of a kind, each its start, its end and its bytes, and how many there were.
/// Two makes that end at once, or a read during one's store, can mix two makes' numbers: a
/// diagnostic's error.
struct Last<const N: usize> {
    made: [[AtomicU64; 3]; N],
    count: AtomicU64,
}

impl<const N: usize> Last<N> {
    const fn new() -> Self {
        Last {
            made: [const { [const { AtomicU64::new(0) }; 3] }; N],
            count: AtomicU64::new(0),
        }
    }

    fn add(&self, began: u64, ended: u64, bytes: u64) {
        let number = self.count.fetch_add(1, Ordering::Relaxed);
        if let Some([from, to, of]) = self.made.get((number % N.to_u64()).to_usize()) {
            to.store(0, Ordering::Relaxed);
            from.store(began, Ordering::Relaxed);
            of.store(bytes, Ordering::Relaxed);
            to.store(ended, Ordering::Relaxed);
        }
    }

    /// Those that ran during `start..=end`, or for a part of it: how many, the longest's
    /// nanoseconds, and their bytes.
    fn met(&self, start: u64, end: u64) -> (usize, u64, u64) {
        let mut met = (0, 0, 0);
        for made in &self.made {
            let [began, ended, bytes] = made.each_ref().map(|n| n.load(Ordering::Relaxed));
            if ended != 0 && began <= end && ended >= start {
                let took = ended.saturating_sub(began);
                met = (met.0 + 1, met.1.max(took), bytes.saturating_add(met.2));
            }
        }
        met
    }
}

static RENDER_MADE: Last<KEPT> = Last::new();
static TEXTURES_MADE: Last<TEXTURES> = Last::new();

/// The platform made a render state from `began` to `ended` of rt's host clock.
pub(super) fn render_made(began: u64, ended: u64) {
    RENDER_MADE.add(began, ended, 0);
}

/// The platform made a texture of `bytes`, about, from `began` to `ended` of rt's host clock.
pub(super) fn texture_made(began: u64, ended: u64, bytes: impl FnOnce() -> u64) {
    TEXTURES_MADE.add(began, ended, bytes());
}

/// What ran during a span of rt's host clock ([`met`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Met {
    /// The makes of rt's pool, among the last [`KEPT`]: how many, and the longest's nanoseconds,
    /// bytes and thread.
    pub blocks: usize,
    /// The longest's nanoseconds.
    pub block_ns: u64,
    /// Its bytes.
    pub block_bytes: u64,
    /// Its thread's name.
    pub block_thread: String,
    /// The makes of textures, among the last 128, the guest's and the platform's own.
    pub textures: usize,
    /// The longest's nanoseconds.
    pub texture_ns: u64,
    /// About the bytes of all of them.
    pub texture_bytes: u64,
    /// The makes of pipelines: of render states, and of compute kernels for a dispatch's variant.
    pub pipelines: usize,
    /// The longest's nanoseconds.
    pub pipeline_ns: u64,
    /// The dispatches that waited for a variant's make.
    pub waits: u32,
    /// The longest time from the earliest wait for a make to its end, in nanoseconds.
    pub wait_ns: u64,
}

/// What ran during `start..=end` of rt's host clock, or for a part of it: the makes of rt's pool,
/// of textures, of render states and of compute pipelines, and the dispatches' waits for those. None still
/// running at `end` is among them. It takes the locks its makes and rt's are kept under: for a
/// late frame, not for each.
pub fn met(start: u64, end: u64) -> Met {
    let mut met = Met::default();
    let blocks = pool_makes_met(start, end);
    met.blocks = blocks.len();
    let took = |make: &PoolMake| make.ended.saturating_sub(make.began);
    if let Some(longest) = blocks.iter().max_by_key(|make| took(make)) {
        met.block_ns = took(longest);
        met.block_bytes = longest.len;
        longest
            .thread
            .name()
            .unwrap_or(UNNAMED)
            .clone_into(&mut met.block_thread);
    }
    (met.textures, met.texture_ns, met.texture_bytes) = TEXTURES_MADE.met(start, end);
    (met.pipelines, met.pipeline_ns, _) = RENDER_MADE.met(start, end);
    let mut pipeline = |began: u64, ended: u64| {
        if began <= end && ended >= start && began <= ended {
            met.pipelines += 1;
            met.pipeline_ns = met.pipeline_ns.max(ended - began);
        }
    };
    let variants = super::device::variant_makes().unwrap_or_default();
    for make in &variants {
        pipeline(make.began, make.ended);
    }
    for make in &variants {
        if make.waits > 0 && make.first_wait <= end && make.ended >= start {
            met.waits = met.waits.saturating_add(make.waits);
            met.wait_ns = (met.wait_ns).max(make.ended.saturating_sub(make.first_wait));
        }
    }
    met
}

/// The makes of [`SLOW_MAKE_NS`] or more so far.
static SLOW: AtomicU64 = AtomicU64::new(0);

/// Those of each of [`SLOW_MAKES_CODES`], and their nanoseconds.
static SLOW_MAKES: [[Counter; 2]; 4] = [
    Counter::each(SLOW_MAKES_CODES[0]),
    Counter::each(SLOW_MAKES_CODES[1]),
    Counter::each(SLOW_MAKES_CODES[2]),
    Counter::each(SLOW_MAKES_CODES[3]),
];

/// An ask for a block of rt's ([`asking`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ask {
    /// When, on rt's host clock.
    at: u64,
    /// The bytes asked for.
    len: u64,
    /// What for, as a line names it.
    by: &'static str,
}

/// The last [`ASKS`] asks of each storage mode, the oldest first: Shared, then Private.
static ASKED: [Mutex<VecDeque<Ask>>; 2] = [const { Mutex::new(VecDeque::new()) }; 2];

/// The place of a storage mode in [`ASKED`] and in each half of [`SLOW_MAKES_CODES`].
fn place(class: rt::MemoryClass) -> usize {
    match class {
        rt::MemoryClass::Shared => 0,
        rt::MemoryClass::Private => 1,
    }
}

/// This thread is about to ask rt for a block of `class` of `len` bytes for `by`, a selector or a
/// few words: noted for the line of a slow make that the ask sets off (the module's docs, "Who
/// asked"). A read of the clock and an uncontended lock.
pub fn asking(by: &'static str, class: rt::MemoryClass, len: u64) {
    let at = rt::host_time();
    let mut asked = ASKED[place(class)].lock();
    if asked.len() == ASKS {
        asked.pop_front();
    }
    asked.push_back(Ask { at, len, by });
}

/// The last ask of `class` from before `began`, among those kept.
fn asked_before(class: rt::MemoryClass, began: u64) -> Option<Ask> {
    let asked = ASKED[place(class)].lock();
    asked.iter().rev().find(|ask| ask.at <= began).copied()
}

/// The last [`KEPT`] makes of rt's pool, the oldest first.
static MADE: Mutex<VecDeque<PoolMake>> = Mutex::new(VecDeque::new());

/// The numbers of rt's variant makes whose waits [`first_use_waits_met`] counted, the last 256:
/// as many as rt keeps.
static TOLD: Mutex<VecDeque<u64>> = Mutex::new(VecDeque::new());

/// rt made an allocation of its pool just now, on this thread, `len` bytes of `class`, in a make
/// that began at `began` of rt's host clock and took `nanos`, for `why` (`super::fault`'s
/// `Allocations`, which rt tells of each right after its make, with its
/// `AllocationInfo::make_start` and `make_nanos`). A slow one is logged ([`slow_line`]).
pub(super) fn pool_made(began: u64, nanos: u64, len: u64, class: rt::MemoryClass, why: Why) {
    let now = crate::os::thread_cpu_ns();
    let cpu = now.map_or(nanos, |now| {
        now.saturating_sub(CPU_TOLD.replace(now)).min(nanos)
    });
    let make = PoolMake {
        began,
        ended: began.saturating_add(nanos),
        len,
        class,
        thread: std::thread::current(),
        cpu,
    };
    let asked = || asked_before(class, began);
    if let Some(line) = slow_line(&make, why, &SLOW, asked, crate::os::available_memory) {
        log::info!(target: TARGET, "{line}");
    }
    let mut made = MADE.lock();
    if made.len() == KEPT {
        made.pop_front();
    }
    made.push_back(make);
}

/// Counts `make` in `slow` and under its kind's codes ([`SLOW_MAKES_CODES`]) where it took
/// [`SLOW_MAKE_NS`] or more; its line where it is the first counted there or a tenth after it, or
/// took [`LONG_MAKE_NS`] or more, with `why` it was made, the ask before it (`asked`) and the host's
/// available bytes (`available`), the last two read for the line alone.
fn slow_line(
    make: &PoolMake,
    why: Why,
    slow: &AtomicU64,
    asked: impl FnOnce() -> Option<Ask>,
    available: impl FnOnce() -> Option<u64>,
) -> Option<String> {
    let took = make.ended.saturating_sub(make.began);
    if took < SLOW_MAKE_NS {
        return None;
    }
    let long = took >= LONG_MAKE_NS;
    let [makes, ns] = &SLOW_MAKES[2 * usize::from(long) + place(make.class)];
    makes.count();
    ns.count_by(took);
    let before = slow.fetch_add(1, Ordering::Relaxed);
    (before.is_multiple_of(10) || long).then(|| {
        let mib = |bytes: u64| bytes as f64 / f64::from(1u32 << 20);
        let asked = asked().map_or_else(
            || format!("no ask for {:?} memory is known from before it", make.class),
            |ask| {
                format!(
                    "the last ask for {:?} memory before it {:.3} ms earlier, {:.3} MiB for {}",
                    make.class,
                    make.began.saturating_sub(ask.at) as f64 / 1e6,
                    mib(ask.len),
                    ask.by
                )
            },
        );
        let available = available().map_or_else(
            || "unknown".to_owned(),
            |bytes| format!("{:.0} MiB", mib(bytes)),
        );
        format!(
            "a make of rt's pool, number {} of those of {} ms or more: {}; {}; {asked}; the \
             host's available memory after it: {available}",
            before + 1,
            SLOW_MAKE_NS / 1_000_000,
            make.words(),
            why.words()
        )
    })
}

/// The makes of rt's pool among the last [`KEPT`] that ran during `start..=end` of rt's host
/// clock, from their start to their end, in the order they began.
pub fn pool_makes_met(start: u64, end: u64) -> Vec<PoolMake> {
    let made = MADE.lock();
    let mut met: Vec<PoolMake> = (made.iter())
        .filter(|make| make.began <= end && make.ended >= start)
        .cloned()
        .collect();
    drop(made);
    met.sort_by_key(|make| (make.began, make.ended));
    met
}

/// The first-use waits of compute pipelines (rt's variant makes that dispatches waited for,
/// whoever started each) that met `start..=end` of rt's host clock, from the earliest wait's start
/// to the make's end, of the process's device, and that no call before counted: their waits. A
/// state's main pipeline is among the variants, so its makes count with the rest: those a
/// dispatch made at its first use, and those a finish, a make ahead or the state's create started
/// that a dispatch found in flight. 0 before the device is made. A make still running at `end` has
/// not ended, and is not among them.
pub fn first_use_waits_met(start: u64, end: u64) -> u64 {
    let Some(makes) = super::device::variant_makes() else {
        return 0;
    };
    let mut told = TOLD.lock();
    let mut waits = 0;
    for make in makes {
        let began = if make.first_wait != 0 {
            make.first_wait
        } else {
            make.began
        };
        if make.waits == 0 || began > end || make.ended < start || told.contains(&make.number) {
            continue;
        }
        waits += u64::from(make.waits);
        if told.len() == 256 {
            told.pop_front();
        }
        told.push_back(make.number);
    }
    waits
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A make ahead of need, with seven allocations held.
    const AHEAD: Why = Why {
        cause: rt::MakeCause::Ahead,
        held: 7,
        held_len: 112 << 20,
    };

    /// A make of rt's pool told on a thread is found in a span it ran in, with its start, its
    /// end, its length, its storage mode and the thread it was told on, and not in one that ended
    /// before it began
    #[test]
    fn a_make_that_ran_during_a_span_is_found_in_it_and_not_before_it() {
        const LEN: u64 = 0x123_0000;
        let thread = std::thread::Builder::new().name("reims-vgpu.test-maker".into());
        let began = rt::host_time();
        let told =
            thread.spawn(move || pool_made(began, 5_000, LEN, rt::MemoryClass::Private, AHEAD));
        told.expect("a thread").join().expect("the make told");
        let met = pool_makes_met(began + 1_000, began + 2_000);
        let make = met.iter().find(|make| make.len == LEN);
        let make = make.unwrap_or_else(|| panic!("{met:?} met {began}"));
        assert_eq!((make.began, make.ended), (began, began + 5_000), "{make:?}");
        assert_eq!(make.class, rt::MemoryClass::Private, "{make:?}");
        assert_eq!(make.thread.name(), Some("reims-vgpu.test-maker"));
        let earlier = pool_makes_met(0, began.saturating_sub(1));
        assert!(earlier.iter().all(|make| make.len != LEN), "{earlier:?}");
        let later = pool_makes_met(began + 5_001, began + 6_000);
        assert!(later.iter().all(|make| make.len != LEN), "{later:?}");
    }

    /// The textures whose makes ran during a span are counted, with the longest's time and their
    /// bytes; those before it are not, and only the last are kept
    #[test]
    fn the_textures_made_during_a_span_are_counted() {
        let made: Last<4> = Last::new();
        assert_eq!(made.met(0, u64::MAX), (0, 0, 0));
        for (began, ended, bytes) in [(5, 9, 1), (20, 24, 10), (30, 37, 100), (45, 60, 1000)] {
            made.add(began, ended, bytes);
        }
        assert_eq!(made.met(22, 40), (2, 7, 110));
        assert_eq!(made.met(0, 50), (4, 15, 1111));
        made.add(70, 71, 10_000);
        assert_eq!(made.met(0, 100), (4, 15, 11_110));
    }

    /// A make that began before a span and ended in it, and one that began in it and ended after
    /// it, both ran during it, and are found in the order they began
    #[test]
    fn makes_over_either_end_of_a_span_are_found_in_the_order_they_began() {
        const LEN: u64 = 0x789_0000;
        let at = rt::host_time();
        pool_made(at + 3_000, 4_000, LEN + 1, rt::MemoryClass::Shared, AHEAD);
        pool_made(at, 2_000, LEN, rt::MemoryClass::Shared, AHEAD);
        let met = pool_makes_met(at + 1_000, at + 4_000);
        let ours: Vec<u64> = (met.iter())
            .filter(|make| (LEN..LEN + 2).contains(&make.len))
            .map(|make| make.len - LEN)
            .collect();
        assert_eq!(ours, [0, 1], "{met:?}");
    }

    /// A make its thread slept through was hardly on a CPU, and the thread's next, which it spun
    /// through, was on one for what it spun: a make's time on a CPU counts from the thread's make
    /// before it, and is no longer than the make
    #[test]
    fn a_make_slept_through_is_told_from_one_worked_through() {
        const LEN: u64 = 0x321_0000;
        const SPUN: u64 = 20_000_000;
        let start = rt::host_time();
        let maker = std::thread::Builder::new().spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(80));
            let woke = rt::host_time();
            pool_made(start, woke - start, LEN, rt::MemoryClass::Shared, AHEAD);
            let cpu = || crate::os::thread_cpu_ns().expect("the thread's CPU time");
            let from = cpu();
            while cpu() - from < SPUN {
                std::hint::spin_loop();
            }
            let spun = rt::host_time() - woke;
            pool_made(woke, spun, LEN + 1, rt::MemoryClass::Shared, AHEAD);
        });
        maker.expect("a thread").join().expect("the makes told");
        let met = pool_makes_met(start, rt::host_time());
        let [slept, spun] = [LEN, LEN + 1].map(|len| {
            let make = met.iter().find(|make| make.len == len);
            make.unwrap_or_else(|| panic!("{len:#x} in {met:?}"))
        });
        assert!(slept.cpu < (slept.ended - slept.began) / 2, "{slept:?}");
        let took = spun.ended - spun.began;
        assert!((SPUN.min(took)..=took).contains(&spun.cpu), "{spun:?}");
    }

    /// The first make of 20 ms or more, every tenth after it and each of 100 ms or more has a line,
    /// with its length, its time on a CPU, its storage mode, its bytes, its thread, why rt made it,
    /// who asked before it and the host's available memory, the last two read for a line alone;
    /// each is counted with its nanoseconds under its kind's codes, and a make shorter than 20 ms
    /// is not
    #[test]
    fn the_first_slow_make_every_tenth_after_it_and_each_long_one_has_a_line() {
        let thread = std::thread::Builder::new().name("reims-vgpu.test-maker".into());
        let thread = thread.spawn(std::thread::current).expect("a thread");
        let thread = thread.join().expect("the thread");
        let make = |nanos| PoolMake {
            began: 5_000_000,
            ended: 5_000_000 + nanos,
            len: 16 << 20,
            class: rt::MemoryClass::Shared,
            thread: thread.clone(),
            cpu: 400_000,
        };
        let counts = || SLOW_MAKES_CODES.map(|codes| codes.map(crate::answer::counted));
        let before = counts();
        let slow = AtomicU64::new(0);
        let read = Cell::new(0);
        let slow_line = |make: &PoolMake, slow: &AtomicU64| {
            let ask = Ask {
                at: 4_750_000,
                len: 4 << 20,
                by: "a test",
            };
            let available = || {
                read.set(read.get() + 1);
                Some(12_345 << 20)
            };
            super::slow_line(make, AHEAD, slow, || Some(ask), available)
        };
        assert_eq!(slow_line(&make(SLOW_MAKE_NS - 1), &slow), None);
        assert_eq!(slow.load(Ordering::Relaxed), 0);
        let lines: Vec<Option<String>> = (0..11)
            .map(|_| slow_line(&make(48_779_000), &slow))
            .collect();
        let line = |nth: u32, ms: &str| {
            format!(
                "a make of rt's pool, number {nth} of those of 20 ms or more: {ms} ms, at most \
                 0.400 of them on a CPU, a Shared 16.000 MiB on reims-vgpu.test-maker; made \
                 ahead of need, with 7 of its storage mode held, 112.000 MiB; the last ask for \
                 Shared memory before it 0.250 ms earlier, 4.000 MiB for a test; the host's \
                 available memory after it: 12345 MiB"
            )
        };
        assert_eq!(lines[0], Some(line(1, "48.779")));
        assert!(lines[1..10].iter().all(Option::is_none), "{lines:?}");
        assert_eq!(lines[10], Some(line(11, "48.779")));
        assert_eq!(slow_line(&make(LONG_MAKE_NS - 1), &slow), None);
        for (nth, ms) in [(13, 396), (14, 450)] {
            let line = line(nth, &format!("{ms}.000"));
            assert_eq!(slow_line(&make(ms * 1_000_000), &slow), Some(line));
        }
        assert_eq!(read.get(), 4, "read for a line alone");
        // Another test's makes may be counted beside these.
        let rose = |kind: usize, n: usize, by: u64| {
            assert!(counts()[kind][n] - before[kind][n] >= by, "{kind} {n}");
        };
        rose(0, 0, 12);
        rose(0, 1, 11 * 48_779_000 + LONG_MAKE_NS - 1);
        rose(2, 0, 2);
        rose(2, 1, 846_000_000);
        let take = Why {
            cause: rt::MakeCause::Take,
            held: 0,
            held_len: 0,
        };
        let line = super::slow_line(&make(LONG_MAKE_NS), take, &slow, || None, || None);
        let end = "; made in a take, on its thread, with 0 of its storage mode held, 0.000 MiB; no ask for Shared memory is known from before it; the host's available memory \
                   after it: unknown";
        assert!(
            line.as_ref().is_some_and(|line| line.ends_with(end)),
            "{line:?}"
        );
    }

    /// A make's ask is the last of its storage mode from before its start, not one that came while
    /// it ran, nor one of the other storage mode
    #[test]
    fn a_make_s_ask_is_the_last_of_its_storage_mode_before_it() {
        const LEN: u64 = 0x654_0000;
        asking("a test's first", rt::MemoryClass::Private, LEN);
        asking("a test's second", rt::MemoryClass::Private, LEN + 1);
        let began = rt::host_time();
        asking("a test's Shared", rt::MemoryClass::Shared, LEN + 2);
        std::thread::sleep(std::time::Duration::from_millis(1));
        asking("a test's late one", rt::MemoryClass::Private, LEN + 3);
        // Another test's asks may lie between; none of theirs has these lengths.
        let asked = ASKED[place(rt::MemoryClass::Private)].lock();
        let ours: Vec<Ask> = (asked.iter())
            .filter(|ask| (LEN..LEN + 4).contains(&ask.len))
            .copied()
            .collect();
        drop(asked);
        assert_eq!(ours.len(), 3, "{ours:?}");
        let before = |at| asked_before(rt::MemoryClass::Private, at).expect("an ask");
        assert_eq!(before(ours[0].at).at, ours[0].at);
        let found = before(began);
        assert!(
            found.at >= ours[1].at && found.at <= began,
            "{found:?} {ours:?}"
        );
        assert!(ours[2].at > began, "{ours:?}");
    }

    /// Of more makes than [`KEPT`], the last [`KEPT`] are kept, in the order they began
    #[test]
    fn the_last_kept_makes_are_found_in_the_order_they_began() {
        const LEN: u64 = 0x456_0000;
        let kept = u64::try_from(KEPT).unwrap();
        let before = rt::host_time();
        for n in 0..kept + 4 {
            pool_made(rt::host_time(), 0, LEN + n, rt::MemoryClass::Shared, AHEAD);
        }
        let met = pool_makes_met(before, rt::host_time());
        let ours: Vec<u64> = (met.iter())
            .filter(|make| (LEN..LEN + 0x1_0000).contains(&make.len))
            .map(|make| make.len - LEN)
            .collect();
        assert!(ours.len() <= KEPT, "{ours:?}");
        assert!(ours.windows(2).all(|w| w[0] < w[1]), "{ours:?}");
        assert_eq!(ours.last(), Some(&(kept + 3)), "{ours:?}");
        let starts: Vec<u64> = met.iter().map(|make| make.began).collect();
        assert!(starts.windows(2).all(|w| w[0] <= w[1]), "{starts:?}");
    }
}
