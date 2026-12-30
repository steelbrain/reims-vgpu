//! Pipeline compiles in a helper process: the library's side of starting one, capping it and
//! ending it.
//!
//! rt refuses, in the VM's process, a compute pipeline whose kernel weighs past the kernels' stage
//! bound and whose compile is not in its store yet, and its refusal carries an opaque request (a
//! render stage compiles in the process up to the render stages' own bound, and is refused past it,
//! as no helper compiles one: the counts line (`crate::rt_platform::device`) carries the render
//! makes past the kernels' bound). The library then starts the helper, a process that opens a
//! runtime device of its own on the same card and compiles the stage, and hands the compile's cache
//! back to rt in the VM's process, which keeps it in its store for the VM's later creates. The
//! helper's memory and time are capped ([`Limits`]), its memory at most at the ceiling,
//! [`Limits::memory`], and lower where the host's room at its seat is less ([`seat_cap`]). Past the
//! ceiling or its time cap it is killed, and the caller records the breach with rt, so later
//! creates refuse without starting a helper again. Past a cap the room set below the ceiling it is
//! killed too, [`HelperEnd::OverRoom`], and nothing is recorded: the same stage fits on a host with
//! room.
//!
//! **Side by side, as the host's memory allows.** The host's helpers share its seats ([`Seats`]),
//! one lock file per logical CPU of the host ([`host_cpus`]) that all its processes share
//! (`File::try_lock`, which is `flock` on Linux and macOS and `LockFileEx` on Windows). A helper
//! holds a seat from before its process starts until the process has ended. It takes one beside
//! running helpers only where their memory caps and its own fit in what the host has free beside
//! the guest's RAM ([`admits`]), so no helper's growth leaves another, or the guest, short of
//! memory; with no helper running it always takes one, so one helper always runs, at a cap no
//! larger than the room read then ([`seat_cap`]), and nothing waits on the room for it. A helper
//! counts the seats held and takes one under one more lock file, the seats' guard, so no two
//! processes count the same room at once. Where their file system takes no lock, as an NFS home
//! without its lock service, no process can count another's helpers: each process then runs one
//! helper at a time, at a helper's cap alone ([`seat_without_locks`]).
//!
//! **In request order.** A process's helpers take seats in the order they were started
//! ([`Helper::start`]), which is the order of the stages' requests: only the first of its helpers
//! that wait tries for a seat, every [`POLL`], reading the host's room again at most every
//! [`ROOM_POLL`] while the room keeps it waiting.
//!
//! **A guess's helper** ([`Asked::Guessed`]) compiles a stage no call waits for yet
//! (`core::platform::stage`, "A guess's fill"), beside the helper of the create it was guessed
//! from. It holds none of the host's seats, so it is in no helper's way, another VM's among them,
//! but by the memory it holds, which their room says. It starts while a seat is free and no helper
//! asked for waits, on at most one CPU in [`GUESS_CPUS`] of the host's, and where this process's
//! helpers, each counted at [`GUESS_PART`] or at the most any of them has held yet, whichever
//! is more, fit with it in the ceiling of one helper and in the host's room, other processes'
//! helpers at their caps ([`guess_cap`]). So a VM's helpers hold no more with guesses than one
//! alone may. What a guess's helper holds is free to this process's helpers asked for: once all of
//! them together pass that ceiling or room, or the room one asked for was given since, the guess's
//! started last is killed, and nothing is recorded; and all of them are before one asked for waits
//! for room ([`Place::gives_way`]). One that did not start within [`GUESS_WAIT`], or whose library
//! is gone, ends cancelled. A guess a call joins is a helper asked for from then on, and counts as
//! one on a seat to this process's. It was let start within what one helper may hold, though, so
//! it still ends where they pass that together, after the guesses no call joined, and its fill
//! starts again for its call, on a seat, where [`admits`] holds the sum. Once another helper took
//! a seat beside it, the room holds them all at their ceilings, and it ends for no other.
//!
//! **The room** ([`room_of_host`]) is what the host can give now less what of the guest's RAM is
//! not resident yet, which the guest takes as it touches its pages: the host ranges of the guest's
//! RAM are named to it while a device made over them lives ([`hold_guest_ram`]). What this
//! process's running helpers hold now counts toward the room too, as their caps already count it.
//! - Linux: `MemAvailable` of `/proc/meminfo`, and no more than the headroom of each
//!   memory-capped cgroup the process is in (its `memory.max` less its `memory.current`, with its
//!   inactive page cache free), as a container or a capped service unit would kill past it; less
//!   the guest's pages `mincore` finds not resident. reims-ctl's x86-64 VMs preallocate their RAM
//!   (`prealloc=on`), all of it resident from the VM's start.
//! - macOS: the free (less the speculative), file-backed and purgeable pages of
//!   `host_statistics64`, less the guest's pages `mincore` finds not resident.
//! - Windows: the available physical memory (`GlobalMemoryStatusEx`), less the guest's pages
//!   `QueryWorkingSetEx` finds not resident; and no more than the commit charge the system still
//!   grants, as a helper's footprint is its commit. What programs have committed and not touched
//!   takes no physical memory, and is left out, as on the other hosts: a desktop's commit charge
//!   is past its physical memory while gigabytes of that are available.
//!
//! Where the OS does not say, there is no room: one helper runs at a time, at the ceiling.
//!
//! **No caller's thread waits.** [`Helper::start`] returns at once. The helper's own thread,
//! `reims-vgpu.compile-helper`, waits for its seat, starts the process and watches it. Once the
//! process has ended and the seat is free, it calls the caller's `on_end` with how the process
//! ended ([`HelperEnd`]). Dropping a [`Helper`] leaves it to end by itself, its seat held and its
//! caps kept until it has.
//!
//! **The talk.** rt owns what the two processes say: in the VM's process `Device::fill_stage`
//! writes the request to the helper's stdin and reads the compile's cache from its stdout, and the
//! helper's main serves it. [`Helper::start`] runs the caller's `talk` with those pipes on a thread
//! of its own, `reims-vgpu.compile-helper-talk`, started only once the process is watched, so none
//! of the helper's work on its request runs unwatched. A kill ends the talk too: its pipes then
//! read their end, and the talk returns. Its result goes to `on_end` with the end. On Linux and
//! macOS the talk's thread blocks `SIGPIPE`, so a write to a helper that has ended fails with
//! `EPIPE` rather than signalling the host's process.
//!
//! **The memory cap** is the helper's own, set at its seat ([`seat_cap`]): the ceiling,
//! [`Limits::memory`], for a helper beside others, which [`admits`] fit in the room, and where the
//! OS says no room; for a helper alone, the smaller of the ceiling and the room read at its seat,
//! however little that is: where the room is under what the helper needs, it passes its cap at
//! its first reads and is killed. It has one form on every OS: every [`POLL`] the helper's thread
//! reads the process's footprint, and kills it once that is past its cap:
//! - Linux: resident and swapped memory (`VmRSS` and `VmSwap` of `/proc/<pid>/status`), so swap,
//!   zram's among it, does not hide what the helper holds. An address-space limit (`RLIMIT_AS`)
//!   would count the virtual ranges a GPU driver reserves at device creation, which no memory
//!   backs.
//! - macOS: its physical footprint (`ri_phys_footprint` of `proc_pid_rusage`), the figure the
//!   system's memory pressure acts on. macOS enforces neither `RLIMIT_AS` nor `RLIMIT_DATA`.
//! - Windows: its private commit (`PrivateUsage` of `GetProcessMemoryInfo`).
//!
//! The footprint read that crossed the cap is in the end, [`HelperEnd::OverMemory`] where the cap
//! was the ceiling and [`HelperEnd::OverRoom`] where the room set it lower, so a run can tell how
//! far past the cap a helper got within one poll. Every end comes with what the reads saw
//! ([`Footprints`]): the helper's cap, the largest footprint, and the largest growth from one read
//! to the next, which bounds how far past the cap a helper can get before its kill.
//!
//! **The time cap** is the time the host was awake since the process's start, [`Limits::time`], on
//! every OS. The clock of the library's deadlines counts the time the host sleeps, while the
//! helper compiles nothing: a helper running as a laptop's lid closed would be past its cap at the
//! wake, killed, and its stage refused from then on. So the helper's thread adds up the time from
//! poll to poll instead, a gap longer than a poll takes on an awake host counting as [`GAP_MOST`]
//! alone ([`Awake`]).
//!
//! **The library's end ends the helper**, by each OS's own means, so no helper outlives the
//! process that started it, and nothing at that process's exit waits for one:
//! - Linux: `PR_SET_PDEATHSIG` (`SIGKILL`), set in the child before it runs the helper. It fires
//!   when the thread that started the child ends, and that thread is the helper's own, which
//!   lives until the process has ended.
//! - macOS, which has no such signal: the helper watches its parent's exit (`kqueue`'s
//!   `NOTE_EXIT`), armed by [`end_with_parent`] as its main begins, and exits at once.
//! - Windows: a Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` and no other limit, whose
//!   one handle the library's process holds. Its end closes the job, which ends the helper. The
//!   process joins the job just after its start, before the talk begins.
//!
//! **A helper's own end and its death.** A helper that ends of its own accord having served no
//! reply, as the helper's main does where it finds nothing to serve the request on, exits with a
//! code of its own, [`SERVED_NONE`]. A helper died ([`HelperEnd::died`]) where a fault ended it
//! with no kill of the library's: a fault's signal on Linux and macOS, an exception's status on
//! Windows, or a panic of its main thread. No other end is a death: an exit with a code, an end
//! another process asks for (a terminal's Ctrl+C or its close, a service's stop, the OOM killer),
//! a host policy's kill, or a start the loader failed on Linux or Windows. The library keeps a
//! death before the helper's reply as its stage's breach, and asks again at the VM's next start
//! after any other end (`rt_platform::stage`).
//!
//! **A helper's crash writes no core file.** The helper's main first sets its own core-file
//! limit to none ([`no_core_files`]), whatever the limit it inherits from the library's process,
//! with no switch. A helper that crashes is said by its end ([`HelperEnd::Ended`], its signal
//! where it had one), which the library logs with its fill's key, and by the stderr it shares with
//! the library's process; a crash before its reply is a death, which its fill keeps as a breach
//! (above).
//! - Linux and macOS: `RLIMIT_CORE` at 0, soft and hard (`setrlimit`). The kernel writes no core
//!   file under it, and `systemd-coredump`, where a `core_pattern` pipe hands it the crash, keeps
//!   no core of a process whose limit is below a page.
//! - Windows: nothing, as Windows has no core-file limit of a process's own; whether a crash
//!   leaves a dump is Windows Error Reporting's, by the host's settings.

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(test)]
mod tests;
#[cfg(unix)]
mod unix;
#[cfg(windows)]
mod windows;

#[cfg(target_os = "linux")]
use linux as host;
#[cfg(target_os = "macos")]
use macos as host;
#[cfg(windows)]
use windows as host;

use std::collections::VecDeque;
use std::ffi::OsString;
use std::fmt;
use std::fs::{File, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::core::num::ToU64 as _;
use crate::core::platform::os::{Clock, Deadline, MonoTime};
use crate::core::platform::stage::{Ask, Asked};
use crate::core::raise::refusals::refusing;
use crate::core::sync::{Condvar, Mutex, MutexGuard};
use crate::os::OsClock;

/// The most memory a helper may hold on any host: 3 GiB.
const MEMORY_MOST: u64 = 3 << 30;

/// The longest a helper may run: 10 minutes.
pub const TIME_MOST: Duration = Duration::from_secs(10 * 60);

/// How often the helper's thread reads the process's footprint, and looks for its end and for a
/// cancel. A cancel wakes it at once.
pub(crate) const POLL: Duration = Duration::from_millis(100);

/// The most the time from one poll to the next adds to a helper's time ([`Awake`]). A poll comes
/// [`POLL`] after the last, later on a loaded host, and a gap past this is the host's sleep.
const GAP_MOST: Duration = Duration::from_secs(1);

/// How often the first helper that waits reads the host's room again while the room keeps it
/// waiting: a read walks the guest's RAM's pages (`mincore`, `QueryWorkingSetEx`).
const ROOM_POLL: Duration = Duration::from_secs(1);

/// What a guess's helper is expected to hold until this process's helpers have held more, as a part
/// of one helper's ceiling ([`Limits::memory`]): a sixth, 512 MiB of 3 GiB. The heaviest kernels'
/// of a renderer peaked at 351 to 519 MiB (**measured**, five kernels, on an RTX 2080, NVIDIA
/// 620.85.02).
const GUESS_PART: u64 = 6;

/// This process's guesses' helpers run on at most one CPU in this many of the host's, one at the
/// least: each compiles on one thread, and the guest and the other compiles need the rest.
const GUESS_CPUS: usize = 4;

/// How long a guess's helper waits for a seat before it ends cancelled: the creates it was guessed
/// for come within seconds of the one held.
const GUESS_WAIT: Duration = Duration::from_secs(60);

/// The exit code of a helper that ends of its own accord having served no reply: the helper's
/// main where it found nothing to serve the request on or its pipes failed
/// (`rt_platform::stage::helper_main`), and on macOS its watch of its parent
/// (`macos::watch_parent`), at the parent's exit or where the watch fails. 75, `EX_TEMPFAIL` of
/// `sysexits.h`: a later ask may be served. No fault ends a process with it ([`HelperEnd::died`]).
pub(crate) const SERVED_NONE: u8 = 75;

/// Rust's exit code of a process whose main thread panicked.
const PANICKED: i32 = 101;

/// A helper's caps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Limits {
    /// The most its footprint may reach, in bytes, the ceiling (the module's doc says what each OS
    /// counts): a helper alone on the host's seats is held lower where the room at its seat is less
    /// ([`seat_cap`]).
    pub(crate) memory: u64,
    /// The longest it may run, from its start, in time the host is awake ([`Awake`]).
    pub(crate) time: Duration,
}

/// The host's physical memory, in bytes; `None` where the OS does not say.
pub(crate) fn host_memory() -> Option<u64> {
    host::host_memory()
}

impl Limits {
    /// The caps on this host: the smaller of 3 GiB and half the host's memory, and 10 minutes.
    pub(crate) fn of_host() -> Limits {
        Limits::for_host_memory(host_memory())
    }

    /// The caps on a host with `total` bytes of memory; 3 GiB where the OS does not say, as a cap
    /// of nothing would kill every helper, and record a breach for every stage it compiles.
    fn for_host_memory(total: Option<u64>) -> Limits {
        let half = total.map_or(MEMORY_MOST, |total| {
            total / const { std::num::NonZeroU64::new(2).unwrap() }
        });
        Limits {
            memory: MEMORY_MOST.min(half),
            time: TIME_MOST,
        }
    }
}

/// What a helper runs.
#[derive(Debug)]
pub(crate) struct HelperRun {
    /// The helper's program.
    pub(crate) program: PathBuf,
    /// Its arguments.
    pub(crate) args: Vec<OsString>,
    /// The variables added to the environment it inherits.
    pub(crate) envs: Vec<(OsString, OsString)>,
    /// Its caps.
    pub(crate) limits: Limits,
    /// The host's seats, one of which it takes before it starts.
    pub(crate) seats: Seats,
    /// What its lines name it by.
    pub(crate) label: String,
    /// What asks for it: a call, or a guess until a call joins it.
    pub(crate) ask: Ask,
}

/// The host's room beside the guest's RAM, in bytes, as [`Seats::room`] reads it: `None` where
/// the OS does not say.
pub(crate) type Room = Arc<dyn Fn() -> Option<u64> + Send + Sync>;

/// The host's seats ([`Seats::count`] lock files beside the guard, `<guard's stem>.<n>.lock`,
/// created where they are missing), and the room a helper beside running ones is admitted by
/// ([`admits`]).
#[derive(Clone)]
pub(crate) struct Seats {
    /// The guard: the lock file a helper holds while it counts the seats held and takes one.
    pub(crate) guard: PathBuf,
    /// How many seats there are, one at the least.
    pub(crate) count: usize,
    /// The host's room beside the guest's RAM.
    pub(crate) room: Room,
}

impl fmt::Debug for Seats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Seats")
            .field("guard", &self.guard)
            .field("count", &self.count)
            .finish_non_exhaustive()
    }
}

impl Seats {
    /// The host's seats at `guard`: one per logical CPU of the host ([`host_cpus`]), and the
    /// host's room ([`room_of_host`]).
    pub(crate) fn of_host(guard: PathBuf) -> Seats {
        let count = host_cpus()
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(1);
        Seats {
            guard,
            count,
            room: Arc::new(room_of_host),
        }
    }

    /// Seat `n`'s lock file.
    fn seat(&self, n: usize) -> PathBuf {
        self.guard.with_extension(format!("{n}.lock"))
    }

    /// Removes the guard's and the seats' files (tests only).
    #[cfg(test)]
    pub(crate) fn remove_files(&self) {
        let _ = std::fs::remove_file(&self.guard);
        for n in 0..self.count.max(1) {
            let _ = std::fs::remove_file(self.seat(n));
        }
    }
}

/// The host's logical CPUs, every one it runs, whatever the process's own affinity or quota;
/// `None` where the OS does not say.
fn host_cpus() -> Option<u64> {
    host::host_cpus().filter(|&n| n > 0)
}

/// Whether a helper whose memory cap is `cap` may take a seat beside `held` helpers running on
/// the host, where the host has `room` bytes free beside the guest's RAM ([`room_of_host`]) and
/// this process's running helpers hold `ours` bytes now: always where none runs, so one helper
/// always can, at a cap no larger than the room ([`seat_cap`]); otherwise where the caps of
/// `held + 1` helpers fit in the room and what this process's helpers hold, which their caps count
/// again. No room said is none.
fn admits(held: usize, cap: u64, room: Option<u64>, ours: u64) -> bool {
    held == 0
        || room.is_some_and(|room| {
            cap.saturating_mul(held.to_u64().saturating_add(1)) <= room.saturating_add(ours)
        })
}

/// The memory cap of a helper whose ceiling is `ceiling` ([`Limits::memory`]), seated as `beside`
/// says: alone, the smaller of the ceiling and the room read at its seat, so a helper never holds
/// more than the host had free then, a room of nothing among it; the ceiling beside others, which
/// [`admits`] fit in the room, and where the OS says no room, as nothing then says the host is
/// short.
fn seat_cap(ceiling: u64, beside: Beside) -> u64 {
    match (beside.held, beside.room) {
        (0, Some(room)) => ceiling.min(room),
        _ => ceiling,
    }
}

/// The memory cap of a guess's helper that takes a seat now, `None` where it may not: the most this
/// process's helpers may hold together, the smaller of one helper's `ceiling` and the host's
/// `room` with what they hold already, the `others` helpers of other processes at their ceilings;
/// where it holds each of this process's `running` helpers' footprints and one more, all counted
/// at `expected` at the least. No room said is none.
fn guess_cap(
    ceiling: u64,
    room: Option<u64>,
    others: usize,
    running: &[u64],
    expected: u64,
) -> Option<u64> {
    let sum = |each: &dyn Fn(u64) -> u64| {
        (running.iter()).fold(0_u64, |sum, &bytes| sum.saturating_add(each(bytes)))
    };
    let room = (room?.saturating_add(sum(&|bytes| bytes)))
        .saturating_sub(ceiling.saturating_mul(others.to_u64()));
    let cap = ceiling.min(room);
    let need = sum(&|bytes| bytes.max(expected)).saturating_add(expected);
    (need <= cap).then_some(cap)
}

/// How many of this process's guesses' helpers may run at once on a host with `cpus` logical CPUs.
fn guesses_most(cpus: usize) -> usize {
    (cpus / const { std::num::NonZeroUsize::new(GUESS_CPUS).unwrap() }).max(1)
}

/// The host ranges of a hold's guest RAM, each its host address and length.
type Ranges = Vec<(u64, u64)>;

/// The host ranges of the guest's RAM this process maps, by the id of the hold that named them
/// ([`hold_guest_ram`]).
static GUEST_RAM: Mutex<Vec<(u64, Ranges)>> = Mutex::new(Vec::new());

/// The next hold's id.
static NEXT_HOLD: AtomicU64 = AtomicU64::new(0);

/// The guest's RAM, named to the helpers' room until it drops ([`hold_guest_ram`]).
#[derive(Debug)]
pub struct GuestRamHeld {
    id: u64,
}

/// Names the host ranges of the guest's RAM, each its host address and its length in bytes, to
/// the helpers' room ([`room_of_host`]) until the hold drops: what of them is not resident yet is
/// the guest's to take, and no helper's.
pub fn hold_guest_ram(ranges: impl IntoIterator<Item = (u64, u64)>) -> GuestRamHeld {
    let id = NEXT_HOLD.fetch_add(1, Ordering::Relaxed);
    GUEST_RAM.lock().push((id, ranges.into_iter().collect()));
    GuestRamHeld { id }
}

impl Drop for GuestRamHeld {
    fn drop(&mut self) {
        GUEST_RAM.lock().retain(|(id, _)| *id != self.id);
    }
}

/// What the OS says it can give now, in bytes; `None` where it does not say.
pub(crate) fn free_memory() -> Option<u64> {
    host::free_memory()
}

/// What the host has available now, in bytes, whatever caps the process (Linux's `MemAvailable`);
/// `None` where the OS does not say.
pub(crate) fn available_memory() -> Option<u64> {
    host::available_memory()
}

/// The host's room beside the guest's RAM, in bytes (the module's doc): what the OS says it can
/// give now, less what of the guest's RAM named to it is not resident, and no more than it lets
/// processes commit; `None` where the OS does not say.
pub(crate) fn room_of_host() -> Option<u64> {
    let free = host::free_memory()?;
    let mut ranges: Ranges = (GUEST_RAM.lock().iter())
        .flat_map(|(_, ranges)| ranges.iter().copied())
        .collect();
    // Two devices over one guest's RAM name its ranges twice.
    ranges.sort_unstable();
    ranges.dedup();
    Some(room_of(
        free,
        host::unresident(&ranges),
        host::committable()?,
    ))
}

/// The room of a host with `free` bytes to give, `unresident` bytes of the guest's RAM still to
/// come out of them, and `committable` more bytes to charge processes for, the guest's RAM being
/// charged already.
fn room_of(free: u64, unresident: u64, committable: u64) -> u64 {
    free.saturating_sub(unresident).min(committable)
}

/// This process's helpers on one host's seats ([`Seats::guard`]): those that wait for a seat, in
/// the order they were started, each with what asks for it, those that hold one, and the largest
/// footprint read of any of them so far.
#[derive(Debug)]
struct Line {
    guard: PathBuf,
    waiting: VecDeque<Waiting>,
    running: Vec<Running>,
    peak: u64,
}

/// A helper that waits: its place, what asks for it, and whether it found no room.
#[derive(Debug)]
struct Waiting {
    id: u64,
    ask: Ask,
    short: bool,
}

/// A helper that runs: its place, its last footprint read, what asks for it, whether it holds a
/// seat, as all but the guesses' do, and whether the host's room was found to hold it at its
/// ceiling beside the others asked for ([`admits`]): as it took its seat, or, a guess's that a call
/// joined, as another one took a seat beside it.
#[derive(Debug)]
struct Running {
    id: u64,
    bytes: u64,
    cap: u64,
    ask: Ask,
    seat: bool,
    admitted: bool,
}

impl Line {
    /// What its running helpers held at their last reads, in bytes.
    fn bytes(&self) -> u64 {
        (self.running.iter()).fold(0, |sum, run| sum.saturating_add(run.bytes))
    }

    /// Its running helpers that hold a seat, and those that hold none and a call asks for: the
    /// guesses' that one joined.
    fn asked(&self) -> (usize, usize) {
        let seats = self.running.iter().filter(|run| run.seat).count();
        let joined = (self.running.iter())
            .filter(|run| !run.seat && run.ask.now() == Asked::Now)
            .count();
        (seats, joined)
    }

    /// Its running guesses': how many, and what they held at their last reads.
    fn guesses(&self) -> (usize, u64) {
        (self.running.iter())
            .filter(|run| run.ask.now() != Asked::Now)
            .fold((0, 0), |(n, sum), run| {
                (n.saturating_add(1), run.bytes.saturating_add(sum))
            })
    }
}

/// This process's lines, one per seats' guard.
static LINES: Mutex<Vec<Line>> = Mutex::new(Vec::new());

/// The next helper's place.
static NEXT_PLACE: AtomicU64 = AtomicU64::new(0);

/// A helper's place in its process's line on its seats, from its start until it has ended: it
/// waits, then runs; its drop leaves the line.
#[derive(Debug)]
struct Place {
    guard: PathBuf,
    id: u64,
    ask: Ask,
}

impl Place {
    /// A place at the back of the line on `guard`, of a helper `ask` asks for.
    fn join(guard: &Path, ask: Ask) -> Place {
        let id = NEXT_PLACE.fetch_add(1, Ordering::Relaxed);
        let waiting = Waiting {
            id,
            ask: ask.clone(),
            short: false,
        };
        let mut lines = LINES.lock();
        match lines.iter_mut().find(|line| line.guard == guard) {
            Some(line) => line.waiting.push_back(waiting),
            None => lines.push(Line {
                guard: guard.to_path_buf(),
                waiting: VecDeque::from([waiting]),
                running: Vec::new(),
                peak: 0,
            }),
        }
        Place {
            guard: guard.to_path_buf(),
            id,
            ask,
        }
    }

    /// `f` of its line.
    fn with<R: Default>(&self, f: impl FnOnce(&mut Line) -> R) -> R {
        (LINES.lock().iter_mut())
            .find(|line| line.guard == self.guard)
            .map_or_else(R::default, f)
    }

    /// Whether it is the first of the helpers that wait: of those asked for, or of the guesses'
    /// where none asked for waits.
    fn first(&self) -> bool {
        self.with(|line| {
            let mut waiting = line.waiting.iter();
            let asked = waiting
                .clone()
                .find(|helper| helper.ask.now() == Asked::Now);
            (asked.or_else(|| waiting.next())).is_some_and(|helper| helper.id == self.id)
        })
    }

    /// It found no room, and waits.
    fn waits_for_room(&self) {
        self.with(|line| {
            if let Some(helper) = line.waiting.iter_mut().find(|helper| helper.id == self.id) {
                helper.short = true;
            }
        });
    }

    /// Whether this guess's helper is to end now, with what this process's helpers hold together
    /// and the most they may: where one asked for waits for room and no call joined this one, or
    /// where they hold more than the smallest of their memory caps and this one is the first to
    /// go: the last started of the guesses' no call joined, then of those one joined, but for the
    /// ones admitted since. A cap is what the process's helpers might hold together as that helper
    /// started: the guesses' is ([`guess_cap`]), and one asked for alone has the room with the
    /// guesses' memory in it.
    fn gives_way(&self) -> Option<(u64, u64)> {
        self.with(|line| {
            let first = (line.running.iter())
                .filter(|run| !run.admitted)
                .max_by_key(|run| (run.ask.now() != Asked::Now, run.id))
                .map(|run| run.id);
            let (bytes, most) = (line.bytes(), line.running.iter().map(|run| run.cap).min()?);
            let short = self.ask.now() != Asked::Now
                && (line.waiting.iter())
                    .any(|helper| helper.short && helper.ask.now() == Asked::Now);
            (short || first == Some(self.id) && bytes > most).then_some((bytes, most))
        })
    }

    /// The guesses' helpers a call joined are admitted: the room holds them at their ceilings
    /// beside one that takes a seat now.
    fn admits_the_joined(&self) {
        self.with(|line| {
            for run in &mut line.running {
                run.admitted |= run.ask.now() == Asked::Now;
            }
        });
    }

    /// It starts at the memory cap `cap`, on a seat where `seat` says so.
    fn seated(&self, cap: u64, seat: bool) {
        self.with(|line| self.seat_in(line, cap, seat));
    }

    /// It took a seat, if none of its process's helpers holds one on its guard: whether it did.
    fn seated_alone(&self, cap: u64) -> bool {
        self.with(|line| {
            let alone = line.running.is_empty();
            if alone {
                self.seat_in(line, cap, true);
            }
            alone
        })
    }

    /// Moves it, in its `line`, from those that wait to those that run.
    fn seat_in(&self, line: &mut Line, cap: u64, seat: bool) {
        line.waiting.retain(|helper| helper.id != self.id);
        line.running.push(Running {
            id: self.id,
            bytes: 0,
            cap,
            ask: self.ask.clone(),
            seat,
            admitted: seat,
        });
    }

    /// Its process's footprint read `bytes`.
    fn read(&self, bytes: u64) {
        self.with(|line| {
            line.peak = line.peak.max(bytes);
            if let Some(run) = line.running.iter_mut().find(|run| run.id == self.id) {
                run.bytes = bytes;
            }
        });
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        let mut lines = LINES.lock();
        if let Some(line) = lines.iter_mut().find(|line| line.guard == self.guard) {
            line.waiting.retain(|helper| helper.id != self.id);
            line.running.retain(|run| run.id != self.id);
        }
    }
}

/// How a helper ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum HelperEnd {
    /// It ran to its end, with this status.
    Ended(ExitStatus),
    /// It was killed when its footprint, `bytes` at that read, was past its memory cap at the
    /// ceiling ([`Limits::memory`]).
    OverMemory {
        /// The footprint read that crossed the cap, in bytes.
        bytes: u64,
    },
    /// It was killed when its footprint, `bytes` at that read, was past its memory cap `cap`,
    /// which the host's room at its seat set below the ceiling ([`seat_cap`]).
    OverRoom {
        /// The footprint read that crossed the cap, in bytes.
        bytes: u64,
        /// The cap, in bytes.
        cap: u64,
    },
    /// It was a guess's, and was killed for the others ([`Place::gives_way`]).
    GaveWay {
        /// What this process's helpers held together, in bytes.
        bytes: u64,
        /// The most they may, in bytes.
        cap: u64,
    },
    /// It was killed at its time cap.
    OverTime,
    /// It was cancelled: killed, or never started where the cancel came while it waited for a
    /// seat.
    Cancelled,
    /// It never started: its seats, the process, its watch or its talk's thread failed, as said.
    NotStarted(String),
    /// It was killed because its footprint or its status could not be read, as said, so its caps
    /// could not hold.
    Unwatched(String),
}

impl HelperEnd {
    /// Whether the helper died of a fault, with no kill of the library's (the module's doc, "A
    /// helper's own end and its death"): it ended ([`HelperEnd::Ended`]) by a panic of its main
    /// thread, Rust's exit code 101, or by a fault: a fault's signal on Linux and macOS
    /// (`unix::faulted`), an exception's status on Windows (`windows::faulted`). No other end is a
    /// death: an exit with a code of its own, [`SERVED_NONE`] among them, Linux's dynamic
    /// loader's 127 and Windows' `STATUS_DLL_NOT_FOUND` at a start the loader failed, and every
    /// other signal or status, among them those another process ends it with: `SIGKILL` (the OOM
    /// killer's among them), `SIGTERM` (a service's stop), `SIGINT` and `SIGHUP` (a terminal's
    /// Ctrl+C and its close, which reach the helper in the library's process group), Windows'
    /// `STATUS_CONTROL_C_EXIT`, and a seccomp filter's `SIGSYS`, a host's policy. macOS's `dyld`
    /// ends a start it failed with `SIGABRT`, a death; the helper links only the system's
    /// libraries there, and opens the Vulkan loader and its driver with `dlopen`.
    pub(crate) fn died(&self) -> bool {
        match self {
            HelperEnd::Ended(status) => status.code() == Some(PANICKED) || host::faulted(*status),
            _ => false,
        }
    }
}

/// What the helper's thread read of a process's footprint, every [`POLL`] from its start to its
/// end (the module's doc says what each OS counts), and the cap they were held to.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Footprints {
    /// The process's memory cap, in bytes ([`seat_cap`]); 0 where it never started.
    pub(crate) cap: u64,
    /// The largest footprint read, in bytes: the one past the cap, for a process killed at it.
    pub(crate) peak: u64,
    /// The largest growth from one read to the next, in bytes.
    pub(crate) most_growth: u64,
    /// How many reads there were.
    pub(crate) reads: u64,
    /// The last read, in bytes.
    last: u64,
}

impl Footprints {
    /// Takes a read of `bytes`.
    fn read(&mut self, bytes: u64) {
        if self.reads > 0 {
            self.most_growth = self.most_growth.max(bytes.saturating_sub(self.last));
        }
        self.peak = self.peak.max(bytes);
        self.last = bytes;
        self.reads = self.reads.saturating_add(1);
    }
}

/// A helper's state, which its thread and its [`Helper`] share.
#[derive(Debug, Default)]
struct State {
    /// Whether it was cancelled.
    cancelled: bool,
    /// Its process's id, once the process has started.
    pid: Option<u32>,
    /// How it ended, once it has. The library takes it in its `on_end`.
    end: Option<HelperEnd>,
}

/// [`State`] under its lock, and the condition its changes are signalled on.
#[derive(Debug, Default)]
struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

impl Shared {
    /// Waits on `state` until [`POLL`] from now, or until a change is signalled.
    fn wait_a_poll(&self, clock: &OsClock, state: &mut MutexGuard<'_, State>) {
        let deadline = Deadline::Mono(clock.now_mono().saturating_add(POLL));
        clock.wait_until(&self.changed, state, deadline);
    }
}

/// A helper process, from its start until it has ended: the caller's handle on it.
#[derive(Debug)]
pub(crate) struct Helper {
    shared: Arc<Shared>,
}

impl Helper {
    /// Starts the helper `run` names on a thread of its own, which takes a seat of the host's
    /// in this process's order of starts, starts and watches the process, and runs `talk` with
    /// the process's stdin and stdout on another thread, which hands its result to `answered` as it
    /// has it, the process running still or not. Once the process has ended, the talk
    /// has returned and the seat is free, it calls `on_end` with how the process ended, what its
    /// footprint's reads saw (none where it never started) and the talk's result: `None` where no
    /// talk ran, or where it panicked. Returns at once; fails only where the helper's thread
    /// cannot start.
    pub(crate) fn start<T: Send + 'static>(
        run: HelperRun,
        talk: impl FnOnce(ChildStdin, ChildStdout) -> T + Send + 'static,
        answered: impl FnOnce(&T) + Send + 'static,
        on_end: impl FnOnce(&HelperEnd, Footprints, Option<T>) + Send + 'static,
    ) -> io::Result<Helper> {
        let shared = Arc::new(Shared::default());
        let theirs = Arc::clone(&shared);
        // Its place is taken here, on the caller's thread, so the helpers wait in the order they
        // were started, whatever order their threads run in.
        let place = Place::join(&run.seats.guard, run.ask.clone());
        crate::core::work::standby::start("reims-vgpu.compile-helper", move || {
            let (end, footprints, said) = watch(run, (talk, answered), place, &theirs);
            theirs.state.lock().end = Some(end.clone());
            theirs.changed.notify_all();
            on_end(&end, footprints, said);
        })?;
        Ok(Helper { shared })
    }

    /// The process's id, once it has started.
    #[cfg(test)]
    pub(crate) fn pid(&self) -> Option<u32> {
        self.shared.state.lock().pid
    }

    /// Cancels the helper: its thread kills the process at once, or starts none where it still
    /// waits for a seat. The end is [`HelperEnd::Cancelled`] unless the process ended first.
    pub(crate) fn cancel(&self) {
        self.shared.state.lock().cancelled = true;
        self.shared.changed.notify_all();
    }

    /// Waits for the helper's end.
    #[cfg(test)]
    pub(crate) fn wait(&self) -> HelperEnd {
        let clock = OsClock::new();
        let mut state = self.shared.state.lock();
        loop {
            if let Some(end) = &state.end {
                return end.clone();
            }
            clock.wait(&self.shared.changed, &mut state);
        }
    }
}

/// The helper's thread: takes a seat, runs the process and its talk until both have ended, then
/// frees the seat and leaves its line.
fn watch<T: Send + 'static>(
    run: HelperRun,
    talk: (
        impl FnOnce(ChildStdin, ChildStdout) -> T + Send + 'static,
        impl FnOnce(&T) + Send + 'static,
    ),
    place: Place,
    shared: &Shared,
) -> (HelperEnd, Footprints, Option<T>) {
    let clock = OsClock::new();
    let (seat, cap) = match take_seat(&run, &place, shared, &clock) {
        Ok(Some(seated)) => seated,
        Ok(None) => return (HelperEnd::Cancelled, Footprints::default(), None),
        Err(e) => {
            let guard = run.seats.guard.display();
            let end = HelperEnd::NotStarted(format!("the seats of {guard}: {e}"));
            return (end, Footprints::default(), None);
        }
    };
    let ended = run_watched(run, cap, talk, &place, shared, &clock);
    drop(seat);
    drop(place);
    ended
}

/// What a helper took a seat beside: how many seats other helpers held, the room read where it
/// was read, and what this process's running helpers held then. To a helper asked for, what the
/// guesses' hold is part of the room, and of nothing else.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Beside {
    held: usize,
    room: Option<u64>,
    ours: u64,
}

/// What a try for a seat found.
#[derive(Debug)]
enum Tried {
    /// It holds seat `n`, taken beside what it says.
    Seated(usize, Beside),
    /// It starts with no seat, a guess's, beside what it says and at the memory cap.
    Unseated(Beside, u64),
    /// The guard or every seat is held.
    Full,
    /// A seat is free, but the room does not admit it beside the others: `Some` where the room
    /// was read, `None` where it was read too lately to read again.
    NoRoom(Option<Beside>),
}

/// Takes a seat of `run`'s for the helper at `place`: once it is the first of this process's
/// helpers that wait, a seat is free and [`admits`] lets it start beside the running helpers, tried
/// every [`POLL`], the room read at most every [`ROOM_POLL`] beside them; with the helper's memory
/// cap ([`seat_cap`]), a guess's with no seat ([`guess_cap`]); `None` where it was cancelled first,
/// or is a guess's whose library is gone or that waited [`GUESS_WAIT`].
fn take_seat(
    run: &HelperRun,
    place: &Place,
    shared: &Shared,
    clock: &OsClock,
) -> io::Result<Option<(Option<File>, u64)>> {
    let seats = &run.seats;
    if let Some(dir) = seats.guard.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let guard = open_lock(&seats.guard)?;
    let mut files = (0..seats.count.max(1))
        .map(|n| open_lock(&seats.seat(n)))
        .collect::<io::Result<Vec<File>>>()?;
    let mut room_read: Option<MonoTime> = None;
    let mut said_waiting = false;
    let began = clock.now_mono();
    let mut state = shared.state.lock();
    loop {
        let over = match run.ask.now() {
            Asked::Now => false,
            Asked::Guessed => clock.now_mono().saturating_duration_since(began) >= GUESS_WAIT,
            Asked::Gone => true,
        };
        if state.cancelled || over {
            return Ok(None);
        }
        if place.first() {
            let now = clock.now_mono();
            let may_read =
                room_read.is_none_or(|at| now.saturating_duration_since(at) >= ROOM_POLL);
            let ceiling = run.limits.memory;
            let tried = MutexGuard::unlocked(&mut state, || {
                try_seat(seats, ceiling, place, &guard, &files, may_read)
            });
            match tried {
                Tried::Unseated(beside, cap) => {
                    log::info!(
                        "{}: its helper, a guess's, starts beside {} seats held: {}",
                        run.label,
                        beside.held,
                        room_line(beside, cap)
                    );
                    return Ok(Some((None, cap)));
                }
                Tried::Seated(n, beside) => {
                    let cap = seat_cap(ceiling, beside);
                    // Alone at the ceiling at debug; beside others, or below the ceiling, at info.
                    let level = if beside.held == 0 && cap == ceiling {
                        log::Level::Debug
                    } else {
                        log::Level::Info
                    };
                    log::log!(
                        level,
                        "{}: its helper takes a seat beside {} of the host's {}: {}",
                        run.label,
                        beside.held,
                        seats.count,
                        room_line(beside, cap)
                    );
                    return Ok(Some((Some(files.swap_remove(n)), cap)));
                }
                Tried::NoRoom(Some(beside)) => {
                    room_read = Some(now);
                    // The first wait at info; each read after it, once a ROOM_POLL, at debug.
                    let level = if said_waiting {
                        log::Level::Debug
                    } else {
                        log::Level::Info
                    };
                    said_waiting = true;
                    log::log!(
                        level,
                        "{}: its helper waits for room beside {} of the host's {} seats: {}",
                        run.label,
                        beside.held,
                        seats.count,
                        room_line(beside, ceiling)
                    );
                }
                Tried::NoRoom(None) | Tried::Full => {}
            }
            if state.cancelled {
                return Ok(None);
            }
        }
        shared.wait_a_poll(clock, &mut state);
    }
}

/// The room a helper whose cap is `cap` was admitted or kept waiting by, for its line.
fn room_line(beside: Beside, cap: u64) -> String {
    let mib = |bytes: u64| bytes >> 20;
    let room = match beside.room {
        None => "none said".to_owned(),
        Some(room) => format!("{} MiB", mib(room)),
    };
    format!(
        "the host's room beside the guest's RAM {room}, this process's helpers holding {} MiB, \
         a helper's cap {} MiB",
        mib(beside.ours),
        mib(cap)
    )
}

/// Opens the lock file at `path`, created where it is missing.
fn open_lock(path: &Path) -> io::Result<File> {
    File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
}

/// One try for a seat of `seats`, whose lock files are `files`, under their guard, `guard`: the
/// seats held counted, and one taken where one is free and [`admits`] lets a helper whose cap is
/// `cap` start beside them, the room read beside them only where `may_read` says so, and always
/// where none is held, for the cap of a helper alone ([`seat_cap`]). Files that take no lock leave
/// it to [`seat_without_locks`].
fn try_seat(
    seats: &Seats,
    cap: u64,
    place: &Place,
    guard: &File,
    files: &[File],
    may_read: bool,
) -> Tried {
    try_locked_seat(seats, cap, place, guard, files, may_read)
        .unwrap_or_else(|e| seat_without_locks(seats, cap, place, &e))
}

/// Counts the helpers that took a seat without its lock ([`seat_without_locks`]).
const NO_LOCKS: &str = "compile-helper-without-locks";

/// A seat where the seats' files take no lock, as `e` says: the first one, for one helper of this
/// process at a time, as other processes' are not known of.
///
/// A guess's takes none, as it would keep one asked for waiting.
fn seat_without_locks(seats: &Seats, cap: u64, place: &Place, e: &io::Error) -> Tried {
    if place.ask.now() != Asked::Now || !place.seated_alone(cap) {
        return Tried::Full;
    }
    crate::counted_warn!(
        NO_LOCKS,
        "{} takes no lock ({e}): this VM's long pipeline compiles run one at a time, not knowing \
         of other VMs'",
        seats.guard.display()
    );
    let beside = Beside {
        held: 0,
        room: (seats.room)(),
        ours: 0,
    };
    Tried::Seated(0, beside)
}

/// [`try_seat`], whose error is a lock's.
fn try_locked_seat(
    seats: &Seats,
    cap: u64,
    place: &Place,
    guard: &File,
    files: &[File],
    may_read: bool,
) -> io::Result<Tried> {
    match guard.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => return Ok(Tried::Full),
        Err(TryLockError::Error(e)) => return Err(e),
    }
    let tried = count_and_take(seats, cap, place, files, may_read);
    // A guard that stays locked frees at the files' close, at the end of the wait.
    let _ = guard.unlock();
    tried
}

/// [`try_locked_seat`]'s work under the guard.
fn count_and_take(
    seats: &Seats,
    cap: u64,
    place: &Place,
    files: &[File],
    may_read: bool,
) -> io::Result<Tried> {
    let mut free = Vec::new();
    for (n, file) in files.iter().enumerate() {
        match file.try_lock() {
            Ok(()) => free.push(n),
            Err(TryLockError::WouldBlock) => {}
            Err(TryLockError::Error(e)) => {
                unlock(files, &free);
                return Err(e);
            }
        }
    }
    let held = files.len().saturating_sub(free.len());
    let Some((&seat, others)) = free.split_first() else {
        return Ok(Tried::Full);
    };
    let (ours, joined) = place.with(|line| line.asked());
    let guess = place.ask.now() != Asked::Now;
    // The helpers asked for that run: those on the seats, and a guess's that a call joined.
    let asked = held.saturating_add(joined);
    if !may_read && (guess || asked > 0) {
        unlock(files, &free);
        return Ok(Tried::NoRoom(None));
    }
    let room = (seats.room)();
    if guess {
        unlock(files, &free);
        return Ok(start_guess(
            seats,
            cap,
            place,
            held.saturating_sub(ours),
            room,
        ));
    }
    let (bytes, (_, freed)) = place.with(|line| (line.bytes(), line.guesses()));
    let beside = Beside {
        held: asked,
        room: room.map(|room| room.saturating_add(freed)),
        ours: bytes.saturating_sub(freed),
    };
    if !admits(asked, cap, beside.room, beside.ours) {
        unlock(files, &free);
        place.waits_for_room();
        return Ok(Tried::NoRoom(Some(beside)));
    }
    unlock(files, others);
    if asked > 0 {
        place.admits_the_joined();
    }
    place.seated(seat_cap(cap, beside), true);
    Ok(Tried::Seated(seat, beside))
}

/// Starts the guess's helper at `place` with no seat, beside this process's helpers and the
/// `others` of other processes, where [`guess_cap`] and [`guesses_most`] let it.
fn start_guess(
    seats: &Seats,
    ceiling: u64,
    place: &Place,
    others: usize,
    room: Option<u64>,
) -> Tried {
    let (running, peak, guesses) = place.with(|line| {
        let running: Vec<u64> = line.running.iter().map(|run| run.bytes).collect();
        (running, line.peak, line.guesses().0)
    });
    let beside = Beside {
        held: others.saturating_add(running.len()).saturating_sub(guesses),
        room,
        ours: (running.iter()).fold(0, |sum, &bytes| sum.saturating_add(bytes)),
    };
    let expected = peak.max(ceiling / GUESS_PART);
    let cap = guess_cap(ceiling, room, others, &running, expected)
        .filter(|_| guesses < guesses_most(seats.count));
    match cap {
        Some(cap) => {
            place.seated(cap, false);
            Tried::Unseated(beside, cap)
        }
        None => Tried::NoRoom(Some(beside)),
    }
}

/// Frees the seats `taken` of `files`. A seat that stays locked frees at the files' close.
fn unlock(files: &[File], taken: &[usize]) {
    for &n in taken {
        if let Some(file) = files.get(n) {
            let _ = file.unlock();
        }
    }
}

/// Starts the process and watches it, starts its talk, and polls the process, whose memory cap is
/// `cap`, until it ends or is killed; then waits for the talk's end.
fn run_watched<T: Send + 'static>(
    run: HelperRun,
    cap: u64,
    talk: (
        impl FnOnce(ChildStdin, ChildStdout) -> T + Send + 'static,
        impl FnOnce(&T) + Send + 'static,
    ),
    place: &Place,
    shared: &Shared,
    clock: &OsClock,
) -> (HelperEnd, Footprints, Option<T>) {
    let none = Footprints::default();
    let mut command = Command::new(&run.program);
    command
        .args(&run.args)
        .envs(run.envs.iter().map(|(k, v)| (k, v)))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        // The helper's lines go to the host's stderr, as the library's do.
        .stderr(Stdio::inherit());
    host::prepare(&mut command);
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(e) => {
            let end = HelperEnd::NotStarted(format!("{}: {e}", run.program.display()));
            return (end, none, None);
        }
    };
    let started = clock.now_mono();
    let watched = match host::Watched::new(&child) {
        Ok(watched) => watched,
        Err(e) => {
            end_process(&mut child);
            return (HelperEnd::NotStarted(format!("its watch: {e}")), none, None);
        }
    };
    shared.state.lock().pid = Some(child.id());
    let talking = match start_talk(&mut child, talk) {
        Ok(talking) => talking,
        Err(e) => {
            end_process(&mut child);
            return (HelperEnd::NotStarted(format!("its talk: {e}")), none, None);
        }
    };
    let caps = Caps {
        memory: cap,
        ceiling: run.limits.memory,
        time: run.limits.time,
    };
    let awake = Awake::since(started);
    let (end, footprints) = poll(&mut child, &watched, caps, awake, place, shared, clock);
    // The talk ends once the process has: its pipes read their end, and its writes fail.
    let said = talking.join().ok().flatten();
    // `watched` goes before `child`, whose process handle it reads on Windows.
    (end, footprints, said)
}

/// Runs `talk` with the process's pipes on a thread of its own, and hands its result to `answered`
/// there: `None` where the talk panicked. A panic of the talk is refused and does not end this
/// process, since the compile the helper was started for is then made without it.
fn start_talk<T: Send + 'static>(
    child: &mut Child,
    (talk, answered): (
        impl FnOnce(ChildStdin, ChildStdout) -> T + Send + 'static,
        impl FnOnce(&T) + Send + 'static,
    ),
) -> io::Result<JoinHandle<Option<T>>> {
    let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
        return Err(io::Error::other("the process has no pipes"));
    };
    crate::core::work::spawn_driver("reims-vgpu.compile-helper-talk", move || {
        host::mask_broken_pipes();
        let said = refusing(|| talk(stdin, stdout)).ok();
        if let Some(said) = &said {
            answered(said);
        }
        said
    })
}

/// A running helper's caps.
#[derive(Debug, Clone, Copy)]
struct Caps {
    /// Its memory cap, in bytes ([`seat_cap`]).
    memory: u64,
    /// The ceiling, [`Limits::memory`]: a cap below it is the room's.
    ceiling: u64,
    /// Its time cap, [`Limits::time`].
    time: Duration,
}

/// How long a helper has run while the host was awake, read once a poll: the time between the
/// reads, each gap at [`GAP_MOST`] at most, so that a host's sleep adds that and no more.
#[derive(Debug)]
struct Awake {
    /// The read before, or the helper's start.
    last: MonoTime,
    /// The time counted up to `last`.
    run: Duration,
}

impl Awake {
    /// Nothing counted yet of a helper that started at `start`.
    fn since(start: MonoTime) -> Awake {
        Awake {
            last: start,
            run: Duration::ZERO,
        }
    }

    /// The time counted up to `now`.
    fn read(&mut self, now: MonoTime) -> Duration {
        let gap = now.saturating_duration_since(self.last);
        self.last = now;
        self.run = self.run.saturating_add(gap.min(GAP_MOST));
        self.run
    }
}

impl Caps {
    /// The end of a helper whose footprint read `bytes` past its memory cap: at the ceiling, over
    /// memory; below it, over the room.
    fn past_memory(&self, bytes: u64) -> HelperEnd {
        if self.memory < self.ceiling {
            HelperEnd::OverRoom {
                bytes,
                cap: self.memory,
            }
        } else {
            HelperEnd::OverMemory { bytes }
        }
    }
}

/// Polls the process every [`POLL`] until it ends, or kills it at a cancel, past its memory cap,
/// at its time cap, a guess's where its library is gone or it gives way ([`Place::gives_way`]), or
/// where its footprint cannot be read; with what its footprint's reads saw,
/// each read also kept at its `place` for the room of the helpers that wait.
fn poll(
    child: &mut Child,
    watched: &host::Watched,
    caps: Caps,
    mut awake: Awake,
    place: &Place,
    shared: &Shared,
    clock: &OsClock,
) -> (HelperEnd, Footprints) {
    let mut footprints = Footprints {
        cap: caps.memory,
        ..Footprints::default()
    };
    let end = loop {
        if let Some(end) = ended(child) {
            break end;
        }
        let ran = awake.read(clock.now_mono());
        let gone = place.ask.now() == Asked::Gone;
        let killed = if gone || shared.state.lock().cancelled {
            Some(HelperEnd::Cancelled)
        } else {
            let read = watched.footprint().inspect(|&bytes| {
                footprints.read(bytes);
                place.read(bytes);
            });
            match read {
                Ok(bytes) if bytes > caps.memory => Some(caps.past_memory(bytes)),
                Ok(_) => match place.gives_way() {
                    Some((bytes, cap)) => Some(HelperEnd::GaveWay { bytes, cap }),
                    None => (ran >= caps.time).then_some(HelperEnd::OverTime),
                },
                // A process that ended since the look above has no footprint to read.
                Err(e) => match ended(child) {
                    Some(end) => break end,
                    None => Some(HelperEnd::Unwatched(format!("its footprint: {e}"))),
                },
            }
        };
        if let Some(end) = killed {
            end_process(child);
            break end;
        }
        let mut state = shared.state.lock();
        if !state.cancelled {
            shared.wait_a_poll(clock, &mut state);
        }
    };
    (end, footprints)
}

/// How the process ended, where it has. A look that fails kills it, as its caps cannot hold.
fn ended(child: &mut Child) -> Option<HelperEnd> {
    match child.try_wait() {
        Ok(Some(status)) => Some(HelperEnd::Ended(status)),
        Ok(None) => None,
        Err(e) => {
            end_process(child);
            Some(HelperEnd::Unwatched(format!("its status: {e}")))
        }
    }
}

/// Kills the process and reaps it.
fn end_process(child: &mut Child) {
    // A process that has already ended refuses the kill, and is reaped all the same.
    let _ = child.kill();
    let _ = child.wait();
}

/// The program `name` beside the process's executable, with the OS's executable suffix. Err: why it
/// cannot be run.
pub(crate) fn beside_us(name: &str) -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| format!("the process's executable: {e}"))?;
    let program = exe.with_file_name(format!("{name}{}", std::env::consts::EXE_SUFFIX));
    if program.is_file() {
        Ok(program)
    } else {
        Err(format!("{} is not there", program.display()))
    }
}

/// The helper's side: arms what ends the helper with the library's process where the OS needs the
/// helper's part, on macOS (the module's doc). The helper's main calls it as its work begins.
pub(crate) fn end_with_parent() -> io::Result<()> {
    host::watch_parent()
}

/// The helper's side: sets the calling process's core-file limit to none, soft and hard, on Linux
/// and macOS, and does nothing on Windows (the module's doc, "A helper's crash writes no core
/// file"). The helper's main calls it first.
pub(crate) fn no_core_files() -> io::Result<()> {
    host::no_core_files()
}
