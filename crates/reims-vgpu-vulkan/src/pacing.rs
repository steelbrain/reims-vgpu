//! The pacing line: what a host's ask for the counts writes beside them (`reims-vgpu`'s
//! `GraphicsDevice::write_counts`, the C API's `rvg_write_counts`, which QEMU's device calls when
//! `reims-ctl report` sets its `x-write-counts` property), so a report of a slow app says whether
//! the guest's CPU, the GPU or our host code limits it. Each ask takes a reading ([`write_at_ask`]),
//! and an ask whose reading before it is from [`SPAN_LEAST`] to [`SPAN_MOST`] earlier writes one
//! line on stderr covering the span between the two; `reims-ctl report` asks twice, 10 s apart. An
//! ask with no such reading before it writes no line. The line:
//!
//! `reims-vgpu: pacing over <s> s: presents <n>/s, interval p50 <ms> ms p99 <ms> ms; gpu per frame
//! p50 <ms> ms p99 <ms> ms, busy <n>%; cpu vcpu <n>% (<k> threads, busiest <n>%), ours <n>%
//! (decoder <n>%, completion <n>%, window <n>%, video <n>%, <name> <n>%, …), rest <n>%`
//!
//! - **Presents**: the presents each display showed in the span ([`presented`], at a present's
//!   show, in the display's order), a second, and the time between each one's show and the show
//!   before it at the 50th and 99th percentiles by nearest rank. A display other than 0 that
//!   presented in the span has a part of its own, `display <i> presents …`. Kept in a ring of the
//!   last [`RING`] shows per display: where the span holds more, the rate is over the time the ring
//!   still covers.
//! - **GPU**: the GPU time of the command buffers that completed in the span, from rt's GPU start
//!   and end timestamps of each ([`gpu_ran`]), merged where they overlap: per frame (the time
//!   between each of display 0's shows and the show before it, at the same percentiles) and as a
//!   share of the span (`busy`). It counts every command buffer the platform commits on rt, the
//!   guest's and the host's own (the window's draws, the surfaces' copies, tiled textures' takes, a
//!   retired swapchain's clear). rt times none of its own command buffers (its uploads, zero fills,
//!   staging copies and `Managed` copy-ins), nor a command buffer that ended with an error or ran
//!   untimed (its GPU start 0): those are not in it, and the line says how many command buffers had
//!   no times (`<u> of <n> command buffers without GPU times`). Where none had times the GPU's part
//!   says so and gives no time (`gpu: none of <n> command buffers had GPU times`); where none
//!   completed, `gpu idle`. The host's video decodes and encodes run on the GPU's video engines,
//!   outside any command buffer, and are not in it.
//! - **CPU**: each thread's CPU time in the span, as a share of one core, from the OS's own count
//!   for each thread of the process, read only at the asks (`crate::os::thread_times`): on Linux
//!   `/proc/self/task/<tid>/schedstat`'s time on the CPU (`stat`'s `utime` and `stime` where it
//!   has none) and the thread's name from its `comm`, which Linux cuts to 15 bytes, so a thread of
//!   ours with a longer name keeps its whole name for the line while it lives
//!   ([`name_this_thread`]); on macOS the Mach thread info calls (`task_threads`, then
//!   `thread_info`'s `THREAD_EXTENDED_INFO`, its user and system time and its pthread name, and
//!   `THREAD_IDENTIFIER_INFO`, its thread ID); on Windows a snapshot of the process's
//!   threads, `GetThreadTimes`' kernel and user time and `GetThreadDescription`'s name. A thread
//!   that ended in the span is not in it. Three groups: QEMU's vCPU threads (`CPU <n>/<accel>`,
//!   as QEMU names them), with the busiest one; ours (the library's threads, named
//!   `reims-vgpu…`, and rt's, `m2v-…`), by role ([`ROLES`]: decoder, completion, window, video),
//!   each role with its busiest thread where it has two or more, and the others by their names
//!   (without `reims-vgpu.`, a numbered thread's number left out), those of 1% or more; and the
//!   rest of the process.
//!
//! How to read it (docs/conventions.md, "The pacing line"): vCPU threads pinned while the GPU's
//! time and ours are low is the guest's CPU; GPU time per frame that fills the present interval
//! is the GPU; our threads pinned is ours.
//!
//! What it keeps while the guest runs is bounded and fixed: a ring of [`RING`] shows per display
//! ([`DISPLAYS`] of them), and four counters of the GPU's time; a present's show stores its time
//! and the GPU's time so far, and a command buffer's completion adds its time. A diagnostic: nothing
//! decides on it, and the guest sees nothing of it.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::core::num::{ToU64 as _, ToUsize as _};
use crate::core::sync::Mutex;

/// The displays the line covers, display `i` by ring `i`: the reims-graphics device's most
/// (`RGFX_DISPLAYS_MAX`).
pub const DISPLAYS: usize = 4;

/// The shows a display's ring keeps: 10 s of a display at 409 Hz.
pub const RING: usize = 4096;

/// The shortest span the line covers, in nanoseconds: an ask sooner after the one before it
/// writes no line, and its reading is the next ask's start.
pub const SPAN_LEAST: u64 = 2_000_000_000;

/// The longest span the line covers, in nanoseconds: an ask later than this after the one before
/// it writes no line.
pub const SPAN_MOST: u64 = 60_000_000_000;

/// The roles of our threads the line names, each by the prefixes of its threads' names: the
/// decoder (the device's control thread, ring 0's lanes, a queue's service thread and lane, which
/// carry out the guest's messages and command buffers), the completion of command buffers (rt's two
/// completion threads and the platform's queue of handlers handed on), the windows (their render
/// threads and, on Linux, the UI thread) and the device's video.
pub const ROLES: [(&str, &[&str]); 4] = [
    (
        "decoder",
        &[
            "reims-vgpu.graphics-control",
            "reims-vgpu.graphics-ring0-",
            "reims-vgpu.graphics-context-",
            "reims-vgpu.graphics-presents",
            "reims-vgpu.graphics-block-",
            "reims-vgpu.graphics-queue-",
            "reims-vgpu.graphics-lane-",
        ],
    ),
    (
        "completion",
        &[
            "m2v-complete",
            "m2v-host",
            "m2v-standby",
            "reims-vgpu.rt-handed-on",
        ],
    ),
    ("window", &["reims-vgpu.window", "reims-vgpu.ui"]),
    (
        "video",
        &[
            "reims-vgpu.graphics-video",
            "reims-vgpu.video",
            "reims-vgpu-video.",
        ],
    ),
];

/// The bytes of a thread's name Linux keeps (`TASK_COMM_LEN` less its NUL).
const LINUX_NAME_BYTES: usize = 15;

/// The end of the GPU's time merged so far ([`gpu_ran`]), on rt's host clock.
static BUSY_END: AtomicU64 = AtomicU64::new(0);
/// The GPU's time merged so far, in nanoseconds ([`gpu_ran`]).
static BUSY: AtomicU64 = AtomicU64::new(0);
/// The command buffers completed with GPU times.
static TIMED: AtomicU64 = AtomicU64::new(0);
/// The command buffers completed without them.
static UNTIMED: AtomicU64 = AtomicU64::new(0);

/// Each display's last shows, display `i`'s at index `i`.
static PRESENTS: [Mutex<Ring>; DISPLAYS] = [const { Mutex::new(Ring::EMPTY) }; DISPLAYS];

/// The last ask's reading.
static LAST: Mutex<Option<Reading>> = Mutex::new(None);

/// A command buffer completed, the GPU having run it from `start` to `end` on rt's host clock (its
/// `GPUStartTime` and `GPUEndTime`; a start of 0 for one rt ran untimed or that ended with an
/// error): the part of its run past every run counted before it is added to the GPU's time, so
/// two that overlap count their overlap once.
pub fn gpu_ran(start: u64, end: u64) {
    if start == 0 || end < start {
        UNTIMED.fetch_add(1, Relaxed);
        return;
    }
    TIMED.fetch_add(1, Relaxed);
    let before = BUSY_END.fetch_max(end, Relaxed);
    let from = start.max(before);
    if end > from {
        BUSY.fetch_add(end - from, Relaxed);
    }
}

/// Display `display` showed a present now: its time and the GPU's time so far join its ring.
pub fn presented(display: usize) {
    let Some(ring) = PRESENTS.get(display) else {
        return;
    };
    let at = metal2vulkan_runtime::host_time();
    let busy = BUSY.load(Relaxed);
    ring.lock().push(Show { at, busy });
}

/// The calling thread, one of ours, keeps its whole name for the line while it lives, where the
/// OS cuts the name it gives the thread (Linux, at 15 bytes); nothing elsewhere. Called first on a
/// thread of ours whose name may be longer.
pub fn name_this_thread() {
    #[cfg(target_os = "linux")]
    crate::os::keep_thread_name();
}

/// A host's ask for the counts: takes a reading now, and writes the line on stderr, in one write,
/// where the ask before it took one from [`SPAN_LEAST`] to [`SPAN_MOST`] earlier (the module doc).
/// The OS's count of each thread's CPU time is read here, and only here.
pub fn write_at_ask() {
    let threads = crate::os::thread_times();
    let reading = Reading {
        at: metal2vulkan_runtime::host_time(),
        gpu: Gpu::now(),
        threads: threads
            .into_iter()
            .map(|t| (t.id, (t.name, t.cpu_ns)))
            .collect(),
    };
    let line = {
        let mut last = LAST.lock();
        let line = (last.as_ref()).and_then(|before| between(before, &reading));
        *last = Some(reading);
        line
    };
    if let Some(line) = line {
        crate::core::logging::write_stderr(&line);
    }
}

/// One thread of the process as the OS counts it at an ask (`crate::os::thread_times`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThreadTime {
    /// The OS's ID of it, unique among the process's live threads.
    pub id: u64,
    /// Its name, as the OS gives it ([`name_this_thread`] on Linux).
    pub name: String,
    /// Its CPU time since it began, user and system, in nanoseconds.
    pub cpu_ns: u64,
}

/// A display's show: when, on rt's host clock, and the GPU's time merged by then.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Show {
    at: u64,
    busy: u64,
}

/// A display's last [`RING`] shows.
struct Ring {
    shows: [Show; RING],
    /// The shows pushed since the process began.
    pushed: u64,
}

impl Ring {
    const EMPTY: Ring = Ring {
        shows: [Show { at: 0, busy: 0 }; RING],
        pushed: 0,
    };

    /// `show` joins the ring, in the place of its oldest where it is full.
    fn push(&mut self, show: Show) {
        let at = (self.pushed % RING.to_u64()).to_usize();
        if let Some(slot) = self.shows.get_mut(at) {
            *slot = show;
        }
        self.pushed = self.pushed.wrapping_add(1);
    }

    /// The shows kept, oldest first.
    fn kept(&self) -> Vec<Show> {
        let first = self.pushed.saturating_sub(RING.to_u64());
        (first..self.pushed)
            .filter_map(|n| self.shows.get((n % RING.to_u64()).to_usize()).copied())
            .collect()
    }

    /// Whether the ring holds fewer shows than were pushed.
    fn wrapped(&self) -> bool {
        self.pushed > RING.to_u64()
    }
}

/// The GPU's counters at a reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Gpu {
    busy: u64,
    timed: u64,
    untimed: u64,
}

impl Gpu {
    fn now() -> Gpu {
        Gpu {
            busy: BUSY.load(Relaxed),
            timed: TIMED.load(Relaxed),
            untimed: UNTIMED.load(Relaxed),
        }
    }
}

/// What an ask read: when, the GPU's counters, and each thread's name and CPU time by its ID.
struct Reading {
    at: u64,
    gpu: Gpu,
    threads: HashMap<u64, (String, u64)>,
}

/// The line of the span from `before` to `now`, where it is from [`SPAN_LEAST`] to
/// [`SPAN_MOST`] long.
fn between(before: &Reading, now: &Reading) -> Option<String> {
    let span = now.at.checked_sub(before.at)?;
    if !(SPAN_LEAST..=SPAN_MOST).contains(&span) {
        return None;
    }
    let displays: Vec<Shows> = PRESENTS
        .iter()
        .map(|ring| {
            let ring = ring.lock();
            Shows {
                kept: ring.kept(),
                wrapped: ring.wrapped(),
            }
        })
        .collect();
    let gpu = Gpu {
        busy: now.gpu.busy.saturating_sub(before.gpu.busy),
        timed: now.gpu.timed.saturating_sub(before.gpu.timed),
        untimed: now.gpu.untimed.saturating_sub(before.gpu.untimed),
    };
    let threads: Vec<(String, u64)> = (now.threads.iter())
        .map(|(id, (name, cpu))| {
            let was = before.threads.get(id).map_or(0, |&(_, was)| was);
            (name.clone(), cpu.saturating_sub(was))
        })
        .collect();
    Some(line(span, before.at, now.at, &displays, gpu, &threads))
}

/// A display's shows as an ask reads its ring.
struct Shows {
    /// Oldest first.
    kept: Vec<Show>,
    /// Whether the ring lost shows older than `kept`'s first.
    wrapped: bool,
}

/// A display's part of the span from `from` to `to`: its shows in it, the covered time (the span,
/// or from the oldest show the ring kept where it lost older ones), each show's interval from the
/// show before it, and the GPU's time between the two.
struct InSpan {
    count: u64,
    covered: u64,
    intervals: Vec<u64>,
    frames: Vec<u64>,
}

fn in_span(shows: &Shows, from: u64, to: u64) -> InSpan {
    let mut count = 0u64;
    let (mut intervals, mut frames) = (Vec::new(), Vec::new());
    let mut previous: Option<Show> = None;
    for &show in &shows.kept {
        if show.at > from && show.at <= to {
            count = count.saturating_add(1);
            if let Some(previous) = previous {
                intervals.push(show.at.saturating_sub(previous.at));
                frames.push(show.busy.saturating_sub(previous.busy));
            }
        }
        if show.at <= to {
            previous = Some(show);
        }
    }
    let oldest = shows.kept.first().map_or(from, |s| s.at);
    let start = if shows.wrapped {
        from.max(oldest)
    } else {
        from
    };
    intervals.sort_unstable();
    frames.sort_unstable();
    InSpan {
        count,
        covered: to.saturating_sub(start),
        intervals,
        frames,
    }
}

/// The value at percentile `p` of `sorted`, by nearest rank: the smallest value at or below which
/// `p` percent of them lie; `None` for none.
fn percentile(sorted: &[u64], p: u64) -> Option<u64> {
    let n = sorted.len().to_u64();
    if n == 0 {
        return None;
    }
    let rank = n.saturating_mul(p).div_ceil(100).max(1);
    sorted.get(rank.saturating_sub(1).to_usize()).copied()
}

/// `ns` in milliseconds, to a tenth.
fn ms(ns: u64) -> String {
    let tenths = ns.saturating_add(50_000) / 100_000;
    format!("{}.{}", tenths / 10, tenths % 10)
}

/// `part` of `whole`, in percent, rounded.
fn percent(part: u64, whole: u64) -> u64 {
    if whole == 0 {
        return 0;
    }
    let p = (u128::from(part) * 100 + u128::from(whole) / 2) / u128::from(whole);
    u64::try_from(p).unwrap_or(u64::MAX)
}

/// `count` in `ns`, a second, to a tenth.
fn rate(count: u64, ns: u64) -> String {
    if ns == 0 {
        return "0.0".to_owned();
    }
    let tenths = (u128::from(count) * 10_000_000_000 + u128::from(ns) / 2) / u128::from(ns);
    let tenths = u64::try_from(tenths).unwrap_or(u64::MAX);
    format!("{}.{}", tenths / 10, tenths % 10)
}

/// The line, with its newline, of a span `span` long from `from` to `to`, its displays' shows
/// `displays`, the GPU's counts over it `gpu`, and each thread's name and CPU time over it
/// `threads` (the module doc).
fn line(
    span: u64,
    from: u64,
    to: u64,
    displays: &[Shows],
    gpu: Gpu,
    threads: &[(String, u64)],
) -> String {
    let parts: Vec<InSpan> = displays.iter().map(|d| in_span(d, from, to)).collect();
    let mut out = format!("reims-vgpu: pacing over {} s: ", rate_seconds(span));
    for (i, part) in parts.iter().enumerate() {
        if i > 0 && part.count == 0 {
            continue;
        }
        if i > 0 {
            let _ = write!(out, "; display {i} ");
        }
        let _ = write!(out, "presents {}/s", rate(part.count, part.covered));
        if let (Some(p50), Some(p99)) = (
            percentile(&part.intervals, 50),
            percentile(&part.intervals, 99),
        ) {
            let _ = write!(out, ", interval p50 {} ms p99 {} ms", ms(p50), ms(p99));
        }
    }
    out.push_str("; ");
    let frames = parts.first().map_or(&[][..], |p| p.frames.as_slice());
    gpu_part(&mut out, span, gpu, frames);
    out.push_str("; ");
    cpu_part(&mut out, span, threads);
    out.push('\n');
    out
}

/// `ns` in seconds, to a tenth.
fn rate_seconds(ns: u64) -> String {
    let tenths = ns.saturating_add(50_000_000) / 100_000_000;
    format!("{}.{}", tenths / 10, tenths % 10)
}

/// The GPU's part (the module doc).
fn gpu_part(out: &mut String, span: u64, gpu: Gpu, frames: &[u64]) {
    let all = gpu.timed.saturating_add(gpu.untimed);
    if all == 0 {
        out.push_str("gpu idle");
        return;
    }
    if gpu.timed == 0 {
        let _ = write!(out, "gpu: none of {all} command buffers had GPU times");
        return;
    }
    out.push_str("gpu ");
    if let (Some(p50), Some(p99)) = (percentile(frames, 50), percentile(frames, 99)) {
        let _ = write!(out, "per frame p50 {} ms p99 {} ms, ", ms(p50), ms(p99));
    }
    let _ = write!(out, "busy {}%", percent(gpu.busy, span));
    if gpu.untimed > 0 {
        let _ = write!(
            out,
            ", {} of {all} command buffers without GPU times",
            gpu.untimed
        );
    }
}

/// What a thread's name says it is, for the CPU's part.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Group {
    /// One of QEMU's vCPU threads.
    Vcpu,
    /// One of ours in a role of [`ROLES`], by its index there.
    Role(usize),
    /// One of ours in no role, by its name as the line gives it ([`folded`]).
    Ours(String),
    /// The rest of the process.
    Rest,
}

/// What `name` says its thread is.
fn group(name: &str) -> Group {
    if is_vcpu(name) {
        return Group::Vcpu;
    }
    if let Some(role) = role(name) {
        return Group::Role(role);
    }
    if name.starts_with("reims-vgpu") || name.starts_with("m2v-") {
        return Group::Ours(folded(name));
    }
    Group::Rest
}

/// Whether `name` is QEMU's name for a vCPU thread: `CPU <n>/<accelerator>`.
pub(crate) fn is_vcpu(name: &str) -> bool {
    (name.strip_prefix("CPU "))
        .and_then(|rest| rest.split_once('/'))
        .is_some_and(|(n, _)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// The role of [`ROLES`] `name` is in, by its index: the role one of whose prefixes it starts
/// with, or, for a name Linux cut to its 15 bytes, the one role a name it was cut from could be
/// in.
fn role(name: &str) -> Option<usize> {
    let by_prefix =
        (ROLES.iter()).position(|(_, prefixes)| prefixes.iter().any(|p| name.starts_with(p)));
    if by_prefix.is_some() || name.len() != LINUX_NAME_BYTES {
        return by_prefix;
    }
    let mut could = (ROLES.iter().enumerate())
        .filter(|(_, (_, prefixes))| prefixes.iter().any(|p| p.starts_with(name)))
        .map(|(i, _)| i);
    match (could.next(), could.next()) {
        (Some(role), None) => Some(role),
        _ => None,
    }
}

/// `name` as the line gives one of ours in no role: without `reims-vgpu.`, and without the
/// number a numbered thread's name ends with (`-<n>`, `-0x<hex>`).
fn folded(name: &str) -> String {
    let name = name.strip_prefix("reims-vgpu.").unwrap_or(name);
    let Some((stem, last)) = name.rsplit_once('-') else {
        return name.to_owned();
    };
    let numbered = match last.strip_prefix("0x") {
        Some(hex) => !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit()),
        None => !last.is_empty() && last.bytes().all(|b| b.is_ascii_digit()),
    };
    if numbered && !stem.is_empty() {
        stem
    } else {
        name
    }
    .to_owned()
}

/// A group's CPU time over the span: in all, its threads, and its busiest thread's.
#[derive(Debug, Clone, Copy, Default)]
struct Sum {
    all: u64,
    threads: u64,
    busiest: u64,
}

impl Sum {
    fn add(&mut self, ns: u64) {
        self.all = self.all.saturating_add(ns);
        self.threads = self.threads.saturating_add(1);
        self.busiest = self.busiest.max(ns);
    }
}

/// The CPU's part (the module doc).
fn cpu_part(out: &mut String, span: u64, threads: &[(String, u64)]) {
    let (mut vcpu, mut ours, mut rest) = (Sum::default(), Sum::default(), Sum::default());
    let mut roles = [Sum::default(); ROLES.len()];
    let mut others: Vec<(String, Sum)> = Vec::new();
    for (name, ns) in threads {
        match group(name) {
            Group::Vcpu => vcpu.add(*ns),
            Group::Role(i) => {
                ours.add(*ns);
                if let Some(role) = roles.get_mut(i) {
                    role.add(*ns);
                }
            }
            Group::Ours(name) => {
                ours.add(*ns);
                match others.iter_mut().find(|(n, _)| *n == name) {
                    Some((_, sum)) => sum.add(*ns),
                    None => {
                        let mut sum = Sum::default();
                        sum.add(*ns);
                        others.push((name, sum));
                    }
                }
            }
            Group::Rest => rest.add(*ns),
        }
    }
    let pct = |ns: u64| percent(ns, span);
    let _ = write!(out, "cpu vcpu {}%", pct(vcpu.all));
    match vcpu.threads {
        0 => out.push_str(" (no threads)"),
        n => {
            let _ = write!(out, " ({n} threads, busiest {}%)", pct(vcpu.busiest));
        }
    }
    let _ = write!(out, ", ours {}% (", pct(ours.all));
    for (i, ((role, _), sum)) in ROLES.iter().zip(&roles).enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{role} {}%", pct(sum.all));
        if sum.threads >= 2 {
            let _ = write!(out, " busiest {}%", pct(sum.busiest));
        }
    }
    others.retain(|(_, sum)| pct(sum.all) >= 1);
    others.sort_by(|(a, x), (b, y)| y.all.cmp(&x.all).then_with(|| a.cmp(b)));
    for (name, sum) in &others {
        let _ = write!(out, ", {name} {}%", pct(sum.all));
    }
    let _ = write!(out, "), rest {}%", pct(rest.all));
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;
    const S: u64 = 1_000 * MS;

    /// A ring keeps its last [`RING`] shows, oldest first, however many were pushed, and says
    /// it lost the older ones.
    #[test]
    fn a_ring_keeps_its_last_shows_and_no_more() {
        let mut ring = Ring::EMPTY;
        assert!(ring.kept().is_empty());
        for at in 1..=3u64 {
            ring.push(Show { at, busy: at * 10 });
        }
        assert_eq!(ring.kept().len(), 3);
        assert!(!ring.wrapped());
        let pushed = RING.to_u64() * 2 + 5;
        for at in 4..=pushed {
            ring.push(Show { at, busy: 0 });
        }
        let kept = ring.kept();
        assert_eq!(kept.len(), RING);
        assert!(ring.wrapped());
        assert_eq!(kept.first().map(|s| s.at), Some(pushed - RING.to_u64() + 1));
        assert_eq!(kept.last().map(|s| s.at), Some(pushed));
        assert!(kept.windows(2).all(|w| w[0].at + 1 == w[1].at));
    }

    /// Percentiles by nearest rank: p50 and p99 of one value are that value; of a hundred, the
    /// 50th and the 99th; none of none.
    #[test]
    fn percentiles_are_by_nearest_rank() {
        assert_eq!(percentile(&[], 50), None);
        assert_eq!(percentile(&[7], 50), Some(7));
        assert_eq!(percentile(&[7], 99), Some(7));
        let hundred: Vec<u64> = (1..=100).collect();
        assert_eq!(percentile(&hundred, 50), Some(50));
        assert_eq!(percentile(&hundred, 99), Some(99));
        assert_eq!(percentile(&[1, 2, 3, 4], 50), Some(2));
        assert_eq!(percentile(&[1, 2, 3, 4], 99), Some(4));
        assert_eq!(percentile(&[1, 2, 3], 50), Some(2));
    }

    /// Two overlapping runs count their overlap once, a run inside one counted before adds
    /// nothing, and a run without times is counted untimed.
    #[test]
    fn the_gpu_s_time_merges_overlapping_runs() {
        let before = Gpu::now();
        let base = BUSY_END.load(Relaxed).max(1) + S;
        gpu_ran(base, base + 10 * MS);
        gpu_ran(base + 5 * MS, base + 15 * MS);
        gpu_ran(base + 6 * MS, base + 8 * MS);
        gpu_ran(0, 0);
        let after = Gpu::now();
        // Other tests of the process may count runs of their own between the reads: at least
        // these.
        assert!(after.busy - before.busy >= 15 * MS);
        assert!(after.timed - before.timed >= 3);
        assert!(after.untimed - before.untimed >= 1);
    }

    /// A display at 60 a second over 10 s, its GPU 4 ms a frame and one frame 9 ms; a second
    /// display at 30; the vCPUs, our roles and others, and QEMU's own threads: the line as a
    /// report reads it.
    #[test]
    fn the_line_reads_presents_gpu_and_cpu() {
        let from = 100 * S;
        let to = from + 10 * S;
        let frame = 16_666_667;
        let mut shows = Vec::new();
        let mut busy = 0;
        for i in 0..=600u64 {
            busy += if i == 300 { 9 * MS } else { 4 * MS };
            shows.push(Show {
                at: from - frame / 2 + i * frame,
                busy,
            });
        }
        let second: Vec<Show> = (0..300u64)
            .map(|i| Show {
                at: from + 1 + i * 2 * frame,
                busy: 0,
            })
            .collect();
        let displays = [
            Shows {
                kept: shows,
                wrapped: false,
            },
            Shows {
                kept: second,
                wrapped: false,
            },
            Shows {
                kept: Vec::new(),
                wrapped: false,
            },
        ];
        let gpu = Gpu {
            busy: 2_412 * MS,
            timed: 1_800,
            untimed: 0,
        };
        let threads: Vec<(String, u64)> = [
            ("CPU 0/KVM", 9_800 * MS),
            ("CPU 1/KVM", 1_000 * MS),
            ("CPU 2/KVM", 200 * MS),
            ("CPU 3/KVM", 200 * MS),
            ("reims-vgpu.graphics-lane-0x40000002", 3_000 * MS),
            ("reims-vgpu.graphics-queue-0x40000001", 1_000 * MS),
            ("m2v-complete", 1_200 * MS),
            ("reims-vgpu.window", 800 * MS),
            ("m2v-submit", 1_000 * MS),
            ("reims-vgpu.graphics-compile-0", 500 * MS),
            ("reims-vgpu.graphics-compile-1", 400 * MS),
            ("reims-vgpu.graphics-surfaces-0", 40 * MS),
            ("qemu-system-x86", 1_500 * MS),
            ("IO mon_iothread", 500 * MS),
        ]
        .into_iter()
        .map(|(n, ns)| (n.to_owned(), ns))
        .collect();
        assert_eq!(
            line(10 * S, from, to, &displays, gpu, &threads),
            "reims-vgpu: pacing over 10.0 s: presents 60.0/s, interval p50 16.7 ms p99 16.7 ms; \
             display 1 presents 30.0/s, interval p50 33.3 ms p99 33.3 ms; gpu per frame p50 \
             4.0 ms p99 4.0 ms, busy 24%; cpu vcpu 112% (4 threads, busiest 98%), ours 79% \
             (decoder 40% busiest 30%, completion 12%, window 8%, video 0%, m2v-submit 10%, \
             graphics-compile 9%), rest 20%\n"
        );
    }

    /// A span with no presents and no command buffers, and one whose command buffers had no
    /// GPU times: the GPU's part gives no time; no vCPU thread is said so.
    #[test]
    fn the_line_leaves_out_what_it_has_not() {
        let displays = [Shows {
            kept: Vec::new(),
            wrapped: false,
        }];
        let idle = line(5 * S, 0, 5 * S, &displays, Gpu::default(), &[]);
        assert_eq!(
            idle,
            "reims-vgpu: pacing over 5.0 s: presents 0.0/s; gpu idle; cpu vcpu 0% (no threads), \
             ours 0% (decoder 0%, completion 0%, window 0%, video 0%), rest 0%\n"
        );
        let untimed = Gpu {
            busy: 0,
            timed: 0,
            untimed: 12,
        };
        let line = line(5 * S, 0, 5 * S, &displays, untimed, &[]);
        assert!(
            line.contains("; gpu: none of 12 command buffers had GPU times; "),
            "{line}"
        );
        let some = Gpu {
            busy: S,
            timed: 9,
            untimed: 3,
        };
        let line = super::line(5 * S, 0, 5 * S, &displays, some, &[]);
        assert!(
            line.contains("; gpu busy 20%, 3 of 12 command buffers without GPU times; "),
            "{line}"
        );
    }

    /// Thread names: QEMU's vCPU threads under each accelerator; our roles by their prefixes,
    /// and by a name Linux cut where one role alone could have it; ours in no role by name, its
    /// number left out; and the rest.
    #[test]
    fn threads_group_by_their_names() {
        for vcpu in ["CPU 0/KVM", "CPU 12/HVF", "CPU 3/WHPX", "CPU 1/TCG"] {
            assert_eq!(group(vcpu), Group::Vcpu, "{vcpu}");
        }
        assert_eq!(group("CPU /KVM"), Group::Rest);
        assert_eq!(group("reims-vgpu.graphics-ring0-2"), Group::Role(0));
        assert_eq!(group("m2v-complete"), Group::Role(1));
        assert_eq!(group("m2v-host"), Group::Role(1));
        assert_eq!(group("m2v-standby"), Group::Role(1));
        assert_eq!(group("reims-vgpu.wind"), Group::Role(2));
        assert_eq!(group("reims-vgpu.graphics-video-land"), Group::Role(3));
        assert_eq!(group("reims-vgpu-video.va-calls"), Group::Role(3));
        // Cut from a decoder's or a video thread's name alike: named as it is.
        assert_eq!(group("reims-vgpu.grap"), Group::Ours("grap".to_owned()));
        assert_eq!(
            group("reims-vgpu.graphics-compile-11"),
            Group::Ours("graphics-compile".to_owned())
        );
        assert_eq!(
            group("reims-vgpu.graphics-video-0x1f").clone(),
            Group::Role(3)
        );
        assert_eq!(
            group("reims-vgpu.icb-create-0x2a"),
            Group::Ours("icb-create".to_owned())
        );
        assert_eq!(group("m2v-submit"), Group::Ours("m2v-submit".to_owned()));
        assert_eq!(group("qemu-system-x86"), Group::Rest);
        assert_eq!(group("worker"), Group::Rest);
    }

    /// A ring that lost shows older than the span's start rates the shows it kept over the time
    /// it covers.
    #[test]
    fn a_wrapped_ring_rates_what_it_covers() {
        let shows = Shows {
            kept: (0..100u64)
                .map(|i| Show {
                    at: 5 * S + i * 50 * MS,
                    busy: 0,
                })
                .collect(),
            wrapped: true,
        };
        let part = in_span(&shows, 0, 10 * S);
        assert_eq!(part.count, 100);
        assert_eq!(part.covered, 5 * S);
        assert_eq!(rate(part.count, part.covered), "20.0");
        assert_eq!(part.intervals.len(), 99);
    }
}
