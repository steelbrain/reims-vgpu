//! The answer layer: the counts a boot logs of what the platform did otherwise than Metal's
//! fastest path or answered as when memory runs out, and of the work it did, and the deaths that
//! name a selector where the platform cannot do what Metal does.
//!
//! - **Counts by code**: what the library counts, each under a code of its own, on one of two
//!   lines, which its caller picks where it counts it. A degradation, a fallback, refusal,
//!   failure or unsupported case ([`count_kind`], [`count_kind_by`]), is on `reims-vgpu:
//!   degradation counts: <code> <n>, ...`, the line a boot's degradations are read from
//!   (docs/conventions.md); a measure, how much of something a healthy boot does ([`count_measure`],
//!   [`count_measure_by`], [`count_kinds_as`], [`count_made`], and each [`Counter`], which
//!   counts at each commit, completion or chunk of work with no lock), on `reims-vgpu: counts:
//!   <code> <n>, ...` after it. The two are written together ([`write_counts`]) at a device's
//!   reset, at the process's exit ([`crate::exit_gate`]), when the host asks (`reims-vgpu`'s
//!   `GraphicsDevice::write_counts`, the C API's `rvg_write_counts`), and again as they change,
//!   every ten minutes and at a new kind ([`write_changed_counts`]). A degradation's own line is
//!   logged once per kind, as [`counted_warn!`](crate::counted_warn) logs it with its count, or
//!   as its caller does.
//! - **Out of host memory** (`out_of_host_memory`, on Linux and Windows): a map, a file or
//!   memory the host refused for want of mappings, files, memory or commit charge where Metal's
//!   call needs none is answered as Metal's call answers when memory runs out, counted, and logged
//!   at each power of two. This crate's tests run strict: there it is a death, but in a call that
//!   the tests' `relaxed` runs.
//! - **Deaths that name a selector** ([`metal_reads_near_null`], [`unrepresentable`]): where Metal
//!   ends the process, or the platform has no form for a raw value the guest sends. Every death
//!   here is a platform death (`DeathId::Platform`): it ends the process, or, inside a refusal
//!   scope, refuses the op that met it.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::core::raise::death::{DeathId, DeathKind, fatal_with_detail};
use crate::core::sync::lock_unless_orphaned;

/// Whether a test of this crate dies where the platform answers as when memory runs out
/// (`out_of_host_memory`, on Linux and Windows): it does, but where [`relaxed`] runs it on its
/// thread, so a refusal that no test asked for fails the test that met it.
#[cfg(test)]
pub(crate) fn strict() -> bool {
    !RELAXED.with(Cell::get)
}

#[cfg(test)]
thread_local! {
    /// Whether a test runs its thread's calls as a VM's process does ([`relaxed`]).
    static RELAXED: Cell<bool> = const { Cell::new(false) };
}

/// Runs `call` with the calls and notices on this thread as a VM's process has them, not strict.
#[cfg(test)]
pub(crate) fn relaxed<T>(call: impl FnOnce() -> T) -> T {
    /// Puts back what the thread ran under on drop, an unwinding call's included.
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            RELAXED.with(|r| r.set(self.0));
        }
    }
    let _restore = Restore(RELAXED.with(|r| r.replace(true)));
    call()
}

/// The line of the last death [`dies`] made in this process, which a test reads: the test
/// capture takes a death before its line is written.
#[cfg(test)]
pub(crate) static LAST_LINE: crate::core::sync::Mutex<Option<String>> =
    crate::core::sync::Mutex::new(None);

/// The death at `sel` of [`unrepresentable`], its line `line`.
fn dies(sel: &'static str, line: &str) -> ! {
    #[cfg(test)]
    {
        *LAST_LINE.lock() = Some(line.to_owned());
    }
    fatal_with_detail(
        DeathId::Platform {
            kind: DeathKind::Abort,
            call: sel,
        },
        line,
    )
}

/// The death of a send at which Metal reads `what` at a NULL or near-NULL address, below the
/// host's `ZERO_REGION_END`, where the read ends the process with a segmentation fault.
pub fn metal_reads_near_null(sel: &'static str, what: &str) -> ! {
    fatal_with_detail(
        DeathId::Platform {
            kind: DeathKind::NullDeref,
            call: sel,
        },
        &format!("Metal reads {what} in the zero region (a segmentation fault)"),
    )
}

/// The death of a send whose raw value the platform's types cannot hold: `what` names it (a pixel
/// format no `MTLPixelFormat` is, an option bit the runtime does not define). Metal itself aborts
/// for some of these (a pixel format it refuses); for the others the runtime has no form.
pub fn unrepresentable(sel: &'static str, what: &str) -> ! {
    dies(sel, &format!("the Vulkan platform cannot hold {what}"))
}

/// How many times this process answered a call as when memory runs out (`out_of_host_memory`,
/// on Linux and Windows).
static OUT_OF_HOST_MEMORY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A map, a file or memory that this platform's host refused at `call` for want of mappings
/// (Linux's `vm.max_map_count`), of open files, of memory or of commit charge (Windows's), where
/// Metal's call needs none: the caller answers as Metal's call does when memory runs out
/// (`KERN_NO_SPACE`, no memory, a nil object), and the answer is counted
/// ([`out_of_host_memory_count`], [`counts`]) and logged at the first, and at each power of two, at
/// debug after the first (`core::logging`'s once per kind). In a strict test it is a death naming
/// `detail`, which is asked only for a line.
#[cfg(any(target_os = "linux", windows))]
pub(crate) fn out_of_host_memory(call: &'static str, detail: impl FnOnce() -> String) {
    #[cfg(test)]
    if strict() {
        fatal_with_detail(
            DeathId::Platform {
                kind: DeathKind::Abort,
                call,
            },
            &detail(),
        );
    }
    let count = OUT_OF_HOST_MEMORY.fetch_add(1, Ordering::Relaxed) + 1;
    if count.is_power_of_two() {
        log::warn!(
            target: "reims_vgpu_vulkan::os",
            "{count} calls answered as when memory runs out, the latest at {call}: {}",
            detail()
        );
    }
}

/// How many times this process answered a call as when memory runs out (`out_of_host_memory`,
/// on Linux and Windows; none on macOS).
pub fn out_of_host_memory_count() -> u64 {
    OUT_OF_HOST_MEMORY.load(std::sync::atomic::Ordering::Relaxed)
}

/// The kinds counted by code ([`count_kind`], [`count_measure`]), each with how many times and
/// which of the two it is, as its first count said. What a code counts is said where it is
/// declared, which a search of the sources for it finds; the counts lines' rules are
/// docs/conventions.md ("Each degradation is logged once per boot, then counted").
static COUNTED: crate::core::sync::Mutex<Counted> = crate::core::sync::Mutex::new(Counted {
    kinds: Vec::new(),
    places: BTreeMap::new(),
});

/// The table of [`COUNTED`].
struct Counted {
    /// Each kind, in the order each was first counted.
    kinds: Vec<(&'static str, Count, Sort)>,
    /// Each code's place in [`Self::kinds`], its first: a boot counts some 240 kinds and up to 342
    /// (measured), and a page that makes surfaces counts about 14 for each it makes.
    places: BTreeMap<&'static str, usize>,
}

impl Counted {
    /// The count listed under `code`, its first where it has two.
    fn of(&mut self, code: &str) -> Option<&mut Count> {
        let at = *self.places.get(code)?;
        Some(&mut self.kinds[at].1)
    }

    /// Lists `count` last, under `code`, of `sort`.
    fn list(&mut self, code: &'static str, count: Count, sort: Sort) {
        self.places.entry(code).or_insert(self.kinds.len());
        self.kinds.push((code, count, sort));
    }
}

/// What a code counts, which picks its counts line ([`counts_lines`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sort {
    /// A degradation ([`count_kind`]).
    Degradation,
    /// A measure of what was done ([`count_measure`]).
    Measure,
}

/// A code's count in [`COUNTED`]: the table's own, counted under its lock, or a [`Counter`]'s,
/// counted with no lock.
enum Count {
    /// Counted under the table's lock.
    Own(u64),
    /// The code's [`Counter`]'s.
    Of(&'static AtomicU64),
}

impl Count {
    /// The count.
    fn get(&self) -> u64 {
        match self {
            Count::Own(n) => *n,
            Count::Of(n) => n.load(Ordering::Relaxed),
        }
    }

    /// `n` more, at most `u64::MAX`.
    fn add(&mut self, n: u64) {
        match self {
            Count::Own(k) => *k = k.saturating_add(n),
            Count::Of(k) => add_to(k, n),
        }
    }

    /// The count set to `n`.
    fn set(&mut self, n: u64) {
        match self {
            Count::Own(k) => *k = n,
            Count::Of(k) => k.store(n, Ordering::Relaxed),
        }
    }
}

/// Adds `n` to `count`, at most to `u64::MAX`, as the table's own counts add.
fn add_to(count: &AtomicU64, n: u64) {
    let add = |k: u64| k.saturating_add(n);
    count.update(Ordering::Relaxed, Ordering::Relaxed, add);
}

/// A measure's code counted with no lock, for a count a commit, a completion or a chunk of work
/// makes: the count is an atomic of its own, which its first count lists in the counts' table under the
/// table's lock, at the code's place there (the count made under the code before, by
/// [`count_measure_by`], carried into it); each later count is one atomic add.
/// [`count_measure_by`] and [`count_kinds_as`] of the code reach the same count through the table,
/// and the counts line reads it there under the table's lock, so the line is the one
/// [`count_measure_by`] alone would give. One a code, declared beside it: `static X: Counter = Counter::new(CODE)`.
pub struct Counter {
    /// The code.
    code: &'static str,
    /// Its count since the process began.
    total: AtomicU64,
    /// Whether the table lists [`Self::total`] under the code.
    listed: AtomicBool,
}

impl Counter {
    /// The counter of `code`, none counted.
    pub const fn new(code: &'static str) -> Counter {
        Counter {
            code,
            total: AtomicU64::new(0),
            listed: AtomicBool::new(false),
        }
    }

    /// The counters of `codes`, in their order.
    pub const fn each<const N: usize>(codes: [&'static str; N]) -> [Counter; N] {
        let mut each = [const { Counter::new("") }; N];
        let mut at = 0;
        while at < N {
            each[at] = Counter::new(codes[at]);
            at += 1;
        }
        each
    }

    /// Counts one more ([`count_measure`]).
    pub fn count(&'static self) {
        self.count_by(1);
    }

    /// Counts `n` more ([`count_measure_by`]). None is nothing.
    pub fn count_by(&'static self, n: u64) {
        if n == 0 {
            return;
        }
        self.with(|total| add_to(total, n));
    }

    /// Does `count` to the count: with no lock once the table lists it, and under the table's lock
    /// the first time, as it is listed.
    fn with<T>(&'static self, count: impl FnOnce(&AtomicU64) -> T) -> T {
        if self.listed.load(Ordering::Acquire) {
            count(&self.total)
        } else {
            self.list(count)
        }
    }

    /// The first count: the count listed in the table under the code, where it takes the place, and
    /// the count, of the code's entry counted by [`count_measure_by`]; then `count` done to it,
    /// under the table's lock.
    #[cold]
    fn list<T>(&'static self, count: impl FnOnce(&AtomicU64) -> T) -> T {
        let mut counted = COUNTED.lock();
        if !self.listed.load(Ordering::Relaxed) {
            match counted.of(self.code) {
                Some(own @ Count::Own(_)) => {
                    add_to(&self.total, own.get());
                    *own = Count::Of(&self.total);
                }
                // A second counter of the code is listed apart; the line sums the two.
                Some(Count::Of(_)) | None => {
                    counted.list(self.code, Count::Of(&self.total), Sort::Measure);
                }
            }
            self.listed.store(true, Ordering::Release);
        }
        count(&self.total)
    }
}

/// A measure's code whose count is the most of something at once or the longest of something, on the
/// counts line as a [`Counter`]'s, and as lock-free.
pub struct Most(Counter);

impl Most {
    /// The most of `code`, 0.
    pub const fn new(code: &'static str) -> Most {
        Most(Counter::new(code))
    }

    /// The count raised to `n`, where it is more; whether it was. 0 is never more.
    pub fn told(&'static self, n: u64) -> bool {
        n != 0 && self.0.with(|most| most.fetch_max(n, Ordering::Relaxed)) < n
    }
}

/// The three measures of something that takes time, each time it is done: how many times, the
/// nanoseconds in all, and the longest one's.
pub struct Timed {
    times: Counter,
    all: Counter,
    longest: Most,
}

impl Timed {
    /// The measures under the codes `times`, `all` and `longest`, none done.
    pub const fn new(times: &'static str, all: &'static str, longest: &'static str) -> Timed {
        Timed {
            times: Counter::new(times),
            all: Counter::new(all),
            longest: Most::new(longest),
        }
    }

    /// One more, which took `ns` nanoseconds: whether it is the longest so far.
    pub fn took(&'static self, ns: u64) -> bool {
        self.times.count();
        self.all.count_by(ns);
        self.longest.told(ns)
    }
}

/// Whether this is the first time the process reaches the place it is written at: for a line that is
/// logged once, the rest counted (docs/conventions.md).
#[macro_export]
macro_rules! first_time {
    () => {{
        static REACHED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        !REACHED.swap(true, std::sync::atomic::Ordering::Relaxed)
    }};
}

/// Counts one more of the degradation of a code ([`crate::answer::count_kind`]), and logs the line
/// that follows, at the level named, the first time the process reaches the place:
/// `counted!(warn, CODE, target: TARGET, "…")`.
#[macro_export]
macro_rules! counted {
    ($level:ident, $code:expr, $($line:tt)+) => {{
        $crate::answer::count_kind($code);
        if $crate::first_time!() {
            log::$level!($($line)+);
        }
    }};
}

/// Counts one more of the degradation of code `code`: a fallback, refusal, failure or unsupported
/// case, on the degradations' line ([`write_counts`]). Its own line is the caller's to log, once
/// per kind (docs/conventions.md).
pub fn count_kind(code: &'static str) {
    count_kind_by(code, 1);
}

/// Counts one more of the degradation of code `$code` ([`count_kind`]) and logs its line at WARN,
/// which ends with the code and is written once a boot for each kind, the rest at debug
/// (`crate::core::logging`; docs/conventions.md): `counted_warn!(CODE, "text")`. The kind is the
/// class of the reason after `kind:`, which the line's text says too, or the code where the call
/// has one kind; the target after `target:` stands before it, the caller's module where none does.
#[macro_export]
macro_rules! counted_warn {
    ($code:expr, target: $target:expr, kind: $kind:expr, $($text:tt)+) => {{
        let code: &'static str = $code;
        $crate::answer::count_kind(code);
        ::log::warn!(
            target: $target, kind:% = $kind;
            "{} ({code}; the rest are counted)", ::core::format_args!($($text)+)
        );
    }};
    ($code:expr, target: $target:expr, $($text:tt)+) => {{
        let code: &'static str = $code;
        $crate::counted_warn!(code, target: $target, kind: code, $($text)+);
    }};
    ($code:expr, kind: $kind:expr, $($text:tt)+) => {
        $crate::counted_warn!($code, target: ::core::module_path!(), kind: $kind, $($text)+)
    };
    ($code:expr, $($text:tt)+) => {
        $crate::counted_warn!($code, target: ::core::module_path!(), $($text)+)
    };
}

/// Counts `n` more of the degradation of code `code` ([`count_kind`]). None is nothing.
pub fn count_kind_by(code: &'static str, n: u64) {
    count_in(code, n, Sort::Degradation);
}

/// Counts one more of the measure of code `code`: something done as it should be, whose number
/// says how much of it a boot did, on the measures' line ([`write_counts`]).
pub fn count_measure(code: &'static str) {
    count_measure_by(code, 1);
}

/// Counts `n` more of the measure of code `code` ([`count_measure`]): an amount, such as bytes or
/// nanoseconds, a degradation's among them, or how many times. None is nothing.
pub fn count_measure_by(code: &'static str, n: u64) {
    count_in(code, n, Sort::Measure);
}

/// Counts `n` more under `code`, of `sort` where it is the code's first.
fn count_in(code: &'static str, n: u64, sort: Sort) {
    if n == 0 {
        return;
    }
    let mut counted = COUNTED.lock();
    match counted.of(code) {
        Some(k) => k.add(n),
        None => counted.list(code, Count::Own(n), sort),
    }
}

/// Sets each measure's code of `values` to its value, all under one hold of the counts, so a
/// counts line carries all of them or none: a measure whose count is a value of one event, which
/// may fall, such as the bytes of the longest of something whose length another of them carries,
/// where [`count_measure_by`] only adds. A value of 0 leaves the code off the line.
pub fn count_kinds_as(values: &[(&'static str, u64)]) {
    let mut counted = COUNTED.lock();
    for &(code, n) in values {
        match counted.of(code) {
            Some(k) => k.set(n),
            None => counted.list(code, Count::Own(n), Sort::Measure),
        }
    }
}

/// The codes of a kind of thing made, counted by [`count_made`]: how many were made, and the most
/// live at once, which [`count_gone`] lowers the live count of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MadeCodes {
    /// The code counted once per thing made.
    pub made: &'static str,
    /// The code whose count is the most of them live at once.
    pub live_most: &'static str,
    /// Whether a guest holds GPU addresses in what is made: the platform then makes its import of
    /// the host's memory for it one a later process can take again at its address, where the
    /// device has such.
    pub addressed: bool,
}

/// How many of each kind of thing ([`MadeCodes`]) are live, and the most at once, by its `made`
/// code.
static LIVE: crate::core::sync::Mutex<Vec<(&'static str, u64, u64)>> =
    crate::core::sync::Mutex::new(Vec::new());

/// Counts one more made of the kind of `codes` (its `made` code), and one more live, a new most
/// counted as its `live_most` code's rise to it ([`count_measure_by`]), so the counts line
/// carries the most at once; [`count_gone`] counts it gone.
pub fn count_made(codes: MadeCodes) {
    count_measure(codes.made);
    let rise = {
        let mut live = LIVE.lock();
        let at = match live.iter().position(|&(code, _, _)| code == codes.made) {
            Some(at) => at,
            None => {
                live.push((codes.made, 0, 0));
                live.len() - 1
            }
        };
        let (_, now, most) = &mut live[at];
        *now += 1;
        let rise = now.saturating_sub(*most);
        *most = (*most).max(*now);
        rise
    };
    count_measure_by(codes.live_most, rise);
}

/// Counts one made of the kind of `codes` ([`count_made`]) gone: one fewer live.
pub fn count_gone(codes: MadeCodes) {
    let mut live = LIVE.lock();
    if let Some((_, now, _)) = live.iter_mut().find(|(code, _, _)| *code == codes.made) {
        *now = now.saturating_sub(1);
    }
}

/// How many of the kind of `codes` are live now ([`count_made`], [`count_gone`]).
pub fn live_now(codes: MadeCodes) -> u64 {
    let live = LIVE.lock();
    (live.iter())
        .find(|(code, _, _)| *code == codes.made)
        .map_or(0, |&(_, now, _)| now)
}

thread_local! {
    /// The kind of the make running on the thread ([`making_as`]).
    static MAKING: Cell<Option<MadeCodes>> = const { Cell::new(None) };
}

/// Runs `make` as a make of the kind of `codes` on this thread: what the platform imports of the
/// host's memory for it there is counted under those codes ([`making`]), so the counts say which
/// of the caller's makes imported memory. Where a make of another kind runs already on the thread,
/// that one names it: the outermost caller knows best what it makes.
pub fn making_as<T>(codes: MadeCodes, make: impl FnOnce() -> T) -> T {
    /// Puts back the kind that ran before, however `make` returns.
    struct Restore(Option<MadeCodes>);
    impl Drop for Restore {
        fn drop(&mut self) {
            MAKING.with(|m| m.set(self.0));
        }
    }
    let was = MAKING.with(Cell::get);
    let _restore = Restore(was);
    if was.is_none() {
        MAKING.with(|m| m.set(Some(codes)));
    }
    make()
}

/// The kind of the make running on this thread ([`making_as`]), where one runs.
pub fn making() -> Option<MadeCodes> {
    MAKING.with(Cell::get)
}

thread_local! {
    /// The code a refusal of the platform's on the thread is counted under too, while a make
    /// runs that names one ([`refusing_as`]).
    static REFUSING: Cell<Option<&'static str>> = const { Cell::new(None) };
}

/// Runs `make` with each refusal of the platform's on this thread counted under `code` too
/// ([`refusing`]), so the counts say which of the caller's makes the platform refused. Where a
/// make that names another code runs already on the thread, that one names it, as in
/// [`making_as`].
pub fn refusing_as<T>(code: &'static str, make: impl FnOnce() -> T) -> T {
    /// Puts back the code of the make that ran before, however `make` returns.
    struct Restore(Option<&'static str>);
    impl Drop for Restore {
        fn drop(&mut self) {
            REFUSING.with(|r| r.set(self.0));
        }
    }
    let was = REFUSING.with(Cell::get);
    let _restore = Restore(was);
    if was.is_none() {
        REFUSING.with(|r| r.set(Some(code)));
    }
    make()
}

/// The code a refusal of the platform's on this thread is counted under too ([`refusing_as`]),
/// where a make that names one runs.
pub fn refusing() -> Option<&'static str> {
    REFUSING.with(Cell::get)
}

/// The kinds counted by code ([`count_kind`], [`count_measure`]), each with how many times, in
/// the order each was first counted: the recorder's stats file writes them.
pub fn counted_kinds() -> Vec<(&'static str, u64)> {
    (COUNTED.lock().kinds.iter())
        .map(|(c, n, _)| (*c, n.get()))
        .collect()
}

/// Each kind this process counted, a degradation or a measure, with how many times, by its code.
/// Sorted by code, a code met twice summed.
pub fn counts() -> Vec<(String, u64)> {
    let [mut degradations, measures] = counts_by_sort();
    degradations.extend(measures);
    summed(degradations)
}

/// How many times this process counted `code` ([`counts`]), 0 before the first. Another test in
/// the process may have counted it: a test reads it before and after what it checks.
#[cfg(any(test, feature = "testkit"))]
pub fn counted(code: &str) -> u64 {
    (counts().into_iter())
        .find(|(c, _)| c == code)
        .map_or(0, |(_, n)| n)
}

/// [`counts`] with the degradations alone: for a test that nothing was refused, as a measure may
/// count how long a busy host took.
#[cfg(any(test, feature = "testkit"))]
pub fn degradations() -> Vec<(String, u64)> {
    let [degradations, _] = counts_by_sort();
    degradations
}

/// How many times this process counted `code` as a degradation, 0 where it counted it as a measure.
#[cfg(test)]
pub(crate) fn degraded(code: &str) -> u64 {
    (degradations().into_iter())
        .find(|(c, _)| c == code)
        .map_or(0, |(_, n)| n)
}

/// The degradations this process counted, the calls answered as when memory runs out
/// (`out-of-host-memory`, [`out_of_host_memory_count`]) among them, then its measures, each as
/// [`counts`] gives them, read under one hold of the counts.
///
/// None where a thread the system ended held the counts ([`lock_unless_orphaned`]).
fn counts_by_sort() -> [Vec<(String, u64)>; 2] {
    let Some(counted) = lock_unless_orphaned(&COUNTED) else {
        return Default::default();
    };
    let of = |sort: Sort| {
        (counted.kinds.iter())
            .filter(move |(.., s)| *s == sort)
            .map(|(c, n, _)| ((*c).to_owned(), n.get()))
    };
    let memory = std::iter::once(("out-of-host-memory".to_owned(), out_of_host_memory_count()));
    [
        summed(memory.chain(of(Sort::Degradation)).collect()),
        summed(of(Sort::Measure).collect()),
    ]
}

/// `all` sorted by code, a code met twice summed, one of none left out.
fn summed(mut all: Vec<(String, u64)>) -> Vec<(String, u64)> {
    all.retain(|&(_, n)| n > 0);
    all.sort();
    all.dedup_by(|later, kept| {
        let same = later.0 == kept.0;
        if same {
            kept.1 += later.1;
        }
        same
    });
    all
}

/// The two lines of the counts, each with its newline: `reims-vgpu: degradation counts: <code>
/// <n>, <code> <n>, …` of `degradations`, then `reims-vgpu: counts: <code> <n>, …` of `measures`,
/// each `none` where it has none; `None` where neither has any.
fn counts_lines([degradations, measures]: &[Vec<(String, u64)>; 2]) -> Option<String> {
    if degradations.is_empty() && measures.is_empty() {
        return None;
    }
    let list = |counts: &[(String, u64)]| match counts {
        [] => "none".to_owned(),
        _ => (counts.iter())
            .map(|(c, n)| format!("{c} {n}"))
            .collect::<Vec<_>>()
            .join(", "),
    };
    Some(format!(
        "reims-vgpu: degradation counts: {}\nreims-vgpu: counts: {}\n",
        list(degradations),
        list(measures)
    ))
}

/// The lines [`write_counts`] last wrote.
static COUNTS_WRITTEN: crate::core::sync::Mutex<String> =
    crate::core::sync::Mutex::new(String::new());

/// Writes, on stderr, the lines of the process's [`counts`] since it began, where any and where
/// they changed since this last wrote them ([`counts_lines`]): `reims-vgpu: degradation counts:
/// <code> <n>, …`, the line a boot's degradations are read from, and its measures'; and the
/// log's count of the lines it wrote at debug after their kind's first
/// ([`crate::core::logging::write_repeats`]). A device's reset, the process's exit and a host's ask
/// write them, on any thread (`reims-vgpu`'s reset and `GraphicsDevice::write_counts`,
/// [`crate::exit_gate`]). The rt platform's over-copy amounts, its command buffers held for room,
/// its cache writes, its translations, its compute dispatches and its gauges at their highest are
/// folded into the counts first (`rt_platform::device::fold_metrics`). Where the system ended the
/// process's other threads (`crate::os::threads_ended`), one of which may have held a lock of rt's
/// for good, the counts are as the last fold left them, with no line of rt's diagnostics.
pub fn write_counts() {
    crate::core::logging::write_repeats();
    if !crate::os::threads_ended() {
        crate::rt_platform::device::fold_metrics();
        crate::rt_platform::diag::write();
    }
    write_counts_lines(|_, written, lines| written != lines);
}

/// How often the library looks whether to write its counts lines again
/// ([`write_changed_counts`], on `reims-vgpu`'s thread of them): a process killed or crashed
/// writes nothing at its end, so its log holds every kind counted up to this long before it.
pub const COUNTS_REWRITE: std::time::Duration = std::time::Duration::from_secs(60);

/// The looks ([`COUNTS_REWRITE`]) after their last write at which counts lines whose counts alone
/// grew are written: ten minutes. The two are several KB and some count changes in every minute
/// of a VM in use: written at each look, they alone grew the log of a VM left running by 6 to
/// 14 MB a day.
const COUNTS_REWRITE_LOOKS: u32 = 10;

/// A look at the counts lines, `looks` counting them since they were last written: whether to
/// write them now, where they `changed` since then, at once where they hold a `new` kind and else
/// at the [`COUNTS_REWRITE_LOOKS`]th look.
fn counts_due(looks: &mut u32, changed: bool, new: bool) -> bool {
    *looks = looks.saturating_add(1);
    let due = changed && (new || *looks >= COUNTS_REWRITE_LOOKS);
    if due {
        *looks = 0;
    }
    due
}

/// Writes the counts lines ([`counts_lines`]), rt's metrics folded in first, where they are due
/// ([`counts_due`]), `looks` the looks since their last write, which the caller keeps, and nothing
/// else: the repeats' line and rt's diagnostic lines, which a reset, the exit and an ask write with
/// them ([`write_counts`]), each say what came since the last of them, and stay theirs.
/// `reims-vgpu`'s thread of the counts asks it every [`COUNTS_REWRITE`].
pub fn write_changed_counts(looks: &mut u32) {
    crate::rt_platform::device::fold_metrics();
    write_counts_lines(|counts, written, lines| {
        let new = |(code, _): &(String, u64)| !written.contains(&format!(" {code} "));
        counts_due(looks, written != lines, counts.iter().flatten().any(new))
    });
}

/// Writes the counts lines where `due` says to, given the counts, the lines last written and the
/// counts' own, after their time, in one write, so they never interleave with another thread's
/// (`crate::core::logging::write_stderr`).
fn write_counts_lines(due: impl FnOnce(&[Vec<(String, u64)>; 2], &str, &str) -> bool) {
    let counts = counts_by_sort();
    let Some(lines) = counts_lines(&counts) else {
        return;
    };
    // Where an ended thread held it, they are written, though it may have written the same.
    let mut written = lock_unless_orphaned(&COUNTS_WRITTEN);
    if (written.as_ref()).is_some_and(|written| !due(&counts, written, &lines)) {
        return;
    }
    crate::core::logging::write_stderr(&lines);
    if let Some(written) = &mut written {
        **written = lines;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::testkit::capture::catch_death;

    /// A kind counted outside this crate by its code ([`count_kind`]) is in the counts with how
    /// many times it was counted, as the reims-graphics device's control completion ring's kinds
    /// reach the counts' line
    #[test]
    fn a_kind_counted_by_code_is_in_the_counts() {
        let code = "test-counted-by-code";
        let counted = || (counts().into_iter()).find(|(c, _)| c == code);
        assert_eq!(counted(), None);
        count_kind(code);
        count_kind(code);
        assert_eq!(counted(), Some((code.to_owned(), 2)));
    }

    /// Codes of one text are one kind, wherever each caller's text lies, and each kind keeps its
    /// place and its count among others counted before and after it
    #[test]
    fn codes_of_one_text_are_one_kind() {
        let code = |n: u64| -> &'static str { format!("test-one-text-{n}").leak() };
        for n in [3, 1, 2, 1, 3, 3] {
            count_measure_by(code(n), n);
        }
        let kinds: Vec<_> = (counted_kinds().into_iter())
            .filter(|(c, _)| c.starts_with("test-one-text-"))
            .collect();
        assert_eq!(kinds, [(code(3), 9), (code(1), 2), (code(2), 2)]);
    }

    /// Something timed ([`Timed`]) is in the counts with how many times it was done, their
    /// nanoseconds in all and the longest one's, which a shorter one leaves; a most ([`Most`]) of
    /// none stays off the line
    #[test]
    fn a_timed_code_carries_how_many_their_sum_and_the_longest() {
        static TOOK: Timed = Timed::new("test-timed", "test-timed-ns", "test-timed-max-ns");
        static HELD: Most = Most::new("test-most");
        let count_of =
            |code: &str| (counts().into_iter()).find_map(|(c, n)| (c == code).then_some(n));
        let rose = [3, 7, 5, 7, 0].map(|ns| TOOK.took(ns));
        assert_eq!(rose, [true, true, false, false, false]);
        assert!(!HELD.told(0), "none is no most");
        assert_eq!(count_of("test-timed"), Some(5));
        assert_eq!(count_of("test-timed-ns"), Some(22));
        assert_eq!(count_of("test-timed-max-ns"), Some(7));
        assert_eq!(count_of("test-most"), None);
    }

    /// A kind set by code ([`count_kinds_as`]) is in the counts with the value it was
    /// set to last, which may be less than before, and a value of 0 leaves it off the line
    #[test]
    fn a_kind_set_by_code_carries_its_last_value() {
        let (a, b) = ("test-set-by-code-a", "test-set-by-code-b");
        let counted = |code: &str| (counts().into_iter()).find(|(c, _)| c == code);
        count_kinds_as(&[(a, 7), (b, 3)]);
        assert_eq!(
            (counted(a), counted(b)),
            (Some((a.to_owned(), 7)), Some((b.to_owned(), 3)))
        );
        count_kinds_as(&[(a, 2), (b, 0)]);
        assert_eq!((counted(a), counted(b)), (Some((a.to_owned(), 2)), None));
    }

    /// A counts line that holds a new kind is written at the next look; one whose counts alone grew
    /// at the tenth look after the last write, or at the first after it that finds it changed; one
    /// that has not changed never.
    #[test]
    fn a_counts_line_with_no_new_kind_is_written_every_tenth_look() {
        let mut looks = 0;
        assert!(counts_due(&mut looks, true, true));
        assert!(counts_due(&mut looks, true, true), "a new kind waited");
        for write in 0..2 {
            for look in 1..=10 {
                let due = counts_due(&mut looks, true, false);
                assert_eq!(due, look == 10, "write {write}, look {look}");
            }
        }
        for _ in 0..20 {
            assert!(!counts_due(&mut looks, false, false), "nothing changed");
        }
        assert!(counts_due(&mut looks, true, false));
    }

    /// The counts line written again where the counts changed carries the change: a kind
    /// counted since the last line is in the next one, with its count ([`write_changed_counts`]).
    #[test]
    fn a_change_of_the_counts_is_written_again() {
        let code = "test-written-again";
        let written = |n: u64| COUNTS_WRITTEN.lock().contains(&format!("{code} {n}"));
        let mut looks = 0;
        count_kind(code);
        write_changed_counts(&mut looks);
        let once = written(1);
        count_kind(code);
        for _ in 0..COUNTS_REWRITE_LOOKS {
            write_changed_counts(&mut looks);
        }
        assert_eq!((once, written(2)), (true, true));
    }

    /// A kind counted by code is among the kinds counted ([`counted_kinds`]) with how many times
    /// it was counted, as in the counts
    #[test]
    fn a_kind_counted_by_code_is_among_the_counted_kinds() {
        let code = "test-counted-kinds";
        count_kind_by(code, 4);
        count_kind(code);
        assert!(counted_kinds().contains(&(code, 5)));
    }

    /// A kind counted by an amount ([`count_kind_by`]) is in the counts with the sum
    /// of its amounts, a kind counted once a time added to it alike, and an amount of none counts
    /// nothing, so a kind met with none is not in them
    #[test]
    fn a_kind_counted_by_an_amount_sums_its_amounts() {
        let (code, none) = ("test-counted-by-amount", "test-counted-by-none");
        let counted = |code: &str| (counts().into_iter()).find(|(c, _)| c == code);
        count_kind_by(code, 6);
        count_kind_by(code, 3);
        count_kind(code);
        assert_eq!(counted(code), Some((code.to_owned(), 10)));
        count_kind_by(none, 0);
        assert_eq!(counted(none), None);
    }

    /// A degradation is on the degradations' line and a measure on the measures' alone, each as
    /// its first count said, a line with none of its own reading `none`, and neither line is
    /// written where nothing was counted
    #[test]
    fn a_degradation_and_a_measure_are_on_lines_of_their_own() {
        static COUNTER: Counter = Counter::new("test-sort-counter");
        count_kind("test-sort-degradation");
        count_kind_by("test-sort-degradation", 2);
        count_measure("test-sort-measure");
        count_measure_by("test-sort-measure", 6);
        count_kinds_as(&[("test-sort-set", 5)]);
        COUNTER.count();
        let own = counts_by_sort().map(|counts| {
            (counts.into_iter())
                .filter(|(c, _)| c.starts_with("test-sort-"))
                .collect::<Vec<_>>()
        });
        assert_eq!(
            counts_lines(&own).as_deref(),
            Some(
                "reims-vgpu: degradation counts: test-sort-degradation 3\n\
                 reims-vgpu: counts: test-sort-counter 1, test-sort-measure 7, test-sort-set 5\n"
            )
        );
        let [degradations, _] = own;
        let lines = counts_lines(&[degradations, Vec::new()]);
        assert!(lines.is_some_and(|l| l.ends_with("reims-vgpu: counts: none\n")));
        assert_eq!(counts_lines(&[Vec::new(), Vec::new()]), None);
    }

    /// A code counted by its [`Counter`] from many threads at once, and by [`count_kind_by`] of
    /// its code beside it, sums every count exactly, the count made by code before the counter's
    /// first carried into it, in the one entry the code had
    #[test]
    fn a_counter_sums_every_thread_s_counts_with_those_by_code() {
        static COUNTER: Counter = Counter::new("test-counter-threads");
        let code = COUNTER.code;
        count_kind_by(code, 5);
        let place = || (counted_kinds().iter()).position(|&(c, _)| c == code);
        let before = place();
        std::thread::scope(|s| {
            for thread in 0..8 {
                s.spawn(move || {
                    for _ in 0..10_000 {
                        match thread % 2 {
                            0 => COUNTER.count_by(3),
                            _ => count_kind_by(code, 3),
                        }
                    }
                    COUNTER.count();
                });
            }
        });
        assert_eq!(counted(code), 5 + 8 * 10_000 * 3 + 8);
        let entries = (counted_kinds().iter())
            .filter(|&&(c, _)| c == code)
            .count();
        assert_eq!((entries, place()), (1, before));
    }

    /// A counter's first count carries the count made by code before it, and adds as the table's
    /// own counts add, to `u64::MAX` at most
    #[test]
    fn a_counter_carries_the_count_by_code_before_its_first() {
        static COUNTER: Counter = Counter::new("test-counter-carried");
        count_kind_by(COUNTER.code, u64::MAX - 2);
        assert!(!COUNTER.listed.load(Ordering::Relaxed));
        COUNTER.count();
        assert_eq!(counted(COUNTER.code), u64::MAX - 1);
        COUNTER.count_by(5);
        count_kind(COUNTER.code);
        assert_eq!(counted(COUNTER.code), u64::MAX);
    }

    /// [`count_kinds_as`] sets a counter's code with the others of its set under one hold, so
    /// every counts line read meanwhile carries all of the set's values or none, while another
    /// counter counts beside it with no lock
    #[test]
    fn a_set_with_a_counter_s_code_is_on_the_line_whole() {
        static SET: Counter = Counter::new("test-counter-set-b");
        static BESIDE: Counter = Counter::new("test-counter-set-beside");
        let a = "test-counter-set-a";
        SET.count();
        count_kinds_as(&[(a, 1), (SET.code, 1)]);
        let done = AtomicBool::new(false);
        let read = |all: &[(String, u64)], code: &str| {
            (all.iter()).find(|(c, _)| c == code).map(|&(_, n)| n)
        };
        let reads = std::thread::scope(|s| {
            s.spawn(|| {
                for value in 2..=20_000 {
                    count_kinds_as(&[(a, value), (SET.code, value)]);
                }
                done.store(true, Ordering::Release);
            });
            s.spawn(|| {
                BESIDE.count();
                while !done.load(Ordering::Acquire) {
                    BESIDE.count();
                }
            });
            let mut reads = 0_u64;
            loop {
                let all = counts();
                assert_eq!(read(&all, a), read(&all, SET.code));
                reads += 1;
                if done.load(Ordering::Acquire) {
                    break reads;
                }
            }
        });
        assert!(reads > 0 && counted(BESIDE.code) > 0);
        assert_eq!((counted(a), counted(SET.code)), (20_000, 20_000));
    }

    /// The counts counted by [`Counter`]s give the counts line, and the kinds counted in their
    /// order, the string-only path gives for the same counts in the same order
    #[test]
    fn counters_give_the_line_of_the_counts_by_code() {
        static B: Counter = Counter::new("test-line-counter-b");
        static EACH: [Counter; 2] = Counter::each(["test-line-counter-a", "test-line-counter-d"]);
        let by_code = ["test-line-code-b", "test-line-code-a", "test-line-code-d"];
        count_kind_by("test-line-code-c", 7);
        count_kind_by("test-line-counter-c", 7);
        count_kind_by(by_code[0], 2);
        B.count_by(2);
        count_kind(by_code[1]);
        EACH[0].count();
        count_kind_by(by_code[0], 9);
        count_kind_by(B.code, 9);
        count_kind_by(by_code[2], 4);
        EACH[1].count_by(4);
        count_kind(by_code[1]);
        EACH[0].count();
        count_kinds_as(&[(by_code[2], 3), ("test-line-code-c", 1)]);
        count_kinds_as(&[(EACH[1].code, 3), ("test-line-counter-c", 1)]);
        let of = |path: &str| {
            let prefix = format!("test-line-{path}-");
            let line = (counts().into_iter())
                .filter_map(|(c, n)| Some((c.strip_prefix(&prefix)?.to_owned(), n)))
                .collect::<Vec<_>>();
            let line = [Vec::new(), line];
            let kinds = (counted_kinds().into_iter())
                .filter_map(|(c, n)| Some((c.strip_prefix(&prefix)?.to_owned(), n)))
                .collect::<Vec<_>>();
            (counts_lines(&line), kinds)
        };
        let (line, kinds) = of("code");
        assert_eq!(
            line.as_deref(),
            Some("reims-vgpu: degradation counts: none\nreims-vgpu: counts: a 2, b 11, c 1, d 3\n")
        );
        assert_eq!(
            (kinds.iter().map(|(c, _)| c.as_str())).collect::<Vec<_>>(),
            ["c", "b", "a", "d"]
        );
        assert_eq!(of("counter"), (line, kinds));
    }

    /// [`counted_warn!`](crate::counted_warn) counts each degradation under its code and logs it
    /// at WARN once for each kind of its reason, the class of the reason's text, or once where it
    /// names none, each line ending with the code; each call is a kind of its own.
    #[test]
    fn a_counted_warn_counts_each_and_logs_once_a_kind() {
        use crate::core::logging;
        use crate::core::sync::Mutex;
        use std::sync::Arc;

        let lines = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&lines);
        assert!(logging::set_hook(
            log::LevelFilter::Warn,
            Box::new(move |_, target, message| {
                if message.contains("test-warned-") {
                    seen.lock().push(format!("{target}: {message}"));
                }
            }),
        ));
        for n in 1..=2 {
            for why in [format!("no memory at {n}"), "no such format".to_owned()] {
                crate::counted_warn!(
                    "test-warned-kinds", target: "a::target", kind: why,
                    "make {} refused: {why}", 7
                );
            }
            crate::counted_warn!("test-warned-once", "take {n} refused");
            crate::counted_warn!("test-warned-once", "another take, {n}, refused");
        }
        logging::clear_hook();
        assert_eq!(
            (counted("test-warned-kinds"), counted("test-warned-once")),
            (4, 4)
        );
        let own = module_path!();
        assert_eq!(
            *lines.lock(),
            [
                "a::target: make 7 refused: no memory at 1 (test-warned-kinds; the rest are \
                 counted)"
                    .to_owned(),
                "a::target: make 7 refused: no such format (test-warned-kinds; the rest are \
                 counted)"
                    .to_owned(),
                format!("{own}: take 1 refused (test-warned-once; the rest are counted)"),
                format!("{own}: another take, 1, refused (test-warned-once; the rest are counted)"),
            ]
        );
    }

    /// A test of this crate runs strict; [`relaxed`] runs its call as a VM's process does, on its
    /// thread alone, and the thread is strict again after, an unwinding call's included
    #[test]
    fn tests_run_strict_but_where_relaxed() {
        assert!(strict());
        assert!(!relaxed(strict));
        assert!(strict());
        let unwound = catch_death(|| relaxed(|| dies("sel:", "a death inside")));
        assert!(unwound.is_err() && strict());
        let elsewhere = relaxed(|| std::thread::scope(|s| s.spawn(strict).join().unwrap()));
        assert!(elsewhere);
    }

    /// A value the platform cannot hold dies naming the selector
    #[test]
    fn unrepresentable_dies_at_the_selector() {
        let site =
            catch_death(|| unrepresentable("setPixelFormat:", "pixel format 1")).unwrap_err();
        assert_eq!(
            (site.kind, site.file),
            (DeathKind::Abort, "setPixelFormat:")
        );
    }

    /// A make's kind names what the platform makes for it on its thread, the outermost where two
    /// nest, and none outside one; each kind's things made are counted, and the most live at once.
    #[test]
    fn a_make_s_kind_counts_what_it_makes_and_the_most_live() {
        const OUTER: MadeCodes = MadeCodes {
            made: "test-made-outer",
            live_most: "test-made-outer-live-most",
            addressed: false,
        };
        const INNER: MadeCodes = MadeCodes {
            made: "test-made-inner",
            live_most: "test-made-inner-live-most",
            addressed: false,
        };
        assert_eq!(making(), None);
        let seen = making_as(OUTER, || (making(), making_as(INNER, making)));
        assert_eq!(seen, (Some(OUTER), Some(OUTER)));
        assert_eq!(making_as(INNER, making), Some(INNER));
        assert_eq!(making(), None);
        assert_eq!(refusing(), None);
        let seen = refusing_as("test-outer", || {
            (refusing(), refusing_as("test-inner", refusing))
        });
        assert_eq!(seen, (Some("test-outer"), Some("test-outer")));
        assert_eq!(refusing_as("test-inner", refusing), Some("test-inner"));
        assert_eq!(refusing(), None);
        count_made(INNER);
        count_made(INNER);
        count_gone(INNER);
        count_made(INNER);
        assert_eq!(counted(INNER.made), 3);
        assert_eq!(counted(INNER.live_most), 2);
        assert_eq!(live_now(INNER), 2);
        assert_eq!(counted(OUTER.made), 0);
    }
}
