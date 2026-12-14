//! The answer layer: the counts a boot logs of what the platform did otherwise than Metal's
//! fastest path or answered as when memory runs out, and the deaths that name a selector where
//! the platform cannot do what Metal does.
//!
//! - **Counts by code** ([`count_kind`], [`count_kind_by`], [`count_made`]): kinds the library
//!   counts outside rt's own metrics, each under a code of its own, which the counts line
//!   carries ([`degradation_counts`], [`write_counts`]): `reims-vgpu: degradation counts: <code>
//!   <n>, ...`, written at a device's reset, at the process's exit ([`crate::exit_gate`]),
//!   when the host asks (`reims-vgpu`'s `GraphicsDevice::write_counts`, the C API's
//!   `rvg_write_counts`), and again every [`COUNTS_REWRITE`] where they changed
//!   ([`write_changed_counts`]). It is the line a boot's degradations are read from
//!   (docs/conventions.md). A kind's line is its caller's to log, once per kind. A code counted at
//!   each commit, completion or chunk of work is counted by its [`Counter`], with no lock.
//! - **Out of host memory** (`out_of_host_memory`, on Linux and Windows): a map, a file or
//!   memory the host refused for want of mappings, files, memory or commit charge where Metal's
//!   call needs none is answered as Metal's call answers when memory runs out, counted, and logged
//!   at each power of two; in strict mode the process ends there.
//! - **Strict mode** ([`strict`], `REIMS_VGPU_STRICT=1`, read once per process): out of host
//!   memory is a death rather than an answer. This crate's tests run strict (the tests'
//!   `relaxed` runs a call under the default).
//! - **Deaths that name a selector** ([`metal_reads_near_null`], [`unrepresentable`]): where Metal
//!   ends the process, or the platform has no form for a raw value the guest sends. Every death
//!   here is a platform death (`DeathId::Platform`): it ends the process, or, inside a refusal
//!   scope, refuses the op that met it.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::core::raise::death::{DeathId, DeathKind, fatal_with_detail};

/// Whether this process dies where it could answer as when memory runs out
/// (`out_of_host_memory`, on Linux and Windows). `REIMS_VGPU_STRICT` set to `1`, read once per process, turns it on;
/// by default the process answers and goes on. A test of this crate runs strict, but where the
/// tests' `relaxed` runs it on its thread.
pub fn strict() -> bool {
    #[cfg(test)]
    if let Some(strict) = TEST_STRICT.with(Cell::get) {
        return strict;
    }
    strict_process()
}

/// [`strict`] as the process is set, whatever a test's thread runs under (the tests' `relaxed`).
pub(crate) fn strict_process() -> bool {
    static STRICT: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        cfg!(test) || std::env::var_os("REIMS_VGPU_STRICT").is_some_and(|v| v == "1")
    });
    *STRICT
}

#[cfg(test)]
thread_local! {
    /// The strictness a test runs its thread's calls under ([`relaxed`]), in place of the
    /// process's.
    static TEST_STRICT: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Runs `call` with the calls and notices on this thread under the default, not strict: a test's
/// of what the process does without `REIMS_VGPU_STRICT`.
#[cfg(test)]
pub(crate) fn relaxed<T>(call: impl FnOnce() -> T) -> T {
    /// Puts back the outer strictness on drop, an unwinding call's included.
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_STRICT.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(TEST_STRICT.with(|s| s.replace(Some(false))));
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
/// Metal's call needs none: in strict
/// mode the process ends there, naming `detail`, as it did before; by default the caller answers
/// as Metal's call does when memory runs out (`KERN_NO_SPACE`, no memory, a nil object), and the
/// answer is counted ([`out_of_host_memory_count`], [`degradation_counts`]) and logged at the
/// first, and at each power of two, at debug after the first (`core::logging`'s once per kind).
/// `detail` is asked only for a line.
#[cfg(any(target_os = "linux", windows))]
pub(crate) fn out_of_host_memory(call: &'static str, detail: impl FnOnce() -> String) {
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
            "{count} calls answered as when memory runs out, the latest at {call}: {}; \
             REIMS_VGPU_STRICT=1 makes each a death",
            detail()
        );
    }
}

/// How many times this process answered a call as when memory runs out (`out_of_host_memory`,
/// on Linux and Windows; none on macOS).
pub fn out_of_host_memory_count() -> u64 {
    OUT_OF_HOST_MEMORY.load(std::sync::atomic::Ordering::Relaxed)
}

/// The kinds counted by code ([`count_kind`], [`count_kind_by`]), each with how many times. The
/// register of the codes and what each counts is docs/conventions.md ("Each degradation is logged
/// once per boot, then counted"), and this list mirrors it:
/// `reims-vgpu`'s, as its reims-graphics device tells it of its completion rings
/// (`control-ring-full`, `control-ring-post-waited`, `vblank-dropped`, `queue-ring-full`,
/// `queue-ring-post-waited`), as its decoder keeps a buffer dealt to two threads whole
/// (`two-ranges-kept-whole`), as its command buffers' dispatch pre-pass hands their dispatches'
/// pipelines to its compile threads (`dispatch-prepass-handed`), hands none for a dispatch the
/// platform would make nothing for (`dispatch-prepass-no-variant`), leaves those past a buffer's
/// most to its walk (`dispatch-prepass-past-most`), drops those no thread took by the walk's end
/// (`dispatch-prepass-dropped`), makes on the walk those no thread took
/// (`dispatch-prepass-made-on-walk`) and the walk's end waits for those being made
/// (`dispatch-prepass-waited`, its nanoseconds waited, `dispatch-prepass-wait-ns`, and the longest
/// wait, `dispatch-prepass-wait-max-ns`), as it makes a no-copy buffer over pages their process
/// maps read-only (`read-only-pages-buffers`, and their bytes' KiB, `read-only-pages-kib`), and a
/// copy or a fill writes such a buffer over the pages themselves (`read-only-pages-writes`), and as
/// it makes a no-copy buffer (`no-copy-buffers`) and the guest notes that one's identity escaped,
/// by the act that noted it (`buffer-escaped-gpu-address`, `-argument-encoder`, `-resource-id`,
/// `-residency-set`), one over a copy of its pages counted too (`buffer-escaped-read-only-pages`),
/// with each command buffer begun of a process that holds such a copy (`escaped-copy-commits`), and
/// as its decoder drops what names an object whose posted create the host refused
/// (`refused-object-named`) or an `UPLOADS_WRITTEN` record (`uploads-written-dropped`), makes a
/// `Managed` 2D texture two copies on unified memory where the platform refused its texture over
/// the CPU copy (`managed-texture-two-copies`) or a 2D array two copies there, as the platform
/// makes no texture over a 2D array's CPU copy (`managed-2d-array-two-copies`), answers a dynamic
/// library's create other than OK (`dynamic-library-create-failed`) and makes no function handle
/// (`function-handle-unmade`), fails a pipeline create's finish (`pipeline-finish-failed`),
/// answers refused a compute pipeline create held for its stage's fill (`stage-create-refused`)
/// and carries out no message a raise kept it from (`decode-faulted`), and as the platform refuses
/// a copy of the surfaces' device caches' own (`surface-copy-refused`) or a writers' fence update
/// (`surface-fence-refused`) and the decoder a deferred block's `SURFACE_PAGES`
/// (`surface-carry-refused`, and their bytes, `surface-carry-refused-bytes`), the platform refuses
/// the display's view, colour table or frame (`display-view-refused`, `display-table-refused`,
/// `display-frame-refused`), the decoder holds no live texture over a surface the guest presents,
/// answered invalid (`present-surface-no-texture`), a ring-0 answer
/// goes on its ring a frame or more late over a make (`slow-answer-over-make`, and the longest,
/// `slow-answer-over-make-max-ns`) or meets the dispatches' first-use waits
/// (`slow-answer-first-use-waits`, of `rt-first-use-variant-waits`), pipeline creates' replies
/// are posted (`pipeline-create-replies`, with their nanoseconds, `pipeline-create-reply-ns`, the
/// longest, `pipeline-create-reply-max-ns`, those of 16.7 ms or more,
/// `pipeline-create-replies-over-16ms`, and the waits' union, `pipeline-create-waiting-ns`), the
/// pool's host memory is refused (`pool-host-memory-refused`), a take finds no room in its range
/// (`pool-full-refused-bytes`, by the byte) and its takes and zeroer work
/// (`pool-take-*`, `pool-zero*`, `pool-zeroed-ahead-bytes`: `reims-vgpu`'s `pool`),
/// and as its VA-API video on the rt platform on Windows lands a picture by the CPU's copy, the
/// GPU's copy declined (`rt-video-gpu-copy-declined`), and draws a picture into a cache's planes
/// over Direct3D 11 textures there (`video-pictures-drawn`, and their crops' KiB,
/// `video-drawn-kib`) or fails to, the CPU's copy landing it instead (`video-pictures-undrawn`),
/// and as a draw or a clear into such planes waits by polling its fence's value, the wait on the
/// fence's event failed (`video-drawn-waits-polled`), or on an event query, its signal of the
/// fence refused (`video-drawn-waits-queried`), or is answered only in the hold past the device's
/// deadline (`video-drawn-waits-held`),
/// and as such a cache's surface uses a spare made ahead
/// (`video-drawn-spares-used`) or makes its own (`video-drawn-spares-missed`), waits for the
/// spare being made for it (`video-drawn-spares-waited`, its nanoseconds waited,
/// `video-drawn-spares-wait-ns`, and the longest wait, `video-drawn-spares-wait-max-ns`), with
/// the spares made (`video-drawn-spares-made`) and dropped untaken (`video-drawn-spares-dropped`),
/// and as its VA-API video on the rt platform on Linux copies a picture on the GPU into its
/// output's device caches from a scratch the driver's video processing wrote
/// (`video-pictures-gpu-copied`, and their crops' KiB, `video-gpu-copied-kib`), and as its
/// NVDEC video on Linux writes a VideoToolbox decoder's 4:4:4 picture into its surface's two
/// planes on the GPU (`video-pictures-gpu-gathered`) or such a pass ends in an error
/// (`video-gpu-gathers-failed`), and as its video on Linux writes such a
/// decoder's picture into its surface's two planes on the CPU from a host surface of another
/// layout (`video-pictures-cpu-converted`), and as its VideoToolbox video on a Mac host copies a
/// picture into the guest's lent surface on the GPU (`video-vt-pictures-gpu-copied`, and its
/// planes' rows' KiB, `video-vt-gpu-copied-kib`) or on the CPU (`video-vt-pictures-cpu-copied`),
/// with each import of an IOSurface's memory made for a copy or kept from an earlier picture
/// (`video-vt-surface-imports-made`, `video-vt-surface-imports-reused`),
/// and as its video session's picture does not land after its command buffer completed at its
/// decode, the session's next decode failing in its stead
/// (`video-landing-failure-carried`), or, at the session's last decode, never told
/// (`video-landing-failure-untold`), or fails to land while the hardware's work ran past its
/// deadline, held until the device is done with it (`video-landing-stall-held`), with the planes of
/// a failed picture whose cache's acquire the platform refused (`video-cache-acquire-refused`),
/// with each picture a decode handed the guest by its class (`video-pictures-handed-landed`,
/// `video-pictures-handed-failed`, `video-pictures-handed-undecoded`), and
/// as its video's GPU work ends at a second wait that failed, a session's staging
/// (`video-staging-ended`), a VideoToolbox decoder's 4:4:4 writes (`video-nvdec-gathers-ended`,
/// `video-xyuv-gathers-ended`) or a VA-API decode session's GPU copies (`video-gpu-copies-ended`),
/// and as its NVDEC decodes copy by the CPU a picture whose plane ran past what CUDA's
/// registration of its memory pinned (`video-pictures-past-registration`),
/// and as its decoder counts where a decode op's picture lands in a device cache made for the
/// host's video, and why (`video-landing-surface-*`, `video-landing-buffer-*`: `reims-vgpu`'s
/// `surface_cache::exported`, "The landing record"), and as its NVENC encodes upload a frame whose
/// GPU copy the platform refused (`video-nvenc-copy-refused`), its encodes read a frame from its
/// source's plane images (`video-encode-fills-from-plane`) and a VA-API encode's driver refuses
/// its quality level (`video-encode-quality-level-adjusted`), and as VideoToolbox's paravirtual
/// path's host gives lends back (`vt-lends-given-back`) or drops them held
/// (`vt-lends-dropped-held`), refuses a `VT_MESSAGE` (`vt-message-refused`), a session reads no
/// message (`vt-message-unread`), a decode or an encode fails (`vt-decode-failed`,
/// `vt-encode-failed`), a decode's picture predicts from a reference its decoder does not hold
/// (`vt-decode-reference-missing`), such a failed decode's answer is held for a stalled write
/// (`vt-decode-stall-held`), the arm makes no encoder (`vt-encoder-open-failed`) and a running
/// encoder takes no property set (`vt-encoder-property-refused`); the rt platform's surfaces over
/// Direct3D 11 textures on Windows, made (`rt-d3d11-surfaces`) and refused
/// (`rt-refused-d3d11-surface`); its stages' refusals of a make and a dispatch whose stage's
/// compile is not in its store (`stage-unfilled-make`, `stage-unfilled-dispatch`) and the
/// dispatches skipped after a stage's fill failed or breached (`stage-skipped-failed`,
/// `stage-skipped-breached`: `rt_platform::stage`); and the objects made, live at once and imported
/// by the kind of make ([`MadeCodes`], [`count_made`]), and, on a platform that keeps a pin only in
/// its known blocks, the pins not kept by the kind of object (`rt-gpu-address-unpinned-<kind>`) and
/// the textures placed at the guest's own pick (`rt-texture-address-guest-pick`); and its contexts'
/// Private takes by cause, those that waited behind their context's earlier take
/// (`private-take-queued`) and those their worker took from the source (`private-take-sourced`,
/// with the source's time in microseconds, `private-take-sourced-us`), those of them longer than
/// the guest's 16 MiB block, an object's own span (`private-take-span`, with the source's time,
/// `private-take-span-us`), with the longest a take held the thread that carried it out
/// (`private-take-lane-us-most`); and the `Managed` buffers' creates at their CPU copies' addresses
/// that the platform made at others, where they are kept (`managed-at-copy-unkept`); and, on Linux
/// with glibc, the trims of the heap after heavy pipeline makes (`heap-trims`), their time in
/// microseconds (`heap-trim-us`) and the resident KiB they handed back (`heap-trim-returned-kib`,
/// `os/linux/heap_trim.rs`).
static COUNTED: crate::core::sync::Mutex<Vec<(&'static str, Count)>> =
    crate::core::sync::Mutex::new(Vec::new());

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

/// A code counted with no lock, for a count a commit, a completion or a chunk of work makes: the
/// count is an atomic of its own, which its first count lists in the counts' table under the
/// table's lock, at the code's place there (the count made under the code before, by
/// [`count_kind_by`], carried into it); each later count is one atomic add. [`count_kind_by`] and
/// [`count_kinds_as`] of the code reach the same count through the table, and the counts line
/// reads it there under the table's lock, so the line is the one [`count_kind_by`] alone would
/// give. One a code, declared beside it: `static X: Counter = Counter::new(CODE)`.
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

    /// Counts one more ([`count_kind`]).
    pub fn count(&'static self) {
        self.count_by(1);
    }

    /// Counts `n` more ([`count_kind_by`]). None is nothing.
    pub fn count_by(&'static self, n: u64) {
        if n == 0 {
            return;
        }
        if self.listed.load(Ordering::Acquire) {
            add_to(&self.total, n);
        } else {
            self.list(n);
        }
    }

    /// The first count, `n`: the count listed in the table under the code, where it takes the
    /// place, and the count, of the code's entry counted by [`count_kind_by`]; then `n` added,
    /// under the table's lock.
    #[cold]
    fn list(&'static self, n: u64) {
        let mut counted = COUNTED.lock();
        if !self.listed.load(Ordering::Relaxed) {
            match counted.iter_mut().find(|(c, _)| *c == self.code) {
                Some((_, own @ Count::Own(_))) => {
                    add_to(&self.total, own.get());
                    *own = Count::Of(&self.total);
                }
                // A second counter of the code is listed apart; the line sums the two.
                Some((_, Count::Of(_))) | None => {
                    counted.push((self.code, Count::Of(&self.total)));
                }
            }
            self.listed.store(true, Ordering::Release);
        }
        add_to(&self.total, n);
    }
}

/// Counts one more of the kind of code `code`, kept outside the runtime's and this crate's own
/// tables, which [`degradation_counts`] gives with the rest. Its line is the caller's to log, once
/// per kind (docs/conventions.md).
pub fn count_kind(code: &'static str) {
    count_kind_by(code, 1);
}

/// Counts `n` more of the kind of code `code` ([`count_kind`]): a kind whose count is an amount,
/// such as bytes, rather than how many times it was met. None is nothing.
pub fn count_kind_by(code: &'static str, n: u64) {
    if n == 0 {
        return;
    }
    let mut counted = COUNTED.lock();
    match counted.iter_mut().find(|(c, _)| *c == code) {
        Some((_, k)) => k.add(n),
        None => counted.push((code, Count::Own(n))),
    }
}

/// Sets each code of `values` to its value, all under one hold of the counts, so a counts line
/// carries all of them or none: a kind whose count is a value of one event, which may fall, such
/// as the bytes of the longest of something whose length another of them carries, where
/// [`count_kind_by`] only adds. A value of 0 leaves the code off the line.
pub fn count_kinds_as(values: &[(&'static str, u64)]) {
    let mut counted = COUNTED.lock();
    for &(code, n) in values {
        match counted.iter_mut().find(|(c, _)| *c == code) {
            Some((_, k)) => k.set(n),
            None => counted.push((code, Count::Own(n))),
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
}

/// How many of each kind of thing ([`MadeCodes`]) are live, and the most at once, by its `made`
/// code.
static LIVE: crate::core::sync::Mutex<Vec<(&'static str, u64, u64)>> =
    crate::core::sync::Mutex::new(Vec::new());

/// Counts one more made of the kind of `codes` (its `made` code), and one more live, a new most
/// counted as its `live_most` code's rise to it ([`count_kind_by`]), so the counts line carries
/// the most at once; [`count_gone`] counts it gone.
pub fn count_made(codes: MadeCodes) {
    count_kind(codes.made);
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
    count_kind_by(codes.live_most, rise);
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

/// The kinds counted by code ([`count_kind`], [`count_kind_by`]), each with how many times, in
/// the order each was first counted: the recorder's stats file writes them.
pub fn counted_kinds() -> Vec<(&'static str, u64)> {
    (COUNTED.lock().iter())
        .map(|(c, n)| (*c, n.get()))
        .collect()
}

/// Each kind this process counted, with how many times, by its code: the calls answered as when
/// memory runs out (`out-of-host-memory`, [`out_of_host_memory_count`]) and the kinds counted by
/// code ([`count_kind`]). Sorted by code, a code met twice summed.
pub fn degradation_counts() -> Vec<(String, u64)> {
    let mut all: Vec<(String, u64)> =
        std::iter::once(("out-of-host-memory".to_owned(), out_of_host_memory_count()))
            .chain(COUNTED.lock().iter().map(|(c, n)| (c.to_string(), n.get())))
            .filter(|&(_, n)| n > 0)
            .collect();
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

/// The line of `counts` ([`degradation_counts`]), with its newline:
/// `reims-vgpu: degradation counts: <code> <n>, <code> <n>, …`; `None` for none.
fn counts_line(counts: &[(String, u64)]) -> Option<String> {
    if counts.is_empty() {
        return None;
    }
    let counts: Vec<String> = counts.iter().map(|(c, n)| format!("{c} {n}")).collect();
    Some(format!(
        "reims-vgpu: degradation counts: {}\n",
        counts.join(", ")
    ))
}

/// The line [`write_counts`] last wrote.
static COUNTS_WRITTEN: crate::core::sync::Mutex<String> =
    crate::core::sync::Mutex::new(String::new());

/// Writes, on stderr, the line of the process's [`degradation_counts`] since it began, where any
/// and where they changed since this last wrote them: `reims-vgpu: degradation counts: <code>
/// <n>, …` ([`counts_line`]), the line the codes of a boot's degradations are read from; and the
/// log's count of the lines it wrote at debug after their kind's first
/// ([`crate::core::logging::write_repeats`]). A device's reset, the process's exit and a host's ask
/// write them, on any thread (`reims-vgpu`'s reset and `GraphicsDevice::write_counts`,
/// [`crate::exit_gate`]). The rt platform's over-copy amounts, its command buffers held for room,
/// its cache writes, its translations, its compute dispatches and its gauges at their highest are
/// folded into the counts first (`rt_platform::device::fold_metrics`).
pub fn write_counts() {
    crate::core::logging::write_repeats();
    {
        crate::rt_platform::device::fold_metrics();
        crate::rt_platform::diag::write();
    }
    write_counts_line();
}

/// How long, at least, the library waits before it writes its counts line again where the counts
/// changed since it last wrote it ([`write_changed_counts`], on `reims-vgpu`'s thread of them):
/// a process killed or crashed writes nothing at its end, so the last counts in its log are at
/// most this old then, where a reset, an ask or the exit did not write them later.
pub const COUNTS_REWRITE: std::time::Duration = std::time::Duration::from_secs(60);

/// Writes the counts line ([`counts_line`]), rt's metrics folded in first, where it changed
/// since it was last written, and nothing else: the repeats' line and rt's diagnostic lines,
/// which a reset, the exit and an ask write with it ([`write_counts`]), each say what came since
/// the last of them, and stay theirs. What `reims-vgpu`'s thread of the counts writes every
/// [`COUNTS_REWRITE`].
pub fn write_changed_counts() {
    crate::rt_platform::device::fold_metrics();
    write_counts_line();
}

/// Writes the counts line where it changed since it was last written, in one write, so the line
/// never interleaves with another thread's.
fn write_counts_line() {
    let Some(line) = counts_line(&degradation_counts()) else {
        return;
    };
    let mut written = COUNTS_WRITTEN.lock();
    if *written == line {
        return;
    }
    let _ = std::io::Write::write_all(&mut std::io::stderr(), line.as_bytes());
    *written = line;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::testkit::capture::catch_death;

    /// A kind counted outside this crate by its code ([`count_kind`]) is in the degradation
    /// counts with how many times it was counted, as the reims-graphics device's control
    /// completion ring's kinds reach the counts' line
    #[test]
    fn a_kind_counted_by_code_is_in_the_degradation_counts() {
        let code = "test-counted-by-code";
        let counted = || (degradation_counts().into_iter()).find(|(c, _)| c == code);
        assert_eq!(counted(), None);
        count_kind(code);
        count_kind(code);
        assert_eq!(counted(), Some((code.to_owned(), 2)));
    }

    /// A kind set by code ([`count_kinds_as`]) is in the degradation counts with the value it was
    /// set to last, which may be less than before, and a value of 0 leaves it off the line
    #[test]
    fn a_kind_set_by_code_carries_its_last_value() {
        let (a, b) = ("test-set-by-code-a", "test-set-by-code-b");
        let counted = |code: &str| (degradation_counts().into_iter()).find(|(c, _)| c == code);
        count_kinds_as(&[(a, 7), (b, 3)]);
        assert_eq!(
            (counted(a), counted(b)),
            (Some((a.to_owned(), 7)), Some((b.to_owned(), 3)))
        );
        count_kinds_as(&[(a, 2), (b, 0)]);
        assert_eq!((counted(a), counted(b)), (Some((a.to_owned(), 2)), None));
    }

    /// The counts line written again where the counts changed carries the change: a kind
    /// counted since the last line is in the next one, with its count ([`write_changed_counts`]).
    #[test]
    fn a_change_of_the_counts_is_written_again() {
        let code = "test-written-again";
        let written = |n: u64| COUNTS_WRITTEN.lock().contains(&format!("{code} {n}"));
        count_kind(code);
        write_changed_counts();
        let once = written(1);
        count_kind(code);
        write_changed_counts();
        assert_eq!((once, written(2)), (true, true));
    }

    /// A kind counted by code is among the kinds counted ([`counted_kinds`]) with how many times
    /// it was counted, as in the degradation counts
    #[test]
    fn a_kind_counted_by_code_is_among_the_counted_kinds() {
        let code = "test-counted-kinds";
        count_kind_by(code, 4);
        count_kind(code);
        assert!(counted_kinds().contains(&(code, 5)));
    }

    /// A kind counted by an amount ([`count_kind_by`]) is in the degradation counts with the sum
    /// of its amounts, a kind counted once a time added to it alike, and an amount of none counts
    /// nothing, so a kind met with none is not in them
    #[test]
    fn a_kind_counted_by_an_amount_sums_its_amounts() {
        let (code, none) = ("test-counted-by-amount", "test-counted-by-none");
        let counted = |code: &str| (degradation_counts().into_iter()).find(|(c, _)| c == code);
        count_kind_by(code, 6);
        count_kind_by(code, 3);
        count_kind(code);
        assert_eq!(counted(code), Some((code.to_owned(), 10)));
        count_kind_by(none, 0);
        assert_eq!(counted(none), None);
    }

    /// The count of `code` on the counts line ([`degradation_counts`]), 0 where it is not there.
    fn counted(code: &str) -> u64 {
        (degradation_counts().into_iter())
            .find(|(c, _)| c == code)
            .map_or(0, |(_, n)| n)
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
                let all = degradation_counts();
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
            let line = (degradation_counts().into_iter())
                .filter_map(|(c, n)| Some((c.strip_prefix(&prefix)?.to_owned(), n)))
                .collect::<Vec<_>>();
            let kinds = (counted_kinds().into_iter())
                .filter_map(|(c, n)| Some((c.strip_prefix(&prefix)?.to_owned(), n)))
                .collect::<Vec<_>>();
            (counts_line(&line), kinds)
        };
        let (line, kinds) = of("code");
        assert_eq!(
            line.as_deref(),
            Some("reims-vgpu: degradation counts: a 2, b 11, c 1, d 3\n")
        );
        assert_eq!(
            (kinds.iter().map(|(c, _)| c.as_str())).collect::<Vec<_>>(),
            ["c", "b", "a", "d"]
        );
        assert_eq!(of("counter"), (line, kinds));
    }

    /// A test of this crate runs strict; [`relaxed`] runs its call under the default, on its
    /// thread alone, and puts strict mode back after, an unwinding call's included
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
        };
        const INNER: MadeCodes = MadeCodes {
            made: "test-made-inner",
            live_most: "test-made-inner-live-most",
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
        let counted = |code: &str| {
            (counted_kinds().into_iter())
                .find(|&(c, _)| c == code)
                .map_or(0, |(_, n)| n)
        };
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
