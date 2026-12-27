//! The views' let-go worker (`reims-vgpu.graphics-views-let-go-<i>`): where what holds the host's
//! views of guest pages is let go of, off the surface worker's threads
//! (docs/graphics-kext/design.md, "The surface and ICB workers").
//!
//! A released block's hold of its view and the views its release pushed out of the cache
//! (`GraphicsDecoder::block_released_keeping`), the cached views the age lets go of
//! ([`super::surface_pages::AGED`]), a buffer over a view at its destroy, the import of a view
//! made by its runs, and a view's mapping once its last hold goes
//! ([`super::surface_pages::TEARDOWN`]) go here, each under the key it went under on the surface
//! worker, so a block's let-gos keep their order. Each may free the platform's import of a view's
//! pages and unmap its runs one at a time, and a guest that releases a pass's blocks hands over a
//! burst of them at once. On the surface worker's four threads a `SURFACE_PAGES` handed over
//! during such a burst waited for a thread until every let-go ahead of it had begun.
//! **Measured** 2026-12-07 on an Iris Xe (Mesa ANV 26.2.6), an x86-64 macOS 26.7.2 guest running
//! a compute benchmark's Metal and OpenCL passes: 73 to 94 answers a boot over 10 ms and up to
//! 98 ms, every one over 20 ms spent in the surface worker's queue, each within 200 ms after views
//! were let go of (a median of 55,000 to 62,000 runs in those 200 ms); an RX 7900 XTX and an RTX
//! 3090 showed the same, with fewer over 50 ms.
//!
//! **The bound.** At most [`MOST_WAITING`] jobs (256), holding views of at most [`MOST_BYTES`]
//! (1 GiB) of guest pages, wait or run here at once, a job's bytes those of the views it may be
//! the last hold of (what their mappings and imports keep). A block's release that would pass
//! either, or that finds a release deferred before it ([`ViewsLetGo::release_later`], on ring 0's
//! thread), is deferred: it waits here, behind the releases deferred before it, and ring 0 goes
//! on to its later messages at once. The deferred releases are handed over in the order they
//! came as jobs let go and make room (`Load::leave`), and each one's answer, which waits for its
//! let-go, is held until then. Each is counted by the bound it met, the jobs' where they are all
//! taken, else the bytes' ([`DEFERRED_JOBS`], [`DEFERRED_BYTES`]), and logged at debug; the
//! longest a release's answer waited for its let-go, from its hand-over on ring 0, deferred or
//! not, is [`ANSWER_HELD_MOST_NS`]. The guest bounds the deferred releases: the kext keeps at
//! most 256 releases unanswered (`kMaxReleases`, `guest/kext/src/RgfxAcceleratorContexts.cpp`)
//! and posts releases only up to that room (`guest/kext/src/RgfxReleaseTable.hpp`), so a
//! guest that releases without limit while the jobs here are stalled has its answers held, at
//! most 256 deferred. Their views are out of the tables before the deferral, held either way,
//! and the gauge ([`HELD_MOST_KIB`]) counts their bytes with the jobs'. The age's look
//! ([`ViewsLetGo::drop_later`]), on its own thread, holding no lock, waits instead, in pieces
//! ("The age's pieces" below), counted by the bound it met ([`BOUND_WAITS_JOBS`],
//! [`BOUND_WAITS_BYTES`]) and logged at debug. A job of more bytes than the cap alone is taken
//! where nothing else is held. Nothing here waits on ring 0's thread. Two kinds never wait,
//! bounded instead by where they come from, and are counted in the load, so the releases after
//! them are deferred behind them and the gauge shows the real peak:
//! - A view's mapping's teardown ([`ViewsLetGo::drop_from_release`]), its view's bytes, handed
//!   over where the view's last hold goes, inside a release of the platform's or on this worker's
//!   own threads, where a wait could hold what makes the room. One a view: a block holds one view
//!   at most, of the kext's 16,384 blocks (`kRgfxMaxBlocks`, `guest/kext/src/RgfxBlockTable.hpp`),
//!   and the cache's views within its bounds come on top: of [`CACHED_BYTES`] (1 GiB) of guest
//!   pages at most, the most a teardown's bytes add here, the latest [`KEPT_IMPORTS`] (96) of
//!   those no block holds keeping their import; on Linux the views' mappings, a mapping a run at
//!   least, also stay within their budget, `vm.max_map_count` less its reserve of 16,384
//!   (`os::linux::budget::RESERVE`), 49,146 at the kernel's default `vm.max_map_count` of 65,530.
//!   The cache's views the age lets go of come a piece at a time (below), so their teardowns
//!   handed over here are a piece's at most.
//! - A buffer's drop at its destroy, on ring 0, and the import of a view made by its runs, on the
//!   surface worker ([`ViewsLetGo::drop_later_unbounded`]), none of a view's bytes of its own (a
//!   buffer that is its view's last hold hands its view's mapping over as a teardown). A buffer is
//!   one of the guest's live objects, which nothing on the host caps (a context's object ids span
//!   2^40, `RGFX_CONTEXT_OBJ_ID_SHIFT`); an import is one a block, 16,384 at most.
//!
//! **The age's pieces.** The age lets go of the cache's views no block held for
//! `CACHED_IDLE_FOR` in pieces ([`super::surface_pages::SurfaceViews::age`]), each taken out of
//! the cache under the views' lock only as it is handed over: at most an eighth of the bound's
//! jobs in views and of its bytes ([`AGE_PIECE_SHARE`], [`ViewsLetGo::piece`]), 32 views of 128
//! MiB at [`MOST_WAITING`] and [`MOST_BYTES`], one view at least. Each piece's job
//! lets go of its views here, and the teardowns of those whose last hold it was are handed over
//! as it does, on its thread, which marks them the age's (`AGING`); the piece's job and those
//! teardowns are the age's load ([`Held`]'s `aging`). Before each piece the age waits, on its
//! own thread with no lock held, until the piece before it is gone, its job and those
//! teardowns, and until the piece, its job and a teardown a view, fits within the bound beside
//! what the jobs here hold, with no release deferred ([`ViewsLetGo::age_turn`]). So the age puts
//! one piece in flight at most, 33 jobs, and never takes the load past the bound: a guest's
//! release is deferred only where the guest's own let-gos hold the jobs within a piece of it.
//! The teardowns go one at a time ([`super::surface_pages::TEARDOWN`]) either way, so pacing the
//! age adds only its wake between pieces to the time its views take to go. **Measured**
//! 2026-12-11 on an RTX 3090 (NVIDIA 620.70.06), an x86-64 macOS 26.7.2 guest running a compute
//! benchmark's OpenCL pass: one look let go of 494 views of 514.5 MiB within 4 ms, the jobs here
//! were 331 and 293 of them 44 and 58 ms on, and a release handed over then was deferred at the
//! jobs' bound, its answer held 6.4 to 29.4 ms (two boots), though the guest had released 17 to
//! 21 blocks in the 2 s before. So a teardown took 0.2 to 0.4 ms there (**inferred** from those
//! counts), and the boot's 2,064 teardowns took 1.40 ms each on average (its counts line). Paced,
//! those 494 views go in 16 pieces, in about 0.1 to 0.2 s at 0.2 to 0.4 ms a teardown, about
//! 0.7 s at 1.40 ms, while the guest's let-gos leave a piece's room. While they hold the jobs
//! here within a piece of the bound, the age waits as long as that lasts: the work the host
//! starts yields to the work the guest starts. The views not yet handed over stay in the cache
//! meanwhile, within its bytes bound, where a block may take one again, which then no longer
//! ages; so of the age's views only one piece's, in flight here, are mapped outside the cache.
//! The aged views that kept an import are torn down later, where the platform frees it (on rt's
//! block-maker thread): those teardowns are counted here as they come, not the age's, as the
//! age's wait never depends on the platform. Its wait ends as jobs handed over here are let go
//! of, which every job is: the decoder's shared state, this worker's among it, lives while the
//! age's look runs (`GraphicsDecoder::start_views_age`), a worker's threads end only once the jobs
//! handed over are done ([`Worker`]'s drop), and a job lets go of its value whatever became of
//! the device. Teardowns of the views the age's pieces hold are timed as any other.
//!
//! **Order.** A view handed over here is out of everything a block takes a view from, before the
//! hand-over and under the views' lock: a released block's out of the blocks' views and its known
//! import forgotten (`SurfaceViews::released`), an evicted or aged one out of the cache
//! (`SurfaceViews::cache_view`, `SurfaceViews::age`); and a block takes a cached view only under
//! that lock (`SurfaceViews::private_view`'s `take_cached`). So a new view of the same pages is
//! never the one being let go of: a block over them takes a view the cache still keeps, or maps
//! and imports one of its own beside the old one, which no pin resolves in. A deferred release
//! keeps this: its views left the tables under the lock, before `release_later` is called with
//! no lock held (`GraphicsDecoder::block_released_keeping`), and only their hand-over waits. A
//! release's answer still waits for its let-go: the release hands over its answer's hold with it,
//! deferred or not, and the kext hands nothing the release holds back before the answer, the
//! block, its pages or its offset (`guest/kext/src/RgfxReleaseTable.hpp`), so no later message
//! names the block before the let-go has run, and a `SURFACE_PAGES` of the same block comes after
//! it. Deferred releases are handed over in the order they came, each under its block's key;
//! those of different blocks may be let go of in any order, as two blocks' always could be. What
//! changed: a `SURFACE_PAGES` of another block no longer waits for a thread behind let-gos, nor
//! for ring 0 to hand a release over, so a new view of pages an old view waiting to go maps may be
//! mapped beside it for a while, as views of other blocks always could be. That overlap is the
//! views held here and deferred, and on Linux within the views' budget, which counts every
//! mapping live, those waiting to go included: a view that would pass its headroom is mapped
//! through dma-bufs instead (`SurfaceViews::make_room_for`, `os::linux::budget`).
//!
//! **Teardowns timed.** A view's mapping's teardown here is the unmap of every run it maps
//! (`HostVm::deallocate`: on Linux `munmap` a MiB at a time, each holding the process's lock on
//! its mappings, which every thread that maps or faults in a page waits on). Its time, from
//! before the mapping and its lease are let go of to after, on the platform's clock, is counted:
//! [`TEARDOWNS`], their nanoseconds in all ([`TEARDOWN_NS`]), and the longest
//! ([`TEARDOWN_NS_MOST`]) with that teardown's view's bytes ([`TEARDOWN_NS_MOST_BYTES`]) and runs
//! ([`TEARDOWN_NS_MOST_RUNS`]), the longest over the process, set together where a teardown is
//! longer than every one before it, so a counts line never mixes two
//! (`reims_vgpu_vulkan::answer::count_kinds_as`): those two are values of the longest teardown,
//! not rises, and fall where a longer teardown is of fewer bytes. One taking [`LONG_TEARDOWN`]
//! (20 ms) or more also writes a line at debug, its time, bytes and runs, so a walk places it
//! beside the makes and imports it may have held up, and the thread that handed it over here with
//! the microseconds from that hand-over to its begin, on the same clock, so a walk tells a teardown
//! handed over late, where the view's last hold went, from one that waited here. The hand-over
//! reads the clock once and takes its thread's handle (`std::thread::current`, a count on the
//! handle, which holds the name: no copy of it), once a teardown. The bound of those lines: one a
//! view torn down that held its thread 20 ms or more, and the teardowns go one at a time
//! ([`super::surface_pages::TEARDOWN`]), so at most 50 a second. A diagnostic: nothing decides on
//! them. The views' imports are not freed here: rt frees an import on its own block-maker thread
//! once nothing uses it, and its deallocator then lets go of the view's hold there.
//!
//! [`CACHED_BYTES`]: super::surface_pages::CACHED_BYTES
//! [`KEPT_IMPORTS`]: super::surface_pages::KEPT_IMPORTS

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::thread::Thread;
use std::time::Duration;

use reims_vgpu_vulkan::core::platform::os::clock::MonoTime;
use reims_vgpu_vulkan::core::sync::{Condvar, Mutex, MutexGuard};

use super::surface_cache::Now;
use super::worker::Worker;

/// The most jobs that wait or run at once, past which a release is deferred and the age's look
/// waits for room: the views worker's bound (`VIEWS_WAITING`).
pub(crate) const MOST_WAITING: usize = 256;

/// The most bytes of guest pages the views the jobs may be the last hold of map at once, past
/// which a release is deferred and the age's look waits for room: what the cache of views keeps
/// at most ([`super::surface_pages::CACHED_BYTES`]), so views waiting to go never hold more than
/// the cache could keep, but for the releases deferred and the kinds that never wait.
pub(crate) const MOST_BYTES: u64 = super::surface_pages::CACHED_BYTES;

/// The share of the bound one piece of the age's takes at most (the module doc, "The age's
/// pieces"): an eighth of its jobs in views and of its bytes, one view at least, but where one
/// view maps more ([`piece_of`]). At [`MOST_WAITING`] and [`MOST_BYTES`] a piece is 32 views of 128
/// MiB at most, and its job and its views' teardowns take 33 jobs.
pub(crate) const AGE_PIECE_SHARE: usize = 8;

/// The most views and bytes of one piece of the age's at a bound of `most_jobs` jobs and
/// `most_bytes`: their [`AGE_PIECE_SHARE`] share, one view and one byte at least.
pub(crate) const fn piece_of(most_jobs: usize, most_bytes: u64) -> (usize, u64) {
    let views = most_jobs / AGE_PIECE_SHARE;
    let bytes = most_bytes / AGE_PIECE_SHARE as u64;
    (
        if views == 0 { 1 } else { views },
        if bytes == 0 { 1 } else { bytes },
    )
}

thread_local! {
    /// Whether this thread lets go of a piece of the age's now: a teardown handed over meanwhile
    /// is the age's (the module doc, "The age's pieces").
    static AGING: Cell<bool> = const { Cell::new(false) };
}

/// This thread lets go of a piece of the age's while it lives ([`AGING`]), unwinding included.
struct Aging;

impl Aging {
    fn enter() -> Aging {
        AGING.set(true);
        Aging
    }
}

impl Drop for Aging {
    fn drop(&mut self) {
        AGING.set(false);
    }
}

/// The code whose count is the most KiB of views held here at once, the teardowns' that pass the
/// bound and the deferred releases' included (the module doc, "The bound"; no degradation).
pub(crate) const HELD_MOST_KIB: &str = "views-let-go-held-most-kib";

/// The code of a release deferred at the bound of [`MOST_WAITING`] jobs, every one taken as it
/// came (no degradation).
pub(crate) const DEFERRED_JOBS: &str = "views-let-go-deferred-jobs";

/// The code of a release deferred at the bound of [`MOST_BYTES`], the jobs' not met as it came:
/// its views' bytes beside those held would pass it, or a release deferred before it was
/// (no degradation).
pub(crate) const DEFERRED_BYTES: &str = "views-let-go-deferred-bytes";

/// The code whose count is the most nanoseconds a release's answer waited for its let-go here,
/// from its hand-over on ring 0 to the end of its let-go, deferred or not (no degradation).
pub(crate) const ANSWER_HELD_MOST_NS: &str = "views-let-go-answer-held-most-ns";

/// The code of the age's piece, or its turn, that waited for room at the bound of
/// [`MOST_WAITING`] jobs: the piece, its job and a teardown a view, would pass it beside the jobs
/// held as it came (no degradation; the module doc, "The age's pieces"). Its wait for the piece
/// before it to go, its own pace, is not counted.
pub(crate) const BOUND_WAITS_JOBS: &str = "views-let-go-bound-waits-jobs";

/// The code of the age's piece, or its turn, that waited for room at the bound of
/// [`MOST_BYTES`], or for the releases deferred before it, the jobs' bound not met as it came (no
/// degradation).
pub(crate) const BOUND_WAITS_BYTES: &str = "views-let-go-bound-waits-bytes";

/// The code of the views' mappings torn down here (the module doc, "Teardowns timed"; no
/// degradation).
pub(crate) const TEARDOWNS: &str = "views-let-go-teardowns";

/// The code whose count is the nanoseconds the teardowns here took, in all (no degradation).
pub(crate) const TEARDOWN_NS: &str = "views-let-go-teardown-ns";

/// The code whose count is the nanoseconds the longest teardown here took (no degradation).
pub(crate) const TEARDOWN_NS_MOST: &str = "views-let-go-teardown-ns-most";

/// The code whose count is the bytes of the view whose teardown was the longest: a value of that
/// teardown, not a rise (no degradation).
pub(crate) const TEARDOWN_NS_MOST_BYTES: &str = "views-let-go-teardown-ns-most-bytes";

/// The code whose count is the runs of the view whose teardown was the longest: a value of that
/// teardown, not a rise (no degradation).
pub(crate) const TEARDOWN_NS_MOST_RUNS: &str = "views-let-go-teardown-ns-most-runs";

/// How long a teardown takes at least to write its line at debug (the module doc, "Teardowns
/// timed").
pub(crate) const LONG_TEARDOWN: Duration = Duration::from_millis(20);

/// The longest teardown so far over the process: its nanoseconds, its view's bytes and runs.
static LONGEST: Mutex<Option<(u64, u64, u64)>> = Mutex::new(None);

/// A view's mapping's teardown of `bytes` and `runs` took `took`, begun `waited` after `handing`
/// handed it over (the module doc, "Teardowns timed"): counted, the longest's codes set where it
/// is longer than every one before it, and its line written where it took [`LONG_TEARDOWN`] or
/// more.
fn torn_down(took: Duration, bytes: u64, runs: u64, handing: &Thread, waited: Duration) {
    let ns = u64::try_from(took.as_nanos()).unwrap_or(u64::MAX);
    reims_vgpu_vulkan::answer::count_measure(TEARDOWNS);
    reims_vgpu_vulkan::answer::count_measure_by(TEARDOWN_NS, ns);
    {
        let mut longest = LONGEST.lock();
        if longest.is_none_or(|(most, _, _)| ns > most) {
            *longest = Some((ns, bytes, runs));
            reims_vgpu_vulkan::answer::count_kinds_as(&[
                (TEARDOWN_NS_MOST, ns),
                (TEARDOWN_NS_MOST_BYTES, bytes),
                (TEARDOWN_NS_MOST_RUNS, runs),
            ]);
        }
    }
    if took >= LONG_TEARDOWN {
        log::debug!(
            target: TARGET,
            "a view's mapping torn down on the views' let-go worker in {} us: {bytes:#x} bytes, \
             {runs} runs, handed over on {} {} us before it began",
            took.as_micros(),
            handing.name().unwrap_or("unnamed"),
            waited.as_micros()
        );
    }
}

/// The target of the debug lines here: the `SURFACE_PAGES`' own, which a boot that times them
/// logs at debug.
const TARGET: &str = "reims_vgpu::graphics::surface_pages";

/// The views' let-go worker, its bound and its load (the module doc).
pub(crate) struct ViewsLetGo {
    worker: Arc<Worker>,
    load: Arc<Load>,
}

/// What the jobs here hold, the releases deferred, and the bound.
struct Load {
    held: Mutex<Held>,
    /// Signalled as a job lets go.
    room: Condvar,
    /// The most KiB held at once so far, which [`HELD_MOST_KIB`]'s count rises to.
    most_kib: AtomicU64,
    /// The most nanoseconds a release's answer waited for its let-go so far, which
    /// [`ANSWER_HELD_MOST_NS`]'s count rises to.
    answer_held_most_ns: AtomicU64,
    most_jobs: usize,
    most_bytes: u64,
    /// The most views and bytes of one piece of the age's ([`piece_of`] the bound).
    piece: (usize, u64),
    /// The platform's clock, which times a release's let-go and the age's wait at the bound.
    now: Now,
    /// The worker the deferred releases are handed over to as room is made: gone with the
    /// [`ViewsLetGo`].
    worker: Weak<Worker>,
}

/// The jobs handed over and not yet let go of, and their views' bytes; and the releases deferred,
/// in the order they came, and theirs; and of the jobs, the age's: its pieces' and the teardowns
/// they handed over (the module doc, "The age's pieces").
#[derive(Default)]
struct Held {
    jobs: usize,
    bytes: u64,
    deferred: VecDeque<Deferred>,
    deferred_bytes: u64,
    aging: usize,
}

impl Held {
    /// One job of `bytes` more.
    fn take(&mut self, bytes: u64) {
        self.jobs += 1;
        self.bytes = self.bytes.saturating_add(bytes);
    }
}

/// A release deferred at the bound: its views' bytes, and its hand-over to the worker.
struct Deferred {
    bytes: u64,
    hand: Box<dyn FnOnce(&Worker) + Send>,
}

impl Load {
    /// The KiB `held` holds, the deferred releases' included.
    fn kib(held: &Held) -> u64 {
        held.bytes
            .saturating_add(held.deferred_bytes)
            .div_ceil(1024)
    }

    /// [`HELD_MOST_KIB`]'s count risen to `kib`, where it is more.
    fn rise(&self, kib: u64) {
        let was = self.most_kib.fetch_max(kib, Ordering::Relaxed);
        reims_vgpu_vulkan::answer::count_measure_by(HELD_MOST_KIB, kib.saturating_sub(was));
    }

    /// One job of `bytes` taken into the load, never waiting; the age's where `aging` (the module
    /// doc, "The age's pieces").
    fn enter(&self, bytes: u64, aging: bool) {
        let mut held = self.held.lock();
        held.take(bytes);
        held.aging += usize::from(aging);
        let kib = Self::kib(&held);
        drop(held);
        self.rise(kib);
    }

    /// A piece of the age's, `views` views of `bytes`, taken into the load as the age's once its
    /// turn came ([`Self::wait_turn`]).
    fn enter_piece(&self, views: usize, bytes: u64) {
        let mut held = self.held.lock();
        self.wait_turn(&mut held, views, bytes);
        held.take(bytes);
        held.aging += 1;
        let kib = Self::kib(&held);
        drop(held);
        self.rise(kib);
    }

    /// Waits, on the age's thread, for a piece of `views` views of `bytes` to have its turn (the
    /// module doc, "The age's pieces"): first for the age's jobs to be gone, the piece before it
    /// and its teardowns, uncounted, as that is the age's own pace; then, where the piece would
    /// pass the bound beside what is held or a release is deferred, for room, counted by the
    /// bound it met as it came, the jobs' where they would pass it, else the bytes', and logged
    /// at debug.
    fn wait_turn(&self, held: &mut MutexGuard<'_, Held>, views: usize, bytes: u64) {
        while held.aging > 0 {
            self.room.wait(held);
        }
        if !self.piece_past(held, views, bytes) {
            return;
        }
        let (code, bound) = match self.piece_jobs_past(held, views) {
            true => (BOUND_WAITS_JOBS, "jobs"),
            false => (BOUND_WAITS_BYTES, "bytes"),
        };
        reims_vgpu_vulkan::answer::count_kind(code);
        let (jobs, kib, deferred) = (held.jobs, Self::kib(held), held.deferred.len());
        let start = (self.now)();
        while held.aging > 0 || self.piece_past(held, views, bytes) {
            self.room.wait(held);
        }
        let waited = (self.now)().saturating_duration_since(start);
        log::debug!(
            target: TARGET,
            "the age's hand-over of {views} views of {bytes:#x} bytes to the views' let-go worker \
             waited {} us at its bound of {bound}, {jobs} jobs, {deferred} releases deferred and \
             {kib} KiB held",
            waited.as_micros()
        );
    }

    /// Whether a piece of the age's of `views` views of `bytes` would pass the bound beside what
    /// is held, its job and a teardown a view, or a release is deferred.
    fn piece_past(&self, held: &Held, views: usize, bytes: u64) -> bool {
        !held.deferred.is_empty()
            || self.piece_jobs_past(held, views)
            || (held.bytes != 0 && held.bytes.saturating_add(bytes) > self.most_bytes)
    }

    /// Whether a piece of `views` views, its job and a teardown a view, would pass the bound of
    /// jobs beside those held, where any are: a piece of more alone is taken where none is.
    fn piece_jobs_past(&self, held: &Held, views: usize) -> bool {
        held.jobs != 0 && held.jobs.saturating_add(views).saturating_add(1) > self.most_jobs
    }

    /// Whether a job of `bytes` waits or is deferred: it would pass the bound, or a release is
    /// deferred before it.
    fn behind(&self, held: &Held, bytes: u64) -> bool {
        self.full(held, bytes) || !held.deferred.is_empty()
    }

    /// Whether a job of `bytes` would pass the bound: as many jobs as it takes, or more bytes than
    /// the cap beside what is held, where anything is.
    fn full(&self, held: &Held, bytes: u64) -> bool {
        held.jobs >= self.most_jobs
            || (held.bytes != 0 && held.bytes.saturating_add(bytes) > self.most_bytes)
    }

    /// One job of `bytes` let go of, the age's where `aging`: the releases deferred that now have
    /// room taken into the load, in the order they came, and handed over with no lock held, as a
    /// hand-over may run its job where it is handed over (where the OS refuses a thread and none
    /// runs).
    fn leave(&self, bytes: u64, aging: bool) {
        let mut held = self.held.lock();
        held.jobs = held.jobs.saturating_sub(1);
        held.bytes = held.bytes.saturating_sub(bytes);
        held.aging = held.aging.saturating_sub(usize::from(aging));
        let mut taken = Vec::new();
        while let Some(next) = held.deferred.front().map(|d| d.bytes)
            && !self.full(&held, next)
            && let Some(deferred) = held.deferred.pop_front()
        {
            held.deferred_bytes = held.deferred_bytes.saturating_sub(next);
            held.take(next);
            taken.push(deferred);
        }
        drop(held);
        self.room.notify_all();
        if taken.is_empty() {
            return;
        }
        match self.worker.upgrade() {
            Some(worker) => {
                for deferred in taken {
                    (deferred.hand)(&worker);
                }
            }
            // The worker is gone with its decoder: the releases go here.
            None => drop(taken),
        }
    }

    /// A release's let-go ended, handed over at `since`: [`ANSWER_HELD_MOST_NS`]'s count risen to
    /// the time its answer waited, where it is more.
    fn answer_held(&self, since: MonoTime) {
        let held = (self.now)().saturating_duration_since(since);
        let ns = u64::try_from(held.as_nanos()).unwrap_or(u64::MAX);
        let was = self.answer_held_most_ns.fetch_max(ns, Ordering::Relaxed);
        reims_vgpu_vulkan::answer::count_measure_by(ANSWER_HELD_MOST_NS, ns.saturating_sub(was));
    }

    /// `value`, with what of its views it may be the last hold of, `bytes`; `since`, a release's
    /// hand-over.
    fn leaving<T>(self: &Arc<Self>, bytes: u64, value: T, since: Option<MonoTime>) -> Leaving<T> {
        Leaving {
            value: Some(value),
            bytes,
            load: Arc::clone(self),
            since,
            teardown: None,
            aging: false,
            piece: false,
        }
    }
}

/// A value handed over, and its share of the load, which it leaves once the value is let go of,
/// a refused release's included; and, a release's, when it was handed over on ring 0; and, a
/// view's mapping's teardown's, its hand-over, the teardown timed as the value is let go of (the
/// module doc, "Teardowns timed"); and whether it is the age's, a piece or a teardown one handed
/// over, and a piece, whose let-go marks the teardowns it hands over the age's (the module doc,
/// "The age's pieces").
struct Leaving<T> {
    value: Option<T>,
    bytes: u64,
    load: Arc<Load>,
    since: Option<MonoTime>,
    teardown: Option<Teardown>,
    aging: bool,
    piece: bool,
}

/// A view's mapping's teardown's hand-over here (the module doc, "Teardowns timed").
struct Teardown {
    /// The view's runs.
    runs: u64,
    /// The platform's clock at the hand-over.
    at: MonoTime,
    /// The thread that handed it over: its handle, which holds its name, so no copy of the name is
    /// made.
    handing: Thread,
}

impl<T> Drop for Leaving<T> {
    fn drop(&mut self) {
        /// Leaves the load as it drops, after the value, or as a refused release unwinds.
        struct Leave<'a>(&'a Load, u64, Option<MonoTime>, bool);
        impl Drop for Leave<'_> {
            fn drop(&mut self) {
                if let Some(since) = self.2 {
                    self.0.answer_held(since);
                }
                self.0.leave(self.1, self.3);
            }
        }
        let _leave = Leave(&self.load, self.bytes, self.since, self.aging);
        let value = self.value.take();
        let Some(teardown) = self.teardown.take() else {
            let _aging = self.piece.then(Aging::enter);
            drop(value);
            return;
        };
        let start = (self.load.now)();
        drop(value);
        let took = (self.load.now)().saturating_duration_since(start);
        let waited = start.saturating_duration_since(teardown.at);
        torn_down(took, self.bytes, teardown.runs, &teardown.handing, waited);
    }
}

impl ViewsLetGo {
    /// The views' let-go worker, at most `most_jobs` jobs and `most_bytes` of views held, the
    /// age's pieces an eighth of that ([`piece_of`]), its releases' let-gos and the age's waits at
    /// the bound timed on `now`, the platform's clock: the decoder's at [`MOST_WAITING`] and
    /// [`MOST_BYTES`] (`GraphicsDecoder::new`), a test's at a smaller bound.
    pub(crate) fn bounded(most_jobs: usize, most_bytes: u64, now: Now) -> Self {
        let worker = Arc::new(Worker::new("reims-vgpu.graphics-views-let-go"));
        let load = Arc::new(Load {
            held: Mutex::new(Held::default()),
            room: Condvar::new(),
            most_kib: AtomicU64::new(0),
            answer_held_most_ns: AtomicU64::new(0),
            most_jobs,
            most_bytes,
            piece: piece_of(most_jobs, most_bytes),
            now,
            worker: Arc::downgrade(&worker),
        });
        ViewsLetGo { worker, load }
    }

    /// Lets a block's release's `value`, its views and what waits for them (its answer's hold),
    /// go here, under `key`, in a refusal scope, as object `id`'s release ([`Worker::drop_later`]),
    /// `bytes` the views it may be the last hold of: handed over at once where there is room and
    /// no release is deferred before it, else deferred, counted by the bound it met and logged at
    /// debug, and handed over in turn as jobs let go (the module doc, "The bound"). It never
    /// waits: ring 0's thread goes on.
    pub(crate) fn release_later<T: Send + 'static>(&self, key: u64, id: u64, bytes: u64, value: T) {
        let since = (self.load.now)();
        let mut held = self.load.held.lock();
        if !self.load.behind(&held, bytes) {
            held.take(bytes);
            let kib = Load::kib(&held);
            drop(held);
            self.load.rise(kib);
            (self.worker).drop_later(key, id, self.load.leaving(bytes, value, Some(since)));
            return;
        }
        let (code, bound) = match held.jobs >= self.load.most_jobs {
            true => (DEFERRED_JOBS, "jobs"),
            false => (DEFERRED_BYTES, "bytes"),
        };
        let (jobs, before) = (held.jobs, held.deferred.len());
        let load = Arc::clone(&self.load);
        let hand = Box::new(move |worker: &Worker| {
            worker.drop_later(key, id, load.leaving(bytes, value, Some(since)));
        });
        held.deferred.push_back(Deferred { bytes, hand });
        held.deferred_bytes = held.deferred_bytes.saturating_add(bytes);
        let kib = Load::kib(&held);
        drop(held);
        reims_vgpu_vulkan::answer::count_measure(code);
        self.load.rise(kib);
        log::debug!(
            target: TARGET,
            "the release of the block at {key:#x}, {bytes:#x} bytes of views, deferred at the \
             views' let-go worker's bound of {bound}, {jobs} jobs held and {before} releases \
             deferred before it, {kib} KiB in all: its answer waits for its let-go"
        );
    }

    /// Lets `value`, a piece of the age's of `views` views, go here, under `key`, in a refusal
    /// scope, as object `id`'s release ([`Worker::drop_later`]), `bytes` the views it may be the
    /// last hold of; the teardowns it hands over as it is let go of are the age's too: the age's
    /// look, on a thread of its own that holds no lock, which waits for its turn first (the module
    /// doc, "The age's pieces"). Never from a job of a worker's, which a let-go might wait for.
    pub(crate) fn drop_later<T: Send + 'static>(
        &self,
        key: u64,
        id: u64,
        (views, bytes): (usize, u64),
        value: T,
    ) {
        debug_assert!(
            !super::worker::in_job(),
            "a hand-over that may wait for the views' let-go worker, from a worker's job"
        );
        self.load.enter_piece(views, bytes);
        let mut leaving = self.load.leaving(bytes, value, None);
        (leaving.aging, leaving.piece) = (true, true);
        (self.worker).drop_later(key, id, leaving);
    }

    /// The most views and bytes of one piece of the age's: an eighth of the bound ([`piece_of`]).
    pub(crate) fn piece(&self) -> (usize, u64) {
        self.load.piece
    }

    /// Waits for the turn of the age's next piece, of [`Self::piece`] at most, before the age
    /// takes it out of the cache, so the views wait there meanwhile: the piece before it gone,
    /// and room at the bound for a whole piece (the module doc, "The age's pieces"). On the age's
    /// thread, holding no lock, as [`Self::drop_later`].
    pub(crate) fn age_turn(&self) {
        debug_assert!(
            !super::worker::in_job(),
            "a wait for the views' let-go worker, from a worker's job"
        );
        let mut held = self.load.held.lock();
        let (views, bytes) = self.load.piece;
        self.load.wait_turn(&mut held, views, bytes);
    }

    /// [`Self::drop_later`] of something that holds no view's bytes of its own, a buffer over a
    /// view at its destroy, on ring 0, or a view's import, on the surface worker: counted in the
    /// load, never waiting, bounded by the guest's objects and blocks (the module doc, "The
    /// bound").
    pub(crate) fn drop_later_unbounded<T: Send + 'static>(&self, key: u64, id: u64, value: T) {
        self.load.enter(0, false);
        (self.worker).drop_later(key, id, self.load.leaving(0, value, None));
    }

    /// [`Worker::drop_from_release`] here: a view's mapping of `bytes` over `runs` runs, whose
    /// last hold may go inside a release of the platform's or on this worker's own threads, where
    /// a wait could hold what makes the room: counted in the load, never waiting, bounded by the
    /// views live at once (the module doc, "The bound"), the age's where a piece of the age's
    /// hands it over as it is let go of ("The age's pieces"), never let go of where it is handed
    /// over, and its teardown timed, the thread that hands it over and when it does read here (the
    /// module doc, "Teardowns timed").
    pub(crate) fn drop_from_release<T: Send + 'static>(
        &self,
        key: u64,
        id: u64,
        (bytes, runs): (u64, u64),
        value: T,
    ) {
        let at = (self.load.now)();
        let handing = std::thread::current();
        let aging = AGING.get();
        self.load.enter(bytes, aging);
        let mut leaving = self.load.leaving(bytes, value, None);
        leaving.teardown = Some(Teardown { runs, at, handing });
        leaving.aging = aging;
        (self.worker).drop_from_release(key, id, leaving);
    }

    /// Waits until no job here waits or runs ([`Worker::flush`]): a release deferred is handed
    /// over before the last job that held its room lets go, so none is left.
    pub(crate) fn flush(&self) {
        self.worker.flush();
    }

    /// The worker (for the tests).
    #[cfg(test)]
    pub(crate) fn worker(&self) -> &Worker {
        &self.worker
    }

    /// The releases deferred now (for the tests).
    #[cfg(test)]
    pub(crate) fn deferred(&self) -> usize {
        self.load.held.lock().deferred.len()
    }

    /// The jobs handed over and not yet let go of, and their views' bytes, now (for the tests).
    #[cfg(test)]
    pub(crate) fn held(&self) -> (usize, u64) {
        let held = self.load.held.lock();
        (held.jobs, held.bytes)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::platform::counted;

    /// A clock a millisecond later at each read.
    fn ticks() -> Now {
        let at = Arc::new(AtomicU64::new(0));
        Arc::new(move || MonoTime::from_nanos(at.fetch_add(1_000_000, Ordering::Relaxed)))
    }

    /// Runs `hand` on a thread of its own: a receiver told once it returned.
    fn handed(hand: impl FnOnce() + Send + 'static) -> mpsc::Receiver<()> {
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("views-let-go-test".into())
            .spawn(move || {
                hand();
                let _ = tx.send(());
            })
            .expect("a test thread");
        rx
    }

    /// A release's answer's hold: tells its number as it goes.
    struct Told(u64, mpsc::Sender<u64>);

    impl Drop for Told {
        fn drop(&mut self) {
            let _ = self.1.send(self.0);
        }
    }

    /// The jobs, bytes and releases deferred the load holds.
    fn load(let_go: &ViewsLetGo) -> (usize, u64, usize, u64) {
        let held = let_go.load.held.lock();
        (
            held.jobs,
            held.bytes,
            held.deferred.len(),
            held.deferred_bytes,
        )
    }

    /// A release past the bound's jobs is deferred, and the caller goes on at once; its value,
    /// what holds its answer, is let go of once a job makes room, counted once, at the jobs'
    /// bound, with the time its answer waited; a mapping's teardown and a destroy's buffer,
    /// handed over meanwhile, wait for nothing
    #[test]
    fn a_release_past_the_bound_is_deferred_and_its_answer_held_until_room() {
        let let_go = ViewsLetGo::bounded(2, u64::MAX, ticks());
        let codes = [DEFERRED_JOBS, DEFERRED_BYTES, ANSWER_HELD_MOST_NS];
        let before = codes.map(counted);
        let_go.worker.hold();
        let_go.release_later(1, 1, 0, ());
        let_go.release_later(2, 2, 0, ());
        let (tx, answered) = mpsc::channel();
        let_go.release_later(3, 3, 0, Told(3, tx));
        assert_eq!(let_go.deferred(), 1, "the third is deferred");
        let_go.drop_from_release(4, 4, (1 << 20, 1), ());
        let_go.drop_later_unbounded(5, 5, ());
        assert_eq!(
            answered.try_recv(),
            Err(mpsc::TryRecvError::Empty),
            "its answer is held"
        );
        let_go.worker.release();
        assert_eq!(
            answered.recv_timeout(Duration::from_secs(10)),
            Ok(3),
            "let go of once room was made"
        );
        let_go.flush();
        let after = codes.map(counted);
        assert_eq!(
            (after[0] - before[0], after[1] - before[1]),
            (1, 0),
            "one deferred, at the jobs' bound"
        );
        assert!(after[2] > before[2], "the longest its answer was held");
        assert_eq!(load(&let_go), (0, 0, 0, 0), "every job left the load");
    }

    /// Views past the cap's bytes are deferred, counted at the bytes' bound; one view of more
    /// than the cap alone is taken where nothing else is held
    #[test]
    fn views_past_the_cap_are_deferred_and_one_past_it_alone_is_taken() {
        let let_go = ViewsLetGo::bounded(100, 1000, ticks());
        let before = [DEFERRED_JOBS, DEFERRED_BYTES].map(counted);
        let_go.worker.hold();
        let_go.release_later(1, 1, 5000, ());
        assert_eq!(let_go.deferred(), 0, "taken at once, nothing else held");
        let_go.release_later(2, 2, 1, ());
        assert_eq!(let_go.deferred(), 1, "a byte more is deferred");
        let_go.worker.release();
        let_go.flush();
        let after = [DEFERRED_JOBS, DEFERRED_BYTES].map(counted);
        assert_eq!(
            (after[0] - before[0], after[1] - before[1]),
            (0, 1),
            "one deferred, at the bytes' bound"
        );
        assert_eq!(load(&let_go), (0, 0, 0, 0), "every job left the load");
    }

    /// Past the bound of [`MOST_WAITING`] jobs and [`MOST_BYTES`], releases are deferred, their
    /// caller going on at once, while teardowns and destroys keep coming and wait for nothing;
    /// once the jobs run every release deferred is let go of, and the gauges count the releases
    /// deferred and the peak held, the deferred releases' bytes and the teardowns past the bound
    /// included
    #[test]
    fn past_the_bound_releases_are_deferred_and_teardowns_still_go() {
        const DEFERRED: u64 = 3;
        const TEARDOWNS: u64 = 2 * MOST_WAITING as u64;
        const CODES: [&str; 3] = [DEFERRED_JOBS, HELD_MOST_KIB, DEFERRED_BYTES];
        let let_go = ViewsLetGo::bounded(MOST_WAITING, MOST_BYTES, ticks());
        let before = CODES.map(counted);
        let_go.worker.hold();
        // The cap's bytes in four releases, then the jobs' bound in releases of no bytes.
        for key in 0..4 {
            let_go.release_later(key, key, MOST_BYTES / 4, ());
        }
        for key in 4..MOST_WAITING as u64 {
            let_go.release_later(key, key, 0, ());
        }
        let (tx, answered) = mpsc::channel();
        for i in 0..DEFERRED {
            let_go.release_later(1000 + i, 1000 + i, 1 << 20, Told(i, tx.clone()));
        }
        assert_eq!(let_go.deferred(), DEFERRED as usize, "each past the bound");
        for i in 0..TEARDOWNS {
            let_go.drop_from_release(u64::MAX, i, (1 << 20, 1), ());
            let_go.drop_later_unbounded(2000 + i, 2000 + i, ());
        }
        assert_eq!(
            answered.try_recv(),
            Err(mpsc::TryRecvError::Empty),
            "the deferred releases' answers are held"
        );
        let_go.worker.release();
        let mut gone: Vec<u64> = (0..DEFERRED)
            .map(|_| {
                (answered.recv_timeout(Duration::from_secs(10))).expect("room was made for each")
            })
            .collect();
        gone.sort_unstable();
        assert_eq!(gone, (0..DEFERRED).collect::<Vec<_>>());
        let_go.flush();
        let after = CODES.map(counted);
        assert_eq!(
            (after[0] - before[0], after[2] - before[2]),
            (DEFERRED, 0),
            "each release deferred, at the jobs' bound"
        );
        assert_eq!(
            after[1] - before[1],
            (MOST_BYTES + ((DEFERRED + TEARDOWNS) << 20)) / 1024,
            "the peak, the deferred releases and the teardowns past the bound included"
        );
        assert_eq!(load(&let_go), (0, 0, 0, 0), "every job left the load");
    }

    /// The age's look past the bound waits on its own thread, behind the releases deferred
    /// before it, until a job makes room, counted once, at the jobs' bound
    #[test]
    fn the_age_past_the_bound_waits_behind_the_deferred_releases() {
        let let_go = Arc::new(ViewsLetGo::bounded(1, u64::MAX, ticks()));
        let before = [BOUND_WAITS_JOBS, BOUND_WAITS_BYTES, DEFERRED_JOBS].map(counted);
        let_go.worker.hold();
        let_go.release_later(1, 1, 0, ());
        let_go.release_later(2, 2, 0, ());
        let age = Arc::clone(&let_go);
        let done = handed(move || age.drop_later(9, 0, (0, 0), ()));
        // Its wait is counted as it begins: a busy host may run its thread late.
        let begun = Instant::now();
        while counted(BOUND_WAITS_JOBS) == before[0] {
            assert!(begun.elapsed() < Duration::from_secs(30), "the age waits");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            done.try_recv(),
            Err(mpsc::TryRecvError::Empty),
            "the age waits"
        );
        let_go.worker.release();
        done.recv_timeout(Duration::from_secs(10))
            .expect("room was made");
        let_go.flush();
        let after = [BOUND_WAITS_JOBS, BOUND_WAITS_BYTES, DEFERRED_JOBS].map(counted);
        assert_eq!(
            (
                after[0] - before[0],
                after[1] - before[1],
                after[2] - before[2]
            ),
            (1, 0, 1),
            "the release deferred, and the age's wait, at the jobs' bound"
        );
        assert_eq!(load(&let_go), (0, 0, 0, 0), "every job left the load");
    }

    /// A piece of the age's is the age's load with the teardowns its let-go hands over, and the
    /// age's next turn waits until all of them are gone, a wait of its own pace that no bound's
    /// count takes; a release handed over meanwhile is taken at once, its answer let go
    #[test]
    fn the_age_s_next_turn_waits_for_the_teardowns_its_piece_handed_over() {
        /// A teardown that waits for its gate as it is let go of.
        struct Gated(mpsc::Receiver<()>);
        impl Drop for Gated {
            fn drop(&mut self) {
                let _ = self.0.recv_timeout(Duration::from_secs(10));
            }
        }
        /// A piece of three views, each its view's last hold: its let-go hands their teardowns
        /// over, the first gated.
        struct Piece(Arc<ViewsLetGo>, Option<mpsc::Receiver<()>>);
        impl Drop for Piece {
            fn drop(&mut self) {
                if let Some(gate) = self.1.take() {
                    self.0.drop_from_release(u64::MAX, 0, (1, 1), Gated(gate));
                }
                self.0.drop_from_release(u64::MAX, 1, (1, 1), ());
                self.0.drop_from_release(u64::MAX, 2, (1, 1), ());
            }
        }
        const CODES: [&str; 4] = [
            BOUND_WAITS_JOBS,
            BOUND_WAITS_BYTES,
            DEFERRED_JOBS,
            DEFERRED_BYTES,
        ];
        let let_go = Arc::new(ViewsLetGo::bounded(MOST_WAITING, u64::MAX, ticks()));
        let before = CODES.map(counted);
        let (open, gate) = mpsc::channel();
        let piece = Piece(Arc::clone(&let_go), Some(gate));
        let_go.drop_later(u64::MAX - 1, 0, (3, 3), piece);
        let age = Arc::clone(&let_go);
        let turn = handed(move || age.age_turn());
        assert_eq!(
            turn.recv_timeout(Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout),
            "the age waits for its piece's teardowns"
        );
        let aging = || let_go.load.held.lock().aging;
        for _ in 0..10_000 {
            if aging() == 3 {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(aging(), 3, "the piece's three teardowns, the age's");
        let (tx, answered) = mpsc::channel();
        let_go.release_later(9, 9, 1, Told(9, tx));
        assert_eq!(let_go.deferred(), 0, "the release is taken at once");
        assert_eq!(
            answered.recv_timeout(Duration::from_secs(10)),
            Ok(9),
            "and let go of while the age's teardowns wait"
        );
        assert_eq!(
            turn.recv_timeout(Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout),
            "the age still waits"
        );
        open.send(()).expect("the gate");
        (turn.recv_timeout(Duration::from_secs(10))).expect("its turn came");
        let_go.flush();
        let rose: Vec<u64> = (CODES.map(counted).iter().zip(before))
            .map(|(after, before)| after - before)
            .collect();
        assert_eq!(rose, [0, 0, 0, 0], "no bound's wait or deferral counted");
        assert_eq!(load(&let_go), (0, 0, 0, 0), "every job left the load");
        assert_eq!(let_go.load.held.lock().aging, 0, "the age's too");
    }

    /// A piece of the age's is an eighth of the worker's bound, in views of its jobs and in bytes,
    /// one view and one byte at least: 32 views of 128 MiB at the decoder's bound
    #[test]
    fn the_age_s_piece_is_an_eighth_of_the_bound() {
        let piece =
            |most_jobs, most_bytes| ViewsLetGo::bounded(most_jobs, most_bytes, ticks()).piece();
        assert_eq!(
            piece(MOST_WAITING, MOST_BYTES),
            (32, 128 << 20),
            "the decoder's"
        );
        assert_eq!(piece(16, 16 << 14), (2, 2 << 14));
        assert_eq!(piece(7, 7), (1, 1), "one view and one byte at least");
    }

    /// A value that moves its clock on by its nanoseconds as it is let go of: a teardown that
    /// takes that long.
    struct Takes(Arc<AtomicU64>, u64);

    impl Drop for Takes {
        fn drop(&mut self) {
            self.0.fetch_add(self.1, Ordering::Relaxed);
        }
    }

    /// A view's mapping's teardown is timed as it is let go of here: the counts carry the
    /// teardowns, their nanoseconds in all and the longest, with its view's bytes and runs, which
    /// a longer teardown of fewer bytes sets lower, and a shorter one of more leaves as they are
    #[test]
    fn a_teardown_is_timed_and_the_longest_carries_its_bytes_and_runs() {
        const MS: u64 = 1_000_000;
        let at = Arc::new(AtomicU64::new(0));
        let clock = Arc::clone(&at);
        let now: Now = Arc::new(move || MonoTime::from_nanos(clock.load(Ordering::Relaxed)));
        let let_go = ViewsLetGo::bounded(100, u64::MAX, now);
        let before = [TEARDOWNS, TEARDOWN_NS].map(counted);
        let codes = [
            TEARDOWN_NS_MOST,
            TEARDOWN_NS_MOST_BYTES,
            TEARDOWN_NS_MOST_RUNS,
        ];
        let longest = || codes.map(counted);
        let mut seen = Vec::new();
        for (ms, bytes, runs) in [(5, 1 << 20, 256), (9, 0x1000, 1), (2, 0x2232_8000, 79_248)] {
            let took = Takes(Arc::clone(&at), ms * MS);
            let_go.drop_from_release(u64::MAX, 0, (bytes, runs), took);
            let_go.flush();
            seen.push(longest());
        }
        assert_eq!(
            seen,
            [
                [5 * MS, 1 << 20, 256],
                [9 * MS, 0x1000, 1],
                [9 * MS, 0x1000, 1]
            ],
            "the longest so far, its bytes and runs falling with a longer one of fewer"
        );
        let after = [TEARDOWNS, TEARDOWN_NS].map(counted);
        assert_eq!(
            (after[0] - before[0], after[1] - before[1]),
            (3, 16 * MS),
            "each teardown, and their time in all"
        );
        assert_eq!(load(&let_go), (0, 0, 0, 0), "every job left the load");
    }

    /// A teardown of [`LONG_TEARDOWN`] or more writes its line at debug with the thread that
    /// handed the view's mapping over and the microseconds from that hand-over to the teardown's
    /// begin, on the platform's clock, beside its time, bytes and runs, so a walk tells a
    /// teardown handed over late, inside a release of the platform's, from one that waited here;
    /// an unnamed thread is named so, and a shorter teardown writes no line
    #[test]
    fn a_long_teardown_s_line_names_its_hand_over_thread_and_the_wait_to_its_begin() {
        const MS: u64 = 1_000_000;
        // On an RTX 3090 a view of 0x22328000 bytes over 83,597 runs was torn down in 115.6 ms,
        // its teardown begun 206 ms after its view was let go of.
        const VIEW: (u64, u64) = (0x2232_8000, 83_597);
        let at = Arc::new(AtomicU64::new(0));
        let clock = Arc::clone(&at);
        let now: Now = Arc::new(move || MonoTime::from_nanos(clock.load(Ordering::Relaxed)));
        let let_go = Arc::new(ViewsLetGo::bounded(100, u64::MAX, now));
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
        let mut lines = Vec::new();
        for (named, waited, took) in [(true, 206, 115), (false, 3, 20), (true, 1, 19)] {
            let_go.worker.hold();
            let handing = Arc::clone(&let_go);
            let teardown = Takes(Arc::clone(&at), took * MS);
            let hand = move || handing.drop_from_release(u64::MAX, 0, VIEW, teardown);
            let spawned = match named {
                true => handed(hand),
                false => {
                    let (tx, rx) = mpsc::channel();
                    (std::thread::Builder::new())
                        .spawn(move || {
                            hand();
                            let _ = tx.send(());
                        })
                        .expect("an unnamed test thread");
                    rx
                }
            };
            (spawned.recv_timeout(Duration::from_secs(10))).expect("handed over");
            at.fetch_add(waited * MS, Ordering::Relaxed);
            let_go.worker.release();
            let_go.flush();
            lines.extend(
                (logs.take().into_iter())
                    .filter(|(_, target, message)| target == TARGET && message.contains("torn"))
                    .map(|(level, _, message)| (level, message)),
            );
        }
        let line = |took: u64, on: &str, waited: u64| {
            format!(
                "a view's mapping torn down on the views' let-go worker in {took} us: 0x22328000 \
                 bytes, 83597 runs, handed over on {on} {waited} us before it began"
            )
        };
        assert_eq!(
            lines,
            [
                (
                    log::Level::Debug,
                    line(115_000, "views-let-go-test", 206_000)
                ),
                (log::Level::Debug, line(20_000, "unnamed", 3_000)),
            ],
            "the long teardowns' lines, with their hand-over threads and waits"
        );
        assert_eq!(load(&let_go), (0, 0, 0, 0), "every job left the load");
    }

    /// The gauge's count is the most KiB of views held at once, however many come after
    #[test]
    fn the_gauge_counts_the_most_kib_of_views_held_at_once() {
        let let_go = ViewsLetGo::bounded(100, u64::MAX, ticks());
        let before = counted(HELD_MOST_KIB);
        let_go.worker.hold();
        for key in 0..3 {
            let_go.release_later(key, key, 1 << 20, ());
        }
        let_go.worker.release();
        let_go.flush();
        let_go.release_later(9, 9, 1 << 20, ());
        let_go.release_later(10, 10, 1 << 19, ());
        let_go.flush();
        assert_eq!(counted(HELD_MOST_KIB) - before, 3 << 10);
    }
}
