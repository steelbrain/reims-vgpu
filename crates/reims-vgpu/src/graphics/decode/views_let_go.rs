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
//! the last hold of (what their mappings and imports keep). A hand-over that would pass either, a
//! block's release on ring 0's thread or the age's look on its own ([`ViewsLetGo::drop_later`]),
//! waits there for room, counted by the bound it met, the jobs' where they are all taken, else the
//! bytes' ([`BOUND_WAITS_JOBS`], [`BOUND_WAITS_BYTES`]), with the time it waited
//! ([`BOUND_WAIT_NS`]); a job of more bytes than the cap alone is taken where nothing else is held.
//! Two kinds never wait, bounded instead by where they come from, and are counted in the load, so
//! the next release waits behind them and the gauge ([`HELD_MOST_KIB`]) shows the real peak:
//! - A view's mapping's teardown ([`ViewsLetGo::drop_from_release`]), its view's bytes, handed
//!   over where the view's last hold goes, inside a release of the platform's or on this worker's
//!   own threads, where a wait could hold what makes the room. One a view: a block holds one view
//!   at most, of the kext's 16,384 blocks (`kRgfxMaxBlocks`, `guest/kext/src/RgfxBlockTable.hpp`),
//!   and the cache [`CACHED_VIEWS`] (32) more; on Linux the views' mappings, a mapping a run at
//!   least, also stay within their budget, `vm.max_map_count` less its reserve of 16,384
//!   (`os::linux::budget::RESERVE`), 49,146 at the kernel's default `vm.max_map_count` of 65,530.
//! - A buffer's drop at its destroy, on ring 0, and the import of a view made by its runs, on the
//!   surface worker ([`ViewsLetGo::drop_later_unbounded`]), none of a view's bytes of its own (a
//!   buffer that is its view's last hold hands its view's mapping over as a teardown). A buffer is
//!   one of the guest's live objects, which nothing on the host caps (a context's object ids span
//!   2^40, `RGFX_CONTEXT_OBJ_ID_SHIFT`); an import is one a block, 16,384 at most.
//!
//! **Order.** A view handed over here is out of everything a block takes a view from, before the
//! hand-over and under the views' lock: a released block's out of the blocks' views and its known
//! import forgotten (`SurfaceViews::released`), an evicted or aged one out of the cache
//! (`SurfaceViews::cache_view`, `SurfaceViews::age`); and a block takes a cached view only under
//! that lock (`SurfaceViews::private_view`'s `take_cached`). So a new view of the same pages is
//! never the one being let go of: a block over them takes a view the cache still keeps, or maps
//! and imports one of its own beside the old one, which no pin resolves in. A release's answer
//! still waits for its let-go: the release hands over its answer's hold with it, and the kext
//! hands nothing the release holds back before the answer (`guest/kext/src/RgfxReleaseTable.hpp`),
//! so a `SURFACE_PAGES` of the same block still comes after the let-go. What changed: a
//! `SURFACE_PAGES` of another block no longer waits for a thread behind let-gos, so a new view of
//! pages an old view waiting to go maps may be mapped beside it for a while, as views of other
//! blocks always could be. That overlap is within the bound, 1 GiB of views waiting, and on
//! Linux within the views' budget, which counts every mapping live, those waiting to go included:
//! a view that would pass its headroom is mapped through dma-bufs instead
//! (`SurfaceViews::make_room_for`, `os::linux::budget`).
//!
//! [`CACHED_VIEWS`]: super::surface_pages::CACHED_VIEWS

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use reims_vgpu_vulkan::core::sync::{Condvar, Mutex};

use super::surface_cache::Now;
use super::worker::Worker;

/// The most jobs that wait or run at once, past which a release's hand-over waits for room: the
/// views worker's bound (`VIEWS_WAITING`).
pub(crate) const MOST_WAITING: usize = 256;

/// The most bytes of guest pages the views the jobs may be the last hold of map at once, past
/// which a release's hand-over waits for room: what the cache of views keeps at most
/// ([`super::surface_pages::CACHED_BYTES`]), so views waiting to go never hold more than the
/// cache could keep.
pub(crate) const MOST_BYTES: u64 = super::surface_pages::CACHED_BYTES;

/// The code whose count is the most KiB of views held here at once, the teardowns' that pass the
/// bound included (the module doc, "The bound"; no degradation).
pub(crate) const HELD_MOST_KIB: &str = "views-let-go-held-most-kib";

/// The code of a hand-over that waited for room at the bound of [`MOST_WAITING`] jobs, every one
/// taken as it came (no degradation).
pub(crate) const BOUND_WAITS_JOBS: &str = "views-let-go-bound-waits-jobs";

/// The code of a hand-over that waited for room at the bound of [`MOST_BYTES`], the jobs' not met
/// as it came: its views' bytes beside those held would pass it (no degradation).
pub(crate) const BOUND_WAITS_BYTES: &str = "views-let-go-bound-waits-bytes";

/// The code whose count is the nanoseconds the hand-overs counted in [`BOUND_WAITS_JOBS`] and
/// [`BOUND_WAITS_BYTES`] waited (no degradation).
pub(crate) const BOUND_WAIT_NS: &str = "views-let-go-bound-wait-ns";

/// The views' let-go worker, its bound and its load (the module doc).
pub(crate) struct ViewsLetGo {
    worker: Worker,
    load: Arc<Load>,
}

/// What the jobs here hold, and the bound.
struct Load {
    held: Mutex<Held>,
    /// Signalled as a job lets go.
    room: Condvar,
    /// The most KiB held at once so far, which [`HELD_MOST_KIB`]'s count rises to.
    most_kib: AtomicU64,
    most_jobs: usize,
    most_bytes: u64,
    /// The platform's clock, which times a wait at the bound.
    now: Now,
}

/// The jobs handed over and not yet let go of, and their views' bytes.
#[derive(Default)]
struct Held {
    jobs: usize,
    bytes: u64,
}

impl Load {
    /// One job of `bytes` taken into the load, once there is room for it where `wait`; a wait
    /// counted by the bound it met as it came, the jobs' where they are all taken, else the
    /// bytes', with its time, and logged at debug.
    fn enter(&self, bytes: u64, wait: bool) {
        let mut held = self.held.lock();
        if wait && self.full(&held, bytes) {
            let (code, bound) = match held.jobs >= self.most_jobs {
                true => (BOUND_WAITS_JOBS, "jobs"),
                false => (BOUND_WAITS_BYTES, "bytes"),
            };
            reims_vgpu_vulkan::answer::count_kind(code);
            let (jobs, kib) = (held.jobs, held.bytes.div_ceil(1024));
            let start = (self.now)();
            while self.full(&held, bytes) {
                self.room.wait(&mut held);
            }
            let waited = (self.now)().saturating_duration_since(start);
            let ns = u64::try_from(waited.as_nanos()).unwrap_or(u64::MAX);
            reims_vgpu_vulkan::answer::count_kind_by(BOUND_WAIT_NS, ns);
            log::debug!(
                target: "reims_vgpu::graphics",
                "a hand-over of {bytes:#x} bytes of views to the views' let-go worker waited {} us \
                 at its bound of {bound}, {jobs} jobs and {kib} KiB held",
                waited.as_micros()
            );
        }
        held.jobs += 1;
        held.bytes = held.bytes.saturating_add(bytes);
        let kib = held.bytes.div_ceil(1024);
        drop(held);
        let was = self.most_kib.fetch_max(kib, Ordering::Relaxed);
        reims_vgpu_vulkan::answer::count_kind_by(HELD_MOST_KIB, kib.saturating_sub(was));
    }

    /// Whether a job of `bytes` would pass the bound: as many jobs as it takes, or more bytes than
    /// the cap beside what is held, where anything is.
    fn full(&self, held: &Held, bytes: u64) -> bool {
        held.jobs >= self.most_jobs
            || (held.bytes != 0 && held.bytes.saturating_add(bytes) > self.most_bytes)
    }

    /// One job of `bytes` let go of.
    fn leave(&self, bytes: u64) {
        let mut held = self.held.lock();
        held.jobs = held.jobs.saturating_sub(1);
        held.bytes = held.bytes.saturating_sub(bytes);
        drop(held);
        self.room.notify_all();
    }
}

/// A value handed over, and its share of the load, which it leaves once the value is let go of,
/// a refused release's included.
struct Leaving<T> {
    value: Option<T>,
    bytes: u64,
    load: Arc<Load>,
}

impl<T> Drop for Leaving<T> {
    fn drop(&mut self) {
        /// Leaves the load as it drops, after the value, or as a refused release unwinds.
        struct Leave<'a>(&'a Load, u64);
        impl Drop for Leave<'_> {
            fn drop(&mut self) {
                self.0.leave(self.1);
            }
        }
        let _leave = Leave(&self.load, self.bytes);
        drop(self.value.take());
    }
}

impl ViewsLetGo {
    /// The views' let-go worker, at most [`MOST_WAITING`] jobs and [`MOST_BYTES`] of views held,
    /// its waits at the bound timed on `now`, the platform's clock.
    pub(crate) fn new(now: Now) -> Self {
        Self::bounded(MOST_WAITING, MOST_BYTES, now)
    }

    /// The views' let-go worker, at most `most_jobs` jobs and `most_bytes` of views held.
    fn bounded(most_jobs: usize, most_bytes: u64, now: Now) -> Self {
        ViewsLetGo {
            worker: Worker::new("reims-vgpu.graphics-views-let-go"),
            load: Arc::new(Load {
                held: Mutex::new(Held::default()),
                room: Condvar::new(),
                most_kib: AtomicU64::new(0),
                most_jobs,
                most_bytes,
                now,
            }),
        }
    }

    /// `value`, with what of its views it may be the last hold of, `bytes`.
    fn leaving<T>(&self, bytes: u64, value: T) -> Leaving<T> {
        Leaving {
            value: Some(value),
            bytes,
            load: Arc::clone(&self.load),
        }
    }

    /// Lets `value` go here, under `key`, in a refusal scope, as object `id`'s release
    /// ([`Worker::drop_later`]), `bytes` the views it may be the last hold of: a block's release
    /// or the age's, on a thread that may wait, which waits for room past the bound (the module
    /// doc). Never from a job of a worker's, which a let-go might wait for.
    pub(crate) fn drop_later<T: Send + 'static>(&self, key: u64, id: u64, bytes: u64, value: T) {
        debug_assert!(
            !super::worker::in_job(),
            "a hand-over that may wait for the views' let-go worker, from a worker's job"
        );
        self.load.enter(bytes, true);
        self.worker.drop_later(key, id, self.leaving(bytes, value));
    }

    /// [`Self::drop_later`] of something that holds no view's bytes of its own, a buffer over a
    /// view at its destroy, on ring 0, or a view's import, on the surface worker: counted in the
    /// load, never waiting, bounded by the guest's objects and blocks (the module doc, "The
    /// bound").
    pub(crate) fn drop_later_unbounded<T: Send + 'static>(&self, key: u64, id: u64, value: T) {
        self.load.enter(0, false);
        self.worker.drop_later(key, id, self.leaving(0, value));
    }

    /// [`Worker::drop_from_release`] here: a view's mapping of `bytes`, whose last hold may go
    /// inside a release of the platform's or on this worker's own threads, where a wait could
    /// hold what makes the room: counted in the load, never waiting, bounded by the views live at
    /// once (the module doc, "The bound"), and never let go of where it is handed over.
    pub(crate) fn drop_from_release<T: Send + 'static>(
        &self,
        key: u64,
        id: u64,
        bytes: u64,
        value: T,
    ) {
        self.load.enter(bytes, false);
        self.worker
            .drop_from_release(key, id, self.leaving(bytes, value));
    }

    /// Waits until no job here waits or runs ([`Worker::flush`]).
    pub(crate) fn flush(&self) {
        self.worker.flush();
    }

    /// The worker (for the tests).
    #[cfg(test)]
    pub(crate) fn worker(&self) -> &Worker {
        &self.worker
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use reims_vgpu_vulkan::core::platform::os::MonoTime;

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

    /// A release's hand-over past the bound's jobs waits on its own thread until a job is let go
    /// of, counted once, at the jobs' bound; a mapping's teardown and a destroy's buffer, handed
    /// over meanwhile, wait for nothing
    #[test]
    fn a_release_past_the_bound_waits_for_room_and_is_counted() {
        let let_go = Arc::new(ViewsLetGo::bounded(2, u64::MAX, ticks()));
        let waits = [BOUND_WAITS_JOBS, BOUND_WAITS_BYTES].map(counted);
        let_go.worker.hold();
        let_go.drop_later(1, 1, 0, ());
        let_go.drop_later(2, 2, 0, ());
        let third = Arc::clone(&let_go);
        let done = handed(move || third.drop_later(3, 3, 0, ()));
        assert_eq!(
            done.recv_timeout(Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout),
            "the third waits for room"
        );
        let_go.drop_from_release(4, 4, 1 << 20, ());
        let_go.drop_later_unbounded(5, 5, ());
        let_go.worker.release();
        done.recv_timeout(Duration::from_secs(10))
            .expect("room was made");
        let_go.flush();
        let after = [BOUND_WAITS_JOBS, BOUND_WAITS_BYTES].map(counted);
        assert_eq!(
            (after[0] - waits[0], after[1] - waits[1]),
            (1, 0),
            "one wait counted, at the jobs' bound"
        );
        let held = let_go.load.held.lock();
        assert_eq!((held.jobs, held.bytes), (0, 0), "every job left the load");
    }

    /// Views past the cap's bytes wait for room, counted at the bytes' bound; one view of more
    /// than the cap alone is taken where nothing else is held
    #[test]
    fn views_past_the_cap_wait_and_one_past_it_alone_is_taken() {
        let let_go = Arc::new(ViewsLetGo::bounded(100, 1000, ticks()));
        let waits = [BOUND_WAITS_JOBS, BOUND_WAITS_BYTES].map(counted);
        let_go.worker.hold();
        let alone = Arc::clone(&let_go);
        handed(move || alone.drop_later(1, 1, 5000, ()))
            .recv_timeout(Duration::from_secs(10))
            .expect("taken at once, nothing else held");
        let second = Arc::clone(&let_go);
        let done = handed(move || second.drop_later(2, 2, 1, ()));
        assert_eq!(
            done.recv_timeout(Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout),
            "a byte more waits"
        );
        let_go.worker.release();
        done.recv_timeout(Duration::from_secs(10))
            .expect("room was made");
        let_go.flush();
        let after = [BOUND_WAITS_JOBS, BOUND_WAITS_BYTES].map(counted);
        assert_eq!(
            (after[0] - waits[0], after[1] - waits[1]),
            (0, 1),
            "one wait counted, at the bytes' bound"
        );
    }

    /// Past the bound of [`MOST_WAITING`] jobs and [`MOST_BYTES`], releases wait on their own
    /// threads while teardowns and destroys keep coming and wait for nothing; once the jobs run
    /// every release waiting is taken, and the gauges count the waits, their time, and the peak
    /// held, the teardowns past the bound included
    #[test]
    fn past_the_bound_releases_wait_and_teardowns_do_not() {
        const WAITERS: u64 = 3;
        const TEARDOWNS: u64 = 2 * MOST_WAITING as u64;
        const CODES: [&str; 4] = [
            BOUND_WAITS_JOBS,
            BOUND_WAIT_NS,
            HELD_MOST_KIB,
            BOUND_WAITS_BYTES,
        ];
        let let_go = Arc::new(ViewsLetGo::new(ticks()));
        let before = CODES.map(counted);
        let_go.worker.hold();
        // The cap's bytes in four releases, then the jobs' bound in releases of no bytes.
        for key in 0..4 {
            let_go.drop_later(key, key, MOST_BYTES / 4, ());
        }
        for key in 4..MOST_WAITING as u64 {
            let_go.drop_later(key, key, 0, ());
        }
        let waiting: Vec<_> = (0..WAITERS)
            .map(|i| {
                let release = Arc::clone(&let_go);
                handed(move || release.drop_later(1000 + i, 1000 + i, 1 << 20, ()))
            })
            .collect();
        // At most 10 s for the releases' threads to reach the bound.
        for _ in 0..10_000 {
            if counted(BOUND_WAITS_JOBS) - before[0] >= WAITERS {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            counted(BOUND_WAITS_JOBS) - before[0],
            WAITERS,
            "the releases reach the bound"
        );
        let more = Arc::clone(&let_go);
        handed(move || {
            for i in 0..TEARDOWNS {
                more.drop_from_release(u64::MAX, i, 1 << 20, ());
                more.drop_later_unbounded(2000 + i, 2000 + i, ());
            }
        })
        .recv_timeout(Duration::from_secs(10))
        .expect("teardowns and destroys wait for nothing");
        for done in &waiting {
            assert_eq!(
                done.recv_timeout(Duration::from_millis(50)),
                Err(mpsc::RecvTimeoutError::Timeout),
                "the releases still wait"
            );
        }
        let_go.worker.release();
        for done in waiting {
            done.recv_timeout(Duration::from_secs(10))
                .expect("room was made for each");
        }
        let_go.flush();
        let after = CODES.map(counted);
        assert_eq!(
            (after[0] - before[0], after[3] - before[3]),
            (WAITERS, 0),
            "each release that waited, at the jobs' bound, all taken as they came"
        );
        assert!(after[1] > before[1], "their time");
        assert_eq!(
            after[2] - before[2],
            (MOST_BYTES + (TEARDOWNS << 20)) / 1024,
            "the peak, the teardowns past the bound included"
        );
        let held = let_go.load.held.lock();
        assert_eq!((held.jobs, held.bytes), (0, 0), "every job left the load");
    }

    /// The gauge's count is the most KiB of views held at once, however many come after
    #[test]
    fn the_gauge_counts_the_most_kib_of_views_held_at_once() {
        let let_go = ViewsLetGo::bounded(100, u64::MAX, ticks());
        let before = counted(HELD_MOST_KIB);
        let_go.worker.hold();
        for key in 0..3 {
            let_go.drop_later(key, key, 1 << 20, ());
        }
        let_go.worker.release();
        let_go.flush();
        let_go.drop_later(9, 9, 1 << 20, ());
        let_go.drop_later(10, 10, 1 << 19, ());
        let_go.flush();
        assert_eq!(counted(HELD_MOST_KIB) - before, 3 << 10);
    }
}
