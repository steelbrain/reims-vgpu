//! The host's copies so far in the host's log: a line at debug at most every [`PERIOD`], written
//! only where a figure changed since the line before, so a reader attributes the copies to the
//! windows of its own steps by the lines' times: the copies of a window are the difference of the
//! lines on either side of its edges. A diagnostic: which lines the host writes is free under the
//! contract, and the line knows nothing of the guest's windows.
//!
//! - **rt's over-copies**: the rt platform's copies between a texture over a buffer and its image
//!   of its own, and their bytes, those over an imported block, and each cause's
//!   (`rt-over-copies`, `rt-over-copy-bytes`, `rt-over-copies-imported`,
//!   `rt-over-copies-host-memory`, ..., as the counts lines name them,
//!   `reims_vgpu_vulkan::rt_platform::device::over_copy_counts_now`): the totals of the process's
//!   device so far, read from rt's counters, those still 0 left out.
//! - **The IOSurface device caches'**: the caches made, their fills and the bytes those moved,
//!   and their downloads and the bytes those moved, as the caches count them
//!   (`decode::surface_cache::CacheCounts`), summed over the decoders that live ([`watch`]).
//! - **The `Managed` textures of two copies'**: the regions uploaded from their CPU copies to
//!   their GPU copies (`TEXTURE_REPLACE_REGION`), and the read-backs of their GPU copies (each
//!   level and slice a synchronize copies to the CPU copy, and each blit of one to a buffer, which
//!   a guest's `getBytes:` on a GPU that shares the CPU's memory is and an app's own may be), with
//!   the bytes of the texels moved ([`managed_upload`], [`managed_read_back`]). On a GPU that
//!   shares the CPU's memory these are what a texture asked to be two copies costs, where one over
//!   its CPU copy costs rt's over-copies. Then the textures made and those that live, with the
//!   bytes their CPU copies take ([`two_copies`]).
//! - **The asks of a `Managed` texture's place** (`MANAGED_TEXTURE_PLACE`): how many the guest
//!   sent, and the longest from the host's take of one from ring 0 to its answer
//!   ([`place_asked`]). The guest's own wait is longer by its ring's way to the host and back, and
//!   by the messages before it on the ring.
//! - **A line** is `copies so far: rt <code> <n>, ...; IOSurface device caches: M made, F fills of
//!   B bytes, D downloads of E bytes; Managed textures of two copies: U uploads of V bytes, R
//!   read-backs of W bytes, N made of X bytes, L live of Y bytes; Managed textures' places: A
//!   asked, the longest answered in Z us` ([`line()`]), `rt none` where rt counted none.
//! - **Asked for by name**: [`start`] starts the line's thread only where `REIMS_VGPU_LOG` names
//!   the target itself at debug as the first decoder is made
//!   (`reims_vgpu_vulkan::core::logging::names`), as `decode::work` does. Off, nothing runs and
//!   nothing is counted for it: the figures are the counts' own, read each [`PERIOD`] (the caches'
//!   under their lock), and the `Managed` textures' are counted only while it is on.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::time::Duration;

use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::os::clock::{Clock as _, Deadline};
use reims_vgpu_vulkan::core::sync::Mutex;

/// The log target of the lines, at debug, which the filter names to start them ([`start`]).
pub(crate) const TARGET: &str = "reims_vgpu::copy_counts";

/// How often the thread reads the figures, and writes a line where one changed.
pub(crate) const PERIOD: Duration = Duration::from_secs(1);

/// The IOSurface device caches' figures a line carries, as their counts keep them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CacheFigures {
    pub(crate) made: u64,
    pub(crate) fills: u64,
    pub(crate) filled_bytes: u64,
    pub(crate) downloads: u64,
    pub(crate) downloaded_bytes: u64,
}

impl CacheFigures {
    fn add(&mut self, other: CacheFigures) {
        self.made += other.made;
        self.fills += other.fills;
        self.filled_bytes += other.filled_bytes;
        self.downloads += other.downloads;
        self.downloaded_bytes += other.downloaded_bytes;
    }
}

/// The figures of the `Managed` textures a line carries: those of two copies, and the asks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ManagedFigures {
    pub(crate) uploads: u64,
    pub(crate) uploaded_bytes: u64,
    pub(crate) read_backs: u64,
    pub(crate) read_bytes: u64,
    pub(crate) made: u64,
    pub(crate) made_bytes: u64,
    pub(crate) live: u64,
    pub(crate) live_bytes: u64,
    /// The asks of a `Managed` texture's place, and the longest answer's microseconds.
    pub(crate) places_asked: u64,
    pub(crate) place_wait_us: u64,
}

/// Copies of the `Managed` textures of two copies, one way, or the textures themselves, made or
/// gone.
struct Moved {
    copies: AtomicU64,
    bytes: AtomicU64,
}

impl Moved {
    const fn new() -> Moved {
        Moved {
            copies: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
        }
    }

    /// Counts a copy of `bytes`, none for 0.
    fn count(&self, bytes: u64) {
        if bytes > 0 {
            self.copies.fetch_add(1, Ordering::Relaxed);
            self.bytes.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    fn so_far(&self) -> (u64, u64) {
        (
            self.copies.load(Ordering::Relaxed),
            self.bytes.load(Ordering::Relaxed),
        )
    }
}

/// The uploads to the GPU copies ([`managed_upload`]), of the process's devices.
static UPLOADS: Moved = Moved::new();
/// The read-backs of the GPU copies ([`managed_read_back`]), of the process's devices.
static READ_BACKS: Moved = Moved::new();

/// Counts an upload of `bytes` texel bytes to a two-copy `Managed` texture's GPU copy, where the
/// line is on; `bytes` is not asked where it is not.
pub(crate) fn managed_upload(bytes: impl FnOnce() -> u64) {
    if ON.load(Ordering::Relaxed) {
        UPLOADS.count(bytes());
    }
}

/// Counts a read-back of `bytes` texel bytes of a two-copy `Managed` texture's GPU copy, as
/// [`managed_upload`] an upload; none where `bytes` answers 0.
pub(crate) fn managed_read_back(bytes: impl FnOnce() -> u64) {
    if ON.load(Ordering::Relaxed) {
        READ_BACKS.count(bytes());
    }
}

/// The two-copy `Managed` textures made, and those gone again ([`two_copies`]), of the process's
/// devices.
static MADE: Moved = Moved::new();
static GONE: Moved = Moved::new();

/// A two-copy `Managed` texture counted live while this lives ([`two_copies`]).
pub(crate) struct TwoCopies {
    bytes: u64,
}

impl Drop for TwoCopies {
    fn drop(&mut self) {
        GONE.count(self.bytes);
    }
}

/// Counts a two-copy `Managed` texture made, its CPU copy's layout of `bytes`, where the line is
/// on: live until what this answers drops.
pub(crate) fn two_copies(bytes: u64) -> Option<TwoCopies> {
    ON.load(Ordering::Relaxed).then(|| {
        MADE.count(bytes);
        TwoCopies { bytes }
    })
}

/// The asks of a `Managed` texture's place answered ([`place_asked`]), and the longest of their
/// waits in microseconds, of the process's devices.
static PLACES_ASKED: AtomicU64 = AtomicU64::new(0);
static PLACE_WAIT_US: AtomicU64 = AtomicU64::new(0);

/// Counts an ask of a `Managed` texture's place, answered `waited` after its take, where the line
/// is on; `waited` is not asked where it is not.
pub(crate) fn place_asked(waited: impl FnOnce() -> Duration) {
    if ON.load(Ordering::Relaxed) {
        let us = u64::try_from(waited().as_micros()).unwrap_or(u64::MAX);
        PLACE_WAIT_US.fetch_max(us, Ordering::Relaxed);
        PLACES_ASKED.fetch_add(1, Ordering::Relaxed);
    }
}

/// A decoder's device caches, read for the line.
pub(crate) trait Source: Send + Sync {
    /// Its caches' figures so far.
    fn caches(&self) -> CacheFigures;
}

/// The figures of a line: rt's over-copies by code, those of 0 left out, the caches', and the
/// two-copy `Managed` textures'.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Figures {
    pub(crate) rt: Vec<(&'static str, u64)>,
    pub(crate) caches: CacheFigures,
    pub(crate) managed: ManagedFigures,
}

/// The line of `figures` (the module docs).
pub(crate) fn line(figures: &Figures) -> String {
    let rt = match figures.rt.is_empty() {
        true => "none".to_owned(),
        false => (figures.rt.iter())
            .map(|(code, n)| format!("{code} {n}"))
            .collect::<Vec<_>>()
            .join(", "),
    };
    let (c, m) = (figures.caches, figures.managed);
    format!(
        "copies so far: rt {rt}; IOSurface device caches: {} made, {} fills of {} bytes, {} \
         downloads of {} bytes; Managed textures of two copies: {} uploads of {} bytes, {} \
         read-backs of {} bytes, {} made of {} bytes, {} live of {} bytes; Managed textures' \
         places: {} asked, the longest answered in {} us",
        c.made,
        c.fills,
        c.filled_bytes,
        c.downloads,
        c.downloaded_bytes,
        m.uploads,
        m.uploaded_bytes,
        m.read_backs,
        m.read_bytes,
        m.made,
        m.made_bytes,
        m.live,
        m.live_bytes,
        m.places_asked,
        m.place_wait_us
    )
}

/// The figures of the last line written, from which the next is written only where they changed.
#[derive(Default)]
pub(crate) struct Lines {
    last: Figures,
}

impl Lines {
    /// The line of `now`, where it differs from the last line's figures (none before the first:
    /// every figure 0); `None` where it does not.
    pub(crate) fn take(&mut self, now: Figures) -> Option<String> {
        if now == self.last {
            return None;
        }
        let written = line(&now);
        self.last = now;
        Some(written)
    }
}

/// Whether the line is on ([`start`]).
static ON: AtomicBool = AtomicBool::new(false);

/// The decoders watched.
static SOURCES: Mutex<Vec<Weak<dyn Source>>> = Mutex::new(Vec::new());

/// Watches `source`, a decoder's, where the line is on.
pub(crate) fn watch(source: Weak<dyn Source>) {
    if ON.load(Ordering::Relaxed) {
        SOURCES.lock().push(source);
    }
}

/// The figures now: rt's over-copies of the process's device, the caches of the decoders that
/// live, and the two-copy `Managed` textures' copies.
fn figures() -> Figures {
    let rt = (reims_vgpu_vulkan::rt_platform::device::over_copy_counts_now().unwrap_or_default())
        .into_iter()
        .filter(|&(_, n)| n > 0)
        .collect();
    let sources: Vec<Arc<dyn Source>> = {
        let mut sources = SOURCES.lock();
        sources.retain(|source| source.strong_count() > 0);
        sources.iter().filter_map(Weak::upgrade).collect()
    };
    let mut caches = CacheFigures::default();
    for source in &sources {
        caches.add(source.caches());
    }
    let (uploads, uploaded_bytes) = UPLOADS.so_far();
    let (read_backs, read_bytes) = READ_BACKS.so_far();
    // The gone first, so that no texture reads as gone and not made.
    let (gone, gone_bytes) = GONE.so_far();
    let (made, made_bytes) = MADE.so_far();
    let managed = ManagedFigures {
        uploads,
        uploaded_bytes,
        read_backs,
        read_bytes,
        made,
        made_bytes,
        live: made.saturating_sub(gone),
        live_bytes: made_bytes.saturating_sub(gone_bytes),
        places_asked: PLACES_ASKED.load(Ordering::Relaxed),
        place_wait_us: PLACE_WAIT_US.load(Ordering::Relaxed),
    };
    Figures {
        rt,
        caches,
        managed,
    }
}

/// Turns the line on and starts its thread (the module docs), once, where the filter names the
/// target at debug and its lines are written, its ticks on `platform`'s clock.
pub(crate) fn start<P: Platform>(platform: &Arc<P>) {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        if !(reims_vgpu_vulkan::core::logging::names(TARGET, log::Level::Debug)
            && log::log_enabled!(target: TARGET, log::Level::Debug))
        {
            return;
        }
        let platform = Arc::clone(platform);
        #[expect(
            clippy::disallowed_types,
            reason = "no driver runs on it: it logs counters"
        )]
        let made = std::thread::Builder::new()
            .name("reims-vgpu-gfx-copies".into())
            .spawn(move || {
                // Off the guest's wake path, maybe started from a thread on it.
                reims_vgpu_vulkan::os::keep_kernel_slice();
                let clock = platform.clock();
                let mut lines = Lines::default();
                let mut since = clock.now_mono();
                loop {
                    clock.sleep_until(Deadline::Mono(since.saturating_add(PERIOD)));
                    since = clock.now_mono();
                    if let Some(line) = lines.take(figures()) {
                        log::debug!(target: TARGET, "{line}");
                    }
                }
            });
        if made.is_ok() {
            ON.store(true, Ordering::Relaxed);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A line names rt's over-copies by their codes, in their order, the caches' figures and the
    /// two-copy `Managed` textures'; the next is written only where a figure changed, and none
    /// before any figure is counted
    #[test]
    fn a_line_names_the_copies_so_far_and_comes_only_where_one_changed() {
        let mut lines = Lines::default();
        assert_eq!(
            lines.take(Figures::default()),
            None,
            "nothing counted: no line"
        );
        let caches = CacheFigures {
            made: 3,
            fills: 10,
            filled_bytes: 40960,
            downloads: 2,
            downloaded_bytes: 8192,
        };
        let managed = ManagedFigures::default();
        assert_eq!(
            lines
                .take(Figures {
                    rt: Vec::new(),
                    caches,
                    managed
                })
                .as_deref(),
            Some(
                "copies so far: rt none; IOSurface device caches: 3 made, 10 fills of 40960 \
                 bytes, 2 downloads of 8192 bytes; Managed textures of two copies: 0 uploads of \
                 0 bytes, 0 read-backs of 0 bytes, 0 made of 0 bytes, 0 live of 0 bytes; \
                 Managed textures' places: 0 asked, the longest answered in 0 us"
            )
        );
        let managed = ManagedFigures {
            uploads: 7,
            uploaded_bytes: 700,
            read_backs: 1,
            read_bytes: 64,
            made: 4,
            made_bytes: 4096,
            live: 3,
            live_bytes: 3072,
            places_asked: 9,
            place_wait_us: 12,
        };
        let now = Figures {
            rt: vec![
                ("rt-over-copies", 5),
                ("rt-over-copy-bytes", 20480),
                ("rt-over-copies-host-memory", 5),
            ],
            caches,
            managed,
        };
        assert_eq!(
            lines.take(now.clone()).as_deref(),
            Some(
                "copies so far: rt rt-over-copies 5, rt-over-copy-bytes 20480, \
                 rt-over-copies-host-memory 5; IOSurface device caches: 3 made, 10 fills of \
                 40960 bytes, 2 downloads of 8192 bytes; Managed textures of two copies: 7 \
                 uploads of 700 bytes, 1 read-backs of 64 bytes, 4 made of 4096 bytes, 3 live \
                 of 3072 bytes; Managed textures' places: 9 asked, the longest answered in 12 us"
            )
        );
        assert_eq!(lines.take(now), None, "nothing changed: no line");
    }

    /// Copies of a two-copy `Managed` texture add up with their bytes, and one of no such texture,
    /// of 0 bytes, is none
    #[test]
    fn a_managed_texture_s_copies_add_up() {
        let moved = Moved::new();
        for bytes in [16, 0, 48] {
            moved.count(bytes);
        }
        assert_eq!(moved.so_far(), (2, 64));
    }

    /// Where the log does not name the target, the line stays off and watches no decoder
    #[test]
    fn the_line_is_off_unless_the_log_names_its_target() {
        struct Fixed;
        impl Source for Fixed {
            fn caches(&self) -> CacheFigures {
                CacheFigures::default()
            }
        }
        start(&Arc::new(
            reims_vgpu_vulkan::core::testkit::FakePlatform::new(),
        ));
        assert!(
            !ON.load(Ordering::Relaxed),
            "the test's log names no target"
        );
        let source: Arc<dyn Source> = Arc::new(Fixed);
        watch(Arc::downgrade(&source));
        assert!(SOURCES.lock().is_empty(), "no decoder watched");
        managed_upload(|| panic!("no bytes asked"));
        managed_read_back(|| panic!("no bytes asked"));
        assert!(two_copies(64).is_none(), "no texture counted");
        place_asked(|| panic!("no wait asked"));
    }
}
