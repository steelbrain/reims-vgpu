//! The host's copies so far in the host's log: a line at debug at most every [`PERIOD`], written
//! only where a figure changed since the line before, so a reader attributes the copies to the
//! windows of its own steps by the lines' times: the copies of a window are the difference of the
//! lines on either side of its edges. A diagnostic: which lines the host writes is free under the
//! contract, and the line knows nothing of the guest's windows.
//!
//! - **rt's over-copies**: the rt platform's copies between a texture over a buffer and its image
//!   of its own, and their bytes, those over an imported block, and each cause's
//!   (`rt-over-copies`, `rt-over-copy-bytes`, `rt-over-copies-imported`,
//!   `rt-over-copies-host-memory`, ..., as the degradation counts' line names them,
//!   `reims_vgpu_vulkan::rt_platform::device::over_copy_counts_now`): the totals of the process's
//!   device so far, read from rt's counters, those still 0 left out.
//! - **The IOSurface device caches'**: the caches made, their fills and the bytes those moved,
//!   and their downloads and the bytes those moved, as the caches count them
//!   (`decode::surface_cache::CacheCounts`), summed over the decoders that live ([`watch`]).
//! - **A line** is `copies so far: rt <code> <n>, ...; IOSurface device caches: M made, F fills of
//!   B bytes, D downloads of E bytes` ([`line()`]), `rt none` where rt counted none.
//! - **Asked for by name**: [`start`] starts the line's thread only where `REIMS_VGPU_LOG` names
//!   the target itself at debug as the first decoder is made
//!   (`reims_vgpu_vulkan::core::logging::names`), as `decode::work` does. Off, nothing runs and
//!   nothing is counted for it: the figures are the counts' own, read each [`PERIOD`] (the caches'
//!   under their lock).

use std::sync::atomic::{AtomicBool, Ordering};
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

/// A decoder's device caches, read for the line.
pub(crate) trait Source: Send + Sync {
    /// Its caches' figures so far.
    fn caches(&self) -> CacheFigures;
}

/// The figures of a line: rt's over-copies by code, those of 0 left out, and the caches'.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Figures {
    pub(crate) rt: Vec<(&'static str, u64)>,
    pub(crate) caches: CacheFigures,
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
    let c = figures.caches;
    format!(
        "copies so far: rt {rt}; IOSurface device caches: {} made, {} fills of {} bytes, {} \
         downloads of {} bytes",
        c.made, c.fills, c.filled_bytes, c.downloads, c.downloaded_bytes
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

/// The figures now: rt's over-copies of the process's device, and the caches of the decoders that
/// live.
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
    Figures { rt, caches }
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

    /// A line names rt's over-copies by their codes, in their order, and the caches' figures;
    /// the next is written only where a figure changed, and none before any figure is counted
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
        assert_eq!(
            lines
                .take(Figures {
                    rt: Vec::new(),
                    caches
                })
                .as_deref(),
            Some(
                "copies so far: rt none; IOSurface device caches: 3 made, 10 fills of 40960 \
                 bytes, 2 downloads of 8192 bytes"
            )
        );
        let now = Figures {
            rt: vec![
                ("rt-over-copies", 5),
                ("rt-over-copy-bytes", 20480),
                ("rt-over-copies-host-memory", 5),
            ],
            caches,
        };
        assert_eq!(
            lines.take(now.clone()).as_deref(),
            Some(
                "copies so far: rt rt-over-copies 5, rt-over-copy-bytes 20480, \
                 rt-over-copies-host-memory 5; IOSurface device caches: 3 made, 10 fills of \
                 40960 bytes, 2 downloads of 8192 bytes"
            )
        );
        assert_eq!(lines.take(now), None, "nothing changed: no line");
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
    }
}
