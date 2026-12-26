//! A window's own times, for the host's summary of each ten seconds (reims-vgpu's
//! `graphics::summary`). Each kind is counted in full, every call or command buffer of it, with
//! its count, its time in all and the longest ([`take`]), and written as the summary's `window:`
//! part ([`line()`]):
//! - **`vkAcquireNextImageKHR`**: the CPU time inside each call of a window's swapchain
//!   (`super::swapchain`), from the call's start, holding the window system's lock, to its
//!   return. A take of an image makes one call or more, each waiting up to 1 ms
//!   (`crate::swapchain`'s `take_image`).
//! - **`vkQueuePresentKHR`**: the CPU time inside each call, from its start, holding the window
//!   system's lock and rt's lock of its presenting queue, to its return; and apart, each
//!   present's wait for that lock of rt's (`metal2vulkan_runtime::Device::with_present_queue`),
//!   from the window system's lock taken to the call's start. The presenting queue is the one
//!   queue rt submits all its work on, on every device, and that lock is the one every submission
//!   of rt's takes.
//! - **Frames on the GPU**: each window frame's command buffer (reims-vgpu's
//!   `graphics::rt_window`: the display drawn into the swapchain's image, committed on rt's
//!   queue), from its GPU start to its GPU end as its completed handler learns them
//!   ([`CompletedInfo::gpu_times_ns`]), the span of rt's two timestamps of it. One that ended
//!   with an error has no GPU times, and is not counted.
//! - **`vkCreateSwapchainKHR`**: the CPU time inside each call of a window's swapchain, made or
//!   refused, holding the window system's lock: a window makes one at its first draw and at each
//!   remake (a new size, a swapchain out of date), and none once rt's device is lost
//!   (`super::swapchain`'s docs, "A lost device").
//! - **Redraws**: swapchain presents that redrew the same presented guest surface (`PRESENT_SURFACE`)
//!   as the window's previous swapchain present (for example cursor moves, resizes, exposures, or
//!   overlays with no new guest frame). Written only where any was counted.
//! - **Frames drawn ahead**, on Windows through Direct3D (`super::direct_window`, "A draw ahead of
//!   its turn"): each waited for its turn from its draw's end. Written only where any was. There
//!   the take of an image is the wait for a frame's turn, and the present's call Direct3D's copy
//!   and its present.
//! - **The window's plane**, on Linux under Wayland (reims-vgpu's `graphics::direct`): the frames
//!   shown on it, the frames it could have shown that the window drew itself, the releases that
//!   came late, and each release's time after the show or detach that replaced it, as the route
//!   first saw it; each present of the plane's commits the compositor reported, where it lists
//!   `wp_presentation`, its time after its commit on the compositor's presentation clock; and
//!   the most events, and the most format tables among them, that one take of the compositor's
//!   events took (the plane's queue holds what is not yet taken). Written only where any was
//!   counted.
//!
//! The CPU times are on the trace's clock ([`crate::core::trace::now`]). The trace
//! (`REIMS_VGPU_TRACE`) times the same spans one by one where it is on: `winacquire` each take's
//! call, `winpresent` each present's, its lock waits with the window system's, and `cbdone` each
//! command buffer's GPU start and end, the window's among rt's. These counts give their sums
//! without it.
//!
//! A diagnostic: nothing is counted until the summary turns counting on ([`count`]), where the log
//! names its target, or reims-vgpu's trip line does ([`count_trip`]), where the log names its own;
//! off, each call costs one relaxed load. The two count apart, each in a set of its own that only
//! its take empties ([`take`], [`take_trip`]), so the summary's ten seconds stay whole beside the
//! trip line's seconds. A kind is three atomics, added to with no lock; a take swaps each for 0,
//! so a call counted while a take reads them can fall into either period, its count in one and its
//! time in the other. Which lines the host writes is free under the contract.
//!
//! [`CompletedInfo::gpu_times_ns`]: crate::core::platform::command::CompletedInfo::gpu_times_ns

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::time::Duration;

/// Which sets count: [`SUMMARY_ON`] ([`count`]) and [`TRIP_ON`] ([`count_trip`]).
static ON: AtomicU8 = AtomicU8::new(0);

/// [`ON`]'s bit for the summary's set, [`SUMMARY`].
const SUMMARY_ON: u8 = 1;

/// [`ON`]'s bit for the trip line's set, [`TRIP`].
const TRIP_ON: u8 = 2;

/// The summary's set ([`take`]).
static SUMMARY: Kinds = Kinds::new();

/// The trip line's set ([`take_trip`]).
static TRIP: Kinds = Kinds::new();

/// A set's counts, one of each kind.
struct Kinds {
    /// The `vkAcquireNextImageKHR` calls.
    acquires: Counter,
    /// The `vkQueuePresentKHR` calls.
    presents: Counter,
    /// The presents' waits for rt's lock of its presenting queue.
    present_lock_waits: Counter,
    /// The window frames' command buffers on the GPU.
    frames_on_gpu: Counter,
    /// The `vkCreateSwapchainKHR` calls.
    creates: Counter,
    /// Swapchain presents that redrew the same presented guest surface as the previous one.
    redraws: AtomicU64,
    /// The frames drawn ahead of their turn, each its wait for the turn once it was drawn.
    ahead: Counter,
    /// The frames shown on the window's plane.
    plane_shown: Counter,
    /// The frames the plane could have shown that the window drew itself.
    plane_today: Counter,
    /// The releases that came late.
    plane_late: Counter,
    /// The releases, each its time after its replacement.
    plane_releases: Counter,
    /// The plane's commits the compositor presented, each its time after its commit.
    plane_presented: Counter,
    /// The most events one take of the compositor's events took.
    plane_events_most: AtomicU64,
    /// The most format tables one take took.
    plane_tables_most: AtomicU64,
}

impl Kinds {
    /// A set that has counted none.
    const fn new() -> Kinds {
        Kinds {
            acquires: Counter::new(),
            presents: Counter::new(),
            present_lock_waits: Counter::new(),
            frames_on_gpu: Counter::new(),
            creates: Counter::new(),
            redraws: AtomicU64::new(0),
            ahead: Counter::new(),
            plane_shown: Counter::new(),
            plane_today: Counter::new(),
            plane_late: Counter::new(),
            plane_releases: Counter::new(),
            plane_presented: Counter::new(),
            plane_events_most: AtomicU64::new(0),
            plane_tables_most: AtomicU64::new(0),
        }
    }

    /// What the set counted since its take before, of each kind; each is counted from none again.
    fn take(&self) -> Period {
        Period {
            acquires: self.acquires.take(),
            presents: self.presents.take(),
            present_lock_waits: self.present_lock_waits.take(),
            frames_on_gpu: self.frames_on_gpu.take(),
            creates: self.creates.take(),
            redraws: self.redraws.swap(0, Ordering::Relaxed),
            ahead: self.ahead.take(),
            plane_shown: self.plane_shown.take(),
            plane_today: self.plane_today.take(),
            plane_late: self.plane_late.take(),
            plane_releases: self.plane_releases.take(),
            plane_presented: self.plane_presented.take(),
            plane_events_most: self.plane_events_most.swap(0, Ordering::Relaxed),
            plane_tables_most: self.plane_tables_most.swap(0, Ordering::Relaxed),
        }
    }
}

/// What one kind counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Spans {
    /// How many.
    pub count: u64,
    /// Their time in all.
    pub total: Duration,
    /// The longest.
    pub longest: Duration,
}

/// What a period counted of each kind (the module doc), since the [`take`] before.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Period {
    /// The `vkAcquireNextImageKHR` calls.
    pub acquires: Spans,
    /// The `vkQueuePresentKHR` calls.
    pub presents: Spans,
    /// The presents' waits for rt's lock of its presenting queue, one a present.
    pub present_lock_waits: Spans,
    /// The window frames' command buffers on the GPU.
    pub frames_on_gpu: Spans,
    /// The `vkCreateSwapchainKHR` calls.
    pub creates: Spans,
    /// Swapchain presents that redrew the same presented guest surface as the previous one.
    pub redraws: u64,
    /// The frames drawn ahead of their turn ([`drawn_ahead`]).
    pub ahead: Spans,
    /// The frames shown on the window's plane (their count alone).
    pub plane_shown: Spans,
    /// The frames the plane could have shown that the window drew itself (their count alone).
    pub plane_today: Spans,
    /// The releases that came late (their count alone).
    pub plane_late: Spans,
    /// The plane's releases, each its time after the show or detach that replaced it.
    pub plane_releases: Spans,
    /// The plane's commits the compositor presented, each its time after its commit on the
    /// compositor's presentation clock.
    pub plane_presented: Spans,
    /// The most events one take of the compositor's events took.
    pub plane_events_most: u64,
    /// The most format tables one take took.
    pub plane_tables_most: u64,
}

/// One kind's count, nanoseconds in all and longest, since the take before.
struct Counter {
    count: AtomicU64,
    nanos: AtomicU64,
    longest: AtomicU64,
}

impl Counter {
    const fn new() -> Counter {
        Counter {
            count: AtomicU64::new(0),
            nanos: AtomicU64::new(0),
            longest: AtomicU64::new(0),
        }
    }

    /// One more, of `nanos`.
    fn add(&self, nanos: u64) {
        self.add_many(1, nanos, nanos);
    }

    /// `count` more, of `nanos` in all, `longest` the longest.
    fn add_many(&self, count: u64, nanos: u64, longest: u64) {
        self.count.fetch_add(count, Ordering::Relaxed);
        self.nanos.fetch_add(nanos, Ordering::Relaxed);
        self.longest.fetch_max(longest, Ordering::Relaxed);
    }

    /// What it counted, counting from none again.
    fn take(&self) -> Spans {
        Spans {
            count: self.count.swap(0, Ordering::Relaxed),
            total: Duration::from_nanos(self.nanos.swap(0, Ordering::Relaxed)),
            longest: Duration::from_nanos(self.longest.swap(0, Ordering::Relaxed)),
        }
    }
}

/// Turns the summary's counting on, for the rest of the process.
pub fn count() {
    ON.fetch_or(SUMMARY_ON, Ordering::Relaxed);
}

/// Turns the trip line's counting on, for the rest of the process.
pub fn count_trip() {
    ON.fetch_or(TRIP_ON, Ordering::Relaxed);
}

/// Whether the times are counted, in either set: a caller reads its clock only then.
pub fn on() -> bool {
    ON.load(Ordering::Relaxed) != 0
}

/// `add` to each set that counts.
fn counted(add: impl Fn(&Kinds)) {
    let on = ON.load(Ordering::Relaxed);
    if on & SUMMARY_ON != 0 {
        add(&SUMMARY);
    }
    if on & TRIP_ON != 0 {
        add(&TRIP);
    }
}

/// A `vkAcquireNextImageKHR` call took `nanos`: counted where counting is on.
pub(crate) fn acquired(nanos: u64) {
    counted(|kinds| kinds.acquires.add(nanos));
}

/// A present waited `lock_wait` nanoseconds for rt's lock of its presenting queue, then its
/// `vkQueuePresentKHR` call took `call`: counted where counting is on.
pub(crate) fn presented(lock_wait: u64, call: u64) {
    counted(|kinds| {
        kinds.present_lock_waits.add(lock_wait);
        kinds.presents.add(call);
    });
}

/// A `vkCreateSwapchainKHR` call took `nanos`: counted where counting is on.
pub(crate) fn created(nanos: u64) {
    counted(|kinds| kinds.creates.add(nanos));
}

/// A swapchain present redrew the same presented guest surface as the window's previous one:
/// counted where counting is on.
pub fn redraw() {
    counted(|kinds| {
        kinds.redraws.fetch_add(1, Ordering::Relaxed);
    });
}

/// A frame drawn ahead of its turn (on Windows, `super::direct_window`) waited `nanos` for it once
/// it was drawn: counted where counting is on.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn drawn_ahead(nanos: u64) {
    counted(|kinds| kinds.ahead.add(nanos));
}

/// A frame was shown on the window's plane: counted where counting is on.
pub fn direct_shown() {
    counted(|kinds| kinds.plane_shown.add(0));
}

/// A frame the window's plane could have shown was drawn by the window itself: counted where
/// counting is on.
pub fn direct_today() {
    counted(|kinds| kinds.plane_today.add(0));
}

/// A release of the window's plane came late: counted where counting is on.
pub fn direct_late() {
    counted(|kinds| kinds.plane_late.add(0));
}

/// The compositor released a buffer of the window's plane `nanos` after it was replaced, as the
/// route first saw it: counted where counting is on.
pub fn direct_released(nanos: u64) {
    counted(|kinds| kinds.plane_releases.add(nanos));
}

/// The compositor presented `count` commits of the window's plane, `nanos` in all after their
/// commits, `longest` the longest: counted where counting is on and any was presented.
pub fn direct_presented(count: u64, nanos: u64, longest: u64) {
    if count > 0 {
        counted(|kinds| kinds.plane_presented.add_many(count, nanos, longest));
    }
}

/// A take of the compositor's events for the window's plane took `events`, `tables` format
/// tables among them: the most of each counted where counting is on.
pub fn direct_taken(events: u64, tables: u64) {
    counted(|kinds| {
        kinds.plane_events_most.fetch_max(events, Ordering::Relaxed);
        kinds.plane_tables_most.fetch_max(tables, Ordering::Relaxed);
    });
}

/// A window frame's command buffer completed with `gpu_times_ns`, its GPU start and end
/// ([`CompletedInfo::gpu_times_ns`]): counted where it has them and counting is on.
///
/// [`CompletedInfo::gpu_times_ns`]: crate::core::platform::command::CompletedInfo::gpu_times_ns
pub fn frame_ran(gpu_times_ns: Option<(u64, u64)>) {
    if let Some((start, end)) = gpu_times_ns {
        counted(|kinds| kinds.frames_on_gpu.add(end.saturating_sub(start)));
    }
}

/// What the summary's set counted since its take before, of each kind; each is counted from none
/// again.
pub fn take() -> Period {
    SUMMARY.take()
}

/// What the trip line's set counted since its take before, of each kind; each is counted from
/// none again.
pub fn take_trip() -> Period {
    TRIP.take()
}

/// The summary's part of `period`: `window: ...`, each kind by name with its count, its time in
/// all and the longest, the lock waits without their count, which is the presents'; the creates
/// after the parts written before they were counted; and last, where the window's plane counted
/// any, its frames, the window's own frames it could have shown, its late releases, its
/// releases' times, its commits' presents' times, and the most events and format tables one take
/// of the compositor's took.
pub fn line(period: &Period) -> String {
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let spans = |name: &str, s: &Spans| {
        format!(
            "{name} {} in {:.1} ms, the longest {:.1} ms",
            s.count,
            ms(s.total),
            ms(s.longest)
        )
    };
    let waits = &period.present_lock_waits;
    let mut line = format!(
        "window: {}; {}; presenting-queue lock waits {:.1} ms, the longest {:.1} ms; {}; {}",
        spans("vkAcquireNextImageKHR", &period.acquires),
        spans("vkQueuePresentKHR", &period.presents),
        ms(waits.total),
        ms(waits.longest),
        spans("frames on the GPU", &period.frames_on_gpu),
        spans("vkCreateSwapchainKHR", &period.creates),
    );
    if period.redraws > 0 {
        line.push_str(&format!("; redraws {}", period.redraws));
    }
    if period.ahead.count > 0 {
        line.push_str(&format!(
            "; {}",
            spans("drawn ahead, waited", &period.ahead)
        ));
    }
    let plane = [
        &period.plane_shown,
        &period.plane_today,
        &period.plane_late,
        &period.plane_releases,
        &period.plane_presented,
    ];
    if plane.iter().any(|s| s.count > 0) || period.plane_events_most > 0 {
        line.push_str(&format!(
            "; plane: frames {}, the window's own {}, late releases {}, {}, {}, the most events \
             taken at once {}, format tables {}",
            period.plane_shown.count,
            period.plane_today.count,
            period.plane_late.count,
            spans("releases", &period.plane_releases),
            spans("presented", &period.plane_presented),
            period.plane_events_most,
            period.plane_tables_most,
        ));
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Off, nothing is counted; on, every call of each kind is, short ones included, with its
    /// count, time in all and longest; a frame without GPU times is not; a take answers them
    /// once.
    #[test]
    fn a_windows_times_are_counted_in_full_once_on() {
        acquired(1_000_000);
        presented(1_000, 2_000_000);
        frame_ran(Some((10, 300_010)));
        created(700_000);
        assert_eq!(take(), Period::default());
        count();
        acquired(1_000_000);
        acquired(50_000);
        presented(1_000, 2_000_000);
        presented(400_000, 500_000);
        frame_ran(Some((10, 300_010)));
        frame_ran(Some((5_000, 105_000)));
        frame_ran(None);
        created(700_000);
        let spans = |count, total, longest| Spans {
            count,
            total: Duration::from_nanos(total),
            longest: Duration::from_nanos(longest),
        };
        assert_eq!(
            take(),
            Period {
                acquires: spans(2, 1_050_000, 1_000_000),
                presents: spans(2, 2_500_000, 2_000_000),
                present_lock_waits: spans(2, 401_000, 400_000),
                frames_on_gpu: spans(2, 400_000, 300_000),
                creates: spans(1, 700_000, 700_000),
                ..Period::default()
            }
        );
        assert_eq!(take(), Period::default());
    }

    /// The trip line's set counts apart from the summary's: each counts only once on, and a take
    /// of one leaves the other's counts whole
    #[test]
    fn the_trip_line_s_times_are_counted_apart_from_the_summary_s() {
        count_trip();
        assert!(on());
        acquired(1_000);
        presented(10, 2_000);
        let spans = |count, total, longest| Spans {
            count,
            total: Duration::from_nanos(total),
            longest: Duration::from_nanos(longest),
        };
        assert_eq!(take(), Period::default(), "the summary's set is not on");
        count();
        frame_ran(Some((100, 400)));
        assert_eq!(
            take(),
            Period {
                frames_on_gpu: spans(1, 300, 300),
                ..Period::default()
            }
        );
        assert_eq!(
            take_trip(),
            Period {
                acquires: spans(1, 1_000, 1_000),
                presents: spans(1, 2_000, 2_000),
                present_lock_waits: spans(1, 10, 10),
                frames_on_gpu: spans(1, 300, 300),
                ..Period::default()
            }
        );
        assert_eq!(take_trip(), Period::default());
    }

    /// The part names each kind with its count, time in all and longest, in milliseconds to a
    /// tenth, the lock waits without a count; a period with none says 0 of each; the window's
    /// plane's part comes last, only where it counted any.
    #[test]
    fn the_window_part_names_each_kind() {
        let spans = |count, total_us, longest_us| Spans {
            count,
            total: Duration::from_micros(total_us),
            longest: Duration::from_micros(longest_us),
        };
        let period = Period {
            acquires: spans(412, 3_140, 920),
            presents: spans(238, 41_600, 2_260),
            present_lock_waits: spans(238, 380, 160),
            frames_on_gpu: spans(238, 30_940, 310),
            creates: spans(2, 1_480, 910),
            ..Period::default()
        };
        assert_eq!(
            line(&period),
            "window: vkAcquireNextImageKHR 412 in 3.1 ms, the longest 0.9 ms; vkQueuePresentKHR \
             238 in 41.6 ms, the longest 2.3 ms; presenting-queue lock waits 0.4 ms, the longest \
             0.2 ms; frames on the GPU 238 in 30.9 ms, the longest 0.3 ms; vkCreateSwapchainKHR \
             2 in 1.5 ms, the longest 0.9 ms"
        );
        let mut planed = period;
        planed.plane_shown = spans(230, 0, 0);
        planed.plane_today = spans(8, 0, 0);
        planed.plane_late = spans(1, 0, 0);
        planed.plane_releases = spans(229, 4_580, 2_900);
        planed.plane_presented = spans(228, 3_420_000, 16_900);
        planed.plane_events_most = 14;
        planed.plane_tables_most = 2;
        assert!(
            line(&planed).ends_with(
                "vkCreateSwapchainKHR 2 in 1.5 ms, the longest 0.9 ms; plane: frames 230, the \
                 window's own 8, late releases 1, releases 229 in 4.6 ms, the longest 2.9 ms, \
                 presented 228 in 3420.0 ms, the longest 16.9 ms, the most events taken at once \
                 14, format tables 2"
            ),
            "{}",
            line(&planed)
        );
        assert_eq!(
            line(&Period::default()),
            "window: vkAcquireNextImageKHR 0 in 0.0 ms, the longest 0.0 ms; vkQueuePresentKHR 0 \
             in 0.0 ms, the longest 0.0 ms; presenting-queue lock waits 0.0 ms, the longest 0.0 \
             ms; frames on the GPU 0 in 0.0 ms, the longest 0.0 ms; vkCreateSwapchainKHR 0 in 0.0 \
             ms, the longest 0.0 ms"
        );
        let mut early = period;
        early.ahead = Spans {
            count: 4,
            total: Duration::from_millis(8),
            longest: Duration::from_millis(3),
        };
        assert!(
            line(&early).ends_with("; drawn ahead, waited 4 in 8.0 ms, the longest 3.0 ms"),
            "{}",
            line(&early)
        );
        let mut redrawn = period;
        redrawn.redraws = 19;
        assert!(
            line(&redrawn)
                .ends_with("vkCreateSwapchainKHR 2 in 1.5 ms, the longest 0.9 ms; redraws 19"),
            "{}",
            line(&redrawn)
        );
        let mut redrawn_planed = planed;
        redrawn_planed.redraws = 7;
        assert!(
            line(&redrawn_planed).contains(
                "vkCreateSwapchainKHR 2 in 1.5 ms, the longest 0.9 ms; redraws 7; plane: frames 230"
            ),
            "{}",
            line(&redrawn_planed)
        );
    }

    /// Redraws are counted in the active sets once on, and cleared on each take.
    #[test]
    fn redraws_are_counted_once_on_and_reset_on_take() {
        let _ = take();
        let _ = take_trip();
        count();
        count_trip();
        redraw();
        redraw();
        assert_eq!(take().redraws, 2);
        assert_eq!(take().redraws, 0);
        assert_eq!(take_trip().redraws, 2);
        assert_eq!(take_trip().redraws, 0);
    }
}
