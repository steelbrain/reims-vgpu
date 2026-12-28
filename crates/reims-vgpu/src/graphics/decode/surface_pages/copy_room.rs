//! Whether the host has room for its copy of a read-only pages block's pages (the module doc,
//! "Read-only pages blocks").
//!
//! The copy is as long as the block, in memory of the host's own beside the guest's RAM. A program
//! that lays buffers over gigabytes of files it maps, as one that runs a language model does, so
//! takes as many gigabytes of the host, which on a host with few left ends the VM or whatever else
//! runs there. So a large block the guest can do without (`RGFX_SURFACE_PAGES_REFUSABLE`) is
//! refused where its copy would leave the host less than it keeps for itself ([`kept`]), its
//! `SURFACE_PAGES` answered `RGFX_STATUS_NO_MEMORY`, and the guest gives the program no buffer, as
//! Metal gives none where it has no memory for one.
//!
//! What the host has left is what the OS says it can give, less the guest's RAM not touched yet,
//! which is the guest's to take (`reims_vgpu_vulkan::os::free_memory_beside_guest`), and less the
//! copies of the blocks named before whose views are not made yet. To read it, the OS is asked of
//! each page of the guest's RAM, so a reading serves the blocks of the [`READ_FOR`] after it, each
//! taking its bytes off it, and a block it has no room for is held to a new one. What the OS can give
//! before the guest's RAM is counted off is asked first, at the cost of one read, so while the host
//! stays short a block is refused with no look at that RAM. As a block is refused, the copies the
//! views' cache keeps for no block go ([`Unheld`]), and the guest asks again a while later, or at
//! once for its next (`guest/bundle`'s `rgfxKextPagesBlock`).
//!
//! Two blocks named at once on two threads may each miss the other's copy in a reading, which is
//! what the host keeps for itself is ample for.

use std::sync::Arc;
use std::time::Duration;

use reims_vgpu_vulkan::core::platform::os::clock::MonoTime;
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::counted_warn;

/// The bytes from which a block's copy is held to the host's room: what a program's many small
/// buffers take, no reading is worth.
pub(crate) const LEAST: u64 = super::whys::LARGE;

/// How long after a reading of the host's room it serves other blocks.
const READ_FOR: Duration = Duration::from_secs(1);

/// The degradation of a block refused for want of room, counted once each.
pub(crate) const REFUSED_CODE: &str = "read-only-pages-no-memory";

/// Bytes the host can give now, `None` where the OS does not say.
pub(crate) type HostBytes = Arc<dyn Fn() -> Option<u64> + Send + Sync>;

/// What a host of `host` bytes of memory keeps for itself: 2 GiB and a sixteenth, as much as beside
/// what a device whose GPU shares its memory may hold (the Vulkan crate's `rt_platform::device`).
/// 2 GiB where the OS does not say.
pub(crate) fn kept(host: Option<u64>) -> u64 {
    const LEAST_KEPT: u64 = 2 << 30;
    LEAST_KEPT.saturating_add(host.unwrap_or(0) >> 4)
}

/// A reading of the host's room.
#[derive(Clone, Copy, Debug)]
struct Reading {
    at: MonoTime,
    /// What it leaves for copies past what the host keeps, less those let in since.
    left: u64,
}

/// The views a room is asked for, by which it finds what it must count and may let go of.
pub(crate) trait Unheld {
    /// The bytes of the copies still to be made for the blocks named before.
    fn owed(&self) -> u64;
    /// Lets go of the copies kept for no block.
    fn let_go(&self);
}

/// The host's room for copies of the guest's pages.
pub(crate) struct CopyRoom {
    /// All the host can give, the guest's RAM not touched yet included: never less than `room`,
    /// and cheap to ask.
    free: HostBytes,
    /// What it can give beside the guest's RAM, for which the OS is asked of each of its pages.
    room: HostBytes,
    /// What the host keeps for itself ([`kept`]).
    keep: u64,
    /// The last reading: held while the OS is asked, so blocks named at once share it. Taken before
    /// the views' lock, which [`Unheld`]'s calls take.
    reading: Mutex<Option<Reading>>,
}

impl CopyRoom {
    /// The room `room` reads, never more than `free` does, less `keep`.
    pub(crate) fn new(free: HostBytes, room: HostBytes, keep: u64) -> CopyRoom {
        CopyRoom {
            free,
            room,
            keep,
            reading: Mutex::new(None),
        }
    }

    /// Whether the host has room at `now` for a copy of `bytes`, beside those `views` owes, which
    /// it then takes; else the block is counted, the first logged, and what `views` keeps for no
    /// block is let go of, for a later ask. A copy of less than [`LEAST`] has room, as has every
    /// copy where the OS does not say what it can give.
    pub(crate) fn take(&self, bytes: u64, now: MonoTime, views: &impl Unheld) -> bool {
        if bytes < LEAST {
            return true;
        }
        let mut reading = self.reading.lock();
        if let Some(last) = reading.as_mut()
            && now.saturating_duration_since(last.at) < READ_FOR
            && let Some(left) = last.left.checked_sub(bytes)
        {
            last.left = left;
            return true;
        }
        let owed = views.owed();
        let left = |has: u64| has.saturating_sub(self.keep).saturating_sub(owed);
        let Some(mut has) = (self.free)() else {
            return true;
        };
        if left(has) >= bytes {
            let Some(room) = (self.room)() else {
                return true;
            };
            has = room;
        }
        let after = left(has).checked_sub(bytes);
        *reading = Some(Reading {
            at: now,
            // A refusal leaves nothing, so the next block is held to a new reading.
            left: after.unwrap_or(0),
        });
        drop(reading);
        if after.is_none() {
            views.let_go();
            counted_warn!(
                REFUSED_CODE,
                "a program's read-only memory of {} MiB gets no buffer: the GPU would read it \
                 through a copy in the host's memory, which has {} MiB left, {} MiB of them for \
                 copies already promised and {} MiB the host's own to keep",
                bytes >> 20,
                has >> 20,
                owed >> 20,
                self.keep >> 20
            );
        }
        after.is_some()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    /// Views that owe some bytes and count their let-goes.
    #[derive(Default)]
    struct Views {
        owed: AtomicU64,
        let_go: AtomicU64,
    }

    impl Unheld for Views {
        fn owed(&self) -> u64 {
            self.owed.load(Ordering::Relaxed)
        }
        fn let_go(&self) {
            self.let_go.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn at(ms: u64) -> MonoTime {
        MonoTime::from_nanos(ms * 1_000_000)
    }

    /// A room of `free` bytes, counting the looks at the guest's RAM, which keeps a GiB.
    fn room_of(free: &Arc<AtomicU64>, reads: &Arc<AtomicU64>) -> CopyRoom {
        let (all, free, reads) = (Arc::clone(free), Arc::clone(free), Arc::clone(reads));
        CopyRoom::new(
            Arc::new(move || Some(all.load(Ordering::Relaxed))),
            Arc::new(move || {
                reads.fetch_add(1, Ordering::Relaxed);
                Some(free.load(Ordering::Relaxed))
            }),
            1 << 30,
        )
    }

    /// Copies are let in while the host keeps its own, one reading serving a second's, each taken
    /// off it; the one past them is refused at a new reading, with the unheld copies let go of,
    /// and let in once the host has the room again.
    #[test]
    fn copies_are_let_in_until_the_host_would_be_left_short() {
        let (free, reads) = (
            Arc::new(AtomicU64::new((1 << 30) + 3 * LEAST)),
            Arc::new(AtomicU64::new(0)),
        );
        let (room, views) = (room_of(&free, &reads), Views::default());
        for ms in [0, 10, 20] {
            assert!(room.take(LEAST, at(ms), &views), "the copy at {ms} ms");
        }
        assert_eq!(
            reads.load(Ordering::Relaxed),
            1,
            "one reading for the three"
        );
        // Two of them made since.
        free.store((1 << 30) + LEAST, Ordering::Relaxed);
        views.owed.store(LEAST, Ordering::Relaxed);
        assert!(!room.take(LEAST, at(30), &views), "past the host's own");
        assert!(!room.take(2 * LEAST, at(31), &views), "and still");
        assert_eq!(
            reads.load(Ordering::Relaxed),
            1,
            "refused with no look at the guest's RAM"
        );
        assert_eq!(views.let_go.load(Ordering::Relaxed), 2);
        assert!(room.take(LEAST - 1, at(31), &views), "a small one always");
        free.store((1 << 30) + 2 * LEAST, Ordering::Relaxed);
        assert!(room.take(LEAST, at(40), &views), "room given back");
        assert_eq!(reads.load(Ordering::Relaxed), 2);
        assert_eq!(views.let_go.load(Ordering::Relaxed), 2);
    }

    /// The guest's RAM not touched yet is not the host's to give, however much is free.
    #[test]
    fn the_guest_s_untouched_ram_is_no_room() {
        let free = 64 << 30;
        let room = CopyRoom::new(
            Arc::new(move || Some(free)),
            Arc::new(|| Some((1 << 30) + LEAST)),
            1 << 30,
        );
        let views = Views::default();
        assert!(room.take(LEAST, at(0), &views));
        assert!(!room.take(LEAST + 1, at(1), &views));
    }

    /// A reading serves no block a second after it, and counts the copies still owed then.
    #[test]
    fn a_reading_ages_and_counts_what_is_owed() {
        let (free, reads) = (
            Arc::new(AtomicU64::new((1 << 30) + 4 * LEAST)),
            Arc::new(AtomicU64::new(0)),
        );
        let (room, views) = (room_of(&free, &reads), Views::default());
        assert!(room.take(LEAST, at(0), &views));
        views.owed.store(3 * LEAST, Ordering::Relaxed);
        assert!(room.take(LEAST, at(999), &views), "the reading's own count");
        assert!(room.take(LEAST, at(1000), &views));
        assert_eq!(reads.load(Ordering::Relaxed), 2);
        views.owed.store(4 * LEAST, Ordering::Relaxed);
        assert!(!room.take(LEAST, at(1001), &views), "the owed fill it");
    }

    /// Where the OS does not say what it can give, every copy has room.
    #[test]
    fn an_os_that_does_not_say_refuses_nothing() {
        let room = CopyRoom::new(Arc::new(|| None), Arc::new(|| None), u64::MAX);
        let views = Views::default();
        assert!(room.take(u64::MAX, at(0), &views));
        assert_eq!(views.let_go.load(Ordering::Relaxed), 0);
    }

    /// The host keeps 2 GiB and a sixteenth of its memory.
    #[test]
    fn a_host_keeps_two_gib_and_a_sixteenth() {
        assert_eq!(kept(Some(32 << 30)), 4 << 30);
        assert_eq!(kept(None), 2 << 30);
    }
}
