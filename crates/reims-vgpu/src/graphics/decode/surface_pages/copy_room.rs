//! Whether the host has room for its copy of a read-only pages block's pages (the module doc,
//! "Read-only pages blocks").
//!
//! The copy is as long as the block, in memory of the host's own beside the guest's RAM. A program
//! that lays buffers over gigabytes of files it maps, as one that runs a language model does, so
//! takes as many gigabytes of the host, which on a host with few left ends the VM or whatever else
//! runs there. So a large block the guest can do without (`RGFX_SURFACE_PAGES_REFUSABLE`) is
//! refused where its copy would leave the host less than it keeps for itself
//! (`reims_vgpu_vulkan::os::kept_for_host`), its
//! `SURFACE_PAGES` answered `RGFX_STATUS_NO_MEMORY`, and the guest gives the program no buffer, as
//! Metal gives none where it has no memory for one.
//!
//! What the host has left is what the OS says it can give, less the guest's RAM not touched yet,
//! which is the guest's to take (`reims_vgpu_vulkan::os::free_memory_beside_guest`), and less the
//! copies of the blocks named before whose views are not made yet. To read it, the OS is asked of
//! each page of the guest's RAM, so a reading serves the blocks of the [`READ_FOR`] after it, each
//! taking its bytes off it, and a block it has no room for is held to a new one. What the OS can give
//! before the guest's RAM is counted off is asked first, at the cost of one read, so while the host
//! stays short a block is refused with no look at that RAM.
//!
//! The copies count too in what the VM's GPU device may hold of the host's memory, at most the
//! guest's RAM (`ApiPlatform::limit_host_memory`), beside everything else it holds there. A block
//! whose copy would leave it less than [`DEVICE_KEEPS`] is refused as well: a copy the device
//! refused later would fail the program's command buffers, and with the limit reached no other
//! program's memory would be made either.
//!
//! Before a block is refused, the copies the views' cache keeps for no block go ([`Unheld`]), and
//! their room counts. The guest asks for a refused one again a while later, or once for its next
//! (`guest/bundle`'s `rgfxKextPagesBlock`).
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

/// What the VM's GPU device keeps of the host memory it may hold for all but these copies: the
/// other programs' buffers and textures, and the program's own. A desktop and one program held 0.4 GiB
/// of it beside their copies (**measured**).
pub(crate) const DEVICE_KEEPS: u64 = 1 << 30;

/// Bytes the host can give now, `None` where the OS does not say.
pub(crate) type HostBytes = Arc<dyn Fn() -> Option<u64> + Send + Sync>;

/// A reading of the room for copies.
#[derive(Clone, Copy, Debug)]
struct Reading {
    at: MonoTime,
    /// What it leaves for copies past what the host and the device keep, less those let in since.
    left: u64,
}

/// The memory a copy has no room in.
#[derive(Clone, Copy, Debug)]
struct Short {
    /// Whose it is, for the log.
    whose: &'static str,
    /// The bytes it has left.
    has: u64,
    /// Those of them it keeps.
    keep: u64,
}

/// The views a room is asked for, by which it finds what it must count and may let go of.
pub(crate) trait Unheld {
    /// The bytes of the copies still to be made for the blocks named before.
    fn owed(&self) -> u64;
    /// Lets go of the copies kept for no block: their bytes, which come back once the teardown has
    /// freed them.
    fn let_go(&self) -> u64;
}

/// The host's room for copies of the guest's pages.
pub(crate) struct CopyRoom {
    /// All the host can give, the guest's RAM not touched yet included: never less than `room`,
    /// and cheap to ask.
    free: HostBytes,
    /// What it can give beside the guest's RAM, for which the OS is asked of each of its pages.
    room: HostBytes,
    /// What the host keeps for itself.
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

    /// Whether there is room at `now` for a copy of `bytes`, beside those `views` owes, in the
    /// host's memory and in the `device` bytes the GPU's device may still hold of it (`None`, no
    /// limit), which the copy then takes. Where there is none, what `views` keeps for no block is let
    /// go of, and the copy has room if its bytes make it: a program that gives buffers back for
    /// another finds the room they took, though it asks before their copies are freed. No more of
    /// them count than [`DEVICE_KEEPS`], so the copies pass no limit meanwhile. Else the block is
    /// counted, and the first logged. A copy of less than [`LEAST`] has room, as has every copy in a
    /// memory whose bytes nobody says.
    pub(crate) fn take(
        &self,
        bytes: u64,
        now: MonoTime,
        device: Option<u64>,
        views: &impl Unheld,
    ) -> bool {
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
        let copies = bytes.saturating_add(owed);
        let left = self.left_past(copies, device, 0).or_else(|short| {
            match views.let_go().min(DEVICE_KEEPS) {
                0 => Err(short),
                freed => self.left_past(copies, device, freed),
            }
        });
        *reading = Some(Reading {
            at: now,
            // A refusal leaves nothing, so the next block is held to a new reading.
            left: left.unwrap_or(0),
        });
        drop(reading);
        let Err(short) = left else {
            return true;
        };
        counted_warn!(
            REFUSED_CODE,
            "a program's read-only memory of {} MiB gets no buffer: the GPU would read it through \
             a copy in the host's memory, of which {} {} MiB left, {} MiB of them for copies \
             already promised and {} MiB kept for all else",
            bytes >> 20,
            short.whose,
            short.has >> 20,
            owed >> 20,
            short.keep >> 20
        );
        false
    }

    /// What `bytes` of copies leave for others with `freed` bytes on their way back, or the memory
    /// that is short of them: the device's, which is asked for free, then the host's.
    fn left_past(&self, bytes: u64, device: Option<u64>, freed: u64) -> Result<u64, Short> {
        let past = |whose, has: u64, keep: u64| {
            let has = has.saturating_add(freed);
            (has.checked_sub(keep.saturating_add(bytes))).ok_or(Short { whose, has, keep })
        };
        let device = device.map_or(Ok(u64::MAX), |has| {
            past("the VM's GPU has", has, DEVICE_KEEPS)
        })?;
        let host = |has| past("the host has", has, self.keep);
        let Some(free) = (self.free)() else {
            return Ok(device);
        };
        host(free)?;
        (self.room)().map_or(Ok(device), |room| Ok(device.min(host(room)?)))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    /// Views that owe some bytes, keep some for no block and count their let-goes.
    #[derive(Default)]
    struct Views {
        owed: AtomicU64,
        kept: AtomicU64,
        let_go: AtomicU64,
    }

    impl Unheld for Views {
        fn owed(&self) -> u64 {
            self.owed.load(Ordering::Relaxed)
        }
        fn let_go(&self) -> u64 {
            self.let_go.fetch_add(1, Ordering::Relaxed);
            self.kept.swap(0, Ordering::Relaxed)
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
            assert!(
                room.take(LEAST, at(ms), None, &views),
                "the copy at {ms} ms"
            );
        }
        assert_eq!(
            reads.load(Ordering::Relaxed),
            1,
            "one reading for the three"
        );
        // Two of them made since.
        free.store((1 << 30) + LEAST, Ordering::Relaxed);
        views.owed.store(LEAST, Ordering::Relaxed);
        assert!(
            !room.take(LEAST, at(30), None, &views),
            "past the host's own"
        );
        assert!(!room.take(2 * LEAST, at(31), None, &views), "and still");
        assert_eq!(
            reads.load(Ordering::Relaxed),
            1,
            "refused with no look at the guest's RAM"
        );
        assert_eq!(views.let_go.load(Ordering::Relaxed), 2);
        assert!(
            room.take(LEAST - 1, at(31), None, &views),
            "a small one always"
        );
        free.store((1 << 30) + 2 * LEAST, Ordering::Relaxed);
        assert!(room.take(LEAST, at(40), None, &views), "room given back");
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
        assert!(room.take(LEAST, at(0), None, &views));
        assert!(!room.take(LEAST + 1, at(1), None, &views));
    }

    /// A reading serves no block a second after it, and counts the copies still owed then.
    #[test]
    fn a_reading_ages_and_counts_what_is_owed() {
        let (free, reads) = (
            Arc::new(AtomicU64::new((1 << 30) + 4 * LEAST)),
            Arc::new(AtomicU64::new(0)),
        );
        let (room, views) = (room_of(&free, &reads), Views::default());
        assert!(room.take(LEAST, at(0), None, &views));
        views.owed.store(3 * LEAST, Ordering::Relaxed);
        assert!(
            room.take(LEAST, at(999), None, &views),
            "the reading's own count"
        );
        assert!(room.take(LEAST, at(1000), None, &views));
        assert_eq!(reads.load(Ordering::Relaxed), 2);
        views.owed.store(4 * LEAST, Ordering::Relaxed);
        assert!(
            !room.take(LEAST, at(1001), None, &views),
            "the owed fill it"
        );
    }

    /// The device's limit holds the copies too, whatever the host has free: they leave it what it
    /// keeps for all else, beside those owed.
    #[test]
    fn copies_leave_the_device_memory_for_all_else() {
        let (free, reads) = (Arc::new(AtomicU64::new(64 << 30)), Arc::default());
        let (room, views) = (room_of(&free, &reads), Views::default());
        let left = |copies: u64| Some(DEVICE_KEEPS + copies * LEAST);
        assert!(room.take(LEAST, at(0), left(2), &views));
        assert!(room.take(LEAST, at(1), left(2), &views), "the reading's");
        // Both owed still, the device has room for no third.
        views.owed.store(2 * LEAST, Ordering::Relaxed);
        assert!(!room.take(LEAST, at(2), left(2), &views));
        assert_eq!(views.let_go.load(Ordering::Relaxed), 1);
        assert_eq!(
            reads.load(Ordering::Relaxed),
            1,
            "refused with no look at the guest's RAM"
        );
        // Both made and one given back.
        views.owed.store(0, Ordering::Relaxed);
        assert!(!room.take(LEAST, at(3), left(0), &views));
        assert!(room.take(LEAST, at(4), left(1), &views));
        assert!(!room.take(LEAST, at(5), Some(0), &views));
        assert!(room.take(LEAST, at(6), None, &views), "no limit");
    }

    /// The copies kept for no block make room for the next one as they are let go of, in the
    /// device's memory and the host's, up to what the device keeps, and only once.
    #[test]
    fn copies_kept_for_no_block_make_room_at_once() {
        const KEEP: u64 = 3 << 30;
        let room_with = |free: u64| {
            CopyRoom::new(
                Arc::new(move || Some(free)),
                Arc::new(move || Some(free)),
                KEEP,
            )
        };
        let keeps = |bytes: u64| Views {
            kept: AtomicU64::new(bytes),
            ..Views::default()
        };
        let ample = 64 << 30;
        for (free, device) in [(ample, DEVICE_KEEPS), (KEEP, ample)] {
            let (room, views) = (room_with(free), keeps(2 * LEAST));
            assert!(room.take(2 * LEAST, at(0), Some(device), &views));
            assert!(!room.take(LEAST, at(1), Some(device), &views), "once");
            assert!(!room_with(free).take(LEAST + 1, at(0), Some(device), &keeps(LEAST)));
        }
        let most = DEVICE_KEEPS;
        for (bytes, let_in) in [(most, true), (most + 1, false)] {
            let took = room_with(ample).take(bytes, at(0), Some(most), &keeps(2 * most));
            assert_eq!(took, let_in, "a copy of {bytes}");
        }
    }

    /// Where the OS does not say what it can give, every copy has room.
    #[test]
    fn an_os_that_does_not_say_refuses_nothing() {
        let room = CopyRoom::new(Arc::new(|| None), Arc::new(|| None), u64::MAX);
        let views = Views::default();
        assert!(room.take(u64::MAX, at(0), None, &views));
        assert_eq!(views.let_go.load(Ordering::Relaxed), 0);
    }

    /// A copy that leaves each memory just what it keeps has room, and one of a byte more, or in a
    /// memory of a byte less, has none: the device's, and the host's with and without the guest's
    /// untouched RAM.
    #[test]
    fn each_memory_holds_a_copy_to_the_last_byte() {
        const KEEP: u64 = 3 << 30;
        let ample = 64 << 30;
        let takes = |device: u64, free: u64, room: u64, bytes: u64| {
            let views = Views::default();
            views.owed.store(LEAST, Ordering::Relaxed);
            CopyRoom::new(
                Arc::new(move || Some(free)),
                Arc::new(move || Some(room)),
                KEEP,
            )
            .take(bytes, at(0), Some(device), &views)
        };
        // Beside the LEAST bytes owed.
        let (device, host) = (DEVICE_KEEPS + 2 * LEAST, KEEP + 2 * LEAST);
        for (device, free, room) in [
            (device, ample, ample),
            (ample, host, host),
            (ample, ample, host),
        ] {
            assert!(takes(device, free, room, LEAST));
            assert!(!takes(device, free, room, LEAST + 1));
        }
        assert!(!takes(device - 1, ample, ample, LEAST));
        assert!(!takes(ample, host - 1, host - 1, LEAST));
        assert!(!takes(ample, ample, host - 1, LEAST));
    }
}
