//! What the device sees of the guest's drivers being of another build than the host
//! (docs/graphics-kext/design.md, "The guest's bundle, told to the host"), which it tells the host
//! once a boot, so the host can tell its user why the guest's desktop runs without Metal:
//! - A kext of another wire version leaves the device at `VERSION`. Every kext since the version
//!   check reads `MAGIC` and `VERSION` first, and on another version reads `VERSION` once more for
//!   its log line and writes nothing; a kext of the host's version reads `REGION_SIZE_HI` right
//!   after (`guest/kext/tests/start_order_test.cpp` holds that order). The option ROM and
//!   Ambrosia's module read `VERSION` before they reset the device. So a read of `VERSION` while
//!   the device is started, which no other register access follows in [`LEFT_AFTER`], is a driver
//!   that left at its version check ([`VersionWatch`]).
//! - The accelerator of a kext of the host's version writes `GUEST_BUNDLE` once a boot, with what
//!   it found of its Metal bundle and RgfxGate's install pass ([`GuestBundle`]).
//!
//! A guest that comes back from a suspend says neither again, so a save keeps both and a load tells
//! the host.

use crate::wire::{
    RGFX_GUEST_BUNDLE_ERRNO_SHIFT, RGFX_GUEST_BUNDLE_GATE_SHIFT, RGFX_GUEST_BUNDLE_VERSION_SHIFT,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// How long after a read of `VERSION` while the device is started no other register access must
/// come for the reader to count as a driver that left the device at its version check. A kext of
/// the host's version touches `REGION_SIZE_HI` next, with no wait between in its start
/// (`start_order_test.cpp`); each boot logs the gap at info ([`VersionWatch::other_access`]).
/// Measured in seven healthy boots of x86-64 macOS 26.7.2 under KVM (docs/qemu.md, "x86-64
/// macOS guests: drivers of another build"): 65 ms at most, the framebuffer's, whose PAT
/// rendezvous runs between the two reads, and 8 us at most for the accelerator's; under TCG, in a
/// boot of arm64 macOS 26 on Ambrosia, 38 and 35 us, the kexts starting 70 s in. The margin is
/// wide on purpose: a driver called old on a healthy guest is worse than none called, and the
/// line comes a minute into a boot whose desktop takes longer to show.
pub(crate) const LEFT_AFTER: Duration = Duration::from_secs(60);

/// The watch for a driver that leaves at `VERSION` (the module doc).
#[derive(Default)]
pub(crate) struct VersionWatch {
    /// The device's clock at a read of `VERSION` while the device was started, which no other
    /// register access has followed since; 0 for none.
    read_at: AtomicU64,
    /// The reset count at which a leave was told, plus 1; 0 for none.
    told: AtomicU64,
}

impl VersionWatch {
    /// A read of `VERSION` at `now`, the device `started` (`STATUS` 1) or not: one while started
    /// begins the watch, unless a leave was told since the last reset (`epoch`). Whether it began
    /// one.
    pub(crate) fn version_read(&self, started: bool, epoch: u64, now: u64) -> bool {
        let watched = started && !self.told(epoch);
        if watched {
            self.read_at.store(now.max(1), Ordering::Release);
        }
        watched
    }

    /// Whether a read of `VERSION` is watched: display 0's refreshes look at it
    /// ([`Self::left`]).
    pub(crate) fn watching(&self) -> bool {
        self.read_at.load(Ordering::Acquire) != 0
    }

    /// Any other register access, a read but of `MAGIC` and `VERSION`, or any write, at `now()`,
    /// which is asked only where a read is watched: the reader did not leave. The time since a
    /// watched read of `VERSION` where this ends one. Where none is watched it costs a load.
    pub(crate) fn other_access(&self, now: impl FnOnce() -> u64) -> Option<u64> {
        if self.read_at.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let at = self.read_at.swap(0, Ordering::AcqRel);
        (at != 0).then(|| now().saturating_sub(at))
    }

    /// Whether, at `now`, a watched read of `VERSION` has had no other register access for
    /// [`LEFT_AFTER`] while the device stayed `started` at reset count `epoch`: true once, and
    /// then not again until a reset.
    pub(crate) fn left(&self, started: bool, epoch: u64, now: u64) -> bool {
        let at = self.read_at.load(Ordering::Acquire);
        let after = u64::try_from(LEFT_AFTER.as_nanos()).unwrap_or(u64::MAX);
        if at == 0 || !started || now.saturating_sub(at) < after {
            return false;
        }
        if self
            .read_at
            .compare_exchange(at, 0, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return false;
        }
        self.told.swap(epoch + 1, Ordering::AcqRel) != epoch + 1
    }

    /// Whether a leave was told at reset count `epoch`.
    pub(crate) fn told(&self, epoch: u64) -> bool {
        self.told.load(Ordering::Acquire) == epoch + 1
    }

    /// The driver had left before the VM was saved, whose load is at reset count `epoch`.
    pub(crate) fn left_before(&self, epoch: u64) {
        self.told.store(epoch + 1, Ordering::Release);
    }

    /// The device's reset: a watched read ends with it.
    pub(crate) fn reset(&self) {
        self.read_at.store(0, Ordering::Release);
    }
}

/// A `GUEST_BUNDLE` write: what the guest's accelerator found of its Metal bundle as WindowServer
/// opened the display, and RgfxGate's install pass (`RGFX_REG_GUEST_BUNDLE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestBundle {
    /// What it found: an `RGFX_GUEST_BUNDLE_*`.
    pub found: u32,
    /// The wire version another version's bundle's marker names; 0 where it names none the kext
    /// knows.
    pub version: u32,
    /// RgfxGate's install pass: an `RGFX_GATE_*`.
    pub gate: u32,
    /// The `errno` of RgfxGate's failed write or rename; 0 for none.
    pub errno: u32,
}

impl GuestBundle {
    /// The fields of a `GUEST_BUNDLE` write of `value`.
    #[must_use]
    pub fn from_register(value: u32) -> GuestBundle {
        let byte = |shift: u32| (value >> shift) & 0xff;
        GuestBundle {
            found: byte(0),
            version: byte(RGFX_GUEST_BUNDLE_VERSION_SHIFT),
            gate: byte(RGFX_GUEST_BUNDLE_GATE_SHIFT),
            errno: byte(RGFX_GUEST_BUNDLE_ERRNO_SHIFT),
        }
    }
}
