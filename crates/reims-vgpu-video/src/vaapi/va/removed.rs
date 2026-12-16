//! The Direct3D devices the video holds on Windows, each listed with its DXGI adapter while it
//! lives ([`Listed`]), so that a Vulkan device's loss on that adapter asks each why it was removed
//! ([`removed_reasons`]): the pools' and the plane draws' Direct3D 12 device (`super::d3d12`),
//! and the draws' Direct3D 11 device over it and the native one (`super::d3d11`). The loss's ask
//! is the only one: nothing else reads them, and nothing is made for it.
//!
//! **Read on any thread.** The devices are asked on the thread that met the loss, while the
//! video's own threads may be calling them. Read from Microsoft's documentation (2026-12-14):
//! "All ID3D11Device interface methods are free-threaded, which means it is safe to have multiple
//! threads call the functions at the same time" ("Introduction to a Device in Direct3D 11",
//! "Threading Considerations"), unless the device was made with
//! `D3D11_CREATE_DEVICE_SINGLETHREADED`, which neither of ours is; and, of Direct3D 12, "All
//! methods on the device interface are free-threaded (similar to D3D11 device methods)" and "the
//! D3D12 threading behavior is not configurable" (the DirectX specs' "CPU Efficiency",
//! "Threading Model"). `GetDeviceRemovedReason` is a method of each device's interface, which
//! takes no argument and answers `S_OK` where the device was not removed, else why.
//!
//! **Alive while listed.** A device is asked under the list's lock, and leaves the list, under
//! the same lock, before its owner lets go of it: [`Listed`] is its owner's first field, which
//! drops ahead of the device's reference.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::core::sync::Mutex;

use super::d3d12::{Com, Hresult};

/// A device the video holds, as the loss's line names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// An `ID3D12Device`.
    D3d12,
    /// An `ID3D11Device` over a Direct3D 12 device (D3D11On12).
    D3d11On12,
    /// A native `ID3D11Device`.
    D3d11,
}

impl Kind {
    /// What the loss's line calls it.
    fn name(self) -> &'static str {
        match self {
            Kind::D3d12 => "Direct3D 12",
            Kind::D3d11On12 => "Direct3D 11 on 12",
            Kind::D3d11 => "Direct3D 11",
        }
    }

    /// `GetDeviceRemovedReason`'s index in the device's vtable (MinGW-w64's `d3d12.h` and
    /// `d3d11.h`, as `super::d3d12` and `super::d3d11` read them).
    fn removed_reason_index(self) -> usize {
        match self {
            Kind::D3d12 => 37,
            Kind::D3d11On12 | Kind::D3d11 => 39,
        }
    }
}

/// A device on the list: its kind, its adapter and its interface, which its owner holds.
struct Entry {
    id: u64,
    kind: Kind,
    luid: Option<[u8; 8]>,
    device: Raw,
}

/// A device's interface, which its owner keeps alive while it is listed (module doc).
struct Raw(*mut c_void);

// SAFETY: the interface is a Direct3D 12 or Direct3D 11 device's, whose methods may be called
// from any thread (module doc), and it is only read under the list's lock while its owner holds
// it.
unsafe impl Send for Raw {}

/// A device's `GetDeviceRemovedReason`, which takes its interface alone.
type RemovedReason = unsafe extern "system" fn(*mut c_void) -> Hresult;

/// The devices the video holds (module doc).
static LISTED: Mutex<Vec<Entry>> = Mutex::new(Vec::new());

/// The id of the next device listed.
static NEXT: AtomicU64 = AtomicU64::new(1);

/// A device's place on the list, which it leaves as this drops: its owner's first field, so that
/// it leaves before the owner's reference to it goes (module doc).
pub(super) struct Listed(u64);

impl Listed {
    /// Lists `device`, of `kind`, on the DXGI adapter of `luid` (`None` for the default adapter),
    /// until this drops.
    pub(super) fn new(kind: Kind, luid: Option<[u8; 8]>, device: &Com) -> Listed {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        LISTED.lock().push(Entry {
            id,
            kind,
            luid,
            device: Raw(device.raw()),
        });
        Listed(id)
    }
}

impl Drop for Listed {
    fn drop(&mut self) {
        LISTED.lock().retain(|entry| entry.id != self.0);
    }
}

/// Why each device the video holds on the DXGI adapter of `luid` was removed, by its kind's name:
/// its `GetDeviceRemovedReason`'s answer, `S_OK` (0) where it was not. Each device once, however
/// many owners list it: Direct3D 12 makes one device a process and adapter, which the pools and
/// the draws share (`super::d3d12`). None where the video holds none there. A Vulkan device's
/// loss asks it, once (module doc).
pub fn removed_reasons(luid: [u8; 8]) -> Vec<(&'static str, i32)> {
    let listed = LISTED.lock();
    let mut asked: Vec<*mut c_void> = Vec::new();
    let mut answers = Vec::new();
    for entry in listed.iter().filter(|entry| entry.luid == Some(luid)) {
        let device = entry.device.0;
        if asked.contains(&device) {
            continue;
        }
        asked.push(device);
        // SAFETY: the device, of the entry's kind, is alive while listed, and the list's lock is
        // held (module doc).
        let result = unsafe { removed_reason(entry.kind, device) };
        answers.push((entry.kind.name(), result));
    }
    answers
}

/// Why `device`, of `kind`, was removed: its `GetDeviceRemovedReason`'s answer, `S_OK` (0) where
/// it was not. The video's one call of the method: the loss's ask ([`removed_reasons`]), and a
/// test's failure that names the draws' devices' answers (`super::d3d11`, `super::d3d12`).
///
/// # Safety
///
/// `device` is a live interface of `kind`'s: an `ID3D12Device` or an `ID3D11Device`.
pub(super) unsafe fn removed_reason(kind: Kind, device: *mut c_void) -> Hresult {
    // SAFETY: the caller's: the device is alive and of `kind`; the method is its interface's
    // `GetDeviceRemovedReason`, at its kind's index, which takes the interface alone and answers
    // an HRESULT; it may be called from any thread (module doc).
    unsafe {
        let vtable = *device.cast::<*const *const c_void>();
        let method = &*vtable.add(kind.removed_reason_index());
        let reason = std::mem::transmute_copy::<*const c_void, RemovedReason>(method);
        reason(device)
    }
}
