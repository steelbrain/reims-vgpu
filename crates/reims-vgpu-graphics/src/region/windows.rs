//! The region's own memory on Windows: committed private memory (`VirtualAlloc`). Its pages are
//! zeros, and each takes a physical page only as it is first touched, as Linux's and macOS's
//! anonymous mappings do; Windows charges what is committed to the system's commit limit at once.
//! So the scanouts' tail past BAR 2 (the region's module doc) is only reserved as the region is
//! made, and committed at its first open ([`commit`]): a guest that never takes the bit costs the
//! commit limit nothing for it.

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

/// Whether [`map`]'s memory is all committed as it is made: here only its first `committed`
/// bytes are.
pub(super) const COMMITTED_AS_MADE: bool = false;

/// `len` bytes of private memory reserved, zeros, of which the first `committed` are committed,
/// each page made resident as it is first touched; `None` where the host refuses either.
pub(super) fn map(len: usize, committed: usize) -> Option<*mut u8> {
    // SAFETY: a fresh reservation, at an address the system picks.
    let base = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_READWRITE) };
    if base.is_null() {
        return None;
    }
    // SAFETY: the reservation's first `committed` bytes.
    if committed > 0 && !unsafe { commit(base.cast(), committed.min(len)) } {
        // SAFETY: the reservation just made, released whole.
        unsafe { VirtualFree(base, 0, MEM_RELEASE) };
        return None;
    }
    Some(base.cast())
}

/// Commits the `len` bytes at `base`, pages of [`map`]'s reservation: whether the system took
/// the charge.
///
/// # Safety
///
/// `base` and `len` lie in a reservation [`map`] made.
pub(super) unsafe fn commit(base: *mut u8, len: usize) -> bool {
    // SAFETY: the caller's pages, reserved.
    !unsafe { VirtualAlloc(base.cast(), len, MEM_COMMIT, PAGE_READWRITE) }.is_null()
}

/// Frees what [`map`] made.
///
/// # Safety
///
/// `base` is an allocation [`map`] made, which nothing reaches after this.
pub(super) unsafe fn unmap(base: *mut u8, _len: usize) {
    // SAFETY: the caller's allocation, released whole (a release takes a length of 0).
    unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
}

/// The process's peak working set in bytes.
#[cfg(test)]
pub(super) fn peak_resident() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: the counters are plain data the call fills, given their size.
    let mut counters: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    let size = u32::try_from(size_of::<PROCESS_MEMORY_COUNTERS>()).unwrap();
    counters.cb = size;
    assert_ne!(
        unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) },
        0
    );
    u64::try_from(counters.PeakWorkingSetSize).unwrap()
}
