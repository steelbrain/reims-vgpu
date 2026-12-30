//! The pages of a mapping of the GPU's memory, mapped before anybody writes there ([`fault_in`]).
//!
//! Linux maps such a mapping's pages at their first touch, and on AMD the fault takes the lock
//! that every block of the process's device memory shares, which the driver holds for as long as it
//! makes another block: 104 ms was seen on a host short of free pages. The first wait of a fault
//! lets go of the process's `mmap_lock`; a second one, where another thread had the driver's lock
//! again in between, keeps it. A `mmap` or `mprotect` of any thread then queues behind the fault,
//! and every other user of the address space behind that: the vCPUs, whose guest pages KVM looks
//! up, stood for as long as the make took. (Read from Linux 7.3's `ttm_bo_vm_reserve` and
//! `amdgpu_gem_create_ioctl`; the threads and times are from a VM's first minutes on a Radeon
//! 780M, looked at every 4 ms.)
//!
//! Library, driver and QEMU map and unmap memory all the time, so the fault is what can go. The touch
//! is that very fault, so it belongs where no thread makes a block and no vCPU runs: a VM's load
//! touches the pieces its guest's first copies use there. `MADV_POPULATE_WRITE` is no way to do it,
//! as Linux refuses it for mappings of device memory (`VM_PFNMAP`, `mm/gup.c`'s
//! `check_vma_flags`).
//!
//! **Measured** on a Radeon 780M (Linux 7.3.8, Mesa 26.3.2), a block of 16 MiB of each host-visible
//! memory type: its 256 touches took 0.9 ms, and a write to each of its pages 0.4 ms after them
//! with no fault, against 1.3 to 1.5 ms and 256 faults without them. The `mmap` of another thread
//! waited for 2 ms at most while blocks were touched.
//!
//! The pages go again where the driver moves a block (to make room in the card's memory, or as the
//! host sleeps), and the next touch of each then faults as before.

use std::mem::MaybeUninit;
use std::ptr::NonNull;

use crate::core::num::ToUsize as _;

/// The bytes one touch maps: TTM, under the drivers of AMD's cards, maps 16 pages at a fault from
/// the one touched on (`TTM_BO_VM_NUM_PREFAULT`), and other drivers map as many or the whole
/// block. On a host with longer pages a touch maps more.
const MAPPED_AT_ONCE: usize = 64 << 10;

/// Maps the pages of the `len` bytes from `first`, a mapping of the GPU's memory, by a read in each
/// [`MAPPED_AT_ONCE`] of them.
///
/// # Safety
///
/// The bytes are mapped for reading until it returns, and nothing writes them meanwhile.
pub(crate) unsafe fn fault_in(first: NonNull<u8>, len: u64) {
    for at in (0..len.to_usize()).step_by(MAPPED_AT_ONCE) {
        // SAFETY: `at` is below `len`, so the byte is one of the caller's. Any byte is a valid
        // `MaybeUninit`, and a volatile read is made though its value is not used.
        unsafe { (first.add(at).cast::<MaybeUninit<u8>>()).read_volatile() };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every stretch of a mapping that one touch maps has been touched once `fault_in` returns, a
    /// short one at its end too, and nothing past the mapping's bytes has.
    #[test]
    fn each_stretch_of_a_mapping_is_touched() {
        let page = usize::try_from(super::super::vm::page_size()).expect("a page's size");
        let len = 5 * MAPPED_AT_ONCE + page;
        let bytes = u64::try_from(len).expect("a length");
        let whole = len + MAPPED_AT_ONCE;
        // SAFETY: a fresh private mapping of its own, unmapped below.
        let mapped = unsafe {
            let kind = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
            let mapped = libc::mmap(std::ptr::null_mut(), whole, libc::PROT_READ, kind, -1, 0);
            assert_ne!(mapped, libc::MAP_FAILED);
            // One page at a fault, whatever the host's huge pages are set to.
            assert_eq!(libc::madvise(mapped, whole, libc::MADV_NOHUGEPAGE), 0);
            mapped
        };
        let first = NonNull::new(mapped.cast::<u8>()).expect("a mapping");
        // SAFETY: the first `len` bytes of the mapping, which nothing writes.
        unsafe { fault_in(first, bytes) };
        // The kernel's word on each page: bit 63 of its entry says that it is mapped.
        let there = |at: usize| {
            use std::os::unix::fs::FileExt;
            let map = std::fs::File::open("/proc/self/pagemap").expect("the process's page map");
            let mut entry = [0u8; 8];
            let index = u64::try_from((mapped.addr() + at) / page).expect("a page's number");
            map.read_exact_at(&mut entry, 8 * index).expect("an entry");
            u64::from_ne_bytes(entry) >> 63 == 1
        };
        for at in (0..whole).step_by(MAPPED_AT_ONCE) {
            assert_eq!(there(at), at < len, "the page at {at:#x} of {len:#x}");
        }
        // SAFETY: the mapping made above, which nothing uses any more.
        assert_eq!(unsafe { libc::munmap(mapped, whole) }, 0);
    }
}
