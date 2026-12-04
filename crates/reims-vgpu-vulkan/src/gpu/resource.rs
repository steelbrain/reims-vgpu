//! The copy of the guest's bytes a write of the platform's own takes ([`first_bytes`]).

use crate::answer::unrepresentable;
use crate::core::platform::HostRange;

/// A copy of the first `most` bytes of `range` (all of them where it holds fewer), for a write of
/// this platform's own that takes a slice, whose checks of where the range lies take all of it. A
/// non-empty range at a NULL or near-NULL pointer, in the zero region (`ZERO_REGION_END`), or one
/// that wraps past the top of the address space, dies at `sel`, as Metal's read of it faults:
/// core's fill of a texture with bytes reads a buffer's `contents` plus an offset, NULL plus the
/// offset for a buffer made on a surface, and Metal's `fillTexture:level:slice:region:bytes:
/// length:` ends the process with a segmentation fault there (measured on the M3 Max at offsets
/// 0, 0x10 and 0x4000, on surfaces of their own memory and over the guest's pages).
///
/// The bytes are guest memory, which another vCPU or GPU work in flight may write while they are
/// read: `HostRange` promises them mapped and readable for the call, never unchanged, so no
/// shared slice is made over them. They are copied once, through the pointer, into memory this
/// platform owns.
pub(crate) fn first_bytes(sel: &'static str, range: HostRange<'_>, most: usize) -> Vec<u8> {
    let length =
        usize::try_from(range.len()).unwrap_or_else(|_| unrepresentable(sel, "that length"));
    if length == 0 {
        return Vec::new();
    }
    let start = range.ptr().as_ptr::<u8>();
    let first = range.ptr().addr();
    if first < crate::core::host::ZERO_REGION_END || first.checked_add(length).is_none() {
        crate::answer::metal_reads_near_null(sel, &format!("{length} bytes at {first:#x}"));
    }
    let read = length.min(most);
    let mut copy = Vec::with_capacity(read);
    // SAFETY: `HostRange::new`'s contract keeps `start..start + length` mapped and readable for
    // the call, and `read` is at most `length`; `copy` owns `read` bytes of its own, which no
    // other pointer reaches, so the two do not overlap. The copy is made through raw pointers
    // alone: no reference ever covers the guest's bytes, which may change under it. `set_len`
    // follows the copy, which wrote every one of the `read` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(start, copy.as_mut_ptr(), read);
        copy.set_len(read);
    }
    copy
}

/// `range` as rt's [`HostBytes`](metal2vulkan_runtime::HostBytes), read in place by the rt call
/// it is passed to, with no copy of this platform's own: rt reads each byte at most once, by raw
/// copies, forms no slice over them and keeps no pointer past the call, as guest memory that may
/// change while it is read needs. A range that [`first_bytes`] dies at dies here too, at `sel`.
/// The caller passes it only to a call whose writes cannot land in it: rt's copies out of it are
/// nonoverlapping, so a destination over the same memory (a texture over a buffer of these
/// pages) takes [`first_bytes`] instead.
pub(crate) fn guest_bytes<'a>(
    sel: &'static str,
    range: HostRange<'a>,
) -> metal2vulkan_runtime::HostBytes<'a> {
    let length =
        usize::try_from(range.len()).unwrap_or_else(|_| unrepresentable(sel, "that length"));
    if length == 0 {
        return metal2vulkan_runtime::HostBytes::from(&[][..]);
    }
    let first = range.ptr().addr();
    if first < crate::core::host::ZERO_REGION_END || first.checked_add(length).is_none() {
        crate::answer::metal_reads_near_null(sel, &format!("{length} bytes at {first:#x}"));
    }
    // SAFETY: `HostRange::new`'s contract keeps `first..first + length` mapped and readable for
    // as long as the call `range` is passed to runs (`'a`), and the check above puts it past the
    // zero region and below the top of the address space; rt reads it in place, through raw
    // copies, during that call alone (`HostBytes`' docs), into memory the caller keeps apart from
    // it (above).
    unsafe { metal2vulkan_runtime::HostBytes::from_raw(range.ptr().as_ptr::<u8>(), length) }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::core::host::{HostPtr, ZERO_REGION_END};

    /// A texture upload reads a host mapping below 4 GiB on Linux, at the zero region's end where
    /// the host maps a page there (its `vm.mmap_min_addr` at most 64 KiB), else at the lowest of
    /// a few addresses below 4 GiB it maps.
    #[test]
    #[allow(unsafe_code)]
    fn copies_bytes_from_below_four_gib() {
        let page = 4096;
        let at = [ZERO_REGION_END, 0x10_0000, 0x1000_0000, 0x8000_0000]
            .into_iter()
            .find_map(|want| {
                // SAFETY: a fresh anonymous mapping at an address nothing maps (the kernel
                // refuses one that would replace a mapping: MAP_FIXED_NOREPLACE).
                let at = unsafe {
                    libc::mmap(
                        std::ptr::without_provenance_mut(want),
                        page,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                        -1,
                        0,
                    )
                };
                (at != libc::MAP_FAILED && at.addr() == want).then_some(at)
            })
            .expect("a page mapped below 4 GiB");
        println!("mapped at {:#x}", at.addr());
        assert!(at.addr() < 0x1_0000_0000);
        let data = [0x13_u8, 0x57, 0x9b, 0xdf];
        // SAFETY: the test's own page, mapped and writable until the unmap below.
        let bytes = unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), at.cast::<u8>(), data.len());
            HostRange::new(HostPtr::from_ptr(at), 4)
        };
        assert_eq!(first_bytes("replaceRegion:", bytes, data.len()), data);
        // SAFETY: the test's own page, which nothing reads from here.
        assert_eq!(unsafe { libc::munmap(at, page) }, 0);
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use crate::core::host::HostPtr;
    use core::ffi::c_void;
    use windows_sys::Win32::System::Memory::{
        MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER, MEM_EXTENDED_PARAMETER_0,
        MEM_EXTENDED_PARAMETER_1, MEM_RELEASE, MEM_RESERVE,
        MemExtendedParameterAddressRequirements, PAGE_READWRITE, VirtualAlloc2, VirtualFree,
    };

    /// A texture upload can read a valid host mapping below 4 GiB on Windows.
    #[test]
    #[allow(unsafe_code)]
    fn copies_bytes_from_below_four_gib() {
        struct Allocation(*mut c_void);

        impl Drop for Allocation {
            fn drop(&mut self) {
                // SAFETY: the address is the base of the allocation owned by this guard.
                unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
            }
        }

        let mut range = MEM_ADDRESS_REQUIREMENTS {
            HighestEndingAddress: std::ptr::without_provenance_mut(0xffff_ffff),
            ..Default::default()
        };
        let mut parameter = MEM_EXTENDED_PARAMETER {
            Anonymous1: MEM_EXTENDED_PARAMETER_0 {
                _bitfield: u64::try_from(MemExtendedParameterAddressRequirements).unwrap(),
            },
            Anonymous2: MEM_EXTENDED_PARAMETER_1 {
                Pointer: std::ptr::from_mut(&mut range).cast(),
            },
        };
        // SAFETY: `parameter` and its address requirements stay live for the call. The null
        // process and base ask Windows to choose a free address in the current process.
        let at = unsafe {
            VirtualAlloc2(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                4096,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
                &mut parameter,
                1,
            )
        };
        assert!(
            !at.is_null(),
            "VirtualAlloc2: {}",
            std::io::Error::last_os_error()
        );
        let allocation = Allocation(at);
        assert!(allocation.0.addr() < 0x1_0000_0000);
        let data = [0x13_u8, 0x57, 0x9b, 0xdf];
        // SAFETY: `allocation` owns a writable page and keeps it mapped through the read.
        let bytes = unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), allocation.0.cast(), data.len());
            HostRange::new(HostPtr::from_ptr(allocation.0), 4)
        };
        assert_eq!(first_bytes("replaceRegion:", bytes, data.len()), data);
    }
}
