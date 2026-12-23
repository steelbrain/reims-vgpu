//! The guest's RAM as QEMU gives it to the device, for the tests over a real platform: on Linux a
//! shared mapping of a memfd, whose file the platform's lease registers; on Windows a view of a
//! pagefile-backed section, whose handle it registers; on macOS anonymous memory.

use std::any::Any;
use std::sync::Arc;

use reims_vgpu_vulkan::core::num::ToUsize as _;

use super::Lease;
use crate::memory::MemoryMap;

/// The guest physical address of the RAM's first byte.
pub(in crate::graphics) const RAM: u64 = 0x1_0000_0000;

/// The guest's RAM as the host maps it, and what keeps it: its mapping, which the leases on it
/// hold too ([`Ram::lease`]), so it is unmapped once the last of them and the RAM have gone, as
/// QEMU's RAM stays mapped while anything of the device's may name it.
pub(in crate::graphics) struct Ram {
    pub(in crate::graphics) map: MemoryMap,
    pub(in crate::graphics) at: *mut u8,
    mapping: Arc<RamMapping>,
}

impl Ram {
    /// `held`, the platform's lease on the RAM (its `guest_memory` of [`Self::map`]), as the
    /// decoder takes it, holding the RAM's mapping too: the views made through it, and the
    /// platform's imports of the RAM, whose releases hold the lease or a view, keep the RAM
    /// mapped until the last of them went, however late the platform runs them. The platform's
    /// lease goes first ([`LeasedRam`]).
    pub(in crate::graphics) fn lease(&self, held: Box<dyn Any + Send + Sync>) -> Lease {
        Arc::new(LeasedRam {
            held: Some(held),
            _mapping: Arc::clone(&self.mapping),
        })
    }
}

/// The RAM's own mapping: `length` bytes at `at`, unmapped as it goes.
struct RamMapping {
    at: usize,
    length: u64,
}

impl Drop for RamMapping {
    /// Unmaps the RAM, which the last of its holds, the RAM and the leases on it, let go of.
    fn drop(&mut self) {
        if self.at == 0 {
            return;
        }
        unmap(std::ptr::with_exposed_provenance_mut(self.at), self.length);
    }
}

/// The platform's lease on the RAM as the decoder takes it ([`Ram::lease`]).
struct LeasedRam {
    /// The platform's lease, taken as it goes.
    held: Option<Box<dyn Any + Send + Sync>>,
    _mapping: Arc<RamMapping>,
}

impl Drop for LeasedRam {
    /// Lets go of the platform's lease before its hold of the RAM's mapping, which may be the
    /// last: no registration of the platform's names the RAM's addresses once another mapping
    /// may take them.
    fn drop(&mut self) {
        drop(self.held.take());
    }
}

/// Unmaps the RAM's own mapping, which no device, view or import uses any more.
#[cfg(unix)]
fn unmap(at: *mut u8, length: u64) {
    // SAFETY: the RAM's own mapping, as the caller says.
    unsafe { libc::munmap(at.cast(), length.to_usize()) };
}

/// [`unmap`] on Windows: the RAM's view of its section.
#[cfg(windows)]
fn unmap(at: *mut u8, _length: u64) {
    use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
    // SAFETY: the RAM's own view, as the caller says.
    unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: at.cast() }) };
}

/// `length` bytes of guest RAM at [`RAM`], every page touched where `touched`, else none: a
/// memfd's shared mapping on Linux, sealed as QEMU's `memory-backend-memfd` seals it (`F_SEAL_GROW
/// | F_SEAL_SHRINK | F_SEAL_SEAL`), since udmabuf refuses a memfd not sealed against shrinking; on
/// Windows a view of a pagefile-backed section, as QEMU's Windows build backs the guest's RAM;
/// anonymous memory on macOS.
pub(in crate::graphics) fn guest_ram(length: u64, touched: bool) -> Ram {
    #[cfg(target_os = "linux")]
    let (at, file) = {
        use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
        // SAFETY: a NUL-terminated name; the descriptor is owned from here on.
        let fd = unsafe {
            libc::memfd_create(
                c"rvg-test-ram".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        assert!(fd >= 0);
        // SAFETY: a descriptor just made, owned once.
        let fd = Arc::new(unsafe { OwnedFd::from_raw_fd(fd) });
        // SAFETY: sizing the file the test owns.
        assert_eq!(
            unsafe { libc::ftruncate(fd.as_raw_fd(), length as libc::off_t) },
            0
        );
        let seals = libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;
        // SAFETY: sealing the file the test owns, sized just above.
        assert_eq!(
            unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_ADD_SEALS, seals) },
            0
        );
        // SAFETY: a new shared mapping of the whole file, unmapped at the drop.
        let at = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                length.to_usize(),
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        assert_ne!(at, libc::MAP_FAILED);
        let file = crate::memory::MemoryFile {
            file: fd,
            offset: 0,
        };
        (at.cast::<u8>(), file)
    };
    #[cfg(windows)]
    let (at, file) = {
        use std::os::windows::io::{AsRawHandle as _, FromRawHandle as _, OwnedHandle};

        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_ALL_ACCESS, MapViewOfFile, PAGE_READWRITE, SEC_COMMIT,
        };
        let (high, low) = ((length >> 32) as u32, length as u32);
        // SAFETY: a new pagefile-backed section of `length` bytes; its handle is owned from here
        // on.
        let section = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_COMMIT,
                high,
                low,
                std::ptr::null(),
            )
        };
        assert!(!section.is_null());
        // SAFETY: the section's handle, just made, owned once.
        let section = Arc::new(unsafe { OwnedHandle::from_raw_handle(section) });
        // SAFETY: a view of the whole section, unmapped at the drop.
        let view = unsafe {
            MapViewOfFile(
                section.as_raw_handle(),
                FILE_MAP_ALL_ACCESS,
                0,
                0,
                length.to_usize(),
            )
        };
        assert!(!view.Value.is_null());
        let file = crate::memory::MemoryFile {
            file: section,
            offset: 0,
        };
        (view.Value.cast::<u8>(), file)
    };
    #[cfg(target_os = "macos")]
    let (at, file) = {
        // SAFETY: a new anonymous mapping, unmapped at the drop.
        let at = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                length.to_usize(),
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_ANON | libc::MAP_PRIVATE,
                -1,
                0,
            )
        };
        assert_ne!(at, libc::MAP_FAILED);
        (at.cast::<u8>(), ())
    };
    if touched {
        // SAFETY: the mapping just made, `length` bytes, writable.
        unsafe { std::ptr::write_bytes(at, 0x5a, length.to_usize()) };
    }
    let mut map = MemoryMap::new();
    #[cfg(target_os = "linux")]
    {
        // SAFETY: the RAM stays mapped until the last of `Ram` and the leases on it goes
        // ([`Ram::lease`]), after every device, view and import made over it.
        unsafe { map.push_with_file(RAM, length, at, Some(file)) };
    }
    #[cfg(windows)]
    {
        // SAFETY: as above; the map holds the section.
        unsafe { map.push_with_file(RAM, length, at, Some(file)) };
    }
    #[cfg(target_os = "macos")]
    {
        let () = file;
        // SAFETY: as above.
        unsafe { map.push(RAM, length, at) };
    }
    let mapping = Arc::new(RamMapping {
        at: at.expose_provenance(),
        length,
    });
    Ram { map, at, mapping }
}
