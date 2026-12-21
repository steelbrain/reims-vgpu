//! [`super`] on Windows: the space free on a volume, and sparse files. NTFS leaves the ranges of
//! a file never written unallocated only once the file is marked sparse (`FSCTL_SET_SPARSE`): a
//! file that is not takes its whole length as it is sized, so a VM's new disk would take the
//! disk's whole size at once.

use anyhow::{Context, Result};
use std::fs::File;
use std::os::windows::ffi::OsStrExt as _;
use std::os::windows::io::AsRawHandle as _;
use std::path::Path;
use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
use windows_sys::Win32::System::IO::DeviceIoControl;
use windows_sys::Win32::System::Ioctl::FSCTL_SET_SPARSE;

/// The space free to this user on the volume `dir`, which exists, is on.
pub fn free_space(dir: &Path) -> Result<u64> {
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut free = 0u64;
    // SAFETY: a NUL-terminated path, and one out-pointer the call fills; the others are null.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut free,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    if ok == 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("GetDiskFreeSpaceExW {}", dir.display()));
    }
    Ok(free)
}

/// Marks `file`, open for writing, sparse, so that the ranges of it never written stay
/// unallocated: those `set_len` adds, and the all-zero blocks the restore's copies leave
/// unwritten. A volume that keeps no sparse files (FAT32, exFAT) refuses, and the file then
/// takes its whole length.
pub fn set_sparse(file: &File) -> std::io::Result<()> {
    let mut returned = 0u32;
    // SAFETY: the handle is open for the call, which takes no input or output buffer and runs
    // synchronously, on a handle opened without overlapped I/O.
    let ok = unsafe {
        DeviceIoControl(
            file.as_raw_handle(),
            FSCTL_SET_SPARSE,
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
            0,
            &mut returned,
            std::ptr::null_mut(),
        )
    };
    if ok == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}
