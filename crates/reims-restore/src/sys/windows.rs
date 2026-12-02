//! [`super`] on Windows: the space free on a volume, the space a file takes on it, and sparse
//! files. NTFS leaves the ranges of a file never written unallocated only once the file is
//! marked sparse (`FSCTL_SET_SPARSE`): a file that is not takes its whole length as it is sized,
//! so a VM's new disk, and the copy of it the restore keeps for EACS, would each take the disk's
//! whole size at once.

use anyhow::{Context, Result};
use std::fs::{File, Metadata};
use std::os::windows::ffi::OsStrExt as _;
use std::os::windows::io::AsRawHandle as _;
use std::path::Path;
use windows_sys::Win32::Storage::FileSystem::{
    GetCompressedFileSizeW, GetDiskFreeSpaceExW, INVALID_FILE_SIZE,
};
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

/// The space the file at `path`, which `m` describes, takes on its volume: its allocated
/// clusters (`GetCompressedFileSizeW`), fewer than its length where it is sparse or compressed;
/// its length where the call fails.
pub fn allocated_at(path: &Path, m: &Metadata) -> u64 {
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut high = 0u32;
    // SAFETY: a NUL-terminated path, and one out-pointer the call fills.
    let low = unsafe { GetCompressedFileSizeW(wide.as_ptr(), &mut high) };
    // INVALID_FILE_SIZE is a size's low half too: the call's last error, NO_ERROR where it
    // succeeded, tells the two apart.
    if low == INVALID_FILE_SIZE && std::io::Error::last_os_error().raw_os_error() != Some(0) {
        return m.len();
    }
    (u64::from(high) << 32) | u64::from(low)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file marked sparse and sized to 1 GiB takes under 1 MiB of its volume, as
    /// `allocated_at` reads it; on a volume that keeps no sparse files the test has nothing to
    /// check.
    #[test]
    fn sparse_file_does_not_allocate_virtual_length_on_ntfs() {
        let dir = std::env::temp_dir().join(format!("reims-restore-sparse-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("disk.img");
        let f = File::create(&path).unwrap();
        if set_sparse(&f).is_err() {
            let _ = std::fs::remove_file(&path);
            let _ = std::fs::remove_dir(&dir);
            return;
        }
        f.set_len(1u64 << 30).unwrap();
        drop(f);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .sync_all()
            .unwrap();
        let m = std::fs::metadata(&path).unwrap();
        let alloc = allocated_at(&path, &m);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
        assert_eq!(m.len(), 1u64 << 30);
        assert!(
            alloc < (1u64 << 20),
            "expected sparse allocation < 1 MiB, got {alloc}"
        );
    }
}
