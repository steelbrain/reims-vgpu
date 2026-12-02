//! [`super`] on Windows: volume free space, NTFS sparse-file setup (`FSCTL_SET_SPARSE`), and
//! actual allocated bytes (`GetCompressedFileSizeW`) so restored macOS disks stay sparse instead
//! of zero-filling their full virtual capacity on NTFS.

use anyhow::{Context, Result};
use std::ffi::c_void;
use std::fs::{File, Metadata};
use std::os::windows::ffi::OsStrExt as _;
use std::os::windows::io::AsRawHandle as _;
use std::path::Path;
use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

const FSCTL_SET_SPARSE: u32 = 0x0009_00C4;
const INVALID_FILE_SIZE: u32 = 0xFFFF_FFFF;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn DeviceIoControl(
        h_device: *mut c_void,
        dw_io_control_code: u32,
        lp_in_buffer: *const c_void,
        n_in_buffer_size: u32,
        lp_out_buffer: *mut c_void,
        n_out_buffer_size: u32,
        lp_bytes_returned: *mut u32,
        lp_overlapped: *mut c_void,
    ) -> i32;

    fn GetCompressedFileSizeW(lp_file_name: *const u16, lp_file_size_high: *mut u32) -> u32;
    fn GetLastError() -> u32;
}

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

/// Marks `file` as sparse on NTFS via `FSCTL_SET_SPARSE` so subsequent `set_len` and skipped
/// zero-blocks do not allocate physical clusters on disk.
pub fn set_sparse(file: &File) -> std::io::Result<()> {
    let mut returned = 0u32;
    // SAFETY: valid file handle; FSCTL_SET_SPARSE with null input buffer marks the file sparse.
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

/// The space the file `m` describes takes on its volume when its path is not known.
pub fn allocated(m: &Metadata) -> u64 {
    m.len()
}

/// The space the file at `path` actually occupies on disk (`GetCompressedFileSizeW` returns the
/// allocated bytes of NTFS sparse files), falling back to `m.len()` on error.
pub fn allocated_at(path: &Path, m: &Metadata) -> u64 {
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut high = 0u32;
    // SAFETY: NUL-terminated UTF-16 path and valid out-pointer for the high 32 bits.
    let low = unsafe { GetCompressedFileSizeW(wide.as_ptr(), &mut high) };
    if low == INVALID_FILE_SIZE {
        // SAFETY: reads thread-local last error set by GetCompressedFileSizeW.
        let err = unsafe { GetLastError() };
        if err != 0 {
            return m.len();
        }
    }
    ((high as u64) << 32) | (low as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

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
