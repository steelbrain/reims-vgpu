//! [`super`]'s file system calls on macOS and Linux: a file's holes, and a directory's file
//! system.

use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::path::Path;

/// The parts of `f`, `len` bytes long, that hold data, as `[start, end)`: all of it where the file
/// system tells no holes.
pub(super) fn data_ranges(f: &File, len: u64) -> Vec<(u64, u64)> {
    let seek = |at: u64, whence| {
        // SAFETY: lseek on an open descriptor.
        let r = unsafe { libc::lseek(f.as_raw_fd(), at as libc::off_t, whence) };
        if r < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(r as u64)
        }
    };
    let mut ranges = Vec::new();
    let mut at = 0;
    while at < len {
        let start = match seek(at, libc::SEEK_DATA) {
            Ok(s) => s,
            // No data after `at`.
            Err(e) if e.raw_os_error() == Some(libc::ENXIO) => break,
            Err(_) => at,
        };
        let end = seek(start, libc::SEEK_HOLE).unwrap_or(len).min(len);
        if end <= start {
            break;
        }
        ranges.push((start, end));
        at = end;
    }
    ranges
}

/// The type of the file system `dir` is on: btrfs, ext4, tmpfs.
#[cfg(target_os = "linux")]
pub(super) fn file_system(dir: &Path) -> Option<String> {
    let mounts = std::fs::read_to_string("/proc/self/mountinfo").ok()?;
    super::mount_type(&mounts, &std::fs::canonicalize(dir).ok()?)
}

/// The type of the file system `dir` is on: apfs, hfs, exfat.
#[cfg(target_os = "macos")]
pub(super) fn file_system(dir: &Path) -> Option<String> {
    let p = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes()).ok()?;
    // SAFETY: statfs fills the struct it is given; all zeros is a valid one.
    let mut s: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statfs(p.as_ptr(), &mut s) } != 0 {
        return None;
    }
    // SAFETY: f_fstypename is NUL-terminated.
    let name = unsafe { std::ffi::CStr::from_ptr(s.f_fstypename.as_ptr()) };
    Some(name.to_string_lossy().into_owned())
}
