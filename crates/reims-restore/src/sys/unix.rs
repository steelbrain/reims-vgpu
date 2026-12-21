//! [`super`] on macOS and Linux.

use anyhow::{Context, Result};
use std::path::Path;

/// The space free to this user on the file system `dir`, which exists, is on.
pub fn free_space(dir: &Path) -> Result<u64> {
    let c = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes())?;
    // SAFETY: statvfs fills the struct it is given, from a NUL-terminated path.
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c.as_ptr(), &mut s) } != 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("statvfs {}", dir.display()));
    }
    #[allow(clippy::useless_conversion)]
    Ok(u64::from(s.f_bavail) * u64::from(s.f_frsize))
}

/// Nothing: a file here leaves the ranges of it never written unallocated, as holes, wherever
/// its file system keeps them, with no flag to set first (NTFS needs one, `windows.rs`).
pub fn set_sparse(_file: &std::fs::File) -> std::io::Result<()> {
    Ok(())
}
