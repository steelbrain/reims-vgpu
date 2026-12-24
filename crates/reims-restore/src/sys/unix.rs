//! [`super`] on macOS and Linux.

use anyhow::{Context, Result};
use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;

/// The space free to this user on the file system `dir`, which exists, is on.
pub fn free_space(dir: &Path) -> Result<u64> {
    let c = c_path(dir)?;
    // SAFETY: statvfs fills the struct it is given, from a NUL-terminated path.
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c.as_ptr(), &mut s) } != 0 {
        return Err(io::Error::last_os_error())
            .with_context(|| format!("statvfs {}", dir.display()));
    }
    #[allow(clippy::useless_conversion)]
    Ok(u64::from(s.f_bavail) * u64::from(s.f_frsize))
}

/// Nothing: a file here leaves the ranges of it never written unallocated, as holes, wherever
/// its file system keeps them, with no flag to set first (NTFS needs one, `windows.rs`).
pub fn set_sparse(_file: &File) -> io::Result<()> {
    Ok(())
}

/// Writes the file or directory `f` to the disk it is on, as [`File::sync_all`] does.
#[cfg(not(target_os = "macos"))]
pub(super) fn sync_all(f: &File) -> io::Result<()> {
    f.sync_all()
}

/// Writes the file or directory `f` to the disk it is on, as [`File::sync_all`] does: with
/// `F_FULLFSYNC`, which also has the drive write out what it still holds. Only some file systems
/// have it (`fcntl(2)`: HFS, FAT, UDF and APFS); one that does not, as a network share's may not,
/// is asked with `fsync`, which writes the file to it. A write that failed is the error it was.
#[cfg(target_os = "macos")]
pub(super) fn sync_all(f: &File) -> io::Result<()> {
    /// The errors of a file system that has no `F_FULLFSYNC`.
    const NONE_HERE: [i32; 5] = [
        libc::ENOTSUP,
        libc::EOPNOTSUPP,
        libc::ENOTTY,
        libc::EINVAL,
        libc::ENODEV,
    ];
    match f.sync_all() {
        Err(e) if e.raw_os_error().is_some_and(|e| NONE_HERE.contains(&e)) => {
            // SAFETY: fsync takes a descriptor, which `f` holds open for the call.
            if unsafe { libc::fsync(f.as_raw_fd()) } == 0 {
                Ok(())
            } else {
                Err(io::Error::last_os_error())
            }
        }
        answer => answer,
    }
}

/// The errors of a refused reflink between two file systems.
pub const APART: &[i32] = &[libc::EXDEV];

/// The errors of a refused reflink on a file system that makes none.
pub const UNSUPPORTED: &[i32] = &[libc::EOPNOTSUPP, libc::ENOTSUP, libc::ENOTTY, libc::ENOSYS];

/// `dst`, made empty, with the permissions of `from`, as `cp` makes its copy, and true: nothing
/// is asked of the file system for holes, and one that keeps them leaves the blocks a full copy
/// does not write as holes.
pub fn create(from: &File, dst: &Path) -> io::Result<(File, bool)> {
    let f = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(from.metadata()?.mode() & 0o7777)
        .open(dst)?;
    Ok((f, true))
}

/// Frees `ranges` of the file `f`, each from its first byte to the one past its last, all of whole
/// 4 KiB blocks: they read as zeros from then on, the file system takes their blocks back, and the
/// file keeps its length. `go` is asked before each range, and ends it where it says no; how many
/// it freed.
pub fn punch(f: &File, ranges: &[(u64, u64)], go: &dyn Fn() -> bool) -> io::Result<usize> {
    for (n, &(from, to)) in ranges.iter().enumerate() {
        if !go() {
            return Ok(n);
        }
        let (at, len) = (from as libc::off_t, (to - from) as libc::off_t);
        #[cfg(target_os = "macos")]
        let answer = {
            let hole = libc::fpunchhole_t {
                fp_flags: 0,
                reserved: 0,
                fp_offset: at,
                fp_length: len,
            };
            // SAFETY: f is open for the call, which reads the struct it is given.
            unsafe { libc::fcntl(f.as_raw_fd(), libc::F_PUNCHHOLE, &hole) }
        };
        #[cfg(not(target_os = "macos"))]
        let answer = {
            let how = libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE;
            // SAFETY: f is open for the call.
            unsafe { libc::fallocate(f.as_raw_fd(), how, at, len) }
        };
        if answer != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(ranges.len())
}

/// Makes `dst` a reflink of `src`, on the disk before this returns, so that a record written
/// after it names no empty file once the power was cut; or returns the file system's refusal.
#[cfg(target_os = "linux")]
pub fn clone(src: &Path, dst: &Path) -> io::Result<()> {
    let from = File::open(src)?;
    let (to, _) = create(&from, dst)?;
    // SAFETY: FICLONE takes the source's descriptor; both are open for the call.
    if unsafe { libc::ioctl(to.as_raw_fd(), libc::FICLONE, from.as_raw_fd()) } == 0 {
        super::synced(&to)
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Makes `dst` a clone of `src`, on the disk before this returns, so that a record written
/// after it names no empty file once the power was cut; or returns the file system's refusal.
#[cfg(target_os = "macos")]
pub fn clone(src: &Path, dst: &Path) -> io::Result<()> {
    let (s, d) = (c_path(src)?, c_path(dst)?);
    // SAFETY: both are NUL-terminated paths, alive for the call.
    if unsafe { libc::clonefile(s.as_ptr(), d.as_ptr(), 0) } == 0 {
        super::synced(&File::open(dst)?)
    } else {
        Err(io::Error::last_os_error())
    }
}

/// `p` as the C calls take it.
fn c_path(p: &Path) -> io::Result<CString> {
    CString::new(p.as_os_str().as_bytes()).map_err(io::Error::other)
}
