//! What a test sees of the order in which a file is written, synced and renamed into place: each
//! file and directory [`synced`](super::synced) writes to the disk, with the name it has and what
//! it holds as it is synced. A file synced before its rename shows under the name it had till
//! then, one written to after its sync shows without those bytes, and a directory synced after a
//! rename in it shows the new name.

use std::cell::RefCell;
use std::fs::File;
use std::io;
use std::path::PathBuf;

/// A file or directory as it was when it was synced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Synced {
    /// Its path then, links resolved ([`std::fs::canonicalize`]'s form).
    pub path: PathBuf,
    /// What it held then.
    pub holds: Holds,
}

/// What a file or directory holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Holds {
    /// A file's bytes.
    Bytes(Vec<u8>),
    /// The names in a directory, sorted.
    Names(Vec<String>),
}

thread_local! {
    /// Under [`watch`], what was synced on this thread, in its order.
    static SEEN: RefCell<Option<Vec<Synced>>> = const { RefCell::new(None) };
}

/// Runs `f`: what it gives, and what it synced on this thread, in its order. Each file is read
/// whole, so `f` syncs small ones.
pub fn watch<T>(f: impl FnOnce() -> T) -> (T, Vec<Synced>) {
    SEEN.with(|s| *s.borrow_mut() = Some(Vec::new()));
    let out = f();
    (out, SEEN.with(|s| s.take()).unwrap_or_default())
}

/// Notes `f`, just synced, where this thread is watched.
pub(super) fn note(f: &File) {
    if SEEN.with(|s| s.borrow().is_none()) {
        return;
    }
    let path = path_of(f).expect("the path of what was synced");
    let holds = if path.is_dir() {
        let mut names: Vec<String> = (std::fs::read_dir(&path).expect("a directory synced"))
            .map(|e| e.expect("its entry").file_name().to_string_lossy().into())
            .collect();
        names.sort();
        Holds::Names(names)
    } else {
        Holds::Bytes(std::fs::read(&path).expect("a file synced"))
    };
    SEEN.with(|s| {
        if let Some(seen) = s.borrow_mut().as_mut() {
            seen.push(Synced { path, holds });
        }
    });
}

/// The path the open file or directory `f` has now.
#[cfg(all(unix, not(target_os = "macos")))]
fn path_of(f: &File) -> io::Result<PathBuf> {
    use std::os::fd::AsRawFd as _;
    std::fs::read_link(format!("/proc/self/fd/{}", f.as_raw_fd()))
}

/// The path the open file or directory `f` has now.
#[cfg(target_os = "macos")]
fn path_of(f: &File) -> io::Result<PathBuf> {
    use std::os::fd::AsRawFd as _;
    use std::os::unix::ffi::OsStrExt as _;
    let mut buf = [0u8; libc::PATH_MAX as usize];
    // SAFETY: F_GETPATH writes a NUL-terminated path of at most PATH_MAX bytes into `buf`.
    if unsafe { libc::fcntl(f.as_raw_fd(), libc::F_GETPATH, buf.as_mut_ptr()) } == -1 {
        return Err(io::Error::last_os_error());
    }
    let end = buf.iter().position(|b| *b == 0).unwrap_or(buf.len());
    Ok(std::ffi::OsStr::from_bytes(&buf[..end]).into())
}

/// The path the open file `f` has now.
#[cfg(windows)]
fn path_of(f: &File) -> io::Result<PathBuf> {
    use std::os::windows::ffi::OsStringExt as _;
    use std::os::windows::io::AsRawHandle as _;
    use windows_sys::Win32::Storage::FileSystem::{GetFinalPathNameByHandleW, VOLUME_NAME_DOS};
    let mut buf = [0u16; 1024];
    // SAFETY: a handle open for the call, and a buffer of the length given.
    let len = unsafe {
        GetFinalPathNameByHandleW(
            f.as_raw_handle(),
            buf.as_mut_ptr(),
            buf.len() as u32,
            VOLUME_NAME_DOS,
        )
    } as usize;
    match buf.get(..len) {
        Some(path) if len != 0 => Ok(std::ffi::OsString::from_wide(path).into()),
        _ => Err(io::Error::last_os_error()),
    }
}
