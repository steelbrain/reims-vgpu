//! What the restore asks the host's OS where Unix (`unix.rs`) and Windows (`windows.rs`) differ:
//! the space free on a file system, clones of a file ([`clone`]), and sparse files, whose ranges
//! never written take no space: the disk images the restore makes are, and NTFS makes a file
//! sparse only when asked ([`set_sparse`]). reims-ctl's copies of an image use the clones and the
//! sparse files too, and each writes what is to outlast a power cut to the disk with [`synced`].
//! Positioned reads and writes are reims-apfs's [`reims_apfs::file_at::FileAt`].

use std::fs::File;
use std::io;

#[cfg(unix)]
mod unix;
#[cfg(unix)]
pub use unix::*;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub use windows::*;

/// Writes `clone`, a file [`clone()`] made, to the disk: its list of blocks and its length, which a
/// file system else keeps in memory for a while.
fn written(clone: &File) -> io::Result<()> {
    synced(clone)?;
    #[cfg(test)]
    tests::WRITTEN.with(|w| w.set(w.get() + 1));
    Ok(())
}

/// Whether a new file asked to be sparse is, from the ask's answer, `asked`: yes where it took.
/// Where it was refused, no where `keeps` says the file's volume keeps no sparse files, whose
/// files are plain, as Windows' exFAT and FAT32 are: the copy goes on with a plain file, which
/// takes its whole length. The refusal otherwise, and where `keeps` can't tell. Decided by the
/// answers alone, never by the file system's name.
#[cfg_attr(
    all(not(windows), not(test)),
    expect(dead_code, reason = "only Windows asks for a sparse file")
)]
fn sparse_or_plain(
    asked: io::Result<()>,
    keeps: impl FnOnce() -> io::Result<bool>,
) -> io::Result<bool> {
    match asked {
        Ok(()) => Ok(true),
        Err(e) => match keeps() {
            Ok(false) => Ok(false),
            _ => Err(e),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// How many clones [`written`] wrote to the disk on this thread.
        pub(super) static WRITTEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    /// Each clone made is written to the disk before it is used, and a refused one is not: the
    /// file system the test runs on takes one arm or the other, and a Mac's always clones.
    #[test]
    fn a_clone_is_on_the_disk_once_made() {
        let d = std::env::temp_dir().join(format!("reims-restore-clone-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("a"), b"a file").unwrap();
        let made = clone(&d.join("a"), &d.join("b")).is_ok();
        assert!(made || !cfg!(target_os = "macos"));
        assert_eq!(WRITTEN.with(std::cell::Cell::get), u32::from(made));
        if made {
            assert_eq!(std::fs::read(d.join("b")).unwrap(), b"a file");
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A file whose file system has no `F_FULLFSYNC`, macOS's `File::sync_all`, is written with
    /// `fsync`: a network share's may have none, and here the device file system stands for it.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_file_is_synced_where_the_full_sync_is_refused() {
        let f = File::options().write(true).open("/dev/null").unwrap();
        assert!(f.sync_all().is_err(), "the full sync is refused here");
        synced(&f).unwrap();
    }

    /// A sparse file asked for is one where the ask took, whatever the volume says, which is
    /// not asked. A refused ask goes on with a plain file where the volume keeps no sparse files,
    /// as exFAT and FAT32 refuse FSCTL_SET_SPARSE, whatever the refusal's error; on a volume that
    /// keeps them, or one that can't tell, the refusal is the copy's failure, with its own error.
    #[test]
    fn a_volume_keeping_no_sparse_files_takes_a_plain_file() {
        // ERROR_INVALID_FUNCTION and ERROR_INVALID_PARAMETER on Windows; any two errors here.
        let refusals = [1, 87];
        let unasked = || -> io::Result<bool> { panic!("the volume is asked only after a refusal") };
        assert!(sparse_or_plain(Ok(()), unasked).unwrap());
        for code in refusals {
            let refused = || Err(io::Error::from_raw_os_error(code));
            assert!(!sparse_or_plain(refused(), || Ok(false)).unwrap(), "{code}");
            let kept = sparse_or_plain(refused(), || Ok(true)).unwrap_err();
            assert_eq!(kept.raw_os_error(), Some(code));
            let untold = sparse_or_plain(refused(), || Err(io::Error::other("no flags")));
            assert_eq!(untold.unwrap_err().raw_os_error(), Some(code));
        }
    }
}
