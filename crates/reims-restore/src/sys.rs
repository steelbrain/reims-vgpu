//! What the restore asks the host's OS where Unix (`unix.rs`) and Windows (`windows.rs`) differ:
//! the space free on a file system, clones of a file ([`clone`]), and sparse files, whose ranges
//! never written take no space: the disk images the restore makes are, and NTFS makes a file
//! sparse only when asked, which [`set_len`] does. reims-ctl's copies of an image use the clones and the
//! sparse files too, and each writes what is to outlast a power cut to the disk with [`synced`].
//! Positioned reads and writes are reims-apfs's [`reims_apfs::file_at::FileAt`].

use std::fs::File;
use std::io;
use std::path::Path;

#[cfg(unix)]
mod unix;
#[cfg(unix)]
pub use unix::*;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub use windows::*;

pub mod steps;
#[cfg(any(test, feature = "testkit"))]
#[doc(hidden)]
pub mod syncs;

/// Makes `file`, open for writing, `len` bytes long. What that adds is a hole, which reads as zeros
/// and takes no space, where the file system keeps holes: NTFS does only in a file marked sparse,
/// and fills any other with zeros up to each write past what it holds. One that keeps none has to
/// have the space.
pub fn set_len(file: &File, len: u64) -> io::Result<()> {
    let _ = set_sparse(file);
    file.set_len(len)
}

/// Writes the file or directory `f` to the disk it is on, as [`File::sync_all`] does, and on macOS
/// where that is refused, with `fsync`.
pub fn synced(f: &File) -> io::Result<()> {
    steps::step("sync", "")?;
    #[cfg(any(test, feature = "testkit"))]
    if steps::unsynced() {
        return Ok(());
    }
    sync_all(f)?;
    #[cfg(any(test, feature = "testkit"))]
    syncs::note(f);
    Ok(())
}

/// Renames `from` to `to`, with the bytes of a file on the disk before it, and the folder it goes
/// to after it. A file system may put a rename on the disk before what the renamed file holds, and
/// leave an empty file there once the power is cut; and it may leave the rename itself out, though
/// what was written after it is there.
///
/// The files in a folder that is renamed are for who wrote them to sync ([`synced`]). So is a file
/// that this process can't open: on Windows a file is synced only through a handle that may write
/// it, which a program that runs, a read-only file and one held by another program give nobody.
#[expect(clippy::disallowed_methods, reason = "with the syncs it lacks")]
pub fn rename(from: &Path, to: &Path) -> io::Result<()> {
    steps::step("rename", from)?;
    if from.symlink_metadata()?.is_file()
        && let Ok(file) = File::options().read(true).write(cfg!(windows)).open(from)
    {
        synced(&file)?;
    }
    std::fs::rename(from, to)?;
    // Best effort, as some file systems sync no folder: the rename is made.
    let _ = to.parent().map(sync_dir);
    Ok(())
}

/// Writes the entries of the directory `dir` to its disk, so that a rename in it lasts past a power
/// cut. On Windows nothing: it syncs no directory as a file, and a rename (`MoveFileExW`) is a
/// change of the volume's own metadata.
pub fn sync_dir(dir: &Path) -> io::Result<()> {
    if cfg!(windows) {
        return Ok(());
    }
    // A name alone is in the working directory.
    let named = !dir.as_os_str().is_empty();
    synced(&File::open(if named { dir } else { Path::new(".") })?)
}

/// Writes `bytes` over the file `path` through a file beside it, `<name>.new`: `path` holds what
/// it held or all of `bytes`, after a power cut too ([`rename`]).
pub fn put(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut name = path.file_name().unwrap_or_default().to_owned();
    name.push(".new");
    let new = path.with_file_name(name);
    std::fs::write(&new, bytes)?;
    rename(&new, path)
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

    /// Each clone made is written to the disk before it is used, and a refused one is not: the
    /// file system the test runs on takes one arm or the other, and a Mac's always clones.
    #[test]
    fn a_clone_is_on_the_disk_once_made() {
        let d = std::env::temp_dir().join(format!("reims-restore-clone-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("a"), b"a file").unwrap();
        let (made, synced) = syncs::watch(|| clone(&d.join("a"), &d.join("b")).is_ok());
        assert!(made || !cfg!(target_os = "macos"));
        let whole = syncs::Synced {
            path: std::fs::canonicalize(&d).unwrap().join("b"),
            holds: syncs::Holds::Bytes(b"a file".to_vec()),
        };
        assert_eq!(synced, Vec::from_iter(made.then_some(whole)));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A file is on the disk before it takes its name, and the name after, in its folder: with
    /// [`put`], and with a folder's rename, whose own files are its writer's to sync.
    #[test]
    fn a_rename_is_on_the_disk_with_what_it_names() {
        use syncs::{Holds, Synced};
        let d = std::env::temp_dir().join(format!("reims-restore-put-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("a")).unwrap();
        let at = std::fs::canonicalize(&d).unwrap();
        let folder = |names: &[&str]| {
            let names = names.iter().map(|n| n.to_string()).collect();
            // A directory is synced on Unix alone.
            cfg!(unix).then_some(Synced {
                path: at.clone(),
                holds: Holds::Names(names),
            })
        };
        std::fs::write(d.join("kept"), b"old").unwrap();
        let (done, synced) = syncs::watch(|| put(&d.join("kept"), b"new"));
        done.unwrap();
        let bytes = Synced {
            path: at.join("kept.new"),
            holds: Holds::Bytes(b"new".to_vec()),
        };
        let mut want = vec![bytes];
        want.extend(folder(&["a", "kept"]));
        assert_eq!(synced, want);
        assert_eq!(std::fs::read(d.join("kept")).unwrap(), b"new");

        let (done, synced) = syncs::watch(|| rename(&d.join("a"), &d.join("b")));
        done.unwrap();
        assert_eq!(synced, Vec::from_iter(folder(&["b", "kept"])));
        let none = rename(&d.join("none"), &d.join("c")).unwrap_err();
        assert_eq!(none.kind(), io::ErrorKind::NotFound);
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
