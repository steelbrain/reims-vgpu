//! What the restore asks the host's OS where Unix (`unix.rs`) and Windows (`windows.rs`) differ:
//! the space free on a file system, clones of a file ([`clone`]), and sparse files, whose ranges
//! never written take no space: the disk images the restore makes are, and NTFS makes a file
//! sparse only when asked ([`set_sparse`]). reims-ctl's copies of an image use the clones and the
//! sparse files too. Positioned reads and writes are reims-apfs's [`reims_apfs::file_at::FileAt`].

use std::io;

#[cfg(unix)]
mod unix;
#[cfg(unix)]
pub use unix::*;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub use windows::*;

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
