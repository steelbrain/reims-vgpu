//! [`super`]'s file system calls on Windows: what a full copy reads, and a volume's
//! file system.

use std::fs::{File, OpenOptions};
use std::os::windows::io::AsRawHandle;
use std::path::Path;

/// The parts of `f`, `len` bytes long, that a full copy reads: all of it. NTFS's allocated ranges
/// (FSCTL_QUERY_ALLOCATED_RANGES) left out data just written: a test's sparse source, asked
/// just after it was written, came back without the range written first, so its copy was zeros
/// there (job 32291 on Windows 11, 2026-11-15; job 32290 of the same code got the range).
/// [`super::full`] leaves the blocks of zeros it reads holes, so a copy is as sparse either way.
pub(crate) fn data_ranges(_f: &File, len: u64) -> Vec<(u64, u64)> {
    if len == 0 { Vec::new() } else { vec![(0, len)] }
}

/// The bytes the sparse file `p` takes on its volume, its holes left out; None where a copy may
/// write all of it: where it isn't sparse, and where what was just written to it can't be put on
/// the drive first. NTFS counts nothing for that until it is there, and such a file would seem
/// empty. That takes a handle that may write the file, and writes nothing to it.
pub(super) fn held(p: &Path) -> std::io::Result<Option<u64>> {
    use std::os::windows::fs::MetadataExt;
    use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_SPARSE_FILE;
    let m = std::fs::metadata(p)?;
    if m.file_attributes() & FILE_ATTRIBUTE_SPARSE_FILE == 0 {
        return Ok(None);
    }
    let out = OpenOptions::new().write(true).open(p);
    if out.and_then(|f| f.sync_all()).is_err() {
        return Ok(None);
    }
    crate::os::bytes_on_disk(p).map(Some)
}

/// The type of the file system `dir` is on: NTFS, ReFS, exFAT.
pub(super) fn file_system(dir: &Path) -> Option<String> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_BACKUP_SEMANTICS, GetVolumeInformationByHandleW,
    };
    // A directory opens with backup semantics, for no access but its attributes.
    let d = OpenOptions::new()
        .access_mode(0)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(dir)
        .ok()?;
    let mut name = [0u16; 64];
    // SAFETY: d is open for the call, name holds its length in UTF-16 units, and the other
    // buffers are left out.
    let ok = unsafe {
        GetVolumeInformationByHandleW(
            d.as_raw_handle(),
            std::ptr::null_mut(),
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            name.as_mut_ptr(),
            name.len() as u32,
        )
    } != 0;
    let len = name.iter().position(|&c| c == 0)?;
    ok.then(|| String::from_utf16_lossy(&name[..len]))
}
