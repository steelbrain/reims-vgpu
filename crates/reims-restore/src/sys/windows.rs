//! [`super`] on Windows: the space free on a volume, sparse files, and block clones. NTFS leaves
//! the ranges of a file never written unallocated only once the file is marked sparse
//! (`FSCTL_SET_SPARSE`): a file that is not takes its whole length as it is sized, so a VM's new
//! disk would take the disk's whole size at once. ReFS (a Dev Drive among it) makes block clones
//! (`FSCTL_DUPLICATE_EXTENTS_TO_FILE`).

use anyhow::{Context, Result};
use std::fs::{File, OpenOptions};
use std::io;
use std::os::windows::ffi::OsStrExt as _;
use std::os::windows::io::AsRawHandle as _;
use std::path::Path;
use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
use windows_sys::Win32::System::IO::DeviceIoControl;
use windows_sys::Win32::System::Ioctl::{
    DUPLICATE_EXTENTS_DATA, FSCTL_DUPLICATE_EXTENTS_TO_FILE, FSCTL_SET_SPARSE,
};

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
        return Err(io::Error::last_os_error())
            .with_context(|| format!("GetDiskFreeSpaceExW {}", dir.display()));
    }
    Ok(free)
}

/// Marks `file`, open for writing, sparse, so that the ranges of it never written stay
/// unallocated: those `set_len` adds, and the all-zero blocks a copy leaves unwritten. A volume
/// that keeps no sparse files (FAT32, exFAT) refuses, and the file then takes its whole length.
pub fn set_sparse(file: &File) -> io::Result<()> {
    control::<(), u8>(file, FSCTL_SET_SPARSE, None, &mut []).map(drop)
}

/// The errors of a refused clone between two volumes: ERROR_NOT_SAME_DEVICE.
pub const APART: &[i32] = &[17];

/// The errors of a refused clone on a file system that makes none: ERROR_INVALID_FUNCTION and
/// ERROR_NOT_SUPPORTED.
pub const UNSUPPORTED: &[i32] = &[1, 50];

/// A volume's flag for block clones (winnt.h).
const FILE_SUPPORTS_BLOCK_REFCOUNTING: u32 = 0x0800_0000;

/// A volume's flag for sparse files (winnt.h).
const FILE_SUPPORTS_SPARSE_FILES: u32 = 0x0000_0040;

/// The most one clone call takes: a gigabyte, a whole number of any volume's clusters.
const CLONE_CHUNK: u64 = 1 << 30;

/// Runs the file system control `code` on `f`, with `input` and room for `output`; the bytes
/// it answered.
fn control<I, O>(f: &File, code: u32, input: Option<&I>, output: &mut [O]) -> io::Result<usize> {
    let mut got = 0u32;
    // SAFETY: input and output are alive for the call, of the sizes given; the call is
    // synchronous on a handle opened without overlapped I/O.
    let ok = unsafe {
        DeviceIoControl(
            f.as_raw_handle(),
            code,
            input.map_or(std::ptr::null(), |i| (i as *const I).cast()),
            input.map_or(0, |_| std::mem::size_of::<I>() as u32),
            output.as_mut_ptr().cast(),
            std::mem::size_of_val(output) as u32,
            &mut got,
            std::ptr::null_mut(),
        )
    } != 0;
    if ok {
        Ok(got as usize)
    } else {
        Err(io::Error::last_os_error())
    }
}

/// `dst`, made empty and sparse, so the blocks a full copy leaves unwritten are holes, and
/// whether it is sparse: a plain file where its volume refuses FSCTL_SET_SPARSE and its flags
/// say it keeps no sparse files (`super::sparse_or_plain`), as exFAT's and FAT32's do.
pub fn create(_from: &File, dst: &Path) -> io::Result<(File, bool)> {
    let f = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(dst)?;
    let sparse = super::sparse_or_plain(set_sparse(&f), || {
        volume(&f).map(|(_, flags)| flags & FILE_SUPPORTS_SPARSE_FILES != 0)
    })?;
    Ok((f, sparse))
}

/// Whether the file at `p` is a plain one where its volume keeps sparse files: one whose holes, if
/// what it was copied from had any, are filled.
pub fn plain_beside_holes(p: &Path) -> io::Result<bool> {
    use std::os::windows::fs::MetadataExt;
    use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_SPARSE_FILE;
    let f = File::open(p)?;
    if f.metadata()?.file_attributes() & FILE_ATTRIBUTE_SPARSE_FILE != 0 {
        return Ok(false);
    }
    Ok(volume(&f)?.1 & FILE_SUPPORTS_SPARSE_FILES != 0)
}

/// The file at `p`, open to free ranges of it ([`punch`]), which no program can write until it is
/// closed: refused where one has it open to write.
pub fn open_to_punch(p: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::FILE_SHARE_READ;
    let mut how = OpenOptions::new();
    how.read(true).write(true).share_mode(FILE_SHARE_READ);
    how.open(p)
}

/// Writes the file `f` to the disk it is on, as [`File::sync_all`] does.
pub(super) fn sync_all(f: &File) -> io::Result<()> {
    f.sync_all()
}

/// Marks the file `f` sparse and frees `ranges` of it, each from its first byte to the one past
/// its last: they read as zeros from then on, the volume takes back each whole unit of its in them
/// (64 KiB on NTFS with clusters of 4 KiB), and the file keeps its length. What was written to the
/// file before is on the drive first, so that a power cut cannot keep the one and lose the other.
/// `go` is asked before each range, and ends it where it says no; how many it freed.
pub fn punch(f: &File, ranges: &[(u64, u64)], go: &dyn Fn() -> bool) -> io::Result<usize> {
    use windows_sys::Win32::System::Ioctl::{FILE_ZERO_DATA_INFORMATION, FSCTL_SET_ZERO_DATA};
    super::synced(f)?;
    set_sparse(f)?;
    for (n, &(from, to)) in ranges.iter().enumerate() {
        if !go() {
            return Ok(n);
        }
        let range = FILE_ZERO_DATA_INFORMATION {
            FileOffset: from as i64,
            BeyondFinalZero: to as i64,
        };
        control::<_, u8>(f, FSCTL_SET_ZERO_DATA, Some(&range), &mut [])?;
    }
    Ok(ranges.len())
}

/// The volume `f` is on: its serial number and its flags.
fn volume(f: &File) -> io::Result<(u32, u32)> {
    use windows_sys::Win32::Storage::FileSystem::GetVolumeInformationByHandleW;
    let (mut serial, mut flags) = (0u32, 0u32);
    // SAFETY: f is open for the call; the buffers left out are null with a size of 0.
    let ok = unsafe {
        GetVolumeInformationByHandleW(
            f.as_raw_handle(),
            std::ptr::null_mut(),
            0,
            &mut serial,
            std::ptr::null_mut(),
            &mut flags,
            std::ptr::null_mut(),
            0,
        )
    } != 0;
    if ok {
        Ok((serial, flags))
    } else {
        Err(io::Error::last_os_error())
    }
}

/// The size of a cluster of the volume `p` is on.
fn cluster_size(p: &Path) -> io::Result<u64> {
    use windows_sys::Win32::Storage::FileSystem::{GetDiskFreeSpaceW, GetVolumePathNameW};
    let wide: Vec<u16> = p.as_os_str().encode_wide().chain([0]).collect();
    let mut root = vec![0u16; 1024];
    // SAFETY: wide is NUL-terminated, and root holds its length in UTF-16 units.
    if unsafe { GetVolumePathNameW(wide.as_ptr(), root.as_mut_ptr(), root.len() as u32) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let (mut sectors, mut bytes, mut free, mut total) = (0u32, 0u32, 0u32, 0u32);
    // SAFETY: root is a NUL-terminated volume path, and each count is a u32 the call fills.
    if unsafe {
        GetDiskFreeSpaceW(
            root.as_ptr(),
            &mut sectors,
            &mut bytes,
            &mut free,
            &mut total,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(u64::from(sectors) * u64::from(bytes))
}

/// Makes `dst` a block clone of `src`, or returns why not: the two are on different volumes
/// (ERROR_NOT_SAME_DEVICE), the volume makes no clones (ERROR_NOT_SUPPORTED), or the clone's
/// own error. A clone is of whole clusters, the last one past the file's end, which the file's
/// length leaves out. It is on the disk before this returns, so that a record written after it
/// names no empty file once the power was cut.
pub fn clone(src: &Path, dst: &Path) -> io::Result<()> {
    let from = File::open(src)?;
    let (to, _) = create(&from, dst)?;
    let ((from_volume, flags), (to_volume, _)) = (volume(&from)?, volume(&to)?);
    if from_volume != to_volume {
        return Err(io::Error::from_raw_os_error(APART[0]));
    }
    if flags & FILE_SUPPORTS_BLOCK_REFCOUNTING == 0 {
        return Err(io::Error::from_raw_os_error(UNSUPPORTED[1]));
    }
    let cluster = cluster_size(src)?;
    let len = from.metadata()?.len();
    super::set_len(&to, len)?;
    let mut at = 0;
    while at < len {
        let count = (len - at).min(CLONE_CHUNK).next_multiple_of(cluster);
        let data = DUPLICATE_EXTENTS_DATA {
            FileHandle: from.as_raw_handle(),
            SourceFileOffset: at as i64,
            TargetFileOffset: at as i64,
            ByteCount: count as i64,
        };
        control::<_, u8>(&to, FSCTL_DUPLICATE_EXTENTS_TO_FILE, Some(&data), &mut [])?;
        at += count;
    }
    super::synced(&to)
}
