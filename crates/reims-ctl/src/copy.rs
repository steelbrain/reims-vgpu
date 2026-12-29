//! Copying an image into a VM's directory: a reflink (Linux's btrfs and XFS) or a clone (APFS, and
//! Windows' ReFS, a Dev Drive's file system), which shares the source's blocks and takes no time
//! whatever its size, where the source and the copy are on one file system that makes them; else
//! a full copy, which reads and writes every byte. A long full copy says so before it starts,
//! with how much it copies and why it is no reflink, then how far it is, as reims-util's
//! downloads do (reims_util.rs). Either way the copy is the source's bytes, its holes kept, and a
//! file of its own: a write to one leaves the other as it was.
//!
//! Measured with copies of a 57.9 GB qcow2 between two directories of one btrfs subvolume (Linux
//! 7.3.1, 2026-11-08): a reflink took 119 ms where it had 11,477 extents, and 785 ms where it had
//! 110,874.

use crate::os::FileExt;
use crate::paths;
use crate::reims_util::size;
use crate::work::Paced;
use anyhow::{Context, Result};
use reims_restore::asif::Asif;
use reims_restore::source::ReadAt;
use reims_restore::sys::{APART, UNSUPPORTED, create, steps, synced};
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(unix)]
mod unix;
#[cfg(unix)]
pub(crate) use unix::data_ranges;
#[cfg(unix)]
use unix::file_system;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub use reims_restore::sys::{open_to_punch, plain_beside_holes, punch};
#[cfg(windows)]
pub(crate) use windows::data_ranges;
#[cfg(windows)]
use windows::file_system;

/// A full copy of more data than this says so first, and then how far it is: at an NVMe drive's
/// 2 GB/s, a gigabyte takes half a second. An OpenCore image or OVMF, a few megabytes, copies
/// without a word.
const LONG: u64 = 1_000_000_000;

/// The type of the file system the directory `dir` is on, as the host names it: Linux's mount
/// table (btrfs, ext4, vfat), macOS's statfs (apfs, exfat, msdos), Windows' volume (NTFS, ReFS,
/// FAT32). None where the host gives none, or `dir` does not exist.
pub fn file_system_of(dir: &Path) -> Option<String> {
    file_system(dir)
}

/// Copies `src` to `dst`, a file that does not exist yet, with `src`'s permissions: a reflink or
/// clone where the file system makes one, else a full copy, which `progress` hears of first where
/// it is long, with its size and why it is no reflink, and then how far it is. A full copy is
/// refused before it writes anything where `dst`'s file system has less room than `src` has data
/// ([`least_bytes`]), or than its whole length where it keeps no sparse files ([`HOLELESS`]), and one
/// that fails leaves no `dst`. Either is on the disk once made: a record written after it
/// and synced is not kept by a power cut that loses the copy's bytes, which ext4 and XFS else
/// write up to half a minute later.
pub fn file(src: &Path, dst: &Path, progress: &mut dyn FnMut(&str)) -> Result<()> {
    image(src, dst, progress, &AtomicBool::new(false))
}

/// [`file()`], for a disk's image, whose full copy can take minutes: it stops once `cancel` is
/// set, and leaves no `dst` then.
pub fn image(
    src: &Path,
    dst: &Path,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<()> {
    copy(src, dst, LONG, progress, cancel)
}

/// What a full copy of a file named `name`, with `bytes` of data, says before it starts: `why` it
/// is no reflink.
pub fn in_full(name: &str, bytes: u64, why: &str) -> String {
    format!(
        "copying {name} in full, {} of data, not as a reflink: {why}",
        size(bytes)
    )
}

/// [`reims_restore::sys::clone`], a step of the copy's.
fn clone(src: &Path, dst: &Path) -> io::Result<()> {
    steps::step("clone", src)?;
    reims_restore::sys::clone(src, dst)
}

/// [`image`], where a full copy of more than `long` bytes of data is told.
fn copy(
    src: &Path,
    dst: &Path,
    long: u64,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<()> {
    #[cfg(test)]
    let clone = |src: &Path, dst: &Path| {
        if IN_FULL.with(std::cell::Cell::get) {
            return Err(io::Error::from_raw_os_error(UNSUPPORTED[0]));
        }
        clone(src, dst)
    };
    copy_with(src, dst, long, &clone, &Room::of, progress, cancel)
}

/// The file systems that keep no sparse files, as each host names them ([`file_system_of`]), in
/// small letters: a file takes its whole length there, whatever its holes.
const HOLELESS: [&str; 7] = ["exfat", "vfat", "msdos", "fat32", "fat", "hfs", "hfsplus"];

/// What a directory's file system has for a copy.
struct Room {
    free: u64,
    /// Whether it keeps sparse files, as one that isn't known is taken to.
    holes: bool,
}

impl Room {
    fn of(dir: &Path) -> Result<Room> {
        let fs = file_system(dir).unwrap_or_default().to_lowercase();
        Ok(Room {
            free: reims_restore::pipeline::free_space(dir)?,
            holes: !HOLELESS.contains(&fs.as_str()),
        })
    }
}

/// [`copy`], making the reflink or clone with `clone` and reading what room there is with `room`. Any
/// refusal of a reflink falls back to the full copy, whatever its error: the error only says why
/// in what the copy tells.
fn copy_with(
    src: &Path,
    dst: &Path,
    long: u64,
    clone: &dyn Fn(&Path, &Path) -> io::Result<()>,
    room: &dyn Fn(&Path) -> Result<Room>,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<()> {
    let refused = match clone(src, dst) {
        Ok(()) => return Ok(()),
        Err(e) => e,
    };
    let _ = steps::remove_file(dst);
    let dir = dst.parent().unwrap_or(dst);
    let (mut need, room) = (data_bytes(src)?, room(dir)?);
    if room.holes
        && need > room.free
        && let Some(least) = least_bytes(src, room.free, progress, cancel)?
    {
        need = least;
    }
    fits(src, need, std::fs::metadata(src)?.len(), dst, &room)?;
    let why = Why::of(&refused, src, dst);
    if need <= long {
        return copy_all(src, dst, &why.short(), need, &mut |_| {}, cancel);
    }
    progress(&in_full(&paths::file_name(src), need, &why.note(src, dst)));
    copy_all(src, dst, &why.short(), need, progress, cancel)
}

/// The bytes a full copy of `src` writes, its blocks of zeros left out, where they are `room` at
/// most; None where they are more. A disk's holes are zeros in full once it was on a drive that
/// keeps no sparse files, and [`data_bytes`] counts those as data. This reads `src`, which can take
/// minutes, so it is for a copy that would be refused else. `progress` hears how far it is, and it
/// stops once `cancel` is set.
fn least_bytes(
    src: &Path,
    room: u64,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<Option<u64>> {
    let name = paths::file_name(src);
    let fail = || format!("read {}", src.display());
    let from = steps::open(src).with_context(fail)?;
    let ranges = data_ranges(&from, from.metadata().with_context(fail)?.len());
    let total: u64 = ranges.iter().map(|(a, b)| b - a).sum();
    let (mut buf, mut read, mut least) = (vec![0u8; 1 << 20], 0u64, 0u64);
    let mut shown = Paced::default();
    for (start, end) in ranges {
        let mut at = start;
        while at < end {
            if cancel.load(Ordering::SeqCst) {
                return Err(stopped(&name));
            }
            let pct = (read * 100).checked_div(total).unwrap_or(100);
            if shown.due(pct, false) {
                progress(&format!(
                    "reading {name} for the zeros a copy leaves out, as there isn't room for all \
                     of it: {pct}% of {}",
                    size(total)
                ));
            }
            let n = ((end - at) as usize).min(buf.len());
            ReadAt::read_exact_at(&from, at, &mut buf[..n]).with_context(fail)?;
            if !zeros(&buf[..n]) {
                let held = buf[..n].chunks(BLOCK).filter(|b| !zeros(b));
                least += held.map(|b| b.len() as u64).sum::<u64>();
            }
            if least > room {
                return Ok(None);
            }
            at += n as u64;
            read += n as u64;
        }
    }
    Ok(Some(least))
}

/// What a copy of the file `name` that was stopped ends with.
fn stopped(name: &str) -> anyhow::Error {
    anyhow::anyhow!("the copy of {name} was stopped")
}

/// Refuses the copy to `dst` of the disk in `src`, `len` bytes long with `need` bytes of data, where
/// `room` has too little for it.
fn fits(src: &Path, need: u64, len: u64, dst: &Path, room: &Room) -> Result<()> {
    let name = paths::file_name(src);
    let free = size(room.free);
    if !room.holes && len > room.free {
        let whole = no_holes(dst, len);
        anyhow::bail!("not enough space to copy {name}: {whole}, and it has {free} free");
    }
    if need > room.free {
        anyhow::bail!(
            "not enough space to copy {name}: it holds {} of data, and {} has {free} free",
            size(need),
            paths::tilde(dst.parent().unwrap_or(dst)),
        );
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// Whether [`without_reflinks`] runs on this thread.
    static IN_FULL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with every copy on this thread a full one, as on ext4.
#[cfg(test)]
pub(crate) fn all_in_full<T>(f: impl FnOnce() -> T) -> T {
    IN_FULL.with(|full| full.set(true));
    let out = f();
    IN_FULL.with(|full| full.set(false));
    out
}

/// Runs `f` with every copy on this thread a full one ([`all_in_full`]): what it gives, and what it
/// wrote to the disk ([`syncs::watch`]).
///
/// [`syncs::watch`]: reims_restore::sys::syncs::watch
#[cfg(test)]
pub(crate) fn without_reflinks<T>(
    f: impl FnOnce() -> T,
) -> (T, Vec<reims_restore::sys::syncs::Synced>) {
    all_in_full(|| reims_restore::sys::syncs::watch(f))
}

/// What a long full copy to `dst`, `len` bytes long, says where its file system keeps no sparse
/// files ([`create`]): the copy takes its whole length there.
fn no_holes(dst: &Path, len: u64) -> String {
    let dir = dst.parent().unwrap_or(dst);
    let fs = file_system(dir).unwrap_or_else(|| "its file system".into());
    format!(
        "{fs}, which {} is on, keeps no sparse files: the copy takes its whole length there, {}",
        paths::tilde(dir),
        size(len)
    )
}

/// Makes `dst`, a file that does not exist yet, a reflink or clone of `src`; else why not, in a
/// few words ("ext4 makes no reflinks"), and no `dst` is left.
pub fn reflink(src: &Path, dst: &Path) -> std::result::Result<(), String> {
    match clone(src, dst) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = steps::remove_file(dst);
            Err(Why::of(&e, src, dst).short())
        }
    }
}

/// Whether a file in the directory `from` can be made a reflink or clone in the directory `to`,
/// tried with a file of a few bytes made for it and removed; else why not, as [`reflink`] says.
pub fn reflinks_between(from: &Path, to: &Path) -> std::result::Result<(), String> {
    let tag = format!(".reims-ctl-reflink-{}", std::process::id());
    let (a, b) = (from.join(&tag), to.join(format!("{tag}.copy")));
    std::fs::write(&a, b"reflink").map_err(|e| format!("could not write {}: {e}", a.display()))?;
    let r = reflink(&a, &b);
    let _ = steps::remove_file(&a);
    let _ = steps::remove_file(&b);
    r
}

/// The most a full copy of `src` writes: the bytes of its parts that hold data, its holes left out.
pub fn data_bytes(src: &Path) -> Result<u64> {
    let fail = || format!("open {}", src.display());
    #[cfg(windows)]
    if let Some(held) = windows::held(src).with_context(fail)? {
        return Ok(held);
    }
    let f = steps::open(src).with_context(fail)?;
    let len = f.metadata()?.len();
    Ok(data_ranges(&f, len).iter().map(|(a, b)| b - a).sum())
}

/// Whether `bytes`, a mebibyte at most, are all zeros. It compares them at once, as a disk's holes
/// are read on Windows, tens of gigabytes long.
pub(crate) fn zeros(bytes: &[u8]) -> bool {
    static ZEROS: [u8; 1 << 20] = [0; 1 << 20];
    bytes == &ZEROS[..bytes.len()]
}

/// A full copy of `src` to `dst`, a file that does not exist yet, where no reflink is made, `why`
/// in a few words ([`reflink`]): only the parts of `src` that hold data are read and written, and
/// its holes, and blocks of zeros, stay holes in `dst`. `progress` hears each whole percent of the
/// parts read, at most once a second but for the first and the last, with `why` and the size of the
/// data ([`data_bytes`]), as [`in_full`] names it. It stops once `cancel` is set. A copy that fails
/// or stops leaves no `dst`; one that is made is on the disk.
pub fn full_copy(
    src: &Path,
    dst: &Path,
    why: &str,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<()> {
    copy_all(src, dst, why, data_bytes(src)?, progress, cancel)
}

/// [`full_copy`] of a `src` that holds `data` bytes of data, as `progress` is told.
fn copy_all(
    src: &Path,
    dst: &Path,
    why: &str,
    data: u64,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<()> {
    let fail = || format!("could not copy {} to {}", src.display(), dst.display());
    let from = steps::open(src).with_context(fail)?;
    let len = from.metadata().with_context(fail)?.len();
    let ranges = data_ranges(&from, len);
    let what = format!("{} in full ({why})", paths::file_name(src));
    written(
        src, &from, &from, &ranges, &what, data, dst, progress, cancel,
    )
}

/// Makes `dst`, a file that does not exist yet, the disk `disk` that the ASIF image `src` holds,
/// as [`full_copy`] copies one: refused before it writes anything where `dst`'s file system has
/// less room than the disk has data.
pub fn unpacked(
    src: &Path,
    disk: &Asif<File>,
    dst: &Path,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<()> {
    let ranges = disk.ranges()?;
    let dir = dst.parent().unwrap_or(dst);
    let need = ranges.iter().map(|(a, b)| b - a).sum();
    fits(src, need, disk.len(), dst, &Room::of(dir)?)?;
    let from = steps::open(src).with_context(|| format!("open {}", src.display()))?;
    let what = paths::file_name(src);
    written(
        src, &from, disk, &ranges, &what, need, dst, progress, cancel,
    )
}

/// Makes `dst` a file with what `disk` has, the disk in the image `src`, `from`, whose `ranges` hold
/// data. `what` names the copy as `progress` hears of it, and `data` is its size there: less than the
/// `ranges` where they hold zeros.
#[allow(clippy::too_many_arguments)]
fn written(
    src: &Path,
    from: &File,
    disk: &dyn ReadAt,
    ranges: &[(u64, u64)],
    what: &str,
    data: u64,
    dst: &Path,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<()> {
    let fail = || format!("could not copy {} to {}", src.display(), dst.display());
    let len = disk.len();
    let (to, sparse) = steps::step("create", dst)
        .and_then(|()| create(from, dst))
        .with_context(fail)?;
    if !sparse {
        progress(&no_holes(dst, len));
    }
    let total: u64 = ranges.iter().map(|(a, b)| b - a).sum();
    let name = paths::file_name(src);
    let mut shown = Paced::default();
    let mut copied = |done: u64| {
        let pct = (done.min(total) * 100).checked_div(total).unwrap_or(100);
        if shown.due(pct, pct == 100) {
            progress(&format!("copying {what}: {pct}% of {}", size(data)));
        }
    };
    let r = full(disk, &to, ranges, len, &mut copied, cancel).and_then(|()| synced(&to));
    drop(to);
    if let Err(e) = r {
        let _ = steps::remove_file(dst);
        if e.kind() == io::ErrorKind::Interrupted {
            return Err(stopped(&name));
        }
        return Err(e).with_context(fail);
    }
    Ok(())
}

/// The blocks a full copy looks at for zeros.
const BLOCK: usize = 4096;

/// Copies `ranges` of `from` to `to`, then makes `to` `len` bytes long; `copied` hears how many
/// bytes of the ranges are copied, from 0. Blocks of zeros are left holes, as `cp --sparse=always`
/// leaves them. Once `cancel` is set, it stops with an error of kind `Interrupted`.
fn full(
    from: &dyn ReadAt,
    to: &File,
    ranges: &[(u64, u64)],
    len: u64,
    copied: &mut dyn FnMut(u64),
    cancel: &AtomicBool,
) -> io::Result<()> {
    let mut buf = vec![0u8; 1 << 20];
    let mut done = 0;
    copied(0);
    for &(start, end) in ranges {
        let mut at = start;
        while at < end {
            if cancel.load(Ordering::SeqCst) {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "stopped"));
            }
            let n = ((end - at) as usize).min(buf.len());
            from.read_exact_at(at, &mut buf[..n])?;
            // Each run of blocks not all zeros, written at once.
            let mut run: Option<usize> = None;
            let blocks = if zeros(&buf[..n]) { 0 } else { n };
            for (i, block) in buf[..blocks].chunks(BLOCK).enumerate() {
                match (zeros(block), run) {
                    (false, None) => run = Some(i * BLOCK),
                    (true, Some(r)) => {
                        to.write_all_at(&buf[r..i * BLOCK], at + r as u64)?;
                        run = None;
                    }
                    _ => {}
                }
            }
            if let Some(r) = run {
                to.write_all_at(&buf[r..n], at + r as u64)?;
            }
            at += n as u64;
            done += n as u64;
            copied(done);
        }
    }
    reims_restore::sys::set_len(to, len)
}

/// Why a copy is no reflink, from the file system's refusal of one.
#[derive(Debug, PartialEq, Eq)]
enum Why {
    /// The source is on the first file system, and the copy on the second.
    Apart(String, String),
    /// Their file system makes none.
    Unsupported(String),
    /// Their file system refused one, with this error.
    Refused(String, String),
}

impl Why {
    fn of(e: &io::Error, src: &Path, dst: &Path) -> Why {
        let fs = |p: &Path| {
            p.parent()
                .and_then(file_system)
                .unwrap_or_else(|| "its file system".into())
        };
        Why::from_error(e, fs(src), fs(dst))
    }

    /// From `e`, how a reflink of a file on `from` to one on `to` ended.
    fn from_error(e: &io::Error, from: String, to: String) -> Why {
        match e.raw_os_error() {
            Some(c) if APART.contains(&c) => Why::Apart(from, to),
            Some(c) if UNSUPPORTED.contains(&c) => Why::Unsupported(from),
            _ => Why::Refused(from, e.to_string()),
        }
    }

    /// Why a full copy of `src` to `dst` is no reflink, as it says before it starts.
    fn note(&self, src: &Path, dst: &Path) -> String {
        let dir = |p: &Path| paths::tilde(p.parent().unwrap_or(p));
        match self {
            Why::Apart(a, b) => format!(
                "{} and {} are different file systems ({a} and {b}), and a reflink is made \
                 within one",
                dir(src),
                dir(dst)
            ),
            Why::Unsupported(fs) => format!("{fs}, which {} is on, makes none", dir(src)),
            Why::Refused(fs, e) => format!("{fs} refused one: {e}"),
        }
    }

    /// Why, in the few words each step of the copy says.
    fn short(&self) -> String {
        match self {
            Why::Apart(..) => "different file systems".into(),
            Why::Unsupported(fs) => format!("{fs} makes no reflinks"),
            Why::Refused(fs, _) => format!("{fs} refused a reflink"),
        }
    }
}

/// The type of the mount `path`, absolute and with no symbolic links, is on, by `mountinfo`, as
/// /proc/self/mountinfo lists the mounts: the last on the longest mount point above it, which is
/// the one over the others there.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn mount_type(mountinfo: &str, path: &Path) -> Option<String> {
    let mut best: Option<(usize, &str)> = None;
    for line in mountinfo.lines() {
        let Some((mount, rest)) = line.split_once(" - ") else {
            continue;
        };
        let (Some(point), Some(fs)) = (mount.split(' ').nth(4), rest.split(' ').next()) else {
            continue;
        };
        let point = unescape(point);
        if path.starts_with(&point) && best.is_none_or(|(n, _)| point.len() >= n) {
            best = Some((point.len(), fs));
        }
    }
    best.map(|(_, fs)| fs.to_string())
}

/// A mount point as mountinfo writes it, where a space, tab, newline or backslash is `\` and its
/// three octal digits.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn unescape(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b.get(i + 1..i + 4) {
            Some(d) if b[i] == b'\\' && d.iter().all(|c| (b'0'..=b'7').contains(c)) => {
                out.push((d[0] - b'0') * 64 + (d[1] - b'0') * 8 + (d[2] - b'0'));
                i += 4;
            }
            _ => {
                out.push(b[i]);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn dir(base: &Path, tag: &str) -> PathBuf {
        let d = base.join(format!("reims-ctl-copy-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Nothing makes a file longer but `reims_restore::sys::set_len`, the tests included: a file
    /// made long without it takes its whole length on NTFS, where a disk of 32 GiB fills a drive,
    /// and nothing shows it on another file system. Another project's code (`vendor`) makes none of
    /// ours long.
    #[test]
    fn files_are_made_long_with_holes() {
        const CALL: &str = concat!(".set", "_len(");
        let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let mut dirs: Vec<PathBuf> = ["reims-ctl", "reims-ctl-gui", "reims-restore"]
            .map(|c| crates.join(c))
            .into();
        let (mut read, mut found) = (0, Vec::new());
        while let Some(dir) = dirs.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    if !path.ends_with("target") && !path.ends_with("vendor") {
                        dirs.push(path);
                    }
                } else if path.extension().is_some_and(|e| e == "rs") {
                    read += 1;
                    let text = std::fs::read_to_string(&path).unwrap();
                    let calls = text.lines().filter(|l| l.contains(CALL));
                    let name = paths::file_name(&path);
                    found.extend(calls.map(|l| format!("{name}: {}", l.trim())));
                }
            }
        }
        assert!(read > 100, "{read} files");
        found.sort();
        // The one that marks the file first, and one that empties a file.
        let known = [("release.rs", "0)?;"), ("sys.rs", "len)")];
        let known = known.map(|(name, rest)| format!("{name}: file{CALL}{rest}"));
        assert_eq!(found, known, "use reims_restore::sys::set_len");
    }

    /// A copy is on the disk whole once made, a reflink where the file system makes one, and a
    /// full copy: what names it after that names no empty file once the power was cut.
    #[test]
    fn a_copy_is_on_the_disk_once_made() {
        use reims_restore::sys::syncs::{Holds, Synced, watch};
        let d = dir(&std::env::temp_dir(), "synced");
        let src = d.join("src");
        std::fs::write(&src, b"a VM's file").unwrap();
        let whole = |name: &str| Synced {
            path: std::fs::canonicalize(&d).unwrap().join(name),
            holds: Holds::Bytes(b"a VM's file".to_vec()),
        };
        let make = |name: &str| file(&src, &d.join(name), &mut |_| {}).unwrap();
        assert_eq!(watch(|| make("made")).1, [whole("made")]);
        assert_eq!(without_reflinks(|| make("full")).1, [whole("full")]);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A file of `len` bytes: data at 0, a run of zeros, then a hole to the end.
    fn sparse_file(p: &Path, len: u64) -> Vec<u8> {
        let f = File::create(p).unwrap();
        reims_restore::sys::set_len(&f, len).unwrap();
        let data: Vec<u8> = (0..300_000u32).map(|i| (i * 7 + 1) as u8).collect();
        f.write_all_at(&data, 0).unwrap();
        f.write_all_at(&[0u8; 65536], data.len() as u64).unwrap();
        f.write_all_at(b"tail", len / 2).unwrap();
        crate::os::set_mode(p, 0o640).unwrap();
        std::fs::read(p).unwrap()
    }

    /// A long full copy to a file system that keeps no sparse files says so once, after it says
    /// it copies in full, with the length the copy takes.
    #[test]
    fn a_copy_without_holes_says_it_takes_its_whole_length() {
        let d = dir(&std::env::temp_dir(), "noholes");
        let said = no_holes(&d.join("disk.img"), 64 << 30);
        let fs = file_system(&d).unwrap_or_else(|| "its file system".into());
        assert_eq!(
            said,
            format!(
                "{fs}, which {} is on, keeps no sparse files: the copy takes its whole length \
                 there, {}",
                paths::tilde(&d),
                size(64 << 30)
            )
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A refusal names why: the file systems differ, theirs makes no reflinks, or theirs refused
    /// one for a reason of its own, which it gives.
    #[test]
    fn a_refused_reflink_says_why() {
        let why = |code, a: &str, b: &str| {
            Why::from_error(&io::Error::from_raw_os_error(code), a.into(), b.into())
        };
        let (src, dst) = (
            paths::home().join("vms/old/disk.qcow2"),
            paths::home().join(".local/share/reims-ctl/vms/mac/disk.qcow2"),
        );
        // The paths as the host writes them (paths::tilde).
        let host = |s: &str| s.replace('/', std::path::MAIN_SEPARATOR_STR);
        let apart = why(APART[0], "ext4", "btrfs");
        assert_eq!(apart, Why::Apart("ext4".into(), "btrfs".into()));
        let note = "~/vms/old and ~/.local/share/reims-ctl/vms/mac are different file systems \
                    (ext4 and btrfs), and a reflink is made within one";
        assert_eq!(apart.note(&src, &dst), host(note));
        assert_eq!(apart.short(), "different file systems");
        for &code in UNSUPPORTED {
            let none = why(code, "ext4", "ext4");
            assert_eq!(none, Why::Unsupported("ext4".into()));
            assert_eq!(
                none.note(&src, &dst),
                host("ext4, which ~/vms/old is on, makes none")
            );
            assert_eq!(none.short(), "ext4 makes no reflinks");
        }
        #[cfg(unix)]
        let other = libc::EINVAL;
        // ERROR_INVALID_PARAMETER.
        #[cfg(windows)]
        let other = 87;
        let refused = why(other, "btrfs", "btrfs");
        let e = io::Error::from_raw_os_error(other).to_string();
        assert_eq!(refused, Why::Refused("btrfs".into(), e.clone()));
        assert_eq!(refused.note(&src, &dst), format!("btrfs refused one: {e}"));
        assert_eq!(refused.short(), "btrfs refused a reflink");
    }

    /// A refused reflink falls back to a full copy, the source's bytes and holes, whatever the
    /// refusal's error, on any file system: one that makes none (ext4's `EOPNOTSUPP`, here as
    /// the host's own code), one whose error names no reason of the list, and one with no OS
    /// error at all. The refusal leaves its empty file behind, as Linux's does, which the full
    /// copy writes over.
    #[test]
    fn a_refused_reflink_falls_back_to_a_full_copy_whatever_its_error() {
        let d = dir(&std::env::temp_dir(), "refused");
        let bytes = sparse_file(&d.join("src"), 4 << 20);
        #[cfg(unix)]
        const OTHER: i32 = libc::EINVAL;
        // ERROR_INVALID_PARAMETER.
        #[cfg(windows)]
        const OTHER: i32 = 87;
        type Refusal = fn() -> io::Error;
        let unsupported: Refusal = || io::Error::from_raw_os_error(UNSUPPORTED[0]);
        let refusals: [(Refusal, &str); 3] = [
            (unsupported, "makes none"),
            (|| io::Error::from_raw_os_error(OTHER), "refused one"),
            (|| io::Error::other("no reflink here"), "refused one"),
        ];
        for (i, (error, says)) in refusals.into_iter().enumerate() {
            let dst = d.join(format!("copy-{i}"));
            let refuse = |_: &Path, to: &Path| -> io::Result<()> {
                std::fs::write(to, b"")?;
                Err(error())
            };
            let mut seen = Vec::new();
            let mut say = |s: &str| seen.push(s.to_string());
            let (room, go) = (|_: &Path| Ok(roomy(u64::MAX)), AtomicBool::new(false));
            copy_with(&d.join("src"), &dst, 0, &refuse, &room, &mut say, &go).unwrap();
            assert_eq!(std::fs::read(&dst).unwrap(), bytes, "{i}");
            let said = seen.first().map(String::as_str).unwrap_or("");
            assert!(said.starts_with("copying src in full, "), "{i}: {seen:?}");
            assert!(said.contains(says), "{i}: {said}");
            assert!(seen.last().unwrap().contains("100% of"), "{i}: {seen:?}");
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A full copy asks for the room its data takes first and, stopped (Ctrl-C), removes what it
    /// wrote: either way nothing is left at the copy's path, nor where the source is gone. With
    /// the room, it is the source's bytes.
    #[test]
    fn a_copy_leaves_nothing_where_it_is_refused_or_stopped() {
        let d = dir(&std::env::temp_dir(), "image");
        let bytes = sparse_file(&d.join("src"), 4 << 20);
        let need = data_bytes(&d.join("src")).unwrap();
        assert!(
            need >= 300_000,
            "{need} bytes, without what was just written"
        );
        // APFS fills holes as small as these.
        #[cfg(not(target_os = "macos"))]
        assert!(need < bytes.len() as u64, "{need} bytes, with its holes");
        // One whose holes were filled may be written whole.
        #[cfg(windows)]
        {
            std::fs::write(d.join("filled"), &bytes).unwrap();
            let filled = data_bytes(&d.join("filled")).unwrap();
            assert_eq!(filled, bytes.len() as u64);
        }
        let dst = d.join("dst");
        let copied = |room: u64, cancel: bool| {
            // The refusal leaves its empty file behind, as Linux's does.
            let refuse = |_: &Path, to: &Path| -> io::Result<()> {
                std::fs::write(to, b"")?;
                Err(io::Error::from_raw_os_error(UNSUPPORTED[0]))
            };
            let cancel = AtomicBool::new(cancel);
            let room = |_: &Path| Ok(roomy(room));
            let src = d.join("src");
            copy_with(&src, &dst, LONG, &refuse, &room, &mut |_| {}, &cancel)
        };
        // Less than its bytes that aren't zeros, which are all a copy writes.
        let e = copied(299_999, false).unwrap_err().to_string();
        assert!(
            e.starts_with("not enough space to copy src: it holds "),
            "{e}"
        );
        assert!(!dst.exists());
        let e = copied(need, true).unwrap_err().to_string();
        assert_eq!(e, "the copy of src was stopped");
        assert!(!dst.exists());
        file(&d.join("gone"), &dst, &mut |_| {}).unwrap_err();
        assert!(!dst.exists());
        copied(need, false).unwrap();
        assert_eq!(std::fs::read(&dst).unwrap(), bytes);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// `free` bytes on a file system that keeps sparse files.
    fn roomy(free: u64) -> Room {
        Room { free, holes: true }
    }

    /// A copy to a file system that keeps no sparse files takes the disk's whole length there, so it
    /// is refused at once where that doesn't fit, whatever holes or zeros the disk has: it reads
    /// nothing and writes nothing before.
    #[test]
    fn a_copy_without_holes_is_refused_by_its_whole_length() {
        let d = dir(&std::env::temp_dir(), "whole");
        let bytes = sparse_file(&d.join("sparse"), 4 << 20);
        std::fs::write(d.join("filled"), &bytes).unwrap();
        let (dst, len) = (d.join("dst"), bytes.len() as u64);
        for name in ["sparse", "filled"] {
            let copied = |free: u64| {
                let refuse = |_: &Path, _: &Path| Err(io::Error::from_raw_os_error(UNSUPPORTED[0]));
                let room = |_: &Path| Ok(Room { free, holes: false });
                let (mut said, go) = (Vec::new(), AtomicBool::new(false));
                let mut say = |s: &str| said.push(s.to_owned());
                let made = copy_with(&d.join(name), &dst, 0, &refuse, &room, &mut say, &go);
                (made.map_err(|e| e.to_string()), said)
            };
            let (made, said) = copied(len - 1);
            let e = made.unwrap_err();
            let start = format!("not enough space to copy {name}: ");
            assert!(e.starts_with(&start), "{e}");
            assert!(e.contains(&no_holes(&dst, len)), "{e}");
            assert_eq!(said, [""; 0]);
            assert!(!dst.exists());
            copied(len).0.unwrap();
            assert_eq!(std::fs::read(&dst).unwrap(), bytes);
            std::fs::remove_file(&dst).unwrap();
        }
        // What the hosts call the file systems of the drives VMs are carried on.
        for fs in ["exFAT", "FAT32", "vfat", "exfat", "msdos"] {
            assert!(HOLELESS.contains(&fs.to_lowercase().as_str()), "{fs}");
        }
        for fs in ["btrfs", "ext4", "xfs", "apfs", "NTFS", "ReFS", "tmpfs"] {
            assert!(!HOLELESS.contains(&fs.to_lowercase().as_str()), "{fs}");
        }
        assert!(Room::of(&d).unwrap().free > 0);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A disk whose holes are zeros in full, as a drive that keeps no sparse files leaves them, is
    /// copied where the rest of it fits, each line naming that size, and refused by its whole size
    /// where that doesn't fit either. It is read for its zeros only where there is no room for all
    /// of it.
    #[test]
    fn a_disk_of_filled_holes_is_copied_where_its_data_fits() {
        let d = dir(&std::env::temp_dir(), "filled");
        let bytes = sparse_file(&d.join("sparse"), 4 << 20);
        let (src, dst) = (d.join("src"), d.join("dst"));
        std::fs::write(&src, &bytes).unwrap();
        // 300,000 bytes from its start, and four in its middle.
        let least = 75 * BLOCK as u64;
        let copied = |room: u64, cancel: bool| {
            let refuse = |_: &Path, _: &Path| Err(io::Error::from_raw_os_error(UNSUPPORTED[0]));
            let (room, cancel) = (|_: &Path| Ok(roomy(room)), AtomicBool::new(cancel));
            let mut said = Vec::new();
            let mut say = |s: &str| said.push(s.to_owned());
            let made = copy_with(&src, &dst, 0, &refuse, &room, &mut say, &cancel);
            (made.map_err(|e| e.to_string()), said)
        };
        let reading = "reading src for the zeros a copy leaves out";
        let (made, said) = copied(least, false);
        made.unwrap();
        assert_eq!(std::fs::read(&dst).unwrap(), bytes);
        assert!(said[0].starts_with(reading), "{said:?}");
        let first = format!("copying src in full, {} of data", size(least));
        assert!(said[1].starts_with(&first), "{said:?}");
        assert!(said[2..].iter().all(|l| l.ends_with(&size(least))));
        std::fs::remove_file(&dst).unwrap();

        let whole = size(bytes.len() as u64);
        let (made, _) = copied(least - 1, false);
        let e = made.unwrap_err();
        assert!(e.contains(&format!("it holds {whole} of data")), "{e}");
        assert_eq!(
            copied(least, true).0.unwrap_err(),
            "the copy of src was stopped"
        );
        assert!(!dst.exists());

        let (made, said) = copied(bytes.len() as u64, false);
        made.unwrap();
        assert!(!said.iter().any(|l| l.starts_with(reading)), "{said:?}");
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A path's file system is the last mount on the longest mount point above it, whose escapes
    /// are undone.
    #[test]
    fn the_mount_table_names_the_file_system_a_path_is_on() {
        let mounts = "\
22 1 0:21 /@ / rw,noatime shared:1 - btrfs /dev/nvme0n1p2 rw,compress=zstd:1
23 22 0:22 / /tmp rw,noatime shared:5 - tmpfs tmpfs rw,inode64
24 22 0:21 /@home /home rw,noatime shared:2 - btrfs /dev/nvme0n1p2 rw
25 24 8:1 / /home/u/my\\040vms rw,relatime shared:9 - ext4 /dev/sda1 rw
26 23 0:30 / /tmp rw,relatime shared:6 - ramfs ramfs rw
";
        let fs = |p: &str| mount_type(mounts, Path::new(p));
        assert_eq!(fs("/home/u/vms/disk.qcow2").as_deref(), Some("btrfs"));
        assert_eq!(fs("/home/u/my vms/disk.qcow2").as_deref(), Some("ext4"));
        assert_eq!(fs("/home/u/my vmsx").as_deref(), Some("btrfs"));
        assert_eq!(fs("/tmp/x").as_deref(), Some("ramfs"));
        assert_eq!(fs("/usr").as_deref(), Some("btrfs"));
        assert_eq!(unescape("a\\134b\\011c\\0"), "a\\b\tc\\0");
    }

    /// A full copy is the source's bytes and length, its holes and zeros left holes, with its
    /// permissions, and says how far it is from 0 to all of the data.
    #[test]
    fn a_full_copy_keeps_the_bytes_and_the_holes() {
        let d = dir(&std::env::temp_dir(), "full");
        let len = 64 << 20;
        let bytes = sparse_file(&d.join("src"), len);
        let from = File::open(d.join("src")).unwrap();
        let (to, sparse) = create(&from, &d.join("dst")).unwrap();
        assert!(sparse);
        let ranges = data_ranges(&from, len);
        let mut seen = Vec::new();
        let go = AtomicBool::new(false);
        full(&from, &to, &ranges, len, &mut |n| seen.push(n), &go).unwrap();
        assert_eq!(std::fs::read(d.join("dst")).unwrap(), bytes);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let meta = std::fs::metadata(d.join("dst")).unwrap();
            assert_eq!(meta.mode() & 0o777, 0o640);
            assert!(
                meta.blocks() * 512 < 8 << 20,
                "{} bytes",
                meta.blocks() * 512
            );
        }
        // What the file system holds of the copy, a sparse file.
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            use windows_sys::Win32::Storage::FileSystem::GetCompressedFileSizeW;
            let path: Vec<u16> = d.join("dst").as_os_str().encode_wide().chain([0]).collect();
            let mut high = 0u32;
            // SAFETY: path is NUL-terminated; the call fills `high`.
            let low = unsafe { GetCompressedFileSizeW(path.as_ptr(), &mut high) };
            let held = (u64::from(high) << 32) | u64::from(low);
            assert!(held < 8 << 20, "{held} bytes");
        }
        let total: u64 = ranges.iter().map(|(a, b)| b - a).sum();
        assert_eq!(seen.first(), Some(&0));
        assert_eq!(seen.last(), Some(&total));
        assert!(seen.windows(2).all(|w| w[0] < w[1]), "{seen:?}");
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A copy within a directory of btrfs, APFS or ReFS is a reflink or clone, and says
    /// nothing; one within tmpfs or NTFS, which make none, is a full copy that says so; one
    /// between file systems of two types is a full copy that says they differ. Each is the
    /// source's bytes. The test copies within and between the temporary directory, the test's
    /// own, on Linux /dev/shm, and on Windows the user's own temporary directory where the
    /// process's is elsewhere: one APFS volume on a Mac, btrfs and tmpfs on the Linux hosts that
    /// check it, and ReFS (a Dev Drive) and NTFS on the Windows one.
    #[test]
    fn a_copy_is_a_reflink_where_it_can_be_and_says_why_where_not() {
        let exe = std::env::current_exe().unwrap();
        let mut dirs = vec![
            dir(&std::env::temp_dir(), "tmp"),
            dir(exe.parent().unwrap(), "target"),
        ];
        // tmpfs on Linux, wherever the temporary directory is.
        if Path::new("/dev/shm").is_dir() {
            dirs.push(dir(Path::new("/dev/shm"), "shm"));
        }
        // On Windows, the user's own, where a job runs with another: on the system's NTFS.
        if let Some(own) = std::env::var_os("USERPROFILE")
            .map(|p| Path::new(&p).join(r"AppData\Local\Temp"))
            .filter(|p| cfg!(windows) && p.is_dir() && *p != std::env::temp_dir())
        {
            dirs.push(dir(&own, "own"));
        }
        for (i, from) in dirs.iter().enumerate() {
            let bytes = sparse_file(&from.join("src"), 4 << 20);
            for (j, to) in dirs.iter().enumerate() {
                let dst = to.join(format!("copy-{i}-{j}"));
                let mut seen = Vec::new();
                let mut say = |s: &str| seen.push(s.to_string());
                let go = AtomicBool::new(false);
                copy(&from.join("src"), &dst, 0, &mut say, &go).unwrap();
                assert_eq!(std::fs::read(&dst).unwrap(), bytes);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    assert_eq!(std::fs::metadata(&dst).unwrap().mode() & 0o777, 0o640);
                }
                let (a, b) = (file_system(from).unwrap(), file_system(to).unwrap());
                let said = seen.first().map(String::as_str).unwrap_or("");
                if a != b {
                    assert!(
                        said.contains("are different file systems"),
                        "{a} {b}: {seen:?}"
                    );
                } else if i == j && ["btrfs", "apfs", "ReFS"].contains(&a.as_str()) {
                    assert!(seen.is_empty(), "{a}: {seen:?}");
                } else if i == j && ["tmpfs", "NTFS"].contains(&a.as_str()) {
                    let total = size(1);
                    assert!(said.ends_with("makes none"), "{seen:?}");
                    assert!(
                        said.starts_with(&format!(
                            "copying src in full, {total} of data, not as a reflink"
                        )),
                        "{said}"
                    );
                    assert_eq!(
                        seen.last().unwrap(),
                        &format!("copying src in full ({a} makes no reflinks): 100% of {total}")
                    );
                }
                std::fs::remove_file(&dst).unwrap();
            }
        }
        for d in &dirs {
            std::fs::remove_dir_all(d).unwrap();
        }
    }
}
