//! Compacting a VM's qcow2 system disk at its start, before QEMU opens it ([`at_start`]): the
//! space the image holds that the guest no longer uses goes back to the host. `qemu-img convert`
//! writes the disk to a copy beside it, which is synced and then renamed over it.
//!
//! An image holds such space where clusters it freed, or marked to read as zeros, stay in its file.
//! QEMU punches such a cluster out of the file as the guest TRIMs it, on a drive that passes TRIMs
//! to the image (`crate::qemu`), or as a deleted internal snapshot frees it; it stays where the
//! host's file system has no sparse files, and on a Windows host where a QEMU whose
//! `block/file-win32.c` punched no hole left it. On a Windows host a start first frees, in place,
//! the ranges a plain copy of the file filled again (`compact/holes.rs`). Three numbers decide, read
//! at each start, with no setting and no threshold of reims-ctl's own ([`Sizes`]):
//! - what the image needs: `qemu-img measure`'s `required`, the metadata of the whole disk's size
//!   and every cluster that does not read as zeros, which a TRIMmed or unwritten cluster does;
//! - what it holds on the host: its file's bytes no other file shares, where the file system
//!   tells them (a reflink or clone of the file shares its blocks, `crate::os::private_bytes`),
//!   at most its bytes on disk, else its bytes on disk, its holes left out
//!   (`crate::os::bytes_on_disk`);
//! - the space free in the VM's directory.
//!
//! The look runs cheapest first, at every start: `qemu-img info`, `qemu-img measure`, then one
//! stat of the file's bytes on disk. The walk of the file's extents that tells its unshared bytes
//! (FIEMAP on Linux) runs only where its bytes on disk alone pass the rule, as what it holds is at
//! most those ([`look`]).
//!
//! The disk is compacted where what it holds beyond what it needs is at least what it needs, so the
//! copy gives back at least as much as it writes, and where the VM's directory has room for the
//! copy twice over, so at least as much as the copy writes stays free while it is written: a start
//! never fills the drive ([`Sizes::room`]). A disk that rule picks is left as it is, saying why
//! ([`Skip`]), where the copy would not be the same disk or the disk is not the VM's own: one with
//! snapshots, which a copy drops, over a backing file, encrypted, with an external data file or
//! persistent bitmaps, or marked corrupt; one used in place outside the VM's directory, or a link;
//! and one on ReFS, where reims-ctl can't tell what the file shares with a clone of it, so a copy
//! could take space instead of giving it back.
//!
//! The copy is made with the image's own format options, as `qemu-img info` gives them ([`Info`]):
//! its version among them, so a version 2 image stays version 2 and keeps its drive line. It
//! reads as the image does, byte for byte. qemu-img writes a convert's target without flushing it
//! (its `cache=unsafe` default for the target, `qemu-img.c`), so the copy is synced before it is
//! renamed over the disk: a crash leaves the disk as it was or as the copy. A copy that fails is
//! removed, the disk left as it was, and the start goes on. It does too where a person gives the
//! copy up with Ctrl-C, as a large disk's takes minutes the VM waits for; the next start makes it.
//! One stopped by a second Ctrl-C, SIGTERM or the interface quitting is removed, and the start ends
//! ([`Stopped`]). A copy a crash left is removed at the next start ([`left_copies`]).
//!
//! A start holds the VM and its disk ([`crate::hold::with_disk`]), so no two compact one disk at
//! once, whether of one VM or of two on it. Where the file system those locks are on takes none,
//! two can: each writes a copy of its own name, and renames it only over the
//! file it copied, so the disk is never one's unfinished copy, nor an older one of the other's.

use crate::ask::{LIMIT, LONG, ask_within};
#[cfg(not(test))]
use crate::copy::file_system_of;
use crate::paths;
use crate::reims_util::size;
use crate::vm::{ImageFormat, Vm};
use crate::work::Count;
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
#[cfg(test)]
use tests::file_system_of;

#[cfg(any(windows, test))]
mod holes;

/// Set by the first Ctrl-C while a start gives back its disk's space ([`Until::not_now`]).
static NOT_NOW: AtomicBool = AtomicBool::new(false);

/// Set to stop this process's compactions: at Ctrl-C or SIGTERM while a start looks at its disk
/// ([`at_start`]), or as the interface quits ([`stop_all`]).
static CANCEL: AtomicBool = AtomicBool::new(false);

/// Set as the interface quits ([`stop_all`]): no compaction runs after it.
static QUITTING: AtomicBool = AtomicBool::new(false);

/// What a line says that tells how far a disk's space is given back: how the VM starts at once
/// ([`Until::not_now`]).
pub const NOW: &str = "Ctrl-C starts the VM now";

/// What ends the giving back of a disk's space before it is done.
struct Until<'a> {
    /// Set by the first Ctrl-C ([`crate::os::first_interrupt_while`]): what is left stays, and the
    /// start goes on, on the disk as it is.
    not_now: &'static AtomicBool,
    /// Set by the next one, by SIGTERM and as the interface quits: the start ends ([`Stopped`]).
    stop: &'static AtomicBool,
    /// Set by a stop of the VM that starts: the start ends as well
    /// ([`crate::runtime::StartExtras::called_off`]).
    called_off: &'a AtomicBool,
}

impl Until<'_> {
    /// Whether none is set.
    fn go(&self) -> bool {
        !self.not_now.load(Ordering::SeqCst) && !self.ends()
    }

    /// Whether the start ends.
    fn ends(&self) -> bool {
        self.stop.load(Ordering::SeqCst) || self.called_off.load(Ordering::SeqCst)
    }
}

/// The starts of this process looking at or compacting their disks.
static RUNNING: Count = Count::new();

/// Stops the compactions running in this process and waits up to `timeout` for each to remove
/// its copy, leaving its disk as it was; whether they all did.
pub fn stop_all(timeout: Duration) -> bool {
    QUITTING.store(true, Ordering::SeqCst);
    CANCEL.store(true, Ordering::SeqCst);
    RUNNING.wait(timeout)
}

/// A start stopped while it looked at or compacted its VM's disk: before the VM started, its
/// disk as it was, or compacted where the copy had already replaced it.
#[derive(Debug)]
pub struct Stopped {
    compacted: bool,
}

impl std::fmt::Display for Stopped {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        if self.compacted {
            f.write_str("stopped after compacting its disk; the VM was not started")
        } else {
            f.write_str("stopped before the VM started; its disk is as it was")
        }
    }
}

impl std::error::Error for Stopped {}

/// The end of a compaction's copy's name.
const COPY: &str = ".compacting";

/// The copy this process's compaction of `disk` writes beside it, `<its name>.<pid>.compacting`:
/// one compaction runs in a process at a time ([`at_start`]).
fn copy_of(disk: &Path) -> PathBuf {
    let mut name = disk.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".{}{COPY}", std::process::id()));
    disk.with_file_name(name)
}

/// The copies of `disk` beside it that earlier starts left, by whatever process ([`copy_of`]), or
/// by a reims-ctl that named each `<its name>.compacting`.
fn left_copies(disk: &Path) -> Vec<PathBuf> {
    let name = disk.file_name().unwrap_or_default().to_string_lossy();
    let entries = disk.parent().and_then(|d| std::fs::read_dir(d).ok());
    let mut left: Vec<PathBuf> = (entries.into_iter().flatten().flatten())
        .filter(|e| {
            let file = e.file_name();
            let by = (file.to_str())
                .and_then(|f| f.strip_prefix(&*name))
                .and_then(|f| f.strip_suffix(COPY));
            let pid = |by: &str| {
                (by.strip_prefix('.'))
                    .is_some_and(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
            };
            by.is_some_and(|by| by.is_empty() || pid(by))
        })
        .map(|e| e.path())
        .collect();
    left.sort();
    left
}

/// What a start does to `vm`'s disk before its QEMU opens it: removes each copy an earlier start
/// left ([`left_copies`]), then compacts the disk where the rule picks it ([`Sizes::worth`]), telling
/// `progress` each step, and why where it leaves a disk the rule picks as it is. Ctrl-C gives up
/// the copy it writes, and the start goes on; a second one, or SIGTERM, or a Ctrl-C while it only
/// looks, stops the start ([`Stopped`]), the only way it fails: a compaction that fails says why,
/// its disk left as it was, and the start goes on. One start of
/// this process does this at a time, so that each puts back the signals' handling it found. Once
/// `called_off` is set, it ends the start too, one that waits for another's included.
/// Whether it found a copy an earlier start left: the qemu-img of a compaction that reims-ctl
/// did not end, killed where the host has no parent-death signal, may still be writing it, holding
/// the disk's lock, which the start then names where QEMU can't take the lock
/// (`crate::runtime`).
pub fn at_start(vm: &Vm, called_off: &AtomicBool, progress: &mut dyn FnMut(&str)) -> Result<bool> {
    use std::sync::TryLockError;
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = loop {
        match ONE.try_lock() {
            Ok(one) => break one,
            Err(TryLockError::Poisoned(e)) => break e.into_inner(),
            Err(TryLockError::WouldBlock) if called_off.load(Ordering::SeqCst) => {
                return Err(Stopped { compacted: false }.into());
            }
            Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(50)),
        }
    };
    let _busy = RUNNING.one();
    // Cleared before QUITTING is read, which stop_all sets before CANCEL.
    CANCEL.store(false, Ordering::SeqCst);
    NOT_NOW.store(false, Ordering::SeqCst);
    if QUITTING.load(Ordering::SeqCst) {
        return Err(Stopped { compacted: false }.into());
    }
    let _interrupts = crate::os::at_interrupt_while(&CANCEL);
    let left = !left_copies(&vm.disk()).is_empty();
    let until = Until {
        not_now: &NOT_NOW,
        stop: &CANCEL,
        called_off,
    };
    let compacted = compact(vm, progress, &until)?;
    if until.ends() {
        return Err(Stopped { compacted }.into());
    }
    Ok(left)
}

/// [`at_start`], ended early by `until`; whether it compacted the disk.
fn compact(vm: &Vm, progress: &mut dyn FnMut(&str), until: &Until) -> Result<bool> {
    let disk = vm.disk();
    for copy in left_copies(&disk) {
        remove_left_copy(&copy, progress);
    }
    if vm.config.disk_format != ImageFormat::Qcow2 {
        return Ok(false);
    }
    // A start whose QEMU isn't installed says so itself.
    let Ok(img) = crate::install::qemu_img(vm.config.profile) else {
        return Ok(false);
    };
    #[cfg(windows)]
    {
        holes::free(vm, &img, &disk, progress, until);
        if until.not_now.load(Ordering::SeqCst) {
            return Ok(false);
        }
    }
    let (info, sizes) = match look(&img, &disk) {
        Ok(found) => found,
        Err(e) => {
            progress(&format!(
                "reims-ctl couldn't tell whether compacting its disk would give space back: {e:#}"
            ));
            return Ok(false);
        }
    };
    if !sizes.worth() {
        return Ok(false);
    }
    let gain = format!(
        "its disk takes {} here and needs {}, so compacting it would give back {}",
        size(sizes.held),
        size(sizes.required),
        size(sizes.freed())
    );
    if let Some(why) = skip(&info, &Place::of(vm, &disk, sizes.private), sizes) {
        progress(&format!("{gain}, but {why}"));
        return Ok(false);
    }
    let _ctrl_c = crate::os::first_interrupt_while(until.not_now);
    progress(&format!(
        "compacting its disk, which takes {} here and needs {}, into a copy beside it; the VM \
         starts once it is done. {NOW}, on its disk as it is",
        size(sizes.held),
        size(sizes.required)
    ));
    let _awake = crate::awake::hold();
    let started = Instant::now();
    match write_copy(&img, &disk, &info.options, progress, until) {
        Ok(()) => {
            let now = held(&disk).map(|(b, _)| b).unwrap_or(sizes.required);
            progress(&format!(
                "compacted its disk in {}: it takes {} here now, {} less",
                took(started.elapsed()),
                size(now),
                size(sizes.held.saturating_sub(now))
            ));
        }
        Err(_) if until.ends() => {
            return Err(Stopped { compacted: false }.into());
        }
        Err(_) if until.not_now.load(Ordering::SeqCst) => {
            progress("its disk was not compacted, as you chose; it starts on its disk as it was");
            return Ok(false);
        }
        Err(e) => {
            progress(&format!(
                "its disk was not compacted ({e:#}); it starts on its disk as it was"
            ));
            return Ok(false);
        }
    }
    Ok(true)
}

/// "45 s", "2 min 5 s".
fn took(d: Duration) -> String {
    let s = d.as_secs();
    if s < 60 {
        format!("{s} s")
    } else {
        format!("{} min {} s", s / 60, s % 60)
    }
}

/// Removes `copy`, a copy of a VM's disk an earlier start left, saying so.
fn remove_left_copy(copy: &Path, progress: &mut dyn FnMut(&str)) {
    let Ok(m) = std::fs::symlink_metadata(copy) else {
        return;
    };
    let name = copy.file_name().unwrap_or_default().to_string_lossy();
    let took = crate::os::bytes_on_disk(copy).unwrap_or(m.len());
    match std::fs::remove_file(copy) {
        Ok(()) => progress(&format!(
            "removed {name}, an unfinished compacted copy of its disk that an earlier start left \
             ({})",
            size(took)
        )),
        Err(e) => progress(&format!(
            "{} is an unfinished compacted copy of its disk that an earlier start left, and it \
             couldn't be removed ({e})",
            paths::tilde(copy)
        )),
    }
}

/// The numbers the rule weighs, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Sizes {
    /// What the image's file holds on the host ([`held`]).
    held: u64,
    /// Whether `held` is the file's bytes no other file shares, as the file system told them.
    private: bool,
    /// What a copy of it takes: `qemu-img measure`'s `required`.
    required: u64,
    /// The space free in the VM's directory.
    free: u64,
}

impl Sizes {
    /// What a compaction gives back: what the image holds beyond what it needs.
    fn freed(self) -> u64 {
        self.held.saturating_sub(self.required)
    }

    /// Whether a compaction gives back at least what it writes: the [`rule`].
    fn worth(self) -> bool {
        rule(self.held, self.required)
    }

    /// Whether the VM's directory has room for the copy beside the disk twice over: the copy
    /// takes at most `required`, so at least as much stays free while it is written, for the
    /// host's other writes, and the start never fills the drive.
    fn room(self) -> bool {
        self.free >= self.need()
    }

    /// The space free in the VM's directory that a compaction needs: twice what the copy takes.
    fn need(self) -> u64 {
        self.required.saturating_mul(2)
    }
}

/// The rule, for a file that holds `held` bytes of an image that needs `required`: it holds more
/// than it needs, and what it holds beyond that is at least what it needs, so a copy gives back
/// at least what it writes.
fn rule(held: u64, required: u64) -> bool {
    let freed = held.saturating_sub(required);
    freed > 0 && freed >= required
}

/// The bytes of the file at `p` that no other file shares, as `crate::os::private_bytes` reads
/// them; a test's stand-in where it set one (`tests::PRIVATE`).
fn private_bytes(p: &Path) -> Option<u64> {
    #[cfg(test)]
    if let Some(fake) = tests::PRIVATE.with(|f| f.get()) {
        return fake(p);
    }
    crate::os::private_bytes(p)
}

/// The bytes the file `disk` takes on its file system, its holes left out: one stat.
fn allocated(disk: &Path) -> Result<u64> {
    crate::os::bytes_on_disk(disk).with_context(|| format!("read {}", disk.display()))
}

/// What the file `disk`, which takes `allocated` bytes, holds on the host, and whether the file
/// system told it: its bytes no other file shares, at most `allocated`; else `allocated`. A file
/// holds no more than it takes, whatever the file system sums: FIEMAP's unshared extents of a
/// 57.9 GB golden on a two-device bcachefs, mounted degraded, summed twice its bytes on disk
/// (measured; why is inferred: an extent counted once for each device it has a copy on).
fn held_of(disk: &Path, allocated: u64) -> (u64, bool) {
    match private_bytes(disk) {
        Some(b) => (b.min(allocated), true),
        None => (allocated, false),
    }
}

/// [`held_of`] the file `disk`.
fn held(disk: &Path) -> Result<(u64, bool)> {
    Ok(held_of(disk, allocated(disk)?))
}

/// What `qemu-img info` says of a qcow2 image that a compaction reads.
#[derive(Clone, Debug, Default, PartialEq)]
struct Info {
    snapshots: usize,
    backing: bool,
    encrypted: bool,
    data_file: bool,
    bitmaps: bool,
    corrupt: bool,
    /// The `-o` options that make an image of its kind: its compat (`0.10` for version 2,
    /// `1.1` for 3), cluster size, refcount bits, lazy refcounts, extended L2 entries and
    /// compression type, those its info gives.
    options: String,
}

impl Info {
    /// What `qemu-img info --output=json` answered, `v`.
    fn of(v: &serde_json::Value) -> Result<Info> {
        let data = &v["format-specific"]["data"];
        let compat = data["compat"]
            .as_str()
            .context("qemu-img info gives the image no qcow2 version")?;
        let mut options = vec![format!("compat={compat}")];
        if let Some(c) = v["cluster-size"].as_u64() {
            options.push(format!("cluster_size={c}"));
        }
        if let Some(r) = data["refcount-bits"].as_u64() {
            options.push(format!("refcount_bits={r}"));
        }
        let on = |b: bool| if b { "on" } else { "off" };
        if let Some(l) = data["lazy-refcounts"].as_bool() {
            options.push(format!("lazy_refcounts={}", on(l)));
        }
        if let Some(e) = data["extended-l2"].as_bool() {
            options.push(format!("extended_l2={}", on(e)));
        }
        if let Some(t) = data["compression-type"].as_str() {
            options.push(format!("compression_type={t}"));
        }
        Ok(Info {
            snapshots: v["snapshots"].as_array().map_or(0, Vec::len),
            backing: v.get("backing-filename").is_some(),
            encrypted: v["encrypted"].as_bool() == Some(true),
            data_file: data.get("data-file").is_some(),
            bitmaps: data["bitmaps"].as_array().is_some_and(|b| !b.is_empty()),
            corrupt: data["corrupt"].as_bool() == Some(true),
            options: options.join(","),
        })
    }
}

/// What qemu-img at `img` prints for `args` then `path`, made absolute so that a name starting with
/// `-` is no option; its error where it fails.
fn output(img: &Path, args: &[&str], path: &Path) -> Result<Vec<u8>> {
    let path = std::path::absolute(path)?;
    let limit = if args[0] == "info" { LIMIT } else { LONG };
    let out = ask_within(Command::new(img).args(args).arg(&path), limit)
        .with_context(|| format!("run {}", img.display()))?;
    if !out.status.success() {
        bail!(
            "qemu-img {} failed: {}",
            args[0],
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(out.stdout)
}

/// [`output`] in JSON.
fn answer(img: &Path, args: &[&str], path: &Path) -> Result<serde_json::Value> {
    serde_json::from_slice(&output(img, args, path)?)
        .with_context(|| format!("read qemu-img {}", args[0]))
}

/// What the rule reads of the qcow2 image `disk`, with the qemu-img at `img`.
fn look(img: &Path, disk: &Path) -> Result<(Info, Sizes)> {
    let info = Info::of(&answer(img, &["info", "--output=json", "-U"], disk)?)?;
    let measure = [
        "measure",
        "--output=json",
        "-U",
        "-f",
        "qcow2",
        "-O",
        "qcow2",
        "-o",
        &info.options,
    ];
    let required = answer(img, &measure, disk)?["required"]
        .as_u64()
        .context("qemu-img measure gives no required size")?;
    // Cheapest first: one stat, and the walk of the file's extents (FIEMAP: 0.8 s for the 586,649
    // of a 57.9 GB golden, warm) only where its bytes on disk alone pass the rule, as what it
    // holds is at most those.
    let blocks = allocated(disk)?;
    let (held, private) = if rule(blocks, required) {
        held_of(disk, blocks)
    } else {
        (blocks, false)
    };
    let dir = disk.parent().unwrap_or(Path::new("."));
    let free = reims_restore::pipeline::free_space(dir)?;
    let sizes = Sizes {
        held,
        private,
        required,
        free,
    };
    Ok((info, sizes))
}

/// Where the disk is, as the rule's skips read it.
struct Place {
    /// The disk's path.
    path: PathBuf,
    /// Whether it is in the VM's directory ([`crate::snapshot::own`]).
    own: bool,
    /// Whether it is a link, not a file of its own.
    link: bool,
    /// The file system its directory is on, as the host names it.
    file_system: Option<String>,
    /// Whether what the file holds was read as its bytes no other file shares.
    private: bool,
}

impl Place {
    fn of(vm: &Vm, disk: &Path, private: bool) -> Place {
        let dir = disk.parent().unwrap_or(Path::new("."));
        let meta = std::fs::symlink_metadata(disk);
        Place {
            path: disk.to_path_buf(),
            own: crate::snapshot::own(vm, &vm.config.disk).is_some(),
            link: meta.is_ok_and(|m| !m.is_file()),
            file_system: file_system_of(dir),
            private,
        }
    }
}

/// Why a disk the rule picks is left as it is.
#[derive(Debug, PartialEq)]
enum Skip {
    Snapshots(usize),
    Backing,
    Encrypted,
    DataFile,
    Bitmaps,
    Corrupt,
    InPlace(PathBuf),
    Link,
    Clones,
    Room { need: u64, dir: PathBuf, free: u64 },
}

impl std::fmt::Display for Skip {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Skip::Snapshots(n) => write!(
                f,
                "it has {n} snapshot{}, which a compacted copy would not keep",
                if *n == 1 { "" } else { "s" }
            ),
            Skip::Backing => f.write_str(
                "it reads beneath a backing file, which a compacted copy would merge into it",
            ),
            Skip::Encrypted => f.write_str("it is encrypted, and reims-ctl takes no image's key"),
            Skip::DataFile => f.write_str("its data is in an external data file of its own"),
            Skip::Bitmaps => {
                f.write_str("it holds persistent bitmaps, which a compacted copy would not keep")
            }
            Skip::Corrupt => f.write_str("qemu-img marks it corrupt"),
            Skip::InPlace(p) => write!(
                f,
                "it is used in place, at {}, and reims-ctl compacts only a disk in the VM's own \
                 directory",
                paths::tilde(p)
            ),
            Skip::Link => f.write_str(
                "it is a link, and reims-ctl compacts only a disk file in the VM's own directory",
            ),
            Skip::Clones => f.write_str(
                "it is on ReFS, where reims-ctl can't tell what it shares with a clone of it, so \
                 a compacted copy could take space instead of giving it back",
            ),
            Skip::Room { need, dir, free } => write!(
                f,
                "compacting it needs {} free in {}, twice what its copy takes so that the drive \
                 never fills, and it has {}",
                size(*need),
                paths::tilde(dir),
                size(*free)
            ),
        }
    }
}

/// Why the disk `info` and `place` describe is left as it is where the rule picks it, the first
/// that holds; None where it is compacted.
fn skip(info: &Info, place: &Place, sizes: Sizes) -> Option<Skip> {
    let refs = place
        .file_system
        .as_deref()
        .is_some_and(|f| f.eq_ignore_ascii_case("refs"));
    let dir = place.path.parent().unwrap_or(Path::new(".")).to_path_buf();
    Some(if info.snapshots > 0 {
        Skip::Snapshots(info.snapshots)
    } else if info.backing {
        Skip::Backing
    } else if info.encrypted {
        Skip::Encrypted
    } else if info.data_file {
        Skip::DataFile
    } else if info.bitmaps {
        Skip::Bitmaps
    } else if info.corrupt {
        Skip::Corrupt
    } else if !place.own {
        Skip::InPlace(place.path.clone())
    } else if place.link {
        Skip::Link
    } else if refs && !place.private {
        Skip::Clones
    } else if !sizes.room() {
        Skip::Room {
            need: sizes.need(),
            dir,
            free: sizes.free,
        }
    } else {
        return None;
    })
}

/// Where a test has a compaction fail ([`tests::FAIL`]).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    /// Once qemu-img wrote the copy, which was synced.
    Converted,
    /// Just before the rename.
    Renaming,
}

/// Fails here where the test asked it to ([`tests::FAIL`]).
#[cfg(test)]
fn failing(step: Step) -> Result<()> {
    if tests::FAIL.with(|f| f.get()) == Some(step) {
        bail!("failed here, as the test asked");
    }
    Ok(())
}

/// Writes `disk` to its copy ([`copy_of`]) with qemu-img at `img`, as an image of the same
/// `options`, syncs the copy and renames it over `disk`; where any step fails, `until` ends it, or
/// `disk` was written or replaced meanwhile, removes the copy and leaves `disk` as it is.
fn write_copy(
    img: &Path,
    disk: &Path,
    options: &str,
    progress: &mut dyn FnMut(&str),
    until: &Until,
) -> Result<()> {
    let disk = std::path::absolute(disk)?;
    let copy = copy_of(&disk);
    if let Err(e) = copy_and_rename(img, &disk, &copy, options, progress, until) {
        let _ = std::fs::remove_file(&copy);
        return Err(e);
    }
    if let Some(d) = disk.parent() {
        let _ = crate::os::sync_dir(d);
    }
    Ok(())
}

/// [`write_copy`]'s steps, which leave `copy` where one fails.
fn copy_and_rename(
    img: &Path,
    disk: &Path,
    copy: &Path,
    options: &str,
    progress: &mut dyn FnMut(&str),
    until: &Until,
) -> Result<()> {
    let before = std::fs::metadata(disk).with_context(|| format!("read {}", disk.display()))?;
    let file = crate::os::file_id(disk, &before);
    let args = ["convert", "-p", "-f", "qcow2", "-O", "qcow2", "-o", options];
    crate::create::convert_told(
        img,
        &args,
        disk,
        copy,
        "compacting its disk",
        &format!(" ({NOW})"),
        progress,
        &|| until.go(),
    )?;
    #[cfg(test)]
    failing(Step::Converted)?;
    std::fs::set_permissions(copy, before.permissions())
        .with_context(|| format!("set the permissions of {}", copy.display()))?;
    #[cfg(test)]
    failing(Step::Renaming)?;
    if !until.go() {
        bail!("stopped");
    }
    // Last before the rename: what another wrote or put there meanwhile stays.
    let now = std::fs::metadata(disk).with_context(|| format!("read {}", disk.display()))?;
    if now.len() != before.len()
        || now.modified().ok() != before.modified().ok()
        || crate::os::file_id(disk, &now) != file
    {
        bail!("the disk changed while it was copied");
    }
    crate::os::rename_held(copy, disk, crate::os::HELD_FILE)
        .with_context(|| format!("rename {} over {}", copy.display(), disk.display()))
}

#[cfg(test)]
mod tests;
