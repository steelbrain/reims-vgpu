//! A VM's snapshots: its persistent state at one moment, under a name, to go back to. The CLI's
//! `snapshot` commands and the interface's snapshots view are callers of this module alone.
//!
//! A snapshot keeps what the VM keeps between its runs, and none of its memory or devices' state:
//! - each disk of its own, one in its directory: a qcow2 disk as an internal snapshot of the
//!   image, `reims-ctl-<id>`, which `qemu-img snapshot` makes with the qemu-img reims-ctl runs
//!   (`install::qemu_img`), instant and the same on every file system; a raw disk (every arm64
//!   VM's, and an x86-64 VM's raw image copied in) as a file of its own, a reflink or clone
//!   where the file system makes one, else a full copy of its data ([`keep_raw`]);
//! - its small files that change, copied (a reflink or clone where the file system makes one):
//!   an x86-64 VM's OVMF variables, which hold its boot entries, and its OpenCore image, which
//!   reims-ctl itself rewrites (`opencore::match_processor_type` refuses an image holding
//!   internal snapshots, and `opencore::renew` replaces the file); an arm64 VM's auxiliary
//!   storage as QEMU attaches it, which holds its NVRAM;
//! - its settings, `vm.toml`.
//!
//! A disk used in place, outside the VM's directory, and a disk of the host's given whole are
//! not the VM's own: no snapshot keeps them, and the list says so ([`left_out`]).
//!
//! Each snapshot is a directory in the VM's `snapshots`, by its id: its record,
//! `snapshot.toml`, with its name, which only the record holds (qemu-img renames no internal
//! snapshot), the copies of its settings and small files, and of its raw disks. A take builds
//! it as `.<id>.part` and renames it into place last; a take or restore that fails or is
//! stopped part way leaves the VM as it was ([`take`], [`restore`]). Both refuse a VM that
//! runs. Deleting a VM deletes its directory, and with it its snapshots.
//!
//! A record a newer reims-ctl wrote may hold keys and tables this one does not know, and so may
//! the copy of `vm.toml`: a rename edits the record's name in place and leaves every other byte
//! ([`rename_record`]), and a restore puts the copy's bytes back, with the VM's name and
//! installer now edited in where they differ ([`settings_now`]).

mod qcow2;

use crate::copy;
use crate::host::Profile;
use crate::install;
use crate::paths;
use crate::reims_util::size;
use crate::runtime;
use crate::vm::{CONFIG_FILE, ImageFormat, Registry, Vm, VmConfig};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// The directory of a VM's snapshots, in its directory.
pub const DIR: &str = "snapshots";

/// A snapshot's record, in its directory.
const RECORD: &str = "snapshot.toml";

/// The start of the name of each internal snapshot reims-ctl makes in a qcow2 disk:
/// `reims-ctl-<id>` for a snapshot's, and [`UNDO`].
const TAG: &str = "reims-ctl-";

/// The internal snapshot of a qcow2 disk's state that a restore keeps until it is done, to put
/// the disk back where the restore fails.
const UNDO: &str = "reims-ctl-undo";

/// The suffixes of the files a restore writes beside a VM's: each new file, until it replaces the
/// VM's, and the VM's file it replaced, until the restore is done.
const NEW: &str = "snapshot-new";
const OLD: &str = "snapshot-old";

/// How a snapshot keeps a disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum How {
    /// An internal snapshot of the qcow2 disk, `reims-ctl-<id>`.
    Internal,
    /// A reflink or clone of the raw disk, in the snapshot's directory.
    Clone,
    /// A full copy of the raw disk's data, in the snapshot's directory, where the file system
    /// makes no reflink.
    Copy,
}

/// A disk a snapshot keeps: its path in the VM's directory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Disk {
    pub path: PathBuf,
    pub how: How,
}

/// A file of a VM's that its snapshots don't keep, and why.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LeftOut {
    pub path: PathBuf,
    pub why: String,
}

/// A snapshot, as its record has it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    /// Its directory's name in the VM's `snapshots`, and its internal snapshots' tag after
    /// [`TAG`]: 16 hex digits.
    #[serde(skip)]
    pub id: String,
    pub name: String,
    /// When it was taken, in the host's local time then: `2026-12-03 10:41:07`.
    pub taken: String,
    /// When it was taken, in milliseconds since 1970, which orders the list.
    pub taken_ms: u64,
    /// The migrations the VM had had ([`crate::migrate::level`]): a restore of an older one runs
    /// the later ones at the VM's next start.
    #[serde(default)]
    pub migrations: u32,
    /// The small files it keeps, by their paths in the VM's directory.
    #[serde(default)]
    pub files: Vec<PathBuf>,
    /// The small files the VM did not have when it was taken (an arm64 VM's auxiliary storage
    /// before its first start), which a restore removes.
    #[serde(default)]
    pub absent: Vec<PathBuf>,
    #[serde(default, rename = "disk")]
    pub disks: Vec<Disk>,
    #[serde(default, rename = "left_out")]
    pub left_out: Vec<LeftOut>,
}

/// The internal snapshot of a qcow2 disk that keeps snapshot `id`.
fn tag(id: &str) -> String {
    format!("{TAG}{id}")
}

/// The directory of the snapshot `id` of `vm`.
fn dir_of(vm: &Vm, id: &str) -> PathBuf {
    vm.dir.join(DIR).join(id)
}

// ------------------------------------------------------------------ what a snapshot keeps

/// What of a VM a snapshot keeps, by paths in its directory, and what it leaves out.
struct Parts {
    /// Its own disks, with their formats.
    disks: Vec<(PathBuf, ImageFormat)>,
    /// Its own small files that change.
    files: Vec<PathBuf>,
    left_out: Vec<LeftOut>,
}

/// `p`, a path of the VM's settings, relative to its directory, where it is in it: one of the
/// VM's own files.
fn own(vm: &Vm, p: &Path) -> Option<PathBuf> {
    let rel = vm.path(p).strip_prefix(&vm.dir).ok()?.to_path_buf();
    let plain = rel.components().all(|c| matches!(c, Component::Normal(_)));
    (plain && !rel.as_os_str().is_empty()).then_some(rel)
}

fn parts(vm: &Vm) -> Parts {
    let c = &vm.config;
    let mut p = Parts {
        disks: Vec::new(),
        files: Vec::new(),
        left_out: Vec::new(),
    };
    let outside = "used in place, outside the VM's directory";
    match own(vm, &c.disk) {
        Some(rel) => p.disks.push((rel, c.disk_format)),
        None => p.left_out.push(LeftOut {
            path: vm.disk(),
            why: outside.into(),
        }),
    }
    if let Some(q) = &c.q35 {
        for f in [&q.firmware_vars, &q.opencore] {
            match own(vm, f) {
                Some(rel) => p.files.push(rel),
                None => p.left_out.push(LeftOut {
                    path: vm.path(f),
                    why: outside.into(),
                }),
            }
        }
    }
    if c.vmapple.is_some() {
        match own(vm, &vm.aux_trimmed()) {
            Some(rel) => p.files.push(rel),
            None => p.left_out.push(LeftOut {
                path: vm.aux_trimmed(),
                why: outside.into(),
            }),
        }
    }
    for d in &c.host_disks {
        p.left_out.push(LeftOut {
            path: d.path.clone(),
            why: "a disk of this host's, given whole".into(),
        });
    }
    p
}

/// The files of `vm`'s that a snapshot would not keep, and why: a disk used in place, outside the
/// VM's directory, and the host's disks it is given.
pub fn left_out(vm: &Vm) -> Vec<LeftOut> {
    parts(vm).left_out
}

// ------------------------------------------------------------------ the list

/// `vm`'s snapshots, in the order they were taken. A directory whose record does not read is
/// left out.
pub fn list(vm: &Vm) -> Result<Vec<Snapshot>> {
    let root = vm.dir.join(DIR);
    let entries = match std::fs::read_dir(&root) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("read {}", root.display())),
    };
    let mut v = Vec::new();
    for e in entries.flatten() {
        let id = e.file_name().to_string_lossy().into_owned();
        if id.starts_with('.') {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(e.path().join(RECORD)) else {
            continue;
        };
        if let Ok(mut s) = toml::from_str::<Snapshot>(&text) {
            s.id = id;
            v.push(s);
        }
    }
    v.sort_by(|a, b| (a.taken_ms, &a.name).cmp(&(b.taken_ms, &b.name)));
    Ok(v)
}

/// `vm`'s snapshot named `name`.
pub fn find(vm: &Vm, name: &str) -> Result<Snapshot> {
    list(vm)?
        .into_iter()
        .find(|s| s.name == name)
        .with_context(|| {
            format!(
                "{} has no snapshot named {name:?}: reims-ctl snapshot list {} lists them",
                vm.name(),
                vm.name()
            )
        })
}

/// The space a snapshot holds: what deleting it frees.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Held {
    pub bytes: u64,
    /// Part of it is a clone whose own share the file system doesn't tell (ReFS's).
    pub unknown: bool,
    /// It holds a raw disk in full, copied where the file system makes no reflink.
    pub copied: bool,
}

impl Held {
    /// For the list: `1.2 GB`; `20.1 GB, a full copy`; `unknown`.
    pub fn describe(&self) -> String {
        if self.unknown {
            "unknown".into()
        } else if self.copied {
            format!("{}, a full copy", size(self.bytes))
        } else {
            size(self.bytes)
        }
    }
}

/// The space snapshot `s` of `vm` holds: its qcow2 disks' clusters only it refers to
/// (qcow2.rs), its raw disks' copies' blocks no other file shares, all of a full copy, and its
/// small files.
pub fn held(vm: &Vm, s: &Snapshot) -> Held {
    let d = dir_of(vm, &s.id);
    let mut h = Held::default();
    for disk in &s.disks {
        match disk.how {
            How::Internal => match qcow2::Image::open(&vm.dir.join(&disk.path))
                .and_then(|i| i.held(&tag(&s.id)))
            {
                Ok(b) => h.bytes += b,
                Err(_) => h.unknown = true,
            },
            How::Clone => match crate::os::private_bytes(&d.join("disks").join(&disk.path)) {
                Some(b) => h.bytes += b,
                None => h.unknown = true,
            },
            How::Copy => {
                h.copied = true;
                h.bytes += std::fs::metadata(d.join("disks").join(&disk.path))
                    .map(|m| crate::os::allocated(&m))
                    .unwrap_or(0);
            }
        }
    }
    let small = s
        .files
        .iter()
        .map(|f| d.join("files").join(f))
        .chain([d.join(CONFIG_FILE), d.join(RECORD)]);
    for f in small {
        let all = std::fs::metadata(&f)
            .map(|m| crate::os::allocated(&m))
            .unwrap_or(0);
        h.bytes += crate::os::private_bytes(&f).unwrap_or(all);
    }
    h
}

/// A snapshot's name as it is checked: trimmed, 1 to 64 characters, none a control character.
pub fn check_name(name: &str) -> Result<String> {
    let n = name.trim();
    if n.is_empty() || n.chars().count() > 64 || n.chars().any(char::is_control) {
        bail!("a snapshot's name is 1 to 64 characters, with no control characters: {name:?}");
    }
    Ok(n.to_string())
}

// ------------------------------------------------------------------ stopping

/// Set to stop the takes and restores of this process: at Ctrl-C ([`stop_at_interrupt`]), or as
/// the interface quits ([`stop_all`]).
static CANCEL: AtomicBool = AtomicBool::new(false);

/// The takes and restores running in this process ([`Busy`]).
static RUNNING: AtomicUsize = AtomicUsize::new(0);

/// The flag the takes and restores of this process watch.
pub fn cancel_flag() -> &'static AtomicBool {
    &CANCEL
}

/// From now, Ctrl-C (SIGINT) and SIGTERM, and Ctrl+Break on Windows, stop this process's take or
/// restore where it is, which leaves the VM as it was.
pub fn stop_at_interrupt() {
    crate::os::set_at_interrupt(&CANCEL);
}

/// Stops the takes and restores running in this process and waits up to `timeout` for each to
/// put the VM back as it was; whether they all did.
pub fn stop_all(timeout: Duration) -> bool {
    CANCEL.store(true, Ordering::SeqCst);
    let end = Instant::now() + timeout;
    while RUNNING.load(Ordering::SeqCst) > 0 {
        if Instant::now() >= end {
            return false;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    true
}

/// Held by a take or restore while it runs.
struct Busy(());

impl Busy {
    fn new() -> Busy {
        RUNNING.fetch_add(1, Ordering::SeqCst);
        Busy(())
    }
}

impl Drop for Busy {
    fn drop(&mut self) {
        RUNNING.fetch_sub(1, Ordering::SeqCst);
    }
}

fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::SeqCst) {
        bail!("stopped");
    }
    Ok(())
}

// ------------------------------------------------------------------ the checks

/// Refuses a VM that runs, or one whose own files another VM that runs uses in place: `what` is
/// what to do once it is shut down.
fn stopped(vm: &Vm, what: &str) -> Result<()> {
    let name = vm.name();
    if let Some(p) = runtime::pid(vm) {
        bail!(
            "{name} is running (pid {p}): shut it down first (reims-ctl stop {name}), then \
             {what}"
        );
    }
    let real = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let p = parts(vm);
    let ours: Vec<PathBuf> = (p.disks.iter().map(|(f, _)| f))
        .chain(&p.files)
        .map(|f| real(&vm.dir.join(f)))
        .collect();
    if let Ok(reg) = Registry::load() {
        for e in reg.vms.iter().filter(|e| e.name != name) {
            if let Ok(other) = Vm::load(&e.dir)
                && runtime::pid(&other).is_some()
                && other.files().iter().any(|f| ours.contains(&real(f)))
            {
                bail!(
                    "{} is running on {name}'s files: shut it down first, then {what}",
                    e.name
                );
            }
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ qemu-img

/// Runs `qemu-img snapshot -<op> tag disk` on a qcow2 disk, with the qemu-img the VM's QEMU is
/// installed with.
fn qemu_img(profile: Profile, op: &str, tag: &str, disk: &Path) -> Result<()> {
    #[cfg(test)]
    if tag != UNDO
        && tests::FAIL.with(|f| {
            f.borrow()
                .as_ref()
                .is_some_and(|(o, d)| o == op && d == disk)
        })
    {
        bail!("qemu-img failed on {}, as the test asked", disk.display());
    }
    let img = install::qemu_img(profile)?;
    let out = Command::new(&img)
        .args(["snapshot", "-q", "-f", "qcow2", op, tag])
        .arg(disk)
        .output()
        .with_context(|| format!("run {}", img.display()))?;
    if !out.status.success() {
        let what = match op {
            "-c" => "make",
            "-a" => "go back to",
            _ => "delete",
        };
        bail!(
            "qemu-img could not {what} the snapshot {tag} of {}: {}",
            paths::tilde(disk),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(())
}

/// The internal snapshots of the qcow2 image at `disk`, by name; none where it reads as none.
fn tags(disk: &Path) -> Vec<String> {
    qcow2::Image::open(disk)
        .map(|i| i.snapshots.into_iter().map(|s| s.name).collect())
        .unwrap_or_default()
}

/// Deletes the internal snapshots reims-ctl kept in the qcow2 image at `disk`, a copy of another
/// VM's disk made for a new VM: they are that VM's, whose records the copy has none of. How many
/// it deleted.
pub fn drop_carried(disk: &Path, profile: Profile) -> Result<usize> {
    let mine: Vec<String> = tags(disk)
        .into_iter()
        .filter(|t| t.starts_with(TAG))
        .collect();
    for t in &mine {
        qemu_img(profile, "-d", t, disk)?;
    }
    Ok(mine.len())
}

/// Removes what a take, restore or delete that stopped part way left: the hidden directories in
/// `snapshots`, and the internal snapshots of reims-ctl's in the VM's qcow2 disks that no
/// snapshot of `existing` names, saying how many of those it removed.
fn tidy(vm: &Vm, p: &Parts, existing: &[Snapshot], progress: &mut dyn FnMut(&str)) {
    if let Ok(entries) = std::fs::read_dir(vm.dir.join(DIR)) {
        for e in entries.flatten() {
            if e.file_name().to_string_lossy().starts_with('.') {
                let _ = std::fs::remove_dir_all(e.path());
            }
        }
    }
    for (rel, format) in &p.disks {
        if *format != ImageFormat::Qcow2 {
            continue;
        }
        let disk = vm.dir.join(rel);
        let stray: Vec<String> = tags(&disk)
            .into_iter()
            .filter(|t| {
                t.strip_prefix(TAG)
                    .is_some_and(|id| !existing.iter().any(|s| s.id == id))
            })
            .collect();
        let gone = stray
            .iter()
            .filter(|t| qemu_img(vm.config.profile, "-d", t, &disk).is_ok())
            .count();
        if gone > 0 {
            progress(&format!(
                "removed {gone} snapshot{} inside {} that no snapshot of {} names, left by a \
                 take or restore that stopped part way, or by the VM the disk was copied from",
                if gone == 1 { "" } else { "s" },
                rel.display(),
                vm.name()
            ));
        }
    }
}

// ------------------------------------------------------------------ raw disks

/// A full copy a take or restore makes of raw disks, where the file system makes no reflink.
#[derive(Clone, Debug, PartialEq)]
pub struct FullCopy {
    /// The bytes it reads and writes: the disks' data, their holes left out.
    pub bytes: u64,
    /// What it says before it starts: what is copied, how much, and why.
    pub line: String,
}

/// What [`keep_raw`] says before a full copy of `name`, `bytes` of data, which is no reflink for
/// `why`.
fn copy_line(name: &str, bytes: u64, why: &str) -> String {
    format!(
        "copying {name} in full, {} of data, not as a reflink: {why}",
        size(bytes)
    )
}

/// Keeps each raw disk of `pairs`, (from, to), as a file of its own at `to`, which does not exist
/// yet: a reflink or clone where the file system makes one; else a full copy of its data alone,
/// its holes left holes (`copy::full_copy`), once the free space where `to` is was checked
/// against all such copies' data, saying first how much it copies and why. A take keeps its raw
/// disks through it, and a restore puts them back through it. How each was kept; a failure or a
/// stop removes what it made.
fn keep_raw(
    pairs: &[(PathBuf, PathBuf)],
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<Vec<How>> {
    keep_raw_with(
        pairs,
        &|from, to| copy::reflink(from, to),
        &|at| reims_restore::pipeline::free_space(at),
        progress,
        cancel,
    )
}

/// [`keep_raw`], making reflinks with `reflink` and reading the free space with `free`.
fn keep_raw_with(
    pairs: &[(PathBuf, PathBuf)],
    reflink: &dyn Fn(&Path, &Path) -> std::result::Result<(), String>,
    free: &dyn Fn(&Path) -> Result<u64>,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<Vec<How>> {
    let mut made: Vec<&Path> = Vec::new();
    let r = (|| -> Result<Vec<How>> {
        let mut hows = Vec::new();
        let mut refused = Vec::new();
        for (from, to) in pairs {
            check_cancel(cancel)?;
            if let Some(d) = to.parent() {
                std::fs::create_dir_all(d).with_context(|| format!("create {}", d.display()))?;
            }
            match reflink(from, to) {
                Ok(()) => {
                    made.push(to);
                    hows.push(How::Clone);
                }
                Err(why) => {
                    refused.push((from, to, why));
                    hows.push(How::Copy);
                }
            }
        }
        let Some((_, first, _)) = refused.first() else {
            return Ok(hows);
        };
        let mut bytes = Vec::new();
        for (from, _, _) in &refused {
            bytes.push(copy::data_bytes(from)?);
        }
        let need: u64 = bytes.iter().sum();
        let at = first.parent().unwrap_or(first);
        let free = free(at)?;
        if need > free {
            bail!(
                "not enough space for a full copy: it copies {} of data, and {} has {} free",
                size(need),
                paths::tilde(at),
                size(free)
            );
        }
        for ((from, to, why), bytes) in refused.iter().zip(&bytes) {
            check_cancel(cancel)?;
            let name = file_name(from);
            progress(&copy_line(&name, *bytes, why));
            made.push(to);
            copy::full_copy(from, to, why, progress, cancel)?;
        }
        Ok(hows)
    })();
    if r.is_err() {
        for f in made {
            let _ = std::fs::remove_file(f);
        }
    }
    r
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The full copy a take of `vm` would make, where its raw disks are on a file system that makes
/// no reflink into its `snapshots`, for the interface to ask about first; None where it makes
/// none.
pub fn take_copy(vm: &Vm) -> Result<Option<FullCopy>> {
    let raws: Vec<PathBuf> = (parts(vm).disks.into_iter())
        .filter(|(_, f)| *f == ImageFormat::Raw)
        .map(|(p, _)| vm.dir.join(p))
        .collect();
    if raws.is_empty() {
        return Ok(None);
    }
    let root = vm.dir.join(DIR);
    std::fs::create_dir_all(&root).with_context(|| format!("create {}", root.display()))?;
    let mut copy = FullCopy {
        bytes: 0,
        line: String::new(),
    };
    for d in &raws {
        if let Err(why) = copy::reflinks_between(d.parent().unwrap_or(&vm.dir), &root) {
            let bytes = copy::data_bytes(d)?;
            copy.bytes += bytes;
            copy.line = copy_line(&file_name(d), bytes, &why);
        }
    }
    Ok((copy.bytes > 0).then_some(copy))
}

/// The full copy a restore of `s` would make, of the raw disks it copied in full; None where it
/// makes none.
pub fn restore_copy(vm: &Vm, s: &Snapshot) -> Option<FullCopy> {
    let d = dir_of(vm, &s.id);
    let mut copy = FullCopy {
        bytes: 0,
        line: String::new(),
    };
    for disk in s.disks.iter().filter(|d| d.how == How::Copy) {
        let bytes = copy::data_bytes(&d.join("disks").join(&disk.path)).unwrap_or(0);
        copy.bytes += bytes;
        copy.line = format!(
            "copying {} back in full, {} of data: the snapshot holds a full copy of it",
            disk.path.display(),
            size(bytes)
        );
    }
    (copy.bytes > 0).then_some(copy)
}

// ------------------------------------------------------------------ take

/// Takes a snapshot of the stopped `vm`, named `name`, or the time it is taken: its own disks,
/// its small files that change, and its settings. A raw disk on a file system that makes no
/// reflink is copied in full, said first through `progress`. A take that fails, or that `cancel`
/// stops, leaves the VM and its snapshots as they were.
pub fn take(
    vm: &Vm,
    name: Option<&str>,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<Snapshot> {
    let _busy = Busy::new();
    stopped(vm, "take the snapshot")?;
    take_parts(vm, &parts(vm), name, progress, cancel)
}

/// [`take`] of the VM's parts `p`.
fn take_parts(
    vm: &Vm,
    p: &Parts,
    name: Option<&str>,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<Snapshot> {
    let existing = list(vm)?;
    let name = match name {
        Some(n) => check_name(n)?,
        None => crate::os::now_stamp("%Y-%m-%d %H:%M:%S"),
    };
    if existing.iter().any(|s| s.name == name) {
        bail!("{} already has a snapshot named {name:?}", vm.name());
    }
    tidy(vm, p, &existing, progress);
    let id = new_id();
    let root = vm.dir.join(DIR);
    std::fs::create_dir_all(&root).with_context(|| format!("create {}", root.display()))?;
    let part = root.join(format!(".{id}.part"));
    let mut tagged = Vec::new();
    let r = take_into(vm, p, &id, &part, name, &mut tagged, progress, cancel).and_then(|s| {
        check_cancel(cancel)?;
        std::fs::rename(&part, root.join(&id))
            .with_context(|| format!("write {}", root.join(&id).display()))?;
        Ok(s)
    });
    match r {
        Ok(s) => Ok(s),
        Err(e) => {
            for d in &tagged {
                let _ = qemu_img(vm.config.profile, "-d", &tag(&id), d);
            }
            let _ = std::fs::remove_dir_all(&part);
            if cancel.load(Ordering::SeqCst) {
                bail!(
                    "the snapshot was stopped, and {} is as it was, with no new snapshot",
                    vm.name()
                );
            }
            Err(e)
        }
    }
}

/// Makes the snapshot `id` of `vm` in `part`: its files first, then its qcow2 disks' internal
/// snapshots, each disk pushed to `tagged` once it has one, and its record last.
#[allow(clippy::too_many_arguments)]
fn take_into(
    vm: &Vm,
    p: &Parts,
    id: &str,
    part: &Path,
    name: String,
    tagged: &mut Vec<PathBuf>,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<Snapshot> {
    std::fs::create_dir_all(part).with_context(|| format!("create {}", part.display()))?;
    std::fs::copy(vm.dir.join(CONFIG_FILE), part.join(CONFIG_FILE))
        .with_context(|| format!("copy {}", vm.dir.join(CONFIG_FILE).display()))?;
    let (mut files, mut absent) = (Vec::new(), Vec::new());
    for rel in &p.files {
        check_cancel(cancel)?;
        let src = vm.dir.join(rel);
        if !src.exists() {
            absent.push(rel.clone());
            continue;
        }
        let dst = part.join("files").join(rel);
        if let Some(d) = dst.parent() {
            std::fs::create_dir_all(d)?;
        }
        copy::file(&src, &dst, progress)?;
        files.push(rel.clone());
    }
    let raws: Vec<&PathBuf> = (p.disks.iter())
        .filter(|(_, f)| *f == ImageFormat::Raw)
        .map(|(r, _)| r)
        .collect();
    let pairs: Vec<(PathBuf, PathBuf)> = (raws.iter())
        .map(|r| (vm.dir.join(r), part.join("disks").join(r)))
        .collect();
    let hows = keep_raw(&pairs, progress, cancel)?;
    let mut disks: Vec<Disk> = (raws.into_iter().zip(hows))
        .map(|(r, how)| Disk {
            path: r.clone(),
            how,
        })
        .collect();
    for (rel, _) in p.disks.iter().filter(|(_, f)| *f == ImageFormat::Qcow2) {
        check_cancel(cancel)?;
        let disk = vm.dir.join(rel);
        qemu_img(vm.config.profile, "-c", &tag(id), &disk)?;
        tagged.push(disk);
        disks.push(Disk {
            path: rel.clone(),
            how: How::Internal,
        });
    }
    let s = Snapshot {
        id: id.to_string(),
        name,
        taken: crate::os::now_stamp("%Y-%m-%d %H:%M:%S"),
        taken_ms: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64),
        migrations: crate::migrate::level(),
        files,
        absent,
        disks,
        left_out: p.left_out.clone(),
    };
    write_record(&part.join(RECORD), &s)?;
    Ok(s)
}

/// A new snapshot's record. Once written, a record is only edited in place
/// ([`rename_record`]).
fn write_record(file: &Path, s: &Snapshot) -> Result<()> {
    write_whole(file, &toml::to_string_pretty(s)?)
}

/// Writes `text` to `file` whole: into a file beside it, which then takes its place.
fn write_whole(file: &Path, text: &str) -> Result<()> {
    let tmp = file.with_extension("toml.tmp");
    std::fs::write(&tmp, text).with_context(|| format!("write {}", tmp.display()))?;
    std::fs::rename(&tmp, file).with_context(|| format!("write {}", file.display()))
}

// ------------------------------------------------------------------ edits in place

/// Sets the string `key` of `table` to `now` in its place, with what is written around it kept,
/// where it reads otherwise; adds it at the table's end where the table lacks it, and removes it
/// where `now` is None. The rest of the table stays as written, with the keys and tables a newer
/// reims-ctl wrote among it, which this one does not know.
fn put_str(table: &mut toml_edit::Table, key: &str, now: Option<&str>) {
    let Some(now) = now else {
        table.remove(key);
        return;
    };
    match table.get_mut(key).and_then(toml_edit::Item::as_value_mut) {
        Some(v) if v.as_str() == Some(now) => {}
        Some(v) => {
            let decor = v.decor().clone();
            *v = now.into();
            *v.decor_mut() = decor;
        }
        None => {
            table.insert(key, toml_edit::value(now));
        }
    }
}

/// Renames the snapshot whose record is `file` to `new`: its `name` alone changes, and every
/// other byte of the record stays.
fn rename_record(file: &Path, new: &str) -> Result<()> {
    let text = std::fs::read_to_string(file).with_context(|| format!("read {}", file.display()))?;
    let mut doc: toml_edit::DocumentMut =
        (text.parse()).with_context(|| format!("parse {}", file.display()))?;
    put_str(&mut doc, "name", Some(new));
    write_whole(file, &doc.to_string())
}

/// The settings a restore writes: `then`, a snapshot's copy of `vm.toml`, with `vm`'s name now
/// and its installer now in place of the ones then (an installer is not the VM's state). Every
/// other byte is the copy's.
fn settings_now(vm: &Vm, then: &str) -> Result<String> {
    let mut doc: toml_edit::DocumentMut = then.parse()?;
    let now: toml_edit::DocumentMut = toml::to_string_pretty(&vm.config)?.parse()?;
    put_str(
        &mut doc,
        "name",
        now.get("name").and_then(toml_edit::Item::as_str),
    );
    let installer =
        (now.get("q35").and_then(|q| q.get("installer"))).and_then(toml_edit::Item::as_str);
    if let Some(q) = doc.get_mut("q35").and_then(toml_edit::Item::as_table_mut) {
        put_str(q, "installer", installer);
    }
    Ok(doc.to_string())
}

/// A new snapshot's id: 16 hex digits from the OS's random source.
fn new_id() -> String {
    let mut b = [0u8; 8];
    getrandom::fill(&mut b).expect("the OS's random source");
    b.iter().map(|x| format!("{x:02x}")).collect()
}

// ------------------------------------------------------------------ restore

/// `p` with `.<suffix>` added to its name.
fn beside(p: &Path, suffix: &str) -> PathBuf {
    let mut s = p.as_os_str().to_os_string();
    s.push(".");
    s.push(suffix);
    PathBuf::from(s)
}

/// What a restore has changed so far, to undo where it fails: the qcow2 disks given [`UNDO`],
/// those it took back to the snapshot, the new files written beside the VM's, and the VM's files
/// moved aside, each with the file it went to.
struct Changes {
    profile: Profile,
    undo: Vec<PathBuf>,
    applied: Vec<PathBuf>,
    new: Vec<PathBuf>,
    moved: Vec<(PathBuf, PathBuf)>,
    placed: Vec<PathBuf>,
}

impl Changes {
    /// Puts back what was changed: each file moved aside, each qcow2 disk taken back as its
    /// [`UNDO`] has it; then removes the new files and the UNDO snapshots. What could not be put
    /// back, to say.
    fn undo(self) -> Vec<String> {
        let mut failed = Vec::new();
        for p in &self.placed {
            let _ = std::fs::remove_file(p);
        }
        for (from, to) in self.moved.iter().rev() {
            if let Err(e) = std::fs::rename(to, from) {
                failed.push(format!("{}: {e}", from.display()));
            }
        }
        for d in &self.applied {
            if let Err(e) = qemu_img(self.profile, "-a", UNDO, d) {
                failed.push(format!("{e:#}"));
            }
        }
        for d in &self.undo {
            let _ = qemu_img(self.profile, "-d", UNDO, d);
        }
        for n in &self.new {
            let _ = std::fs::remove_file(n);
        }
        failed
    }

    /// Removes what the restore kept to undo itself, once it is done.
    fn done(self) {
        for (_, to) in &self.moved {
            let _ = std::fs::remove_file(to);
        }
        for d in &self.undo {
            let _ = qemu_img(self.profile, "-d", UNDO, d);
        }
    }
}

/// Puts the stopped `vm` back as it was in its snapshot named `name`: its disks, its small files
/// and its settings, its copy of `vm.toml`'s bytes, under its name now and with the installer
/// it has now (an installer is not the VM's state: its writes go to an overlay dropped at each
/// stop). The snapshot stays, and so do the others. A raw disk the snapshot copied in full is
/// copied back in full, said first through `progress`. A restore that fails, or that `cancel`
/// stops before it puts the files in place, leaves the VM as it was. What it did, to say.
pub fn restore(
    vm: &Vm,
    name: &str,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<String> {
    let _busy = Busy::new();
    stopped(vm, "restore the snapshot")?;
    let s = find(vm, name)?;
    let d = dir_of(vm, &s.id);
    let file = d.join(CONFIG_FILE);
    let text =
        std::fs::read_to_string(&file).with_context(|| format!("read {}", file.display()))?;
    let settings = settings_now(vm, &text).with_context(|| format!("parse {}", file.display()))?;
    let config: VmConfig =
        toml::from_str(&settings).with_context(|| format!("parse {}", file.display()))?;
    config.check()?;
    for disk in s.disks.iter().filter(|d| d.how == How::Internal) {
        let f = vm.dir.join(&disk.path);
        if !tags(&f).contains(&tag(&s.id)) {
            bail!(
                "{} no longer holds the snapshot {name:?}: it was replaced or changed outside \
                 reims-ctl, so the snapshot can't be restored",
                paths::tilde(&f)
            );
        }
    }
    let mut c = Changes {
        profile: vm.config.profile,
        undo: Vec::new(),
        applied: Vec::new(),
        new: Vec::new(),
        moved: Vec::new(),
        placed: Vec::new(),
    };
    // The OpenCore image the VM has, where the snapshot's settings name another file: one
    // `opencore::renew` made since, which no settings name once the restore is done.
    let replaced = match (&vm.config.q35, &config.q35) {
        (Some(now), Some(then)) => match (own(vm, &now.opencore), own(vm, &then.opencore)) {
            (Some(a), Some(b)) if a != b => Some(vm.dir.join(a)),
            _ => None,
        },
        _ => None,
    };
    let r = restore_with(vm, &s, &d, &settings, &mut c, progress, cancel);
    match r {
        Ok(()) => {
            c.done();
            if let Some(f) = replaced {
                let _ = std::fs::remove_file(f);
            }
            if s.migrations < crate::migrate::level() {
                crate::migrate::defer(&vm.dir);
            }
            Ok(format!(
                "{}: back as it was in {:?}, taken {}",
                vm.name(),
                s.name,
                s.taken
            ))
        }
        Err(e) => {
            let failed = c.undo();
            let stopped = cancel.load(Ordering::SeqCst);
            let e = if stopped {
                anyhow::anyhow!("the restore was stopped")
            } else {
                e
            };
            if failed.is_empty() {
                Err(e.context(format!("{} is as it was", vm.name())))
            } else {
                Err(e.context(format!(
                    "{} could not be put back as it was: {}",
                    vm.name(),
                    failed.join("; ")
                )))
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn restore_with(
    vm: &Vm,
    s: &Snapshot,
    d: &Path,
    settings: &str,
    c: &mut Changes,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<()> {
    // The new files beside the VM's: its raw disks and small files as the snapshot has them.
    let raws: Vec<&Disk> = s.disks.iter().filter(|x| x.how != How::Internal).collect();
    let pairs: Vec<(PathBuf, PathBuf)> = (raws.iter())
        .map(|x| {
            (
                d.join("disks").join(&x.path),
                beside(&vm.dir.join(&x.path), NEW),
            )
        })
        .collect();
    for (_, to) in &pairs {
        // One a restore that stopped left, which a clone would not replace.
        let _ = std::fs::remove_file(to);
        c.new.push(to.clone());
    }
    keep_raw(&pairs, progress, cancel)?;
    for f in &s.files {
        check_cancel(cancel)?;
        let to = beside(&vm.dir.join(f), NEW);
        let _ = std::fs::remove_file(&to);
        c.new.push(to.clone());
        copy::file(&d.join("files").join(f), &to, progress)?;
    }
    // The qcow2 disks: each one's state now kept as UNDO, then each taken back.
    let internal: Vec<PathBuf> = (s.disks.iter())
        .filter(|x| x.how == How::Internal)
        .map(|x| vm.dir.join(&x.path))
        .collect();
    for disk in &internal {
        check_cancel(cancel)?;
        if tags(disk).iter().any(|t| t == UNDO) {
            qemu_img(c.profile, "-d", UNDO, disk)?;
        }
        qemu_img(c.profile, "-c", UNDO, disk)?;
        c.undo.push(disk.clone());
    }
    check_cancel(cancel)?;
    for disk in &internal {
        c.applied.push(disk.clone());
        qemu_img(c.profile, "-a", &tag(&s.id), disk)?;
    }
    // The files, each new one in place of the VM's, which moves aside until the restore is
    // done; a file the VM did not have then moves aside too.
    let swaps = (raws.iter().map(|x| &x.path)).chain(&s.files);
    for rel in swaps {
        let live = vm.dir.join(rel);
        if live.exists() {
            let old = beside(&live, OLD);
            std::fs::rename(&live, &old).with_context(|| format!("move {}", live.display()))?;
            c.moved.push((live.clone(), old));
        }
        let new = beside(&live, NEW);
        std::fs::rename(&new, &live).with_context(|| format!("replace {}", live.display()))?;
        c.placed.push(live);
    }
    for rel in &s.absent {
        let live = vm.dir.join(rel);
        if live.exists() {
            let old = beside(&live, OLD);
            std::fs::rename(&live, &old).with_context(|| format!("move {}", live.display()))?;
            c.moved.push((live, old));
        }
    }
    // The settings last.
    let live = vm.dir.join(CONFIG_FILE);
    let old = beside(&live, OLD);
    std::fs::copy(&live, &old).with_context(|| format!("copy {}", live.display()))?;
    c.moved.push((live.clone(), old));
    write_whole(&live, settings)
}

// ------------------------------------------------------------------ rename and delete

/// Renames `vm`'s snapshot `name` to `new`, which only its record holds. What it did, to say.
pub fn rename(vm: &Vm, name: &str, new: &str) -> Result<String> {
    let s = find(vm, name)?;
    let new = check_name(new)?;
    if new == s.name {
        return Ok(format!(
            "{}: the snapshot is already named {new:?}",
            vm.name()
        ));
    }
    if list(vm)?.iter().any(|o| o.name == new) {
        bail!("{} already has a snapshot named {new:?}", vm.name());
    }
    rename_record(&dir_of(vm, &s.id).join(RECORD), &new)?;
    Ok(format!(
        "{}: renamed the snapshot {name:?} to {new:?}",
        vm.name()
    ))
}

/// Deletes the stopped `vm`'s snapshot `name`, freeing the space it held: its qcow2 disks'
/// internal snapshots and its directory. What it did, to say.
pub fn delete(vm: &Vm, name: &str, progress: &mut dyn FnMut(&str)) -> Result<String> {
    stopped(vm, "delete the snapshot")?;
    let s = find(vm, name)?;
    let held = held(vm, &s);
    let root = vm.dir.join(DIR);
    let going = root.join(format!(".{}.deleting", s.id));
    std::fs::rename(root.join(&s.id), &going)
        .with_context(|| format!("move {}", root.join(&s.id).display()))?;
    for disk in s.disks.iter().filter(|d| d.how == How::Internal) {
        let f = vm.dir.join(&disk.path);
        if tags(&f).contains(&tag(&s.id)) {
            qemu_img(vm.config.profile, "-d", &tag(&s.id), &f)?;
        }
    }
    std::fs::remove_dir_all(&going).with_context(|| format!("remove {}", going.display()))?;
    let others = list(vm)?;
    tidy(vm, &parts(vm), &others, progress);
    let freed = if held.unknown {
        String::new()
    } else {
        format!(", freeing {}", size(held.bytes))
    };
    Ok(format!(
        "{}: deleted the snapshot {:?}{freed}",
        vm.name(),
        s.name
    ))
}

#[cfg(test)]
mod tests;
