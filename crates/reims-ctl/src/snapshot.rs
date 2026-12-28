//! A VM's snapshots: its persistent state at one moment, under a name, to go back to. The CLI's
//! `snapshot` commands and the interface's snapshots view are callers of this module alone.
//!
//! A snapshot keeps what the VM keeps between its runs, and, where it is taken of a VM that runs
//! ([`checkpoint`]), its memory and devices' state with it, as a suspend saves them
//! ([`crate::suspend::keep_in`]):
//! - each disk of its own, one in its directory: a qcow2 disk as an internal snapshot of the
//!   image, `reims-ctl-<id>`, which `qemu-img snapshot` makes with the qemu-img reims-ctl runs
//!   (`install::qemu_img`), instant and the same on every file system; a raw disk (every arm64
//!   VM's, and an x86-64 VM's raw image copied in) as a file of its own, a reflink or clone
//!   where the file system makes one, else a full copy of its data ([`keep_raw`]);
//! - its small files that change, copied (a reflink or clone where the file system makes one):
//!   an x86-64 VM's OVMF variables, which hold its boot entries, and its OpenCore image, which
//!   reims-ctl itself rewrites (`opencore::match_processor_type` refuses an image holding
//!   internal snapshots, and `opencore::renew` replaces the file); an arm64 VM's auxiliary
//!   storage as QEMU attaches it, which holds its NVRAM, and Ambrosia's bundle for its macOS,
//!   which an upgrade replaces;
//! - its settings, `vm.toml`.
//!
//! A disk used in place, outside the VM's directory, and a disk of the host's given whole are
//! not the VM's own: no snapshot keeps them, and the list and each take say so ([`left_out`],
//! [`took`]).
//!
//! Each snapshot is a directory in the VM's `snapshots`, by its id: its record,
//! `snapshot.toml`, with its name, which only the record holds (qemu-img renames no internal
//! snapshot), the copies of its settings and small files, and of its raw disks. A take builds
//! it as `.<id>.part` and renames it into place last; a take or restore that fails or is
//! stopped part way leaves the VM as it was ([`take`], [`restore`]). Both refuse a VM that
//! runs. Deleting a VM deletes its directory, and with it its snapshots.
//!
//! An upgrade of an arm64 VM's macOS (upgrade.rs) goes in as a restore does: [`put_upgrade`] makes
//! its files a snapshot marked `upgrade`, which only that restore uses, so one cut off part way is
//! finished as any restore is.
//!
//! A record a newer reims-ctl wrote may hold keys and tables this one does not know, and so may
//! the copy of `vm.toml`: both are written as reims-ctl's other records are
//! ([`crate::record::text_over`]). A rename edits the record's name in place and leaves every
//! other byte ([`rename_record`]); a restore puts the copy's bytes back, with the VM's name and
//! installer now edited in where they differ ([`settings_now`]); either is refused, with nothing
//! changed, where the file holds what this build can't keep. They are read as those records are
//! too ([`old_text`]): only a file that is not there is none. A record this build can't read as
//! a snapshot, as a newer build may write one, is left out of the list, and its snapshot kept:
//! what tidies the disks goes by the snapshots' directories ([`tidy`]).

pub mod checkpoint;
mod qcow2;

use crate::copy;
use crate::host::Profile;
use crate::install;
use crate::paths::{self, file_name};
use crate::record::old_text;
use crate::reims_util::size;
use crate::runtime;
use crate::vm::{CONFIG_FILE, ImageFormat, Vm, VmConfig};
use crate::work::Count;
use anyhow::{Context, Result, bail};
use reims_restore::sys::{steps, synced};
use serde::{Deserialize, Serialize};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// The directory of a VM's snapshots, in its directory.
pub const DIR: &str = "snapshots";

/// In a snapshot's directory, the memory of the VM it was taken of as it ran.
const MEMORY: &str = "memory";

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

impl LeftOut {
    /// What the `snapshot` commands say of it, as they take a snapshot and as they list them.
    pub fn line(&self) -> String {
        format!(
            "not in snapshots: {} ({})",
            paths::tilde(&self.path),
            self.why
        )
    }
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
    /// Whether it was taken of the VM as it ran, and keeps its memory: put back, the VM is
    /// suspended with it, and goes on from there at its next start. An older reims-ctl puts the
    /// rest back alone, as a VM whose power was cut then.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub memory: bool,
    /// Whether a way back kept the present in it by itself, and nobody named it since: a later way
    /// back lets it go ([`checkpoint::go_back`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub by_go_back: bool,
    /// An upgrade's files on their way into the VM ([`put_upgrade`]), not a state it was in: they
    /// are moved, not copied, out of it, and it goes once they are in. Its name is the upgrade's.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub upgrade: bool,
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

/// How the name ends of a snapshot's directory that is being deleted.
const DELETING: &str = ".deleting";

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
    /// Its memory too: it is suspended.
    memory: bool,
}

/// `p`, a path of the VM's settings, relative to its directory, where it is in it: one of the
/// VM's own files.
pub(crate) fn own(vm: &Vm, p: &Path) -> Option<PathBuf> {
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
        memory: false,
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
        for f in [vm.aux_trimmed(), vm.ambrosia_config()] {
            match own(vm, &f) {
                Some(rel) => p.files.push(rel),
                None => p.left_out.push(LeftOut {
                    path: f,
                    why: outside.into(),
                }),
            }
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

/// What the snapshot `s` of `vm`'s, just taken, is said to be: its name, its space, and a line for
/// each file it doesn't keep.
pub fn took(vm: &Vm, s: &Snapshot) -> String {
    let mut lines = vec![format!(
        "{}: took the snapshot {:?}, which takes {}",
        vm.name(),
        s.name,
        held(vm, s).describe()
    )];
    lines.extend(s.left_out.iter().map(LeftOut::line));
    lines.join("\n")
}

// ------------------------------------------------------------------ the list

/// `vm`'s snapshots, in the order they were taken. A directory with no record, or whose record
/// this build can't read as a snapshot (a newer build's), is left out; a record that is there and
/// can't be read at all is refused ([`old_text`]). An upgrade's files are in it only while their
/// way into the VM is cut off, to be finished by name.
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
        let Some(text) = old_text(&e.path().join(RECORD))? else {
            continue;
        };
        if let Ok(mut s) = toml::from_str::<Snapshot>(&text) {
            s.id = id;
            let here = |s: &Snapshot| {
                let journal = read_journal(vm).ok().flatten();
                journal.is_some_and(|j| j.id == s.id)
            };
            if !s.upgrade || here(&s) {
                v.push(s);
            }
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
    /// It holds the VM's memory.
    pub memory: bool,
}

impl Held {
    /// For the list: `1.2 GB`; `20.1 GB, a full copy`; `unknown`.
    pub fn describe(&self) -> String {
        let space = if self.unknown {
            "unknown".into()
        } else if self.copied {
            format!("{}, a full copy", size(self.bytes))
        } else {
            size(self.bytes)
        };
        match self.memory {
            true => format!("{space}, with its memory"),
            false => space,
        }
    }
}

/// The space snapshot `s` of `vm` holds: its qcow2 disks' clusters only it refers to
/// (qcow2.rs), its raw disks' copies' blocks no other file shares, all of a full copy, and its
/// small files. A disk with snapshots has the counts of its clusters' uses in its file only once
/// its QEMU has closed it ([`counts_lazily`]), so while the VM runs, and after its QEMU was
/// killed, this can be less than the snapshot holds.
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
    if s.memory {
        h.memory = true;
        h.bytes += crate::suspend::kept_bytes(&d.join(MEMORY));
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

/// The takes and restores running in this process.
static RUNNING: Count = Count::new();

/// The flag the takes and restores of this process watch.
pub fn cancel_flag() -> &'static AtomicBool {
    &CANCEL
}

/// From now, Ctrl-C (SIGINT), SIGTERM and the terminal's close, and Ctrl+Break on Windows, stop
/// this process's take or restore where it is, which leaves the VM as it was.
pub fn stop_at_interrupt() {
    crate::os::set_at_interrupt(&CANCEL);
}

/// Stops the takes and restores running in this process and waits up to `timeout` for each to
/// put the VM back as it was; whether they all did.
pub fn stop_all(timeout: Duration) -> bool {
    CANCEL.store(true, Ordering::SeqCst);
    RUNNING.wait(timeout)
}

fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::SeqCst) {
        bail!("stopped");
    }
    Ok(())
}

// ------------------------------------------------------------------ the checks

/// Refuses a VM that runs, or one whose own files another VM uses in place that runs, or is
/// suspended and would not come back once they change: `what` is what to do once it is shut down.
/// Refuses too where that can't be told ([`runtime::other_using`], [`runtime::other_suspended`]):
/// the list of VMs can't be read, or a VM whose settings don't read runs, or is suspended with a
/// record that doesn't read either.
pub(crate) fn stopped(vm: &Vm, what: &str) -> Result<()> {
    let name = vm.name();
    if let Some(p) = runtime::pid(vm) {
        bail!(
            "{name} is running (pid {p}): shut it down first (reims-ctl stop {name}), then \
             {what}"
        );
    }
    others_off(vm, what)
}

/// Refuses while another VM runs or is suspended on the files of `vm`'s that a snapshot has.
fn others_off(vm: &Vm, what: &str) -> Result<()> {
    let name = vm.name();
    let p = parts(vm);
    let ours: Vec<PathBuf> = (p.disks.iter().map(|(f, _)| f))
        .chain(&p.files)
        .map(|f| paths::real(&vm.dir.join(f)))
        .collect();
    let on_ours = |other: &Vm| other.files().iter().any(|f| ours.contains(&paths::real(f)));
    let whether = format!("another VM runs on {name}'s files");
    if let Some(other) = runtime::other_using(Some(&vm.dir), &whether, |other| {
        runtime::pid(other).is_some() && on_ours(other)
    })? {
        bail!("{other} is running on {name}'s files: shut it down first, then {what}");
    }
    let whether = format!("another VM is suspended on {name}'s files");
    if let Some(other) = runtime::other_suspended(vm, &whether, |f| ours.contains(&paths::real(f)))?
    {
        bail!(
            "{} is suspended on {name}'s files, and can't be brought back once they change: {}; \
             then {what}",
            other.name,
            other.ways
        );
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
    steps::step(&format!("qemu-img snapshot {op}"), disk)?;
    let img = install::qemu_img(profile)?;
    #[expect(
        clippy::disallowed_methods,
        reason = "ended early, it leaves half a change"
    )]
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

/// The internal snapshots of the qcow2 image at `disk`, by name ([`qcow2::names`]): none where no
/// qcow2 image is there, and an error, not none, where one is there and can't be read.
pub(crate) fn tags(disk: &Path) -> Result<Vec<String>> {
    qcow2::names(disk)
}

/// Whether QEMU may write how often each cluster of the VM's disk at `disk` is used only as it
/// closes the image, qcow2's `lazy-refcounts=on`: for a disk with internal snapshots, whoever
/// took them. The guest's first write to each cluster a snapshot shares puts the data in a new
/// cluster and takes one use off the old one. While the file's counts are to be right at every
/// moment, the two changes have to reach the drive in opposite orders (block/qcow2-cluster.c,
/// `qcow2_alloc_cluster_link_l2`), so each such write flushes the image's file twice, with every
/// other read and write of the guest waiting: docs/qemu.md, "Linux hosts: the guest's disk", has
/// the figures.
///
/// Its price is a mark in the image while it is open: where QEMU ended without closing it, on a
/// kill or a power cut, the next QEMU or qemu-img that opens it to write counts its clusters again
/// first (block/qcow2.c, "Repair image if dirty"), and one that only reads it reads it as it is.
/// So a disk without snapshots, which gains little, does without. So does one of version 2, where
/// QEMU refuses the option, and one that can't be read.
pub fn counts_lazily(disk: &Path) -> bool {
    qcow2::v3_with_snapshots(disk).unwrap_or(false)
}

/// Deletes the internal snapshots reims-ctl kept in the qcow2 image at `disk`, a copy of another
/// VM's disk made for a new VM: they are that VM's, whose records the copy has none of. How many
/// it deleted.
pub fn drop_carried(disk: &Path, profile: Profile) -> Result<usize> {
    let mine: Vec<String> = tags(disk)?
        .into_iter()
        .filter(|t| t.starts_with(TAG))
        .collect();
    for t in &mine {
        qemu_img(profile, "-d", t, disk)?;
    }
    Ok(mine.len())
}

/// Removes what a take, a delete or a restore left: the hidden directories in `snapshots`, an
/// upgrade's files that no restore is putting in, the files beside the VM's ([`NEW`], [`OLD`]), and
/// the internal snapshots of reims-ctl's in the VM's qcow2 disks whose id no snapshot's directory
/// has, saying how many of those it removed; then, where it found a directory or such a snapshot,
/// frees the clusters the cut left in use ([`reclaim`]). It goes by the directories, not the
/// records, so a snapshot whose record this build can't read keeps its internal snapshots; where it
/// can't read the directories, it removes nothing, nor inside a disk whose snapshots it can't read.
/// While a restore's [`Journal`] is there, its [`UNDO`] and the files beside the VM's stay.
fn tidy(vm: &Vm, p: &Parts, progress: &mut dyn FnMut(&str)) {
    let mut cut = false;
    let mut kept = Vec::new();
    let restoring = journal_file(vm).exists();
    match std::fs::read_dir(vm.dir.join(DIR)) {
        Ok(entries) => {
            for e in entries {
                let Ok(e) = e else { return };
                let name = e.file_name().to_string_lossy().into_owned();
                let dir = e.path().is_dir();
                if name.starts_with('.') || (dir && !restoring && is_upgrade(&e.path())) {
                    if dir {
                        cut |= steps::remove_dir_all(e.path()).is_ok();
                    }
                } else if dir {
                    kept.push(name);
                }
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(_) => return,
    }
    if !restoring {
        let disks = p.disks.iter().map(|(rel, _)| rel.as_path());
        for rel in
            (disks.chain(p.files.iter().map(PathBuf::as_path))).chain([Path::new(CONFIG_FILE)])
        {
            for left in [NEW, OLD] {
                let _ = steps::remove_file(beside(&vm.dir.join(rel), left));
            }
        }
    }
    for (rel, format) in &p.disks {
        if *format != ImageFormat::Qcow2 {
            continue;
        }
        let disk = vm.dir.join(rel);
        let Ok(inside) = tags(&disk) else { continue };
        let stray: Vec<String> = inside
            .into_iter()
            .filter(|t| {
                t.strip_prefix(TAG)
                    .is_some_and(|id| !kept.iter().any(|k| k == id) && !(restoring && t == UNDO))
            })
            .collect();
        let gone = stray
            .iter()
            .filter(|t| qemu_img(vm.config.profile, "-d", t, &disk).is_ok())
            .count();
        if gone > 0 {
            cut = true;
            progress(&format!(
                "removed {gone} snapshot{} inside {} that no snapshot of {} names, left by a \
                 take or restore that stopped part way, or by the VM the disk was copied from",
                if gone == 1 { "" } else { "s" },
                rel.display(),
                vm.name()
            ));
        }
    }
    if cut {
        for (rel, format) in &p.disks {
            if *format == ImageFormat::Qcow2
                && let Some(m) = reclaim(vm.config.profile, &vm.dir.join(rel))
            {
                progress(&m);
            }
        }
    }
}

/// Whether the snapshot in `dir` is an upgrade's files ([`Snapshot::upgrade`]).
fn is_upgrade(dir: &Path) -> bool {
    let text = old_text(&dir.join(RECORD)).ok().flatten();
    text.and_then(|t| toml::from_str::<Snapshot>(&t).ok())
        .is_some_and(|s| s.upgrade)
}

/// Frees the clusters of the qcow2 disk `disk` that no table of the image refers to:
/// `qemu-img check -r leaks`. qemu-img leaves such clusters in use where it is cut off part
/// way through making, going back to or deleting an internal snapshot, as it changes the
/// refcounts first; they hold space and nothing else, and nothing but this frees them. What
/// it freed, to say; None where it freed nothing, or qemu-img's check did not run.
fn reclaim(profile: Profile, disk: &Path) -> Option<String> {
    let img = install::qemu_img(profile).ok()?;
    #[expect(
        clippy::disallowed_methods,
        reason = "ended early, it leaves half a change"
    )]
    let out = Command::new(&img)
        .args(["check", "--output=json", "-r", "leaks", "-f", "qcow2"])
        .arg(disk)
        .output()
        .ok()?;
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).ok()?;
    let n = v.get("leaks-fixed")?.as_u64().filter(|&n| n > 0)?;
    Some(format!(
        "freed {n} cluster{} of {} that a cut-off snapshot step left in use",
        if n == 1 { "" } else { "s" },
        file_name(disk)
    ))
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
                steps::create_dir_all(d).with_context(|| format!("create {}", d.display()))?;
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
        let _awake = crate::awake::hold();
        for ((from, to, why), bytes) in refused.iter().zip(&bytes) {
            check_cancel(cancel)?;
            let name = file_name(from);
            progress(&copy::in_full(&name, *bytes, why));
            made.push(to);
            copy::full_copy(from, to, why, progress, cancel)?;
        }
        Ok(hows)
    })();
    if r.is_err() {
        for f in made {
            let _ = steps::remove_file(f);
        }
    }
    r
}

/// The full copy a take of `vm` would make, where its raw disks are on a file system that makes
/// no reflink into its `snapshots`, for the interface to ask about first; None where it makes
/// none.
pub fn take_copy(vm: &Vm) -> Result<Option<FullCopy>> {
    refuse_first_boot(vm)?;
    let raws: Vec<PathBuf> = (parts(vm).disks.into_iter())
        .filter(|(_, f)| *f == ImageFormat::Raw)
        .map(|(p, _)| vm.dir.join(p))
        .collect();
    if raws.is_empty() {
        return Ok(None);
    }
    let root = vm.dir.join(DIR);
    steps::create_dir_all(&root).with_context(|| format!("create {}", root.display()))?;
    let mut copy = FullCopy {
        bytes: 0,
        line: String::new(),
    };
    for d in &raws {
        if let Err(why) = copy::reflinks_between(d.parent().unwrap_or(&vm.dir), &root) {
            let bytes = copy::data_bytes(d)?;
            copy.bytes += bytes;
            copy.line = copy::in_full(&file_name(d), bytes, &why);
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
    let _busy = RUNNING.one();
    let _held = crate::hold::with_disk(vm, "taking a snapshot of it")?;
    refuse_waiting(vm)?;
    stopped(vm, "take the snapshot")?;
    refuse_first_boot(vm)?;
    take_parts(vm, &parts(vm), name, progress, cancel)
}

/// [`take`] of `vm` as it is suspended, its memory with it. It stays suspended, also where the
/// take fails.
fn take_suspended(
    vm: &Vm,
    name: &str,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<Snapshot> {
    let _busy = RUNNING.one();
    let _held = crate::hold::with_disk(vm, "taking a snapshot of it")?;
    refuse_cut_off(vm)?;
    // Its QEMU may stand there still, and has let go of its disks.
    others_off(vm, "take the snapshot")?;
    let p = Parts {
        memory: true,
        ..parts(vm)
    };
    crate::suspend::unsettle(vm, &kept_of(vm, &p))?;
    let taken = take_parts(vm, &p, Some(name), progress, cancel);
    // Where this fails, its record goes on saying that its files are changed by reims-ctl.
    let _ = crate::suspend::settle(vm);
    taken
}

/// The files of `vm` that a snapshot of its parts `p` keeps, and its firmware's code, which nothing
/// writes.
fn kept_of(vm: &Vm, p: &Parts) -> Vec<PathBuf> {
    let kept = p.disks.iter().map(|(d, _)| d).chain(&p.files);
    let code = vm.config.q35.as_ref().map(|q| vm.path(&q.firmware_code));
    kept.map(|f| vm.dir.join(f)).chain(code).collect()
}

/// Refuses a snapshot of an arm64 VM whose first boot is left ([`crate::first_boot::left`]): its
/// disk needs that boot finished with the copies its restore left beside it, which the finish
/// removes for good, so a VM put back on that disk later would never start.
fn refuse_first_boot(vm: &Vm) -> Result<()> {
    if crate::first_boot::left(vm) {
        let name = vm.name();
        bail!(
            "{name} has not finished its first boot, and could not start from a snapshot taken \
             before it has: start {name} once, shut it down when macOS is up, and take the snapshot \
             then"
        );
    }
    Ok(())
}

/// The level of reims-ctl's migrations a snapshot records ([`crate::migrate::level`]). Refused,
/// naming their record, while it can't be read: neither a take's level nor what a restore has run
/// again at the VM's next start would be known, so each is refused before it changes anything.
fn migrations(vm: &Vm) -> Result<u32> {
    crate::migrate::level().with_context(|| {
        format!(
            "{}: snapshots wait until reims-ctl can read the record of its updates to its VMs",
            vm.name()
        )
    })
}

/// The name of a new snapshot of `vm`: `name`, or the time now; refused where another has it.
fn new_name(vm: &Vm, name: Option<&str>) -> Result<String> {
    let name = match name {
        Some(n) => check_name(n)?,
        None => crate::os::now_stamp("%Y-%m-%d %H:%M:%S"),
    };
    if list(vm)?.iter().any(|s| s.name == name) {
        bail!("{} already has a snapshot named {name:?}", vm.name());
    }
    Ok(name)
}

/// [`take`] of the VM's parts `p`.
fn take_parts(
    vm: &Vm,
    p: &Parts,
    name: Option<&str>,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<Snapshot> {
    let name = new_name(vm, name)?;
    let level = migrations(vm)?;
    tidy(vm, p, progress);
    let id = new_id();
    let root = vm.dir.join(DIR);
    steps::create_dir_all(&root).with_context(|| format!("create {}", root.display()))?;
    let part = root.join(format!(".{id}.part"));
    let mut tagged = Vec::new();
    let r = take_into(
        vm,
        p,
        &id,
        &part,
        name,
        level,
        &mut tagged,
        progress,
        cancel,
    )
    .and_then(|s| {
        check_cancel(cancel)?;
        crate::os::rename_held(&part, &root.join(&id), crate::os::HELD_FOLDER)
            .with_context(|| format!("write {}", root.join(&id).display()))?;
        Ok(s)
    });
    match r {
        Ok(s) => Ok(s),
        Err(e) => {
            for d in &tagged {
                let _ = qemu_img(vm.config.profile, "-d", &tag(&id), d);
            }
            let _ = steps::remove_dir_all(&part);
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
/// snapshots, each disk pushed to `tagged` once it has one, and its record last, which keeps
/// `level`, the migrations' ([`migrations`]).
#[allow(clippy::too_many_arguments)]
fn take_into(
    vm: &Vm,
    p: &Parts,
    id: &str,
    part: &Path,
    name: String,
    level: u32,
    tagged: &mut Vec<PathBuf>,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<Snapshot> {
    steps::create_dir_all(part).with_context(|| format!("create {}", part.display()))?;
    // Each copy is on the disk before the record that names it.
    let settings = vm.dir.join(CONFIG_FILE);
    copy::file(&settings, &part.join(CONFIG_FILE), progress)?;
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
            steps::create_dir_all(d)?;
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
    if p.memory {
        check_cancel(cancel)?;
        crate::suspend::keep_in(vm, &part.join(MEMORY))?;
    }
    let s = Snapshot {
        id: id.to_string(),
        name,
        taken: crate::os::now_stamp("%Y-%m-%d %H:%M:%S"),
        taken_ms: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64),
        migrations: level,
        memory: p.memory,
        by_go_back: false,
        upgrade: false,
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

/// Writes `text` to `file` whole: into a file of this save's own beside it, which then takes its
/// place ([`crate::record::replace`]), so two saves at once leave one's text, never a mix.
fn write_whole(file: &Path, text: &str) -> Result<()> {
    crate::record::replace(file, text.as_bytes())
        .with_context(|| format!("write {}", file.display()))
}

/// Moves a file of a restore's from `from` to `to` ([`crate::os::rename_held`]).
fn move_file(from: &Path, to: &Path) -> std::io::Result<()> {
    crate::os::rename_held(from, to, crate::os::HELD_FILE)
}

// ------------------------------------------------------------------ edits in place

/// Renames `s`, a snapshot of `vm`'s, to `new` in its record, written over the file as it is
/// ([`crate::record::text_over`]): its `name` alone changes.
fn rename_record(vm: &Vm, s: &Snapshot, new: &str) -> Result<()> {
    let mut renamed = s.clone();
    renamed.name = new.to_string();
    renamed.by_go_back = false;
    edit_record(vm, s, renamed)
}

/// Writes `with` over the record of `s`, a snapshot of `vm`'s, as it is in the file
/// ([`crate::record::text_over`]).
fn edit_record(vm: &Vm, s: &Snapshot, mut with: Snapshot) -> Result<()> {
    let file = dir_of(vm, &s.id).join(RECORD);
    let old = old_text(&file)?.with_context(|| format!("{} is gone", file.display()))?;
    // The id is the directory's name, not in the record.
    with.id = String::new();
    let text = crate::record::text_over(&with, &file, Some(&old), &[])?;
    write_whole(&file, &text)
}

/// Says in the record of `vm`'s new snapshot `s` that a way back made it.
fn mark_by_go_back(vm: &Vm, s: &Snapshot) -> Result<()> {
    let mut marked = s.clone();
    marked.by_go_back = true;
    write_record(&dir_of(vm, &s.id).join(RECORD), &marked)
}

/// The settings a restore writes, and what they read as: `then`, the text of `file`, a
/// snapshot's copy of `vm.toml`, with `vm`'s name now and its installer now in place of the ones
/// then (an installer is not the VM's state), written over it as a save writes the VM's settings
/// ([`crate::record::text_over`]). Every other byte is the copy's, but for the keys a save drops
/// ([`crate::vm::RETIRED`]).
fn settings_now(vm: &Vm, file: &Path, then: &str) -> Result<(String, VmConfig)> {
    let mut config: VmConfig =
        toml::from_str(then).with_context(|| format!("parse {}", file.display()))?;
    // An interface can have read `vm` before a rename.
    config.name = Vm::load(&vm.dir).map_or_else(|_| vm.config.name.clone(), |now| now.config.name);
    if let (Some(t), Some(n)) = (&mut config.q35, &vm.config.q35) {
        t.installer = n.installer.clone();
    }
    let text = crate::record::text_over(&config, file, Some(then), &crate::vm::RETIRED)?;
    Ok((text, config))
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

/// The journal of a restore under way, in the VM's `snapshots` ([`Journal`]).
const JOURNAL: &str = ".restoring";

/// A restore's steps, in their order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Step {
    /// The snapshot's files are copied beside the VM's: nothing of the VM's has changed.
    Prepare,
    /// Each qcow2 disk's state now is kept as [`UNDO`]: no disk's data has changed.
    Undo,
    /// The qcow2 disks are taken back to the snapshot.
    Apply,
    /// The snapshot's files take the place of the VM's.
    Swap,
    /// The settings are written.
    Settings,
    /// The VM is as the snapshot has it, and what the restore kept to undo itself goes.
    Finish,
}

/// A restore's journal, `snapshots/.restoring`: written before the restore changes anything of
/// the VM's, again as each step starts, each time synced to the disk, and removed as its last
/// act. While it is there, the restore was cut off part way (the host died, or the process was
/// killed): the VM does not start, its files are not deleted unasked, no snapshot command runs
/// but the same restore, which finishes it ([`cut_off`]), and nothing removes [`UNDO`] or the
/// files beside the VM's.
#[derive(Debug, Serialize, Deserialize)]
struct Journal {
    /// The snapshot restored: its id, and its name, to say.
    id: String,
    name: String,
    step: Step,
    /// The OpenCore image no settings name once the restore is done, in the VM's directory: one
    /// `opencore::renew` made since the snapshot, removed at the end.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    replaced: Option<PathBuf>,
}

fn journal_file(vm: &Vm) -> PathBuf {
    vm.dir.join(DIR).join(JOURNAL)
}

fn read_journal(vm: &Vm) -> Result<Option<Journal>> {
    let f = journal_file(vm);
    match old_text(&f)? {
        Some(t) => toml::from_str(&t)
            .map(Some)
            .with_context(|| format!("read {}", f.display())),
        None => Ok(None),
    }
}

/// Writes the journal so that it is on the disk before the step it names starts ([`write_whole`]).
fn write_journal(vm: &Vm, j: &Journal) -> Result<()> {
    write_whole(&journal_file(vm), &toml::to_string(j)?)
}

/// Syncs a file's data to the disk.
fn sync_file(p: &Path) -> Result<()> {
    steps::open_to_write(p)
        .and_then(|h| synced(&h))
        .with_context(|| format!("sync {}", p.display()))
}

/// What to say where a restore of `vm`'s was cut off part way, its journal there: the VM does
/// not start and no other snapshot command runs until that restore, run again, finishes it.
pub fn cut_off(vm: &Vm) -> Option<String> {
    let name = vm.name();
    match read_journal(vm) {
        Ok(None) => None,
        Ok(Some(j)) => Some(format!(
            "a restore of {:?} was cut off; run it again to finish it: reims-ctl snapshot \
             restore {name} {:?}",
            j.name, j.name
        )),
        Err(e) => Some(format!(
            "a restore was cut off, and what it wrote of its progress doesn't read ({e:#})"
        )),
    }
}

/// Refuses what waits for a restore of `vm`'s that was cut off ([`cut_off`]).
pub fn refuse_cut_off(vm: &Vm) -> Result<()> {
    match cut_off(vm) {
        Some(m) => bail!("{}: {m}", vm.name()),
        None => Ok(()),
    }
}

/// Refuses what would write `vm`'s disks or its other files while a restore of it was cut off
/// ([`refuse_cut_off`]) or it is suspended ([`crate::suspend::refuse_saved`]).
pub fn refuse_waiting(vm: &Vm) -> Result<()> {
    refuse_cut_off(vm)?;
    crate::suspend::refuse_saved(vm, "its disk and its other files must stay as they are")
}

/// Where a test cuts a restore off, as a host that dies there would (`tests::CUT`, a test-only
/// switch).
fn cut(_at: &str) -> Result<()> {
    #[cfg(test)]
    if tests::CUT.with(|c| c.borrow().as_deref() == Some(_at)) {
        tests::CUT.with(|c| c.borrow_mut().take());
        return Err(tests::Cut.into());
    }
    Ok(())
}

#[cfg(test)]
fn was_cut(e: &anyhow::Error) -> bool {
    e.is::<tests::Cut>()
}

#[cfg(not(test))]
fn was_cut(_: &anyhow::Error) -> bool {
    false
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
    /// [`UNDO`] has it. What could not be put back, to say.
    fn put_back(&self) -> Vec<String> {
        let mut failed = Vec::new();
        for p in &self.placed {
            let _ = move_file(p, &beside(p, NEW));
        }
        for (from, to) in self.moved.iter().rev() {
            if let Err(e) = move_file(to, from) {
                failed.push(format!("{}: {e}", from.display()));
            }
        }
        for d in &self.applied {
            if let Err(e) = qemu_img(self.profile, "-a", UNDO, d) {
                failed.push(format!("{e:#}"));
            }
        }
        failed
    }

    /// Removes the new files and the [`UNDO`] snapshots, once the restore's journal is gone: while
    /// it is there the restore is run again, from these, and an upgrade's new files are its only
    /// ones.
    fn clear(self) {
        for d in &self.undo {
            let _ = qemu_img(self.profile, "-d", UNDO, d);
        }
        for n in &self.new {
            let _ = steps::remove_file(n);
        }
    }
}

/// The files a restore puts in place, by their paths in the VM's directory: its raw disks', then
/// its small files'.
fn swaps(s: &Snapshot) -> Vec<&Path> {
    (s.disks.iter().filter(|x| x.how != How::Internal))
        .map(|x| x.path.as_path())
        .chain(s.files.iter().map(PathBuf::as_path))
        .collect()
}

/// The qcow2 disks a restore takes back inside themselves.
fn internal(vm: &Vm, s: &Snapshot) -> Vec<PathBuf> {
    (s.disks.iter().filter(|x| x.how == How::Internal))
        .map(|x| vm.dir.join(&x.path))
        .collect()
}

/// Puts the stopped `vm` back as it was in its snapshot named `name`: its disks, its small files
/// and its settings, its copy of `vm.toml`'s bytes, under its name now and with the installer
/// it has now (an installer is not the VM's state: its writes go to an overlay dropped at each
/// stop). The snapshot stays, and so do the others. A raw disk the snapshot copied in full is
/// copied back in full, said first through `progress`. A restore that fails, or that `cancel`
/// stops before it puts the files in place, leaves the VM as it was; so does one of a snapshot
/// that holds an empty file. One cut off part way (its [`Journal`] there) finishes when run
/// again. One that keeps the VM's memory leaves it suspended with it. What it did, to say.
pub fn restore(
    vm: &Vm,
    name: &str,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<String> {
    let _busy = RUNNING.one();
    let _held = crate::hold::with_disk(vm, "restoring a snapshot of it")?;
    let journal = read_journal(vm)?;
    // The last act of a restore of a VM's memory leaves it suspended.
    if journal.is_none() {
        crate::suspend::refuse_saved(vm, "its snapshots wait")?;
    }
    stopped(vm, "restore the snapshot")?;
    let s = match &journal {
        Some(j) if j.name != name => return refuse_cut_off(vm).map(|()| String::new()),
        Some(j) => (list(vm)?.into_iter())
            .find(|s| s.id == j.id)
            .with_context(|| {
                format!(
                    "{}: a restore of {:?} was cut off, and that snapshot is gone",
                    vm.name(),
                    j.name
                )
            })?,
        None => find(vm, name)?,
    };
    let d = dir_of(vm, &s.id);
    let file = d.join(CONFIG_FILE);
    let text = old_text(&file)?.with_context(|| format!("{} is gone", file.display()))?;
    let (settings, config) = settings_now(vm, &file, &text)?;
    config.check()?;
    for f in internal(vm, &s) {
        if !tags(&f)?.contains(&tag(&s.id)) {
            bail!(
                "{} no longer holds the snapshot {name:?}: it was replaced or changed outside \
                 reims-ctl, so the snapshot can't be restored",
                paths::tilde(&f)
            );
        }
    }
    migrations(vm)?;
    let mut done = match s.upgrade {
        true => format!("{}: {} is in", vm.name(), s.name),
        false => format!(
            "{}: back as it was in {:?}, taken {}",
            vm.name(),
            s.name,
            s.taken
        ),
    };
    if s.memory {
        done.push_str(&match unfit(vm, &s) {
            None => format!(
                ", and suspended with what was open then: reims-ctl start {} goes on from there",
                vm.name()
            ),
            Some(why) => format!(", without what was open then, as {why}"),
        });
    }
    let done = match journal {
        // Cut off once it changed a disk's data: on to the end.
        Some(mut j) if j.step >= Step::Apply => match resume(vm, &s, &settings, &mut j, progress) {
            Ok(()) => Ok(format!("{done}, the restore that was cut off finished")),
            Err(e) if was_cut(&e) => Err(e),
            Err(e) => Err(e.context(format!(
                "{}: the restore of {:?} is not finished; run it again to finish it",
                vm.name(),
                s.name
            ))),
        },
        // Cut off before: from the start, as a restore the journal names.
        j => {
            // The OpenCore image the VM has, where the snapshot's settings name another file:
            // one `opencore::renew` made since, which no settings name once the restore is done.
            let replaced =
                j.and_then(|j| j.replaced)
                    .or_else(|| match (&vm.config.q35, &config.q35) {
                        (Some(now), Some(then)) => {
                            match (own(vm, &now.opencore), own(vm, &then.opencore)) {
                                (Some(a), Some(b)) if a != b => Some(a),
                                _ => None,
                            }
                        }
                        _ => None,
                    });
            let mut j = Journal {
                id: s.id.clone(),
                name: s.name.clone(),
                step: Step::Prepare,
                replaced,
            };
            fresh(vm, &s, &d, &settings, &mut j, progress, cancel).map(|()| done)
        }
    }?;
    if s.memory && crate::suspend::saved(vm) {
        crate::suspend::settle(vm)?;
    }
    if s.upgrade {
        let _ = steps::remove_dir_all(&d);
    }
    Ok(done)
}

/// Why the memory snapshot `s` keeps can't be `vm`'s again; `None` where it can.
fn unfit(vm: &Vm, s: &Snapshot) -> Option<String> {
    crate::suspend::unfit(vm, &dir_of(vm, &s.id).join(MEMORY))
}

/// A restore from its start, `j` its journal: what it changes is undone where it fails or is
/// stopped, and the journal removed then, unless the undo itself fails.
#[allow(clippy::too_many_arguments)]
fn fresh(
    vm: &Vm,
    s: &Snapshot,
    d: &Path,
    settings: &str,
    j: &mut Journal,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<()> {
    steps::create_dir_all(vm.dir.join(DIR))
        .with_context(|| format!("make {}", vm.dir.join(DIR).display()))?;
    write_journal(vm, j)?;
    let mut c = Changes {
        profile: vm.config.profile,
        undo: Vec::new(),
        applied: Vec::new(),
        new: Vec::new(),
        moved: Vec::new(),
        placed: Vec::new(),
    };
    match forward(vm, s, d, settings, j, &mut c, progress, cancel) {
        Ok(()) => finish(vm, s, j).map_err(|e| {
            if was_cut(&e) {
                e
            } else {
                e.context(format!(
                    "{}: the restore of {:?} is not finished; run it again to finish it",
                    vm.name(),
                    s.name
                ))
            }
        }),
        Err(e) if was_cut(&e) => Err(e),
        Err(e) => {
            let mut failed = c.put_back();
            if failed.is_empty()
                && let Err(e) = steps::remove_file(journal_file(vm))
            {
                failed.push(format!("{}: {e}", journal_file(vm).display()));
            }
            let e = if cancel.load(Ordering::SeqCst) {
                anyhow::anyhow!("the restore was stopped")
            } else {
                e
            };
            if failed.is_empty() {
                c.clear();
                Err(e.context(format!("{} is as it was", vm.name())))
            } else {
                // Run again, the restore starts over from the VM's files as they are.
                j.step = Step::Prepare;
                let _ = write_journal(vm, j);
                Err(e.context(format!(
                    "{} could not be put back as it was ({}); run the restore again to finish \
                     it",
                    vm.name(),
                    failed.join("; ")
                )))
            }
        }
    }
}

/// A restore's steps from its start, each named in the journal `j` before it starts.
#[allow(clippy::too_many_arguments)]
fn forward(
    vm: &Vm,
    s: &Snapshot,
    d: &Path,
    settings: &str,
    j: &mut Journal,
    c: &mut Changes,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<()> {
    // No file of these is ever empty: one that is was lost to a power cut soon after the take, by
    // a reims-ctl that did not write it to the disk before the snapshot was listed.
    for f in &s.files {
        let kept = d.join("files").join(f);
        if steps::metadata(&kept).is_ok_and(|m| m.len() == 0) {
            bail!(
                "the snapshot's copy of {} is empty, as a power cut soon after the snapshot was \
                 taken can leave it, so the snapshot can't be restored",
                f.display()
            );
        }
    }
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
    let small: Vec<(PathBuf, PathBuf)> = (s.files.iter())
        .map(|f| (d.join("files").join(f), beside(&vm.dir.join(f), NEW)))
        .collect();
    if s.upgrade {
        for (from, to) in pairs.iter().chain(&small) {
            c.new.push(to.clone());
            // Moved already where this restore was cut off before.
            if from.exists() || !to.exists() {
                move_file(from, to).with_context(|| format!("move {}", from.display()))?;
            }
        }
    } else {
        for (_, to) in &pairs {
            // One a restore that stopped left, which a clone would not replace.
            let _ = steps::remove_file(to);
            c.new.push(to.clone());
        }
        keep_raw(&pairs, progress, cancel)?;
        for (from, to) in &small {
            check_cancel(cancel)?;
            let _ = steps::remove_file(to);
            c.new.push(to.clone());
            copy::file(from, to, progress)?;
        }
    }
    for n in &c.new {
        sync_file(n)?;
    }
    cut("prepare")?;
    // The qcow2 disks: each one's state now kept as UNDO, then each taken back.
    j.step = Step::Undo;
    write_journal(vm, j)?;
    let internal = internal(vm, s);
    for disk in &internal {
        check_cancel(cancel)?;
        if tags(disk)?.iter().any(|t| t == UNDO) {
            qemu_img(c.profile, "-d", UNDO, disk)?;
        }
        qemu_img(c.profile, "-c", UNDO, disk)?;
        c.undo.push(disk.clone());
    }
    cut("undo")?;
    check_cancel(cancel)?;
    j.step = Step::Apply;
    write_journal(vm, j)?;
    for disk in &internal {
        c.applied.push(disk.clone());
        qemu_img(c.profile, "-a", &tag(&s.id), disk)?;
    }
    cut("apply")?;
    // The files, each new one in place of the VM's, which moves aside until the restore is
    // done; a file the VM did not have then moves aside too.
    j.step = Step::Swap;
    write_journal(vm, j)?;
    for rel in swaps(s) {
        let live = vm.dir.join(rel);
        if live.exists() {
            let old = beside(&live, OLD);
            move_file(&live, &old).with_context(|| format!("move {}", live.display()))?;
            c.moved.push((live.clone(), old));
        }
        cut(&format!("moved {}", rel.display()))?;
        let new = beside(&live, NEW);
        move_file(&new, &live).with_context(|| format!("replace {}", live.display()))?;
        c.placed.push(live);
        cut(&format!("swapped {}", rel.display()))?;
    }
    for rel in &s.absent {
        let live = vm.dir.join(rel);
        if live.exists() {
            let old = beside(&live, OLD);
            move_file(&live, &old).with_context(|| format!("move {}", live.display()))?;
            c.moved.push((live, old));
        }
    }
    // The settings last.
    j.step = Step::Settings;
    write_journal(vm, j)?;
    let live = vm.dir.join(CONFIG_FILE);
    let old = beside(&live, OLD);
    steps::copy(&live, &old).with_context(|| format!("copy {}", live.display()))?;
    c.moved.push((live.clone(), old));
    write_whole(&live, settings)?;
    cut("settings")?;
    j.step = Step::Finish;
    write_journal(vm, j)
}

/// The rest of a restore cut off once it changed a disk's data, from what the VM's files show:
/// each qcow2 disk taken back again, each new file beside the VM's put in place, each file the
/// snapshot lacks moved aside, and the settings written. Each of those does the same run twice,
/// so a cut here is finished by the next run too.
fn resume(
    vm: &Vm,
    s: &Snapshot,
    settings: &str,
    j: &mut Journal,
    progress: &mut dyn FnMut(&str),
) -> Result<()> {
    progress(&format!(
        "finishing the restore of {:?} that was cut off part way",
        s.name
    ));
    for disk in internal(vm, s) {
        qemu_img(vm.config.profile, "-a", &tag(&s.id), &disk)?;
    }
    cut("apply")?;
    j.step = j.step.max(Step::Swap);
    write_journal(vm, j)?;
    for rel in swaps(s) {
        let live = vm.dir.join(rel);
        let new = beside(&live, NEW);
        if new.exists() {
            move_file(&new, &live).with_context(|| format!("replace {}", live.display()))?;
        }
        cut(&format!("swapped {}", rel.display()))?;
    }
    for rel in &s.absent {
        let live = vm.dir.join(rel);
        if live.exists() {
            move_file(&live, &beside(&live, OLD))
                .with_context(|| format!("move {}", live.display()))?;
        }
    }
    j.step = j.step.max(Step::Settings);
    write_journal(vm, j)?;
    write_whole(&vm.dir.join(CONFIG_FILE), settings)?;
    cut("settings")?;
    j.step = Step::Finish;
    write_journal(vm, j)?;
    finish(vm, s, j)?;
    for disk in internal(vm, s) {
        if let Some(m) = reclaim(vm.config.profile, &disk) {
            progress(&m);
        }
    }
    Ok(())
}

/// The end of a restore: what it kept to undo itself goes (the VM's files moved aside, each
/// qcow2 disk's [`UNDO`]), the OpenCore image no settings name, and the journal last. A restore
/// of a snapshot older than reims-ctl's last migration has them run at the next start, and is
/// not finished until that is recorded ([`crate::migrate::defer`]).
fn finish(vm: &Vm, s: &Snapshot, j: &Journal) -> Result<()> {
    for rel in swaps(s)
        .into_iter()
        .chain(s.absent.iter().map(PathBuf::as_path))
        .chain([Path::new(CONFIG_FILE)])
    {
        let _ = steps::remove_file(beside(&vm.dir.join(rel), OLD));
    }
    for disk in internal(vm, s) {
        if tags(&disk)?.iter().any(|t| t == UNDO) {
            qemu_img(vm.config.profile, "-d", UNDO, &disk)?;
        }
    }
    if let Some(r) = &j.replaced {
        let _ = steps::remove_file(vm.dir.join(r));
    }
    if s.memory && unfit(vm, s).is_none() {
        crate::suspend::put_in(vm, &dir_of(vm, &s.id).join(MEMORY))?;
    }
    if s.migrations < migrations(vm)? {
        crate::migrate::defer(&vm.dir)?;
    }
    cut("finish")?;
    steps::remove_file(journal_file(vm))
        .with_context(|| format!("remove {}", journal_file(vm).display()))
}

// ------------------------------------------------------------------ an upgrade's files

/// The small files of an arm64 VM that an upgrade of its macOS writes: its auxiliary storage as
/// QEMU attaches it, and Ambrosia's bundle.
fn upgrades_files(vm: &Vm) -> [PathBuf; 2] {
    [vm.aux_trimmed(), vm.ambrosia_config()]
}

/// A name for a new snapshot of `vm`: `base`, or `base` with the first number from 2 no other has.
pub fn free_name(vm: &Vm, base: &str) -> Result<String> {
    let had: Vec<String> = list(vm)?.into_iter().map(|s| s.name).collect();
    let numbered = (2..).map(|n| format!("{base} ({n})"));
    let mut names = std::iter::once(base.to_string()).chain(numbered);
    Ok(names.find(|n| !had.contains(n)).expect("a number is free"))
}

/// Gives each snapshot of `vm`'s that has none Ambrosia's bundle, as an older reims-ctl's do: the
/// VM's now, which each of them starts with until an upgrade replaces it.
fn keep_bundles(vm: &Vm, progress: &mut dyn FnMut(&str)) -> Result<()> {
    let live = vm.ambrosia_config();
    let Some(rel) = own(vm, &live) else {
        return Ok(());
    };
    for s in list(vm)? {
        if s.files.contains(&rel) || s.absent.contains(&rel) {
            continue;
        }
        let d = dir_of(vm, &s.id);
        let mut with = s.clone();
        if live.exists() {
            let to = d.join("files").join(&rel);
            if let Some(p) = to.parent() {
                steps::create_dir_all(p).with_context(|| format!("create {}", p.display()))?;
            }
            // One a run of this that was cut off left.
            let _ = steps::remove_file(&to);
            copy::file(&live, &to, progress)?;
            with.files.push(rel.clone());
        } else {
            with.absent.push(rel.clone());
        }
        edit_record(vm, &s, with)?;
    }
    Ok(())
}

/// Puts the files of an upgrade of the stopped arm64 `vm`, which are in `built` under the names
/// reims-restore gives them, in place of the VM's: its disk, its auxiliary storage and its bundle.
/// Its settings stay. They go in as a restore of a snapshot named `name`, one of theirs alone: a
/// failure or a stop leaves the VM as it was, and one cut off part way is finished by that restore
/// run again. The VM's other snapshots are given its bundle of now first ([`keep_bundles`]).
pub fn put_upgrade(
    vm: &Vm,
    built: &Path,
    name: &str,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<()> {
    use reims_restore::pipeline::{AUX_TRIMMED, CONFIG, DISK};
    let _busy = RUNNING.one();
    let _held = crate::hold::with_disk(vm, "upgrading its macOS")?;
    refuse_waiting(vm)?;
    stopped(vm, "upgrade it")?;
    let level = migrations(vm)?;
    keep_bundles(vm, progress)?;
    let ours = |p: &Path| own(vm, p).with_context(|| format!("{} is not the VM's", p.display()));
    let disk = ours(&vm.config.disk)?;
    let [aux, bundle] = upgrades_files(vm);
    let files = [(AUX_TRIMMED, ours(&aux)?), (CONFIG, ours(&bundle)?)];
    let id = new_id();
    let root = vm.dir.join(DIR);
    let part = root.join(format!(".{id}.part"));
    let r = (|| {
        let to = part.join("disks").join(&disk);
        let moves = std::iter::once((DISK, to))
            .chain((files.iter()).map(|(from, rel)| (*from, part.join("files").join(rel))));
        for (from, to) in moves {
            if let Some(p) = to.parent() {
                steps::create_dir_all(p).with_context(|| format!("create {}", p.display()))?;
            }
            move_file(&built.join(from), &to).with_context(|| format!("move {from}"))?;
        }
        copy::file(&vm.dir.join(CONFIG_FILE), &part.join(CONFIG_FILE), progress)?;
        let s = Snapshot {
            id: id.clone(),
            name: name.to_string(),
            taken: crate::os::now_stamp("%Y-%m-%d %H:%M:%S"),
            taken_ms: 0,
            migrations: level,
            memory: false,
            by_go_back: false,
            upgrade: true,
            files: files.into_iter().map(|(_, rel)| rel).collect(),
            absent: Vec::new(),
            disks: vec![Disk {
                path: disk.clone(),
                how: How::Clone,
            }],
            left_out: Vec::new(),
        };
        write_record(&part.join(RECORD), &s)?;
        crate::os::rename_held(&part, &root.join(&id), crate::os::HELD_FOLDER)
            .with_context(|| format!("write {}", root.join(&id).display()))?;
        let d = dir_of(vm, &id);
        let file = d.join(CONFIG_FILE);
        let text = old_text(&file)?.with_context(|| format!("{} is gone", file.display()))?;
        let mut j = Journal {
            id: id.clone(),
            name: name.to_string(),
            step: Step::Prepare,
            replaced: None,
        };
        fresh(vm, &s, &d, &text, &mut j, progress, cancel)
    })();
    // While the journal is there, what is left of them is that restore's to finish with.
    if !journal_file(vm).exists() {
        let _ = steps::remove_dir_all(&part);
        let _ = steps::remove_dir_all(dir_of(vm, &id));
    }
    r
}

// ------------------------------------------------------------------ rename and delete

/// Renames `vm`'s snapshot `name` to `new`, which only its record holds. What it did, to say.
pub fn rename(vm: &Vm, name: &str, new: &str) -> Result<String> {
    let _held = crate::hold::of(vm, "renaming a snapshot of it")?;
    refuse_cut_off(vm)?;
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
    rename_record(vm, &s, &new)?;
    Ok(format!(
        "{}: renamed the snapshot {name:?} to {new:?}",
        vm.name()
    ))
}

/// Takes the snapshot `id` of `vm` off its list, for good, before the first of it goes: the
/// directory that holds what is left of it. [`tidy`] finishes what is cut off from here.
fn off_the_list(vm: &Vm, id: &str) -> Result<PathBuf> {
    let root = vm.dir.join(DIR);
    let going = root.join(format!(".{id}{DELETING}"));
    crate::os::rename_held(&root.join(id), &going, crate::os::HELD_FOLDER)
        .with_context(|| format!("move {}", root.join(id).display()))?;
    Ok(going)
}

/// Finishes the deletes of `vm`'s snapshots that were cut off, before it starts. One that is
/// suspended waits: its disks have to stay as they are.
pub fn finish_deletes(vm: &Vm, progress: &mut dyn FnMut(&str)) {
    let there = std::fs::read_dir(vm.dir.join(DIR));
    let left = |e: std::fs::DirEntry| e.file_name().to_string_lossy().ends_with(DELETING);
    if there.is_ok_and(|mut d| d.any(|e| e.is_ok_and(left))) && !crate::suspend::saved(vm) {
        tidy(vm, &parts(vm), progress);
    }
}

/// Deletes the stopped `vm`'s snapshot `name`, freeing the space it held: its qcow2 disks'
/// internal snapshots and its directory. What it did, to say.
pub fn delete(vm: &Vm, name: &str, progress: &mut dyn FnMut(&str)) -> Result<String> {
    let _held = crate::hold::with_disk(vm, "deleting a snapshot of it")?;
    refuse_waiting(vm)?;
    stopped(vm, "delete the snapshot")?;
    let s = find(vm, name)?;
    let held = held(vm, &s);
    // Which disks hold it, read before anything goes: a disk that can't be read keeps the
    // snapshot whole, to be deleted once it can.
    let mut inside = Vec::new();
    for f in internal(vm, &s) {
        if tags(&f)?.contains(&tag(&s.id)) {
            inside.push(f);
        }
    }
    let going = off_the_list(vm, &s.id)?;
    for f in &inside {
        qemu_img(vm.config.profile, "-d", &tag(&s.id), f)?;
    }
    steps::remove_dir_all(&going).with_context(|| format!("remove {}", going.display()))?;
    tidy(vm, &parts(vm), progress);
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

/// Lets go of the snapshot `s` of the running `vm`, whose QEMU takes it out of the disks. The
/// guest's writes wait for that. An error leaves the snapshot whole, or off the list, and what is
/// left of it goes with the next take or delete, or before the next start ([`tidy`]).
///
/// QEMU writes the disk's list without the snapshot first, and then who uses each cluster: a cut
/// between the two loses space and nothing else.
pub fn let_go(vm: &Vm, s: &Snapshot) -> Result<()> {
    let _held = crate::hold::with_disk(vm, "deleting a snapshot of it")?;
    let mut q = crate::qmp::Qmp::connect(&vm.qmp_socket(), crate::suspend::QMP_WAIT)?;
    let drives = q.execute("query-block", None)?;
    let tag = tag(&s.id);
    let mut on = Vec::new();
    for f in internal(vm, s) {
        let of = |d: &&serde_json::Value| {
            let image = d["inserted"]["image"]["filename"].as_str();
            image.is_some_and(|i| paths::real(Path::new(i)) == paths::real(&f))
        };
        let drive = drives.as_array().into_iter().flatten().find(of);
        let drive = drive.with_context(|| format!("its QEMU has no {}", paths::tilde(&f)))?;
        let kept = &drive["inserted"]["image"]["snapshots"];
        if (kept.as_array().into_iter().flatten()).any(|k| k["name"] == *tag) {
            on.push(drive["device"].as_str().unwrap_or_default().to_string());
        }
    }
    let going = off_the_list(vm, &s.id)?;
    for device in on {
        q.execute(
            "blockdev-snapshot-delete-internal-sync",
            Some(serde_json::json!({ "device": device, "name": tag })),
        )?;
    }
    steps::remove_dir_all(&going).with_context(|| format!("remove {}", going.display()))
}

#[cfg(test)]
pub(crate) mod tests;
