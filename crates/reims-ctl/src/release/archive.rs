//! The update of a release archive someone unpacked, in place: its directory keeps its path, so
//! a PATH entry or a link that names it holds on.
//!
//! The archive's root holds `bin/`, `qemu/` and, as files, its VERSION, licences and the guest's
//! side ([`Tree`]). An update puts the new release's QEMU beside the installed one, as
//! `qemu-<version>/`, and a reims-ctl runs the one of its own version
//! ([`crate::install::packed_qemu`]), else `qemu/`, an archive's own. So the installed QEMU, which
//! running VMs run on and start programs of, is never written, and the rename that replaces
//! `bin/reims-ctl`, the last step, is what changes the version: stopped before it, the install is
//! the old one, whole, and after it the new one.
//!
//! In order ([`update`]): the newest release of the install's channel; the space it needs; its
//! archive, into `.update/` in the root, where a download that stopped goes on; its SHA-256,
//! against the release's SHA256SUMS; the archive unpacked there by the system's `tar`; its
//! programs, each run once, as an older system can lack a library they need; then the new files
//! into place ([`place`]). A QEMU that nothing runs is removed after that ([`remove_unused`]); one
//! that a VM runs goes with a later update. A suspended VM has a copy of its QEMU of its own
//! (suspend.rs).
//!
//! On Windows the files of running programs can't be replaced, but can be renamed: reims-ctl's
//! are renamed `NAME.old-N`, which a later start removes ([`crate::update::remove_set_aside`]). A
//! power cut between that rename and the next leaves no `reims-ctl.exe`, and the file so named
//! is the old one.
//!
//! On a Mac, a file is quarantined by the program that downloads it, as a browser does and
//! reims-ctl does not, so the new programs run with no `xattr`. They are new files renamed into
//! place, never written over the old ones, whose pages the kernel holds to their signature.

use super::{Age, Kind, Site};
use crate::install::{qemu_version, says_version};
use crate::paths::tilde;
use crate::update::Outcome;
use anyhow::{Context, Result, bail};
use reims_restore::sys::synced;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

/// In the root, the file that names the channel the install follows ([`Kind::channel`]); one
/// without it follows the weekly releases.
const CHANNEL: &str = "update-channel";

/// In the root, what an update under way holds.
const WORK: &str = ".update";

/// In the root, the file an update holds a lock on.
const LOCK: &str = ".update.lock";

/// Room left on the disk beyond what an update takes.
const SPARE: u64 = 64 << 20;

/// An unpacked release archive.
#[derive(Clone, Debug, PartialEq)]
pub struct Tree {
    pub root: PathBuf,
    /// The version of the reims-ctl in it.
    pub version: String,
    /// The archive's platform, `linux-x86_64`.
    pub platform: String,
    /// When its commit was made, in UTC, `2026-12-05T22:07:57Z`, where its VERSION says.
    pub committed: Option<String>,
}

impl Tree {
    /// The archive that the reims-ctl at `exe`, of version `version`, was unpacked from: its root
    /// has the VERSION file `.github/release.sh` writes and a QEMU. None for one installed
    /// otherwise, whose `bin` is cargo's.
    pub fn of(exe: &Path, version: &str) -> Option<Tree> {
        let root = exe.parent()?.parent()?;
        let written = Written::read(root)?;
        if !root.join("qemu").is_dir() && !root.join(qemu_name(version)).is_dir() {
            return None;
        }
        // An update stopped just before its last step left the new release's VERSION.
        let own = written.version == version;
        Some(Tree {
            root: root.to_path_buf(),
            version: version.to_owned(),
            platform: written.platform,
            committed: written.committed.filter(|_| own),
        })
    }

    /// The releases it follows.
    pub fn follows(&self) -> Result<Kind> {
        let file = self.root.join(CHANNEL);
        match std::fs::read_to_string(&file) {
            Ok(text) => Kind::named(text.trim()).with_context(|| {
                format!(
                    "{} names no channel: choose one with reims-ctl update --channel stable or \
                     --channel nightly",
                    tilde(&file)
                )
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Kind::Weekly),
            Err(e) => Err(e).with_context(|| format!("read {}", tilde(&file))),
        }
    }

    /// The directory of the QEMU its reims-ctl runs.
    fn qemu(&self) -> PathBuf {
        let own = self.root.join(qemu_name(&self.version));
        if own.is_dir() {
            own
        } else {
            self.root.join("qemu")
        }
    }
}

/// The directory of version `version`'s QEMU in a root that an update put it in.
pub fn qemu_name(version: &str) -> String {
    format!("qemu-{version}")
}

/// What an archive's VERSION file says of it.
struct Written {
    version: String,
    platform: String,
    committed: Option<String>,
}

impl Written {
    fn read(root: &Path) -> Option<Written> {
        let text = std::fs::read_to_string(root.join("VERSION")).ok()?;
        let value = |key: &str| {
            let line = text.lines().find_map(|l| l.strip_prefix(key));
            line.and_then(|l| l.strip_prefix(' ')).map(str::to_owned)
        };
        Some(Written {
            version: value("reims-vgpu")?,
            platform: value("platform")?,
            committed: value("committed"),
        })
    }
}

/// What an update asks of the host, which its tests answer themselves.
pub struct Host<'a> {
    /// The space free to this user where a directory is.
    pub free: &'a dyn Fn(&Path) -> Result<u64>,
    /// Runs the programs of the tree at the path, a release of the version, and says why one
    /// does not run here ([`runs`]).
    pub runs: &'a dyn Fn(&Path, &str) -> Result<()>,
}

/// Updates `tree` to the newest release of `kind`, which it follows from then on, or of the kind
/// it follows.
pub fn update(tree: &Tree, site: &Site, kind: Option<Kind>, host: &Host) -> Result<Outcome> {
    let follows = tree.follows();
    let kind = match kind {
        Some(k) => k,
        None => follows
            .as_ref()
            .copied()
            .map_err(|e| anyhow::anyhow!("{e:#}"))?,
    };
    let _lock = lock(&tree.root)?;
    let version = site.newest(kind)?;
    if follows.ok() != Some(kind) {
        let file = tree.root.join(CHANNEL);
        crate::record::replace(&file, format!("{}\n", kind.channel()).as_bytes())
            .with_context(|| format!("write {}", tilde(&file)))?;
        println!("This install now follows the {} releases.", kind.noun());
    }
    let work = tree.root.join(WORK);
    let stays = |note: String| -> Result<Outcome> {
        println!("{note}");
        remove(&work)?;
        remove_unused(tree)?;
        Ok(Outcome::Current)
    };
    let noun = kind.noun();
    match super::age(&version, &tree.version) {
        Age::Same => {
            return stays(format!(
                "reims-ctl and its QEMU are up to date: {version} is the newest {noun} release."
            ));
        }
        Age::Older => return stays(older_note(kind, &version, &tree.version)),
        Age::SameDay | Age::Newer => {}
    }

    let archive = download(tree, site, kind, &version, &work, host)?;
    let new = unpack(tree, &archive, &version, &work, host)?;
    if let (Some(theirs), Some(ours)) = (
        Written::read(&new).and_then(|w| w.committed),
        &tree.committed,
    ) && theirs <= *ours
    {
        return stays(older_note(kind, &version, &tree.version));
    }
    if let Err(why) = (host.runs)(&new, &version) {
        remove(&work)?;
        bail!(
            "{version} doesn't run on this computer, so {} stays and nothing was changed: {why:#}. \
             Update this computer's own packages, then run the update again",
            tree.version
        );
    }

    place(&new, &tree.root, &version)?;
    println!(
        "Updated reims-ctl and its QEMU from {} to {version}, the newest {noun} release.",
        tree.version
    );
    let updated = Tree {
        version,
        ..tree.clone()
    };
    if remove_unused(&updated)? > 0 {
        println!(
            "The VMs that are running keep the QEMU they started with until they are turned off; \
             the next update after that removes it."
        );
    }
    remove(&work)?;
    Ok(Outcome::Updated)
}

/// [`super::older_note`], with the way back from a nightly to the weekly release: beside it, as an
/// update changes no install to an older build. Both reims-ctls have the same VMs, whose files are
/// in neither directory.
pub(super) fn older_note(kind: Kind, offered: &str, installed: &str) -> String {
    let mut note = super::older_note(kind, offered, installed);
    if kind == Kind::Weekly {
        note += &format!(
            " To go back to {offered} now, shut macOS down in every VM, suspended ones too, \
             unpack the archive from {}/tag/{offered} into another folder, and run the reims-ctl \
             in its bin folder: it has the same VMs.",
            super::RELEASES
        );
    }
    note
}

/// The lock an update of the install at `root` holds, until the file closes.
fn lock(root: &Path) -> Result<std::fs::File> {
    let file = (std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true))
    .open(root.join(LOCK))
    .with_context(|| {
        format!(
            "can't write in {}, where this reims-ctl is: run the update as the user who \
                 unpacked it there",
            tilde(root)
        )
    })?;
    if !reims_restore::download::try_lock_let_go(&file)? {
        bail!("another update of {} is running", tilde(root));
    }
    Ok(file)
}

/// Downloads the archive of the release of `version` for the tree's platform into `work`, or
/// takes the one there, and checks it against the release's SHA256SUMS.
fn download(
    tree: &Tree,
    site: &Site,
    kind: Kind,
    version: &str,
    work: &Path,
    host: &Host,
) -> Result<PathBuf> {
    let end = if tree.platform.starts_with("windows") {
        "zip"
    } else {
        "tar.gz"
    };
    let name = format!("reims-vgpu-{version}-{}.{end}", tree.platform);
    let tag = match kind {
        Kind::Weekly => version.to_owned(),
        Kind::Nightly => format!("nightly-{version}"),
    };
    let sum = site.sum(&tag, &name)?;
    let to = work.join(&name);
    // What an earlier update left here, but this archive's own part.
    if let Ok(entries) = std::fs::read_dir(work) {
        for e in entries.flatten().filter(|e| e.path() != to) {
            remove(&e.path())?;
        }
    }
    std::fs::create_dir_all(work).with_context(|| format!("make {}", tilde(work)))?;
    let len = site.len(&tag, &name)?;
    let have = std::fs::metadata(&to).map_or(0, |m| m.len());
    // The new release unpacked takes about what the installed one does.
    let unpacked = size(&tree.root.join("bin")) + size(&tree.qemu());
    let need = len.saturating_sub(have) + unpacked + unpacked / 8 + SPARE;
    room(host, &tree.root, need)?;
    println!(
        "Downloading {version}, the newest {} release ({}). The update needs about {} free in {} \
         while it runs.",
        kind.noun(),
        crate::downloads::size(len),
        crate::downloads::size(need),
        tilde(&tree.root)
    );
    let mut shown = Progress::new(len);
    let fetched = site.fetch(&tag, &name, len, &to, &mut |have| shown.show(have));
    shown.end();
    fetched?;
    let got = super::sha256_of(&to).with_context(|| format!("read {}", tilde(&to)))?;
    if got != sum {
        remove(&to)?;
        bail!(
            "the download is not the release's file: its SHA-256 is {got}, and SHA256SUMS says \
             {sum}. It was deleted, and nothing was changed. Run the update again"
        );
    }
    Ok(to)
}

/// Unpacks `archive`, of the release of `version`, into `work`; the directory it holds.
fn unpack(tree: &Tree, archive: &Path, version: &str, work: &Path, host: &Host) -> Result<PathBuf> {
    let need = super::unpacked_len(archive).with_context(|| format!("read {}", tilde(archive)))?;
    let into = work.join("new");
    remove(&into)?;
    room(host, &tree.root, need + need / 32 + SPARE)?;
    std::fs::create_dir_all(&into)?;
    println!("Unpacking it");
    // The system's own, which on Windows reads a .zip and is not on MSYS2's PATH. It is given names
    // in `work` alone: Windows' opens no path that has a letter the PC's code page lacks, as a
    // person's own folder can.
    let name = archive.strip_prefix(work).context("the archive's folder")?;
    let tar = match std::env::var_os("SystemRoot") {
        Some(root) if cfg!(windows) => PathBuf::from(root).join(r"System32\tar.exe"),
        _ => "tar".into(),
    };
    #[expect(clippy::disallowed_methods, reason = "it unpacks the release")]
    let out = Command::new(tar)
        .env_remove("TAR_OPTIONS")
        .args(["--no-same-owner", "-x", "-f"])
        .arg(name)
        .args(["-C", "new"])
        .current_dir(work)
        .stdin(std::process::Stdio::null())
        .output()
        .context("run tar, which unpacks the release")?;
    if !out.status.success() {
        bail!(
            "tar could not unpack the release, and nothing was changed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let new = into.join(format!("reims-vgpu-{version}-{}", tree.platform));
    let is =
        Written::read(&new).is_some_and(|w| w.version == version && w.platform == tree.platform);
    if !is || !new.join("bin").is_dir() || !new.join("qemu").is_dir() {
        bail!("the release's archive doesn't hold {version}, and nothing was changed");
    }
    Ok(new)
}

/// An error where the disk `root` is on has less than `need` free.
fn room(host: &Host, root: &Path, need: u64) -> Result<()> {
    let free = (host.free)(root)?;
    if free < need {
        bail!(
            "the update needs {} free in {}, which has {}: free some space, then run it again. \
             Nothing was changed",
            crate::downloads::size(need),
            tilde(root),
            crate::downloads::size(free)
        );
    }
    Ok(())
}

/// Runs reims-ctl and each QEMU of the release of `version` unpacked at `new`, each to print its
/// version, and gives what the one that fails says, and the packages to install where this system
/// lacks a library that a QEMU loads.
pub fn runs(new: &Path, version: &str) -> Result<()> {
    let exe = std::env::consts::EXE_SUFFIX;
    let said = says_version(&new.join("bin").join(format!("reims-ctl{exe}")))?;
    if !said.starts_with(&format!("reims-ctl {version} ")) {
        bail!("reims-ctl{exe} says it is {}", said.trim());
    }
    qemus(&new.join("qemu"))?.try_for_each(|q| qemu_version(&q).map(drop))
}

/// Runs each QEMU of the build in `qemu`, to print its version, and gives what the one that fails
/// says, as where an update of the system took a library it loads.
pub fn qemus_run(qemu: &Path) -> Result<()> {
    qemus(qemu)?.try_for_each(|q| says_version(&q).map(drop))
}

/// The QEMU of each guest architecture that the build in `qemu` holds.
fn qemus(qemu: &Path) -> Result<impl Iterator<Item = PathBuf>> {
    let is_one =
        |e: &std::fs::DirEntry| e.file_name().to_string_lossy().starts_with("qemu-system-");
    let all = std::fs::read_dir(qemu.join("bin"))?.flatten();
    Ok(all.filter(is_one).map(|e| e.path()))
}

/// Puts the release of `version`, unpacked at `new`, into `root`: its QEMU beside the installed
/// one, then its other files, then its programs, reims-ctl last.
fn place(new: &Path, root: &Path, version: &str) -> Result<()> {
    flush(new)?;
    let qemu = root.join(qemu_name(version));
    // One that an update stopped before its last step left there, which no reims-ctl ran.
    remove(&qemu)?;
    move_to(&new.join("qemu"), &qemu)?;
    for e in std::fs::read_dir(new)?.flatten() {
        let name = e.file_name();
        if name == "bin" || name == "qemu" {
            continue;
        }
        let to = root.join(&name);
        if to.is_dir() {
            move_to(&to, &new.with_file_name(format!("old-{}", name.display())))?;
        }
        move_to(&e.path(), &to)?;
    }
    let main = format!("reims-ctl{}", std::env::consts::EXE_SUFFIX);
    let mut programs: Vec<_> = (std::fs::read_dir(new.join("bin"))?.flatten())
        .map(|e| e.file_name())
        .collect();
    programs.sort_by_key(|n| *n == *main);
    for p in programs {
        put_program(&new.join("bin").join(&p), &root.join("bin").join(&p))?;
    }
    Ok(())
}

/// Renames the new program at `from` to `to`, over the installed one: on Windows, which may be
/// running it, once that one is renamed aside, and back where the new one can't take its place.
fn put_program(from: &Path, to: &Path) -> Result<()> {
    if !cfg!(windows) || !to.exists() {
        return move_to(from, to);
    }
    let aside = (0..)
        .map(|n| {
            let mut name = to.file_name().unwrap_or_default().to_owned();
            name.push(format!(".old-{n}"));
            to.with_file_name(name)
        })
        .find(|p| !p.exists())
        .unwrap_or_default();
    move_to(to, &aside)?;
    move_to(from, to).inspect_err(|_| {
        let _ = crate::os::rename_held(&aside, to, crate::os::HELD_FOLDER);
    })
}

fn move_to(from: &Path, to: &Path) -> Result<()> {
    crate::os::rename_held(from, to, crate::os::HELD_FOLDER)
        .with_context(|| format!("move {} to {}", tilde(from), tilde(to)))
}

/// Writes every file below `dir` to the disk, so that no rename of one is there before its bytes
/// after a power cut.
fn flush(dir: &Path) -> Result<()> {
    for e in std::fs::read_dir(dir)?.flatten() {
        let kind = e.file_type()?;
        if kind.is_dir() {
            flush(&e.path())?;
        } else if kind.is_file() {
            // Windows flushes only a file open for writing.
            let mut open = std::fs::OpenOptions::new();
            open.read(true).write(cfg!(windows));
            (open.open(e.path()).and_then(|f| synced(&f)))
                .with_context(|| format!("write {}", tilde(&e.path())))?;
        }
    }
    Ok(())
}

/// How long the removal of a QEMU that nothing runs waits on Windows for what holds its folder
/// ([`crate::os::rename_held`]), once it has waited [`HELD_SILENT`] and said so. Past it the next
/// update removes the folder. In 97 updates just after a VM ended, eight at a time, three folders
/// were held for 3.5, 6.4 and 9.2 s and the rest for less than 0.2 s (measured on Windows 11). A
/// QEMU that a VM runs is told by its programs ([`in_use`]) and not waited for.
const HELD_UNUSED: Duration = Duration::from_secs(28);

/// How long it waits before it says so.
const HELD_SILENT: Duration = Duration::from_secs(2);

/// Removes the QEMUs in the tree's root that its reims-ctl does not run and no process does; how
/// many stay because one does.
pub(super) fn remove_unused(tree: &Tree) -> Result<usize> {
    let ours = tree.qemu();
    let mut used = 0;
    for e in std::fs::read_dir(&tree.root)?.flatten() {
        let name = e.file_name();
        let name = name.to_string_lossy();
        let version = name.strip_prefix("qemu-");
        let is_qemu = name == "qemu" || version.is_some_and(crate::build_version::is_version);
        if !is_qemu || e.path() == ours || !e.path().is_dir() {
            continue;
        }
        if in_use(&e.path()) {
            used += 1;
            continue;
        }
        // Whole or not there: one half removed would be taken for a QEMU.
        let work = tree.root.join(WORK);
        std::fs::create_dir_all(&work)?;
        let gone = work.join(format!("gone-{name}"));
        remove(&gone)?;
        // Nothing runs it, so what holds it only reads it, as a virus scanner does on Windows.
        let moved = crate::os::rename_held(&e.path(), &gone, HELD_SILENT).or_else(|held| {
            // ERROR_ACCESS_DENIED and ERROR_SHARING_VIOLATION, as rename_held has them.
            if !cfg!(windows) || !matches!(held.raw_os_error(), Some(5 | 32)) {
                return Err(held);
            }
            println!("Waiting for another program to let go of the old QEMU, to remove it.");
            crate::os::rename_held(&e.path(), &gone, HELD_UNUSED)
        });
        if let Err(why) = moved {
            println!("The old QEMU stays until the next update: {why}");
            continue;
        }
        remove(&gone)?;
    }
    Ok(used)
}

/// Whether a process runs a program of the QEMU in `dir`.
pub fn in_use(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir.join("bin")) else {
        return false;
    };
    let programs = entries.flatten().map(|e| e.path());
    crate::os::any_running(&programs.collect::<Vec<_>>())
}

/// Removes the file or directory at `path`, where there is one.
fn remove(path: &Path) -> Result<()> {
    let removed = match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Ok(m) if m.is_dir() => std::fs::remove_dir_all(path),
        _ => std::fs::remove_file(path),
    };
    removed.with_context(|| format!("remove {}", tilde(path)))
}

/// The bytes of the files below `dir`.
fn size(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let of = |e: std::fs::DirEntry| match e.file_type() {
        Ok(t) if t.is_dir() => size(&e.path()),
        Ok(t) if t.is_file() => e.metadata().map_or(0, |m| m.len()),
        _ => 0,
    };
    entries.flatten().map(of).sum()
}

/// A download's progress, on one line of a terminal: nothing elsewhere.
struct Progress {
    len: u64,
    shown: u64,
    terminal: bool,
}

impl Progress {
    fn new(len: u64) -> Progress {
        Progress {
            len,
            shown: 0,
            terminal: std::io::IsTerminal::is_terminal(&std::io::stdout()),
        }
    }

    fn show(&mut self, have: u64) {
        let step = have / (4 << 20);
        if self.terminal && (step != self.shown || have == self.len) {
            self.shown = step;
            print!(
                "\r{} of {}   ",
                crate::downloads::size(have),
                crate::downloads::size(self.len)
            );
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
    }

    fn end(&self) {
        if self.terminal && self.shown > 0 {
            println!();
        }
    }
}
