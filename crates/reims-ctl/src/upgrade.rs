//! `reims-ctl upgrade`: another macOS from its IPSW in an arm64 VM, which macOS can't put there
//! itself (docs/known-issues.md), around the VM's own files, apps, users and settings.
//! reims-restore writes the upgraded VM's files beside the VM's ([`reims_restore::upgrade`]), whose
//! disk it only reads. Then the VM is kept as it was in a snapshot, "before macOS 27.3.1", and the
//! new files take the place of its own ([`crate::snapshot::put_upgrade`]): an upgrade that fails or
//! is stopped before that leaves the VM as it was, and one cut off within it is finished as a
//! snapshot's restore is. The snapshot is the user's, to go back to or to delete.
//!
//! What can't be upgraded is refused before an IPSW is downloaded: reims-restore's
//! [`check`](reims_restore::upgrade::check) reads the VM's disk for it.

use crate::macos::Macos;
use crate::restore;
use crate::snapshot;
use crate::vm::{ImageFormat, Vm};
use crate::{create, ipsw, paths};
use anyhow::{Context, Result, anyhow, bail};
use reims_restore::sys::steps;
use std::cmp::Ordering;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

/// Where the upgraded VM's files are written, in the VM's directory. One an upgrade that was killed
/// left goes at the VM's next upgrade or start ([`tidy`]).
const BUILDING: &str = ".upgrading";

/// The last upgrade's log, in the VM's directory.
pub const LOG: &str = "upgrade.log";

/// Upgrades a VM's files: reims-restore's pipeline, or a test's.
pub trait Upgrader {
    /// Where its IPSWs come from.
    fn ipsws(&self) -> &dyn ipsw::Source;
    /// The macOS of the VM in `dir`, where its files tell that it can be upgraded: the error says why
    /// not.
    fn check(&self, dir: &Path) -> Result<Macos>;
    /// The macOS in the IPSW at `path`.
    fn release(&self, path: &Path) -> Result<Macos>;
    /// Writes the files of the VM in `from`, upgraded to the macOS in `ipsw`, into `to`.
    fn upgrade(
        &self,
        ipsw: &Path,
        from: &Path,
        to: &Path,
        progress: &mut dyn FnMut(&str),
        cancel: &AtomicBool,
    ) -> Result<()>;
}

fn macos((version, build): (String, String)) -> Macos {
    let build = Some(build);
    Macos { version, build }
}

impl Upgrader for restore::Pipeline {
    fn ipsws(&self) -> &dyn ipsw::Source {
        &ipsw::Apple
    }

    fn check(&self, dir: &Path) -> Result<Macos> {
        reims_restore::upgrade::check(dir).map(macos)
    }

    fn release(&self, path: &Path) -> Result<Macos> {
        reims_restore::upgrade::release_of(path).map(macos)
    }

    fn upgrade(
        &self,
        ipsw: &Path,
        from: &Path,
        to: &Path,
        progress: &mut dyn FnMut(&str),
        cancel: &AtomicBool,
    ) -> Result<()> {
        let job = reims_restore::upgrade::Upgrade {
            ipsw: ipsw.to_path_buf(),
            from: from.to_path_buf(),
            dir: to.to_path_buf(),
        };
        let mut shown = restore::Shown::default();
        let mut log = restore::Log::create(&from.join(LOG))?;
        reims_restore::upgrade::run(
            &job,
            &mut |e| restore::on_event(e, &mut shown, &mut log, progress),
            cancel,
        )
        .map(drop)
    }
}

/// Refuses a VM an upgrade does not reach, or not as it is now; the macOS it has.
fn upgradable(vm: &Vm, with: &dyn Upgrader) -> Result<Macos> {
    let name = vm.name();
    if vm.config.vmapple.is_none() {
        bail!(
            "{name} is an x86-64 VM, whose macOS updates itself: in macOS, open System Settings, \
             General, Software Update"
        );
    }
    snapshot::refuse_waiting(vm)?;
    snapshot::stopped(vm, "upgrade it")?;
    if crate::first_boot::left(vm) {
        bail!(
            "{name} has not finished its first boot: start it once, shut it down when macOS is up, \
             and upgrade it then"
        );
    }
    let disk = snapshot::own(vm, &vm.config.disk);
    let theirs = Some(PathBuf::from(create::VMAPPLE_DISK));
    if disk != theirs || vm.config.disk_format != ImageFormat::Raw {
        bail!(
            "{name}'s disk is not the one reims-ctl made for it, {} in its directory, and only that \
             one can be upgraded",
            create::VMAPPLE_DISK
        );
    }
    with.check(&vm.dir)
}

/// Refuses `to` where it is not newer than `now`, the macOS `name` has.
fn refuse_older(name: &str, now: &Macos, to: &Macos) -> Result<()> {
    let build = |m: &Macos| m.build.clone().unwrap_or_default();
    let (a, b) = (build(to), build(now));
    match reims_restore::catalog::newer(&to.version, &a, &now.version, &b) {
        Ordering::Greater => Ok(()),
        Ordering::Equal => bail!("{name} already has macOS {}", now.describe()),
        Ordering::Less => bail!(
            "{name} has macOS {}, newer than {}: macOS does not go back to an older version with \
             the files of a newer one",
            now.describe(),
            to.describe()
        ),
    }
}

/// Whether we have upgraded a VM from `now` to `to`: the user is told where we have not.
fn tried(now: &Macos, to: &Macos) -> bool {
    ["15.6.1", "26.6.2", "27.2.1"].contains(&&*now.version) && to.version == "27.3.1"
}

/// Refuses an upgrade of `vm` where `free`, the space free in its directory, is short of `need`,
/// `copy` bytes of it for the snapshot of the VM as it was, on a file system that makes no copy
/// without writing it.
fn check_copy(vm: &Vm, free: u64, need: u64, copy: u64) -> Result<()> {
    use crate::reims_util::size;
    if free < need {
        bail!(
            "upgrading {} needs about {} free in {}, {} of it to keep the VM as it is in a \
             snapshot, and there are {}: free some space",
            vm.name(),
            size(need),
            paths::tilde(&vm.dir),
            size(copy),
            size(free)
        );
    }
    Ok(())
}

/// Removes what an upgrade of `vm` that was killed left in its directory, where none runs.
pub fn tidy(vm: &Vm) {
    let _ = steps::remove_dir_all(vm.dir.join(BUILDING));
}

/// Upgrades the macOS of the stopped arm64 `vm` to the one of the IPSW `want` names (ipsw.rs), once
/// `agreed` says yes to the question it is asked. What it did, to say; none where the answer was
/// no.
pub fn run(
    vm: &Vm,
    want: &str,
    agreed: &mut dyn FnMut(&str) -> bool,
    progress: &mut dyn FnMut(&str),
    with: &dyn Upgrader,
    cancel: &AtomicBool,
) -> Result<Option<String>> {
    let name = vm.name();
    let _busy = restore::RUNNING.one();
    let _held = crate::hold::with_disk(vm, "upgrading its macOS")?;
    let now = upgradable(vm, with)?;
    tidy(vm);
    let stopped = |e: anyhow::Error, said: String| {
        if cancel.load(std::sync::atomic::Ordering::SeqCst) {
            anyhow!("{said}")
        } else {
            e
        }
    };
    let _awake = crate::awake::hold();
    let found = (with.ipsws().find(want, progress)).map_err(crate::downloads::with_clock)?;
    let to = match &found {
        ipsw::Found::Here(p) => with.release(p)?,
        ipsw::Found::Download { entry, .. } => Macos {
            version: entry.version.clone(),
            build: Some(entry.build.clone()),
        },
    };
    refuse_older(name, &now, &to)?;
    let what = format!("macOS {}", to.describe());
    if let ipsw::Found::Download { total, have, .. } = &found {
        let size = format!("the IPSW of {what} is {}", crate::reims_util::size(*total));
        create::check_fits(&ipsw::dir(), *total, &size, create::DOWNLOAD_ELSEWHERE)?;
        restore::check_download_space(&what, *total, *have, &ipsw::dir(), &vm.dir, "")?;
    }
    let before = snapshot::free_name(vm, &format!("before macOS {}", to.version))?;
    let copy = match snapshot::take_copy(vm)? {
        Some(c) => {
            let (total, rest) = match &found {
                ipsw::Found::Here(p) => (steps::metadata(p).map_or(0, |m| m.len()), 0),
                ipsw::Found::Download { total, have, .. } => (*total, total.saturating_sub(*have)),
            };
            let need = rest + restore::space_needed(total) + c.bytes;
            let free = reims_restore::pipeline::free_space(&vm.dir)?;
            check_copy(vm, free, need, c.bytes)?;
            format!(" It's slow: {}.", c.line)
        }
        None => String::new(),
    };
    let untried = match tried(&now, &to) {
        true => "",
        false => {
            " We have not tried this upgrade, only those from 15.6.1, 26.6.2 and 27.2.1 to 27.3.1: \
             look at your files and apps in the new macOS before you delete the snapshot."
        }
    };
    if !agreed(&format!(
        "Upgrade {name} from macOS {} to {}? Its files, apps, users and settings stay, and it is \
         kept as it is now in the snapshot {before:?}, to go back to.{untried}{copy}",
        now.describe(),
        to.describe()
    )) {
        return Ok(None);
    }
    let ipsw = match found {
        ipsw::Found::Here(p) => p,
        ipsw::Found::Download { entry, .. } => (with.ipsws().download(&entry, progress, cancel))
            .map_err(|e| {
                stopped(
                    crate::downloads::with_clock(e),
                    format!(
                        "the download was stopped, and {name} is as it was: the next upgrade to \
                         {what} continues the download"
                    ),
                )
            })?,
    };
    let built = vm.dir.join(BUILDING);
    steps::create_dir(&built).with_context(|| format!("make {}", built.display()))?;
    let done = put_in(vm, &ipsw, &built, &before, &to, progress, with, cancel).map_err(|e| {
        let said = format!("the upgrade was stopped, and {name} is as it was");
        // One cut off as its files went in says itself how it is finished.
        match snapshot::cut_off(vm) {
            Some(_) => e,
            None => stopped(e, said),
        }
    });
    tidy(vm);
    done?;
    Ok(Some(format!(
        "{name}: upgraded from macOS {} to {}\nIts next start takes about a minute longer: macOS \
         brings its own files on the disk to the new version then.\n{name} as it was is the \
         snapshot {before:?}. To go back to it, losing what changes from now on: reims-ctl \
         snapshot restore {name} {before:?}\nIt takes more space as {name} \
         changes. Once you no longer want it: reims-ctl snapshot delete {name} {before:?}",
        now.describe(),
        to.describe()
    )))
}

/// Writes `vm`'s files upgraded to `to`, the macOS of `ipsw`, into `built`, keeps `vm` as it is in
/// the snapshot `before`, and puts the files in its place. Where that fails, the snapshot goes
/// again.
#[allow(clippy::too_many_arguments)]
fn put_in(
    vm: &Vm,
    ipsw: &Path,
    built: &Path,
    before: &str,
    to: &Macos,
    progress: &mut dyn FnMut(&str),
    with: &dyn Upgrader,
    cancel: &AtomicBool,
) -> Result<()> {
    let log = paths::tilde(&vm.dir.join(LOG));
    (with.upgrade(ipsw, &vm.dir, built, progress, cancel)).with_context(|| {
        format!(
            "the upgrade failed, and {} is as it was; its log is {log}",
            vm.name()
        )
    })?;
    progress(&format!("keeping {} as it is in {before:?}", vm.name()));
    snapshot::take(vm, Some(before), progress, cancel)?;
    let name = format!("the upgrade to macOS {}", to.version);
    let put = snapshot::put_upgrade(vm, built, &name, progress, cancel);
    if put.is_err() && snapshot::cut_off(vm).is_none() {
        let _ = snapshot::delete(vm, before, progress);
    }
    put
}

#[cfg(test)]
mod tests;
