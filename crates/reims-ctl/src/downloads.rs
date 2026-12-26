//! What reims-ctl keeps downloaded for new VMs: macOS installers, which reims-util downloads
//! (reims_util.rs), and IPSWs (ipsw.rs), in the data directory's `installers`, and the IPSWs the
//! previous reims-ctl kept in its `ipsw`. Each is kept for the next VM of its macOS, and a
//! download that stopped leaves its part for the next to continue. `reims-ctl downloads` and the
//! interface's Downloads view list them with the space each takes, and delete one: a later VM
//! of its macOS downloads it again.
//!
//! A file a VM boots from (an offline installer, which a VM uses where it is) isn't deleted, nor
//! an installer a VM is being made with, nor one being downloaded.

use crate::ipsw;
use crate::paths;
pub(crate) use crate::reims_util::size;
use anyhow::{Context, Result, bail};
use reims_restore::catalog;
use std::path::{Path, PathBuf};

/// A file kept for new VMs.
#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub path: PathBuf,
    /// What it is, as the list says it: "macOS 27.2.1 (26B131) IPSW".
    pub what: String,
    /// The space it takes on disk.
    pub bytes: u64,
    /// Why it can't be deleted now, where that was asked ([`list_in_use`]).
    pub in_use: Option<String>,
}

impl Item {
    pub fn name(&self) -> String {
        self.path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    }
}

/// The directories downloads are kept in.
pub fn dirs() -> [PathBuf; 2] {
    [paths::installers_dir(), ipsw::legacy_dir()]
}

/// The files kept, by name.
pub fn list() -> Vec<Item> {
    let mut out = Vec::new();
    for d in dirs() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            // reims-util's lock, and anything else hidden
            if name.starts_with('.') {
                continue;
            }
            let Ok(m) = e.metadata() else { continue };
            if !m.is_file() {
                continue;
            }
            out.push(Item {
                path: e.path(),
                what: what(&name),
                // what it takes on disk: a sparse image takes less than its length
                bytes: crate::os::allocated(&m).min(m.len()),
                in_use: None,
            });
        }
    }
    out.sort_by_key(Item::name);
    out
}

/// [`list`], with what keeps each from being deleted.
pub fn list_in_use() -> Vec<Item> {
    let mut all = list();
    for i in &mut all {
        i.in_use = refuse_in_use(i).err().map(|e| format!("{e:#}"));
    }
    all
}

/// Refuses to delete `item` while something needs it.
fn refuse_in_use(item: &Item) -> Result<()> {
    let name = item.name();
    if let Some(vm) = used_by(&item.path, &name)? {
        bail!("{vm} boots from {name}: take it out first (reims-ctl eject {vm}), or delete {vm}");
    }
    if being_downloaded(&item.path) {
        bail!("{name} is being downloaded now: delete it once its download ends or is stopped");
    }
    if crate::os::marked_in_use(&item.path) {
        bail!("{name} is in use, as by a VM being made with it: delete it once that ends");
    }
    Ok(())
}

/// [`what`] of a file that isn't one reims-ctl downloads.
pub const UNKNOWN: &str = "a file reims-ctl didn't download";

/// What the file `name` is, from its name.
pub fn what(name: &str) -> String {
    if let Some(base) = name.strip_suffix(".part") {
        return format!("{}, partly downloaded", what(base));
    }
    if let Some((v, b)) = catalog::name_parts(name) {
        return format!("macOS {v} ({b}) IPSW");
    }
    if let Some(n) = name
        .strip_prefix("macOS-")
        .and_then(|n| n.strip_suffix("-online-installer.dmg"))
    {
        return format!("macOS {} online installer", n.replace('-', " "));
    }
    if let Some(n) = name
        .strip_prefix("macOS-")
        .and_then(|n| n.strip_suffix("-offline-installer.img"))
        && let [build, version, rest] = n.rsplitn(3, '-').collect::<Vec<_>>()[..]
    {
        return format!(
            "macOS {} {version} ({build}) offline installer",
            rest.replace('-', " ")
        );
    }
    UNKNOWN.into()
}

/// What to tell of `err`, a request's, where this computer's clock may be what is wrong
/// ([`reims_restore::download::wrong_clock`]).
pub fn wrong_clock(err: &anyhow::Error) -> Option<String> {
    reims_restore::download::wrong_clock(err, &crate::os::now_stamp("%Y-%m-%d %H:%M"))
}

/// `err`, a download's, with [`wrong_clock`] after it.
pub fn with_clock(err: anyhow::Error) -> anyhow::Error {
    match wrong_clock(&err) {
        Some(clock) => anyhow::anyhow!("{err:#}. {clock}"),
        None => err,
    }
}

/// Deletes the kept file named `name`; what it freed.
pub fn delete(name: &str) -> Result<String> {
    let item = list()
        .into_iter()
        .find(|i| i.name() == name)
        .with_context(|| format!("no download is named {name}: reims-ctl downloads lists them"))?;
    refuse_in_use(&item)?;
    std::fs::remove_file(&item.path)
        .with_context(|| format!("delete {}", paths::tilde(&item.path)))?;
    Ok(format!("deleted {name}, freeing {}", size(item.bytes)))
}

/// The VM that boots from `path`, the download named `name`, its installer, if any; an error
/// where that can't be told ([`crate::runtime::other_using`]).
fn used_by(path: &Path, name: &str) -> Result<Option<String>> {
    let same = |p: &Path| match (p.canonicalize(), path.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => p == path,
    };
    let whether = format!("a VM boots from {name}");
    crate::runtime::other_using(None, &whether, |vm| {
        let installer = vm.config.q35.as_ref().and_then(|q| q.installer.as_deref());
        installer.is_some_and(|i| same(&vm.path(i)))
    })
}

/// Whether a download is writing `path`: an IPSW's part, whose download holds its lock file
/// (reims-restore's download.rs), or an installer or its part while reims-util downloads into the
/// installers directory, which reims-ctl locks (reims_util.rs).
fn being_downloaded(path: &Path) -> bool {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let is_ipsw = |n: &str| catalog::name_parts(n).is_some();
    let lock = match name.strip_suffix(".part") {
        Some(ipsw) if is_ipsw(ipsw) => {
            reims_restore::download::lock_path(path.parent().unwrap_or(Path::new(".")), ipsw)
        }
        // a whole IPSW is written no more
        None if is_ipsw(&name) => return false,
        _ => path.with_file_name(".lock"),
    };
    let Ok(f) = std::fs::OpenOptions::new().read(true).open(&lock) else {
        return false;
    };
    // On a file this function holds, which closing lets go of; a download that just ended holds
    // its lock on for as long as a child its process forked does (try_lock_let_go).
    !matches!(reims_restore::download::try_lock_let_go(&f), Ok(true))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::{Registry, Vm};

    #[test]
    fn each_download_says_what_it_is() {
        assert_eq!(
            what("UniversalMac_27.2.1_26B131_Restore.ipsw"),
            "macOS 27.2.1 (26B131) IPSW"
        );
        assert_eq!(
            what("UniversalMac_27.2.1_26B131_Restore.ipsw.part"),
            "macOS 27.2.1 (26B131) IPSW, partly downloaded"
        );
        assert_eq!(
            what("macOS-Tahoe-online-installer.dmg"),
            "macOS Tahoe online installer"
        );
        assert_eq!(
            what("macOS-Tahoe-26.6.2-25G83-offline-installer.img"),
            "macOS Tahoe 26.6.2 (25G83) offline installer"
        );
        assert_eq!(what("notes.txt"), UNKNOWN);
        assert_eq!(size(25_595_954_706), "25.6 GB");
        assert_eq!(size(950_000_000), "950 MB");
    }

    /// A download isn't deleted where the list of VMs can't be read, since it may name a VM that
    /// boots from it: the refusal names the list's error.
    #[test]
    fn a_download_is_kept_where_the_list_of_vms_can_t_be_read() {
        let _env = crate::testenv::Env::new("downloads-unread");
        let [inst, _] = dirs();
        std::fs::create_dir_all(&inst).unwrap();
        let offline = "macOS-Tahoe-26.6.2-25G83-offline-installer.img";
        std::fs::write(inst.join(offline), b"o").unwrap();
        let list = paths::registry_file();
        std::fs::create_dir_all(list.parent().unwrap()).unwrap();
        std::fs::write(&list, b"[[vm]\n").unwrap();
        let e = format!("{:#}", delete(offline).unwrap_err());
        let said = format!(
            "can't tell whether a VM boots from {offline}: the list of VMs can't be read (parse {}",
            list.display()
        );
        assert!(e.starts_with(&said), "{e}");
        assert!(inst.join(offline).exists());
    }

    /// The list holds both directories' files, but no hidden one; delete removes one, but not
    /// one a VM boots from or one being downloaded.
    #[test]
    fn downloads_are_listed_and_deleted() {
        let _env = crate::testenv::Env::new("downloads");
        let [inst, old] = dirs();
        std::fs::create_dir_all(&inst).unwrap();
        std::fs::create_dir_all(&old).unwrap();
        let ipsw = "UniversalMac_27.2.1_26B131_Restore.ipsw";
        let part = "UniversalMac_28.0_27A100_Restore.ipsw.part";
        let offline = "macOS-Tahoe-26.6.2-25G83-offline-installer.img";
        std::fs::write(inst.join(ipsw), vec![1u8; 10_000]).unwrap();
        std::fs::write(inst.join(part), b"p").unwrap();
        std::fs::write(inst.join(offline), b"o").unwrap();
        std::fs::write(inst.join(".lock"), b"").unwrap();
        std::fs::write(old.join("UniversalMac_14.6.1_23G93_Restore.ipsw"), b"x").unwrap();
        let names: Vec<_> = list().iter().map(Item::name).collect();
        assert_eq!(
            names,
            [
                "UniversalMac_14.6.1_23G93_Restore.ipsw",
                ipsw,
                part,
                offline
            ]
        );

        // a VM boots from the offline installer
        let mut c = crate::vm::tests::x86_64_config();
        c.q35.as_mut().unwrap().installer = Some(inst.join(offline));
        let dir = _env.root.join("vms/t");
        std::fs::create_dir_all(&dir).unwrap();
        Vm {
            dir: dir.clone(),
            config: c,
        }
        .save()
        .unwrap();
        let mut reg = Registry::load().unwrap();
        reg.add("t", &dir).unwrap();
        reg.save().unwrap();
        let e = delete(offline).unwrap_err().to_string();
        assert!(e.starts_with("t boots from"), "{e}");

        // a part being downloaded
        let base = part.strip_suffix(".part").unwrap();
        let held = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(reims_restore::download::lock_path(&inst, base))
            .unwrap();
        held.try_lock().unwrap();
        let e = delete(part).unwrap_err().to_string();
        assert!(e.contains("is being downloaded now"), "{e}");
        // The download ends while a child its process forked holds the lock on, until it execs.
        let child = held.try_clone().unwrap();
        drop(held);
        let exec = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(100));
            drop(child);
        });
        let deleted = delete(part);
        exec.join().unwrap();
        assert!(
            deleted
                .unwrap()
                .starts_with(&format!("deleted {part}, freeing"))
        );

        assert!(
            delete(ipsw)
                .unwrap()
                .starts_with(&format!("deleted {ipsw}"))
        );
        assert!(!inst.join(ipsw).exists());
        let e = delete("nothing.ipsw").unwrap_err().to_string();
        assert!(e.starts_with("no download is named nothing.ipsw"), "{e}");
    }

    /// What reims-util writes isn't deleted while a download holds the installers directory's
    /// lock: neither an installer nor its part, which reims-util renames to it at the end. A
    /// part a stopped download left is deleted.
    #[test]
    fn an_installers_part_is_kept_while_reims_util_downloads() {
        let _env = crate::testenv::Env::new("downloads-installer-part");
        let [inst, _] = dirs();
        std::fs::create_dir_all(&inst).unwrap();
        let installer = "macOS-Tahoe-26.6.2-25G83-offline-installer.img";
        let part = &format!("{installer}.part");
        let lock = std::fs::File::create(inst.join(".lock")).unwrap();
        lock.try_lock().unwrap();
        for name in [installer, part] {
            std::fs::write(inst.join(name), b"i").unwrap();
            let e = delete(name).unwrap_err().to_string();
            assert!(e.contains("is being downloaded now"), "{e}");
            assert!(inst.join(name).exists());
        }
        drop(lock);
        delete(part).unwrap();
        assert!(!inst.join(part).exists());
    }
}
