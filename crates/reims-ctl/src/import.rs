//! A VM of another app's that Apple's Virtualization framework runs, to make an arm64 VM of
//! (`reims-ctl create NAME --disk Mac.utm`): UTM's, a folder `<name>.utm` whose `config.plist` names
//! its parts, or a folder that holds the parts under the names the framework's own sample code and
//! the apps after it give them, or reims-ctl's own. The parts are the disk, the auxiliary storage
//! and the machine identifier, whose ECID macOS is bound to: reims-restore checks that they belong
//! together and that macOS starts from a copy of them ([`reims_restore::import`]).
//!
//! The app's files are only read. The new VM has copies, a clone or reflink where the file system
//! makes one ([`crate::copy`]), and they are checked again: what was copied while the VM ran is
//! refused. A disk in Apple's sparse format, ASIF ([`reims_restore::asif`]), which QEMU doesn't
//! read, is copied out of it as a raw one.
//!
//! The machine identifier is the user's own: neither it nor its ECID is in a message or a log.

use crate::{copy, paths};
use anyhow::{Context, Result, bail, ensure};
use plist::{Dictionary, Value};
use reims_restore::asif::{self, Asif};
use reims_restore::import as framework;
use reims_restore::source::ReadAt;
use reims_restore::sys::steps;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// The parts of a VM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parts {
    pub disk: PathBuf,
    pub aux: PathBuf,
    /// The framework's machine identifier, as it gives it to apps.
    pub identifier: Vec<u8>,
    /// Disks of the VM's beside the one with macOS, by their files' names.
    pub others: Vec<String>,
}

/// The names of the parts in a folder, in lower case: the sample code's and VirtualBuddy's, then
/// reims-ctl's.
const DISKS: [&str; 1] = ["disk.img"];
const AUXES: [&str; 2] = ["auxiliarystorage", "aux.img"];
const IDENTIFIERS: [&str; 2] = ["machineidentifier", "machine-identifier.bin"];

/// UTM's settings of a VM, and where its parts are.
const SETTINGS: &str = "config.plist";
const DATA: &str = "Data";
/// What UTM keeps in [`DATA`] while the VM is suspended.
const SUSPENDED: &str = "vmstate";

/// What to give, where something else was.
const GIVE: &str = "give the folder of a VM that runs on Apple's Virtualization framework, such as \
                    Mac.utm";

impl Parts {
    /// The parts of the VM in the folder `dir`.
    ///
    /// # Errors
    ///
    /// It is no such VM, or it is suspended, or its disk isn't in one file reims-ctl reads.
    pub fn of(dir: &Path) -> Result<Parts> {
        let shown = paths::tilde(dir);
        if steps::is_file(dir.join(crate::vm::CONFIG_FILE)) {
            bail!("{shown} is a VM of reims-ctl's already");
        }
        let settings = dir.join(SETTINGS);
        let parts = match steps::exists(&settings) {
            true => of_utm(dir, &settings),
            false => of_folder(dir),
        };
        parts.with_context(|| format!("can't make a VM of {shown}"))
    }

    /// The macOS on the disk, where it starts from these parts.
    ///
    /// # Errors
    ///
    /// It doesn't, or nobody knows that it does.
    pub fn check(&self) -> Result<framework::Found> {
        let read = |p: &Path| format!("read {}", paths::tilde(p));
        let disk = self.open()?;
        let aux = std::fs::read(&self.aux).with_context(|| read(&self.aux))?;
        let ecid = framework::ecid(&self.identifier)?;
        framework::check(&disk, &aux, ecid)
    }

    /// The disk, as the VM reads it.
    fn open(&self) -> Result<Arc<dyn ReadAt>> {
        open(&self.disk)
    }

    /// The disk's length, as the VM has it.
    pub fn disk_len(&self) -> Result<u64> {
        Ok(self.open()?.len())
    }

    /// Copies the disk to `to`, raw: a clone or reflink of a raw one where the file system makes
    /// one ([`copy::image`]), and what an ASIF image holds.
    pub fn copy_disk(
        &self,
        to: &Path,
        progress: &mut dyn FnMut(&str),
        cancel: &AtomicBool,
    ) -> Result<()> {
        match sparse(&self.disk)? {
            Some(disk) => copy::unpacked(&self.disk, &disk, to, progress, cancel),
            None => copy::image(&self.disk, to, progress, cancel),
        }
    }

    /// These parts in `dir`, the new VM's directory, under a restore's names.
    pub fn in_vm(&self, dir: &Path) -> Parts {
        Parts {
            disk: dir.join(crate::create::VMAPPLE_DISK),
            aux: dir.join(crate::create::VMAPPLE_AUX),
            ..self.clone()
        }
    }
}

/// The parts of the VM in `dir`, by their files' names.
fn of_folder(dir: &Path) -> Result<Parts> {
    let files: Vec<PathBuf> = (steps::read_dir(dir)?.flatten())
        .map(|f| f.path())
        .filter(|p| steps::is_file(p))
        .collect();
    let of = |names: &[&str], what: &str| {
        let named = |n: &str| {
            let is = |p: &&PathBuf| p.file_name().is_some_and(|f| f.eq_ignore_ascii_case(n));
            files.iter().find(is).cloned()
        };
        let found = names.iter().find_map(|n| named(n));
        found.with_context(|| format!("it has no {what}: {GIVE}"))
    };
    let disk = of(&DISKS, "disk, Disk.img")?;
    let aux = of(&AUXES, "auxiliary storage, AuxiliaryStorage")?;
    let identifier = of(&IDENTIFIERS, "machine identifier, MachineIdentifier")?;
    check_format(&disk)?;
    Ok(Parts {
        disk,
        aux,
        identifier: std::fs::read(identifier)?,
        others: Vec::new(),
    })
}

/// The parts of UTM's VM in `dir`, of the settings `settings`.
fn of_utm(dir: &Path, settings: &Path) -> Result<Parts> {
    let settings = Value::from_file(settings)
        .ok()
        .and_then(Value::into_dictionary)
        .context("its settings, config.plist, can't be read")?;
    if text(&settings, "Backend") != Some("Apple") {
        bail!(
            "it runs on QEMU, not on Apple's Virtualization framework. For an x86-64 macOS, give \
             the disk image in its Data folder"
        );
    }
    let platform = dict(&settings, "System").and_then(|s| dict(s, "MacPlatform"));
    let Some(platform) = platform else {
        bail!("it has no macOS");
    };
    let data = dir.join(DATA);
    if steps::exists(data.join(SUSPENDED)) {
        bail!(
            "it is suspended. Start it in UTM, shut macOS down from its Apple menu, and try again"
        );
    }
    let aux = named(text(platform, "AuxiliaryStoragePath").unwrap_or("AuxiliaryStorage"))?;
    let identifier = platform.get("MachineIdentifier").and_then(Value::as_data);
    let identifier = identifier.context("its settings have no machine identifier")?;
    let drives = settings.get("Drive").and_then(Value::as_array);
    let mut disks = Vec::new();
    for d in drives
        .into_iter()
        .flatten()
        .filter_map(Value::as_dictionary)
    {
        let writable = !d
            .get("ReadOnly")
            .and_then(Value::as_boolean)
            .unwrap_or(false);
        if let Some(name) = text(d, "ImageName").filter(|_| writable) {
            disks.push(data.join(named(name)?));
        }
    }
    let mut with_macos = Vec::new();
    for d in &disks {
        check_format(d)?;
        if framework::has_macos(&open(d)?) {
            with_macos.push(d.clone());
        }
    }
    let [disk] = &with_macos[..] else {
        bail!("not one of its disks has macOS for Apple silicon alone");
    };
    Ok(Parts {
        aux: data.join(aux),
        identifier: identifier.to_vec(),
        others: (disks.iter().filter(|d| *d != disk))
            .map(|d| paths::file_name(d))
            .collect(),
        disk: disk.clone(),
    })
}

fn dict<'a>(d: &'a Dictionary, key: &str) -> Option<&'a Dictionary> {
    d.get(key)?.as_dictionary()
}

fn text<'a>(d: &'a Dictionary, key: &str) -> Option<&'a str> {
    d.get(key)?.as_string()
}

/// `name`, a file's in the VM's data folder, refused where it leads out of it.
fn named(name: &str) -> Result<&str> {
    let plain = !name.is_empty() && !name.contains(['/', '\\']) && name != "..";
    ensure!(plain, "its settings name a file outside of it, {name:?}");
    Ok(name)
}

/// The disk in `image`, raw or in Apple's sparse format, ASIF, which UTM 4.7 and later give a new
/// VM on macOS 26 and later.
fn open(image: &Path) -> Result<Arc<dyn ReadAt>> {
    if let Some(disk) = sparse(image)? {
        return Ok(Arc::new(disk));
    }
    let file = std::fs::File::open(image);
    Ok(Arc::new(file.with_context(|| {
        format!("read {}", paths::tilde(image))
    })?))
}

/// The disk in `image` where that is an ASIF image.
fn sparse(image: &Path) -> Result<Option<Asif<std::fs::File>>> {
    if magic(image)? != asif::MAGIC {
        return Ok(None);
    }
    let disk = Asif::open(std::fs::File::open(image)?);
    Ok(Some(disk.with_context(|| {
        format!("read {}", paths::file_name(image))
    })?))
}

/// The first four bytes of the disk's image `image`, or all of a shorter one.
fn magic(image: &Path) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut magic = Vec::new();
    let read = || format!("read its disk, {}", paths::file_name(image));
    let f = std::fs::File::open(image).with_context(read)?;
    f.take(4).read_to_end(&mut magic).with_context(read)?;
    Ok(magic)
}

/// Refuses a disk that isn't in one image reims-ctl reads: a qcow2 one, or one that UTM keeps
/// snapshots of, whose newer parts are in files beside it, `<disk>.<name>.asif`.
fn check_format(disk: &Path) -> Result<()> {
    if magic(disk)? == *b"QFI\xfb" {
        bail!("its disk is a qcow2 image, which Apple silicon VMs don't start from");
    }
    let name = paths::file_name(disk);
    let beside = format!("{name}.");
    let layer = |f: &str| f.starts_with(&beside) && f.ends_with(".asif");
    let dir = disk.parent().context("its disk is in no folder")?;
    if (steps::read_dir(dir)?.flatten()).any(|f| layer(&f.file_name().to_string_lossy())) {
        bail!(
            "UTM keeps snapshots of it, so its disk is spread over several files, which reims-ctl \
             can't put together yet"
        );
    }
    Ok(())
}

/// Other apps' VMs of the tests' own, around reims-restore's.
#[cfg(test)]
pub(crate) mod testkit {
    use super::*;
    use reims_restore::import::testkit::{ECID, Made, identifier, write};

    /// The file name UTM gives a disk.
    pub(crate) const DISK: &str = "5F0E6C1A-0000-4000-8000-000000000001.img";

    /// More than the data of a made-up VM's disk takes, and far less than the disk's length.
    pub(crate) const ROOM: u64 = 256 << 20;

    /// Refuses a made-up VM's disk whose holes take space.
    pub(crate) fn has_holes(disk: &Path) {
        let taken = crate::os::bytes_on_disk(disk).unwrap();
        assert!(taken < ROOM, "{} takes {taken} bytes", disk.display());
    }

    /// UTM's settings of a VM with the disks `drives`, each its name and whether it is only read.
    pub(crate) fn settings(drives: &[(&str, bool)]) -> Dictionary {
        let dict = |entries: &[(&str, Value)]| {
            let entries = entries.iter().map(|(k, v)| ((*k).to_owned(), v.clone()));
            Value::Dictionary(entries.collect())
        };
        let platform = dict(&[
            ("AuxiliaryStoragePath", "AuxiliaryStorage".into()),
            ("MachineIdentifier", Value::Data(identifier(ECID))),
        ]);
        let drives = drives.iter().map(|(name, read_only)| {
            dict(&[
                ("ImageName", (*name).into()),
                ("ReadOnly", (*read_only).into()),
            ])
        });
        let all = dict(&[
            ("Backend", "Apple".into()),
            ("System", dict(&[("MacPlatform", platform)])),
            ("Drive", Value::Array(drives.collect())),
        ]);
        all.into_dictionary().unwrap()
    }

    /// Writes `settings` as those of the VM `dir`.
    pub(crate) fn set(dir: &Path, settings: Dictionary) {
        let file = dir.join(SETTINGS);
        Value::Dictionary(settings).to_file_binary(file).unwrap();
    }

    /// Makes the disk of UTM's VM `dir` an ASIF image of the same disk.
    pub(crate) fn make_sparse(dir: &Path) {
        let disk = dir.join(DATA).join(DISK);
        let raw = dir.join("raw.img");
        std::fs::rename(&disk, &raw).unwrap();
        let file = std::fs::File::open(&raw).unwrap();
        // What holds data, a mebibyte at a time: Windows' copies take all of a file for data.
        let len = file.metadata().unwrap().len();
        let mut b = vec![0; 1 << 20];
        let data: Vec<(u64, u64)> = copy::data_ranges(&file, len)
            .into_iter()
            .flat_map(|(from, to)| (from >> 20..to.div_ceil(1 << 20)).map(|n| n << 20))
            .filter(|at| {
                let n = (len - at).min(1 << 20) as usize;
                file.read_exact_at(*at, &mut b[..n]).unwrap();
                !copy::zeros(&b[..n])
            })
            .map(|at| (at, (at + (1 << 20)).min(len)))
            .collect();
        asif::testkit::write(&file, &data, &disk);
        std::fs::remove_file(&raw).unwrap();
    }

    /// Makes UTM's VM `dir` of `made`, whose settings also have the installer's image it no longer
    /// uses.
    pub(crate) fn utm(dir: &Path, made: &Made) {
        let data = dir.join(DATA);
        std::fs::create_dir_all(&data).unwrap();
        write(&data.join(DISK), &data.join("AuxiliaryStorage"), made);
        has_holes(&data.join(DISK));
        set(dir, settings(&[(DISK, false), ("installer.iso", true)]));
    }
}

#[cfg(test)]
mod tests {
    use super::testkit::*;
    use super::*;
    use crate::testenv::Env;
    use reims_restore::import::testkit::{ECID, Made, identifier, write};

    fn refused(dir: &Path) -> String {
        format!("{:#}", Parts::of(dir).unwrap_err())
    }

    #[track_caller]
    fn says(text: &str, part: &str) {
        assert!(text.contains(part), "{text:?} doesn't say {part:?}");
    }

    /// UTM's settings name the parts, which are in its Data folder. Its other disks are named, but
    /// for those it only reads.
    #[test]
    fn utms_vm_has_the_parts_its_settings_name() {
        let env = Env::new("import-utm");
        let dir = env.root.join("Mac.utm");
        utm(&dir, &Made::default());
        let parts = Parts::of(&dir).unwrap();
        assert_eq!(parts.disk, dir.join(DATA).join(DISK));
        assert_eq!(parts.aux, dir.join(DATA).join("AuxiliaryStorage"));
        assert_eq!(parts.identifier, identifier(ECID));
        assert_eq!(parts.others, Vec::<String>::new());
        assert_eq!(parts.check().unwrap().version, "26.6.2");
        // A second disk, without macOS, beside it.
        std::fs::write(dir.join(DATA).join("more.img"), [0; 4096]).unwrap();
        set(&dir, settings(&[("more.img", false), (DISK, false)]));
        let parts = Parts::of(&dir).unwrap();
        assert_eq!(parts.disk, dir.join(DATA).join(DISK));
        assert_eq!(parts.others, ["more.img"]);
        // Two with macOS: which one the VM starts isn't known.
        let data = dir.join(DATA);
        write(
            &data.join("more.img"),
            &data.join("Another"),
            &Made::default(),
        );
        says(&refused(&dir), "not one of its disks has macOS");
    }

    /// What isn't a macOS VM of UTM's on Apple's framework, or is suspended, or names a file outside
    /// of it, is refused with what it is, and nothing of it is changed.
    #[test]
    fn utms_other_vms_are_refused_by_what_they_are() {
        let env = Env::new("import-utm-refused");
        let dir = env.root.join("Mac.utm");
        utm(&dir, &Made::default());
        let with = |change: &dyn Fn(&mut Dictionary)| {
            let mut s = settings(&[(DISK, false)]);
            change(&mut s);
            set(&dir, s);
            refused(&dir)
        };
        let qemu = with(&|s| drop(s.insert("Backend".into(), "QEMU".into())));
        says(&qemu, "can't make a VM of");
        says(&qemu, "it runs on QEMU, not on Apple's");
        let linux = with(&|s| drop(s.insert("System".into(), Dictionary::new().into())));
        says(&linux, "it has no macOS");
        let bare = with(&|s| {
            let mut mac = Dictionary::new();
            mac.insert("MacPlatform".into(), Dictionary::new().into());
            s.insert("System".into(), mac.into());
        });
        says(&bare, "no machine identifier");
        for name in ["../../disk.img", "..", "", "/disk.img", "a\\b.img"] {
            set(&dir, settings(&[(name, false)]));
            says(&refused(&dir), "its settings name a file outside of it");
        }
        set(&dir, settings(&[]));
        says(&refused(&dir), "not one of its disks has macOS");
        set(&dir, settings(&[(DISK, false)]));
        Parts::of(&dir).unwrap();
        std::fs::write(dir.join(DATA).join(SUSPENDED), b"its memory").unwrap();
        says(&refused(&dir), "it is suspended. Start it in UTM");
        std::fs::write(dir.join(SETTINGS), b"no settings").unwrap();
        says(&refused(&dir), "config.plist, can't be read");
    }

    /// A disk that isn't one image reims-ctl reads is refused as what it is.
    #[test]
    fn a_disk_that_isnt_one_image_is_refused() {
        let env = Env::new("import-format");
        let dir = env.root.join("Mac.utm");
        utm(&dir, &Made::default());
        let disk = dir.join(DATA).join(DISK);
        // A snapshot's layer beside another disk is none of this one's.
        std::fs::write(dir.join(DATA).join("other.img.one.asif"), b"shdw").unwrap();
        Parts::of(&dir).unwrap();
        let layer = dir.join(DATA).join(format!("{DISK}.one.asif"));
        std::fs::write(&layer, b"shdw").unwrap();
        says(&refused(&dir), "UTM keeps snapshots of it");
        std::fs::remove_file(&layer).unwrap();
        std::fs::write(&disk, b"shdw and more").unwrap();
        says(&refused(&dir), "its header can't be read");
        std::fs::write(&disk, b"QFI\xfb and more").unwrap();
        says(&refused(&dir), "a qcow2 image");
        std::fs::remove_file(&disk).unwrap();
        says(&refused(&dir), DISK);
    }

    /// A plain folder's parts are found by the names other apps give them, or reims-ctl's own files.
    #[test]
    fn a_folder_has_its_parts_by_their_names() {
        let env = Env::new("import-folder");
        for [disk, aux, id] in [
            ["Disk.img", "AuxiliaryStorage", "MachineIdentifier"],
            ["disk.img", "aux.img", "machine-identifier.bin"],
        ] {
            let dir = env.root.join(aux);
            std::fs::create_dir(&dir).unwrap();
            says(
                &refused(&dir),
                "it has no disk, Disk.img: give the folder of a VM",
            );
            write(&dir.join(disk), &dir.join(aux), &Made::default());
            says(&refused(&dir), "it has no machine identifier");
            std::fs::write(dir.join(id), identifier(ECID)).unwrap();
            let parts = Parts::of(&dir).unwrap();
            assert_eq!((&parts.disk, &parts.aux), (&dir.join(disk), &dir.join(aux)));
            parts.check().unwrap();
            std::fs::write(dir.join(crate::vm::CONFIG_FILE), "").unwrap();
            says(&refused(&dir), "is a VM of reims-ctl's already");
        }
    }
}
