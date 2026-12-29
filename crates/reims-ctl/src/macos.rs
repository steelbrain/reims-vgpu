//! What reims-ctl reads of the macOS on a VM's disk: AppleGVA's setting that
//! reims-vgpu's kexts leave in the guest ([`gva_note`]), and which macOS the disk holds
//! ([`on_disk`]), for a report and for what only some releases can have ([`holds_only`]).
//!
//! The disk tells its macOS through its APFS container's Preboot volume, which holds for each
//! install, in a directory named by its volume group's UUID (before volume groups, by its system
//! volume's), `System/Library/CoreServices/SystemVersion.plist`, a copy of the system's. Read from
//! an x86-64 macOS 26.7.2 (25G332) guest's disk: the file is 604 bytes, uncompressed, and its
//! directory is named by the volume group's UUID. An arm64 macOS keeps no such copy there, but the
//! name of what it starts, `boot/active`, so its version is read from its System volume, as
//! reims-restore reads it for an import and an upgrade.
//!
//! reims-apfs, with which reims-restore reads an IPSW's images, reads the disk too: its newest whole
//! checkpoint, each block's checksum checked. No encrypted volume is read.

use crate::opencore::Disk;
use crate::vm::{Graphics, Vm};
use anyhow::{Context, Result, ensure};
use reims_apfs::ondisk::apfs;
use reims_apfs::{Container, Volume};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// A macOS release a disk holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Macos {
    /// Its version, "26.7.2".
    pub version: String,
    /// Its build, "25G332", where its SystemVersion.plist names one.
    pub build: Option<String>,
}

impl Macos {
    /// What to call it: its version and build, "26.7.2 (25G332)".
    pub fn describe(&self) -> String {
        match &self.build {
            Some(b) => format!("{} ({b})", self.version),
            None => self.version.clone(),
        }
    }
}

/// Each macOS `vm`'s disk holds, as it was found at most a minute ago, as an interface asks at each
/// draw; None where the disk can't be read or holds none.
pub fn lately_on(vm: &Vm) -> Option<Vec<Macos>> {
    const KEPT_FOR: Duration = Duration::from_secs(60);
    type Kept = (Instant, PathBuf, Option<Vec<Macos>>);
    static KEPT: Mutex<Option<Kept>> = Mutex::new(None);
    let disk = vm.disk();
    let mut kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((at, of, found)) = &*kept
        && at.elapsed() < KEPT_FOR
        && *of == disk
    {
        return found.clone();
    }
    let found = on_disk(&disk, vm.config.disk_format).ok();
    let found = found.filter(|held| !held.is_empty());
    *kept = Some((Instant::now(), disk, found.clone()));
    found
}

/// Whether `vm`'s disk holds a macOS, and none but of `releases`, each a version or the first
/// numbers of one: "26" is 26.7.2 too. Not where its disk can't be read.
pub fn holds_only(vm: &Vm, releases: &[&str]) -> bool {
    on_disk(&vm.disk(), vm.config.disk_format).is_ok_and(|held| are_only(&held, releases))
}

/// [`holds_only`] of the macOS releases `held`.
pub fn are_only(held: &[Macos], releases: &[&str]) -> bool {
    let is_of = |m: &Macos| {
        releases.iter().any(|r| {
            let rest = m.version.strip_prefix(r);
            rest.is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
        })
    };
    !held.is_empty() && held.iter().all(is_of)
}

/// Each macOS the disk image at `path` holds: none where it has no GPT, no APFS container, or no
/// macOS installed on one yet.
pub fn on_disk(path: &Path, format: crate::vm::ImageFormat) -> Result<Vec<Macos>> {
    let mut found = Vec::new();
    for c in containers(path, format)? {
        let volumes = c.volumes()?;
        // The UUIDs an install's Preboot directory may be named by.
        let ids: BTreeSet<[u8; 16]> = (volumes.iter())
            .flat_map(|v| [v.sb.uuid, v.sb.volume_group_id])
            .filter(|id| *id != [0; 16])
            .collect();
        let plist = "System/Library/CoreServices/SystemVersion.plist";
        for v in readable(&volumes, apfs::ROLE_PREBOOT) {
            for id in &ids {
                if let Some(bytes) = file(v, &format!("{}/{plist}", uuid(id)))? {
                    found.push(parse_version(&bytes)?);
                } else if file(v, &format!("{}/boot/active", uuid(id)))?.is_some()
                    && let Some(system) = (volumes.iter())
                        .find(|v| v.role() == apfs::ROLE_SYSTEM && v.sb.volume_group_id == *id)
                {
                    let bytes = system.read_file(plist).context("read its System volume")?;
                    found.push(parse_version(&bytes)?);
                }
            }
        }
    }
    Ok(found)
}

/// Whether the disk image at `path` has an APFS partition, as one made for a macOS installer has
/// ([`crate::new_disk`]) and one Disk Utility erased. Not where it can't be read.
pub fn is_formatted(path: &Path, format: crate::vm::ImageFormat) -> bool {
    Disk::open(path, format)
        .and_then(|disk| crate::opencore::apfs_partitions(&disk))
        .is_ok_and(|found| !found.is_empty())
}

/// The APFS containers of the disk image at `path`, in its GPT's order: none where it has no GPT
/// or no APFS partition.
fn containers(path: &Path, format: crate::vm::ImageFormat) -> Result<Vec<Container>> {
    let disk = Arc::new(Disk::open(path, format)?);
    (crate::opencore::apfs_partitions(&disk)?.into_iter())
        .map(|(start, len)| Ok(Container::open(disk.clone(), start, len)?))
        .collect()
}

/// Those of `volumes` of the role `role` that are not encrypted.
fn readable<'a, 'c>(volumes: &'a [Volume<'c>], role: u16) -> impl Iterator<Item = &'a Volume<'c>> {
    (volumes.iter()).filter(move |v| v.role() == role && v.sb.fs_flags & apfs::FS_UNENCRYPTED != 0)
}

/// The bytes of the file at `path`, from the root of `v`; None where it holds no such file.
fn file(v: &Volume<'_>, path: &str) -> Result<Option<Vec<u8>>> {
    let entry = match v.lookup(path) {
        Ok(e) if e.is_file() => e,
        // A name that is not there, or stands for something else.
        Ok(_) | Err(reims_apfs::Error::Invalid(_)) => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let size = entry.inode.dstream().map_or(0, |d| d.size);
    ensure!(
        !entry.is_compressed() && size <= MOST_FILE,
        "{path}: compressed, or {size} bytes long, which reims-ctl does not read"
    );
    Ok(Some(v.read(&entry)?))
}

/// AppleGVA's gvaForceAMDKE as a VM's macOS keeps it, in
/// /Library/Preferences/com.apple.AppleGVA.plist on its Data volume. RgfxGate, a kext of the
/// guest's set, sets it true at each boot on reims-vgpu's own device where that file is absent, an
/// XML plist or a binary one (guest/rgfxgate/src/RgfxGatePrefs.cpp), and nothing undoes it once
/// the VM moves to other graphics. Some, with how many other keys the file holds, where it is
/// true; None where the disk holds no such setting, or reims-ctl can't read it (an encrypted Data
/// volume).
fn gva_forced(vm: &Vm) -> Option<usize> {
    let read = || -> Result<Option<usize>> {
        for c in containers(&vm.disk(), vm.config.disk_format)? {
            for v in readable(&c.volumes()?, apfs::ROLE_DATA) {
                let Some(bytes) = file(v, GVA_PREFERENCES)? else {
                    continue;
                };
                let v = plist::Value::from_reader(std::io::Cursor::new(bytes))?;
                let Some(d) = v.as_dictionary() else {
                    continue;
                };
                let forced = d.get("gvaForceAMDKE").is_some_and(|k| {
                    k.as_boolean() == Some(true) || k.as_signed_integer().is_some_and(|n| n != 0)
                });
                if forced {
                    return Ok(Some(d.len() - 1));
                }
            }
        }
        Ok(None)
    };
    read().ok().flatten()
}

/// What a new OpenCore image without reims-vgpu's kexts, for an x86-64 VM on other graphics,
/// tells of what they left in its macOS, which reims-ctl can't change: the AppleGVA setting
/// ([`gva_forced`]), with the command that removes it, and RgfxGate's Metal bundle. Measured on
/// apple-gfx with a macOS 26.7.2 guest: VideoToolbox answers the same with the setting and
/// without it (no hardware decoding of H.264 or HEVC, no hardware encoder among its 15); with the
/// file removed, the next boot on reims-vgpu writes it again, as it sets it again in the empty
/// binary plist `defaults delete` leaves; root can't remove the bundle, which SIP protects. None
/// where the guest keeps no such setting.
pub fn gva_note(vm: &Vm) -> Option<String> {
    let graphics = vm.config.graphics();
    if graphics == Graphics::ReimsVgpu {
        return None;
    }
    let others = gva_forced(vm)?;
    let g = graphics.name();
    let file = format!("/{GVA_PREFERENCES}");
    let undo = if others == 0 {
        format!(
            "sudo rm {file} (the drivers write it again if the VM goes back to reims-vgpu's \
             device)"
        )
    } else {
        format!("sudo plutil -remove gvaForceAMDKE {file}")
    };
    Some(format!(
        "its macOS keeps a setting reims-vgpu's macOS drivers made, AppleGVA's gvaForceAMDKE, \
         which points VideoToolbox at an AMD video driver, as reims-vgpu's device has: {g} has \
         none, so it changes nothing there. To remove it anyway, run this in the guest's \
         Terminal: {undo}. The drivers' Metal bundle, /Library/GPUBundles/reims-graphics.bundle, \
         stays too: macOS protects it, and {g} doesn't use it"
    ))
}

/// AppleGVA's preferences, from the Data volume's root.
const GVA_PREFERENCES: &str = "Library/Preferences/com.apple.AppleGVA.plist";

/// The most a file read is: SystemVersion.plist is under 1 KiB.
const MOST_FILE: u64 = 1 << 20;

/// A UUID's 16 bytes as text, as a Preboot directory names it: upper case, in groups.
fn uuid(b: &[u8; 16]) -> String {
    let hex: String = b.iter().map(|x| format!("{x:02X}")).collect();
    format!(
        "{}-{}-{}-{}-{}",
        &hex[..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..]
    )
}

/// SystemVersion.plist's ProductVersion and ProductBuildVersion.
fn parse_version(bytes: &[u8]) -> Result<Macos> {
    let v = plist::Value::from_reader(std::io::Cursor::new(bytes))
        .context("read SystemVersion.plist")?;
    let d = v
        .as_dictionary()
        .context("SystemVersion.plist holds no dictionary")?;
    let text = |k: &str| d.get(k).and_then(plist::Value::as_string).map(String::from);
    Ok(Macos {
        version: text("ProductVersion").context("SystemVersion.plist has no ProductVersion")?,
        build: text("ProductBuildVersion"),
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use reims_restore::pipeline::testkit;

    /// Where the tests' disks hold their container: from sector 40, 64 MiB long.
    const START: u64 = 40 * 512;
    const LEN: u64 = 64 << 20;

    /// A volume for [`disk`]: its role, its volume group, and its files, each a path from its root
    /// and the file's bytes.
    struct Vol<'a> {
        role: u16,
        group: [u8; 16],
        files: Vec<(&'a str, &'a [u8])>,
    }

    /// Writes at `path` a raw disk holding a GPT, one APFS partition, and in it `vols`.
    fn disk(path: &Path, vols: &[Vol]) {
        let _ = std::fs::remove_file(path);
        let file = std::fs::File::create(path).unwrap();
        reims_restore::sys::set_len(&file, START + LEN).unwrap();
        let mut gpt = vec![0u8; 1024];
        let mut put = |at: usize, bytes: &[u8]| gpt[at..at + bytes.len()].copy_from_slice(bytes);
        put(0, b"EFI PART");
        put(72, &2u64.to_le_bytes());
        put(80, &1u32.to_le_bytes());
        put(84, &128u32.to_le_bytes());
        put(512, &reims_apfs::ondisk::part::APFS.to_bytes_le());
        put(512 + 32, &(START / 512).to_le_bytes());
        put(512 + 40, &((START + LEN) / 512 - 1).to_le_bytes());
        testkit::write_at(path, 512, &gpt);
        let vols = vols.iter().map(|v| {
            // Each file's directories, once each, before it.
            let mut items: Vec<(String, Option<Vec<u8>>)> = Vec::new();
            for (path, bytes) in &v.files {
                for (at, _) in path.match_indices('/') {
                    if !items.iter().any(|(p, _)| *p == path[..at]) {
                        items.push((path[..at].into(), None));
                    }
                }
                items.push((path.to_string(), Some(bytes.to_vec())));
            }
            testkit::Vol {
                name: "v",
                role: v.role,
                group: v.group,
                system: false,
                items,
            }
        });
        testkit::write_container_at(path, START, LEN, vols.collect());
    }

    /// An empty Preboot volume, as an install's container holds beside its Data volume.
    fn preboot<'a>() -> Vol<'a> {
        Vol {
            role: apfs::ROLE_PREBOOT,
            group: [0; 16],
            files: Vec::new(),
        }
    }

    /// Writes at `path` a raw disk whose Data volume keeps the AppleGVA setting RgfxGate writes,
    /// in a file of that key alone, as it makes one.
    pub(crate) fn gva_disk(path: &Path) {
        let pref = br#"<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict><key>gvaForceAMDKE</key><true/></dict></plist>"#;
        disk(path, &[preboot(), data(vec![(GVA_PREFERENCES, pref)])]);
    }

    /// A Data volume of the volume group [`GROUP`], holding `files`.
    fn data<'a>(files: Vec<(&'a str, &'a [u8])>) -> Vol<'a> {
        Vol {
            role: apfs::ROLE_DATA,
            group: GROUP,
            files,
        }
    }

    const GROUP: [u8; 16] = [
        0xd3, 0x6e, 0x3c, 0x34, 0xbd, 0xaf, 0x44, 0xaa, 0xbe, 0x65, 0x17, 0xc5, 0xdd, 0x68, 0x6b,
        0xc1,
    ];

    /// Where an install of the volume group [`GROUP`] keeps its SystemVersion.plist on the
    /// Preboot volume.
    const GROUP_VERSION: &str =
        "D36E3C34-BDAF-44AA-BE65-17C5DD686BC1/System/Library/CoreServices/SystemVersion.plist";

    /// The SystemVersion.plist of macOS `version`, build `build`.
    fn system_version(version: &str, build: &str) -> Vec<u8> {
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
  <key>ProductBuildVersion</key><string>{build}</string>
  <key>ProductName</key><string>macOS</string>
  <key>ProductVersion</key><string>{version}</string>
</dict></plist>"#
        )
        .into_bytes()
    }

    /// Writes at `path` a raw disk whose Preboot volume holds the SystemVersion.plist of macOS
    /// `version`, build `build`, for the install of the volume group [`GROUP`].
    pub(crate) fn macos_disk(path: &Path, version: &str, build: &str) {
        let plist = system_version(version, build);
        let mut pre = preboot();
        pre.files = vec![(GROUP_VERSION, &plist[..])];
        disk(path, &[pre, data(Vec::new())]);
    }

    /// Writes at `path` a raw disk as an arm64 macOS `version` has it: its Preboot volume names what
    /// it starts and holds no copy of its SystemVersion.plist, which its System volume has.
    pub(crate) fn arm64_disk(path: &Path, version: &str) {
        let plist = system_version(version, "1A1");
        let mut pre = preboot();
        pre.files = vec![("D36E3C34-BDAF-44AA-BE65-17C5DD686BC1/boot/active", b"AB12")];
        let (_, in_system) = GROUP_VERSION.split_once('/').unwrap();
        let system = Vol {
            role: apfs::ROLE_SYSTEM,
            group: GROUP,
            files: vec![(in_system, &plist[..])],
        };
        disk(path, &[system, pre, data(Vec::new())]);
    }

    /// An arm64 macOS has no copy of its SystemVersion.plist where an x86-64 one keeps it, and tells
    /// its version all the same.
    #[test]
    fn an_arm64_macos_is_told_by_its_system_volume() {
        let env = crate::testenv::Env::new("macos-arm64");
        let d = env.root.join("d");
        arm64_disk(&d, "27.3");
        let found = on_disk(&d, crate::vm::ImageFormat::Raw).unwrap();
        let versions: Vec<&str> = found.iter().map(|m| m.version.as_str()).collect();
        assert_eq!(versions, ["27.3"]);
    }

    /// A guest whose Data volume's AppleGVA preferences set gvaForceAMDKE, as RgfxGate leaves
    /// them, is told, with the file's other keys counted; one without the key, or without the
    /// file, is not.
    #[test]
    fn a_guest_tells_the_gva_setting_reims_vgpus_kexts_leave() {
        let pref = |body: &str| {
            format!(
                r#"<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>{body}</dict></plist>"#
            )
            .into_bytes()
        };
        let forced = pref("<key>gvaForceAMDKE</key><true/>");
        let kept = pref("<key>gvaForceAMDKE</key><true/><key>other</key><integer>1</integer>");
        let off = pref("<key>other</key><integer>1</integer>");
        let env = crate::testenv::Env::new("gva");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join(crate::vm::CONFIG_FILE),
            r#"
            name = "t"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.img"
            disk_format = "raw"
            graphics = "vmware-svga"
            [q35]
            opencore = "opencore.img"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            "#,
        )
        .unwrap();
        let vm = Vm::load(&dir).unwrap();
        let note = || gva_note(&vm).unwrap_or_default();
        let with = |files: Vec<(&str, &[u8])>| {
            disk(&dir.join("disk.img"), &[preboot(), data(files)]);
            gva_forced(&vm)
        };
        assert_eq!(with(vec![(GVA_PREFERENCES, &forced)]), Some(0));
        // A file of the key alone, as RgfxGate makes one, is removed; another loses the key.
        assert!(note().contains("sudo rm /Library/Preferences/com.apple.AppleGVA.plist"));
        assert_eq!(with(vec![(GVA_PREFERENCES, &kept)]), Some(1));
        assert!(note().contains(
            "sudo plutil -remove gvaForceAMDKE /Library/Preferences/com.apple.AppleGVA.plist"
        ));
        assert_eq!(with(vec![(GVA_PREFERENCES, &off)]), None);
        assert_eq!(gva_note(&vm), None);
        assert_eq!(
            with(vec![("Library/Preferences/other.plist", &forced)]),
            None
        );
        assert_eq!(with(Vec::new()), None);
    }

    /// Every macOS on the disk is to be of the releases, by whole numbers, and there is one.
    #[test]
    fn a_release_is_told_by_whole_numbers() {
        let only = |held: &[&str], releases: &[&str]| {
            let held: Vec<Macos> = held
                .iter()
                .map(|v| Macos {
                    version: v.to_string(),
                    build: None,
                })
                .collect();
            are_only(&held, releases)
        };
        assert!(only(&["26.7.2"], &["26"]) && only(&["26"], &["26"]));
        assert!(only(&["15.8.2", "26.7.2"], &["15", "26"]));
        assert!(only(&["26.6.2"], &["26.6.2"]));
        for (held, releases) in [
            (&[][..], &["26"][..]),
            (&["15.8.2"], &["26"]),
            (&["26.7.2", "15.8.2"], &["26"]),
            (&["2.6"], &["26"]),
            (&["260.1"], &["26"]),
            (&["26.6.20"], &["26.6.2"]),
            (&["26.6"], &["26.6.2"]),
        ] {
            assert!(!only(held, releases), "{held:?} {releases:?}");
        }
    }

    /// Where an install whose volume is no longer in the container left its SystemVersion.plist.
    const REMOVED_VERSION: &str =
        "00112233-4455-6677-8899-AABBCCDDEEFF/System/Library/CoreServices/SystemVersion.plist";

    /// The macOS of an install whose Preboot directory names its volume group, read from its
    /// SystemVersion.plist; a directory naming no volume of the container, as an install removed
    /// leaves, is none. A damaged Preboot tree is an error, not a disk without macOS, and a disk
    /// with no GPT, as a new one is, holds none.
    #[test]
    fn a_disk_tells_the_macos_its_preboot_volume_holds() {
        let ours = system_version("26.7.2", "25G332");
        let stale = system_version("15.6.1", "24G90");
        let mut pre = preboot();
        pre.files = vec![(GROUP_VERSION, &ours[..]), (REMOVED_VERSION, &stale[..])];
        let env = crate::testenv::Env::new("macos-preboot");
        let d = env.root.join("d");
        let read = || on_disk(&d, crate::vm::ImageFormat::Raw);
        disk(&d, &[pre, data(Vec::new())]);
        let found = read().unwrap();
        let macos = Macos {
            version: "26.7.2".into(),
            build: Some("25G332".into()),
        };
        assert_eq!(found, [macos]);
        assert_eq!(found[0].describe(), "26.7.2 (25G332)");
        // The Preboot volume's file-system tree, whose nodes say so in their headers (`o_subtype`).
        let mut img = std::fs::read(&d).unwrap();
        let tree = reims_apfs::ondisk::obj::FSTREE.to_le_bytes();
        let mut blocks = img.as_chunks_mut::<4096>().0.iter_mut();
        blocks.find(|b| b[28..32] == tree).unwrap()[100] ^= 1;
        std::fs::write(&d, img).unwrap();
        assert!(read().is_err());
        std::fs::write(&d, vec![0u8; 1 << 16]).unwrap();
        assert_eq!(read().unwrap(), []);
    }
}
