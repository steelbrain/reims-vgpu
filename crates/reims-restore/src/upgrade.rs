//! Upgrading a restored VM: another macOS from its IPSW, in place of the one the VM has, around the
//! VM's own Data volume. It is a restore ([`pipeline::run`]) into a new directory, whose disk is a
//! clone of the VM's: the VM itself is only read, so whatever the new one does, the old one is
//! there to go back to.
//!
//! What the new VM keeps of the old:
//! - the Data volume, block for block: the main container is formed anew around it
//!   ([`reims_apfs::keep`], which says what is refused), with the container's identifier and
//!   partition, and the volume group;
//! - Preboot's records of the volume group's users and settings ([`RECORDS`]), which macOS makes
//!   from the Data volume;
//! - the ECID, the ean storage's keystore entries, and NVRAM, whose policy nonces the new
//!   LocalPolicies are bound to.
//!
//! The System volume, the boot objects, Recovery, the iBoot system container and the recoveryOS
//! container are the new macOS's, as a restore writes them. There is no EACS: Preboot asks the first
//! boot for macOS's own migration of the Data volume instead ([`crate::plan::migration_cookie`]).

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, anyhow, bail, ensure};
use reims_apfs::ondisk::{apfs, part};
use reims_apfs::{Container, Volume, fs, keep};
use uuid::Uuid;

use crate::aux::{self, Nvram};
use crate::gpt::Table;
use crate::pipeline::{
    self, AUX_TRIMMED, CONFIG, DISK, EACS_AUX, EACS_ISC, Event, MACHINE_IDENTIFIER, Restore,
    Restored, Secrets,
};
use crate::plan::{Data, Entry, Node};
use crate::tss::ApNonces;

/// An upgrade to run.
#[derive(Debug, Clone)]
pub struct Upgrade {
    /// The IPSW of the macOS to upgrade to, a local file.
    pub ipsw: PathBuf,
    /// The VM's directory, which is only read.
    pub from: PathBuf,
    /// The upgraded VM's directory: it exists and holds none of the files a restore writes.
    pub dir: PathBuf,
}

/// The directories under the volume group's in Preboot whose files an upgrade keeps: the users who
/// may unlock the Mac and their pictures, the login window's settings, the network's and the
/// language's. What else is there is the installed macOS's own.
pub const RECORDS: [&str; 6] = [
    "Library/Preferences",
    "System/Library/Caches/com.apple.corestorage",
    "etc",
    "usr/share",
    "usr/standalone/i386",
    "var/db",
];

/// The largest file of [`RECORDS`] kept, in bytes: they are held in memory.
const MAX_RECORD: u64 = 64 << 20;

/// What a VM's files tell of whether it can be upgraded.
struct Found {
    disk: PathBuf,
    table: Table,
    ecid: u64,
    /// Its auxiliary storage.
    aux: Vec<u8>,
    main: Container,
    data: keep::Data,
}

/// The VM being upgraded, as [`Old::read`] found it.
pub(crate) struct Old {
    pub disk: PathBuf,
    pub table: Table,
    pub ecid: u64,
    /// Its auxiliary storage.
    pub aux: Vec<u8>,
    pub data: keep::Data,
    /// What Preboot's [`RECORDS`] hold, each entry after its parent.
    pub records: Vec<Entry>,
    /// The SHA-256 of the Data volume's blocks.
    digest: [u8; 32],
}

/// Whether the VM in `dir` can be upgraded, as far as its files tell, for a caller to ask before it
/// downloads an IPSW: the version and build of the macOS it has.
///
/// # Errors
///
/// It can't: the sentence says why, and what to do where something can be done.
pub fn check(dir: &Path) -> Result<(String, String)> {
    let found = Found::read(dir)?;
    let volumes = found.main.volumes()?;
    let g = pipeline::upper(Uuid::from_bytes(found.data.group));
    // The restore's own record of what it restored.
    pipeline::release_in(preboot(&volumes)?, &format!("{g}/{RESTORED}"))
        .context("the VM's disk does not say which macOS it has")
}

/// Where a restore of macOS records its version, under the volume group's directory in Preboot.
const RESTORED: &str = "restore/SystemVersion.plist";

/// The Preboot volume of a main container's `volumes`.
fn preboot<'a, 'c>(volumes: &'a [Volume<'c>]) -> Result<&'a Volume<'c>> {
    (volumes.iter())
        .find(|v| v.role() == apfs::ROLE_PREBOOT)
        .context("the main container has no Preboot volume")
}

/// The version and build of the macOS `ipsw` holds.
///
/// # Errors
///
/// It does not read as an IPSW.
pub fn release_of(ipsw: &Path) -> Result<(String, String)> {
    let m = crate::ipsw::Ipsw::open(ipsw)?.read("BuildManifest.plist")?;
    let m = crate::manifest::BuildManifest::parse(&m)?;
    Ok((
        m.product_version()?.to_owned(),
        m.build_version()?.to_owned(),
    ))
}

/// Runs an upgrade. `events` hears its steps; setting `cancel` stops it between steps. On success
/// the upgraded VM's files are in `u.dir`; otherwise none of them is.
pub fn run(u: &Upgrade, events: &mut dyn FnMut(Event), cancel: &AtomicBool) -> Result<Restored> {
    events(Event::Step("Reading the VM's disk".to_owned()));
    let old = Old::read(&u.from)?;
    pipeline::cancelled(cancel)?;
    let r = Restore {
        ipsw: u.ipsw.clone(),
        dir: u.dir.clone(),
        disk_size: old.table.sectors * crate::gpt::SECTOR,
        ecid: Some(old.ecid),
    };
    pipeline::restore(&r, Some(&old), events, cancel)
}

/// The main container of `disk`, of `table`.
fn main_container(disk: &Path, table: &Table) -> Result<Container> {
    let f = File::open(disk).with_context(|| format!("open {}", disk.display()))?;
    let main = table.main();
    Container::open(Arc::new(f), main.offset(), main.len()).context("open the main container")
}

/// The partition table of the disk at `path`, where it is one a restore laid out.
fn table(path: &Path) -> Result<Table> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let size = f.metadata()?.len();
    let t = reims_apfs::gpt::read(&f).context("read the disk's partition table")?;
    let of = |kind: Uuid| {
        let mut p = t.partitions.iter().filter(|p| p.type_guid == kind);
        match (p.next(), p.next()) {
            (Some(p), None) => Ok(p),
            _ => bail!("the disk has not one partition of type {kind}"),
        }
    };
    let found = [
        of(part::APFS_ISC)?,
        of(part::APFS)?,
        of(part::APFS_RECOVERY)?,
    ];
    let laid = Table::layout_with(size, t.disk_guid, found.map(|p| p.unique_guid))?;
    ensure!(
        t.partitions.len() == 3
            && (laid.parts.iter().zip(found))
                .all(|(l, p)| p.byte_range(t.sector_size) == (l.offset(), l.len())),
        "the disk's partitions are not where a restore puts them"
    );
    Ok(laid)
}

/// The files of [`RECORDS`] under the volume group's directory `g` in `preboot`, with the
/// directories they are in.
fn records(preboot: &Volume<'_>, g: &str) -> Result<Vec<Entry>> {
    let mut inodes = BTreeMap::new();
    for (k, v) in preboot.fs_tree_records()? {
        let (id, t) = fs::key_header(&k);
        if t == reims_apfs::ondisk::rec::INODE {
            let i = fs::Inode::parse(&v).with_context(|| format!("read inode {id} of Preboot"))?;
            inodes.insert(id, i);
        }
    }
    let mut out = BTreeMap::new();
    for (id, inode) in &inodes {
        let Some(path) = path_of(&inodes, *id) else {
            continue;
        };
        let Some(rel) = path.strip_prefix(&format!("{g}/")) else {
            continue;
        };
        let within =
            |a: &str, b: &str| a == b || a.strip_prefix(b).is_some_and(|r| r.starts_with('/'));
        // A kept directory's own parents, for their modes.
        let above = inode.is_dir() && RECORDS.iter().any(|r| within(r, rel));
        if !above && !RECORDS.iter().any(|r| within(rel, r))
            || path.ends_with(crate::plan::EACS_COOKIE)
        {
            continue;
        }
        let entry = reims_apfs::Entry {
            id: *id,
            inode: inode.clone(),
        };
        let node = if entry.is_dir() {
            Node::Dir
        } else if entry.is_file() {
            let size = inode.dstream().map_or(0, |d| d.size);
            ensure!(size <= MAX_RECORD, "Preboot's {path} holds {size} bytes");
            Node::File(Data::Bytes(preboot.read(&entry)?.into()))
        } else {
            continue;
        };
        let e = Entry {
            path: path.clone(),
            node,
            mode: inode.mode & 0o7777,
            uid: inode.owner,
            gid: inode.group,
        };
        out.insert(path, e);
    }
    // In the order of their paths, each entry comes after its parent.
    Ok(out.into_values().collect())
}

/// The path of inode `id` from the volume's root, by the names the inodes hold; `None` for the
/// root itself and for what does not lie under it.
fn path_of(inodes: &BTreeMap<u64, fs::Inode>, id: u64) -> Option<String> {
    let (mut path, mut at) = (String::new(), id);
    for _ in 0..64 {
        if at == reims_apfs::ondisk::ino::ROOT_DIR {
            return (!path.is_empty()).then_some(path);
        }
        let i = inodes.get(&at)?;
        let name = std::str::from_utf8(i.name()?).ok()?.trim_end_matches('\0');
        path = match path.as_str() {
            "" => name.to_owned(),
            _ => format!("{name}/{path}"),
        };
        at = i.parent_id;
    }
    None
}

/// What to say where the Data volume of the VM in `dir` can't be kept. The disk of a VM that
/// Virtualization.framework installed is encrypted with FileVault off too (measured: a 14.6.1 VM,
/// whose volumes diskutil calls "Encrypted at rest"), and it has no [`CONFIG`]. A restore of ours
/// writes one, and only FileVault encrypts its disk.
fn not_kept(e: reims_apfs::Error, dir: &Path) -> anyhow::Error {
    use reims_apfs::keep::Why;
    let reims_apfs::Error::NotKept { why, what } = &e else {
        return anyhow::Error::new(e).context("read the VM's disk");
    };
    match why {
        Why::Unclean => anyhow!(
            "macOS was not shut down when the VM last ended, so its disk is not whole. Start the \
             VM, shut macOS down from its Apple menu, and upgrade it then"
        ),
        Why::Encrypted if !dir.join(CONFIG).exists() => anyhow!(
            "Apple's own virtualization installed this VM, not reims-ctl, so its disk is encrypted \
             even with FileVault off, and an upgrade can't keep an encrypted disk. For a newer \
             macOS, make a new VM with `reims-ctl create`, and copy your files over to it"
        ),
        Why::Encrypted => anyhow!(
            "FileVault is on, and an upgrade can't keep an encrypted disk. Turn FileVault off in \
             macOS (System Settings, Privacy & Security), wait until the disk is decrypted, shut \
             macOS down, and upgrade the VM then"
        ),
        Why::Snapshots => anyhow!(
            "macOS keeps snapshots of its own disk, as Time Machine or an update makes them, and \
             an upgrade can't keep those. Delete them in macOS's Terminal with `tmutil \
             deletelocalsnapshots /`, shut macOS down, and upgrade the VM then"
        ),
        Why::Unknown => anyhow!("this VM's disk can't be upgraded: it holds {what}"),
    }
}

impl Found {
    /// Reads the VM in `dir`.
    ///
    /// # Errors
    ///
    /// The VM's first boot did not finish, a file of it does not read, or its disk is not one whose
    /// Data volume can be kept ([`keep::data`]).
    fn read(dir: &Path) -> Result<Self> {
        ensure!(
            !dir.join(EACS_ISC).exists() && !dir.join(EACS_AUX).exists(),
            "macOS has not finished its first start in {}: start the VM once, then upgrade it",
            dir.display()
        );
        let p = dir.join(MACHINE_IDENTIFIER);
        let ecid = plist::Value::from_file(&p)
            .with_context(|| format!("read {}", p.display()))?
            .as_dictionary()
            .and_then(|d| d.get("ECID"))
            .and_then(plist::Value::as_unsigned_integer)
            .with_context(|| format!("{} holds no ECID", p.display()))?;
        let p = dir.join(AUX_TRIMMED);
        let aux = std::fs::read(&p).with_context(|| format!("read {}", p.display()))?;
        ensure!(
            aux.len() == aux::SIZE,
            "{} is not {} bytes",
            p.display(),
            aux::SIZE
        );
        let disk = dir.join(DISK);
        let table = table(&disk)?;
        let c = main_container(&disk, &table)?;
        let data = keep::data(&c).map_err(|e| not_kept(e, dir))?;
        ensure!(
            aux::policy_nonces(&aux).is_some(),
            "the VM's NVRAM holds no policy nonces"
        );
        Ok(Self {
            disk,
            table,
            ecid,
            aux,
            main: c,
            data,
        })
    }
}

impl Old {
    /// Reads the VM in `dir`: everything an upgrade takes from it, checked.
    ///
    /// # Errors
    ///
    /// As [`check`], or Preboot or the Data volume does not read.
    pub(crate) fn read(dir: &Path) -> Result<Self> {
        let Found {
            disk,
            table,
            ecid,
            aux,
            main: c,
            data,
        } = Found::read(dir)?;
        let g = pipeline::upper(Uuid::from_bytes(data.group));
        let volumes = c.volumes()?;
        let records = records(preboot(&volumes)?, &g).context("read the VM's Preboot volume")?;
        let digest = keep::digest(&c, &data.kept.blocks).context("read the VM's Data volume")?;
        Ok(Self {
            disk,
            table,
            ecid,
            aux,
            data,
            records,
            digest,
        })
    }

    /// The bytes of the disk that stay as they are, each run from its first byte to the one past its
    /// last.
    pub(crate) fn kept(&self) -> Vec<(u64, u64)> {
        let main = self.table.main().offset();
        let at = |block: u64| main + block * reims_apfs::write::geometry::BLOCK_SIZE;
        let blocks = &self.data.kept.blocks;
        blocks.iter().map(|r| (at(r.start), at(r.end))).collect()
    }

    /// How many blocks the Data volume holds.
    pub(crate) fn blocks(&self) -> u64 {
        keep::count(&self.data.blocks)
    }

    /// The values the new VM's tickets and policies are bound to: the ECID and NVRAM's own policy
    /// nonces are the VM's, and the boot tickets' nonce is new.
    pub(crate) fn secrets(&self) -> Result<Secrets> {
        Ok(Secrets {
            ecid: self.ecid,
            nonces: ApNonces::generate()?,
            nvram: Nvram {
                policy_nonces: aux::policy_nonces(&self.aux)
                    .context("the VM's NVRAM holds no policy nonces")?,
                container: self.table.main().guid,
                group: Uuid::from_bytes(self.data.group),
            },
        })
    }

    /// Checks the disk an upgrade wrote: its main container reads, and its Data volume passes the
    /// checks the old one passed and is, in every block, the old one.
    pub(crate) fn check(&self, disk: &Path) -> Result<()> {
        let c = main_container(disk, &self.table)?;
        let now = keep::data(&c).context("check the upgraded disk")?;
        ensure!(
            now.kept.blocks == self.data.kept.blocks && now.group == self.data.group,
            "the upgraded disk's Data volume is not the VM's"
        );
        ensure!(
            keep::digest(&c, &now.kept.blocks)? == self.digest,
            "the upgraded disk's Data volume does not hold what the VM's holds"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::fs::OpenOptions;
    use std::path::Path;

    use super::*;
    use crate::pipeline::testkit::{self, Vol, write_container_at};

    const GROUP: Uuid = Uuid::from_u128(0xbf30_4653);

    const OLD_MACOS: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict><key>ProductBuildVersion</key><string>98A1</string>
<key>ProductVersion</key><string>98.1</string></dict></plist>"#;

    fn vol(name: &'static str, role: u16, group: Uuid, items: &[(&str, Option<&str>)]) -> Vol {
        Vol {
            name,
            role,
            group: *group.as_bytes(),
            system: role == apfs::ROLE_SYSTEM,
            items: (items.iter())
                .map(|(p, b)| ((*p).to_owned(), b.map(|b| b.as_bytes().to_vec())))
                .collect(),
        }
    }

    /// A VM that has made its Data volume, in a new directory of its own: its Preboot holds what
    /// an upgrade keeps and what it does not.
    fn vm() -> (PathBuf, Table) {
        let name = format!("reims-restore-upgrade-{}", Uuid::new_v4());
        let d = std::env::temp_dir().join(name);
        std::fs::create_dir(&d).unwrap();
        let (t, n, _) = testkit::restore_for_eacs(&d);
        testkit::boot_by_eacs(&d, &t, &n);
        std::fs::remove_file(d.join(EACS_ISC)).unwrap();
        std::fs::remove_file(d.join(EACS_AUX)).unwrap();
        main_with(&d.join(DISK), &t, "a user's file");
        (d, t)
    }

    fn main_with(disk: &Path, t: &Table, of_the_user: &str) {
        let g = GROUP.to_string().to_uppercase();
        let at = |p: &str| format!("{g}/{p}");
        let preboot: Vec<(String, Option<&str>)> = vec![
            (g.clone(), None),
            (at("boot"), None),
            (at("boot/active"), Some("the old macOS's")),
            (at("var"), None),
            (at("var/db"), None),
            (at("var/db/AllUsersInfo.plist"), Some("the users")),
            (at("var/other"), Some("not a record")),
            (at("usr"), None),
            (at("usr/shared"), Some("not a record either")),
            (at("restore"), None),
            (at(RESTORED), Some(OLD_MACOS)),
        ];
        let preboot: Vec<_> = preboot.iter().map(|(p, b)| (p.as_str(), *b)).collect();
        let vols = vec![
            vol("Macintosh HD", apfs::ROLE_SYSTEM, GROUP, &[]),
            vol("Preboot", apfs::ROLE_PREBOOT, Uuid::nil(), &preboot),
            vol(
                "Data",
                apfs::ROLE_DATA,
                GROUP,
                &[("Users", None), ("Users/a", Some(of_the_user))],
            ),
        ];
        write_container_at(disk, t.main().offset(), t.main().len(), vols);
    }

    /// What an upgrade takes from a VM: its table, its ECID, its policy nonces, its Data volume,
    /// and of Preboot the users' records with the directories they are in, and nothing else.
    #[test]
    fn an_upgrade_reads_the_vm_it_starts_from() {
        let (d, t) = vm();
        let old = Old::read(&d).unwrap();
        assert_eq!(old.table, t);
        assert_eq!(old.ecid, 7);
        assert_eq!(check(&d).unwrap(), ("98.1".into(), "98A1".into()));
        let s = old.secrets().unwrap();
        assert_eq!(
            (s.ecid, s.nvram.group, s.nvram.container),
            (7, GROUP, t.main().guid)
        );
        assert_eq!(Some(s.nvram.policy_nonces), aux::policy_nonces(&old.aux));
        let g = GROUP.to_string().to_uppercase();
        let kept: Vec<_> = (old.records.iter())
            .map(|e| e.path.strip_prefix(&g).unwrap())
            .collect();
        assert_eq!(
            kept,
            ["/usr", "/var", "/var/db", "/var/db/AllUsersInfo.plist"]
        );
        let Node::File(Data::Bytes(b)) = &old.records.last().unwrap().node else {
            panic!("not a file's bytes");
        };
        assert_eq!(&b[..], b"the users");
        old.check(&d.join(DISK)).unwrap();
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The disk an upgrade writes to has the bytes it keeps, where they were, and no other of the
    /// old disk's: no old checkpoint, and nothing of the old System volume in its free space.
    #[test]
    fn an_upgrades_disk_starts_with_the_kept_bytes_alone() {
        use reims_apfs::file_at::FileAt as _;
        let (d, t) = vm();
        let old = Old::read(&d).unwrap();
        let new = d.join("new");
        std::fs::create_dir(&new).unwrap();
        let was = File::open(d.join(DISK)).unwrap();
        let len = was.metadata().unwrap().len();
        let read = |f: &File, at: u64, n: u64| {
            let mut b = vec![0; usize::try_from(n).unwrap()];
            f.read_exact_at(&mut b, at).unwrap();
            b
        };
        let kept = old.kept();
        assert!(kept[0].0 > t.main().offset());
        for p in testkit::upgrades_disks(&new, &old) {
            let f = File::open(&p).unwrap();
            assert_eq!(f.metadata().unwrap().len(), len);
            let mut end = 0;
            for &(from, to) in &kept {
                assert_eq!(read(&f, from, to - from), read(&was, from, to - from));
                // The first and the last of what lies before it.
                let n = (from - end).min(1 << 20);
                for at in [end, from - n] {
                    assert!(read(&f, at, n).iter().all(|b| *b == 0), "{p:?} at {at}");
                }
                end = to;
            }
        }
        // The old disk is as it was.
        old.check(&d.join(DISK)).unwrap();
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// What can't be upgraded is told with what to do about it.
    #[test]
    fn a_disk_that_cant_be_kept_is_refused_with_what_to_do() {
        use reims_apfs::keep::Why;
        let dir = std::env::temp_dir().join(format!("reims-restore-kept-{}", Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let said = |why| {
            let what = "something odd".to_owned();
            not_kept(reims_apfs::Error::NotKept { why, what }, &dir).to_string()
        };
        // A VM without the configuration a restore of ours writes is none of ours.
        let e = said(Why::Encrypted);
        assert!(e.contains("make a new VM") && !e.contains("Turn"), "{e}");
        std::fs::write(dir.join(CONFIG), b"").unwrap();
        for (why, says) in [
            (Why::Unclean, "Start the VM, shut macOS down"),
            (Why::Encrypted, "Turn FileVault off"),
            (Why::Snapshots, "tmutil deletelocalsnapshots /"),
            (Why::Unknown, "it holds something odd"),
        ] {
            let e = said(why);
            assert!(e.contains(says), "{e}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A disk whose Data volume differs in a single byte from the VM's does not pass for it.
    #[test]
    fn an_upgraded_disk_with_another_data_volume_is_refused() {
        let (d, t) = vm();
        let old = Old::read(&d).unwrap();
        main_with(&d.join(DISK), &t, "a user's fild");
        let e = old.check(&d.join(DISK)).unwrap_err().to_string();
        assert!(e.contains("does not hold what the VM's holds"), "{e}");
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A VM whose first start has not finished, and a disk of other partitions, are refused.
    #[test]
    fn a_vm_that_cant_be_upgraded_is_refused() {
        let (d, t) = vm();
        std::fs::write(d.join(EACS_AUX), b"x").unwrap();
        let e = Old::read(&d).err().unwrap().to_string();
        assert!(e.contains("start the VM once"), "{e}");
        std::fs::remove_file(d.join(EACS_AUX)).unwrap();
        let mut moved = t.clone();
        moved.parts[1].last -= 8;
        let mut f = OpenOptions::new().write(true).open(d.join(DISK)).unwrap();
        moved.write(&mut f).unwrap();
        let e = Old::read(&d).err().unwrap().to_string();
        assert!(e.contains("not where a restore puts them"), "{e}");
        std::fs::remove_dir_all(&d).unwrap();
    }
}
