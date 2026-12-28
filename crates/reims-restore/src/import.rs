//! A VM that Apple's Virtualization framework made, as UTM and other apps on a Mac make one, taken
//! over as it is: its disk, its auxiliary storage and its ECID stay the ones it has, and nothing is
//! signed anew. Its macOS boots from them on Ambrosia: the tickets on its Preboot volume are for
//! that ECID, and Apple's own key signed its LocalPolicy, whose anchors its kernel holds, so it
//! needs none of the patches a restore writes ([`crate::own_patches`]) **\[measured, 14.6.1 and
//! 26.6.2 guests\]**.
//!
//! [`check`] reads whether the three belong together, and whether macOS can start from a copy of
//! them. A macOS that was updated under the framework has not been looked at: what is asked of a
//! disk here is what Ambrosia and the kernel ask of it at each boot, whoever wrote it.

use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use reims_apfs::ondisk::{apfs, part};
use reims_apfs::source::ReadAt;
use reims_apfs::{Container, Volume, keep};
use uuid::Uuid;

use crate::{aux, img4, kernelcache, own_patches, pipeline, policy, releases, upgrade};

/// The oldest macOS an arm64 VM runs.
const OLDEST: u32 = 14;

/// The System volume's file that says which macOS it is.
const VERSION: &str = "System/Library/CoreServices/SystemVersion.plist";

const NO_MACOS: &str = "it holds no macOS for Apple silicon";

/// The ECID in `identifier`, the data of the framework's `VZMacMachineIdentifier`: a property list
/// `{ECID: n}` **\[vz\]**.
///
/// # Errors
///
/// It is no such data.
pub fn ecid(identifier: &[u8]) -> Result<u64> {
    plist::from_bytes::<plist::Value>(identifier)
        .ok()
        .and_then(|v| v.as_dictionary()?.get("ECID")?.as_unsigned_integer())
        .context("its machine identifier can't be read")
}

/// Whether `disk` is laid out as a disk with macOS for Apple silicon is.
pub fn has_macos(disk: &dyn ReadAt) -> bool {
    partitions(disk).is_ok()
}

/// Where `disk`'s iBoot system container and its main container are: each its first byte and length.
fn partitions(disk: &dyn ReadAt) -> Result<[(u64, u64); 2]> {
    let t = reims_apfs::gpt::read(disk).context(NO_MACOS)?;
    let of = |kind: Uuid| {
        let mut p = t.partitions.iter().filter(|p| p.type_guid == kind);
        match (p.next(), p.next()) {
            (Some(p), None) => Ok(p.byte_range(t.sector_size)),
            _ => bail!(NO_MACOS),
        }
    };
    Ok([of(part::APFS_ISC)?, of(part::APFS)?])
}

/// The kext whose class the guest's display driver draws through, and that class.
const DISPLAY: [&str; 2] = [
    "com.apple.iokit.IOMobileGraphicsFamily",
    "IOMobileFramebufferLegacy",
];

/// The macOS a VM has ([`check`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    pub version: String,
    pub build: String,
    /// The address of the network card that its network settings are for, `5a:94:ef:01:02:03`, for
    /// the VM to keep: macOS knows a card by it. `None` where the disk names no such card, or one
    /// with an address that no card has.
    pub mac: Option<String>,
    /// What to tell the user first, where nobody knows whether its window shows a picture.
    pub note: Option<String>,
}

/// The macOS on `disk`, a VM's disk as its guest reads it, where macOS can
/// start from it with `aux`, the framework's auxiliary storage with its header, and the ECID `ecid`.
///
/// # Errors
///
/// It can't, or nobody knows that it can: the sentence says why, of the VM ("its disk"), and what
/// to do where something can be done.
pub fn check(disk: &Arc<dyn ReadAt>, aux: &[u8], ecid: u64) -> Result<Found> {
    let header = aux::vz_header();
    let aux = (aux.strip_prefix(&header[..8]))
        .and_then(|a| a.get(aux::HEADER_LEN - 8..))
        .filter(|a| a.len() >= aux::SIZE)
        .context("its auxiliary storage isn't one that Apple's Virtualization framework made")?;
    let [isc, main] = partitions(disk.as_ref())?;
    let open = |(at, len)| Container::open(disk.clone(), at, len);
    let main = open(main).context("its disk can't be read")?;
    ensure!(
        keep::shut_down(&main).context("its disk can't be read")?,
        "its macOS is running, or was not shut down when the VM last ended. Start the VM where it \
         is, shut macOS down from its Apple menu, and try again"
    );
    let system = main.system_volume().context(NO_MACOS)?;
    let volumes = main.volumes().context("its disk can't be read")?;
    let group = system.sb.volume_group_id;
    let data = (volumes.iter())
        .find(|v| v.role() == apfs::ROLE_DATA && v.sb.volume_group_id == group)
        .context("its macOS was never started: start the VM where it is and set macOS up first")?;
    let g = pipeline::upper(Uuid::from_bytes(group));
    let (version, build) = pipeline::release_in(&system, VERSION)
        .context("its disk doesn't say which macOS it has")?;
    ensure!(
        releases::numbers(&version)[0] >= OLDEST,
        "it has macOS {version}, and Apple silicon VMs run macOS {OLDEST} or later here"
    );
    let kernel = own_patches::kernel(upgrade::preboot(&volumes)?, &g)
        .context("its disk doesn't say which kernel it starts")?;
    let note = releases::check_display_class(&version, display_class(&kernel)?)?;
    ensure!(
        !keep::encrypted(data),
        "its macOS has FileVault on, which we have not tried yet. Turn it off in macOS (System \
         Settings, Privacy & Security), wait until the disk is decrypted, shut macOS down, and try \
         again"
    );
    let isc = open(isc).context("its iBoot system container can't be read")?;
    policy_fits(&isc, &g, aux, ecid)?;
    Ok(Found {
        version,
        build,
        mac: mac_of(data),
        note,
    })
}

/// The Data volume's file with every network card macOS has seen.
const CARDS: &str = "Library/Preferences/SystemConfiguration/NetworkInterfaces.plist";

/// The address of the built-in network card of the macOS whose Data volume is `data`, if it says.
fn mac_of(data: &Volume<'_>) -> Option<String> {
    let cards = plist::from_bytes::<plist::Value>(&data.read_file(CARDS).ok()?).ok()?;
    let cards = cards.as_dictionary()?.get("Interfaces")?.as_array()?;
    let own = |card: &&plist::Dictionary| {
        card.get("IOBuiltin").and_then(plist::Value::as_boolean) == Some(true)
            && card.get("BSD Name").and_then(plist::Value::as_string) == Some("en0")
    };
    let card = (cards.iter())
        .filter_map(plist::Value::as_dictionary)
        .find(own)?;
    let mac: [u8; 6] = card.get("IOMACAddress")?.as_data()?.try_into().ok()?;
    // Not a group's address, whose first byte is odd, and not none at all.
    let one_cards = mac[0] & 1 == 0 && mac != [0; 6];
    one_cards.then(|| mac.map(|b| format!("{b:02x}")).join(":"))
}

/// The size of the display class in `kernel`, a kernel collection as Preboot has it.
fn display_class(kernel: &[u8]) -> Result<Option<u32>> {
    let (im4p, _) = img4::split_img4(kernel).context("its kernel can't be read")?;
    let kernel = kernelcache::decompress(im4p).context("its kernel can't be read")?;
    let set = kernelcache::FileSet::parse(&kernel).context("its kernel can't be read")?;
    let [kext, class] = DISPLAY;
    match set.ids().any(|id| id == kext) {
        true => set.class_size(kext, class),
        false => Ok(None),
    }
}

/// Checks that the disk whose iBoot system container is `isc` starts the macOS of the volume group
/// named `g` with `aux`, without its header, and `ecid`: the group has one macOS LocalPolicy,
/// Ambrosia's own condition; it is the one NVRAM's policy nonces name, and it is for that ECID, the
/// kernel's **\[measured, 14.6.1 and 26.6.2 guests\]**.
fn policy_fits(isc: &Container, g: &str, aux: &[u8], ecid: u64) -> Result<()> {
    let dir = format!("{g}/LocalPolicy/");
    let policies = own_patches::policies(&pipeline::isc_preboot(isc)?)?;
    let mut ours = (policies.iter())
        .filter(|(path, _)| path.starts_with(&dir) && !path.ends_with(".recovery.img4"));
    let (Some((path, policy)), None) = (ours.next(), ours.next()) else {
        bail!(
            "its disk holds no single startup policy, as when an update of macOS is not finished. \
             Start the VM where it is, let macOS finish, shut it down from its Apple menu, and try \
             again"
        );
    };
    let named = aux::policy_nonces(aux).map(|n| policy::file_name(&n[1], policy::Kind::MacOs));
    ensure!(
        named.is_some_and(|n| path.strip_prefix(&dir) == Some(&n)),
        "its disk and its auxiliary storage don't belong together"
    );
    let read = || {
        let manifest = img4::split_img4(policy)?.1.context("it has no manifest")?;
        Ok::<_, anyhow::Error>(img4::parse_im4m(manifest)?.props)
    };
    let props = read().context("its startup policy can't be read")?;
    ensure!(
        props.get("ECID").and_then(img4::Prop::as_int) == Some(ecid),
        "its disk and its machine identifier don't belong together"
    );
    Ok(())
}

/// A VM of the framework's, of the tests' own.
#[cfg(any(test, feature = "testkit"))]
pub mod testkit {
    use super::*;
    use crate::anchors::testkit::{guest_chain, key};
    use crate::aux::Nvram;
    use crate::gpt::Table;
    use crate::pipeline::testkit::{Vol, write_at, write_container_at};
    use std::path::Path;

    /// What a made-up VM is.
    pub struct Made {
        pub version: &'static str,
        /// The size of its kernel's display class, `None` for a kernel without one.
        pub display: Option<u16>,
        /// How many macOS LocalPolicies its volume group has.
        pub policies: u8,
        pub started: bool,
        /// The address of its network card, `None` where macOS has seen none.
        pub mac: Option<[u8; 6]>,
        pub ecid: u64,
    }

    impl Default for Made {
        fn default() -> Self {
            Made {
                version: "26.6.2",
                display: Some(0x1af8),
                policies: 1,
                started: true,
                mac: Some(MAC),
                ecid: ECID,
            }
        }
    }

    /// The length of a made-up VM's disk, nearly the least that has room for the three partitions:
    /// a copy on Windows reads all of it.
    pub const LEN: u64 = 7 << 30;

    /// The address of a made-up VM's network card.
    pub const MAC: [u8; 6] = [0x5a, 0x94, 0xef, 0xa, 0xb, 0xc];

    /// The ECID a made-up VM has.
    pub const ECID: u64 = 0x0011_2233_4455_6677;

    /// The framework's machine identifier of `ecid`.
    pub fn identifier(ecid: u64) -> Vec<u8> {
        let mut d = plist::Dictionary::new();
        d.insert("ECID".into(), plist::Value::Integer(ecid.into()));
        let mut b = Vec::new();
        plist::Value::Dictionary(d)
            .to_writer_binary(&mut b)
            .unwrap();
        b
    }

    /// Code and constants as a kext that registers `class` of `size` bytes has them: the class's
    /// name in x1 and its size in w3.
    pub(crate) fn class_code(class: &str, size: u16) -> Vec<u8> {
        let name_at = 13;
        let code: [u32; 3] = [
            0x9000_0001,                        // adrp x1, this page
            0x9100_0021 | name_at << 10,        // add x1, x1, #name_at
            0x5280_0003 | u32::from(size) << 5, // movz w3, #size
        ];
        let mut b: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        b.push(0);
        b.extend_from_slice(class.as_bytes());
        b.push(0);
        b
    }

    /// `items`' entries with the directories above each before them.
    fn tree(files: Vec<(String, Vec<u8>)>) -> Vec<(String, Option<Vec<u8>>)> {
        let mut out: Vec<(String, Option<Vec<u8>>)> = Vec::new();
        for (path, bytes) in files {
            for (at, _) in path.match_indices('/') {
                if !out.iter().any(|(p, _)| *p == path[..at]) {
                    out.push((path[..at].to_owned(), None));
                }
            }
            out.push((path, Some(bytes)));
        }
        out
    }

    /// Writes `made`'s disk as `disk`, [`LEN`] bytes and nearly all of them a hole, and its auxiliary storage
    /// as `aux`.
    pub fn write(disk: &Path, aux_storage: &Path, made: &Made) {
        let table = Table::layout(LEN).unwrap();
        let f = std::fs::File::create(disk).unwrap();
        crate::sys::set_len(&f, LEN).unwrap();
        table.write(&mut &f).unwrap();
        let group = Uuid::from_u128(0xbf30_4653);
        let nonces = Nvram {
            policy_nonces: [1, 2, 3, 4, 5, 6, 7].map(|n| [n; 16]),
            container: table.main().guid,
            group,
        };
        let mut a = aux::vz_header();
        a.extend(aux::trimmed(&nonces, b"a ticket of the tests' own").unwrap());
        std::fs::write(aux_storage, a).unwrap();

        let g = pipeline::upper(group);
        let (theirs, ..) = guest_chain();
        let signer = policy::Signer::new(key(3), &[&theirs.intermediate, &theirs.leaf]).unwrap();
        // The first is the one NVRAM names.
        let policies = (0..made.policies).flat_map(|n| {
            let binding = policy::Binding {
                ecid: made.ecid,
                local_nonce: [2 + n; 16],
                ..policy::testkit::binding()
            };
            [policy::Kind::MacOs, policy::Kind::Recovery].map(|kind| {
                let name = policy::file_name(&binding.local_nonce, kind);
                let path = format!("{g}/LocalPolicy/{name}");
                (path, binding.sign(kind, &signer))
            })
        });
        let vol = |name, role, files| Vol {
            name,
            role,
            group: match role {
                apfs::ROLE_PREBOOT => [0; 16],
                _ => *group.as_bytes(),
            },
            system: role == apfs::ROLE_SYSTEM,
            items: tree(files),
        };
        let isc = vec![vol("iSCPreboot", apfs::ROLE_PREBOOT, policies.collect())];

        let mut version = plist::Dictionary::new();
        version.insert("ProductVersion".into(), made.version.into());
        version.insert("ProductBuildVersion".into(), "25G83".into());
        let mut xml = Vec::new();
        plist::Value::Dictionary(version)
            .to_writer_xml(&mut xml)
            .unwrap();
        let [kext, class] = DISPLAY;
        let code = made.display.map(|size| class_code(class, size));
        let kernel = kernelcache::testkit::fileset(&[
            ("com.apple.kernel", b"the kernel"),
            (kext, &code.unwrap_or_default()),
        ]);
        let kernel = img4::stitch_img4(&img4::encode_im4p(b"krnl", "1", &kernel), &img4::seq(&[]));
        let mut main = vec![
            vol(
                "Macintosh HD",
                apfs::ROLE_SYSTEM,
                vec![(VERSION.to_owned(), xml)],
            ),
            vol(
                "Preboot",
                apfs::ROLE_PREBOOT,
                vec![
                    (format!("{g}/boot/active"), b"AB12".to_vec()),
                    (format!("{g}/boot/AB12/{}", crate::plan::KERNEL), kernel),
                ],
            ),
        ];
        if made.started {
            let mut card = plist::Dictionary::new();
            card.insert("BSD Name".into(), "en0".into());
            card.insert("IOBuiltin".into(), true.into());
            let mac = made.mac.map(|m| plist::Value::Data(m.to_vec()));
            if let Some(mac) = mac {
                card.insert("IOMACAddress".into(), mac);
            }
            let mut other = card.clone();
            other.insert("IOBuiltin".into(), false.into());
            other.insert("IOMACAddress".into(), plist::Value::Data(vec![2; 6]));
            let mut cards = plist::Dictionary::new();
            let list = [other, card].map(plist::Value::Dictionary).to_vec();
            cards.insert("Interfaces".into(), plist::Value::Array(list));
            let mut xml = Vec::new();
            plist::Value::Dictionary(cards)
                .to_writer_xml(&mut xml)
                .unwrap();
            let cards = vec![(CARDS.to_owned(), xml)];
            main.push(vol("Data", apfs::ROLE_DATA, cards));
        }
        for (part, vols) in [(table.isc(), isc), (table.main(), main)] {
            write_container_at(disk, part.offset(), part.len(), vols);
        }
    }

    /// Leaves `disk` as a running macOS does: the superblock in block 0 is an older one than the
    /// newest checkpoint's.
    pub fn run(disk: &Path) {
        let at = Table::layout(LEN).unwrap().main().offset();
        change(disk, at, |b| b[16] -= 1);
    }

    /// Leaves the Data volume of `disk` encrypted, as FileVault does.
    pub fn encrypt(disk: &Path) {
        let at = Table::layout(LEN).unwrap().main().offset();
        let file = std::fs::File::open(disk).unwrap();
        let mut b = [0; 4096];
        let block = (0..1 << 16).map(|n| at + n * 4096).find(|at| {
            file.read_exact_at(*at, &mut b).unwrap();
            b[32..36] == *b"APSB" && b[apfs::VOLNAME..].starts_with(b"Data\0")
        });
        change(disk, block.unwrap(), |b| {
            b[apfs::FS_FLAGS..apfs::FS_FLAGS + 8].fill(0);
        });
    }

    /// Changes `disk`'s APFS block at `at`, and its checksum with it.
    fn change(disk: &Path, at: u64, f: impl FnOnce(&mut [u8])) {
        let mut b = vec![0; 4096];
        let file = std::fs::File::open(disk).unwrap();
        file.read_exact_at(at, &mut b).unwrap();
        f(&mut b);
        reims_apfs::fletcher::seal(&mut b);
        write_at(disk, at, &b);
    }
}

#[cfg(test)]
mod tests {
    use super::testkit::*;
    use super::*;
    use crate::pipeline::testkit::write_at;
    use std::path::{Path, PathBuf};

    /// A made-up VM's folder, removed when the test ends.
    struct Vm(PathBuf);

    impl Vm {
        fn new(made: &Made) -> Self {
            let d = std::env::temp_dir().join(format!("reims-restore-import-{}", Uuid::new_v4()));
            std::fs::create_dir(&d).unwrap();
            let vm = Vm(d);
            write(&vm.disk(), &vm.aux(), made);
            vm
        }

        fn disk(&self) -> PathBuf {
            self.0.join("disk.img")
        }

        fn aux(&self) -> PathBuf {
            self.0.join("aux.img")
        }

        fn check(&self, ecid: u64) -> Result<Found> {
            let disk: Arc<dyn ReadAt> = Arc::new(std::fs::File::open(self.disk()).unwrap());
            check(&disk, &std::fs::read(self.aux()).unwrap(), ecid)
        }

        /// What the VM is refused for.
        fn refused(&self) -> String {
            format!("{:#}", self.check(ECID).unwrap_err())
        }
    }

    impl Drop for Vm {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn holds(text: &str, part: &str) {
        assert!(text.contains(part), "{text:?} doesn't say {part:?}");
    }

    /// A VM that was shut down is taken with the ECID it has, and with no other: its LocalPolicy is
    /// for that one, and named by its NVRAM.
    #[test]
    fn a_vm_of_the_frameworks_is_taken_with_its_own_parts() {
        let vm = Vm::new(&Made::default());
        let found = vm.check(ECID).unwrap();
        assert_eq!((&*found.version, &*found.build), ("26.6.2", "25G83"));
        assert_eq!(found.note, None);
        assert_eq!(found.mac.as_deref(), Some("5a:94:ef:0a:0b:0c"));
        let other = format!("{:#}", vm.check(ECID + 1).unwrap_err());
        holds(&other, "its disk and its machine identifier don't belong");
        assert!(!other.contains(&ECID.to_string()), "{other}");
        // Another VM's NVRAM names another policy.
        let nonces = aux::Nvram {
            policy_nonces: [[9; 16]; 7],
            container: Uuid::nil(),
            group: Uuid::nil(),
        };
        let mut a = aux::vz_header();
        a.extend(aux::trimmed(&nonces, b"a ticket").unwrap());
        std::fs::write(vm.aux(), &a).unwrap();
        holds(
            &vm.refused(),
            "its disk and its auxiliary storage don't belong",
        );
        for other in [&a[..a.len() / 2], &a[aux::HEADER_LEN..], b""] {
            std::fs::write(vm.aux(), other).unwrap();
            holds(&vm.refused(), "its auxiliary storage isn't one that");
        }
    }

    /// A running macOS, or one that ended with its VM, is refused, and so is an encrypted one.
    #[test]
    fn a_running_or_encrypted_macos_is_refused() {
        let vm = Vm::new(&Made::default());
        encrypt(&vm.disk());
        holds(&vm.refused(), "FileVault");
        run(&vm.disk());
        holds(&vm.refused(), "is running, or was not shut down");
    }

    /// A macOS that was never started, is too old, whose update isn't finished, or whose display
    /// the guest's driver doesn't draw to is refused, the last with those that work.
    #[test]
    fn a_macos_that_would_not_start_here_is_refused() {
        let refused = |made| Vm::new(&made).refused();
        let made = Made::default;
        holds(
            &refused(Made {
                started: false,
                ..made()
            }),
            "was never started",
        );
        let old = Made {
            version: "13.6.1",
            ..made()
        };
        holds(&refused(old), "it has macOS 13.6.1");
        for policies in [0, 2] {
            holds(
                &refused(Made { policies, ..made() }),
                "no single startup policy",
            );
        }
        let unknown = Made {
            version: "26.9.9",
            display: Some(0x7777),
            ..made()
        };
        let unknown = refused(unknown);
        holds(&unknown, "macOS 26.9.9 isn't supported yet");
        holds(&unknown, &releases::entries()[0].version);
        // A kernel that doesn't say its display class is known by its version.
        let silent = Made {
            version: "99.1",
            display: None,
            ..made()
        };
        holds(&refused(silent), "macOS 99.1 is newer than");
    }

    /// A disk whose macOS names no address, or one no card has, is taken without one.
    #[test]
    fn an_address_no_card_has_is_none() {
        for mac in [
            None,
            Some([0; 6]),
            Some([0x01, 0, 0x5e, 1, 2, 3]),
            Some([0xff; 6]),
        ] {
            let made = Made {
                mac,
                ..Made::default()
            };
            assert_eq!(Vm::new(&made).check(ECID).unwrap().mac, None, "{mac:?}");
        }
    }

    /// The display class decides, not the table of releases Apple serves: 26.7.5 is in none.
    #[test]
    fn a_release_without_an_ipsw_is_known_by_its_kernel() {
        let made = Made {
            version: "26.7.5",
            ..Made::default()
        };
        assert_eq!(Vm::new(&made).check(ECID).unwrap().note, None);
    }

    /// Something else than a disk with macOS for Apple silicon is no error in reading it.
    #[test]
    fn a_disk_without_apple_silicons_partitions_has_no_macos() {
        let vm = Vm::new(&Made::default());
        let has = |disk: &Path| has_macos(&std::fs::File::open(disk).unwrap());
        assert!(has(&vm.disk()));
        // The table's own header and its copy at the disk's end.
        write_at(&vm.disk(), 512, &[0; 512]);
        write_at(&vm.disk(), LEN - 512, &[0; 512]);
        assert!(!has(&vm.disk()));
        holds(&vm.refused(), NO_MACOS);
        std::fs::write(vm.disk(), b"no disk").unwrap();
        assert!(!has(&vm.disk()));
    }

    #[test]
    fn a_machine_identifier_gives_its_ecid() {
        assert_eq!(ecid(&identifier(ECID)).unwrap(), ECID);
        for other in [&b""[..], b"text", &identifier(7)[..20]] {
            let e = format!("{:#}", ecid(other).unwrap_err());
            assert_eq!(e, "its machine identifier can't be read");
        }
    }
}
