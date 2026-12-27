//! A VM's own kernel patches, Ambrosia's configuration bundle beside its disks
//! ([`crate::pipeline::CONFIG`]): made of the kernel a restore reads from its IPSW, and made again from
//! the VM's disk where the file is gone.
//!
//! The patches swap the guest's LocalPolicy anchors for the project's ([`anchors`]) and refuse its
//! policy nonce updates ([`policy_nonce`]). A macOS whose LocalPolicy the project's keys signed
//! panics without them, before it mounts its disk, and starts again without end. What they are made
//! of is on the VM's disk: the kernel collection it boots, on Preboot, and the certificates that
//! signed its LocalPolicy, in the policy itself.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use reims_apfs::ondisk::rec;
use reims_apfs::source::ReadAt;
use reims_apfs::{Container, Volume, fs};
use uuid::Uuid;

use crate::pipeline::{isc_preboot, isc_range, upper};
use crate::upgrade::{path_of, preboot};
use crate::{anchors, img4, kernelcache, policy, policy_nonce};

/// The largest LocalPolicy read, in bytes: one is a few thousand.
const MAX_POLICY: u64 = 1 << 20;

/// The signer of the LocalPolicies of a VM that boots the kernel collection `im4p`, and the bundle
/// of the patches that kernel takes them with. The chain is made here, or, where `signed` has the
/// certificates of a policy already written, made around them ([`anchors::chain_again`]).
pub(crate) fn of_kernel(
    im4p: &[u8],
    signed: Option<[Vec<u8>; 2]>,
) -> Result<(policy::Signer, Vec<u8>)> {
    let kc = kernelcache::decompress(im4p)?;
    let fs = kernelcache::FileSet::parse(&kc)?;
    let guest = anchors::guest(&fs).context("find its LocalPolicy anchors")?;
    let refusal =
        policy_nonce::refusal(&fs).context("find its local policy nonce update's beginning")?;
    let keys = anchors::Keys::project();
    let chain = match signed {
        Some(signed) => anchors::chain_again(&guest, &keys, signed)?,
        None => anchors::chain(&guest, &keys)?,
    };
    let signer = policy::Signer::new(keys.leaf, &[&chain.intermediate, &chain.leaf])?;
    let config = anchors::config(&guest, &chain, &refusal);
    Ok((signer, anchors::config_bundle(&config)?))
}

/// Whether the macOS on `disk`, a VM's disk as its guest reads it, boots with a LocalPolicy the project's keys signed,
/// as a restore's does, and so needs its own patches. The macOS of a restore by
/// Virtualization.framework has one of Apple's keys.
///
/// # Errors
///
/// The disk doesn't read as an arm64 VM's.
pub fn needed(disk: Arc<dyn ReadAt>) -> Result<bool> {
    Ok(signed(disk)?.is_some())
}

/// The certificates of the LocalPolicy on `disk` that the project's keys signed:
/// the first of the iBoot system container's iSCPreboot that has them, as a restore signs all of
/// its own with the same ones. `None` where none has.
fn signed(disk: Arc<dyn ReadAt>) -> Result<Option<[Vec<u8>; 2]>> {
    let (at, len) = isc_range(&disk)?;
    let c = Container::open(disk, at, len).context("open the iBoot system container")?;
    let keys = anchors::Keys::project();
    let policies = policies(&isc_preboot(&c)?)?;
    Ok((policies.iter()).find_map(|(_, policy)| anchors::signed_with(policy, &keys)))
}

/// Every LocalPolicy in iSCPreboot, `v`: its path from the volume's root, and its bytes.
pub(crate) fn policies(v: &Volume<'_>) -> Result<Vec<(String, Vec<u8>)>> {
    let mut inodes = BTreeMap::new();
    for (k, r) in v.fs_tree_records().context("read iSCPreboot")? {
        let (id, t) = fs::key_header(&k);
        if t == rec::INODE {
            let i = fs::Inode::parse(&r).with_context(|| format!("read inode {id}"))?;
            inodes.insert(id, i);
        }
    }
    let mut out = Vec::new();
    for (id, inode) in &inodes {
        let Some(path) = path_of(&inodes, *id) else {
            continue;
        };
        let small = inode.dstream().is_some_and(|d| d.size <= MAX_POLICY);
        if path.contains("/LocalPolicy/") && !inode.is_dir() && small {
            let policy = v.read_file(&path).with_context(|| format!("read {path}"))?;
            out.push((path, policy));
        }
    }
    Ok(out)
}

/// The bundle of the macOS on `disk`, a VM's disk as its guest reads it, made again: the patches
/// the restore or upgrade that put it there wrote, but for the root, another certificate of the
/// same key.
///
/// # Errors
///
/// The project's keys signed no LocalPolicy there, the disk's Preboot volume or the kernel
/// collection on it doesn't read, or the kernel isn't one the patches are made for.
pub fn again(disk: Arc<dyn ReadAt>) -> Result<Vec<u8>> {
    let signed =
        signed(disk.clone())?.context("its LocalPolicy is not signed with the project's keys")?;
    let c = reims_apfs::open(disk).context("open the disk's main container")?;
    let system = c.system_volume().context("find the System volume")?;
    let g = upper(Uuid::from_bytes(system.sb.volume_group_id));
    let volumes = c.volumes().context("read the main container's volumes")?;
    let kernel = kernel(preboot(&volumes)?, &g).context("read the kernel on Preboot")?;
    let (im4p, _) = img4::split_img4(&kernel)?;
    of_kernel(im4p, Some(signed))
        .map(|(_, bundle)| bundle)
        .context("make the patches of the kernel on Preboot")
}

/// The kernel collection that volume group `g` boots, personalized, from `preboot`: Ambrosia's own
/// way to it.
pub(crate) fn kernel(preboot: &Volume<'_>, g: &str) -> Result<Vec<u8>> {
    let active = preboot.read_file(&format!("{g}/boot/active"))?;
    let name = std::str::from_utf8(&active)?.trim_end_matches(['\0', '\n']);
    ensure!(
        !name.is_empty() && name.bytes().all(|b| b.is_ascii_hexdigit()),
        "boot/active names no boot directory"
    );
    let path = format!("{g}/boot/{name}/{}", crate::plan::KERNEL);
    Ok(preboot.read_file(&path)?)
}

/// A restored macOS of the tests' own.
#[cfg(any(test, feature = "testkit"))]
pub mod testkit {
    use super::*;
    use crate::anchors::testkit::guest_chain;
    use crate::anchors::{APPLE_IMAGE4, BOOT_POLICY};
    use crate::gpt::Table;
    use crate::kernelcache::testkit::fileset;
    use crate::pipeline::testkit::{Vol, write_container_at};
    use crate::policy_nonce::testkit::{begin, words};
    use reims_apfs::ondisk::apfs;
    use std::path::Path;

    /// A kernel collection's IM4P with all the patches are made of, as an IPSW holds one.
    pub fn kernel_im4p() -> Vec<u8> {
        let (g, ..) = guest_chain();
        let mut bp = words(&begin(8, 19, 3));
        for part in [&g.root, &g.intermediate, &g.leaf, &vec![0x5a; 84], &g.point] {
            bp.extend_from_slice(part);
        }
        let kc = fileset(&[
            ("com.apple.kernel", b"the kernel"),
            (BOOT_POLICY, &bp),
            (APPLE_IMAGE4, &g.root),
        ]);
        img4::encode_im4p(b"krnl", "1", &kc)
    }

    /// Writes onto the disk `disk` of table `t` the two containers of a restored macOS in volume
    /// group `group` that has made its Data volume: its LocalPolicy, signed with the project's keys
    /// where `ours`, else with others, and the kernel it boots. Returns the bundle its restore wrote.
    pub fn write(disk: &Path, t: &Table, group: Uuid, ours: bool) -> Vec<u8> {
        let (g, h) = (upper(group), "AB12");
        let im4p = kernel_im4p();
        let (signer, bundle) = of_kernel(&im4p, None).unwrap();
        let (theirs, ..) = guest_chain();
        let signer = match ours {
            true => signer,
            false => {
                let key = crate::anchors::testkit::key(3);
                policy::Signer::new(key, &[&theirs.intermediate, &theirs.leaf]).unwrap()
            }
        };
        let signed = crate::policy::testkit::binding().sign(policy::Kind::MacOs, &signer);
        let dirs = |path: &str| {
            let mut at = 0;
            let mut out = Vec::new();
            while let Some(n) = path[at..].find('/') {
                at += n;
                out.push((path[..at].to_owned(), None));
                at += 1;
            }
            out
        };
        let mut policy = dirs(&format!("{g}/LocalPolicy/"));
        policy.push((format!("{g}/LocalPolicy/00.img4"), Some(signed)));
        let kernel = format!("{g}/boot/{h}/{}", crate::plan::KERNEL);
        let mut boot = dirs(&kernel);
        boot.push((format!("{g}/boot/active"), Some(h.into())));
        boot.push((kernel, Some(img4::stitch_img4(&im4p, &img4::seq(&[])))));
        let vol = |name, role, group: Uuid, items| Vol {
            name,
            role,
            group: *group.as_bytes(),
            system: role == apfs::ROLE_SYSTEM,
            items,
        };
        let isc = vec![vol("iSCPreboot", apfs::ROLE_PREBOOT, Uuid::nil(), policy)];
        let main = vec![
            vol("Macintosh HD", apfs::ROLE_SYSTEM, group, Vec::new()),
            vol("Preboot", apfs::ROLE_PREBOOT, Uuid::nil(), boot),
            vol("Macintosh HD - Data", apfs::ROLE_DATA, group, Vec::new()),
        ];
        for (part, vols) in [(t.isc(), isc), (t.main(), main)] {
            write_container_at(disk, part.offset(), part.len(), vols);
        }
        bundle
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{DISK, testkit as restored};

    /// A restored macOS's disk tells that it needs its patches, and gives back those the restore
    /// wrote, each as it was but for the root's, whose certificate is another of the same key. One
    /// whose policy another key signed, as Virtualization.framework's restore leaves it, needs
    /// none, and a file that is no disk is an error.
    #[test]
    fn a_restored_macos_gives_its_patches_back() {
        let d = std::env::temp_dir().join(format!("reims-restore-patches-{}", Uuid::new_v4()));
        std::fs::create_dir(&d).unwrap();
        let (t, n, _) = restored::restore_for_eacs(&d);
        let disk = d.join(DISK);
        let read = || std::sync::Arc::new(std::fs::File::open(&disk).unwrap());
        let wrote = patches(&testkit::write(&disk, &t, n.group, true));
        assert!(needed(read()).unwrap());
        let made = patches(&again(read()).unwrap());
        assert_eq!((made.len(), wrote.len()), (6, 6));
        // The intermediate, the leaf and its key, then the root in two kexts, then the refusal.
        for (i, (m, w)) in made.iter().zip(&wrote).enumerate() {
            let (find, replace) = (&m["Find"], &m["Replace"]);
            assert_eq!((find, &m["Identifier"]), (&w["Find"], &w["Identifier"]));
            assert_eq!(replace == &w["Replace"], ![3, 4].contains(&i), "patch {i}");
        }
        assert_eq!(made[3]["Replace"], made[4]["Replace"]);
        testkit::write(&disk, &t, n.group, false);
        assert!(!needed(read()).unwrap());
        assert!(again(read()).is_err());
        std::fs::write(&disk, b"no disk").unwrap();
        assert!(needed(read()).is_err() && again(read()).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The `Kernel > Patch` entries of `bundle`.
    fn patches(bundle: &[u8]) -> Vec<plist::Dictionary> {
        let at = |b: &[u8], what: &[u8]| b.windows(what.len()).position(|w| w == what).unwrap();
        let end = at(bundle, b"</plist>") + b"</plist>".len();
        let xml = &bundle[at(bundle, b"<?xml")..end];
        let config = plist::Value::from_reader(std::io::Cursor::new(xml)).unwrap();
        let kernel = config.as_dictionary().unwrap()["Kernel"].as_dictionary();
        let list = kernel.unwrap()["Patch"].as_array().unwrap();
        list.iter()
            .map(|p| p.as_dictionary().unwrap().clone())
            .collect()
    }
}
