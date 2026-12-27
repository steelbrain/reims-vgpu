//! A new x86-64 VM's disk, a qcow2 image that a macOS installer installs onto as it is: it comes as
//! macOS leaves a disk it has just erased, with an EFI system partition and an empty APFS volume
//! ([`reims_restore::erased`]), so that nobody has to find it in Disk Utility and erase it first.
//!
//! The image is written here, as qemu-img would write a disk only what macOS puts there was
//! written to: under a hundred clusters of 64 KiB for a disk of 128 GiB. It needs neither the
//! disk's length in a raw file on the way, which a file system without holes would have to have,
//! nor a program beside reims-ctl.

use crate::outbox::fat;
use anyhow::{Context, Result};
use reims_restore::sys::{steps, synced};
use std::collections::BTreeMap;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

/// qemu-img's own cluster size, 64 KiB, and refcounts of 16 bits.
const CLUSTER_BITS: u32 = 16;
const CLUSTER: usize = 1 << CLUSTER_BITS;
const REFCOUNT_ORDER: u32 = 4;
/// The refcounts of a block of them, and the entries of an L1 or L2 table's cluster.
const REFCOUNTS: usize = CLUSTER / 2;
const ENTRIES: usize = CLUSTER / 8;
/// An L1 or L2 entry's flag: what it points to is the image's alone.
const COPIED: u64 = 1 << 63;

/// The largest disk QEMU opens an image of such clusters of, 2 PiB: its L1 table has at most 32 MiB
/// (QEMU's block/qcow2.h, QCOW_MAX_L1_SIZE).
pub const LARGEST: u64 = (32 << 20) / 8 * (CLUSTER * ENTRIES) as u64;

/// Makes the new file `path`, a qcow2 image of a disk of `size` bytes, ready for a macOS
/// installer, or empty where it is of no size it can be made ready in
/// ([`reims_restore::erased::SIZES`]).
pub fn make(path: &Path, size: u64) -> Result<()> {
    let mut disk = Holes::default();
    if reims_restore::erased::SIZES.contains(&size) {
        let efi = reims_restore::erased::write(&mut disk, size)?;
        let mut id = [0; 4];
        getrandom::fill(&mut id).expect("the OS's random source");
        for (sector, what) in fat::EFI.empty("EFI", u32::from_le_bytes(id)) {
            disk.seek(SeekFrom::Start(efi.offset() + u64::from(sector) * 512))?;
            disk.write_all(&what)?;
        }
    }
    let write = || -> std::io::Result<()> {
        let mut f = steps::create_new(path)?;
        f.write_all(&qcow2(&disk.clusters, size))?;
        synced(&f)
    };
    write().with_context(|| format!("write {}", path.display()))
}

/// A disk being written: the clusters written to, by number, the rest zeros.
#[derive(Default)]
struct Holes {
    at: u64,
    clusters: BTreeMap<u64, Vec<u8>>,
}

impl Write for Holes {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        let (n, from) = (self.at / CLUSTER as u64, self.at as usize % CLUSTER);
        let len = b.len().min(CLUSTER - from);
        // Zeros where nothing is yet are nothing to keep.
        if self.clusters.contains_key(&n) || b[..len].iter().any(|b| *b != 0) {
            let cluster = self.clusters.entry(n).or_insert_with(|| vec![0; CLUSTER]);
            cluster[from..from + len].copy_from_slice(&b[..len]);
        }
        self.at += len as u64;
        Ok(len)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Seek for Holes {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        match to {
            SeekFrom::Start(at) => self.at = at,
            _ => return Err(std::io::ErrorKind::Unsupported.into()),
        }
        Ok(self.at)
    }
}

/// The qcow2 image (QEMU's docs/interop/qcow2.txt, version 3) of a disk of `size` bytes that holds
/// `data` and zeros: its header, its refcounts, its L1 table, its L2 tables, then the data.
fn qcow2(data: &BTreeMap<u64, Vec<u8>>, size: u64) -> Vec<u8> {
    let mut tables: Vec<u64> = data.keys().map(|n| n / ENTRIES as u64).collect();
    tables.dedup();
    let l1_entries = size.div_ceil((CLUSTER * ENTRIES) as u64) as usize;
    let l1_clusters = l1_entries.div_ceil(ENTRIES);
    // The refcount blocks count themselves, and one cluster of table points to all of them.
    let others = 2 + l1_clusters + tables.len() + data.len();
    let blocks = others.div_ceil(REFCOUNTS - 1);
    let l1 = 2 + blocks;
    let l2 = l1 + l1_clusters;
    let first = l2 + tables.len();
    let at = |cluster: usize| (cluster * CLUSTER) as u64;

    let mut image = vec![0; (others + blocks) * CLUSTER];
    let mut put = |at: usize, what: &[u8]| image[at..at + what.len()].copy_from_slice(what);
    put(0, b"QFI\xfb");
    put(4, &3u32.to_be_bytes());
    put(20, &CLUSTER_BITS.to_be_bytes());
    put(24, &size.to_be_bytes());
    put(36, &(l1_entries as u32).to_be_bytes());
    put(40, &at(l1).to_be_bytes());
    put(48, &at(1).to_be_bytes());
    put(56, &1u32.to_be_bytes());
    put(96, &REFCOUNT_ORDER.to_be_bytes());
    // The header's length; the zeros after it end its list of extensions.
    put(100, &104u32.to_be_bytes());
    for b in 0..blocks {
        put(CLUSTER + b * 8, &at(2 + b).to_be_bytes());
    }
    for c in 0..others + blocks {
        put(2 * CLUSTER + c * 2, &1u16.to_be_bytes());
    }
    for (i, t) in tables.iter().enumerate() {
        let entry = at(l2 + i) | COPIED;
        put(l1 * CLUSTER + *t as usize * 8, &entry.to_be_bytes());
    }
    for (i, (n, bytes)) in data.iter().enumerate() {
        let table = tables.partition_point(|t| *t < n / ENTRIES as u64);
        let entry = at(first + i) | COPIED;
        let slot = (l2 + table) * CLUSTER + (n % ENTRIES as u64) as usize * 8;
        put(slot, &entry.to_be_bytes());
        put((first + i) * CLUSTER, bytes);
    }
    image
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opencore::Disk;
    use crate::vm::ImageFormat;
    use reims_apfs::Container;
    use reims_apfs::ondisk::{apfs, part};
    use std::sync::Arc;

    /// What a new disk holds, read back from its image: the EFI system partition and an APFS
    /// container over the rest, with one empty volume for a macOS of any release.
    #[test]
    fn a_new_disk_is_ready_for_a_macos_installer() {
        let env = crate::testenv::Env::new("new-disk");
        // The smallest, the default, and the largest.
        for gib in [1, 128, 2835] {
            let path = env.root.join(format!("{gib}.qcow2"));
            make(&path, gib << 30).unwrap();
            assert_eq!(
                ImageFormat::Qcow2.guest_bytes(&path).unwrap(),
                gib << 30,
                "{gib}"
            );
            let disk = Arc::new(Disk::open(&path, ImageFormat::Qcow2).unwrap());
            let table = reims_apfs::gpt::read(disk.as_ref()).unwrap();
            let kinds: Vec<_> = table.partitions.iter().map(|p| p.type_guid).collect();
            assert_eq!(kinds, [part::EFI_SYSTEM, part::APFS]);
            // OpenCore's reader reads the EFI system partition as FAT32.
            let boot = "EFI/BOOT/BOOTx64.efi";
            assert_eq!(
                crate::opencore::read_file(&path, ImageFormat::Qcow2, boot).unwrap(),
                None
            );
            let (start, len) = table.partitions[1].byte_range(table.sector_size);
            let c = Container::open(disk.clone(), start, len).unwrap();
            let volumes = c.volumes().unwrap();
            assert_eq!(volumes.len(), 1);
            let v = &volumes[0];
            assert_eq!((v.name(), v.role()), ("Macintosh HD", apfs::ROLE_NONE));
            assert_ne!(v.sb.fs_flags & apfs::FS_UNENCRYPTED, 0);
            assert_eq!(v.sb.incompat, apfs::INCOMPAT_CASE_INSENSITIVE);
            assert!(
                crate::macos::on_disk(&path, ImageFormat::Qcow2)
                    .unwrap()
                    .is_empty()
            );
            let clusters = path.metadata().unwrap().len() / CLUSTER as u64;
            assert!(clusters < 2000, "{gib}: {clusters} clusters");
        }
    }

    /// One too small or too large to be made ready is empty, and none is made over a file that is
    /// there.
    #[test]
    fn a_disk_of_another_size_is_empty_and_no_file_is_written_over() {
        let env = crate::testenv::Env::new("new-disk-empty");
        for mib in [64, 5000 << 10] {
            let path = env.root.join(format!("{mib}.qcow2"));
            make(&path, mib << 20).unwrap();
            assert_eq!(ImageFormat::Qcow2.guest_bytes(&path).unwrap(), mib << 20);
            let disk = Disk::open(&path, ImageFormat::Qcow2).unwrap();
            assert!(reims_apfs::gpt::read(&disk).is_err());
            assert!(make(&path, mib << 20).is_err());
        }
    }

    /// QEMU's own check of the image finds nothing wrong.
    #[test]
    fn qemu_img_finds_nothing_wrong_with_a_new_disk() {
        let env = crate::testenv::Env::new("new-disk-check");
        let test = "qemu_img_finds_nothing_wrong_with_a_new_disk";
        let Some(img) = crate::testenv::qemu_img_for(&env, test) else {
            return;
        };
        // The last has an L1 table over a cluster long, and nothing on it.
        for gib in [1, 128, 2835, 5000] {
            let path = env.root.join(format!("{gib}.qcow2"));
            make(&path, gib << 30).unwrap();
            let args = ["check", "-q", "-f", "qcow2"].map(std::ffi::OsStr::new);
            crate::testenv::run_qemu_img(&img, &[&args[..], &[path.as_os_str()]].concat());
        }
    }
}
