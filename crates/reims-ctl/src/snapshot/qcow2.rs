//! What reims-ctl reads of a qcow2 image's internal snapshots (QEMU's docs/interop/qcow2.txt):
//! each one's name, and the space it alone holds, which deleting it frees.
//!
//! An image refers to a cluster from its own L1 table and from each snapshot's: a snapshot made
//! by `qemu-img snapshot -c` adds one to the refcount of every L2 table and data cluster the
//! image's L1 table reaches (qcow2-refcount.c, `qcow2_update_snapshot_refcount`), and a write
//! after it copies what it changes. So a cluster a snapshot's L1 table reaches whose refcount is
//! 1 is that snapshot's alone, and an L2 table with a refcount above 1 is shared, as every data
//! cluster in it then is. What a snapshot holds is its L1 table's clusters, and the L2 tables
//! and data clusters it reaches with a refcount of 1. A compressed cluster, which qemu-img
//! writes only when asked to, is counted as held by none.
//!
//! The names are read of an image of any layout ([`names`]): what a snapshot may be deleted or gone
//! back to by is decided from them, and qemu-img does both on every image it snapshots. The space
//! is counted only in the images qemu-img makes unless told otherwise: no external data file, no
//! extended L2 entries, and refcounts of 8 to 64 bits; another is refused. An image over a backing file reads as any
//! other: its snapshots' table, their L1 tables and every cluster they count are in its own file,
//! and a cluster it never wrote, read from the backing file, is in no L2 entry, so held by none.

use crate::os::FileExt;
use anyhow::{Context, Result, ensure};
use std::collections::hash_map::Entry as Slot;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::Path;

/// Bits 9 to 55 of an L1 or L2 entry, or a refcount table entry: where the table or the cluster
/// is in the file.
const OFFSET: u64 = 0x00ff_ffff_ffff_fe00;

/// An L2 entry's flag for a compressed cluster.
const COMPRESSED: u64 = 1 << 62;

/// The most snapshots, and the longest name, an image may have (qcow2.h's QCOW_MAX_SNAPSHOTS,
/// and a name's 16-bit length).
const MOST_SNAPSHOTS: u32 = 65536;

/// An internal snapshot: its name (qemu-img's tag) and its L1 table.
pub struct Entry {
    pub name: String,
    l1_offset: u64,
    l1_size: u32,
}

/// The names of the internal snapshots of the qcow2 image at `path`, however it lays its clusters
/// out: only its header and its snapshot table are read, which every version and feature keeps
/// alike. None where no file is there, or it is no qcow2 image; an error where it is one and its
/// table can't be read.
pub fn names(path: &Path) -> Result<Vec<String>> {
    let file = match File::open(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        f => f.with_context(|| format!("open {}", path.display()))?,
    };
    let read = || -> Result<Vec<String>> {
        let mut h = [0u8; 72];
        if file.metadata()?.len() < h.len() as u64 {
            return Ok(Vec::new());
        }
        file.read_exact_at(&mut h, 0)?;
        if h[..4] != *b"QFI\xfb" {
            return Ok(Vec::new());
        }
        Ok(entries(&file, &h)?.into_iter().map(|e| e.name).collect())
    };
    read().with_context(|| format!("read the snapshots inside {}", path.display()))
}

/// Whether the image at `path` is a qcow2 image of version 3 or later that holds internal
/// snapshots and no compressed cluster, in the disk itself or in a snapshot. It reads every L2
/// table, one cluster for each 512 MiB of a disk of 64 KiB clusters, those the disk and its
/// snapshots share once; and only the header of an image without snapshots.
pub fn snapshots_and_no_compressed(path: &Path) -> Result<bool> {
    let file = File::open(path)?;
    let mut h = [0u8; 104];
    if file.metadata()?.len() < h.len() as u64 {
        return Ok(false);
    }
    file.read_exact_at(&mut h, 0)?;
    let features = be64(&h, 72);
    if h[..4] != *b"QFI\xfb" || be32(&h, 4) < 3 || be32(&h, 60) == 0 || features & 1 << 2 != 0 {
        return Ok(false);
    }
    let cluster_bits = be32(&h, 20);
    ensure!(
        (9..=21).contains(&cluster_bits),
        "qcow2 clusters of 2^{cluster_bits} bytes"
    );
    // With extended L2 entries (bit 4) each entry is followed by a word of its subclusters.
    let step = if features & 1 << 4 != 0 { 2 } else { 1 };
    let mut l1s = vec![(be64(&h, 40), be32(&h, 36))];
    l1s.extend(entries(&file, &h)?.iter().map(|s| (s.l1_offset, s.l1_size)));
    let mut read = HashSet::new();
    let mut l2 = vec![0u8; 1 << cluster_bits];
    for (at, entries) in l1s {
        let bytes = u64::from(entries) * 8;
        ensure!(bytes <= 1 << 30, "an L1 table of {bytes} bytes");
        let mut l1 = vec![0u8; bytes as usize];
        file.read_exact_at(&mut l1, at)?;
        for e in l1.as_chunks::<8>().0 {
            let table = u64::from_be_bytes(*e) & OFFSET;
            if table == 0 || !read.insert(table) {
                continue;
            }
            file.read_exact_at(&mut l2, table)?;
            let mut words = l2.as_chunks::<8>().0.iter().step_by(step);
            if words.any(|e| u64::from_be_bytes(*e) & COMPRESSED != 0) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// The snapshot table of the qcow2 image `file`, whose header starts with `h`.
fn entries(file: &File, h: &[u8]) -> Result<Vec<Entry>> {
    let count = be32(h, 60);
    ensure!(count <= MOST_SNAPSHOTS, "{count} snapshots");
    let mut entries = Vec::with_capacity(count as usize);
    let mut at = be64(h, 64);
    for _ in 0..count {
        let mut e = [0u8; 40];
        file.read_exact_at(&mut e, at)?;
        let extra = u64::from(be32(&e, 36));
        let (id_len, name_len) = (u64::from(be16(&e, 12)), u64::from(be16(&e, 14)));
        ensure!(
            extra <= 1 << 20,
            "a snapshot with {extra} bytes of extra data"
        );
        let mut name = vec![0u8; name_len as usize];
        file.read_exact_at(&mut name, at + 40 + extra + id_len)?;
        entries.push(Entry {
            name: String::from_utf8_lossy(&name).into_owned(),
            l1_offset: be64(&e, 0),
            l1_size: be32(&e, 8),
        });
        at += (40 + extra + id_len + name_len).next_multiple_of(8);
    }
    Ok(entries)
}

pub struct Image {
    file: File,
    cluster_bits: u32,
    refcount_order: u32,
    refcount_table: Vec<u64>,
    pub snapshots: Vec<Entry>,
}

fn be32(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes(b[o..o + 4].try_into().unwrap())
}

fn be64(b: &[u8], o: usize) -> u64 {
    u64::from_be_bytes(b[o..o + 8].try_into().unwrap())
}

fn be16(b: &[u8], o: usize) -> u16 {
    u16::from_be_bytes(b[o..o + 2].try_into().unwrap())
}

impl Image {
    pub fn open(path: &Path) -> Result<Image> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        Image::of(file).with_context(|| format!("read {}", path.display()))
    }

    fn of(file: File) -> Result<Image> {
        let mut h = [0u8; 104];
        file.read_exact_at(&mut h[..72], 0)?;
        ensure!(h[..4] == *b"QFI\xfb", "not a qcow2 image");
        let version = be32(&h, 4);
        let cluster_bits = be32(&h, 20);
        ensure!(
            (9..=21).contains(&cluster_bits),
            "qcow2 clusters of 2^{cluster_bits} bytes"
        );
        let refcount_order = if version >= 3 {
            file.read_exact_at(&mut h[72..104], 72)?;
            // An external data file (bit 2) or extended L2 entries (bit 4) lay clusters out
            // otherwise.
            ensure!(
                be64(&h, 72) & (1 << 2 | 1 << 4) == 0,
                "a qcow2 image with an external data file or extended L2 entries"
            );
            be32(&h, 96)
        } else {
            4
        };
        ensure!(
            (3..=6).contains(&refcount_order),
            "a qcow2 image with refcounts of {} bits",
            1u64 << refcount_order.min(63)
        );
        let cluster = 1u64 << cluster_bits;
        let table_bytes = u64::from(be32(&h, 56)) * cluster;
        ensure!(
            table_bytes <= 1 << 30,
            "a refcount table of {table_bytes} bytes"
        );
        let mut table = vec![0u8; table_bytes as usize];
        file.read_exact_at(&mut table, be64(&h, 48))?;
        let refcount_table = (table.as_chunks::<8>().0.iter())
            .map(|e| u64::from_be_bytes(*e))
            .collect();
        let snapshots = entries(&file, &h)?;
        Ok(Image {
            file,
            cluster_bits,
            refcount_order,
            refcount_table,
            snapshots,
        })
    }

    /// The bytes the snapshot named `name` alone holds: what deleting it frees.
    pub fn held(&self, name: &str) -> Result<u64> {
        let s = self
            .snapshots
            .iter()
            .find(|s| s.name == name)
            .with_context(|| format!("no snapshot named {name}"))?;
        let cluster = 1u64 << self.cluster_bits;
        let l1_bytes = u64::from(s.l1_size) * 8;
        ensure!(l1_bytes <= 1 << 30, "an L1 table of {l1_bytes} bytes");
        let mut l1 = vec![0u8; l1_bytes as usize];
        self.file.read_exact_at(&mut l1, s.l1_offset)?;
        let mut refcounts = Refcounts {
            image: self,
            blocks: HashMap::new(),
        };
        let mut held = l1_bytes.div_ceil(cluster) * cluster;
        let mut l2 = vec![0u8; cluster as usize];
        for e in l1.as_chunks::<8>().0 {
            let table = u64::from_be_bytes(*e) & OFFSET;
            if table == 0 || refcounts.of(table)? != 1 {
                continue;
            }
            held += cluster;
            self.file.read_exact_at(&mut l2, table)?;
            for e in l2.as_chunks::<8>().0 {
                let e = u64::from_be_bytes(*e);
                if e & COMPRESSED != 0 || e & OFFSET == 0 {
                    continue;
                }
                if refcounts.of(e & OFFSET)? == 1 {
                    held += cluster;
                }
            }
        }
        Ok(held)
    }
}

/// The refcount blocks read so far, by their index in the refcount table.
struct Refcounts<'a> {
    image: &'a Image,
    blocks: HashMap<usize, Vec<u8>>,
}

impl Refcounts<'_> {
    /// The refcount of the cluster at `offset` in the file; 0 where no block counts it.
    fn of(&mut self, offset: u64) -> Result<u64> {
        let img = self.image;
        let cluster = 1u64 << img.cluster_bits;
        let bits = 1u64 << img.refcount_order;
        let per_block = cluster * 8 / bits;
        let index = offset >> img.cluster_bits;
        let block = (index / per_block) as usize;
        let Some(&at) = img.refcount_table.get(block) else {
            return Ok(0);
        };
        if at & OFFSET == 0 {
            return Ok(0);
        }
        let b = match self.blocks.entry(block) {
            Slot::Occupied(e) => e.into_mut(),
            Slot::Vacant(e) => {
                let mut b = vec![0u8; cluster as usize];
                img.file.read_exact_at(&mut b, at & OFFSET)?;
                e.insert(b)
            }
        };
        let bytes = (bits / 8) as usize;
        let at = (index % per_block) as usize * bytes;
        Ok(b[at..at + bytes]
            .iter()
            .fold(0u64, |v, &x| v << 8 | u64::from(x)))
    }
}
