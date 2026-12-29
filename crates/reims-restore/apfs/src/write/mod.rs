//! Writing APFS: building a container's structures block by block, from the file-system records
//! up, as a restore writes a guest's disk without any of Apple's tools.
//!
//! The pieces are built bottom-up. [`node`] serialises one B-tree node; [`records`] builds the
//! file-system records a volume holds. Higher layers — the volume's trees, the container's
//! space manager and object map, and the whole disk — are added as the writer grows.

pub mod fsbuild;
pub mod geometry;
pub mod node;
pub mod records;
pub mod sealed;
pub mod space;
pub mod tree;
pub mod volume;

use crate::ondisk::apfs;

/// A volume to place in a container: its name, identifier, role and group, its features, and
/// its file-system records (but file extents) and data streams, as [`fsbuild::build`] makes them
/// from a tree of files.
pub struct VolumeDef<'a> {
    pub name: &'a str,
    pub uuid: [u8; 16],
    pub role: u16,
    /// Whether it is a volume group's System volume, which carries the group feature.
    pub system: bool,
    /// The volume group's identifier, or zero.
    pub group: [u8; 16],
    pub records: Vec<(Vec<u8>, Vec<u8>)>,
    pub streams: Vec<volume::Stream>,
    pub counts: volume::Counts,
    pub next_obj_id: u64,
    /// A sealed volume's seal, in place of `records` and `streams`.
    pub seal: Option<sealed::Seal>,
}

impl<'a> VolumeDef<'a> {
    /// A volume holding the tree `built`.
    #[must_use]
    pub fn of(name: &'a str, uuid: [u8; 16], role: u16, built: fsbuild::Built) -> Self {
        Self {
            name,
            uuid,
            role,
            system: false,
            group: [0; 16],
            records: built.records,
            streams: built.streams,
            counts: built.counts,
            next_obj_id: built.next_obj_id,
            seal: None,
        }
    }

    /// A sealed system volume of `seal`, in volume group `group`.
    #[must_use]
    pub fn sealed(
        name: &'a str,
        uuid: [u8; 16],
        group: [u8; 16],
        counts: volume::Counts,
        seal: sealed::Seal,
    ) -> Self {
        Self {
            name,
            uuid,
            role: apfs::ROLE_SYSTEM,
            system: true,
            group,
            records: Vec::new(),
            streams: Vec::new(),
            counts,
            next_obj_id: seal.inum + 1,
            seal: Some(seal),
        }
    }
}

/// A formed container: the blocks of its structures (block, bytes), every other block zero or a
/// kept volume's, and for each volume the runs of blocks of each of its streams, where the caller
/// writes the stream's bytes in order (none for an empty one).
pub struct Formed {
    pub blocks: Vec<(u64, Vec<u8>)>,
    pub stream_blocks: Vec<Vec<Vec<tree::Run>>>,
}

/// Volumes of another container of the same size that a new one is formed around: not one of
/// their blocks is written, moved or read. [`crate::keep`] makes it from that container.
#[derive(Clone, Debug)]
pub struct Kept {
    /// The container's identifier, with which its keybag is wrapped.
    pub uuid: [u8; 16],
    /// The transaction the new container is written in, past every one of the old container's.
    pub xid: u64,
    /// The first virtual identifier the old container had not handed out.
    pub next_oid: u64,
    /// The volume slots the old container had room for, which its layout follows from.
    pub max_volumes: u64,
    /// The container's flags, and where its keybag is.
    pub flags: u64,
    pub keylocker: [u8; 16],
    pub volumes: Vec<KeptVolume>,
    /// Every block that must stay as it is.
    pub blocks: Vec<tree::Run>,
}

/// A kept volume: its slot, and its superblock's virtual identifier, transaction and block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeptVolume {
    pub slot: usize,
    pub oid: u64,
    pub xid: u64,
    pub paddr: u64,
}

/// The OS version a volume's meta-crypto state records, from a macOS build such as `23G93`: its
/// major number in the top byte, its letter in the next, its number in the low half (`23G93` is
/// `0x1747_005d`). A restore of macOS records the build it restores **[measured, 14.6.1: a
/// Virtualization.framework restore]**. `None` for a build not of that form.
pub fn key_os_version(build: &str) -> Option<u32> {
    let major_len = build.bytes().take_while(u8::is_ascii_digit).count();
    let letter = *build.as_bytes().get(major_len)?;
    if major_len == 0 || !letter.is_ascii_uppercase() {
        return None;
    }
    let rest = &build[major_len + 1..];
    let num_len = rest.bytes().take_while(u8::is_ascii_digit).count();
    if num_len == 0 {
        return None;
    }
    let major: u8 = build[..major_len].parse().ok()?;
    let num: u16 = rest[..num_len].parse().ok()?;
    Some(u32::from(major) << 24 | u32::from(letter) << 16 | u32::from(num))
}

/// A container of `block_count` 4 KiB blocks holding `volumes`, each placed past the container's
/// object map in the order given, and recording `t` (nanoseconds since 1970) as when each volume
/// was formatted and last changed, and `key_os_version` ([`key_os_version`]) as the OS version of
/// each volume's meta-crypto state. With `kept`, the volumes take the slots and the blocks the
/// kept ones leave, in order, and the container has `kept`'s identifier in `uuid`'s place.
///
/// # Errors
///
/// [`tree::TreeError`] when the volumes do not fit the container.
pub fn container(
    block_count: u64,
    uuid: [u8; 16],
    t: u64,
    key_os_version: u32,
    volumes: Vec<VolumeDef>,
    kept: Option<&Kept>,
) -> Result<Formed, tree::TreeError> {
    // A container is given at least as many volume slots as it holds, which sizes its checkpoint
    // areas; one geometry is shared by the scaffold and the volume placement.
    let max_volumes = kept.map_or_else(
        || geometry::volume_capacity(block_count).max(volumes.len() as u64),
        |k| k.max_volumes,
    );
    let g = geometry::Geometry::with_max_volumes(block_count, max_volumes);
    let (xid, held) = kept.map_or((space::XID, &[][..]), |k| (k.xid, &k.blocks[..]));
    assert!(
        held.iter()
            .all(|r| r.start >= g.first_free && r.end <= block_count),
        "a kept block in the container's own structures"
    );
    let mut alloc = tree::Alloc::new(g.first_free, block_count, xid, held);
    // The container object map takes the first two blocks; the volumes follow.
    let mut omap = [0; 2];
    for b in &mut omap {
        *b = alloc.block().ok_or(tree::TreeError::NoSpace)?;
    }
    let mut next_oid = kept.map_or(space::FIRST_VOLUME_OID, |k| k.next_oid);
    let mut blocks: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut omap_entries: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut fs_oids: Vec<u64> = Vec::new();
    for k in kept.iter().flat_map(|k| &k.volumes) {
        omap_entries.push(space::omap_record(k.oid, k.xid, k.paddr));
        if fs_oids.len() <= k.slot {
            fs_oids.resize(k.slot + 1, 0);
        }
        fs_oids[k.slot] = k.oid;
    }
    let mut stream_blocks = Vec::new();

    for def in volumes {
        let i = fs_oids.iter().position(|o| *o == 0).unwrap_or_else(|| {
            fs_oids.push(0);
            fs_oids.len() - 1
        });
        if i as u64 >= max_volumes {
            return Err(tree::TreeError::NoSlot);
        }
        let features = if def.system { 0x12 } else { 0x2 };
        if let Some(seal) = def.seal {
            let built = sealed::sealed_volume(
                sealed::SealedSpec {
                    index: i as u32,
                    name: def.name,
                    uuid: def.uuid,
                    role: def.role,
                    features,
                    group: def.group,
                    t,
                    key_os_version,
                    counts: def.counts,
                    seal,
                },
                &mut alloc,
                &mut next_oid,
            )?;
            blocks.extend(built.blocks);
            omap_entries.push(built.container_omap_record);
            fs_oids[i] = built.sb_oid;
            stream_blocks.push(built.stream_blocks);
            continue;
        }
        let built = volume::volume(
            volume::VolumeSpec {
                index: i as u32,
                name: def.name,
                uuid: def.uuid,
                role: def.role,
                features,
                incompat: apfs::INCOMPAT_CASE_INSENSITIVE,
                next_obj_id: def.next_obj_id,
                group: def.group,
                t,
                key_os_version,
                records: def.records,
                streams: &def.streams,
                counts: def.counts,
            },
            &mut alloc,
            &mut next_oid,
        )?;
        blocks.extend(built.blocks);
        omap_entries.push(built.container_omap_record);
        fs_oids[i] = built.sb_oid;
        stream_blocks.push(built.stream_blocks);
    }

    // The container object map's records order by their two-word key (identifier, transaction).
    omap_entries.sort_by(|a, b| crate::fs::compare_u64_pairs(&a.0, &b.0));
    let mut out = space::scaffold(
        &g,
        &space::Scaffold {
            uuid: kept.map_or(uuid, |k| k.uuid),
            xid,
            omap,
            omap_entries: &omap_entries,
            fs_oids: &fs_oids,
            next_oid,
            used: &alloc.used(),
            kept,
        },
    );
    out.extend(blocks);
    Ok(Formed {
        blocks: out,
        stream_blocks,
    })
}

/// A fixed instant in 2026 (nanoseconds since 1970) for the writer's tests and tools.
pub const FORMAT_TIME: u64 = 1_793_000_000_000_000_000;

#[cfg(test)]
mod tests {
    use super::node::{Layout, NodeSpec};
    use super::records::{self, DT_DIR, name_xfield};
    use std::collections::{HashMap, HashSet};
    use std::sync::Arc;

    /// The OS version the tests' volumes record: 23G93's.
    const OS: u32 = 0x1747_005d;

    #[test]
    fn a_build_is_read_as_the_os_version_its_volumes_record() {
        assert_eq!(super::key_os_version("23G93"), Some(0x1747_005d));
        assert_eq!(super::key_os_version("26A434"), Some(0x1a41_01b2));
        assert_eq!(super::key_os_version("26B131"), Some(0x1a42_0083));
        assert_eq!(super::key_os_version("24A5264n"), Some(0x1841_1490));
        assert_eq!(super::key_os_version(""), None);
        assert_eq!(super::key_os_version("G93"), None);
        assert_eq!(super::key_os_version("23g93"), None);
        assert_eq!(super::key_os_version("23G"), None);
        assert_eq!(super::key_os_version("23\u{e9}93"), None);
    }

    /// A container held as only the blocks written to it, the rest zero — so a reader touches a
    /// handful of blocks without the whole container existing in memory.
    struct SparseBlocks {
        blocks: HashMap<u64, Vec<u8>>,
        len: u64,
    }

    impl SparseBlocks {
        fn of(block_count: u64, written: Vec<(u64, Vec<u8>)>) -> Self {
            Self {
                blocks: written.into_iter().collect(),
                len: block_count * super::geometry::BLOCK_SIZE,
            }
        }
    }

    impl crate::source::ReadAt for SparseBlocks {
        fn read_at(&self, off: u64, buf: &mut [u8]) -> std::io::Result<usize> {
            let bs = super::geometry::BLOCK_SIZE as usize;
            let mut done = 0usize;
            while done < buf.len() {
                let pos = off as usize + done;
                let (blk, within) = ((pos / bs) as u64, pos % bs);
                let n = (bs - within).min(buf.len() - done);
                match self.blocks.get(&blk) {
                    Some(data) => buf[done..done + n].copy_from_slice(&data[within..within + n]),
                    None => buf[done..done + n].fill(0),
                }
                done += n;
            }
            Ok(done)
        }
        fn len(&self) -> u64 {
            self.len
        }
    }

    /// The blocks of a container that holds no volume.
    fn bare_container(block_count: u64) -> Vec<(u64, Vec<u8>)> {
        super::container(
            block_count,
            [0x33; 16],
            super::FORMAT_TIME,
            OS,
            Vec::new(),
            None,
        )
        .unwrap()
        .blocks
    }

    // A bare container the writer builds opens as an APFS container with no volumes, its object
    // map and space manager read and checked by the reader (checksums, identifiers, transactions).
    #[test]
    fn a_bare_container_opens_and_reads() {
        let block_count = 128_000; // the iBoot system container's size
        let blocks = bare_container(block_count);
        let src = Arc::new(SparseBlocks::of(block_count, blocks));
        let c = crate::open(src).expect("open the bare container");
        assert_eq!(c.volumes().expect("list volumes").len(), 0);
    }

    /// Checks that the container of `block_count` blocks `blocks` accounts for its space as macOS's
    /// fsck_apfs counts it, from the blocks alone, which this crate's reader never looks at: the
    /// space manager's chunks cover the container, each chunk's bitmap has the count its free count
    /// leaves, and the bitmaps mark every block the container holds and, past the internal pool,
    /// nothing else; the pool's bitmaps mark the chunk-info blocks and chunk bitmaps and nothing
    /// else; and each of those has a ring slot of its own, every other slot being free once.
    fn check_space(block_count: u64, blocks: &HashMap<u64, Vec<u8>>) {
        use super::geometry::BLOCKS_PER_CHUNK;
        use crate::ondisk::{cpm, nx};
        fn u16_at(b: &[u8], at: usize) -> u64 {
            u64::from(u16::from_le_bytes(b[at..at + 2].try_into().unwrap()))
        }
        fn u32_at(b: &[u8], at: usize) -> u64 {
            u64::from(u32::from_le_bytes(b[at..at + 4].try_into().unwrap()))
        }
        fn u64_at(b: &[u8], at: usize) -> u64 {
            u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
        }
        fn bit(b: &[u8], i: u64) -> bool {
            b[(i / 8) as usize] >> (i % 8) & 1 == 1
        }
        let block = |at: u64| -> &[u8] {
            blocks
                .get(&at)
                .unwrap_or_else(|| panic!("block {at} is named and not written"))
        };
        assert_eq!(u64_at(block(0), nx::BLOCK_COUNT), block_count);
        // The checkpoint's map names the space manager first.
        let sm = block(u64_at(block(1), cpm::MAP + 32));

        // The internal pool's bitmaps, each in a ring slot of its own, and the free slots' list.
        let (pool_blocks, bitmaps, ring) = (u64_at(sm, 152), u32_at(sm, 160), u32_at(sm, 164));
        let (ring_base, pool_base) = (u64_at(sm, 168), u64_at(sm, 176));
        let pool_end = pool_base + pool_blocks;
        assert_eq!(bitmaps, pool_blocks.div_ceil(BLOCKS_PER_CHUNK));
        assert_eq!(pool_base, ring_base + ring);
        let (xids, slots, free) = (u32_at(sm, 324), u32_at(sm, 328), u32_at(sm, 332));
        let mut taken = HashSet::new();
        let mut pool_bitmaps = Vec::new();
        for i in 0..bitmaps {
            let xid = u64_at(sm, (xids + 8 * i) as usize);
            assert_eq!(xid, u64_at(sm, 16), "pool bitmap {i}'s transaction");
            let slot = u16_at(sm, (slots + 2 * i) as usize);
            assert!(
                slot < ring && taken.insert(slot),
                "pool bitmap {i} is in ring slot {slot}, which is another's"
            );
            pool_bitmaps.push(block(ring_base + slot));
        }
        let (mut slot, tail) = (u16_at(sm, 320), u16_at(sm, 322));
        loop {
            assert!(
                slot < ring && taken.insert(slot),
                "free ring slot {slot} is in use, or free twice"
            );
            let next = u16_at(sm, (free + 2 * slot) as usize);
            if slot == tail {
                assert_eq!(next, 0xffff, "the free list goes on past its tail");
                break;
            }
            slot = next;
        }
        assert_eq!(taken.len() as u64, ring, "every ring slot is used or free");

        // The chunks, in their chunk-info blocks' order.
        let mut pool_used = HashSet::new();
        let mut used = HashSet::new();
        let (mut chunk, mut free_blocks) = (0u64, 0u64);
        for i in 0..u32_at(sm, 64) {
            let at = u64_at(sm, (u32_at(sm, 80) + 8 * i) as usize);
            assert!(pool_used.insert(at), "chunk-info block {i} is another's");
            let cib = block(at);
            assert!(crate::fletcher::verify(cib));
            assert_eq!(u32_at(cib, 32), i);
            for j in 0..u32_at(cib, 36) {
                let e = 40 + 32 * j as usize;
                let (first, count) = (u64_at(cib, e + 8), u32_at(cib, e + 16));
                let (left, bitmap) = (u32_at(cib, e + 20), u64_at(cib, e + 24));
                assert_eq!(first, chunk * BLOCKS_PER_CHUNK);
                assert_eq!(count, BLOCKS_PER_CHUNK.min(block_count - first));
                chunk += 1;
                free_blocks += left;
                if bitmap == 0 {
                    assert_eq!(left, count, "a chunk with no bitmap is free");
                    continue;
                }
                assert!(pool_used.insert(bitmap), "a chunk's bitmap is another's");
                let marks = block(bitmap);
                let before = used.len();
                used.extend((0..count).filter(|&n| bit(marks, n)).map(|n| first + n));
                assert_eq!(
                    (used.len() - before) as u64,
                    count - left,
                    "the blocks chunk {} marks",
                    chunk - 1
                );
                assert!((count..BLOCKS_PER_CHUNK).all(|n| !bit(marks, n)));
            }
        }
        assert_eq!(chunk, u64_at(sm, 56));
        assert_eq!(chunk, block_count.div_ceil(BLOCKS_PER_CHUNK));
        assert_eq!(free_blocks, u64_at(sm, 72), "the container's free count");

        // What the bitmaps mark is what is there.
        assert!(
            pool_used
                .iter()
                .all(|at| (pool_base..pool_end).contains(at))
        );
        for n in 0..bitmaps * BLOCKS_PER_CHUNK {
            assert_eq!(
                bit(
                    pool_bitmaps[(n / BLOCKS_PER_CHUNK) as usize],
                    n % BLOCKS_PER_CHUNK
                ),
                pool_used.contains(&(pool_base + n)),
                "block {n} of the internal pool"
            );
        }
        for at in (0..pool_end).chain(blocks.keys().copied()) {
            assert!(used.contains(&at), "block {at} is in use and marked free");
        }
        for at in &used {
            assert!(
                *at < pool_end || blocks.contains_key(at),
                "block {at} is marked used and holds nothing"
            );
        }
    }

    // A bare container accounts for its space at the sizes a restore makes: the iBoot system
    // container's, the recoveryOS container's, and 128 GiB, of many chunk-info blocks.
    #[test]
    fn a_containers_space_is_accounted_for() {
        for block_count in [128_000, 1_310_710, 1 << 25] {
            let blocks = bare_container(block_count);
            check_space(block_count, &blocks.into_iter().collect());
        }
    }

    // And past 1354.5 GiB, where the internal pool needs a second bitmap block, and then a third:
    // 2 TiB, and the most chunk-info blocks one block's space manager lists.
    #[test]
    fn a_container_of_several_pool_bitmaps_accounts_for_its_space() {
        for (block_count, bitmaps) in [(1u64 << 29, 2), (22_680 << 15, 3)] {
            let g = super::geometry::Geometry::of(block_count);
            assert_eq!(g.pool_bitmaps, bitmaps);
            let blocks = bare_container(block_count);
            check_space(block_count, &blocks.into_iter().collect());
        }
    }

    // A container with two empty volumes opens, lists them by name, and reads each one's
    // file-system records (its root and private directories) back through the reader.
    #[test]
    fn a_container_with_volumes_opens_and_reads() {
        let block_count = 128_000;
        let empty = || super::fsbuild::build(&[], super::FORMAT_TIME).unwrap();
        let mut system = super::VolumeDef::of(
            "Macintosh HD",
            [0x11; 16],
            crate::ondisk::apfs::ROLE_SYSTEM,
            empty(),
        );
        system.system = true;
        let vols = vec![
            system,
            super::VolumeDef::of(
                "Preboot",
                [0x22; 16],
                crate::ondisk::apfs::ROLE_PREBOOT,
                empty(),
            ),
        ];
        let formed =
            super::container(block_count, [0x33; 16], super::FORMAT_TIME, OS, vols, None).unwrap();
        // Each volume's meta-crypto state records the OS version it is formed for.
        let stamps: Vec<&[u8]> = formed
            .blocks
            .iter()
            .filter(|(_, b)| {
                u32::from_le_bytes(b[24..28].try_into().unwrap()) & crate::ondisk::obj::TYPE_MASK
                    == crate::ondisk::obj::FS
            })
            .map(|(_, b)| &b[crate::ondisk::apfs::META_CRYPTO + 12..][..4])
            .collect();
        assert_eq!(stamps, [OS.to_le_bytes(); 2]);
        let src = Arc::new(SparseBlocks::of(block_count, formed.blocks));
        let c = crate::open(src).expect("open the container");
        let names: Vec<String> = c
            .volumes()
            .expect("list volumes")
            .iter()
            .map(|v| v.name().to_owned())
            .collect();
        assert_eq!(names, ["Macintosh HD", "Preboot"]);
        let recs = c.volumes().unwrap()[1]
            .fs_tree_records()
            .expect("read Preboot's records");
        assert_eq!(recs.len(), 4); // two directory entries and two inodes
    }

    /// A tree of directories, files of many sizes, empty files, symbolic links and a clone, big
    /// enough that every tree of the volume has index nodes, and the bytes of each file.
    pub(super) fn many_files(n: usize) -> (Vec<super::fsbuild::Item>, Vec<Vec<u8>>) {
        use super::fsbuild::{Item, Kind};
        let item = |path: String, kind: Kind, mode: u16| Item {
            path,
            kind,
            mode,
            uid: 0,
            gid: 0,
        };
        let mut items = Vec::new();
        let mut bytes = Vec::new();
        let dir = |items: &mut Vec<Item>, bytes: &mut Vec<Vec<u8>>, p: &str| {
            items.push(item(p.to_owned(), Kind::Dir, 0o755));
            bytes.push(Vec::new());
        };
        dir(&mut items, &mut bytes, "top");
        for d in 0..8 {
            dir(&mut items, &mut bytes, &format!("top/sub{d}"));
        }
        for i in 0..n {
            let len = (i * 997) % 20_000;
            let body: Vec<u8> = (0..len).map(|j| (i + j * 31) as u8).collect();
            items.push(item(
                format!("top/sub{}/file-{i:05}", i % 8),
                Kind::File { len: len as u64 },
                0o644,
            ));
            bytes.push(body);
            if i % 100 == 0 {
                items.push(item(
                    format!("top/link-{i:05}"),
                    Kind::Symlink(format!("sub{}/file-{i:05}", i % 8).into_bytes()),
                    0o755,
                ));
                bytes.push(Vec::new());
            }
        }
        // A clone of a file with bytes.
        let orig = items
            .iter()
            .position(|it| matches!(it.kind, Kind::File { len } if len > 0))
            .unwrap();
        let orig_path = items[orig].path.clone();
        let orig_bytes = bytes[orig].clone();
        items.push(item("top/the-clone".into(), Kind::Clone(orig_path), 0o644));
        bytes.push(orig_bytes);
        (items, bytes)
    }

    /// Form a container of one volume holding `items`, writing each stream's bytes, as a sparse
    /// set of blocks.
    pub(super) fn form_with_files(
        block_count: u64,
        items: &[super::fsbuild::Item],
        bytes: &[Vec<u8>],
    ) -> HashMap<u64, Vec<u8>> {
        let built = super::fsbuild::build(items, super::FORMAT_TIME).unwrap();
        let stream_items = built.stream_items.clone();
        let def = super::VolumeDef::of("Files", [0x44; 16], crate::ondisk::apfs::ROLE_NONE, built);
        let formed = super::container(
            block_count,
            [0x55; 16],
            super::FORMAT_TIME,
            OS,
            vec![def],
            None,
        )
        .unwrap();
        let mut blocks: HashMap<u64, Vec<u8>> = formed.blocks.into_iter().collect();
        for (s, runs) in formed.stream_blocks[0].iter().enumerate() {
            let data = &bytes[stream_items[s]];
            let blks: Vec<u64> = runs.iter().flat_map(|r| r.clone()).collect();
            for (k, chunk) in data.chunks(4096).enumerate() {
                let mut b = chunk.to_vec();
                b.resize(4096, 0);
                blocks.insert(blks[k], b);
            }
        }
        blocks
    }

    // A volume of thousands of files, whose records take a tree with index nodes (a leaf holds
    // 4 KiB of them), reads back through the reader: every file's bytes and the clone's.
    #[test]
    fn a_volume_of_many_files_reads_back() {
        use super::fsbuild::Kind;
        let block_count = 128_000;
        let (items, bytes) = many_files(3000);
        let blocks = form_with_files(block_count, &items, &bytes);
        check_space(block_count, &blocks);
        let src = Arc::new(SparseBlocks {
            blocks,
            len: block_count * super::geometry::BLOCK_SIZE,
        });
        let c = crate::open(src).expect("open the container");
        let vols = c.volumes().unwrap();
        let v = &vols[0];
        for (it, want) in items.iter().zip(&bytes) {
            let path = format!("/{}", it.path);
            match &it.kind {
                Kind::File { .. } | Kind::Clone(_) => {
                    let got = v.read_file(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
                    assert!(
                        got == *want,
                        "{path}: {} bytes read, {} written",
                        got.len(),
                        want.len()
                    );
                }
                _ => {}
            }
        }
    }

    /// A container as a guest leaves it: a System volume and a Data volume of its group, `data`
    /// changed in the Data volume's superblock.
    fn guests(
        block_count: u64,
        items: &[super::fsbuild::Item],
        bytes: &[Vec<u8>],
        change: impl Fn(&mut Vec<u8>),
    ) -> HashMap<u64, Vec<u8>> {
        use crate::ondisk::{apfs, obj};
        let built =
            |i: &[super::fsbuild::Item]| super::fsbuild::build(i, super::FORMAT_TIME).unwrap();
        let mut system =
            super::VolumeDef::of("Macintosh HD", [0x11; 16], apfs::ROLE_SYSTEM, built(items));
        (system.system, system.group) = (true, [0x77; 16]);
        let mut data = super::VolumeDef::of("Data", [0x22; 16], apfs::ROLE_DATA, built(items));
        data.group = [0x77; 16];
        let of = built(items).stream_items;
        let vols = vec![system, data];
        let formed =
            super::container(block_count, [0x33; 16], super::FORMAT_TIME, OS, vols, None).unwrap();
        let mut blocks: HashMap<u64, Vec<u8>> = formed.blocks.into_iter().collect();
        for streams in &formed.stream_blocks {
            put(&mut blocks, streams, &of, bytes);
        }
        for b in blocks.values_mut() {
            let kind = u32::from_le_bytes(b[24..28].try_into().unwrap());
            let role = &b[apfs::ROLE..apfs::ROLE + 2];
            if kind == obj::FS && role == apfs::ROLE_DATA.to_le_bytes() {
                change(b);
                crate::fletcher::seal(b);
            }
        }
        blocks
    }

    /// Writes each stream's bytes into its runs of `blocks`.
    fn put(
        blocks: &mut HashMap<u64, Vec<u8>>,
        streams: &[Vec<super::tree::Run>],
        of: &[usize],
        bytes: &[Vec<u8>],
    ) {
        for (runs, &i) in streams.iter().zip(of) {
            for (at, chunk) in runs.iter().cloned().flatten().zip(bytes[i].chunks(4096)) {
                let mut b = chunk.to_vec();
                b.resize(4096, 0);
                blocks.insert(at, b);
            }
        }
    }

    fn opened(block_count: u64, blocks: &HashMap<u64, Vec<u8>>) -> crate::Container {
        crate::open(Arc::new(SparseBlocks {
            blocks: blocks.clone(),
            len: block_count * super::geometry::BLOCK_SIZE,
        }))
        .expect("open the container")
    }

    /// Forms a container around what `kept` names in `blocks`, with a new System volume.
    fn form_around(
        block_count: u64,
        blocks: &mut HashMap<u64, Vec<u8>>,
        kept: &super::Kept,
        items: &[super::fsbuild::Item],
        bytes: &[Vec<u8>],
    ) {
        use crate::ondisk::apfs;
        let built = super::fsbuild::build(items, super::FORMAT_TIME).unwrap();
        let of = built.stream_items.clone();
        let mut new = super::VolumeDef::of("New", [0x44; 16], apfs::ROLE_SYSTEM, built);
        (new.system, new.group) = (true, [0x77; 16]);
        let (time, vols) = (super::FORMAT_TIME, vec![new]);
        let formed = super::container(block_count, [0; 16], time, OS, vols, Some(kept)).unwrap();
        blocks.extend(formed.blocks);
        put(blocks, &formed.stream_blocks[0], &of, bytes);
    }

    // The Data volume's keybag, which only the container's keybag names, is kept with the volume,
    // and a container using a block of no known owner, or with a keybag entry not known here, is
    // refused.
    #[test]
    fn a_kept_volume_keeps_its_users_unlock_records() {
        use crate::keep::Why;
        use crate::keybag::{self, Entry};
        let block_count = 128_000;
        let (items, bytes) = many_files(50);
        let first = guests(block_count, &items, &bytes, |_| {});
        let d = crate::keep::data(&opened(block_count, &first)).unwrap();
        let (own, users) = (block_count - 10, block_count - 8);
        let entry = |uuid: u8, tag: u16, data: Vec<u8>| Entry {
            uuid: [uuid; 16],
            tag,
            data,
        };
        let at = |b: u64| [b.to_le_bytes(), 1u64.to_le_bytes()].concat();
        // A guest's disk with those entries in its two keybags, the blocks `used` marked used.
        let with = |container: &[Entry], volume: &[Entry], used: &[u64]| {
            let mut kept = d.kept.clone();
            kept.keylocker = at(own).try_into().unwrap();
            kept.blocks.extend(used.iter().map(|b| *b..*b + 1));
            kept.blocks = super::tree::merged(kept.blocks);
            let mut blocks = first.clone();
            let uuid = kept.uuid;
            blocks.insert(
                own,
                keybag::write(own, 1, &uuid, keybag::CONTAINER, container),
            );
            blocks.insert(
                users,
                keybag::write(users, 1, &[0x22; 16], keybag::VOLUME, volume),
            );
            form_around(block_count, &mut blocks, &kept, &items, &bytes);
            crate::keep::data(&opened(block_count, &blocks))
        };
        let records = [entry(0x22, keybag::UNLOCK_RECORDS, at(users))];
        let user = [entry(9, keybag::UNLOCK_RECORDS, vec![5; 162])];
        let kept = with(&records, &user, &[own, users]).unwrap();
        assert_eq!(kept.kept.keylocker[..], at(own));
        for b in [own, users] {
            assert!(kept.kept.blocks.iter().any(|r| r.contains(&b)));
            assert!(!kept.blocks.iter().any(|r| r.contains(&b)));
        }

        let refused = |r: crate::Result<crate::keep::Data>| match r.map(|_| ()) {
            Err(crate::Error::NotKept { why, what }) => (why, what),
            r => panic!("{r:?}"),
        };
        for used in [&[own][..], &[own, users, users + 3]] {
            let (why, what) = refused(with(&records, &user, used));
            assert_eq!(why, Why::Unknown);
            assert!(what.contains("have an owner known here"), "{what}");
        }
        let key = entry(0x22, keybag::VOLUME_KEY, vec![1; 100]);
        let (why, _) = refused(with(&[key, records[0].clone()], &[], &[own, users]));
        assert_eq!(why, Why::Encrypted);
        let other = entry(0x11, keybag::UNLOCK_RECORDS, at(users));
        let (why, what) = refused(with(&[other], &[], &[own, users]));
        assert!(
            why == Why::Unknown && what.contains("another volume"),
            "{what}"
        );
        let (_, what) = refused(with(&records, &[entry(9, 7, vec![])], &[own, users]));
        assert!(what.contains("tag 7"), "{what}");
    }

    // A new container formed around a guest's Data volume: the volume's blocks are as they were,
    // its files and the new volume's read back, and the space of both is accounted for.
    #[test]
    fn a_container_formed_around_a_kept_volume_holds_both() {
        use super::fsbuild::Kind;
        let block_count = 128_000;
        let (items, bytes) = many_files(1500);
        let mut blocks = guests(block_count, &items, &bytes, |_| {});
        let old = opened(block_count, &blocks);
        let d = crate::keep::data(&old).expect("keep the Data volume");
        let before = crate::keep::digest(&old, &d.blocks).unwrap();
        let was = blocks.clone();

        form_around(block_count, &mut blocks, &d.kept, &items, &bytes);
        for at in d.kept.blocks.iter().cloned().flatten() {
            assert_eq!(was.get(&at), blocks.get(&at), "kept block {at} was written");
        }
        check_space(block_count, &blocks);

        let c = opened(block_count, &blocks);
        assert!(c.xid() > old.xid());
        assert_eq!(crate::keep::digest(&c, &d.blocks).unwrap(), before);
        let vols = c.volumes().unwrap();
        let names: Vec<_> = vols.iter().map(|v| (v.index, v.name())).collect();
        assert_eq!(names, [(0, "New"), (1, "Data")]);
        for v in &vols {
            for (it, want) in items.iter().zip(&bytes) {
                if let Kind::File { .. } = it.kind {
                    assert!(v.read_file(&it.path).unwrap() == *want, "{}", it.path);
                }
            }
        }
        // And what was formed can be kept from again.
        assert_eq!(crate::keep::data(&c).unwrap().blocks, d.blocks);
    }

    // What the walk doesn't know, or doesn't agree with, is refused.
    #[test]
    fn a_data_volume_it_cant_vouch_for_is_not_kept() {
        use crate::ondisk::apfs;
        let block_count = 128_000;
        let (items, bytes) = many_files(50);
        let with = |at: usize, v: u64| {
            let b = guests(block_count, &items, &bytes, |b| {
                b[at..at + 8].copy_from_slice(&v.to_le_bytes());
            });
            crate::keep::data(&opened(block_count, &b))
                .map(|_| ())
                .unwrap_err()
                .to_string()
        };
        assert!(with(apfs::FS_FLAGS, 0).contains("encrypted"));
        assert!(with(apfs::FS_FLAGS, apfs::FS_ONEKEY).contains("encrypted"));
        assert!(with(apfs::FS_FLAGS, apfs::FS_0X100).contains("macOS 14's flags"));
        assert!(with(apfs::NUM_SNAPSHOTS, 2).contains("2 snapshots"));
        assert!(with(apfs::INCOMPAT, 0x41).contains("unknown features"));
        assert!(with(apfs::ER_STATE_OID, 9).contains("encryption is changing"));
        assert!(with(apfs::VOLUME_GROUP_ID, 5).contains("group"));
        assert!(with(apfs::ALLOC_COUNT, 7).contains("says it owns 7 blocks"));

        // A chunk whose bitmap and count differ, and a first block that is not the newest state.
        let blocks = guests(block_count, &items, &bytes, |_| {});
        let c = opened(block_count, &blocks);
        let at = crate::keep::data(&c).unwrap().blocks.last().unwrap().start;
        let g = super::geometry::Geometry::with_max_volumes(block_count, 2);
        let mut freed = blocks.clone();
        let bitmap = g.pool_base + g.cib_count + at / 32768;
        freed.get_mut(&bitmap).unwrap()[(at % 32768 / 8) as usize] &= !(1 << (at % 8));
        let e = crate::keep::data(&opened(block_count, &freed)).unwrap_err();
        assert!(e.to_string().contains("count of free blocks"), "{e}");
        let mut unclean = blocks;
        let zero = unclean.get_mut(&0).unwrap();
        zero[16] = 0;
        crate::fletcher::seal(zero);
        let e = crate::keep::data(&opened(block_count, &unclean)).unwrap_err();
        assert!(e.to_string().contains("not shut down cleanly"), "{e}");
    }

    // The allocator passes over what is taken, splitting a stream where it must.
    #[test]
    fn the_allocator_passes_over_what_is_taken() {
        let mut a = super::tree::Alloc::new(10, 30, 7, &[12..14, 5..11, 20..25, 14..15]);
        assert_eq!(a.block(), Some(11));
        assert_eq!(a.runs(7), Some(vec![15..20, 25..27]));
        assert_eq!((a.count(), a.xid()), (8, 7));
        assert_eq!(a.used().first(), Some(&(5..27)));
        assert_eq!(a.used().len(), 1);
        assert_eq!(a.runs(0), Some(vec![]));
        assert_eq!(a.runs(4), None);
        assert_eq!(a.block(), None);
    }

    /// A container of one sealed system volume of thousands of files, and what is in it.
    struct Sealed {
        source: SparseBlocks,
        root_hash: [u8; 32],
        records: Vec<crate::seal::Record>,
        items: Vec<super::fsbuild::Item>,
        /// Each of `items`' content.
        bytes: Vec<Vec<u8>>,
    }

    fn sealed() -> Sealed {
        use super::fsbuild::Kind;
        use super::sealed::Seal;
        use super::volume::Stream;
        use crate::seal::{self, Record};
        let block_count = 128_000;
        let (all, all_bytes) = many_files(3000);
        // A sealed set gives a cloned stream once; this volume holds none.
        let keep: Vec<usize> = (0..all.len())
            .filter(|&i| !matches!(all[i].kind, Kind::Clone(_)))
            .collect();
        let items: Vec<_> = keep.iter().map(|&i| all[i].clone()).collect();
        let bytes: Vec<_> = keep.iter().map(|&i| all_bytes[i].clone()).collect();
        let built = super::fsbuild::build(&items, super::FORMAT_TIME).unwrap();
        let mut recs: Vec<Record> = built
            .records
            .iter()
            .map(|(k, v)| Record {
                key: k.clone(),
                val: v.clone(),
            })
            .collect();
        for (st, &it) in built.streams.iter().zip(&built.stream_items) {
            recs.extend(crate::canon::file_infos(st.id, &bytes[it], 4096));
        }
        recs.sort_by(|a, b| crate::fs::compare_keys(&a.key, &b.key));
        let tree = seal::build(&recs, 0);
        let hash = tree.root_hash;
        seal::verify(&tree).expect("every index entry's hash is its node's");
        assert!(
            tree.nodes.iter().any(|n| n.level > 1),
            "the hashed tree has two index levels"
        );
        let streams = built
            .streams
            .iter()
            .map(|s| Stream {
                id: s.id,
                owner: s.owner,
                len: s.len.div_ceil(4096) * 4096,
            })
            .collect();
        let seal = Seal {
            tree,
            streams,
            snapshot: "com.apple.os.update-test".into(),
            snapshot_uuid: [0x66; 16],
            inum: built.next_obj_id,
            next_doc_id: 3,
        };
        let def =
            super::VolumeDef::sealed("Macintosh HD", [0x44; 16], [0x77; 16], built.counts, seal);
        let formed = super::container(
            block_count,
            [0x55; 16],
            super::FORMAT_TIME,
            OS,
            vec![def],
            None,
        )
        .unwrap();
        let mut blocks: HashMap<u64, Vec<u8>> = formed.blocks.into_iter().collect();
        for (s, runs) in formed.stream_blocks[0].iter().enumerate() {
            let blks: Vec<u64> = runs.iter().flat_map(|r| r.clone()).collect();
            for (k, chunk) in bytes[built.stream_items[s]].chunks(4096).enumerate() {
                let mut b = chunk.to_vec();
                b.resize(4096, 0);
                blocks.insert(blks[k], b);
            }
        }
        check_space(block_count, &blocks);
        Sealed {
            source: SparseBlocks {
                blocks,
                len: block_count * super::geometry::BLOCK_SIZE,
            },
            root_hash: hash,
            records: recs,
            items,
            bytes,
        }
    }

    // A sealed system volume of thousands of files reads back through its seal: the reader
    // checks every node of the hashed tree against its parent's entry and the root against the
    // integrity metadata, and reads every file's bytes through the file-extent tree.
    #[test]
    fn a_sealed_volume_reads_back_through_its_seal() {
        use super::fsbuild::Kind;
        let Sealed {
            source,
            root_hash,
            records: recs,
            items,
            bytes,
        } = sealed();
        let c = crate::open(Arc::new(source)).expect("open the container");
        let v = c.system_volume().unwrap();
        assert_eq!(
            v.root_hash(),
            Some(&root_hash[..]),
            "the integrity metadata's root hash"
        );
        let got = v
            .fs_tree_records()
            .expect("read the hashed tree, every node checked");
        assert_eq!(got.len(), recs.len());
        assert!(
            got.iter()
                .zip(&recs)
                .all(|((k, v), r)| *k == r.key && *v == r.val)
        );
        for (it, want) in items.iter().zip(&bytes) {
            if let Kind::File { .. } = it.kind {
                let path = format!("/{}", it.path);
                let got = v.read_file(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
                assert!(
                    got == *want,
                    "{path}: {} bytes read, {} written",
                    got.len(),
                    want.len()
                );
            }
        }
        assert!(
            !(got.iter())
                .any(|(k, _)| crate::fs::key_header(k).1 == crate::ondisk::rec::FILE_EXTENT),
            "the file extents are outside the seal"
        );
    }

    // macOS marks its System volume's seal broken while it runs, and a VM that was forced off
    // leaves it so. The root node has no header and its hash no longer counts, but the volume
    // still reads. The nodes below the root are held to their parents' entries all the same.
    #[test]
    fn a_volume_whose_seal_is_broken_reads() {
        use crate::ondisk::{ObjHeader, btree, im, obj};
        let volume = sealed();
        let (item, want) = (volume.items.iter().zip(&volume.bytes))
            .find(|(i, b)| matches!(i.kind, super::fsbuild::Kind::File { .. }) && !b.is_empty())
            .unwrap();
        let path = format!("/{}", item.path);
        let mut blocks = volume.source.blocks;
        let len = volume.source.len;
        let read = |blocks: &HashMap<u64, Vec<u8>>| {
            let blocks = blocks.clone();
            let c = crate::open(Arc::new(SparseBlocks { blocks, len })).unwrap();
            let v = c.system_volume().unwrap();
            assert_eq!(v.fs_tree_records()?.len(), volume.records.len());
            v.read_file(&path).map(|got| (got, v.root_hash().is_some()))
        };
        let flags = |b: &[u8]| crate::le::u16_at(b, btree::FLAGS);
        let headerless = |b: &[u8]| b[..32] == [0; 32] && flags(b) & btree::NODE_NOHEADER != 0;
        let is_root = |b: &[u8]| headerless(b) && flags(b) & btree::NODE_ROOT != 0;
        let root = *blocks.iter().find(|(_, b)| is_root(b)).unwrap().0;
        let child = |b: &[u8]| headerless(b) && !is_root(b);
        let child = *blocks.iter().find(|(_, b)| child(b)).unwrap().0;
        let meta = |b: &[u8]| ObjHeader::parse(b).kind() == obj::INTEGRITY_META;
        let meta = *blocks.iter().find(|(_, b)| meta(b)).unwrap().0;
        assert_eq!(read(&blocks).unwrap(), (want.clone(), true));
        let b = blocks.get_mut(&meta).unwrap();
        b[im::FLAGS] = im::SEAL_BROKEN as u8;
        crate::fletcher::seal(b);
        assert_eq!(read(&blocks).unwrap(), (want.clone(), false));

        let mut other = blocks.clone();
        other.get_mut(&child).unwrap()[2048] ^= 1;
        let refused = read(&other).unwrap_err().to_string();
        assert!(refused.contains("hash differs"), "{refused}");
        let mut other = blocks.clone();
        other.get_mut(&root).unwrap()[0] = 1;
        let refused = read(&other).unwrap_err().to_string();
        assert!(refused.contains("with a header"), "{refused}");
    }

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    // The four records of a freshly made volume, read off a container `diskutil` formatted
    // (`/tmp/rvg-r1/ref-fresh/vols.raw`, volume 0's file-system tree). Times differ between the
    // root and the private directory, so each record carries its own.
    const ROOT_T: u64 = 0x18e7_3f55_80a3_e8bb;
    const PRIV_T: u64 = 0x18e7_3f55_80a3_fd13;

    #[test]
    fn a_directory_entry_matches_a_formatted_volumes() {
        let (k, v) = records::dir_rec(1, b"root", 2, ROOT_T, DT_DIR);
        assert_eq!(k, unhex("010000000000009005e471b6726f6f7400"));
        assert_eq!(v, unhex("0200000000000000bbe8a380553fe7180400"));
        let (k, v) = records::dir_rec(1, b"private-dir", 3, PRIV_T, DT_DIR);
        assert_eq!(k, unhex("01000000000000900c8ca6ac707269766174652d64697200"));
        assert_eq!(v, unhex("030000000000000013fda380553fe7180400"));
    }

    // Its inode reads back as the inode it was written from.
    fn fresh_dir(oid: u64, name: &[u8], t: u64, mode: u16) -> (Vec<u8>, Vec<u8>) {
        let mut i = records::new_inode(1, oid, mode, t);
        i.xfields.push(name_xfield(name));
        let (k, v) = records::inode(oid, &i);
        assert_eq!(crate::fs::Inode::parse(&v), Some(i));
        (k, v)
    }

    #[test]
    fn an_inode_matches_a_formatted_volumes() {
        let (k, v) = fresh_dir(2, b"root", ROOT_T, 0o040755);
        assert_eq!(k, unhex("0200000000000030"));
        assert_eq!(
            v,
            unhex(
                "01000000000000000200000000000000bbe8a380553fe718bbe8a380553fe718bbe8a380553fe718\
                 bbe8a380553fe7180080000000000000000000000000000001000000000000000000000000000000\
                 ed41000000000000000000000100080004020500726f6f7400000000"
            )
        );
        let (k, v) = fresh_dir(3, b"private-dir", PRIV_T, 0o040644);
        assert_eq!(k, unhex("0300000000000030"));
        assert_eq!(
            v,
            unhex(
                "0100000000000000030000000000000013fda380553fe71813fda380553fe71813fda380553fe718\
                 13fda380553fe7180080000000000000000000000000000001000000000000000000000000000000\
                 a441000000000000000000000100100004020c00707269766174652d6469720000000000"
            )
        );
    }

    // A root-and-leaf node of the four records lays out exactly as the formatted volume's does:
    // table of contents 64 bytes, keys 57, the free gap, then the values, and a valid checksum.
    #[test]
    fn an_empty_volume_node_lays_out_as_a_formatted_ones() {
        let recs = records::empty_volume_records(ROOT_T);
        let longest_key = recs.iter().map(|(k, _)| k.len()).max().unwrap() as u32;
        let longest_val = recs.iter().map(|(_, v)| v.len()).max().unwrap() as u32;
        let node = NodeSpec {
            obj_type: 0x0000_0002, // virtual B-tree
            subtype: 0x0e,         // file-system tree
            oid: 0x404,
            xid: 2,
            level: 0,
            is_root: true,
            headerless: false,
            hashed: false,
            layout: Layout::Variable,
            tree_flags: 0x42,
            longest_key,
            longest_val,
            key_count: recs.len() as u64,
            node_count: 1,
            entries: &recs,
        }
        .build();

        assert_eq!(node.len(), 4096);
        assert!(crate::fletcher::verify(&node));
        // Header, flags, level and key count.
        assert_eq!(u32::from_le_bytes(node[24..28].try_into().unwrap()), 0x02);
        assert_eq!(u32::from_le_bytes(node[28..32].try_into().unwrap()), 0x0e);
        assert_eq!(u16::from_le_bytes(node[32..34].try_into().unwrap()), 0x3); // root|leaf
        assert_eq!(u16::from_le_bytes(node[34..36].try_into().unwrap()), 0); // level
        assert_eq!(u32::from_le_bytes(node[36..40].try_into().unwrap()), 4); // nkeys
        // Table of contents: offset 0, length 64. Free gap starts at 57 (the key bytes).
        assert_eq!(u16::from_le_bytes(node[40..42].try_into().unwrap()), 0);
        assert_eq!(u16::from_le_bytes(node[42..44].try_into().unwrap()), 64);
        assert_eq!(u16::from_le_bytes(node[44..46].try_into().unwrap()), 57);
        assert_eq!(longest_key, 24);
        assert_eq!(longest_val, 116);
        // The tree info at the end: flags 0x42, node size 4096, 4 keys, 1 node.
        let info = 4096 - 40;
        assert_eq!(
            u32::from_le_bytes(node[info..info + 4].try_into().unwrap()),
            0x42
        );
        assert_eq!(
            u64::from_le_bytes(node[info + 24..info + 32].try_into().unwrap()),
            4
        );
        assert_eq!(
            u64::from_le_bytes(node[info + 32..info + 40].try_into().unwrap()),
            1
        );
        // Keys ascend by the file-system key order.
        let ks = 56 + 64;
        let mut prev: Option<Vec<u8>> = None;
        for i in 0..4 {
            let (ko, kl) = (
                u16::from_le_bytes(node[56 + 8 * i..58 + 8 * i].try_into().unwrap()) as usize,
                u16::from_le_bytes(node[58 + 8 * i..60 + 8 * i].try_into().unwrap()) as usize,
            );
            let key = node[ks + ko..ks + ko + kl].to_vec();
            if let Some(p) = &prev {
                assert_eq!(crate::fs::compare_keys(p, &key), std::cmp::Ordering::Less);
            }
            prev = Some(key);
        }
    }
}
