//! Keeping a container's Data volume in a new container formed in its place ([`crate::write::Kept`]):
//! which blocks must stay as they are, and the checks that make that certain.
//!
//! The volume's blocks are walked from its superblock: its object map and every block that map
//! names, its extent-reference tree and every extent there, and its snapshot metadata tree. Two
//! records made by the guest's kernel must agree with the walk, or nothing is kept: the count of
//! blocks the volume's superblock says it owns, and the space manager's bitmaps, which must mark
//! every block of it used. On the disks of macOS 26.6.2 guests the walk of every volume without
//! snapshots found exactly as many blocks as its superblock counts **\[measured\]**.
//!
//! The volume has one more block that neither its trees nor its count of blocks has: its keybag,
//! where macOS keeps its users' unlock records, and which only the container's keybag names
//! ([`crate::keybag`]). An upgrade that left it out gave it to a log file in macOS's first minutes,
//! and its users lost their secure tokens **\[measured, 27.3.1\]**. So that no other such block
//! is lost, every block the container marks used must have an owner known here (`accounted`).
//!
//! The new container keeps the volume's blocks, its keybag's and the container's keybag's. The
//! other volumes' are free in it.

use crate::keybag::{self, Entry};
use crate::ondisk::{NxSuperblock, ObjHeader, apfs, nx, obj, omap};
use crate::read::{Addressing, Container, Tree};
use crate::write::geometry::Geometry;
use crate::write::tree::{Run, merged};
use crate::write::{Kept, KeptVolume};
use crate::{Error, Result, Volume, corrupt, fs};

/// A Data volume's incompatible features this understands.
const KNOWN_INCOMPAT: u64 =
    apfs::INCOMPAT_CASE_INSENSITIVE | apfs::INCOMPAT_NORMALIZATION_INSENSITIVE;
/// The volume roles a main container holds.
const KNOWN_ROLES: [u16; 6] = [
    apfs::ROLE_SYSTEM,
    apfs::ROLE_PREBOOT,
    apfs::ROLE_RECOVERY,
    apfs::ROLE_UPDATE,
    apfs::ROLE_VM,
    apfs::ROLE_DATA,
];

/// What keeping a container's Data volume takes.
#[derive(Clone, Debug)]
pub struct Data {
    pub kept: Kept,
    /// The volume group it shares with the System volume.
    pub group: [u8; 16],
    /// The volume's own blocks.
    pub blocks: Vec<Run>,
}

/// Why a container's Data volume can't be kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// Its guest was not shut down.
    Unclean,
    /// The Data volume is encrypted, or is being encrypted or decrypted.
    Encrypted,
    /// The Data volume has snapshots.
    Snapshots,
    /// The Data volume has the flags macOS 14 gives it ([`apfs::FS_0X100`]).
    Macos14,
    /// Anything else that this does not know.
    Unknown,
}

fn not_kept(why: Why, what: impl Into<String>) -> Error {
    let what = what.into();
    Error::NotKept { why, what }
}

fn refused(what: impl Into<String>) -> Error {
    not_kept(Why::Unknown, what)
}

/// How many blocks `runs` hold.
#[must_use]
pub fn count(runs: &[Run]) -> u64 {
    runs.iter().map(|r| r.end - r.start).sum()
}

/// The first block of `inner` that `outer` lacks. Both are in order and apart.
#[must_use]
pub fn first_outside(inner: &[Run], outer: &[Run]) -> Option<u64> {
    inner.iter().find_map(|r| {
        let i = outer.partition_point(|o| o.end <= r.start);
        match outer.get(i) {
            Some(o) if o.start <= r.start => (o.end < r.end).then_some(o.end),
            _ => Some(r.start),
        }
    })
}

fn physical<'a>(c: &'a Container, root: u64, ty: u32, subtype: u32) -> Result<Tree<'a>> {
    if ty & obj::STORAGE_MASK != obj::PHYSICAL {
        return Err(refused(format!("a volume's tree of type {ty:#x}")));
    }
    Ok(Tree {
        c,
        root,
        addressing: Addressing::Physical,
        subtype,
        max_xid: c.xid(),
        order: match subtype {
            obj::OMAP => fs::compare_u64_pairs,
            _ => fs::compare_keys,
        },
        root_hash: None,
        seal_broken: false,
    })
}

/// Every block `v`, a volume without snapshots, owns.
///
/// # Errors
///
/// A tree fails its checks, two of the volume's parts claim one block, or the volume's superblock
/// counts other than what was found.
pub fn blocks(v: &Volume<'_>) -> Result<Vec<Run>> {
    let c = v.container();
    let size = u64::from(c.block_size());
    let mut runs: Vec<Run> = Vec::new();
    let om = v.sb.omap_oid;
    let b = c.read_object(om, Some(om), Some(obj::OMAP), c.xid())?;
    let word = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    if word(omap::SNAP_COUNT) != 0 {
        return Err(refused("an object map with snapshots"));
    }
    let tree = crate::le::u64_at(&b, omap::TREE_OID);
    runs.push(om..om + 1);

    let t = physical(c, tree, word(omap::TREE_TYPE), obj::OMAP)?;
    t.node_blocks(&mut |b| runs.push(b..b + 1))?;
    t.scan(&[0; 16], &mut |_, val| {
        let (flags, len) = (crate::le::u32_at(val, 0), crate::le::u32_at(val, 4));
        let at = crate::le::u64_at(val, 8);
        if flags & omap::VAL_DELETED == 0 {
            if len == 0 || !u64::from(len).is_multiple_of(size) {
                return Err(corrupt(at, format!("an object of {len} bytes")));
            }
            runs.push(at..at + u64::from(len) / size);
        }
        Ok(true)
    })?;
    let t = physical(
        c,
        v.sb.extentref_tree_oid,
        v.sb.extentref_tree_type,
        obj::BLOCKREFTREE,
    )?;
    t.node_blocks(&mut |b| runs.push(b..b + 1))?;
    t.scan(&[0; 8], &mut |k, val| {
        let at = fs::key_header(k).0;
        let len = crate::le::u64_at(val, 0) & (u64::MAX >> 4);
        runs.push(at..at.saturating_add(len));
        Ok(true)
    })?;
    if v.sb.snap_meta_tree_oid != 0 {
        physical(
            c,
            v.sb.snap_meta_tree_oid,
            v.sb.snap_meta_tree_type,
            obj::SNAPMETATREE,
        )?
        .node_blocks(&mut |b| runs.push(b..b + 1))?;
    }
    let claimed = count(&runs);
    let runs = merged(runs);
    if count(&runs) != claimed {
        return Err(corrupt(om, "two parts of a volume claim one block"));
    }
    if claimed != v.sb.alloc_count {
        return Err(refused(format!(
            "volume {:?} says it owns {} blocks, and {claimed} were found",
            v.name(),
            v.sb.alloc_count
        )));
    }
    Ok(runs)
}

/// The blocks of `c`'s keybag and of the keybag it names for the volume `uuid`.
fn keybags(c: &Container, sb: &[u8], uuid: &[u8; 16]) -> Result<Vec<Run>> {
    let place = |at: usize| (crate::le::u64_at(sb, at), crate::le::u64_at(sb, at + 8));
    let run = |(first, blocks): (u64, u64)| first..first.saturating_add(blocks);
    if place(nx::MKB_LOCKER) != (0, 0) {
        return Err(refused("a container with a media keybag"));
    }
    let own = place(nx::KEYLOCKER);
    if own == (0, 0) {
        return Ok(Vec::new());
    }
    let container = crate::le::uuid_at(sb, nx::UUID);
    let mut runs = vec![run(own)];
    for e in keybag::read(c, own, &container, keybag::CONTAINER)? {
        let of_data = e.uuid == *uuid;
        if of_data && e.tag == keybag::VOLUME_KEY {
            return Err(not_kept(Why::Encrypted, "a Data volume with a key"));
        }
        let at = match e.place() {
            Some(at) if of_data => at,
            _ => {
                return Err(refused(format!(
                    "a container's keybag with an entry of tag {} for {} volume",
                    e.tag,
                    if of_data { "the Data" } else { "another" }
                )));
            }
        };
        let users = keybag::read(c, at, uuid, keybag::VOLUME)?;
        let known = |e: &Entry| e.tag == keybag::UNLOCK_RECORDS;
        if let Some(e) = users.iter().find(|e| !known(e)) {
            return Err(refused(format!(
                "the Data volume's keybag with an entry of tag {}",
                e.tag
            )));
        }
        runs.push(run(at));
    }
    Ok(runs)
}

/// Checks that each of the `used` blocks of `c` has an owner known here: the container's own
/// structures, its object map, a volume or its superblock, a volume's snapshot, one of the
/// `keybags`, or the queue of those being freed. They add up on disks of 26.6.2 guests and on one of a
/// 27.3 guest that Virtualization.framework restored **\[measured\]**.
fn accounted(
    c: &Container,
    used: &[Run],
    first_free: u64,
    volumes: &[Volume<'_>],
    keybags: &[Run],
) -> Result<()> {
    let mut map = 1; // its object, then its tree's
    physical(c, c.omap.tree, obj::PHYSICAL, obj::OMAP)?.node_blocks(&mut |_| map += 1)?;
    let volumes: u64 = volumes
        .iter()
        .map(|v| 1 + v.sb.alloc_count + v.sb.num_snapshots)
        .sum();
    let owned = first_free + map + volumes + count(keybags) + c.blocks_being_freed()?;
    let used = count(used);
    if used != owned {
        return Err(refused(format!(
            "a container that uses {used} blocks, of which {owned} have an owner known here"
        )));
    }
    Ok(())
}

/// Whether the guest whose main container `c` is was shut down: a clean unmount writes the newest
/// superblock to block 0 too, so while its macOS runs, or where it ended with the VM, the two
/// differ.
///
/// # Errors
///
/// A superblock doesn't read.
pub fn shut_down(c: &Container) -> Result<bool> {
    let zero = ObjHeader::parse(&c.read_block(0)?).xid;
    Ok(zero == c.xid() && c.newest_xid()? == c.xid())
}

/// Whether the Data volume `d` is encrypted, as with FileVault on, or is being encrypted or
/// decrypted. macOS 14's own flags ([`apfs::FS_0X100`]) don't tell.
#[must_use]
pub fn encrypted(d: &Volume<'_>) -> bool {
    let plain = d.sb.fs_flags & apfs::FS_UNENCRYPTED != 0 || d.sb.fs_flags == apfs::FS_0X100;
    !plain || d.sb.er_state_oid != 0
}

/// Reads what it takes to keep the Data volume of `c`, a guest's main container.
///
/// # Errors
///
/// Anything but a container this crate laid out, shut down cleanly, with one System volume and one
/// Data volume of its group, unencrypted and without snapshots, whose blocks all checks agree on:
/// nothing may then be written.
pub fn data(c: &Container) -> Result<Data> {
    let sb = c.superblock_bytes()?;
    let live = NxSuperblock::parse(&sb);
    if !shut_down(c)? {
        return Err(not_kept(
            Why::Unclean,
            "a container that was not shut down cleanly: its first block is not its newest state",
        ));
    }
    let field = |at: usize| crate::le::u64_at(&sb, at);
    let g = Geometry::with_max_volumes(live.block_count, u64::from(live.max_file_systems));
    let laid = (
        1,
        g.desc_blocks,
        g.data_base,
        g.data_blocks,
        u64::from(live.block_size),
    );
    let has = (
        live.xp_desc_base,
        u64::from(live.xp_desc_blocks),
        field(nx::XP_DATA_BASE),
        u64::from(crate::le::u32_at(&sb, nx::XP_DATA_BLOCKS)),
        crate::write::geometry::BLOCK_SIZE,
    );
    if laid != has {
        return Err(refused(
            "a container laid out another way than reims-restore's",
        ));
    }

    let volumes = c.volumes()?;
    if let Some(v) = volumes.iter().find(|v| !KNOWN_ROLES.contains(&v.role())) {
        return Err(refused(format!(
            "volume {:?} of an unknown role, {:#x}",
            v.name(),
            v.role()
        )));
    }
    let one = |role: u16, what: &str| {
        let mut found = volumes.iter().filter(|v| v.role() == role);
        match (found.next(), found.next()) {
            (Some(v), None) => Ok(v),
            _ => Err(refused(format!("not one {what} volume"))),
        }
    };
    let (system, d) = (
        one(apfs::ROLE_SYSTEM, "System")?,
        one(apfs::ROLE_DATA, "Data")?,
    );
    if d.sb.fs_flags == apfs::FS_0X100 {
        return Err(not_kept(
            Why::Macos14,
            format!(
                "a Data volume with macOS 14's flags ({:#x}, features {:#x})",
                d.sb.fs_flags, d.sb.incompat
            ),
        ));
    }
    if d.sb.fs_flags != apfs::FS_UNENCRYPTED {
        let encrypted = d.sb.fs_flags & apfs::FS_UNENCRYPTED == 0;
        let why = if encrypted {
            Why::Encrypted
        } else {
            Why::Unknown
        };
        return Err(not_kept(
            why,
            format!(
                "a Data volume that is encrypted, or of unknown flags ({:#x})",
                d.sb.fs_flags
            ),
        ));
    }
    if d.sb.incompat & !KNOWN_INCOMPAT != 0 {
        return Err(refused(format!(
            "a Data volume with unknown features ({:#x})",
            d.sb.incompat
        )));
    }
    if d.sb.num_snapshots != 0 {
        return Err(not_kept(
            Why::Snapshots,
            format!("a Data volume with {} snapshots", d.sb.num_snapshots),
        ));
    }
    if d.sb.er_state_oid != 0 {
        return Err(not_kept(
            Why::Encrypted,
            "a Data volume whose encryption is changing",
        ));
    }
    if d.sb.volume_group_id != system.sb.volume_group_id || d.sb.volume_group_id == [0; 16] {
        return Err(refused("a Data volume outside the System volume's group"));
    }
    if d.sb.fs_index as usize != d.index {
        return Err(corrupt(
            0,
            "the Data volume is in another slot than its own",
        ));
    }

    let used = c.used_runs()?;
    if used
        .first()
        .is_none_or(|r| r.start > 0 || r.end < g.first_free)
    {
        return Err(corrupt(0, "a container's own structures are marked free"));
    }
    let (xid, v) = c
        .omap_lookup(&c.omap, d.oid, c.xid())?
        .ok_or_else(|| corrupt(0, "the Data volume is not in the object map"))?;
    let mut own = blocks(d)?;
    own.push(v.paddr..v.paddr + 1);
    let own = merged(own);
    let keybags = keybags(c, &sb, &d.sb.uuid)?;
    accounted(c, &used, g.first_free, &volumes, &keybags)?;
    let kept = merged([&own[..], &keybags[..]].concat());
    if kept.first().is_none_or(|r| r.start < g.first_free) {
        return Err(corrupt(
            0,
            "the Data volume holds one of the container's own blocks",
        ));
    }
    if let Some(at) = first_outside(&kept, &used) {
        return Err(corrupt(at, "a block of the Data volume is marked free"));
    }
    let sixteen = |at: usize| <[u8; 16]>::try_from(&sb[at..at + 16]).unwrap();
    Ok(Data {
        kept: Kept {
            uuid: sixteen(nx::UUID),
            xid: field(nx::NEXT_XID).max(c.xid() + 1),
            next_oid: field(nx::NEXT_OID),
            max_volumes: u64::from(live.max_file_systems),
            flags: field(nx::FLAGS),
            keylocker: sixteen(nx::KEYLOCKER),
            volumes: vec![KeptVolume {
                slot: d.index,
                oid: d.oid,
                xid,
                paddr: v.paddr,
            }],
            blocks: kept,
        },
        group: d.sb.volume_group_id,
        blocks: own,
    })
}

/// The SHA-256 of the blocks `runs` name, in order: the same before and after a new container is
/// written around them.
///
/// # Errors
///
/// A block does not read.
pub fn digest(c: &Container, runs: &[Run]) -> Result<[u8; 32]> {
    use sha2::{Digest as _, Sha256};
    let size = u64::from(c.block_size());
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    for r in runs {
        let (mut at, end) = (r.start * size, r.end * size);
        while at < end {
            let n = (buf.len() as u64).min(end - at) as usize;
            c.read_bytes(at / size, 0, &mut buf[..n])?;
            h.update(&buf[..n]);
            at += n as u64;
        }
    }
    Ok(h.finalize().into())
}
