//! Building file-system records — inodes, directory entries, their extended fields, data streams
//! and file extents — as `fs.rs` reads them back (Apple File System Reference, "File-System
//! Objects").
//!
//! A record is a (key, value) pair. Keys order a volume's tree; `fs::compare_keys` gives that
//! order, and a tree is built from records sorted by it. The builders here write the little-endian
//! fields each record type holds; the caller supplies the identifiers, times and modes.

use crate::fs::{Dstream, Inode, XField, key_word, xf};
use crate::names;
use crate::ondisk::rec;

/// A directory entry's `DT_*` type: a directory.
pub const DT_DIR: u16 = 4;
/// A directory entry's `DT_*` type: a regular file.
pub const DT_REG: u16 = 8;
/// A directory entry's `DT_*` type: a symbolic link.
pub const DT_LNK: u16 = 10;

/// An inode's internal flags, as a freshly made volume's root and private directories carry them.
pub const INODE_FLAGS_BASE: u64 = 0x8000;

/// A NAME extended field (an inode's own name, or a hard link's): the name and a NUL, kind 4,
/// not copied with the inode.
#[must_use]
pub fn name_xfield(name: &[u8]) -> XField {
    let mut data = name.to_vec();
    data.push(0);
    XField {
        kind: xf::NAME,
        flags: xf::FLAG_DO_NOT_COPY,
        data,
    }
}

/// A DSTREAM extended field (a file's data stream), kind 8, a system field.
#[must_use]
pub fn dstream_xfield(stream: &Dstream) -> XField {
    XField {
        kind: xf::DSTREAM,
        flags: xf::FLAG_SYSTEM_FIELD,
        data: stream.encode(),
    }
}

/// An inode as a new volume's are, before its extended fields: the child of `parent`, its data
/// stream `private_id`, owned by root, and every time `t` nanoseconds.
#[must_use]
pub fn new_inode(parent: u64, private_id: u64, mode: u16, t: u64) -> Inode {
    Inode {
        parent_id: parent,
        private_id,
        create_time: t,
        mod_time: t,
        change_time: t,
        access_time: t,
        internal_flags: INODE_FLAGS_BASE,
        nchildren_or_nlink: 0,
        default_protection_class: 0,
        write_generation_counter: 1,
        bsd_flags: 0,
        owner: 0,
        group: 0,
        mode,
        uncompressed_size: 0,
        xfields: Vec::new(),
    }
}

/// Inode `oid`'s record.
#[must_use]
pub fn inode(oid: u64, i: &Inode) -> (Vec<u8>, Vec<u8>) {
    (key_word(oid, rec::INODE).to_le_bytes().to_vec(), i.encode())
}

/// A directory entry record (a hashed `j_drec_hashed_key_t`): the parent's identifier keys it,
/// then a word holding the name length (with its NUL) and the name's 22-bit hash, folding case as
/// every volume written here does, then the name and a NUL. The value names the child, when it was added, and its `DT_*` type.
#[must_use]
pub fn dir_rec(
    parent: u64,
    name: &[u8],
    file_id: u64,
    date_added: u64,
    dtype: u16,
) -> (Vec<u8>, Vec<u8>) {
    let name_len = (name.len() + 1) as u32; // includes the NUL
    let nlh = (name_len & 0x3ff) | (names::hash(name, true) << 10);
    let mut key = key_word(parent, rec::DIR_REC).to_le_bytes().to_vec();
    key.extend_from_slice(&nlh.to_le_bytes());
    key.extend_from_slice(name);
    key.push(0);
    let mut val = Vec::with_capacity(18);
    val.extend_from_slice(&file_id.to_le_bytes());
    val.extend_from_slice(&date_added.to_le_bytes());
    val.extend_from_slice(&dtype.to_le_bytes());
    (key, val)
}

/// The two records a freshly made volume's root directory (inode 2) and private directory (inode
/// 3) and their two directory entries amount to, in key order, every time set to `t` nanoseconds.
///
/// A new APFS volume holds exactly these four records: the root directory's entry for
/// `private-dir`, its entry for `root`, the root inode, and the private-directory inode. Both
/// directories are `drwxr-xr-x`, owned by root, parented to inode 1, and carry their own name as
/// a NAME extended field.
#[must_use]
pub fn empty_volume_records(t: u64) -> Vec<(Vec<u8>, Vec<u8>)> {
    let dir = |oid: u64, name: &[u8], mode: u16| {
        let mut i = new_inode(1, oid, mode, t);
        i.xfields.push(name_xfield(name));
        inode(oid, &i)
    };
    // The root directory is `drwxr-xr-x`, the private directory `drw-r--r--`.
    let mut recs = vec![
        dir_rec(1, b"private-dir", 3, t, DT_DIR),
        dir_rec(1, b"root", 2, t, DT_DIR),
        dir(2, b"root", 0o040755),
        dir(3, b"private-dir", 0o040644),
    ];
    recs.sort_by(|a, b| crate::fs::compare_keys(&a.0, &b.0));
    recs
}
