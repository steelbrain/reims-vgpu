//! Canonicalising an unsealed system volume's file-system records into the form the seal covers:
//! every timestamp set to the mtree time `T`, write generations and stream byte counters fixed,
//! file extents taken out of the tree (they move to the physical file-extent tree), and the
//! per-segment content hashes (`file_info`) added. Measured against Apple's sealed system volumes
//! of macOS 14 to 27: every inode time, every directory-entry `date_added`, and the data-stream
//! and attribute-stream byte counters become constants, and the tree holds no file extents.

use crate::fs::{self, INODE_FIXED, xf};
use crate::le::{u16_at, u64_at};
use crate::ondisk::rec;
use crate::seal::Record;

/// The data-stream and attribute-stream byte counters a sealed volume records: both one.
const STREAM_COUNTER: u64 = 1;
/// A sealed inode's write generation.
const WRITE_GEN: u32 = 1;

/// Set the little-endian `u64` at `off` in `v`, if it fits.
fn put_u64(v: &mut [u8], off: usize, x: u64) {
    if off + 8 <= v.len() {
        v[off..off + 8].copy_from_slice(&x.to_le_bytes());
    }
}

fn put_u32(v: &mut [u8], off: usize, x: u32) {
    if off + 4 <= v.len() {
        v[off..off + 4].copy_from_slice(&x.to_le_bytes());
    }
}

/// Canonicalise an inode value in place to time `t` (nanoseconds): its four timestamps, its
/// write generation, and the byte counters of its data-stream extended field.
fn canon_inode(v: &mut [u8], t: u64) {
    if v.len() < INODE_FIXED {
        return;
    }
    // create, modify, change, access times.
    for off in [16, 24, 32, 40] {
        put_u64(v, off, t);
    }
    // write_generation_counter.
    put_u32(v, 64, WRITE_GEN);
    // The data-stream extended field (xf kind DSTREAM) carries total_bytes_written at +24 and
    // total_bytes_read at +32 within its 40-byte j_dstream_t; set both to one. Walk the xfields
    // to find the field's byte range in the raw value.
    let xf_blob = &v[INODE_FIXED..];
    if xf_blob.len() < 4 {
        return;
    }
    let n = usize::from(u16_at(xf_blob, 0));
    let mut data = 4 + n * 4;
    let mut found: Option<usize> = None;
    for i in 0..n {
        let h = 4 + i * 4;
        if h + 4 > xf_blob.len() {
            break;
        }
        let kind = xf_blob[h];
        let size = usize::from(u16_at(xf_blob, h + 2));
        if data + size > xf_blob.len() {
            break;
        }
        if kind == xf::DSTREAM {
            found = Some(INODE_FIXED + data);
        }
        data += size.div_ceil(8) * 8;
    }
    if let Some(ds) = found {
        put_u64(v, ds + 24, STREAM_COUNTER);
        put_u64(v, ds + 32, STREAM_COUNTER);
    }
}

/// Canonicalise a directory-entry value in place: its `date_added` becomes `t`.
fn canon_dir_rec(v: &mut [u8], t: u64) {
    put_u64(v, 8, t);
}

/// Canonicalise an attribute value in place: a stream attribute's data-stream byte counters
/// become one. The value is flags(2) + len(2) + data; a stream attribute's data is the stream
/// identifier (8) then a j_dstream_t whose total_bytes_written is at +24 and total_bytes_read at
/// +32, i.e. offsets 36 and 44 of the value.
fn canon_xattr(v: &mut [u8], block_size: u64) {
    if v.len() < 4 {
        return;
    }
    let flags = u16_at(v, 0);
    if flags & fs::XATTR_DATA_STREAM == 0 {
        return;
    }
    // j_dstream_t within the value: size at +12, allocated_size at +20. Sealing tightens the
    // allocated size to the size rounded up to a block (an unsealed stream may over-allocate).
    let size = u64_at(v, 12);
    let alloced = size.div_ceil(block_size) * block_size;
    put_u64(v, 20, alloced);
    put_u64(v, 36, STREAM_COUNTER);
    put_u64(v, 44, STREAM_COUNTER);
}

/// Canonicalise a key-ordered record stream: patch inode, directory-entry and stream-attribute
/// values to the sealed constants, and drop file-extent records (they move to the file-extent
/// tree). `t` is the mtree time in nanoseconds. The `file_info` content hashes are added
/// separately (they need the files' decoded content). The result stays in key order.
#[must_use]
pub fn canonicalize(records: &[Record], t: u64, block_size: u64) -> Vec<Record> {
    let mut out = Vec::with_capacity(records.len());
    for r in records {
        let ty = fs::key_header(&r.key).1;
        if ty == rec::FILE_EXTENT {
            continue;
        }
        let mut val = r.val.clone();
        match ty {
            rec::INODE => canon_inode(&mut val, t),
            rec::DIR_REC => canon_dir_rec(&mut val, t),
            rec::XATTR => canon_xattr(&mut val, block_size),
            _ => {}
        }
        out.push(Record {
            key: r.key.clone(),
            val,
        });
    }
    out
}

/// A sealed volume hashes each data stream's content in 16 KiB segments.
pub const SEGMENT: usize = 16 * 1024;

/// The `file_info` records for a data stream of `content` bytes, keyed by `stream_id`: one per
/// 16 KiB segment, its value the SHA-256 of the segment zero-padded to whole `block_size` blocks,
/// after a 16-bit block count and the hash length (Apple File System Reference, "Sealed Volumes";
/// the segment and padding are measured against Apple's sealed system volumes).
#[must_use]
pub fn file_infos(stream_id: u64, content: &[u8], block_size: usize) -> Vec<Record> {
    use sha2::{Digest, Sha256};
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < content.len() {
        let end = (off + SEGMENT).min(content.len());
        let seg = &content[off..end];
        let blocks = seg.len().div_ceil(block_size);
        let mut buf = vec![0u8; blocks * block_size];
        buf[..seg.len()].copy_from_slice(seg);
        let hash: [u8; 32] = Sha256::digest(&buf).into();
        let mut key = Vec::with_capacity(16);
        key.extend_from_slice(&fs::key_word(stream_id, rec::FILE_INFO).to_le_bytes());
        key.extend_from_slice(&((1u64 << 56) | off as u64).to_le_bytes());
        let mut val = Vec::with_capacity(35);
        val.extend_from_slice(&(blocks as u16).to_le_bytes());
        val.push(32);
        val.extend_from_slice(&hash);
        out.push(Record { key, val });
        off = end;
    }
    out
}

/// The content stream a file's `file_info` hashes, and its stream identifier: an uncompressed
/// file's data stream (keyed by the inode id), or a resource-fork-compressed file's decoded
/// content (keyed by the resource fork's stream id). `None` for a directory, a symbolic link, an
/// empty file, or an inline-compressed file (whose content is in its attribute, already hashed as
/// part of the tree, not in a data stream). `read` returns a file's decoded content.
pub fn file_stream<E>(
    oid: u64,
    inode_val: &[u8],
    xattrs: &[(Vec<u8>, Vec<u8>)],
    read: impl FnOnce() -> Result<Vec<u8>, E>,
) -> Result<Option<(u64, Vec<u8>)>, E> {
    let Some(inode) = fs::Inode::parse(inode_val) else {
        return Ok(None);
    };
    if inode.mode & 0o170000 != 0o100000 {
        return Ok(None);
    }
    let compressed = inode.bsd_flags & crate::decmpfs::UF_COMPRESSED != 0;
    if !compressed {
        let content = read()?;
        return Ok((!content.is_empty()).then_some((oid, content)));
    }
    // A compressed file: its decmpfs header says whether its content is in the resource fork.
    let header = xattrs
        .iter()
        .find(|(k, _)| fs::xattr_name(k) == crate::decmpfs::XATTR)
        .and_then(|(_, v)| match fs::parse_xattr(v)?.1 {
            fs::XattrData::Embedded(d) => crate::decmpfs::Header::parse(&d),
            fs::XattrData::Stream(..) => None,
        });
    let Some(header) = header else {
        return Ok(None);
    };
    if !header.in_resource_fork() {
        return Ok(None);
    }
    let fork_id = xattrs
        .iter()
        .find(|(k, _)| fs::xattr_name(k) == crate::decmpfs::RESOURCE_FORK)
        .and_then(|(_, v)| match fs::parse_xattr(v)?.1 {
            fs::XattrData::Stream(id, _) => Some(id),
            fs::XattrData::Embedded(_) => None,
        });
    let Some(fork_id) = fork_id else {
        return Ok(None);
    };
    let content = read()?;
    Ok((!content.is_empty()).then_some((fork_id, content)))
}

/// The extents a file-extent record names, for building the physical file-extent tree the seal
/// does not cover: (stream id, logical offset, length, flags, physical block).
#[must_use]
pub fn file_extent(key: &[u8], val: &[u8]) -> (u64, u64, u64, u8, u64) {
    let stream = fs::key_header(key).0;
    let logical = u64_at(key, 8);
    let lf = u64_at(val, 0);
    (
        stream,
        logical,
        lf & 0x00ff_ffff_ffff_ffff,
        (lf >> 56) as u8,
        u64_at(val, 8),
    )
}

/// A run of a source stream: `len` bytes from source block `phys`, or a hole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceRun {
    pub len: u64,
    pub phys: Option<u64>,
}

/// One data stream of a sealed volume: its identifier (an inode's private identifier, or an
/// attribute stream's), the inode that owns it, the blocks it is given (its allocated size, as
/// the seal records it), its size in bytes, and where its bytes are in the source volume.
#[derive(Clone, Debug)]
pub struct SealedStream {
    pub id: u64,
    pub owner: u64,
    pub blocks: u64,
    pub size: u64,
    /// The source's runs over the stream's `size` bytes, in order: `None` a hole.
    pub runs: Vec<SourceRun>,
}

/// An unsealed system volume made ready to seal: its canonical records in key order, the
/// `file_info` hashes among them, its data streams in the order of their first block in the
/// source, and what its superblock records.
pub struct SealedSet {
    pub records: Vec<Record>,
    pub streams: Vec<SealedStream>,
    pub counts: crate::write::volume::Counts,
    pub next_obj_id: u64,
    pub next_doc_id: u32,
    /// How many inodes share another's data stream (clones); the stream is given once.
    pub shared_streams: u64,
}

/// The most [`sealed_set_until`] reads of a file's content before it asks again whether to stop.
const PIECE: usize = 8 << 20;

/// Read `vol`, an unsealed system volume, into the set its seal covers at mtree time `t`
/// (nanoseconds): every record canonicalised ([`canonicalize`]), each regular file's content
/// hashed into its `file_info` records ([`file_stream`], [`file_infos`]), and its data streams
/// gathered from the file extents the seal leaves out.
///
/// It asks `stop` before each file's content is read and between the pieces of at
/// most 8 MiB (`PIECE`) each read is made in: once it answers yes, nothing more is read, and the
/// read fails as interrupted ([`std::io::ErrorKind::Interrupted`]). A restore stops its seal this
/// way at Ctrl-C or SIGTERM. The files' contents are decoded and hashed on one thread fewer than
/// the host runs at once, and at least one, while this thread reads them ([`sealed_set_on`]).
///
/// `read` hears how many bytes of the files' content are read, as the volume stores them, and of
/// how many, on the calling thread: after each piece, and as the reading ends, when they are equal.
///
/// # Errors
///
/// The volume's records or a file's content fail their checks, and the stop.
pub fn sealed_set_until(
    vol: &crate::Volume,
    t: u64,
    stop: &dyn Fn() -> bool,
    read: &dyn Fn(u64, u64),
) -> crate::Result<SealedSet> {
    let host = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    sealed_set_on(vol, t, stop, read, host.saturating_sub(1))
}

/// The most bytes of file content [`sealed_set_on`] holds at once: the files read and not yet
/// hashed, a compressed file's decoded content counted with its stored bytes. A file bigger than
/// this is read once nothing else is held. 512 MiB, the same on every host, bounds what hashing
/// on several threads adds to a restore's memory over hashing on one, which holds one file and
/// its decoded content at a time: a restore's peak is to grow by about 1 GiB at most. It holds
/// thousands of a system volume's files at once (27.3's main container: 256,585 files of
/// 25.0 GB, about 97 KB each), enough to keep every worker busy while the reading goes on.
const HASH_BUDGET: u64 = 512 << 20;

/// [`sealed_set_until`], with the files' contents decoded and hashed on `workers` threads (at least
/// one, and no more than `HASH_BUDGET` holds a piece of 8 MiB for each), while the calling thread
/// reads them in order, asks `stop` and tells `read` as [`sealed_set_until`] says: both are called
/// on the calling thread alone, and every read is made there. Each file's records are kept by its
/// place in that order and joined in it, so the set is the same on any number of threads; where
/// files fail, the first of them in that order gives the error, as on one thread.
///
/// # Errors
///
/// As [`sealed_set_until`]'s.
pub fn sealed_set_on(
    vol: &crate::Volume,
    t: u64,
    stop: &dyn Fn() -> bool,
    read: &dyn Fn(u64, u64),
    workers: usize,
) -> crate::Result<SealedSet> {
    use std::cell::Cell;
    use std::collections::HashMap;

    let c = vol.container();
    let bs = u64::from(c.block_size());
    let source = vol.fs_tree_records()?;

    // Each stream's extents, each inode's value and attributes.
    let mut extents: HashMap<u64, Vec<fs::FileExtent>> = HashMap::new();
    let mut inodes: Vec<(u64, usize)> = Vec::new();
    let mut xattrs: HashMap<u64, Vec<usize>> = HashMap::new();
    for (i, (k, v)) in source.iter().enumerate() {
        let (oid, ty) = fs::key_header(k);
        match ty {
            rec::FILE_EXTENT => {
                if k.len() < 16 || v.len() < 24 {
                    return Err(crate::corrupt(0, "short file extent record"));
                }
                extents
                    .entry(oid)
                    .or_default()
                    .push(fs::FileExtent::parse(k, v));
            }
            rec::INODE => inodes.push((oid, i)),
            rec::XATTR => xattrs.entry(oid).or_default().push(i),
            _ => {}
        }
    }
    for x in extents.values_mut() {
        x.sort_by_key(|e| e.logical);
    }
    let runs_of = |id: u64, size: u64| -> Vec<SourceRun> {
        let mut out = Vec::new();
        let mut at = 0u64;
        for e in extents.get(&id).map_or(&[][..], Vec::as_slice) {
            if e.logical >= size {
                break;
            }
            if e.logical > at {
                out.push(SourceRun {
                    len: e.logical - at,
                    phys: None,
                });
                at = e.logical;
            }
            let len = e.len.min(size - at);
            out.push(SourceRun {
                len,
                phys: (e.phys != 0).then_some(e.phys),
            });
            at += len;
        }
        if at < size {
            out.push(SourceRun {
                len: size - at,
                phys: None,
            });
        }
        out
    };
    // The files' content read so far, and in all once the files are listed below.
    let (done_all, total_all) = (Cell::new(0u64), Cell::new(0u64));
    let read_on = |n: u64| {
        done_all.set(done_all.get() + n);
        read(done_all.get(), total_all.get());
    };
    let read_runs = |runs: &[SourceRun]| -> crate::Result<Vec<u8>> {
        let total: u64 = runs.iter().map(|r| r.len).sum();
        let mut out = vec![
            0u8;
            usize::try_from(total).map_err(|_| crate::Error::Unsupported(
                format!("a stream of {total} bytes")
            ))?
        ];
        let mut at = 0usize;
        for r in runs {
            let n = r.len as usize;
            if let Some(p) = r.phys {
                let mut done = 0;
                while done < n {
                    if stop() {
                        return Err(stopped());
                    }
                    let m = (n - done).min(PIECE);
                    c.read_bytes(p, done as u64, &mut out[at + done..at + done + m])?;
                    done += m;
                    read_on(m as u64);
                }
            } else {
                read_on(r.len);
            }
            at += n;
        }
        Ok(out)
    };

    // The streams: each inode's data stream and each attribute's, given once.
    let mut streams: HashMap<u64, SealedStream> = HashMap::new();
    let mut shared_streams = 0u64;
    for &(oid, i) in &inodes {
        let Some(inode) = fs::Inode::parse(&source[i].1) else {
            continue;
        };
        if let Some(d) = inode.dstream() {
            if streams.contains_key(&inode.private_id) {
                shared_streams += 1;
                continue;
            }
            streams.insert(
                inode.private_id,
                SealedStream {
                    id: inode.private_id,
                    owner: oid,
                    blocks: d.alloced_size.div_ceil(bs),
                    size: d.size,
                    runs: runs_of(inode.private_id, d.size),
                },
            );
        }
        for &x in xattrs.get(&oid).map_or(&[][..], Vec::as_slice) {
            if let Some((_, fs::XattrData::Stream(id, d))) = fs::parse_xattr(&source[x].1) {
                // The seal tightens an attribute stream's allocation to its size ([`canon_xattr`]).
                streams.entry(id).or_insert_with(|| SealedStream {
                    id,
                    owner: oid,
                    blocks: d.size.div_ceil(bs),
                    size: d.size,
                    runs: runs_of(id, d.size),
                });
            }
        }
    }
    let mut streams: Vec<SealedStream> = streams.into_values().collect();
    let first = |s: &SealedStream| s.runs.iter().find_map(|r| r.phys).unwrap_or(u64::MAX);
    streams.sort_by_key(|s| (first(s), s.id));

    // The file_info hashes, files read in the order of their first block in the source, a
    // compressed file's the first of its resource fork, where its content is. An IPSW's image is
    // read through an archive of segments, each decoded whole, so any other order decodes a
    // segment again for each file read after it left the reader's cache.
    let by_id: HashMap<u64, usize> = streams.iter().enumerate().map(|(n, s)| (s.id, n)).collect();
    let mut files: Vec<(u64, u64, usize)> = Vec::new();
    for &(oid, i) in &inodes {
        let Some(inode) = fs::Inode::parse(&source[i].1) else {
            continue;
        };
        if inode.mode & 0o170000 != 0o100000 {
            continue;
        }
        let content = if inode.bsd_flags & crate::decmpfs::UF_COMPRESSED == 0 {
            inode.dstream().map(|d| (inode.private_id, d.size))
        } else {
            let own = xattrs.get(&oid).map_or(&[][..], Vec::as_slice);
            own.iter().find_map(|&x| {
                let (k, v) = &source[x];
                match fs::parse_xattr(v)
                    .filter(|_| fs::xattr_name(k) == crate::decmpfs::RESOURCE_FORK)
                {
                    Some((_, fs::XattrData::Stream(id, d))) => Some((id, d.size)),
                    _ => None,
                }
            })
        };
        total_all.set(total_all.get() + content.map_or(0, |(_, size)| size));
        let at = content
            .and_then(|(id, _)| by_id.get(&id))
            .map_or(u64::MAX, |&n| first(&streams[n]));
        files.push((at, oid, i));
    }
    files.sort_unstable();
    // Each file's content is read here, in that order, and decoded and hashed on the workers
    // (Hashing).
    let workers = workers.clamp(1, (HASH_BUDGET / PIECE as u64) as usize);
    let hashing = Hashing::new(files.len());
    let empty = Vec::new();
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| hashing.work(bs as usize));
        }
        // The workers end once the reading does, however it ends.
        let _close = Closing(&hashing);
        for (n, &(_, oid, i)) in files.iter().enumerate() {
            if hashing.failed() {
                return;
            }
            if stop() {
                hashing.put(n, Err(stopped()));
                return;
            }
            let ival = &source[i].1;
            let xs: Vec<(Vec<u8>, Vec<u8>)> = xattrs
                .get(&oid)
                .unwrap_or(&empty)
                .iter()
                .map(|&x| source[x].clone())
                .collect();
            let inode = fs::Inode::parse(ival).expect("parsed above");
            // What the file's job holds (its stored bytes, and a compressed file's decoded
            // content), taken from the budget before its read; and a compressed file's header
            // and resource fork, which a worker decodes.
            let mut need = 0u64;
            let mut packed: Option<(Vec<u8>, Option<Vec<u8>>)> = None;
            let stream = file_stream(oid, ival, &xs, || -> crate::Result<Vec<u8>> {
                if inode.bsd_flags & crate::decmpfs::UF_COMPRESSED == 0 {
                    let size = inode.dstream().map_or(0, |d| d.size);
                    need = size;
                    hashing.reserve(need);
                    return read_runs(&runs_of(inode.private_id, size));
                }
                let attr = |name: &[u8]| {
                    xs.iter()
                        .find(|(k, _)| fs::xattr_name(k) == name)
                        .and_then(|(_, v)| fs::parse_xattr(v))
                        .map(|x| x.1)
                };
                let Some(fs::XattrData::Embedded(header)) = attr(crate::decmpfs::XATTR) else {
                    return Err(crate::corrupt(
                        0,
                        format!("compressed file {oid} without its header"),
                    ));
                };
                let decoded = crate::decmpfs::Header::parse(&header).map_or(0, |h| h.size);
                let fork = match attr(crate::decmpfs::RESOURCE_FORK) {
                    Some(fs::XattrData::Stream(id, d)) => {
                        need = d.size.saturating_add(decoded);
                        hashing.reserve(need);
                        Some(read_runs(&runs_of(id, d.size))?)
                    }
                    Some(fs::XattrData::Embedded(b)) => {
                        need = (b.len() as u64).saturating_add(decoded);
                        hashing.reserve(need);
                        Some(b)
                    }
                    None => {
                        need = decoded;
                        hashing.reserve(need);
                        None
                    }
                };
                packed = Some((header, fork));
                // Stands for the content, which a worker decodes: what file_stream gives back
                // is the job's, and an empty content gives no records there either.
                Ok(vec![0])
            });
            match stream {
                Ok(Some((sid, bytes))) => {
                    let content = match packed {
                        Some((header, fork)) => Content::Compressed { header, fork },
                        None => Content::Plain(bytes),
                    };
                    hashing.push(Job {
                        n,
                        sid,
                        need,
                        content,
                    });
                }
                Ok(None) => {
                    hashing.release(need);
                    hashing.put(n, Ok(Vec::new()));
                }
                Err(e) => {
                    hashing.release(need);
                    hashing.put(n, Err(e));
                    return;
                }
            }
        }
    });
    let infos = hashing.records()?;
    read(total_all.get(), total_all.get());

    // The canonical records, the hashes among them, in key order.
    let mut records: Vec<Record> = Vec::with_capacity(source.len() + infos.len());
    for (k, mut v) in source {
        let ty = fs::key_header(&k).1;
        match ty {
            rec::FILE_EXTENT => continue,
            rec::INODE => canon_inode(&mut v, t),
            rec::DIR_REC => canon_dir_rec(&mut v, t),
            rec::XATTR => canon_xattr(&mut v, bs),
            _ => {}
        }
        records.push(Record { key: k, val: v });
    }
    records.extend(infos);
    records.sort_by(|a, b| fs::compare_keys(&a.key, &b.key));

    let sb = &vol.sb;
    Ok(SealedSet {
        records,
        streams,
        counts: crate::write::volume::Counts {
            files: sb.num_files,
            directories: sb.num_directories,
            symlinks: sb.num_symlinks,
            other: sb.num_other_fsobjects,
        },
        next_obj_id: sb.next_obj_id,
        next_doc_id: sb.next_doc_id,
        shared_streams,
    })
}

/// What a stopped [`sealed_set_until`] fails with.
fn stopped() -> crate::Error {
    let e = std::io::Error::new(std::io::ErrorKind::Interrupted, "the read was stopped");
    crate::Error::Io(e)
}

/// One file's content for a worker to hash: its place in the reading order, its stream, and
/// the bytes it holds of `HASH_BUDGET`.
struct Job {
    n: usize,
    sid: u64,
    need: u64,
    content: Content,
}

/// A file's content as read: an uncompressed file's own, or a compressed file's `decmpfs`
/// header and resource fork, decoded by the worker.
enum Content {
    Plain(Vec<u8>),
    Compressed {
        header: Vec<u8>,
        fork: Option<Vec<u8>>,
    },
}

/// The work [`sealed_set_on`] shares with its workers: the jobs read and not yet taken, the
/// bytes held, and each file's records (or error) by its place in the reading order.
struct Hashing {
    state: std::sync::Mutex<HashState>,
    changed: std::sync::Condvar,
}

struct HashState {
    queue: std::collections::VecDeque<Job>,
    held: u64,
    closed: bool,
    failed: bool,
    out: Vec<Option<crate::Result<Vec<Record>>>>,
}

impl Hashing {
    fn new(files: usize) -> Hashing {
        Hashing {
            state: std::sync::Mutex::new(HashState {
                queue: std::collections::VecDeque::new(),
                held: 0,
                closed: false,
                failed: false,
                out: (0..files).map(|_| None).collect(),
            }),
            changed: std::sync::Condvar::new(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Takes `need` bytes of `HASH_BUDGET`, waiting for the workers to give back enough where
    /// other files are held.
    fn reserve(&self, need: u64) {
        let mut st = self.lock();
        while st.held > 0 && st.held.saturating_add(need) > HASH_BUDGET {
            st = self
                .changed
                .wait(st)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        st.held += need;
    }

    fn release(&self, need: u64) {
        let mut st = self.lock();
        st.held -= need;
        self.changed.notify_all();
    }

    fn push(&self, job: Job) {
        self.lock().queue.push_back(job);
        self.changed.notify_all();
    }

    /// File `n`'s records, or why it has none.
    fn put(&self, n: usize, r: crate::Result<Vec<Record>>) {
        let mut st = self.lock();
        st.failed |= r.is_err();
        st.out[n] = Some(r);
    }

    fn failed(&self) -> bool {
        self.lock().failed
    }

    fn close(&self) {
        self.lock().closed = true;
        self.changed.notify_all();
    }

    /// A worker: takes jobs until the reading is done and none is left.
    fn work(&self, block_size: usize) {
        loop {
            let job = {
                let mut st = self.lock();
                loop {
                    if let Some(job) = st.queue.pop_front() {
                        break job;
                    }
                    if st.closed {
                        return;
                    }
                    st = self
                        .changed
                        .wait(st)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
            };
            let mut done = Done {
                hashing: self,
                n: job.n,
                need: job.need,
                out: None,
            };
            done.out = Some(match job.content {
                Content::Plain(c) => Ok(file_infos(job.sid, &c, block_size)),
                Content::Compressed { header, fork } => {
                    crate::decmpfs::decode(&header, fork.as_deref())
                        .map(|c| file_infos(job.sid, &c, block_size))
                }
            });
        }
    }

    /// Each file's records in the reading order, or the error of the first file in it that
    /// failed: once every worker has ended, every file before the one the reading ended at has
    /// its answer.
    fn records(self) -> crate::Result<Vec<Record>> {
        let st = self
            .state
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut infos = Vec::new();
        for out in st.out {
            match out {
                Some(Ok(r)) => infos.extend(r),
                Some(Err(e)) => return Err(e),
                None => break,
            }
        }
        Ok(infos)
    }
}

/// A job's end, also where its worker panics: its bytes given back, and its answer kept (a
/// panic's is none, which ends the reading as a failure does).
struct Done<'a> {
    hashing: &'a Hashing,
    n: usize,
    need: u64,
    out: Option<crate::Result<Vec<Record>>>,
}

impl Drop for Done<'_> {
    fn drop(&mut self) {
        let mut st = self.hashing.lock();
        st.held -= self.need;
        match self.out.take() {
            Some(r) => {
                st.failed |= r.is_err();
                st.out[self.n] = Some(r);
            }
            None => st.failed = true,
        }
        self.hashing.changed.notify_all();
    }
}

/// Closes the reading when it is dropped, however the reading ends.
struct Closing<'a>(&'a Hashing);

impl Drop for Closing<'_> {
    fn drop(&mut self) {
        self.0.close();
    }
}
