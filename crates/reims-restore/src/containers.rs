//! Writing the plan's three APFS containers into the disk, each at its partition: every volume
//! formed by reims-apfs's writer, and every file's bytes streamed from where the plan says they
//! come from — bytes the restore made, an IPSW member, an image's plaintext, or a boot object
//! stitched to its ticket (docs/design.md, "Writing the containers").

use std::cell::RefCell;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, ensure};
use reims_apfs::canon::SourceRun;
use reims_apfs::write::tree::Run;
use reims_apfs::write::{self as apfs_write, Kept, VolumeDef, fsbuild, sealed, volume};
use uuid::Uuid;

use crate::aea::AppleKeyService;
use crate::gpt::Partition;
use crate::image;
use crate::img4;
use crate::ipsw::Ipsw;
use crate::pipeline::{Event, cancelled};
use crate::plan::{self, Content, Data, Node};

/// Where the writer reads what it writes.
pub struct Sources<'a> {
    pub ipsw: &'a Ipsw,
    pub keys: &'a AppleKeyService,
    /// The system volume's root hash, once it is sealed: the boot directories' root hash
    /// objects are made from it.
    pub root_hash: Option<img4::RootHash>,
    /// When every volume records it was formatted and changed, and every entry made, in
    /// nanoseconds since 1970.
    pub t: u64,
    /// The OS version every volume's meta-crypto state records: the restored build's
    /// ([`reims_apfs::write::key_os_version`]).
    pub key_os_version: u32,
    /// The restore's cancel (Ctrl-C, SIGTERM, the interface quitting): the seal's read asks it
    /// before each file and each 8 MiB of a file, and each stream's copy before each MiB
    /// (`CHUNK`), so a container's write stops within one of them.
    pub cancel: &'a AtomicBool,
}

/// The bytes a stream's copy moves at a time.
const CHUNK: usize = 1 << 20;

/// One file's bytes, ready to stream into its blocks: held, or read front to back, `len` bytes.
enum Bytes {
    Held(Arc<[u8]>),
    Stream { len: u64, r: Box<dyn Read + Send> },
}

impl Bytes {
    fn len(&self) -> u64 {
        match self {
            Bytes::Held(h) => h.len() as u64,
            Bytes::Stream { len, .. } => *len,
        }
    }
}

/// A copied stream's bytes, read run by run from the system image (a hole reads as zeros).
struct Runs {
    src: image::Source,
    block: u64,
    runs: Vec<SourceRun>,
    at: usize,
    within: u64,
}

impl Read for Runs {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        while let Some(r) = self.runs.get(self.at) {
            if self.within == r.len {
                self.at += 1;
                self.within = 0;
                continue;
            }
            let n = (buf.len() as u64).min(r.len - self.within) as usize;
            match r.phys {
                Some(p) => self
                    .src
                    .read_exact_at(p * self.block + self.within, &mut buf[..n])?,
                None => buf[..n].fill(0),
            }
            self.within += n as u64;
            return Ok(n);
        }
        Ok(0)
    }
}

/// The system volume: the OS image's volume sealed with reims-apfs's own tree at the time its
/// canonical metadata `mtree` records (docs/design.md, "The system volume's seal"). Sets
/// `src.root_hash`, whose first hash is the seal's and the other two the IPSW's `root_hash`'s.
fn system_volume<'a>(
    v: &'a plan::Volume,
    image_name: &str,
    mtree: &str,
    root_hash: &str,
    src: &mut Sources,
    events: &mut dyn FnMut(Event),
) -> Result<(VolumeDef<'a>, Vec<Bytes>)> {
    let t = crate::mtree::root_time(&src.ipsw.read(mtree)?)
        .with_context(|| format!("read the seal's time from {mtree}"))?;
    let apple = img4::parse_im4p(&src.ipsw.read(root_hash)?)
        .and_then(|p| img4::RootHash::parse(&p.payload))
        .with_context(|| format!("read {root_hash}"))?;
    let (source, c) = image::open_container_source(src.ipsw, image_name, src.keys)?;
    let block = u64::from(c.block_size());
    ensure!(
        block == apfs_write::geometry::BLOCK_SIZE,
        "{image_name}'s blocks are {block} bytes"
    );
    let sys = c.system_volume()?;
    let cancel = src.cancel;
    let what = "Sealing the system volume";
    events(Event::Step(what.to_owned()));
    let told = RefCell::new(Told::new(what, &mut *events));
    let set = reims_apfs::canon::sealed_set_until(
        &sys,
        t,
        &|| cancel.load(Ordering::SeqCst),
        &|done, total| told.borrow_mut().at(done, total),
    );
    cancelled(cancel)?;
    let set = set.with_context(|| format!("read {image_name}'s system volume"))?;
    let tree = reims_apfs::seal::build(&set.records, 0);
    cancelled(cancel)?;
    let reims_apfs::canon::SealedSet {
        records,
        streams,
        counts,
        next_obj_id,
        next_doc_id,
        shared_streams,
    } = set;
    // Such a file's hashes go under its own number, not its data's, which no image has been seen
    // to need: the log says whether one does.
    events(Event::Note(format!(
        "{image_name}'s system volume has {shared_streams} files that share another's data"
    )));
    drop(records);
    let hash = img4::RootHash {
        hashes: [tree.root_hash, apple.hashes[1], apple.hashes[2]],
    };
    let seal = sealed::Seal {
        tree,
        streams: streams
            .iter()
            .map(|s| volume::Stream {
                id: s.id,
                owner: s.owner,
                len: s.blocks * block,
            })
            .collect(),
        snapshot: hash.snapshot_name(),
        snapshot_uuid: *Uuid::new_v4().as_bytes(),
        inum: next_obj_id,
        next_doc_id,
    };
    src.root_hash = Some(hash);
    // Each stream's bytes, and zeros to the end of its blocks: a sealed file's last segment is
    // hashed zero-padded to whole blocks.
    let bytes = streams
        .into_iter()
        .map(|s| {
            let len = s.blocks * block;
            ensure!(
                s.size <= len,
                "stream {} holds {} bytes in {len}",
                s.id,
                s.size
            );
            let mut runs = s.runs;
            if len > s.size {
                runs.push(SourceRun {
                    len: len - s.size,
                    phys: None,
                });
            }
            Ok(Bytes::Stream {
                len,
                r: Box::new(Runs {
                    src: source.clone(),
                    block,
                    runs,
                    at: 0,
                    within: 0,
                }),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let group = v.group.map_or([0; 16], |g| *g.as_bytes());
    let def = VolumeDef::sealed(v.name, *v.uuid.as_bytes(), group, counts, seal);
    Ok((def, bytes))
}

/// Where a file's bytes come from, opened.
fn open_data(data: &Data, src: &Sources) -> Result<Bytes> {
    Ok(match data {
        Data::Bytes(b) => Bytes::Held(b.clone()),
        Data::Member(m) => Bytes::Stream {
            len: src.ipsw.member(m)?.size,
            r: src.ipsw.reader(m)?,
        },
        Data::Plain(m) => {
            let (len, r) = image::plain_stream(src.ipsw, m, src.keys)?;
            Bytes::Stream { len, r }
        }
        Data::Stitched {
            component,
            member,
            manifest,
        } => {
            let out = img4::personalize(component, &src.ipsw.read(member)?, manifest)
                .with_context(|| format!("stitch {component} from {member}"))?;
            Bytes::Held(out.into())
        }
        Data::SealedRootHash { manifest } => {
            let seal = src
                .root_hash
                .as_ref()
                .context("a boot directory's root hash before the system volume is sealed")?;
            let out = img4::stitch_img4(&seal.system_im4p(), manifest);
            Bytes::Held(out.into())
        }
    })
}

/// A volume of the plan's entries: the writer's description of it, and the bytes of each of its
/// data streams, in the order of the streams.
fn entries_volume<'a>(
    v: &'a plan::Volume,
    entries: &[plan::Entry],
    src: &Sources,
) -> Result<(VolumeDef<'a>, Vec<Bytes>)> {
    let mut items = Vec::with_capacity(entries.len());
    let mut bytes: Vec<Option<Bytes>> = Vec::with_capacity(entries.len());
    for e in entries {
        let (kind, b) = match &e.node {
            Node::Dir => (fsbuild::Kind::Dir, None),
            Node::File(d) => {
                let b = open_data(d, src).with_context(|| format!("{}/{}", v.name, e.path))?;
                (fsbuild::Kind::File { len: b.len() }, Some(b))
            }
            Node::Symlink(t) => (fsbuild::Kind::Symlink(t.as_bytes().to_vec()), None),
            Node::Clone(of) => (fsbuild::Kind::Clone(of.clone()), None),
        };
        items.push(fsbuild::Item {
            path: e.path.clone(),
            kind,
            mode: e.mode,
            uid: e.uid,
            gid: e.gid,
        });
        bytes.push(b);
    }
    let built = fsbuild::build(&items, src.t).with_context(|| format!("lay out {}", v.name))?;
    let streams = built
        .stream_items
        .iter()
        .map(|&i| {
            bytes[i]
                .take()
                .context("a stream for an entry without bytes")
        })
        .collect::<Result<Vec<_>>>()?;
    let mut def = VolumeDef::of(v.name, *v.uuid.as_bytes(), v.role as u16, built);
    def.group = v.group.map_or([0; 16], |g| *g.as_bytes());
    Ok((def, streams))
}

/// How far a long step is, told as [`Event::Progress`]: at each [`CHUNK`] or more on, and at the
/// end.
struct Told<'a> {
    what: &'a str,
    events: &'a mut dyn FnMut(Event),
    said: u64,
}

impl<'a> Told<'a> {
    fn new(what: &'a str, events: &'a mut dyn FnMut(Event)) -> Told<'a> {
        let said = 0;
        Told { what, events, said }
    }

    fn at(&mut self, done: u64, total: u64) {
        if done - self.said >= CHUNK as u64 || done == total && done > self.said {
            self.said = done;
            (self.events)(Event::Progress {
                what: self.what.to_owned(),
                done,
                total,
            });
        }
    }
}

/// Copy a stream's `len` bytes from `r` into its `runs` of blocks, in order, in the container that
/// starts at byte `base` of `disk`: exactly as many as it gave, or an error.
fn copy_runs(
    r: &mut dyn Read,
    disk: &mut File,
    base: u64,
    runs: &[Run],
    len: u64,
    cancel: &AtomicBool,
    wrote: &mut dyn FnMut(u64),
) -> Result<()> {
    let block = apfs_write::geometry::BLOCK_SIZE;
    let mut left = len;
    for run in runs {
        let n = left.min((run.end - run.start) * block);
        disk.seek(SeekFrom::Start(base + run.start * block))?;
        copy_exact(r, disk, n, cancel, wrote)?;
        left -= n;
    }
    ensure!(left == 0, "a stream of {len} bytes past its blocks");
    // Nothing past the length the stream gave.
    let mut probe = [0u8; 1];
    ensure!(
        matches!(r.read(&mut probe), Ok(0)),
        "a stream runs past the {len} bytes it gave"
    );
    Ok(())
}

/// Copy exactly `len` bytes from `r` to `w`, a [`CHUNK`] at a time, telling `wrote` of each and
/// failing before the next once `cancel` is set.
fn copy_exact(
    r: &mut dyn Read,
    w: &mut File,
    len: u64,
    cancel: &AtomicBool,
    wrote: &mut dyn FnMut(u64),
) -> Result<()> {
    let mut buf = vec![0u8; CHUNK];
    let mut left = len;
    while left > 0 {
        cancelled(cancel)?;
        let n = (buf.len() as u64).min(left) as usize;
        r.read_exact(&mut buf[..n])?;
        w.write_all(&buf[..n])?;
        left -= n as u64;
        wrote(n as u64);
    }
    Ok(())
}

/// Write the container of `volumes` at `part` of `disk`. Sealing a system volume sets
/// `src.root_hash`, which the volumes after it that hold boot directories need. The seal is a step
/// of `events`, and the write one it calls `what`; each tells how far it is, the seal by the
/// content it has read and the write by the bytes it has written. With `kept`, the container is
/// formed around the volumes and blocks `kept` names of the one at `part`, which stay as they are.
///
/// # Errors
///
/// An entry the writer cannot lay out, a source that cannot be read, volumes that do not fit
/// the partition, or a write that fails.
pub fn write_container(
    disk: &mut File,
    what: &str,
    part: &Partition,
    volumes: &[plan::Volume],
    kept: Option<&Kept>,
    src: &mut Sources,
    events: &mut dyn FnMut(Event),
) -> Result<()> {
    let block = apfs_write::geometry::BLOCK_SIZE;
    let block_count = part.len() / block;
    let mut defs = Vec::with_capacity(volumes.len());
    let mut all_bytes = Vec::with_capacity(volumes.len());
    for v in volumes {
        match &v.content {
            Content::Entries(entries) => {
                let (def, bytes) = entries_volume(v, entries, src)?;
                defs.push(def);
                all_bytes.push(bytes);
            }
            Content::SealedSystem {
                image,
                mtree,
                root_hash,
            } => {
                let (def, bytes) = system_volume(v, image, mtree, root_hash, src, events)
                    .with_context(|| format!("seal {}", v.name))?;
                if let Some(h) = &src.root_hash {
                    let hex: String = h.hashes[0].iter().map(|b| format!("{b:02x}")).collect();
                    events(Event::Note(format!(
                        "sealed {}: its root hash is {hex}",
                        v.name
                    )));
                }
                defs.push(def);
                all_bytes.push(bytes);
            }
        }
    }
    cancelled(src.cancel)?;
    let formed = apfs_write::container(
        block_count,
        *Uuid::new_v4().as_bytes(),
        src.t,
        src.key_os_version,
        defs,
        kept,
    )
    .context("lay out the container")?;
    // The log's line between the seal's read, which ends with the layout, and the copy.
    let structures = formed.blocks.len();
    let files: usize = all_bytes.iter().map(Vec::len).sum();
    let bytes: u64 = all_bytes.iter().flatten().map(Bytes::len).sum();
    events(Event::Note(format!(
        "laid out the container: writing {structures} blocks, then {files} files of {bytes} bytes"
    )));
    events(Event::Step(what.to_owned()));
    let total = formed
        .blocks
        .iter()
        .map(|(_, b)| b.len() as u64)
        .sum::<u64>()
        + bytes;
    let mut told = Told::new(what, events);
    let mut done = 0;
    let mut wrote = |n: u64| {
        done += n;
        told.at(done, total);
    };
    let base = part.offset();
    for (addr, b) in &formed.blocks {
        disk.seek(SeekFrom::Start(base + addr * block))?;
        disk.write_all(b)?;
        wrote(b.len() as u64);
    }
    for ((v, streams), bytes) in volumes.iter().zip(&formed.stream_blocks).zip(all_bytes) {
        for (runs, b) in streams.iter().zip(bytes) {
            let len = b.len();
            let mut r: Box<dyn Read + Send> = match b {
                Bytes::Held(h) => Box::new(std::io::Cursor::new(h)),
                Bytes::Stream { r, .. } => r,
            };
            copy_runs(&mut r, disk, base, runs, len, src.cancel, &mut wrote)
                .with_context(|| format!("write {}'s files", v.name))?;
        }
    }
    disk.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;

    /// A stream of `left` bytes that sets `cancel` as soon as it gives any: a Ctrl-C or SIGTERM
    /// arriving while a file's bytes are copied into the disk.
    struct CancelledMidway<'a> {
        left: u64,
        given: u64,
        cancel: &'a AtomicBool,
    }

    impl Read for CancelledMidway<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = (buf.len() as u64).min(self.left) as usize;
            buf[..n].fill(0x5a);
            self.left -= n as u64;
            self.given += n as u64;
            self.cancel.store(true, Ordering::SeqCst);
            Ok(n)
        }
    }

    /// A stream's copy into the disk, which every file write_container writes goes through (the
    /// sealed system volume's among them), stops at the chunk after a cancel: it fails as a
    /// cancelled restore, with one chunk written and the rest of the stream left unread.
    #[test]
    fn a_streams_copy_stops_within_a_chunk_of_a_cancel() {
        let cancel = AtomicBool::new(false);
        let len = 64 * CHUNK as u64;
        let mut r = CancelledMidway {
            left: len,
            given: 0,
            cancel: &cancel,
        };
        let name = format!("reims-restore-copy-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        let mut w = File::create(&path).unwrap();
        let mut told = 0;
        let e = copy_exact(&mut r, &mut w, len, &cancel, &mut |n| told += n).unwrap_err();
        let written = w.metadata().unwrap().len();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(format!("{e:#}"), "the restore was cancelled");
        assert_eq!(r.given, CHUNK as u64, "one chunk read");
        assert_eq!(written, CHUNK as u64, "one chunk written");
        assert_eq!(told, CHUNK as u64, "one chunk told of");
    }

    /// A container's write is one step that tells how much of it is in the disk, from its first
    /// chunk to all of it: its structures and every file's bytes, those the restore holds and those
    /// it streams from the IPSW alike.
    #[test]
    fn a_containers_write_tells_how_far_it_is() {
        use crate::ipsw::tests::{tempfile_path::TempPath, zip_with};
        let (held, streamed) = (3 * CHUNK + 5, 5 * CHUNK + 7);
        let zip = zip_with(&[("a.bin", &vec![7; streamed], false)]);
        let ipsw = Ipsw::open(&zip.0).unwrap();
        let entry = |path: &str, data| plan::Entry {
            path: path.to_owned(),
            node: Node::File(data),
            mode: 0o644,
            uid: 0,
            gid: 0,
        };
        let volume = plan::Volume {
            name: "Recovery",
            role: plan::Role::Recovery,
            uuid: Uuid::new_v4(),
            group: None,
            content: Content::Entries(vec![
                entry("held", Data::Bytes(vec![9; held].into())),
                entry("streamed", Data::Member("a.bin".to_owned())),
            ]),
        };
        let part = Partition {
            kind: Uuid::nil(),
            guid: Uuid::new_v4(),
            name: "test",
            first: 0,
            last: (500 << 20) / crate::gpt::SECTOR - 1,
        };
        let mut src = Sources {
            ipsw: &ipsw,
            keys: &AppleKeyService::default(),
            root_hash: None,
            t: apfs_write::FORMAT_TIME,
            key_os_version: 0,
            cancel: &AtomicBool::new(false),
        };
        let disk = TempPath::new("img");
        let mut seen = Vec::new();
        write_container(
            &mut File::create(&disk.0).unwrap(),
            "Writing it",
            &part,
            &[volume],
            None,
            &mut src,
            &mut |e| seen.push(e),
        )
        .unwrap();
        seen.retain(|e| !matches!(e, Event::Note(_)));
        assert_eq!(seen.remove(0), Event::Step("Writing it".to_owned()));
        let told: Vec<(u64, u64)> = seen
            .iter()
            .map(|e| match e {
                Event::Progress { what, done, total } if what == "Writing it" => (*done, *total),
                e => panic!("{e:?}"),
            })
            .collect();
        let total = told[0].1;
        assert!(total > (held + streamed) as u64, "{told:?}");
        assert!(told.iter().all(|t| t.1 == total), "{told:?}");
        assert!(told.windows(2).all(|w| w[0].0 < w[1].0), "{told:?}");
        // The held file is written whole, the streamed one a chunk at a time.
        assert!(told.len() >= 6, "{told:?}");
        assert_eq!(told.last().unwrap().0, total);
    }
}
