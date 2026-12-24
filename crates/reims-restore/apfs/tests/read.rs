//! Reading containers ferrosys formats: a System volume found among a volume group, files by
//! path through symbolic links and folded case, every compressed layout, a GPT disk, and the
//! refusals.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use reims_apfs::ondisk::apfs;
use reims_apfs::source::ReadAt;
use reims_apfs::{Error, open};

mod common;
use common::*;

#[test]
fn reads_files_by_path_from_the_system_volume() {
    let image = container();
    let c = open(source(image.clone())).unwrap();
    assert_eq!(c.base(), 0);
    let v = c.system_volume().unwrap();
    assert_eq!(
        (v.index, v.name(), v.role()),
        (1, "Macintosh HD", apfs::ROLE_SYSTEM)
    );
    let want = noise(300_000, 1);
    assert_eq!(v.read_file(BOOTER).unwrap(), want);
    // Through the framework's links, an absolute link, `..`, and folded case.
    assert_eq!(
        v.read_file(&format!("{FRAMEWORK}/Resources/AVPBooter.vmapple2.bin"))
            .unwrap(),
        want
    );
    assert_eq!(
        v.read_file(
            "/abs/Frameworks/Virtualization.framework/Versions/A/Resources/AVPBooter.vmapple2.bin"
        )
        .unwrap(),
        want
    );
    assert_eq!(v.read_file(&format!("/c/../{BOOTER}")).unwrap(), want);
    assert_eq!(v.read_file(&BOOTER.to_uppercase()).unwrap(), want);
    // Its extents, read from the source, are its content.
    let e = v.lookup(BOOTER).unwrap();
    assert!(e.is_file() && !e.is_compressed());
    let mut got = Vec::new();
    for x in v.extents(&e).unwrap() {
        assert_eq!(x.logical, got.len() as u64);
        got.extend_from_slice(&image.get(x.offset.unwrap(), x.len as usize));
    }
    assert_eq!(got, want);
    assert_eq!(v.read_file("/empty").unwrap(), b"");
    // The other volume.
    let d = c.volume(0).unwrap();
    assert_eq!(d.read_file("/marker").unwrap(), b"data");
    assert!(d.lookup("/System").is_err());
}

#[test]
fn finds_every_name_of_a_directory_spanning_many_nodes() {
    let c = open(source(container())).unwrap();
    let v = c.system_volume().unwrap();
    for i in [0, 1, 777, 2500, MANY - 2, MANY - 1] {
        assert_eq!(
            v.read_file(&format!("/many/f{i:05}")).unwrap(),
            format!("{i}").into_bytes(),
            "f{i:05}"
        );
    }
    assert!(matches!(
        v.lookup(&format!("/many/f{MANY:05}")),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn decodes_every_compressed_layout() {
    let c = open(source(container())).unwrap();
    let v = c.system_volume().unwrap();
    for (path, content, _) in compressed() {
        let e = v.lookup(path).unwrap();
        assert!(e.is_compressed(), "{path}");
        assert_eq!(v.read_file(path).unwrap(), content, "{path}");
    }
}

/// A disk with a container formatted into the one partition of its table opens at that partition,
/// in sectors of 512 bytes or 4 KiB; with a bit of the table's header or of its entries flipped,
/// it is refused.
#[test]
fn opens_the_apfs_partition_of_a_gpt_disk() {
    for ss in [512u64, 4096] {
        let first = 2048u64;
        let mut disk = Sparse::new((first + CONTAINER / ss + 2048) * ss);
        write_gpt(&mut disk, ss, first, first + CONTAINER / ss - 1);
        disk.base = first * ss;
        format_into(&mut disk);
        disk.base = 0;
        for (at, what) in [(ss + 24, "header"), (2 * ss + 32, "entries")] {
            let mut disk = disk.clone();
            disk.page(at)[(at % PAGE) as usize] ^= 1;
            let e = open(source(disk)).unwrap_err().to_string();
            assert!(e.contains(what), "{e}");
        }
        let c = open(source(disk)).unwrap();
        assert_eq!(c.base(), first * ss);
        let v = c.system_volume().unwrap();
        assert_eq!(v.read_file(BOOTER).unwrap(), noise(300_000, 1));
        let e = v.lookup(BOOTER).unwrap();
        assert!(
            v.extents(&e)
                .unwrap()
                .iter()
                .all(|x| x.offset.unwrap() >= first * ss)
        );
    }
}

#[test]
fn refuses_what_is_not_there_or_does_not_check() {
    let image = container();
    let c = open(source(image.clone())).unwrap();
    let v = c.system_volume().unwrap();
    assert!(matches!(
        v.lookup("/System/nothing"),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        v.lookup(&format!("{BOOTER}/below")),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(v.read_file("/System"), Err(Error::Invalid(_))));
    assert!(matches!(v.lookup("/loop"), Err(Error::Invalid(_))));
    assert!(open(Arc::new(vec![0u8; 1 << 20])).is_err());
    // Every file-system tree root with one bit flipped: the lookup's first read fails its
    // checksum.
    let mut bad = image;
    for page in bad.pages.values_mut() {
        let kind = u32::from_le_bytes(page[24..28].try_into().unwrap()) & 0xffff;
        let subtype = u32::from_le_bytes(page[28..32].try_into().unwrap());
        if kind == 2 && subtype == 0x0e {
            page[PAGE as usize - 100] ^= 1;
        }
    }
    let c = open(source(bad)).unwrap();
    let v = c.system_volume().unwrap();
    assert!(
        matches!(v.lookup(BOOTER), Err(Error::Checksum { .. })),
        "{:?}",
        v.lookup(BOOTER)
    );
}

/// A source that counts the reads made after `stopped` is set.
struct Counting {
    inner: Arc<dyn ReadAt>,
    stopped: Arc<AtomicBool>,
    after: Arc<AtomicUsize>,
}

impl ReadAt for Counting {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.stopped.load(Ordering::SeqCst) {
            self.after.fetch_add(1, Ordering::SeqCst);
        }
        self.inner.read_at(off, buf)
    }

    fn len(&self) -> u64 {
        self.inner.len()
    }
}

/// A source whose 4 KiB pages at `pages` (their offsets) read as zeros.
struct Zeroed {
    inner: Arc<dyn ReadAt>,
    pages: Vec<u64>,
}

impl ReadAt for Zeroed {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read_at(off, buf)?;
        let end = off + n as u64;
        for &p in &self.pages {
            let (s, e) = (p.max(off), (p + PAGE).min(end));
            if s < e {
                buf[(s - off) as usize..(e - off) as usize].fill(0);
            }
        }
        Ok(n)
    }

    fn len(&self) -> u64 {
        self.inner.len()
    }
}

/// A sealed set is the same whichever number of threads hash its files: its records, the
/// `file_info` hashes among them, and so its root hash, on one thread and on several, over a
/// volume of thousands of files and every compressed layout.
#[test]
fn a_sealed_set_is_the_same_on_one_thread_and_on_several() {
    use reims_apfs::canon::{SealedSet, sealed_set_on};
    let c = open(source(container())).unwrap();
    let v = c.system_volume().unwrap();
    let set = |workers| sealed_set_on(&v, 0, &|| false, &|_, _| (), workers).unwrap();
    let records = |s: &SealedSet| -> Vec<(Vec<u8>, Vec<u8>)> {
        s.records
            .iter()
            .map(|r| (r.key.clone(), r.val.clone()))
            .collect()
    };
    let one = set(1);
    let hashed: std::collections::BTreeSet<u64> = one
        .records
        .iter()
        .map(|r| reims_apfs::fs::key_header(&r.key))
        .filter(|&(_, ty)| ty == reims_apfs::ondisk::rec::FILE_INFO)
        .map(|(id, _)| id)
        .collect();
    assert!(hashed.len() > MANY, "{} streams hashed", hashed.len());
    let root = reims_apfs::seal::build(&one.records, 0).root_hash;
    for workers in [2, 8] {
        let many = set(workers);
        assert!(
            records(&many) == records(&one),
            "the records on {workers} threads differ from those on one"
        );
        assert_eq!(reims_apfs::seal::build(&many.records, 0).root_hash, root);
    }
}

/// Where the resource fork of `e`, a compressed file of `v` that keeps its content there, starts
/// in `image`.
fn fork_at(image: &Sparse, v: &reims_apfs::Volume, e: &reims_apfs::file::Entry) -> u64 {
    let fork = v
        .xattr(e, reims_apfs::decmpfs::RESOURCE_FORK)
        .unwrap()
        .unwrap();
    let head = &fork[..fork.len().min(PAGE as usize)];
    let at: Vec<u64> = (image.pages.iter())
        .filter(|(_, p)| p.starts_with(head))
        .map(|(&n, _)| n * PAGE)
        .collect();
    assert_eq!(at.len(), 1, "the fork of {} found {} times", e.id, at.len());
    at[0]
}

/// A source that lists where each read of it starts.
struct Listing {
    inner: Arc<dyn ReadAt>,
    reads: Arc<std::sync::Mutex<Vec<u64>>>,
}

impl ReadAt for Listing {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> std::io::Result<usize> {
        self.reads.lock().unwrap().push(off);
        self.inner.read_at(off, buf)
    }

    fn len(&self) -> u64 {
        self.inner.len()
    }
}

/// `image` with the resource forks of two compressed files, of one length, in each other's place:
/// their pages, and in the volume's file-system tree the block of each one's extent.
fn forks_swapped(mut image: Sparse, a: &str, b: &str) -> Sparse {
    let c = open(source(image.clone())).unwrap();
    let v = c.system_volume().unwrap();
    let [(from, len), (to, other)] = [a, b].map(|p| {
        let e = v.lookup(p).unwrap();
        let fork = v.xattr(&e, reims_apfs::decmpfs::RESOURCE_FORK);
        (
            fork_at(&image, &v, &e) / PAGE,
            fork.unwrap().unwrap().len() as u64,
        )
    });
    assert_eq!(len, other);
    let blocks = len.div_ceil(PAGE);
    for i in 0..blocks {
        let at = std::mem::take(image.page((from + i) * PAGE));
        let at = std::mem::replace(image.page((to + i) * PAGE), at);
        *image.page((from + i) * PAGE) = at;
    }
    // An extent record's value: its length, its first block and no encryption.
    let extent = |block: u64| [blocks * PAGE, block, 0].map(u64::to_le_bytes).concat();
    let moves = [(from, to), (to, from)].map(|(old, new)| (extent(old), extent(new)));
    let mut moved = 0;
    for page in image.pages.values_mut() {
        let subtype = u32::from_le_bytes(page[28..32].try_into().unwrap());
        if subtype != 0x0e {
            continue;
        }
        let before = moved;
        for at in 0..=page.len() - 24 {
            if let Some((_, new)) = moves.iter().find(|(old, _)| page[at..at + 24] == old[..]) {
                page[at..at + 24].copy_from_slice(new);
                moved += 1;
            }
        }
        if moved != before {
            reims_apfs::fletcher::seal(page);
        }
    }
    assert_eq!(moved, 2, "the extents of the two forks");
    image
}

/// A sealed set reads its files in the order their content lies in the source, a compressed
/// file's, its resource fork, too: an IPSW's archive decodes a whole segment for a read of any
/// part of it and keeps few, so a file read out of that order costs a segment's decode again. The
/// container is formatted with the forks in the order of the files' inodes, so two are swapped.
#[test]
fn a_sealed_set_reads_compressed_files_where_their_content_lies() {
    let image = forks_swapped(container(), "/c/stored-fork", "/c/lzvn-raw-fork");
    let reads = Arc::new(std::sync::Mutex::new(Vec::new()));
    let c = open(Arc::new(Listing {
        inner: source(image.clone()),
        reads: reads.clone(),
    }))
    .unwrap();
    let v = c.system_volume().unwrap();
    let mut forked = ["/c/stored-fork", "/c/lzvn-raw-fork"].map(|p| v.lookup(p).unwrap());
    forked.sort_by_key(|e| e.id);
    for (path, content, _) in compressed() {
        assert_eq!(v.read_file(path).unwrap(), content, "{path}");
    }
    let [first, second] = forked.each_ref().map(|e| fork_at(&image, &v, e));
    assert!(
        first > second,
        "in the inodes' order the forks still lie in order"
    );
    let booter = v.extents(&v.lookup(BOOTER).unwrap()).unwrap()[0].offset;
    let content = [booter.unwrap(), second, first];
    reads.lock().unwrap().clear();
    reims_apfs::canon::sealed_set_on(&v, 0, &|| false, &|_, _| (), 1).unwrap();
    let mut seen: Vec<u64> = (reads.lock().unwrap().iter().copied())
        .filter(|at| content.contains(at))
        .collect();
    seen.dedup();
    assert_eq!(seen, content);
}

/// Where files fail, a sealed set's error is the first failing file's in the reading order,
/// whichever number of threads hash the files. Two compressed files whose resource forks no
/// longer decode, one early in that order and one late, give the early one's error on one thread
/// and on several, though on several the late one can fail first.
#[test]
fn a_failing_seal_gives_its_first_failing_files_error_on_one_thread_and_on_several() {
    use reims_apfs::canon::sealed_set_on;
    use reims_apfs::file::Entry;
    let image = container();
    let c0 = open(source(image.clone())).unwrap();
    let v0 = c0.system_volume().unwrap();
    // In the reading order, the first block of each one's resource fork; and each fork's first
    // page, its chunk table among it, read as zeros.
    let mut pair: Vec<(u64, Entry)> = ["/c/stored-fork", "/c/lzvn-raw-fork"]
        .iter()
        .map(|p| v0.lookup(p).unwrap())
        .map(|e| (fork_at(&image, &v0, &e), e))
        .collect();
    pair.sort_by_key(|(at, _)| *at);
    let (pages, pair): (Vec<u64>, Vec<Entry>) = pair.into_iter().unzip();
    let c = open(Arc::new(Zeroed {
        inner: source(image),
        pages,
    }))
    .unwrap();
    let v = c.system_volume().unwrap();
    let early = v.read(&pair[0]).unwrap_err().to_string();
    let late = v.read(&pair[1]).unwrap_err().to_string();
    assert_ne!(early, late);
    for workers in [1, 2, 8] {
        match sealed_set_on(&v, 0, &|| false, &|_, _| (), workers) {
            Ok(_) => panic!("a seal of two files that do not decode made its set on {workers}"),
            Err(e) => assert_eq!(e.to_string(), early, "on {workers} threads"),
        }
    }
}

/// The seal's read of a system volume tells how much of the files' content it has read, from the
/// first piece to all of it: the plain files' bytes and the compressed files' resource forks, as
/// the volume stores them.
#[test]
fn a_sealed_set_read_tells_how_far_it_is() {
    let c = open(source(container())).unwrap();
    let v = c.system_volume().unwrap();
    let told = std::cell::RefCell::new(Vec::new());
    let read = |done, total| told.borrow_mut().push((done, total));
    reims_apfs::canon::sealed_set_on(&v, 0, &|| false, &read, 2).unwrap();
    let told = told.into_inner();
    let total = told[0].1;
    let booter = v.lookup(BOOTER).unwrap();
    assert!(total > v.read(&booter).unwrap().len() as u64, "{total}");
    assert!(told.iter().all(|t| t.1 == total));
    assert!(told.windows(2).all(|w| w[0].0 <= w[1].0));
    // The pieces add up to all of it by themselves: the last call only says so again.
    let [.., last, end] = told[..] else {
        panic!("{told:?}")
    };
    assert!(told[0].0 < total);
    assert_eq!((last, end), ((total, total), (total, total)));
}

/// The seal's read of a system volume stops once it is asked to, as a restore's Ctrl-C or
/// SIGTERM asks: it asks before each file's content and between the pieces of each read, and
/// once the answer is yes it reads nothing more and fails as interrupted.
#[test]
fn a_sealed_set_read_stops_when_asked() {
    let stopped = Arc::new(AtomicBool::new(false));
    let after = Arc::new(AtomicUsize::new(0));
    let src = Counting {
        inner: source(container()),
        stopped: stopped.clone(),
        after: after.clone(),
    };
    let c = open(Arc::new(src)).unwrap();
    let v = c.system_volume().unwrap();
    let asked = AtomicUsize::new(0);
    let stop = || {
        let n = asked.fetch_add(1, Ordering::SeqCst) + 1;
        if n == 3 {
            stopped.store(true, Ordering::SeqCst);
        }
        n >= 3
    };
    let r = reims_apfs::canon::sealed_set_until(&v, 0, &stop, &|_, _| ());
    match r {
        Err(Error::Io(e)) => assert_eq!(e.kind(), std::io::ErrorKind::Interrupted, "{e}"),
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("a stopped read made its set"),
    }
    assert_eq!(
        asked.load(Ordering::SeqCst),
        3,
        "asked again after the stop"
    );
    assert_eq!(after.load(Ordering::SeqCst), 0, "read after the stop");
}
