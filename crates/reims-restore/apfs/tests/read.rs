//! Reading containers ferrosys formats: a System volume found among a volume group, files by
//! path through symbolic links and folded case, every compressed layout, a GPT disk, and the
//! refusals.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use reims_apfs::dev::Source;
use reims_apfs::ondisk::apfs;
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

#[test]
fn opens_the_apfs_partition_of_a_gpt_disk() {
    let ss = 512u64;
    let first = 2048u64;
    let mut disk = Sparse::new((first + CONTAINER / ss + 2048) * ss);
    let mut g = gptman::GPT::new_from(&mut disk, ss, [0x44; 16]).unwrap();
    g[1] = gptman::GPTPartitionEntry {
        // 7C3457EF-0000-11AA-AA11-00306543ECAC, on disk.
        partition_type_guid: [
            0xef, 0x57, 0x34, 0x7c, 0, 0, 0xaa, 0x11, 0xaa, 0x11, 0x00, 0x30, 0x65, 0x43, 0xec,
            0xac,
        ],
        unique_partition_guid: [0x55; 16],
        starting_lba: first,
        ending_lba: first + CONTAINER / ss - 1,
        attribute_bits: 0,
        partition_name: "Container".into(),
    };
    gptman::GPT::write_protective_mbr_into(&mut disk, ss).unwrap();
    g.write_into(&mut disk).unwrap();
    disk.base = first * ss;
    format_into(&mut disk);
    disk.base = 0;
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
    inner: Arc<dyn Source>,
    stopped: Arc<AtomicBool>,
    after: Arc<AtomicUsize>,
}

impl Source for Counting {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> std::io::Result<()> {
        if self.stopped.load(Ordering::SeqCst) {
            self.after.fetch_add(1, Ordering::SeqCst);
        }
        self.inner.read_at(off, buf)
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
    let set = |workers| sealed_set_on(&v, 0, &|| false, workers).unwrap();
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
    let r = reims_apfs::canon::sealed_set_until(&v, 0, &stop);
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
