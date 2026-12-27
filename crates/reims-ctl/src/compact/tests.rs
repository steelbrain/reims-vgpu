use super::*;
use crate::testenv::{Env, qemu_img_for, run_qemu_img};
use reims_restore::sys::steps::Turns;
use std::cell::Cell;
use std::ffi::OsStr;

thread_local! {
    /// A stand-in for the file system's count of a file's unshared bytes ([`private_bytes`]).
    pub(super) static PRIVATE: Cell<Option<Unshared>> = const { Cell::new(None) };
    /// The file system a test's disk is on ([`file_system_of`]): one that makes no clones, unless
    /// the test names another.
    pub(super) static FILE_SYSTEM: Cell<&'static str> = const { Cell::new("NTFS") };
    /// How many times [`PRIVATE`]'s stand-in was asked.
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

/// The file system the test names ([`FILE_SYSTEM`]), whatever drive it runs on.
pub(super) fn file_system_of(_dir: &Path) -> Option<String> {
    Some(FILE_SYSTEM.with(|f| f.get()).into())
}

/// What tells a file's unshared bytes, as `crate::os::private_bytes` does.
pub(super) type Unshared = fn(&Path) -> Option<u64>;

/// What a compaction tells once qemu-img wrote the whole copy.
const WHOLE: &str = "compacting its disk: 100% (Ctrl-C starts the VM now)";

const MIB: usize = 1 << 20;
const GIB: u64 = 1 << 30;

/// Runs the qemu-img at `img` with the words of `line`, each `@` in it the next of `paths`.
fn qi(img: &Path, line: &str, paths: &[&Path]) {
    let mut paths = paths.iter();
    let args: Vec<&OsStr> = line
        .split(' ')
        .map(|w| match w {
            "@" => paths.next().expect("a path for each @").as_os_str(),
            w => OsStr::new(w),
        })
        .collect();
    run_qemu_img(img, &args);
}

/// Writes `fill` over the whole of the 8 MiB qcow2 disk `disk`, through qemu-img, which syncs it as
/// a VM's QEMU does as it ends. `convert` does not unless told to, and ReFS then told fewer bytes on
/// disk than the disk takes (measured).
fn write(img: &Path, disk: &Path, fill: u8) {
    let src = disk.with_extension(format!("fill-{fill}"));
    std::fs::write(&src, vec![fill; 8 * MIB]).unwrap();
    let convert = "convert -n -t writeback -f raw -O qcow2 @ @";
    qi(img, convert, &[&src, disk]);
    std::fs::remove_file(src).unwrap();
}

/// The guest's bytes of the qcow2 disk `disk`.
fn guest_bytes(img: &Path, disk: &Path) -> Vec<u8> {
    let out = disk.with_extension("read");
    qi(img, "convert -f qcow2 -O raw @ @", &[disk, &out]);
    let b = std::fs::read(&out).unwrap();
    std::fs::remove_file(out).unwrap();
    b
}

/// An x86-64 VM `t` on a qcow2 disk of 8 MiB of `compat` ("1.1" or "0.10") that reads `c`,
/// written over two earlier writes, `a` and `b`, each held by a snapshot. Unless `keep`, the
/// snapshots are deleted with the image's discards to its file off, so that the file keeps the
/// clusters they freed, as a disk's file does on a host whose QEMU punches no holes for the
/// guest's TRIMs: the disk then holds about three times what it needs.
fn vm_with_freed_clusters(env: &Env, img: &Path, compat: &str, keep: bool) -> Vm {
    let dir = env.root.join("vms").join("t");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let config = crate::vm::tests::x86_64_config();
    assert_eq!(config.disk_format, ImageFormat::Qcow2);
    let vm = Vm { dir, config };
    let disk = vm.disk();
    let create = format!("create -q -f qcow2 -o compat={compat} @ 8M");
    qi(img, &create, &[&disk]);
    write(img, &disk, b'a');
    qi(img, "snapshot -c s1 @", &[&disk]);
    write(img, &disk, b'b');
    qi(img, "snapshot -c s2 @", &[&disk]);
    write(img, &disk, b'c');
    if !keep {
        let opts = format!(
            "driver=qcow2,pass-discard-snapshot=off,file.filename={}",
            disk.display()
        );
        for s in ["s1", "s2"] {
            let delete = format!("snapshot --image-opts -d {s} @");
            qi(img, &delete, &[Path::new(&opts)]);
        }
    }
    vm
}

/// What ends a test's own compaction, given up from the start on where `not_now`, and stopped
/// where `stop`.
pub(super) fn until(not_now: bool, stop: bool) -> Until<'static> {
    let flag = |set| &*Box::leak(Box::new(AtomicBool::new(set)));
    Until {
        not_now: flag(not_now),
        stop: flag(stop),
        called_off: flag(false),
    }
}

/// [`compact`] of `vm`'s disk, not ended early, and what it told.
fn compacting(vm: &Vm) -> (Result<bool>, Vec<String>) {
    let mut said = Vec::new();
    let until = until(false, false);
    let r = compact(vm, &mut |s| said.push(s.to_string()), &until);
    (r, said)
}

/// Fails the test where no line of `said` starts with `start`.
fn told(said: &[String], start: &str) {
    assert!(said.iter().any(|s| s.starts_with(start)), "{said:?}");
}

/// Three times the file's bytes on disk, as a file system that counts an extent more than once
/// sums them, counted.
fn tripled(p: &Path) -> Option<u64> {
    CALLS.with(|c| c.set(c.get() + 1));
    Some(crate::os::bytes_on_disk(p).ok()? * 3)
}

/// What the file system tells of the file's unshared bytes, counted.
fn counted(p: &Path) -> Option<u64> {
    CALLS.with(|c| c.set(c.get() + 1));
    crate::os::private_bytes(p)
}

/// What `f` returns with `fake` standing in for the file system's count of a file's unshared
/// bytes, and how many times `fake` was asked.
fn faking<T>(fake: Unshared, f: impl FnOnce() -> T) -> (T, usize) {
    CALLS.with(|c| c.set(0));
    PRIVATE.with(|p| p.set(Some(fake)));
    let r = f();
    PRIVATE.with(|p| p.set(None));
    (r, CALLS.with(|c| c.get()))
}

/// A file holds no more than it takes on its file system, whatever the file system sums as its
/// unshared bytes: a two-device bcachefs, mounted degraded, summed twice a golden's bytes on
/// disk over FIEMAP, which would have had a disk with no space to give back copied at a start.
#[test]
fn held_bytes_are_at_most_the_files_bytes_on_disk() {
    let env = Env::new("compact-held");
    let file = env.root.join("disk.qcow2");
    std::fs::write(&file, vec![b'a'; MIB]).unwrap();
    let on_disk = crate::os::bytes_on_disk(&file).unwrap();
    let ((bytes, told), asked) = faking(tripled, || held(&file).unwrap());
    assert_eq!(asked, 1);
    assert!(told);
    assert!(
        bytes <= on_disk,
        "held {bytes} is more than the file's bytes on disk, {on_disk}"
    );
}

/// The look walks the file's extents (FIEMAP: 0.8 s for the 586,649 of a 57.9 GB golden, warm)
/// only where its bytes on disk alone pass the rule: what it holds is at most those, so a disk
/// whose bytes on disk fail the rule needs no walk, and one whose bytes pass it is walked.
#[test]
fn a_disk_whose_bytes_on_disk_fail_the_rule_walks_no_extents() {
    let env = Env::new("compact-no-walk");
    let Some(img) = qemu_img_for(&env, "a_disk_whose_bytes_on_disk_fail") else {
        return;
    };
    let dir = env.root.join("vms").join("t");
    std::fs::create_dir_all(&dir).unwrap();
    let config = crate::vm::tests::x86_64_config();
    let vm = Vm { dir, config };
    let disk = vm.disk();
    qi(&img, "create -q -f qcow2 @ 8M", &[&disk]);
    write(&img, &disk, b'a');
    let ((compacted, said), walks) = faking(counted, || compacting(&vm));
    assert!(!compacted.unwrap() && said.is_empty(), "{said:?}");
    assert_eq!(
        walks, 0,
        "FIEMAP ran {walks} times for a disk whose bytes on disk fail the rule"
    );
    let vm = vm_with_freed_clusters(&env, &img, "1.1", false);
    let ((compacted, said), walks) = faking(counted, || compacting(&vm));
    assert!(compacted.unwrap(), "{said:?}");
    assert!(walks > 0);
}

/// The rule: a disk is compacted where what it holds beyond what it needs is at least what it
/// needs, so the copy gives back at least what it writes, and only where the VM's directory has
/// room for the copy twice over, so that as much as the copy writes stays free while it is
/// written.
#[test]
fn a_disk_is_compacted_where_that_frees_at_least_what_it_writes() {
    let s = |held, required, free| Sizes {
        held,
        private: true,
        required,
        free,
    };
    assert!(s(20, 10, 10).worth());
    assert!(s(31, 10, 10).worth());
    assert!(!s(19, 10, 10).worth());
    assert!(!s(10, 10, 10).worth());
    // A disk that holds less than it needs, as a sparse file can, frees nothing.
    assert!(!s(5, 10, 10).worth());
    assert!(!s(0, 0, 100).worth());
    assert_eq!(s(30, 10, 0).freed(), 20);
    assert_eq!(s(5, 10, 0).freed(), 0);
    assert!(s(30, 10, 20).room());
    assert!(!s(30, 10, 19).room());
    assert!(!s(30, 10, 10).room());
    assert_eq!(s(30, 10, 0).need(), 20);
    assert_eq!(s(30, u64::MAX, 0).need(), u64::MAX);
}

/// An image with nothing that keeps it from being compacted.
fn plain() -> Info {
    Info {
        options: "compat=1.1".into(),
        ..Info::default()
    }
}

/// [`plain`] as `f` changes it.
fn with(f: impl FnOnce(&mut Info)) -> Info {
    let mut i = plain();
    f(&mut i);
    i
}

/// A disk at `/vms/t/disk.qcow2`, on the file system `fs`.
fn at(own: bool, link: bool, fs: &str, private: bool) -> Place {
    Place {
        path: PathBuf::from("/vms/t/disk.qcow2"),
        own,
        link,
        file_system: Some(fs.into()),
        private,
    }
}

/// Why the rule leaves the disk as it is, which the test expects it to.
fn why(info: &Info, place: &Place, sizes: Sizes) -> String {
    let s = skip(info, place, sizes).expect("a reason to leave it");
    s.to_string()
}

/// A disk the rule picks is left as it is where a copy would not be the same disk, or the disk
/// is not the VM's own, or a copy could take space, or there is no room, saying why: the first
/// reason that holds.
#[test]
fn a_disk_the_rule_picks_is_left_as_it_is_saying_why() {
    let sizes = Sizes {
        held: 30 * GIB,
        private: false,
        required: 10 * GIB,
        free: 100 * GIB,
    };
    let home = at(true, false, "ext4", true);
    assert_eq!(skip(&plain(), &home, sizes), None);
    assert_eq!(
        why(&with(|i| i.snapshots = 1), &home, sizes),
        "it has 1 snapshot, which a compacted copy would not keep"
    );
    assert_eq!(
        why(&with(|i| i.snapshots = 2), &home, sizes),
        "it has 2 snapshots, which a compacted copy would not keep"
    );
    assert_eq!(
        why(&with(|i| i.backing = true), &home, sizes),
        "it reads beneath a backing file, which a compacted copy would merge into it"
    );
    assert_eq!(
        why(&with(|i| i.encrypted = true), &home, sizes),
        "it is encrypted, and reims-ctl takes no image's key"
    );
    assert_eq!(
        why(&with(|i| i.data_file = true), &home, sizes),
        "its data is in an external data file of its own"
    );
    assert_eq!(
        why(&with(|i| i.bitmaps = true), &home, sizes),
        "it holds persistent bitmaps, which a compacted copy would not keep"
    );
    assert_eq!(
        why(&with(|i| i.corrupt = true), &home, sizes),
        "qemu-img marks it corrupt"
    );
    let outside = why(&plain(), &at(false, false, "ext4", true), sizes);
    assert!(outside.starts_with("it is used in place"), "{outside}");
    assert_eq!(
        why(&plain(), &at(true, true, "ext4", true), sizes),
        "it is a link, and reims-ctl compacts only a disk file in the VM's own directory"
    );
    // ReFS, where what the file shares with a clone is not told; where it is told, or on a file
    // system that makes no clones, that is no reason.
    let refs = why(&plain(), &at(true, false, "ReFS", false), sizes);
    assert!(refs.starts_with("it is on ReFS, where "), "{refs}");
    let refs_told = at(true, false, "ReFS", true);
    assert_eq!(skip(&plain(), &refs_told, sizes), None);
    let ntfs = at(true, false, "NTFS", false);
    assert_eq!(skip(&plain(), &ntfs, sizes), None);
    let short = Sizes {
        free: 5 * GIB,
        ..sizes
    };
    let room = why(&plain(), &home, short);
    let needs = "compacting it needs 21.5 GB free in ";
    assert!(room.starts_with(needs), "{room}");
    let has = ", twice what its copy takes so that the drive never fills, and it has 5.4 GB";
    assert!(room.ends_with(has), "{room}");
    // Room for the copy once, not twice, is short too.
    let once = Sizes {
        free: 10 * GIB,
        ..sizes
    };
    assert!(why(&plain(), &home, once).starts_with(needs));
    // The first reason that holds is the one told.
    let both = with(|i| {
        i.snapshots = 1;
        i.backing = true;
    });
    let anywhere = at(false, true, "ReFS", false);
    assert_eq!(skip(&both, &anywhere, short), Some(Skip::Snapshots(1)));
}

/// The copy is made with the image's own format options, as `qemu-img info` gives them, so a
/// version 2 image stays version 2.
#[test]
fn a_copy_takes_the_images_format_options() {
    let v3 = serde_json::json!({
        "cluster-size": 65536,
        "snapshots": [{"name": "s1"}],
        "format-specific": {"type": "qcow2", "data": {
            "compat": "1.1", "compression-type": "zlib", "lazy-refcounts": false,
            "bitmaps": [{"name": "b"}], "refcount-bits": 16, "corrupt": false,
            "extended-l2": false
        }}
    });
    let i = Info::of(&v3).unwrap();
    assert_eq!(
        i.options,
        "compat=1.1,cluster_size=65536,refcount_bits=16,lazy_refcounts=off,extended_l2=off,\
         compression_type=zlib"
    );
    assert_eq!((i.snapshots, i.bitmaps, i.corrupt), (1, true, false));
    assert!(!i.backing && !i.encrypted && !i.data_file);
    let v2 = serde_json::json!({
        "cluster-size": 65536,
        "backing-filename": "base.qcow2",
        "encrypted": true,
        "format-specific": {"type": "qcow2", "data": {
            "compat": "0.10", "compression-type": "zlib", "refcount-bits": 16,
            "data-file": "data.raw"
        }}
    });
    let i = Info::of(&v2).unwrap();
    assert_eq!(
        i.options,
        "compat=0.10,cluster_size=65536,refcount_bits=16,compression_type=zlib"
    );
    assert!(i.backing && i.encrypted && i.data_file && !i.bitmaps);
    let none = serde_json::json!({"cluster-size": 65536});
    assert!(Info::of(&none).is_err());
}

/// A disk whose file holds freed clusters is compacted: what it holds on the host shrinks, and
/// it reads as it did, byte for byte, in its own qcow2 version, with no copy left beside it.
#[test]
fn a_compaction_gives_space_back_and_keeps_the_disk_as_it_reads() {
    let env = Env::new("compact-gives-back");
    let Some(img) = qemu_img_for(&env, "a_compaction_gives_space_back") else {
        return;
    };
    for (compat, version) in [("1.1", 3), ("0.10", 2)] {
        let vm = vm_with_freed_clusters(&env, &img, compat, false);
        let disk = vm.disk();
        let reads = guest_bytes(&img, &disk);
        assert!(reads == vec![b'c'; 8 * MIB]);
        let (before, _) = held(&disk).unwrap();
        let (compacted, said) = compacting(&vm);
        assert!(compacted.unwrap(), "v{version}: {said:?}");
        let (after, _) = held(&disk).unwrap();
        assert!(after * 2 <= before, "v{version}: {after} of {before}");
        assert!(guest_bytes(&img, &disk) == reads, "v{version}");
        assert_eq!(crate::vm::qcow2_version(&disk), Some(version));
        let i = answer(&img, &["info", "--output=json"], &disk).unwrap();
        assert_eq!(i["format-specific"]["data"]["compat"], compat);
        assert_eq!(i["cluster-size"], 65536);
        assert!(left_copies(&disk).is_empty());
        told(&said, "compacting its disk, which takes ");
        // The start says it goes on once the copy is done, and how to have it at once, which each
        // line that tells how far the copy is says too.
        let first = said
            .iter()
            .find(|s| s.starts_with("compacting its disk, which takes "));
        let then = ", into a copy beside it; the VM starts once it is done. Ctrl-C starts the VM \
                    now, on its disk as it is";
        assert!(first.is_some_and(|s| s.ends_with(then)), "{said:?}");
        told(&said, WHOLE);
        told(&said, "compacted its disk in ");
        // Compacted, it is left alone, saying nothing.
        let (again, said) = compacting(&vm);
        assert!(!again.unwrap(), "v{version}");
        assert!(said.is_empty(), "v{version}: {said:?}");
    }
}

/// An arm64 VM's qcow2 disk, compacted, is a sound image whose macOS still reads.
#[test]
fn an_arm64_vms_compacted_disk_still_holds_its_macos() {
    use reims_restore::{own_patches, pipeline::testkit};
    let env = Env::new("compact-arm64");
    let Some(img) = qemu_img_for(&env, "an_arm64_vms_compacted_disk") else {
        return;
    };
    let mut vm = crate::snapshot::tests::arm64_vm(&env);
    let raw = vm.disk();
    let (t, n, _) = testkit::restore_for_eacs(&vm.dir);
    own_patches::testkit::write(&raw, &t, n.group, true);
    vm.config.disk = "disk.qcow2".into();
    vm.config.disk_format = ImageFormat::Qcow2;
    let disk = vm.disk();
    qi(&img, "convert -f raw -O qcow2 @ @", &[&raw, &disk]);
    let opts = format!(
        "driver=qcow2,pass-discard-snapshot=off,file.filename={}",
        disk.display()
    );
    // Each write of the same bytes goes to new clusters, as a snapshot holds the old ones.
    for n in 0..4 {
        qi(&img, &format!("snapshot -c {n} @"), &[&disk]);
        let convert = "convert -n -t writeback -f raw -O qcow2 @ @";
        qi(&img, convert, &[&raw, &disk]);
    }
    for n in 0..4 {
        let delete = format!("snapshot --image-opts -d {n} @");
        qi(&img, &delete, &[Path::new(&opts)]);
    }
    let sound = || qi(&img, "check -q -f qcow2 @", &[&disk]);
    sound();
    let (compacted, said) = compacting(&vm);
    assert!(compacted.unwrap(), "{said:?}");
    sound();
    qi(&img, "compare -q -f raw -F qcow2 @ @", &[&raw, &disk]);
    let read = crate::opencore::Disk::open(&disk, ImageFormat::Qcow2).unwrap();
    assert!(own_patches::needed(std::sync::Arc::new(read)).unwrap());
}

/// A compaction of which one step is refused, or which is cut off at it, leaves the disk's file
/// byte for byte as it was, says why, and the start goes on; or, once the copy took the disk's
/// place, the disk reads as it did. No copy is left beside it, but by a cut, and the next start
/// removes that.
fn a_compaction_refused_or_cut_off_at_any_step_leaves_the_disk_whole(turns: Turns) {
    let env = Env::new("compact-refused");
    let Some(img) = qemu_img_for(&env, "a_compaction_refused_or_cut_off") else {
        return;
    };
    let reads = |disk: &Path| {
        let raw = disk.with_extension("raw");
        let args = ["convert", "-f", "qcow2", "-O", "raw"].map(OsStr::new);
        run_qemu_img(
            &img,
            &[&args[..], &[disk.as_os_str(), raw.as_os_str()]].concat(),
        );
        let read = std::fs::read(&raw).unwrap();
        std::fs::remove_file(raw).unwrap();
        read
    };
    let run = |turn: &steps::Turn| {
        let vm = vm_with_freed_clusters(&env, &img, "1.1", false);
        let was = (std::fs::read(vm.disk()).unwrap(), reads(&vm.disk()));
        let (compacted, said) = turn.run(|| compacting(&vm));
        (vm, was, compacted, said)
    };
    type Left = (Vm, (Vec<u8>, Vec<u8>), Result<bool>, Vec<String>);
    let mut bad = Vec::new();
    let look = |(vm, (file, held), compacted, said): Left, step: &str| {
        let disk = vm.disk();
        let same = std::fs::read(&disk).unwrap() == file;
        let left = !left_copies(&disk).is_empty();
        let whole = match compacted {
            Ok(true) => !same,
            Ok(false) => same && said.last().is_some_and(|s| s.contains("disk as it was")),
            Err(_) => false,
        };
        if !whole || reads(&disk) != held || (left && !turns.cut) {
            bad.push(format!(
                "{step}: {compacted:?}, {said:?}, the file the same {same}, {left}"
            ));
        }
        let (again, said) = compacting(&vm);
        if again.is_err() || !left_copies(&disk).is_empty() || reads(&disk) != held {
            bad.push(format!("{step}, the next start: {again:?}, {said:?}"));
        }
    };
    let steps = turns.take(run, look);
    assert!(steps.len() * turns.of > 2, "{steps:#?}");
    assert_eq!(bad, Vec::<String>::new());
}
crate::testenv::share_turns!(a_compaction_refused_or_cut_off_at_any_step_leaves_the_disk_whole);

/// A compaction given up (the first Ctrl-C), before qemu-img starts or once it has written the
/// whole copy, leaves the disk's file byte for byte as it was and no copy beside it, says so, and
/// the start goes on.
#[test]
fn a_compaction_given_up_starts_on_the_disk_as_it_was() {
    let env = Env::new("compact-not-now");
    let Some(img) = qemu_img_for(&env, "a_compaction_given_up") else {
        return;
    };
    for at_once in [true, false] {
        let vm = vm_with_freed_clusters(&env, &img, "1.1", false);
        let disk = vm.disk();
        let file = std::fs::read(&disk).unwrap();
        let until = until(at_once, false);
        let mut said = Vec::new();
        let mut tell = |s: &str| {
            if s == WHOLE {
                // As the Ctrl-C itself does.
                assert!(crate::os::take_first_interrupt());
            }
            said.push(s.to_string());
        };
        assert!(!compact(&vm, &mut tell, &until).unwrap());
        if cfg!(windows) && at_once {
            // So early a Ctrl-C ends the step before it there, which tells what it gave back
            // itself (`holes::free`).
            assert!(said.is_empty(), "{said:?}");
        } else {
            assert_eq!(
                said.last().unwrap(),
                "its disk was not compacted, as you chose; it starts on its disk as it was"
            );
        }
        assert!(!until.stop.load(Ordering::SeqCst));
        // Done with, it leaves the next Ctrl-C alone.
        assert!(!crate::os::take_first_interrupt());
        let now = std::fs::read(&disk).unwrap();
        assert!(now == file, "{said:?}: the disk changed");
        assert!(left_copies(&disk).is_empty(), "{said:?}: a copy is left");
    }
}

/// A compaction stopped (a second Ctrl-C, SIGTERM, the interface quitting), before qemu-img starts
/// or once it has written the whole copy, leaves the disk's file byte for byte as it was and no
/// copy beside it, and stops the start.
#[test]
fn a_stopped_compaction_leaves_the_disk_byte_identical_and_no_copy() {
    let env = Env::new("compact-stops");
    let Some(img) = qemu_img_for(&env, "a_stopped_compaction_leaves") else {
        return;
    };
    for at_once in [true, false] {
        let vm = vm_with_freed_clusters(&env, &img, "1.1", false);
        let disk = vm.disk();
        let file = std::fs::read(&disk).unwrap();
        let until = until(false, at_once);
        let mut said = Vec::new();
        let mut tell = |s: &str| {
            // Stopped as qemu-img tells it has written the whole copy.
            if s == WHOLE {
                until.stop.store(true, Ordering::SeqCst);
            }
            said.push(s.to_string());
        };
        let stopped =
            compact(&vm, &mut tell, &until).expect_err("a stopped compaction stops the start");
        let s = stopped.downcast_ref::<Stopped>();
        assert!(s.is_some_and(|s| !s.compacted), "{stopped:#}");
        assert_eq!(
            stopped.to_string(),
            "stopped before the VM started; its disk is as it was"
        );
        let now = std::fs::read(&disk).unwrap();
        assert!(now == file, "{said:?}: the disk changed");
        assert!(left_copies(&disk).is_empty(), "{said:?}: a copy is left");
    }
}

/// A start called off ends before it looks at the disk, one that waits for another's look
/// included.
#[test]
fn a_start_called_off_leaves_the_disk() {
    let env = Env::new("compact-called-off");
    let Some(img) = qemu_img_for(&env, "a_start_called_off") else {
        return;
    };
    let vm = vm_with_freed_clusters(&env, &img, "1.1", false);
    let file = std::fs::read(vm.disk()).unwrap();
    let e = at_start(&vm, &AtomicBool::new(true), &mut |_| {}).unwrap_err();
    assert!(e.is::<Stopped>(), "{e:#}");
    assert!(
        std::fs::read(vm.disk()).unwrap() == file,
        "the disk changed"
    );
}

/// Two starts that compact one disk at once, as two can where the VM's file system takes no lock
/// ([`crate::hold`]), leave it whole: the one that finds the disk replaced since it copied it
/// leaves it as the other made it, and touches no copy but its own. On Unix alone, where a disk
/// qemu-img still reads can be replaced
#[cfg(unix)]
#[test]
fn a_disk_replaced_while_it_is_compacted_stays_as_it_was_put() {
    let env = Env::new("compact-two");
    let Some(img) = qemu_img_for(&env, "a_disk_replaced_while") else {
        return;
    };
    let vm = vm_with_freed_clusters(&env, &img, "1.1", false);
    let disk = vm.disk();
    // The other's copy, under way beside it, and its finished one, of the disk's length and times:
    // written, since a clone would share the disk's bytes, which then has none to give back.
    let others = vm.dir.join("disk.qcow2.7.compacting");
    let finished = vm.dir.join("finished");
    std::fs::write(&finished, std::fs::read(&disk).unwrap()).unwrap();
    let at = std::fs::metadata(&disk).unwrap().modified().unwrap();
    let f = std::fs::File::options()
        .write(true)
        .open(&finished)
        .unwrap();
    f.set_modified(at).unwrap();
    drop(f);
    let file = crate::os::file_id(&finished, &std::fs::metadata(&finished).unwrap());
    let mut said = Vec::new();
    let (compacted, bytes) = {
        let mut bytes = Vec::new();
        let compacted = compact(
            &vm,
            &mut |s: &str| {
                if s == WHOLE && bytes.is_empty() {
                    std::fs::write(&others, b"half").unwrap();
                    bytes = std::fs::read(&finished).unwrap();
                    std::fs::rename(&finished, &disk).unwrap();
                }
                said.push(s.to_string());
            },
            &until(false, false),
        );
        (compacted.unwrap(), bytes)
    };
    assert!(!compacted, "{said:?}");
    assert_eq!(
        said.last().unwrap(),
        "its disk was not compacted (the disk changed while it was copied); it starts on its disk \
         as it was"
    );
    assert!(std::fs::read(&disk).unwrap() == bytes);
    let now = crate::os::file_id(&disk, &std::fs::metadata(&disk).unwrap());
    assert_eq!(now, file, "the other's disk");
    assert_eq!(std::fs::read(&others).unwrap(), b"half");
    assert_eq!(left_copies(&disk), [others]);
}

/// A copy an earlier start left, as a crash or a power cut leaves it, is removed at the next
/// start, which says so; a disk the rule doesn't pick, written once, is left saying nothing
/// more.
#[test]
fn a_start_removes_an_unfinished_compaction() {
    let env = Env::new("compact-left-copy");
    let Some(img) = qemu_img_for(&env, "a_start_removes_an_unfinished") else {
        return;
    };
    let dir = env.root.join("vms").join("t");
    std::fs::create_dir_all(&dir).unwrap();
    let config = crate::vm::tests::x86_64_config();
    let vm = Vm { dir, config };
    let disk = vm.disk();
    qi(&img, "create -q -f qcow2 @ 8M", &[&disk]);
    write(&img, &disk, b'a');
    let file = std::fs::read(&disk).unwrap();
    // One of a reims-ctl that gave each the same name, one of another process's; and two files
    // of the user's, which stay.
    for left in ["disk.qcow2.compacting", "disk.qcow2.7.compacting"] {
        std::fs::write(vm.dir.join(left), vec![b'x'; MIB]).unwrap();
    }
    let mine = ["disk.qcow2.old.compacting", "other.qcow2.compacting"].map(|f| vm.dir.join(f));
    for f in &mine {
        std::fs::write(f, b"mine").unwrap();
    }
    let (compacted, said) = compacting(&vm);
    assert!(!compacted.unwrap());
    assert!(left_copies(&disk).is_empty());
    assert!(mine.iter().all(|f| f.exists()));
    assert_eq!(said.len(), 2, "{said:?}");
    told(&said, "removed disk.qcow2.compacting, an unfinished");
    told(&said, "removed disk.qcow2.7.compacting, an unfinished");
    assert!(std::fs::read(&disk).unwrap() == file);
}

/// A disk whose freed clusters the rule would give back, but which has snapshots that a copy
/// would drop, is left byte for byte as it was, saying why.
#[test]
fn a_disk_with_snapshots_is_left_as_it_is_saying_why() {
    let env = Env::new("compact-snapshots");
    let Some(img) = qemu_img_for(&env, "a_disk_with_snapshots_is_left") else {
        return;
    };
    let vm = vm_with_freed_clusters(&env, &img, "1.1", true);
    let disk = vm.disk();
    let file = std::fs::read(&disk).unwrap();
    let (compacted, said) = compacting(&vm);
    assert!(!compacted.unwrap());
    assert_eq!(said.len(), 1, "{said:?}");
    told(&said, "its disk takes ");
    let reason = ", but it has 2 snapshots, which a compacted copy would not keep";
    assert!(said[0].ends_with(reason), "{said:?}");
    assert!(std::fs::read(&disk).unwrap() == file);
    assert!(left_copies(&disk).is_empty());
}

/// A disk the rule picks on ReFS, whose clones share bytes that Windows tells of no file, is left
/// byte for byte as it was, saying why.
#[test]
fn a_disk_on_refs_is_left_as_it_is_saying_why() {
    let env = Env::new("compact-refs");
    let Some(img) = qemu_img_for(&env, "a_disk_on_refs_is_left") else {
        return;
    };
    let vm = vm_with_freed_clusters(&env, &img, "1.1", false);
    let disk = vm.disk();
    let file = std::fs::read(&disk).unwrap();
    FILE_SYSTEM.with(|f| f.set("ReFS"));
    let ((compacted, said), _) = faking(|_| None, || compacting(&vm));
    assert!(!compacted.unwrap());
    assert_eq!(said.len(), 1, "{said:?}");
    told(&said, "its disk takes ");
    assert!(said[0].contains(", but it is on ReFS, where "), "{said:?}");
    assert!(std::fs::read(&disk).unwrap() == file);
    assert!(left_copies(&disk).is_empty());
}
