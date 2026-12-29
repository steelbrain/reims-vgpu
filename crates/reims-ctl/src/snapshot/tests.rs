use super::*;
use crate::testenv::{Env, qemu_img_for, run_qemu_img as run};
use crate::vm::{Entry, HostDiskChoice, Registry, Vmapple};
use reims_restore::sys::steps::Turns;
use std::cell::RefCell;
use std::sync::atomic::AtomicBool;

thread_local! {
    /// A qemu-img step that fails, by its option and disk, for the tests of a take or restore
    /// that fails part way ([`qemu_img`]).
    pub(super) static FAIL: RefCell<Option<(String, PathBuf)>> = const { RefCell::new(None) };
    /// Where a restore is cut off, as a host that dies there would cut it ([`cut`]).
    pub(crate) static CUT: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// A restore cut off by a test ([`CUT`]): nothing after the cut runs, as nothing would on a host
/// that died there.
#[derive(Debug)]
pub(crate) struct Cut;

impl std::fmt::Display for Cut {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("cut off here, as the test asked")
    }
}

impl std::error::Error for Cut {}

const MIB: u64 = 1 << 20;

/// [`super::tags`], of a disk that reads.
fn tags(disk: &Path) -> Vec<String> {
    super::tags(disk).unwrap()
}

/// A raw image of 4 MiB: `fill` in its first 2 MiB, a hole after.
pub(crate) fn raw_image(p: &Path, fill: u8) {
    use crate::os::FileExt;
    let f = std::fs::File::create(p).unwrap();
    f.write_all_at(&vec![fill; 2 * MIB as usize], 0).unwrap();
    reims_restore::sys::set_len(&f, 4 * MIB).unwrap();
}

/// Writes `fill` over the first 2 MiB of the qcow2 disk `disk`, through qemu-img, which keeps
/// the clusters its snapshots hold.
fn write_qcow2(img: &Path, disk: &Path, fill: u8) {
    let src = disk.with_extension(format!("fill-{fill}"));
    raw_image(&src, fill);
    run(
        img,
        &[
            "convert".as_ref(),
            "-n".as_ref(),
            "-f".as_ref(),
            "raw".as_ref(),
            "-O".as_ref(),
            "qcow2".as_ref(),
            src.as_os_str(),
            disk.as_os_str(),
        ],
    );
    std::fs::remove_file(src).unwrap();
}

/// The guest's bytes of the qcow2 disk `disk`.
fn read_qcow2(img: &Path, disk: &Path) -> Vec<u8> {
    let out = disk.with_extension("read");
    run(
        img,
        &[
            "convert".as_ref(),
            "-f".as_ref(),
            "qcow2".as_ref(),
            "-O".as_ref(),
            "raw".as_ref(),
            disk.as_os_str(),
            out.as_os_str(),
        ],
    );
    let b = std::fs::read(&out).unwrap();
    std::fs::remove_file(out).unwrap();
    b
}

fn new_qcow2(img: &Path, disk: &Path, fill: u8) {
    run(
        img,
        &[
            "create".as_ref(),
            "-q".as_ref(),
            "-f".as_ref(),
            "qcow2".as_ref(),
            disk.as_os_str(),
            "4M".as_ref(),
        ],
    );
    write_qcow2(img, disk, fill);
}

/// The 4 MiB a disk holds, `fill` in its first half.
pub(super) fn filled(fill: u8) -> Vec<u8> {
    let mut v = vec![fill; 2 * MIB as usize];
    v.resize(4 * MIB as usize, 0);
    v
}

/// An x86-64 VM `t` in the registry, on a qcow2 disk filled with `a` where `img` makes one, else
/// on a raw one, with its OVMF variables and OpenCore image (any bytes: a snapshot reads none
/// of them).
pub(crate) fn x86_vm(env: &Env, img: Option<&Path>) -> Vm {
    let dir = env.root.join("vms").join("t");
    std::fs::create_dir_all(&dir).unwrap();
    let mut c = crate::vm::tests::x86_64_config();
    let q = c.q35.as_mut().unwrap();
    q.installer = None;
    match img {
        Some(img) => {
            c.disk = "disk.qcow2".into();
            c.disk_format = ImageFormat::Qcow2;
            new_qcow2(img, &dir.join("disk.qcow2"), b'a');
        }
        None => {
            c.disk = "disk.img".into();
            c.disk_format = ImageFormat::Raw;
            raw_image(&dir.join("disk.img"), b'a');
        }
    }
    std::fs::write(dir.join("OVMF_VARS.fd"), b"vars one").unwrap();
    std::fs::write(dir.join("opencore.qcow2"), b"opencore one").unwrap();
    let vm = Vm { dir, config: c };
    register(&vm);
    vm
}

fn register(vm: &Vm) {
    vm.save().unwrap();
    Registry {
        vms: vec![Entry {
            name: vm.name().into(),
            dir: vm.dir.clone(),
        }],
    }
    .save()
    .unwrap();
}

/// The files in `dir` a restore or take left beside the VM's, or in `snapshots` half made, and
/// any a save left beside a file it wrote whole ([`crate::record::left_beside`]): the VM's
/// settings, the restore's journal and each snapshot's record.
pub(crate) fn leftovers(vm: &Vm) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(&vm.dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains(NEW) || n.contains(OLD))
        .collect();
    let mut written = vec![vm.dir.join(CONFIG_FILE), journal_file(vm)];
    if let Ok(d) = std::fs::read_dir(vm.dir.join(DIR)) {
        for e in d.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                v.push(name);
            } else {
                written.push(e.path().join(RECORD));
            }
        }
    }
    for f in written {
        v.extend(
            crate::record::left_beside(&f)
                .iter()
                .map(|p| p.display().to_string()),
        );
    }
    v
}

pub(super) fn names(vm: &Vm) -> Vec<String> {
    list(vm).unwrap().into_iter().map(|s| s.name).collect()
}

/// A snapshot keeps a qcow2 disk inside it, and copies of the VM's OVMF variables, OpenCore
/// image and settings; a restore puts each back as it was, the snapshot and the later ones kept,
/// with nothing left beside the VM's files and no internal snapshot but the snapshots'. What a
/// snapshot alone holds is the disk's clusters written since, and a delete frees it. A stray
/// internal snapshot of reims-ctl's, which no snapshot names, goes at the next take, said, and
/// a user's own stays; a copy of the disk for another VM drops the snapshots' and keeps the
/// user's.
#[test]
fn a_snapshot_keeps_and_restores_a_vms_disk_files_and_settings() {
    let env = Env::new("snap-keep");
    let Some(img) = qemu_img_for(&env, "a_snapshot_keeps_and_restores") else {
        return;
    };
    let vm = x86_vm(&env, Some(&img));
    let disk = vm.disk();
    let tag_by_hand = |t: &str, disk: &Path| {
        run(
            &img,
            &[
                "snapshot".as_ref(),
                "-c".as_ref(),
                t.as_ref(),
                disk.as_os_str(),
            ],
        )
    };
    tag_by_hand("reims-ctl-0123456789abcdef", &disk);
    let cancel = AtomicBool::new(false);
    let mut said = Vec::new();
    let one = take(
        &vm,
        Some(" clean "),
        &mut |s| said.push(s.to_string()),
        &cancel,
    )
    .unwrap();
    assert_eq!(one.name, "clean");
    assert_eq!(
        said,
        [
            "removed 1 snapshot inside disk.qcow2 that no snapshot of t names, left by a take or \
          restore that stopped part way, or by the VM the disk was copied from"
        ]
    );
    assert_eq!(
        one.disks,
        [Disk {
            path: "disk.qcow2".into(),
            how: How::Internal
        }]
    );
    assert_eq!(
        one.files,
        [PathBuf::from("OVMF_VARS.fd"), "opencore.qcow2".into()]
    );
    assert!(one.left_out.is_empty() && one.absent.is_empty());
    assert_eq!(tags(&disk), [tag(&one.id)]);
    // Everything changes, and a second snapshot, named by its time, keeps that.
    write_qcow2(&img, &disk, b'b');
    std::fs::write(vm.dir.join("OVMF_VARS.fd"), b"vars two").unwrap();
    std::fs::write(vm.dir.join("opencore.qcow2"), b"opencore two").unwrap();
    let mut changed = Vm::load(&vm.dir).unwrap();
    changed.config.cpus = 2;
    changed.save().unwrap();
    let two = take(&changed, None, &mut |_| {}, &cancel).unwrap();
    assert_eq!(names(&vm), ["clean".to_string(), two.name.clone()]);
    assert!(take(&changed, Some("clean"), &mut |_| {}, &cancel).is_err());
    // "clean" alone holds the 2 MiB of a's the disk's b's replaced, and its L1 table.
    let h = held(&vm, &find(&vm, "clean").unwrap());
    assert!(!h.unknown && !h.copied, "{h:?}");
    assert!((2 * MIB..3 * MIB).contains(&h.bytes), "{h:?}");
    let back = restore(&changed, "clean", &mut |_| {}, &cancel).unwrap();
    assert!(
        back.starts_with("t: back as it was in \"clean\", taken "),
        "{back}"
    );
    assert_eq!(read_qcow2(&img, &disk), filled(b'a'));
    assert_eq!(
        std::fs::read(vm.dir.join("OVMF_VARS.fd")).unwrap(),
        b"vars one"
    );
    assert_eq!(
        std::fs::read(vm.dir.join("opencore.qcow2")).unwrap(),
        b"opencore one"
    );
    assert_eq!(Vm::load(&vm.dir).unwrap().config.cpus, 4);
    assert_eq!(leftovers(&vm), Vec::<String>::new());
    assert_eq!(tags(&disk), [tag(&one.id), tag(&two.id)]);
    // The later one is still there to go back to.
    restore(&vm, &two.name, &mut |_| {}, &cancel).unwrap();
    assert_eq!(read_qcow2(&img, &disk), filled(b'b'));
    assert_eq!(Vm::load(&vm.dir).unwrap().config.cpus, 2);
    // Renamed, then deleted: its internal snapshot and its directory go.
    rename(&vm, &two.name, "two").unwrap();
    assert_eq!(leftovers(&vm), Vec::<String>::new());
    let gone = delete(&vm, "two", &mut |_| {}).unwrap();
    assert!(
        gone.starts_with("t: deleted the snapshot \"two\", freeing "),
        "{gone}"
    );
    assert_eq!(names(&vm), ["clean"]);
    assert_eq!(tags(&disk), [tag(&one.id)]);
    assert!(!dir_of(&vm, &two.id).exists());
    // A copy of the disk for another VM carries "clean" inside it, which the copy drops, and
    // a user's own snapshot, which it keeps.
    tag_by_hand("mine", &disk);
    let copy = env.root.join("copy.qcow2");
    std::fs::copy(&disk, &copy).unwrap();
    assert_eq!(drop_carried(&copy, Profile::Q35X86_64).unwrap(), 1);
    assert_eq!(tags(&copy), ["mine"]);
    // A take leaves a user's own snapshot be.
    take(&vm, Some("later"), &mut |_| {}, &cancel).unwrap();
    assert!(tags(&disk).contains(&"mine".to_string()));
    // A record this build can't read as a snapshot, as a newer build's may be, leaves that
    // snapshot out of the list, and a take's tidying keeps its internal snapshot.
    let later = find(&vm, "later").unwrap();
    let record = dir_of(&vm, &later.id).join(RECORD);
    let text = std::fs::read_to_string(&record).unwrap();
    assert!(text.contains("how = \"internal\""), "{text}");
    std::fs::write(
        &record,
        text.replace("how = \"internal\"", "how = \"overlay\""),
    )
    .unwrap();
    assert_eq!(names(&vm), ["clean"]);
    take(&vm, Some("after"), &mut |_| {}, &cancel).unwrap();
    assert!(tags(&disk).contains(&tag(&later.id)));
    // One there that this build can't read at all is refused, naming it, and left as it is.
    let bytes = b"name = \"\xff\"\n";
    std::fs::write(&record, bytes).unwrap();
    for e in [
        list(&vm).unwrap_err(),
        rename(&vm, "clean", "x").unwrap_err(),
    ] {
        let r = (e.downcast_ref::<crate::record::Refused>()).unwrap_or_else(|| panic!("{e:#}"));
        assert_eq!(r.file, record);
    }
    assert_eq!(std::fs::read(&record).unwrap(), bytes);
    assert_eq!(crate::record::left_beside(&record), Vec::<PathBuf>::new());
}

/// A qcow2 disk over a backing file, as a VM can use one in place, keeps its snapshots
/// inside itself as any qcow2 disk does: their table is in its own header, and the backing file
/// stays as it was. The list shows them, what one alone holds is known, a restore puts the disk
/// back, and a delete takes its internal snapshot out.
#[test]
fn a_disk_over_a_backing_file_keeps_its_snapshots_inside_itself() {
    let env = Env::new("snap-backing");
    let Some(img) = qemu_img_for(&env, "a_disk_over_a_backing_file_keeps") else {
        return;
    };
    let vm = x86_vm(&env, Some(&img));
    let disk = vm.disk();
    let base = env.root.join("base.qcow2");
    std::fs::rename(&disk, &base).unwrap();
    run(
        &img,
        &[
            "create".as_ref(),
            "-q".as_ref(),
            "-f".as_ref(),
            "qcow2".as_ref(),
            "-F".as_ref(),
            "qcow2".as_ref(),
            "-b".as_ref(),
            base.as_os_str(),
            disk.as_os_str(),
        ],
    );
    let cancel = AtomicBool::new(false);
    let first = take(&vm, Some("first"), &mut |_| {}, &cancel).unwrap();
    assert_eq!(tags(&disk), [tag(&first.id)]);
    write_qcow2(&img, &disk, b'b');
    let second = take(&vm, Some("second"), &mut |_| {}, &cancel).unwrap();
    assert_eq!(names(&vm), ["first", "second"]);
    restore(&vm, "first", &mut |_| {}, &cancel).unwrap();
    assert_eq!(read_qcow2(&img, &disk), filled(b'a'));
    // Back before them, "second" alone holds the 2 MiB of b's the disk wrote over its backing
    // file's a's.
    let h = held(&vm, &find(&vm, "second").unwrap());
    assert!(!h.unknown && !h.copied, "{h:?}");
    assert!((2 * MIB..3 * MIB).contains(&h.bytes), "{h:?}");
    restore(&vm, "second", &mut |_| {}, &cancel).unwrap();
    assert_eq!(read_qcow2(&img, &disk), filled(b'b'));
    assert_eq!(read_qcow2(&img, &base), filled(b'a'));
    delete(&vm, "first", &mut |_| {}).unwrap();
    assert_eq!(tags(&disk), [tag(&second.id)]);
    assert_eq!(leftovers(&vm), Vec::<String>::new());
}

/// A user's own disk may lay its clusters out otherwise than qemu-img does unless told (extended
/// L2 entries, refcounts of 2 bits), and qemu-img takes snapshots inside it all the same: their
/// names read as any image's, where the space they hold does not. No file, and one that is no
/// qcow2 image, hold none; a table that can't be read is an error, not none, which a delete would
/// take for a snapshot already gone.
#[test]
fn the_snapshots_inside_a_disk_of_any_layout_are_named() {
    let env = Env::new("snap-layout");
    let disk = env.root.join("d.qcow2");
    let mut b = vec![0u8; 0x400];
    b[..4].copy_from_slice(b"QFI\xfb");
    b[4..8].copy_from_slice(&3u32.to_be_bytes());
    b[20..24].copy_from_slice(&17u32.to_be_bytes());
    // One snapshot, its table at 0x200: a name of 6 bytes after an id of 1.
    b[60..64].copy_from_slice(&1u32.to_be_bytes());
    b[64..72].copy_from_slice(&0x200u64.to_be_bytes());
    b[0x200 + 12..][..2].copy_from_slice(&1u16.to_be_bytes());
    b[0x200 + 14..][..2].copy_from_slice(&6u16.to_be_bytes());
    b[0x228..0x22f].copy_from_slice(b"1a name");
    // Extended L2 entries (incompatible bit 4) with refcounts of 16 bits, then of 2 bits.
    for (features, order) in [(1u64 << 4, 4u32), (0, 1)] {
        b[72..80].copy_from_slice(&features.to_be_bytes());
        b[96..100].copy_from_slice(&order.to_be_bytes());
        std::fs::write(&disk, &b).unwrap();
        assert_eq!(super::tags(&disk).unwrap(), ["a name"]);
        assert!(qcow2::Image::open(&disk).is_err());
    }
    assert!(tags(&env.root.join("gone.qcow2")).is_empty());
    std::fs::write(&disk, b"a raw disk").unwrap();
    assert!(tags(&disk).is_empty());
    std::fs::write(&disk, &b[..0x210]).unwrap();
    let e = super::tags(&disk).unwrap_err();
    assert!(format!("{e:#}").contains("d.qcow2"), "{e:#}");
}

/// A disk of extended L2 entries, which `qemu-img create -o extended_l2=on` makes and a create
/// takes, goes back to its snapshot, and a delete takes the snapshot out of it.
#[test]
fn a_disk_of_extended_l2_entries_goes_back_to_its_snapshot() {
    let env = Env::new("snap-extended-l2");
    let Some(img) = qemu_img_for(&env, "a_disk_of_extended_l2_entries_goes_back") else {
        return;
    };
    let vm = x86_vm(&env, Some(&img));
    let disk = vm.disk();
    std::fs::remove_file(&disk).unwrap();
    run(
        &img,
        &[
            "create".as_ref(),
            "-q".as_ref(),
            "-f".as_ref(),
            "qcow2".as_ref(),
            "-o".as_ref(),
            "extended_l2=on,cluster_size=128k".as_ref(),
            disk.as_os_str(),
            "4M".as_ref(),
        ],
    );
    write_qcow2(&img, &disk, b'a');
    let cancel = AtomicBool::new(false);
    let s = take(&vm, Some("s"), &mut |_| {}, &cancel).unwrap();
    assert_eq!(tags(&disk), [tag(&s.id)]);
    write_qcow2(&img, &disk, b'b');
    restore(&vm, "s", &mut |_| {}, &cancel).unwrap();
    assert_eq!(read_qcow2(&img, &disk), filled(b'a'));
    delete(&vm, "s", &mut |_| {}).unwrap();
    assert!(tags(&disk).is_empty());
    assert_eq!(leftovers(&vm), Vec::<String>::new());
}

/// A take whose second disk's internal snapshot fails leaves no snapshot: the first disk's is
/// deleted, and nothing is left in `snapshots`. A restore whose second disk fails to go back puts
/// the first back where it was, and the VM's files and settings, with no internal snapshot of
/// its own left.
#[test]
fn a_take_or_restore_that_fails_at_the_second_disk_leaves_the_vm_as_it_was() {
    let env = Env::new("snap-fail");
    let Some(img) = qemu_img_for(&env, "a_take_or_restore_that_fails") else {
        return;
    };
    let vm = x86_vm(&env, Some(&img));
    let (first, second) = (vm.disk(), vm.dir.join("second.qcow2"));
    new_qcow2(&img, &second, b'a');
    let p = Parts {
        disks: vec![
            ("disk.qcow2".into(), ImageFormat::Qcow2),
            ("second.qcow2".into(), ImageFormat::Qcow2),
        ],
        files: vec!["OVMF_VARS.fd".into()],
        left_out: Vec::new(),
        memory: false,
    };
    let cancel = AtomicBool::new(false);
    FAIL.with(|f| *f.borrow_mut() = Some(("-c".into(), second.clone())));
    let e = take_parts(&vm, &p, Some("s"), &mut |_| {}, &cancel).unwrap_err();
    assert!(format!("{e:#}").contains("as the test asked"), "{e:#}");
    assert!(tags(&first).is_empty() && tags(&second).is_empty());
    assert!(list(&vm).unwrap().is_empty());
    assert_eq!(leftovers(&vm), Vec::<String>::new());
    // Taken, then everything changes.
    FAIL.with(|f| *f.borrow_mut() = None);
    let s = take_parts(&vm, &p, Some("s"), &mut |_| {}, &cancel).unwrap();
    for d in [&first, &second] {
        write_qcow2(&img, d, b'b');
    }
    std::fs::write(vm.dir.join("OVMF_VARS.fd"), b"vars two").unwrap();
    let mut changed = Vm::load(&vm.dir).unwrap();
    changed.config.cpus = 2;
    changed.save().unwrap();
    let before = std::fs::read(vm.dir.join(CONFIG_FILE)).unwrap();
    FAIL.with(|f| *f.borrow_mut() = Some(("-a".into(), second.clone())));
    let e = restore(&changed, "s", &mut |_| {}, &cancel).unwrap_err();
    FAIL.with(|f| *f.borrow_mut() = None);
    assert!(format!("{e:#}").starts_with("t is as it was: "), "{e:#}");
    for d in [&first, &second] {
        assert_eq!(read_qcow2(&img, d), filled(b'b'), "{}", d.display());
        assert_eq!(tags(d), [tag(&s.id)], "{}", d.display());
    }
    assert_eq!(
        std::fs::read(vm.dir.join("OVMF_VARS.fd")).unwrap(),
        b"vars two"
    );
    assert_eq!(std::fs::read(vm.dir.join(CONFIG_FILE)).unwrap(), before);
    assert_eq!(leftovers(&vm), Vec::<String>::new());
    // And then it goes back.
    restore(&changed, "s", &mut |_| {}, &cancel).unwrap();
    for d in [&first, &second] {
        assert_eq!(read_qcow2(&img, d), filled(b'a'), "{}", d.display());
    }
}

/// A restore cut off after any of its steps (the files copied beside, the disks' state kept,
/// the disks taken back, each file moved aside and put in place, the settings written, all but
/// the journal removed) leaves its journal: until the restore is run again, the VM does not start
/// and every other snapshot command refuses, saying so, and the next take's tidying keeps the
/// disk's undo snapshot. Run again, the restore finishes from where it stopped, and a cut of
/// that run is finished by the next: the VM is as the snapshot has it, its other snapshots kept,
/// with no undo snapshot, file beside the VM's or journal left.
#[test]
fn a_restore_cut_off_at_any_step_is_refused_until_run_again_which_finishes_it() {
    let env = Env::new("snap-cut");
    let Some(img) = qemu_img_for(&env, "a_restore_cut_off_at_any_step") else {
        return;
    };
    let vm = x86_vm(&env, Some(&img));
    raw_image(&vm.dir.join("data.img"), b'a');
    let p = Parts {
        disks: vec![
            ("disk.qcow2".into(), ImageFormat::Qcow2),
            ("data.img".into(), ImageFormat::Raw),
        ],
        files: vec![
            "OVMF_VARS.fd".into(),
            "opencore.qcow2".into(),
            "later.bin".into(),
        ],
        left_out: Vec::new(),
        memory: false,
    };
    let cancel = AtomicBool::new(false);
    let s = take_parts(&vm, &p, Some("s"), &mut |_| {}, &cancel).unwrap();
    assert_eq!(s.absent, [PathBuf::from("later.bin")]);
    let other = take_parts(&vm, &p, Some("other"), &mut |_| {}, &cancel).unwrap();
    let settings = std::fs::read(vm.dir.join(CONFIG_FILE)).unwrap();
    // The cuts, in the order a restore reaches them; a run again from the disks' going back
    // on has neither the first two nor the moves aside.
    let order: Vec<String> = (["prepare", "undo", "apply"].map(String::from).into_iter())
        .chain(
            ["data.img", "OVMF_VARS.fd", "opencore.qcow2"]
                .iter()
                .flat_map(|r| [format!("moved {r}"), format!("swapped {r}")]),
        )
        .chain(["settings", "finish"].map(String::from))
        .collect();
    let refused = "t: a restore of \"s\" was cut off; run it again to finish it: reims-ctl \
                   snapshot restore t \"s\"";
    for (i, at) in order.iter().enumerate() {
        write_qcow2(&img, &vm.disk(), b'b');
        raw_image(&vm.dir.join("data.img"), b'b');
        std::fs::write(vm.dir.join("OVMF_VARS.fd"), b"vars two").unwrap();
        std::fs::write(vm.dir.join("opencore.qcow2"), b"opencore two").unwrap();
        std::fs::write(vm.dir.join("later.bin"), b"later").unwrap();
        let mut changed = Vm::load(&vm.dir).unwrap();
        changed.config.cpus = 2;
        changed.save().unwrap();
        CUT.with(|c| *c.borrow_mut() = Some(at.clone()));
        let e = restore(&changed, "s", &mut |_| {}, &cancel).unwrap_err();
        assert!(was_cut(&e), "{at}: {e:#}");
        let now = Vm::load(&vm.dir).unwrap();
        let refusals = [
            take(&now, Some("x"), &mut |_| {}, &cancel).unwrap_err(),
            rename(&now, "other", "x").unwrap_err(),
            delete(&now, "other", &mut |_| {}).unwrap_err(),
            restore(&now, "other", &mut |_| {}, &cancel).unwrap_err(),
            runtime::start(
                &now,
                crate::host::Host::current(),
                true,
                &runtime::StartExtras::default(),
                &mut |_| {},
            )
            .unwrap_err(),
        ];
        for e in refusals {
            assert_eq!(format!("{e:#}"), refused, "{at}");
        }
        // Tidying, as a take does, keeps the undo snapshot while the journal is there.
        let before = tags(&vm.disk());
        tidy(&now, &parts(&now), &mut |_| {});
        assert_eq!(tags(&vm.disk()), before, "{at}");
        // Run again, cut once more at the next cut that run reaches.
        let fresh_again = i < 2;
        let next = (order.iter().enumerate())
            .find(|(k, p)| *k > i && (fresh_again || !p.starts_with("moved ")))
            .map_or("finish".to_string(), |(_, p)| p.clone());
        CUT.with(|c| *c.borrow_mut() = Some(next.clone()));
        let e = restore(&now, "s", &mut |_| {}, &cancel).unwrap_err();
        assert!(was_cut(&e), "{at}, then {next}: {e:#}");
        assert_eq!(
            cut_off(&Vm::load(&vm.dir).unwrap()).as_deref(),
            refused.strip_prefix("t: "),
            "{at}, then {next}"
        );
        // And again, to the end.
        let now = Vm::load(&vm.dir).unwrap();
        let back = restore(&now, "s", &mut |_| {}, &cancel).unwrap();
        assert!(back.starts_with("t: back as it was in \"s\""), "{back}");
        assert_eq!(read_qcow2(&img, &vm.disk()), filled(b'a'), "{at}");
        assert_eq!(
            std::fs::read(vm.dir.join("data.img")).unwrap(),
            filled(b'a')
        );
        assert_eq!(
            std::fs::read(vm.dir.join("OVMF_VARS.fd")).unwrap(),
            b"vars one"
        );
        assert_eq!(
            std::fs::read(vm.dir.join("opencore.qcow2")).unwrap(),
            b"opencore one"
        );
        assert!(!vm.dir.join("later.bin").exists(), "{at}");
        assert_eq!(std::fs::read(vm.dir.join(CONFIG_FILE)).unwrap(), settings);
        assert_eq!(tags(&vm.disk()), [tag(&s.id), tag(&other.id)], "{at}");
        assert_eq!(leftovers(&vm), Vec::<String>::new(), "{at}");
        assert_eq!(cut_off(&now), None);
    }
}

/// A VM with a snapshot and all that a restore of it puts back: a qcow2 disk, a raw one, its files,
/// one it did not have then, and its settings.
struct Whole {
    env: Env,
    img: PathBuf,
    vm: Vm,
    p: Parts,
}

impl Whole {
    fn new(tag: &str, test: &str) -> Option<Whole> {
        let env = Env::new(tag);
        let img = qemu_img_for(&env, test)?;
        let vm = x86_vm(&env, Some(&img));
        raw_image(&vm.dir.join("data.img"), b'a');
        let p = Parts {
            disks: vec![
                ("disk.qcow2".into(), ImageFormat::Qcow2),
                ("data.img".into(), ImageFormat::Raw),
            ],
            files: vec![
                "OVMF_VARS.fd".into(),
                "opencore.qcow2".into(),
                "later.bin".into(),
            ],
            left_out: Vec::new(),
            memory: false,
        };
        Some(Whole { env, img, vm, p })
    }

    fn take(&self, name: &str) -> Result<Snapshot> {
        let vm = Vm::load(&self.vm.dir)?;
        take_parts(
            &vm,
            &self.p,
            Some(name),
            &mut |_| {},
            &AtomicBool::new(false),
        )
    }

    fn restore(&self, name: &str) -> Result<String> {
        let vm = Vm::load(&self.vm.dir)?;
        restore(&vm, name, &mut |_| {}, &AtomicBool::new(false))
    }

    /// Changes all that a snapshot keeps.
    fn change(&self) {
        let dir = &self.vm.dir;
        write_qcow2(&self.img, &self.vm.disk(), b'b');
        raw_image(&dir.join("data.img"), b'b');
        std::fs::write(dir.join("OVMF_VARS.fd"), b"vars two").unwrap();
        std::fs::write(dir.join("opencore.qcow2"), b"opencore two").unwrap();
        std::fs::write(dir.join("later.bin"), b"later").unwrap();
        let mut changed = Vm::load(dir).unwrap();
        changed.config.cpus = 2;
        changed.save().unwrap();
    }

    /// Each part of the VM, by whether it is as it was before [`Whole::change`].
    fn parts(&self) -> Vec<(&'static str, Option<bool>)> {
        let dir = &self.vm.dir;
        let is = |now: Vec<u8>, a: &[u8], b: &[u8]| match now {
            n if n == a => Some(true),
            n if n == b => Some(false),
            _ => None,
        };
        let read = |f: &str| std::fs::read(dir.join(f)).unwrap_or_default();
        let disk = read_qcow2(&self.img, &self.vm.disk());
        vec![
            ("disk", is(disk, &filled(b'a'), &filled(b'b'))),
            ("data", is(read("data.img"), &filled(b'a'), &filled(b'b'))),
            ("vars", is(read("OVMF_VARS.fd"), b"vars one", b"vars two")),
            (
                "opencore",
                is(read("opencore.qcow2"), b"opencore one", b"opencore two"),
            ),
            ("later", is(read("later.bin"), b"", b"later")),
            (
                "settings",
                match Vm::load(dir).unwrap().config.cpus {
                    4 => Some(true),
                    2 => Some(false),
                    _ => None,
                },
            ),
        ]
    }

    /// Whether every part is as it was before [`Whole::change`], or, `then` false, after it.
    fn all(&self, then: bool) -> bool {
        self.parts().iter().all(|(_, is)| *is == Some(then))
    }

    /// What a restore left beside the VM's files or in its `snapshots`, but for the small files a
    /// save that a dying host cut off leaves ([`crate::record::beside`]).
    fn left(&self) -> Vec<String> {
        let mut left = leftovers(&self.vm);
        left.retain(|f| !f.ends_with(".tmp"));
        left
    }

    /// Keeps the VM's directory, for [`Whole::back`].
    fn keep(&self) {
        copy_dir(&self.vm.dir, &self.env.root.join("kept"));
    }

    /// Puts the VM's directory back as it was kept.
    fn back(&self) {
        std::fs::remove_dir_all(&self.vm.dir).unwrap();
        copy_dir(&self.env.root.join("kept"), &self.vm.dir);
    }
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let (from, name) = (e.as_ref().unwrap().path(), e.unwrap().file_name());
        if from.is_dir() {
            copy_dir(&from, &to.join(name));
        } else {
            std::fs::copy(&from, to.join(name)).unwrap();
        }
    }
}

/// A restore of which one step is refused, or which is cut off at it, leaves the VM as it was, or
/// says that it is to be run again; never a VM of which some is the snapshot's and some is not
/// that would start so. The next restore ends whole, with nothing left beside the VM's files.
fn a_restore_refused_or_cut_off_at_any_step_leaves_no_mix(turns: Turns) {
    let Some(w) = Whole::new("snap-refused", "a_restore_refused_or_cut_off") else {
        return;
    };
    w.take("s").unwrap();
    w.change();
    w.keep();
    let mut bad = Vec::new();
    let look = |answer: Result<String>, step: &str| {
        let waits = cut_off(&w.vm).is_some();
        if !waits && !w.all(answer.is_ok()) {
            bad.push(format!("{step}: {answer:?}, and {:?}", w.parts()));
        }
        tidy(&w.vm, &w.p, &mut |_| {});
        let left = w.left();
        let again = w.restore("s");
        let after = w.left();
        let inside = tags(&w.vm.disk()).len();
        if again.is_err()
            || !w.all(true)
            || inside != 1
            || !after.is_empty()
            || !(waits || left.is_empty())
        {
            let parts = w.parts();
            bad.push(format!(
                "{step}, run again: {again:?}, {parts:?}, {inside} inside, {left:?}, {after:?}"
            ));
        }
        w.back();
    };
    let steps = turns.take(|turn| turn.run(|| w.restore("s")), look);
    assert!(steps.len() * turns.of > 30, "{steps:#?}");
    assert_eq!(bad, Vec::<String>::new());
}
crate::testenv::share_turns!(
    a_restore_refused_or_cut_off_at_any_step_leaves_no_mix,
    "copy vm.toml"
);

/// A take of which one step is refused, or which is cut off at it, changes nothing of the VM, and
/// has the snapshot whole or not at all; the next take ends whole, and leaves nothing of the first.
fn a_take_refused_or_cut_off_at_any_step_is_whole_or_not_there(turns: Turns) {
    let Some(w) = Whole::new("snap-take-refused", "a_take_refused_or_cut_off") else {
        return;
    };
    w.keep();
    let mut bad = Vec::new();
    let look = |answer: Result<Snapshot>, step: &str| {
        let there = names(&w.vm) == ["s"];
        if there != answer.is_ok() || !w.all(true) {
            bad.push(format!("{step}: {answer:?}, and {:?}", w.parts()));
        }
        let next = w.take("next");
        let (inside, after) = (tags(&w.vm.disk()).len(), w.left());
        let listed = names(&w.vm).len();
        if next.is_err() || inside != listed || !after.is_empty() {
            bad.push(format!(
                "{step}, then: {next:?}, {inside} inside, {after:?}"
            ));
        }
        w.change();
        for name in names(&w.vm) {
            if let e @ Err(_) = w.restore(&name) {
                bad.push(format!("{step}: a restore of {name}: {e:?}"));
            } else if !w.all(true) {
                bad.push(format!("{step}: a restore of {name}: {:?}", w.parts()));
            }
        }
        w.back();
    };
    let steps = turns.take(|turn| turn.run(|| w.take("s")), look);
    assert!(steps.len() * turns.of > 15, "{steps:#?}");
    assert_eq!(bad, Vec::<String>::new());
}
crate::testenv::share_turns!(a_take_refused_or_cut_off_at_any_step_is_whole_or_not_there);

/// A delete of which one step is refused, or which is cut off at it, keeps the snapshot whole or
/// takes it off the list, for good; the next one before a start frees what is left of it, and the
/// VM and its other snapshot stay as they are.
fn a_delete_refused_or_cut_off_at_any_step_keeps_the_snapshot_or_ends(turns: Turns) {
    let Some(w) = Whole::new("snap-delete-refused", "a_delete_refused_or_cut_off") else {
        return;
    };
    w.take("s").unwrap();
    w.take("other").unwrap();
    w.change();
    w.keep();
    let mut bad = Vec::new();
    let delete = || delete(&Vm::load(&w.vm.dir)?, "s", &mut |_| {});
    let look = |answer: Result<String>, step: &str| {
        finish_deletes(&w.vm, &mut |_| {});
        let listed = names(&w.vm);
        let (inside, after) = (tags(&w.vm.disk()).len(), w.left());
        let gone = !listed.iter().any(|n| n == "s");
        if (answer.is_ok() && !gone) || inside != listed.len() || !after.is_empty() || !w.all(false)
        {
            bad.push(format!(
                "{step}: {answer:?}, {listed:?}, {inside} inside, {after:?}"
            ));
        }
        for name in listed {
            if let e @ Err(_) = w.restore(&name) {
                bad.push(format!("{step}: a restore of {name}: {e:?}"));
            } else if !w.all(true) {
                bad.push(format!("{step}: a restore of {name}: {:?}", w.parts()));
            }
        }
        w.back();
    };
    let steps = turns.take(|turn| turn.run(delete), look);
    assert!(steps.len() * turns.of > 2, "{steps:#?}");
    assert_eq!(bad, Vec::<String>::new());
}
crate::testenv::share_turns!(a_delete_refused_or_cut_off_at_any_step_keeps_the_snapshot_or_ends);

/// Marks one cluster past the end of the qcow2 image at `disk` as in use, which no table refers
/// to: what qemu-img leaves where it is cut off between raising a refcount and writing the table
/// that refers to the cluster.
fn leak_a_cluster(disk: &Path) {
    use crate::os::FileExt;
    let f = (std::fs::OpenOptions::new().read(true).write(true))
        .open(disk)
        .unwrap();
    let mut h = [0u8; 104];
    f.read_exact_at(&mut h, 0).unwrap();
    let be32 = |o: usize| u32::from_be_bytes(h[o..o + 4].try_into().unwrap());
    let be64 = |o: usize| u64::from_be_bytes(h[o..o + 8].try_into().unwrap());
    let cluster = 1u64 << be32(20);
    let bytes = (1u64 << be32(96)) / 8;
    let mut e = [0u8; 8];
    f.read_exact_at(&mut e, be64(48)).unwrap();
    let block = u64::from_be_bytes(e);
    let index = f.metadata().unwrap().len().div_ceil(cluster);
    assert!(index < cluster / bytes, "past the first refcount block");
    reims_restore::sys::set_len(&f, (index + 1) * cluster).unwrap();
    let mut one = vec![0u8; bytes as usize];
    *one.last_mut().unwrap() = 1;
    f.write_all_at(&one, block + index * bytes).unwrap();
}

/// What a cut-off take, restore or delete left (a hidden directory in `snapshots`, a stray
/// internal snapshot) has the next take free the clusters qemu-img left in use, saying so; with
/// nothing such left, a take leaves the image be.
#[test]
fn a_take_after_a_cut_off_one_frees_the_clusters_it_left_in_use() {
    let env = Env::new("snap-leak");
    let Some(img) = qemu_img_for(&env, "a_take_after_a_cut_off_one_frees") else {
        return;
    };
    let vm = x86_vm(&env, Some(&img));
    let check = || {
        Command::new(&img)
            .args(["check", "-f", "qcow2"])
            .arg(vm.disk())
            .output()
            .unwrap()
            .status
            .code()
    };
    let cancel = AtomicBool::new(false);
    leak_a_cluster(&vm.disk());
    // qemu-img check's 3: leaked clusters, and nothing else wrong.
    assert_eq!(check(), Some(3));
    let mut said = Vec::new();
    take(&vm, Some("one"), &mut |l| said.push(l.to_string()), &cancel).unwrap();
    assert!(said.is_empty(), "{said:?}");
    assert_eq!(check(), Some(3));
    std::fs::create_dir(vm.dir.join(DIR).join(".0123456789abcdef.part")).unwrap();
    take(&vm, Some("two"), &mut |l| said.push(l.to_string()), &cancel).unwrap();
    assert_eq!(
        said,
        ["freed 1 cluster of disk.qcow2 that a cut-off snapshot step left in use"]
    );
    assert_eq!(check(), Some(0));
    assert_eq!(names(&vm), ["one", "two"]);
    assert_eq!(leftovers(&vm), Vec::<String>::new());
}

/// A disk counts its clusters lazily once it holds a snapshot, and no longer once that is deleted,
/// with extended L2 entries or compressed clusters as without: its header alone is read. One of
/// version 2 never does, nor a raw one, or one that isn't there.
#[test]
fn only_a_disk_with_snapshots_counts_lazily() {
    let env = Env::new("snap-lazy");
    let Some(img) = qemu_img_for(&env, "only_a_disk_with_snapshots") else {
        return;
    };
    let raw = env.root.join("raw.img");
    raw_image(&raw, b'a');
    assert!(!counts_lazily(&raw));
    assert!(!counts_lazily(&env.root.join("gone.qcow2")));
    let image = |name: &str, args: &[&str]| {
        let disk = env.root.join(name);
        let mut a: Vec<&std::ffi::OsStr> = vec!["convert".as_ref()];
        a.extend(args.iter().map(std::ffi::OsStr::new));
        a.extend(["-f", "raw", "-O", "qcow2"].map(std::ffi::OsStr::new));
        a.extend([raw.as_os_str(), disk.as_os_str()]);
        run(&img, &a);
        disk
    };
    let snapshot = |what: &str, disk: &Path| {
        let a = ["snapshot".as_ref(), what.as_ref(), "s".as_ref()];
        run(&img, &[&a[..], &[disk.as_os_str()]].concat());
    };
    let plain = image("plain.qcow2", &[]);
    assert!(!counts_lazily(&plain));
    snapshot("-c", &plain);
    assert!(counts_lazily(&plain));
    snapshot("-d", &plain);
    assert!(!counts_lazily(&plain));
    let extended = image("extended.qcow2", &["-o", "extended_l2=on"]);
    snapshot("-c", &extended);
    assert!(counts_lazily(&extended));
    let old = image("old.qcow2", &["-o", "compat=0.10"]);
    snapshot("-c", &old);
    assert!(!counts_lazily(&old));
    let compressed = image("compressed.qcow2", &["-c"]);
    assert!(!counts_lazily(&compressed));
    snapshot("-c", &compressed);
    assert!(counts_lazily(&compressed));
    let header = env.root.join("header.qcow2");
    std::fs::write(&header, &std::fs::read(&compressed).unwrap()[..104]).unwrap();
    assert!(counts_lazily(&header));
}

/// A disk with snapshots counts its clusters lazily ([`counts_lazily`]), so where its QEMU was
/// killed the image says so and its counts are off. Its snapshots read as before, and
/// the next qemu-img that writes it puts the counts right first: a take and a restore go as ever.
#[test]
fn a_disk_whose_qemu_was_killed_takes_and_restores_snapshots() {
    use crate::os::FileExt;
    let env = Env::new("snap-killed");
    let Some(img) = qemu_img_for(&env, "a_disk_whose_qemu_was_killed") else {
        return;
    };
    let vm = x86_vm(&env, Some(&img));
    let (cancel, mut quiet) = (AtomicBool::new(false), |_: &str| {});
    take(&vm, Some("one"), &mut quiet, &cancel).unwrap();
    write_qcow2(&img, &vm.disk(), b'b');
    leak_a_cluster(&vm.disk());
    // The dirty bit, bit 0 of the header's incompatible features.
    let f = (std::fs::OpenOptions::new().write(true))
        .open(vm.disk())
        .unwrap();
    f.write_all_at(&[1], 79).unwrap();
    drop(f);
    assert_eq!(names(&vm), ["one"]);
    take(&vm, Some("two"), &mut quiet, &cancel).unwrap();
    let mut feature = [0u8; 1];
    let f = std::fs::File::open(vm.disk()).unwrap();
    f.read_exact_at(&mut feature, 79).unwrap();
    assert_eq!(feature, [0]);
    let check = Command::new(&img)
        .args(["check", "-f", "qcow2"])
        .arg(vm.disk())
        .status()
        .unwrap();
    assert_eq!(check.code(), Some(0));
    restore(&vm, "one", &mut quiet, &cancel).unwrap();
    let first = &read_qcow2(&img, &vm.disk())[..2 << 20];
    assert!(first.iter().all(|&b| b == b'a'));
}

/// A raw disk is kept as a file of its own, a reflink or clone where the temporary directory's
/// file system makes one, else a full copy, which says so first, and comes back with its bytes
/// and holes. A raw disk needs no qemu-img.
#[test]
fn a_raw_disk_is_kept_as_a_file_of_its_own_and_comes_back() {
    let env = Env::new("snap-raw");
    let vm = x86_vm(&env, None);
    let cancel = AtomicBool::new(false);
    let mut said = Vec::new();
    let s = take(&vm, Some("raw"), &mut |l| said.push(l.to_string()), &cancel).unwrap();
    let how = s.disks[0].how;
    assert_eq!(s.disks[0].path, Path::new("disk.img"));
    match how {
        How::Clone => assert!(said.is_empty(), "{said:?}"),
        How::Copy => assert!(
            said[0].starts_with("copying disk.img in full, "),
            "{said:?}"
        ),
        How::Internal => panic!("a raw disk kept inside itself"),
    }
    assert_eq!(held(&vm, &s).copied, how == How::Copy);
    raw_image(&vm.disk(), b'b');
    assert_eq!(restore_copy(&vm, &s).is_some(), how == How::Copy);
    restore(&vm, "raw", &mut |_| {}, &cancel).unwrap();
    assert_eq!(std::fs::read(vm.disk()).unwrap(), filled(b'a'));
    // Its holes came back as holes: it takes no more space than the snapshot's file. (Not 2 MiB
    // on every file system: APFS fills a gap this small, measured on macOS 27 as the disk's 2 MiB
    // at the take and its clones' 4 MiB.)
    let kept = dir_of(&vm, &s.id).join("disks").join("disk.img");
    let space = |p: &Path| crate::os::allocated(&std::fs::metadata(p).unwrap());
    let (back, kept) = (space(&vm.disk()), space(&kept));
    assert!(
        back <= kept,
        "{back} bytes, where the snapshot's file takes {kept}"
    );
    assert_eq!(leftovers(&vm), Vec::<String>::new());
    // Deleting the VM deletes its snapshots, which are in its directory.
    crate::cli::delete_vm("t", false).unwrap();
    assert!(!vm.dir.exists());
}

/// What a newer reims-ctl wrote, keys and tables this one does not know, stays as it wrote it: a
/// rename edits the record's name alone and leaves every other byte, and a restore puts the
/// settings' bytes back as the snapshot copied them, though a save since dropped what this
/// reims-ctl does not know.
#[test]
fn a_record_and_the_settings_keep_what_a_newer_reims_ctl_wrote() {
    let env = Env::new("snap-newer");
    let vm = x86_vm(&env, None);
    let cancel = AtomicBool::new(false);
    let cfg = vm.dir.join(CONFIG_FILE);
    let mut settings = std::fs::read_to_string(&cfg).unwrap();
    settings.insert_str(0, "later_key = 'kept'   # a newer build's\n");
    settings.push_str("\n[later_table]\nx = [1, 2]\n");
    std::fs::write(&cfg, &settings).unwrap();
    let s = take(&vm, Some("first"), &mut |_| {}, &cancel).unwrap();
    let mut changed = vm.config.clone();
    changed.memory_mib += 1024;
    Vm {
        dir: vm.dir.clone(),
        config: changed,
    }
    .save()
    .unwrap();
    assert_ne!(std::fs::read_to_string(&cfg).unwrap(), settings);
    restore(&vm, "first", &mut |_| {}, &cancel).unwrap();
    assert_eq!(std::fs::read_to_string(&cfg).unwrap(), settings);

    let record = dir_of(&vm, &s.id).join(RECORD);
    let text = std::fs::read_to_string(&record).unwrap();
    assert!(text.contains("\nname = \"first\"\n") || text.starts_with("name = \"first\"\n"));
    assert!(
        text.contains("\ntaken = ") && text.contains("\n[[disk]]"),
        "{text}"
    );
    let newer = (text.replacen(
        "\ntaken = ",
        "\nlater_key = { a = 1, b = [2, 3] } # kept\ntaken = ",
        1,
    ))
    .replacen(
        "\n[[disk]]",
        "\n[later_table]\nmode = 'literal'\n\n[[disk]]",
        1,
    );
    std::fs::write(&record, &newer).unwrap();
    assert_eq!(names(&vm), ["first"]);
    rename(&vm, "first", "second").unwrap();
    assert_eq!(
        std::fs::read_to_string(&record).unwrap(),
        newer.replacen("name = \"first\"", "name = \"second\"", 1)
    );
    assert_eq!(names(&vm), ["second"]);
    assert_eq!(leftovers(&vm), Vec::<String>::new());
}

/// The copy arm, where the file system makes no reflink: a full copy of the data alone, its
/// holes left holes, said first with its size and why; refused where the free space is short of
/// it, with both; and a stop part way, here between two disks, leaves neither.
#[test]
fn a_raw_disk_where_no_reflink_is_made_is_copied_in_full_or_refused() {
    let env = Env::new("snap-copy");
    let d = env.root.clone();
    let (a, b) = (d.join("a.img"), d.join("b.img"));
    for p in [&a, &b] {
        use crate::os::FileExt;
        let f = std::fs::File::create(p).unwrap();
        f.write_all_at(&vec![7u8; 3 * MIB as usize], 0).unwrap();
        reims_restore::sys::set_len(&f, 64 * MIB).unwrap();
        f.write_all_at(b"tail", 60 * MIB).unwrap();
    }
    let none = |_: &Path, _: &Path| -> std::result::Result<(), String> {
        Err("tmpfs makes no reflinks".to_string())
    };
    let plenty = |_: &Path| -> Result<u64> { Ok(u64::MAX) };
    let cancel = AtomicBool::new(false);
    let pair = vec![(a.clone(), d.join("s").join("a.img"))];
    let mut said = Vec::new();
    let hows = keep_raw_with(
        &pair,
        &none,
        &plenty,
        &mut |l| said.push(l.to_string()),
        &cancel,
    )
    .unwrap();
    assert_eq!(hows, [How::Copy]);
    let data = copy::data_bytes(&a).unwrap();
    assert_eq!(
        said[0],
        copy::in_full("a.img", data, "tmpfs makes no reflinks")
    );
    assert!(said.last().unwrap().contains("100% of"), "{said:?}");
    assert_eq!(
        std::fs::read(&pair[0].1).unwrap(),
        std::fs::read(&a).unwrap()
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let m = std::fs::metadata(&pair[0].1).unwrap();
        assert!(m.blocks() * 512 < 8 * MIB, "{} bytes", m.blocks() * 512);
    }
    // Short of space: refused, with what it copies and what is free, and nothing made.
    let pairs = vec![
        (a.clone(), d.join("t").join("a.img")),
        (b.clone(), d.join("t").join("b.img")),
    ];
    let e = keep_raw_with(&pairs, &none, &|_| Ok(MIB), &mut |_| {}, &cancel).unwrap_err();
    let e = format!("{e:#}");
    assert!(
        e.starts_with(&format!(
            "not enough space for a full copy: it copies {} of data, and ",
            size(2 * data)
        )) && e.ends_with(&format!(" has {} free", size(MIB))),
        "{e}"
    );
    assert!(!pairs[0].1.exists() && !pairs[1].1.exists());
    // Stopped once the first is copied: neither is left.
    let stop = AtomicBool::new(false);
    let e = keep_raw_with(
        &pairs,
        &none,
        &plenty,
        &mut |l| {
            if l.contains("a.img in full (") && l.contains("100% of") {
                stop.store(true, Ordering::SeqCst);
            }
        },
        &stop,
    )
    .unwrap_err();
    assert_eq!(format!("{e:#}"), "stopped");
    assert!(!pairs[0].1.exists() && !pairs[1].1.exists());
}

/// An arm64 VM past its first boot, with a raw disk and its auxiliary storage.
pub(crate) fn arm64_vm(env: &Env) -> Vm {
    let dir = env.root.join("vms").join("t");
    std::fs::create_dir_all(&dir).unwrap();
    let mut c = crate::vm::tests::x86_64_config();
    c.profile = Profile::VmappleArm64;
    c.q35 = None;
    c.disk = "disk.img".into();
    c.disk_format = ImageFormat::Raw;
    c.vmapple = Some(Vmapple {
        aux: "aux.img".into(),
        ecid: 0x1234,
        serial: None,
        sip_off: false,
    });
    raw_image(&dir.join("disk.img"), b'a');
    std::fs::write(dir.join("aux.img"), b"aux").unwrap();
    let vm = Vm { dir, config: c };
    register(&vm);
    vm
}

/// An arm64 VM's raw disk and auxiliary storage are kept; a snapshot taken before its first
/// start, which makes the storage QEMU attaches, puts it back without that file.
#[test]
fn an_arm64_vm_s_snapshot_keeps_its_auxiliary_storage() {
    let env = Env::new("snap-arm64");
    let vm = arm64_vm(&env);
    let cancel = AtomicBool::new(false);
    let first = take(&vm, Some("restored"), &mut |_| {}, &cancel).unwrap();
    assert_eq!(
        first.absent,
        ["aux.img.trimmed", "config.cpio"].map(PathBuf::from)
    );
    std::fs::write(vm.aux_trimmed(), b"nvram one").unwrap();
    std::fs::write(vm.ambrosia_config(), b"a bundle").unwrap();
    let booted = take(&vm, Some("booted"), &mut |_| {}, &cancel).unwrap();
    assert_eq!(
        booted.files,
        ["aux.img.trimmed", "config.cpio"].map(PathBuf::from)
    );
    std::fs::write(vm.aux_trimmed(), b"nvram two").unwrap();
    std::fs::write(vm.ambrosia_config(), b"another").unwrap();
    restore(&vm, "booted", &mut |_| {}, &cancel).unwrap();
    assert_eq!(std::fs::read(vm.aux_trimmed()).unwrap(), b"nvram one");
    assert_eq!(std::fs::read(vm.ambrosia_config()).unwrap(), b"a bundle");
    restore(&vm, "restored", &mut |_| {}, &cancel).unwrap();
    assert!(!vm.aux_trimmed().exists());
    assert_eq!(leftovers(&vm), Vec::<String>::new());
}

/// An arm64 VM whose settings hold its ECID as an integer past 2^63, as a person may write them,
/// goes back to its snapshot, as it opens and saves: the ECID is written as text there.
#[test]
fn an_arm64_vm_with_its_ecid_as_a_large_integer_goes_back() {
    let env = Env::new("snap-arm64-ecid");
    let mut vm = arm64_vm(&env);
    vm.config.vmapple.as_mut().unwrap().ecid = 0xc208_f7ea_febd_c581;
    vm.save().unwrap();
    let file = vm.dir.join(CONFIG_FILE);
    let ours = std::fs::read_to_string(&file).unwrap();
    let hand = ours.replace("\"0xc208f7eafebdc581\"", "13981697631839962497");
    assert_ne!(hand, ours);
    std::fs::write(&file, &hand).unwrap();
    let cancel = AtomicBool::new(false);
    let s = take(&vm, Some("one"), &mut |_| {}, &cancel).unwrap();
    let kept = std::fs::read_to_string(dir_of(&vm, &s.id).join(CONFIG_FILE)).unwrap();
    assert_eq!(kept, hand, "the copy is the file's bytes");
    restore(&vm, "one", &mut |_| {}, &cancel).unwrap();
    assert_eq!(std::fs::read_to_string(&file).unwrap(), ours);
    assert_eq!(Vm::load(&vm.dir).unwrap().config, vm.config);
    assert_eq!(leftovers(&vm), Vec::<String>::new());
}

/// An arm64 VM's qcow2 disk is kept inside itself, as an x86-64 VM's is, and goes back with the
/// small files.
#[test]
fn an_arm64_vms_qcow2_disk_goes_back_to_its_snapshot() {
    let env = Env::new("snap-arm64-qcow2");
    let Some(img) = qemu_img_for(&env, "an_arm64_vms_qcow2_disk_goes_back") else {
        return;
    };
    let mut vm = arm64_vm(&env);
    let raw = vm.disk();
    vm.config.disk = "disk.qcow2".into();
    vm.config.disk_format = ImageFormat::Qcow2;
    let args = ["convert", "-f", "raw", "-O", "qcow2"].map(std::ffi::OsStr::new);
    let disk = vm.disk();
    run(
        &img,
        &[&args[..], &[raw.as_os_str(), disk.as_os_str()]].concat(),
    );
    vm.save().unwrap();
    let before = read_qcow2(&img, &disk);
    std::fs::write(vm.aux_trimmed(), b"nvram one").unwrap();
    let cancel = AtomicBool::new(false);
    let kept = take(&vm, Some("one"), &mut |_| {}, &cancel).unwrap();
    assert_eq!(kept.disks[0].how, How::Internal);
    write_qcow2(&img, &disk, b'b');
    std::fs::write(vm.aux_trimmed(), b"nvram two").unwrap();
    assert_ne!(read_qcow2(&img, &disk), before);
    restore(&vm, "one", &mut |_| {}, &cancel).unwrap();
    assert_eq!(read_qcow2(&img, &disk), before);
    assert_eq!(std::fs::read(vm.aux_trimmed()).unwrap(), b"nvram one");
    assert_eq!(leftovers(&vm), Vec::<String>::new());
}

/// An arm64 VM whose first boot is left, with the restore's copies beside its disk, is refused a
/// snapshot, which it could not start from once that boot is finished; nothing of one is made.
#[test]
fn a_snapshot_waits_for_an_arm64_vms_first_boot() {
    use reims_restore::pipeline::{EACS_AUX, EACS_ISC};
    let env = Env::new("snap-first-boot");
    let vm = arm64_vm(&env);
    for f in [EACS_ISC, EACS_AUX] {
        std::fs::write(vm.dir.join(f), b"before").unwrap();
    }
    let cancel = AtomicBool::new(false);
    let e = take(&vm, Some("fresh"), &mut |_| {}, &cancel).unwrap_err();
    let e = e.to_string();
    assert!(e.starts_with("t has not finished its first boot"), "{e}");
    assert!(e.contains("start t once"), "{e}");
    assert!(take_copy(&vm).is_err());
    assert!(!vm.dir.join(DIR).exists());
    std::fs::remove_file(vm.dir.join(EACS_ISC)).unwrap();
    std::fs::remove_file(vm.dir.join(EACS_AUX)).unwrap();
    take(&vm, Some("fresh"), &mut |_| {}, &cancel).unwrap();
}

/// A disk used in place, outside the VM's directory, and a disk of the host's are left out, and
/// the snapshot and what its take prints say so; neither is touched.
#[test]
fn a_disk_not_the_vms_own_is_left_out() {
    let env = Env::new("snap-out");
    let mut vm = x86_vm(&env, None);
    let elsewhere = env.root.join("elsewhere.img");
    raw_image(&elsewhere, b'a');
    vm.config.disk = elsewhere.clone();
    vm.config.host_disks = vec![HostDiskChoice {
        path: "/dev/disk/by-id/ata-disk".into(),
        name: String::new(),
    }];
    vm.save().unwrap();
    let out = left_out(&vm);
    assert_eq!(
        out,
        [
            LeftOut {
                path: elsewhere.clone(),
                why: "used in place, outside the VM's directory".into()
            },
            LeftOut {
                path: "/dev/disk/by-id/ata-disk".into(),
                why: "a disk of this host's, given whole".into()
            }
        ]
    );
    let cancel = AtomicBool::new(false);
    let s = take(&vm, Some("s"), &mut |_| {}, &cancel).unwrap();
    assert!(s.disks.is_empty());
    assert_eq!(s.left_out, out);
    let said = took(&vm, &s);
    let said: Vec<_> = said.lines().collect();
    assert!(
        said[0].starts_with("t: took the snapshot \"s\", which takes "),
        "{said:?}"
    );
    // Each path in the host's own form, which on Windows has no `/`.
    let place = paths::tilde(&elsewhere);
    let disk = paths::tilde(Path::new("/dev/disk/by-id/ata-disk"));
    assert_eq!(
        said[1..],
        [
            format!("not in snapshots: {place} (used in place, outside the VM's directory)"),
            format!("not in snapshots: {disk} (a disk of this host's, given whole)")
        ]
    );
    raw_image(&elsewhere, b'b');
    restore(&vm, "s", &mut |_| {}, &cancel).unwrap();
    assert_eq!(std::fs::read(&elsewhere).unwrap(), filled(b'b'));
}

/// A running VM's snapshots are neither taken, restored nor deleted; a rename, which changes only
/// the record, is. Names are checked, and each is the VM's once. A stopped take leaves nothing.
#[test]
fn a_running_vm_is_refused_and_names_are_checked() {
    let env = Env::new("snap-running");
    let vm = x86_vm(&env, None);
    let cancel = AtomicBool::new(false);
    take(&vm, Some("one"), &mut |_| {}, &cancel).unwrap();
    take(&vm, Some("two"), &mut |_| {}, &cancel).unwrap();
    assert!(rename(&vm, "one", "two").is_err());
    assert!(rename(&vm, "one", "").is_err());
    assert!(rename(&vm, "one", "a\nb").is_err());
    assert!(take(&vm, Some(&"x".repeat(65)), &mut |_| {}, &cancel).is_err());
    let mut qemu = runtime::test_qemu(&vm.pidfile());
    let refused = [
        take(&vm, Some("three"), &mut |_| {}, &cancel).map(|_| String::new()),
        restore(&vm, "one", &mut |_| {}, &cancel),
        delete(&vm, "one", &mut |_| {}),
    ];
    let renamed = rename(&vm, "one", "first");
    let _ = qemu.kill();
    let _ = qemu.wait();
    for r in refused {
        let e = format!("{:#}", r.unwrap_err());
        assert!(e.starts_with("t is running (pid "), "{e}");
        assert!(e.contains("shut it down first (reims-ctl stop t)"), "{e}");
    }
    assert_eq!(
        renamed.unwrap(),
        "t: renamed the snapshot \"one\" to \"first\""
    );
    assert_eq!(names(&vm), ["first", "two"]);
    // Stopped before it starts: no snapshot, and nothing half made.
    let stop = AtomicBool::new(true);
    let e = take(&vm, Some("three"), &mut |_| {}, &stop).unwrap_err();
    assert_eq!(
        format!("{e:#}"),
        "the snapshot was stopped, and t is as it was, with no new snapshot"
    );
    assert_eq!(names(&vm), ["first", "two"]);
    assert_eq!(leftovers(&vm), Vec::<String>::new());
}

/// A take, restore or delete is refused where the list of VMs can't be read, naming its error,
/// since it may name a running VM that uses the VM's files in place; the snapshots stay as they
/// were. A list that isn't there names none.
#[test]
fn a_take_restore_or_delete_is_refused_where_the_list_of_vms_can_t_be_read() {
    let env = Env::new("snap-unread-list");
    let vm = x86_vm(&env, None);
    let cancel = AtomicBool::new(false);
    take(&vm, Some("one"), &mut |_| {}, &cancel).unwrap();
    let list = paths::registry_file();
    std::fs::write(&list, b"[[vm]\n").unwrap();
    let refused = [
        take(&vm, Some("two"), &mut |_| {}, &cancel).map(|_| String::new()),
        restore(&vm, "one", &mut |_| {}, &cancel),
        delete(&vm, "one", &mut |_| {}),
    ];
    let said = format!(
        "can't tell whether another VM runs on t's files: the list of VMs can't be read (parse {}",
        list.display()
    );
    for r in refused {
        let e = format!("{:#}", r.unwrap_err());
        assert!(e.starts_with(&said), "{e}");
    }
    assert_eq!(names(&vm), ["one"]);
    assert_eq!(leftovers(&vm), Vec::<String>::new());
    std::fs::remove_file(&list).unwrap();
    delete(&vm, "one", &mut |_| {}).unwrap();
    assert_eq!(names(&vm), Vec::<String>::new());
}

/// A take, restore or delete is refused while another VM is suspended on the VM's disk, which it
/// would no longer come back with; the disk and the snapshots stay as they were.
#[test]
fn a_take_restore_or_delete_waits_for_a_vm_suspended_on_the_disk() {
    let env = Env::new("snap-suspended-other");
    let vm = x86_vm(&env, None);
    let cancel = AtomicBool::new(false);
    take(&vm, Some("one"), &mut |_| {}, &cancel).unwrap();
    let mut other = vm.clone();
    other.dir = env.root.join("vms/o");
    other.config.name = "o".into();
    other.config.disk = vm.disk();
    std::fs::create_dir_all(&other.dir).unwrap();
    other.save().unwrap();
    let mut reg = crate::vm::Registry::load().unwrap();
    reg.add("o", &other.dir).unwrap();
    reg.save().unwrap();
    std::fs::create_dir(other.dir.join("suspended")).unwrap();
    let disk = std::fs::read(vm.disk()).unwrap();
    let refused = [
        take(&vm, Some("two"), &mut |_| {}, &cancel).map(|_| String::new()),
        restore(&vm, "one", &mut |_| {}, &cancel),
        delete(&vm, "one", &mut |_| {}),
    ];
    for r in refused {
        let e = format!("{:#}", r.unwrap_err());
        assert!(e.starts_with("o is suspended on t's files"), "{e}");
    }
    assert!(std::fs::read(vm.disk()).unwrap() == disk);
    assert_eq!(names(&vm), ["one"]);
    // Where neither its settings nor a record read, its files can't be told.
    let settings = other.dir.join(crate::vm::CONFIG_FILE);
    let good = std::fs::read(&settings).unwrap();
    std::fs::write(&settings, b"name = \n").unwrap();
    let e = format!("{:#}", delete(&vm, "one", &mut |_| {}).unwrap_err());
    assert!(
        e.starts_with(
            "can't tell whether another VM is suspended on t's files: o is suspended, and neither \
             its settings nor its record say on which files: "
        ),
        "{e}"
    );
    std::fs::write(&settings, good).unwrap();
    // Its state given up, they go on.
    assert!(crate::suspend::discard(&other).unwrap());
    delete(&vm, "one", &mut |_| {}).unwrap();
}

/// A snapshot keeps the level of reims-ctl's migrations ([`crate::migrate::level`]), and the
/// restore of one from before a migration has them run on the VM at its next start
/// ([`crate::migrate::defer`]). While the migrations' record, which keeps both, can't be read, a
/// restore and a take are refused, naming it, with the VM, its snapshots and the record as they
/// were: neither the level nor what a restore defers would be known.
#[test]
fn a_take_or_restore_waits_while_the_migrations_record_cant_be_read() {
    let env = Env::new("snap-migrations");
    let Some(img) = qemu_img_for(&env, "a_take_or_restore_waits") else {
        return;
    };
    let vm = x86_vm(&env, Some(&img));
    let record = paths::config_dir().join("migrations.toml");
    std::fs::create_dir_all(record.parent().unwrap()).unwrap();
    std::fs::write(&record, "done = 1\n").unwrap();
    let cancel = AtomicBool::new(false);
    let old = take(&vm, Some("old"), &mut |_| {}, &cancel).unwrap();
    assert_eq!(old.migrations, 1);
    write_qcow2(&img, &vm.disk(), b'b');
    // A migration ran since, and the record now holds what this build can't read.
    let unreadable = b"done = 2\n# \xff\n";
    std::fs::write(&record, unreadable).unwrap();
    let named = |e: anyhow::Error| {
        let m = format!("{e:#}");
        assert!(m.contains(&record.display().to_string()), "{m}");
        m
    };
    let m = named(restore(&vm, "old", &mut |_| {}, &cancel).unwrap_err());
    assert!(m.starts_with("t: snapshots wait until "), "{m}");
    assert!(!journal_file(&vm).exists());
    assert_eq!(read_qcow2(&img, &vm.disk()), filled(b'b'));
    named(take(&vm, Some("new"), &mut |_| {}, &cancel).unwrap_err());
    assert_eq!(names(&vm), ["old"]);
    assert_eq!(leftovers(&vm), Vec::<String>::new());
    assert_eq!(std::fs::read(&record).unwrap(), unreadable);
    // Readable again: the restore goes through, and the migrations run at the VM's next start.
    std::fs::write(&record, "done = 2\n").unwrap();
    restore(&vm, "old", &mut |_| {}, &cancel).unwrap();
    assert_eq!(read_qcow2(&img, &vm.disk()), filled(b'a'));
    let state: toml::Table = toml::from_str(&std::fs::read_to_string(&record).unwrap()).unwrap();
    assert_eq!(
        state["deferred"].as_array().unwrap(),
        &[toml::Value::String(vm.dir.display().to_string())]
    );
    assert_eq!(state["done"].as_integer(), Some(2));
}

/// The copies a take makes of the VM's settings, OVMF variables and OpenCore image, where the file
/// system makes no reflinks, and the snapshot's record are each written to the disk before the
/// snapshot is listed: after a power cut a snapshot that is there has them whole. The folder of the
/// snapshots goes to the disk last, with the new one under its own name in it, so that one taken is
/// there.
#[test]
fn a_snapshots_files_and_then_its_name_are_on_the_disk_once_taken() {
    use reims_restore::sys::syncs::{Holds, Synced};
    let env = Env::new("snap-synced");
    let vm = x86_vm(&env, None);
    let cancel = AtomicBool::new(false);
    let (taken, mut synced) =
        copy::without_reflinks(|| take(&vm, Some("s"), &mut |_| {}, &cancel).unwrap());
    let root = std::fs::canonicalize(vm.dir.join(DIR)).unwrap();
    // A directory is synced on Unix alone.
    if cfg!(unix) {
        let last = synced.pop().unwrap();
        assert_eq!(last.path, root);
        assert_eq!(last.holds, Holds::Names(vec![taken.id.clone()]));
    }
    let part = root.join(format!(".{}.part", taken.id));
    let held = |rel: &str| Holds::Bytes(std::fs::read(root.join(&taken.id).join(rel)).unwrap());
    for rel in [CONFIG_FILE, "files/OVMF_VARS.fd", "files/opencore.qcow2"] {
        let want = Synced {
            path: part.join(rel),
            holds: held(rel),
        };
        assert!(synced.contains(&want), "{rel}");
    }
    // The record under the name its save gives it till it is whole.
    let is_file = |s: &&Synced| matches!(s.holds, Holds::Bytes(_));
    let record = synced.iter().rfind(is_file).unwrap();
    assert_eq!(record.path.parent(), Some(&*part));
    assert_ne!(record.path.file_name(), Some(RECORD.as_ref()));
    assert_eq!(record.holds, held(RECORD));
}

/// A snapshot whose OpenCore image or OVMF variables a power cut left empty is not restored: the
/// VM keeps its files, its disk and its settings, nothing is left beside them, and it can start.
/// Another snapshot still restores.
#[test]
fn a_snapshot_with_an_empty_file_is_refused_and_the_vm_stays_as_it_was() {
    let env = Env::new("snap-empty");
    let vm = x86_vm(&env, None);
    let cancel = AtomicBool::new(false);
    take(&vm, Some("whole"), &mut |_| {}, &cancel).unwrap();
    let s = take(&vm, Some("s"), &mut |_| {}, &cancel).unwrap();
    raw_image(&vm.disk(), b'b');
    std::fs::write(vm.dir.join("OVMF_VARS.fd"), b"vars two").unwrap();
    std::fs::write(vm.dir.join("opencore.qcow2"), b"opencore two").unwrap();
    let settings = std::fs::read(vm.dir.join(CONFIG_FILE)).unwrap();
    for file in ["opencore.qcow2", "OVMF_VARS.fd"] {
        let kept = dir_of(&vm, &s.id).join("files").join(file);
        let whole = std::fs::read(&kept).unwrap();
        std::fs::write(&kept, b"").unwrap();
        let e = restore(&vm, "s", &mut |_| {}, &cancel).unwrap_err();
        let e = format!("{e:#}");
        let why = format!("t is as it was: the snapshot's copy of {file} is empty");
        assert!(e.starts_with(&why), "{e}");
        assert_eq!(std::fs::read(vm.disk()).unwrap(), filled(b'b'));
        for (live, now) in [
            ("OVMF_VARS.fd", "vars two"),
            ("opencore.qcow2", "opencore two"),
        ] {
            assert_eq!(std::fs::read_to_string(vm.dir.join(live)).unwrap(), now);
        }
        assert_eq!(std::fs::read(vm.dir.join(CONFIG_FILE)).unwrap(), settings);
        assert_eq!(leftovers(&vm), Vec::<String>::new());
        refuse_cut_off(&vm).unwrap();
        std::fs::write(&kept, whole).unwrap();
    }
    restore(&vm, "whole", &mut |_| {}, &cancel).unwrap();
    assert_eq!(std::fs::read(vm.disk()).unwrap(), filled(b'a'));
}

/// A snapshot let go of under a running QEMU is off the list before the first disk lets go of it.
/// Where a disk fails, or a disk has let go of it already, the rest goes later: not while the VM is
/// suspended, whose disks stay as they are, but before its next start.
#[test]
fn a_snapshot_let_go_half_way_is_off_the_list_and_ends_later() {
    use crate::testenv::fake_qmp;
    let env = Env::new("snap-let-go");
    let vm = x86_vm(&env, None);
    take(&vm, Some("s"), &mut |_| {}, &AtomicBool::new(false)).unwrap();
    let mut s = find(&vm, "s").unwrap();
    let names = ["a.qcow2", "b.qcow2", "c.qcow2"];
    s.disks = (names.iter())
        .map(|n| Disk {
            path: n.into(),
            how: How::Internal,
        })
        .collect();
    let drives = names.map(|n| {
        let file = vm.dir.join(n);
        std::fs::write(&file, "").unwrap();
        // The first has let go of it before.
        let tag = if n == "a.qcow2" {
            "other".into()
        } else {
            tag(&s.id)
        };
        serde_json::json!({ "device": n, "inserted": { "image": {
            "filename": file, "snapshots": [{ "name": tag }]
        } } })
    });
    let socket = vm.qmp_socket_made();
    std::fs::create_dir_all(socket.parent().unwrap()).unwrap();
    let _ = std::fs::remove_file(&socket);
    let dir = dir_of(&vm, &s.id);
    let asked = fake_qmp(&socket, move |a| match a["execute"].as_str().unwrap() {
        "query-block" => serde_json::json!({ "return": drives }),
        "blockdev-snapshot-delete-internal-sync" => {
            assert!(!dir.exists(), "it is on the list still");
            match a["arguments"]["device"] == "b.qcow2" {
                true => serde_json::json!({ "return": {} }),
                false => serde_json::json!({ "error": { "desc": "No space" } }),
            }
        }
        _ => serde_json::json!({ "return": {} }),
    });
    let e = let_go(&vm, &s).unwrap_err().to_string();
    assert!(e.contains("No space"), "{e}");
    let deletes = asked
        .lock()
        .unwrap()
        .iter()
        .filter(|c| c.starts_with("blockdev"))
        .count();
    assert_eq!(deletes, 2);
    assert!(list(&vm).unwrap().is_empty());
    assert_eq!(leftovers(&vm).len(), 1);
    crate::suspend::tests::leave_suspended(&vm);
    finish_deletes(&vm, &mut |_| {});
    assert_eq!(leftovers(&vm).len(), 1);
    crate::suspend::discard(&vm).unwrap();
    finish_deletes(&vm, &mut |_| {});
    assert!(leftovers(&vm).is_empty());
}
