use super::*;
use crate::testenv::{Env, qemu_img_for, run_qemu_img};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

const MIB: usize = 1 << 20;

/// The MiBs of its 8 the guest of [`trimmed_disk`] TRIMmed, between those it kept: too few for the
/// compaction, which takes a file at least twice what its disk needs.
const TRIMMED: [usize; 3] = [1, 3, 6];

/// A qcow2 disk of 8 MiB in `dir`, written whole and then marked as zeros at [`TRIMMED`], each
/// cluster keeping its place in the file, as a guest's TRIM leaves it on the drive reims-ctl writes
/// (QEMU's `discard-no-unref`). The marks are set here, in the image's L2 table: a `qemu-img
/// convert` that wrote zeros there left a cluster as data on some hosts.
fn trimmed_disk(img: &Path, dir: &Path) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let (disk, src) = (dir.join("disk.qcow2"), dir.join("src"));
    let bytes: Vec<u8> = (0..8 * MIB).map(|i| (i % 251) as u8 + 1).collect();
    std::fs::write(&src, &bytes).unwrap();
    let args = ["convert", "-f", "raw", "-O", "qcow2"].map(OsStr::new);
    let args: Vec<&OsStr> = (args.into_iter())
        .chain([src.as_ref(), disk.as_ref()])
        .collect();
    run_qemu_img(img, &args);
    std::fs::remove_file(src).unwrap();
    let mut file = std::fs::read(&disk).unwrap();
    let word = |file: &[u8], at: usize| {
        let b = file[at..at + 8].try_into().unwrap();
        u64::from_be_bytes(b)
    };
    // QEMU's docs/interop/qcow2: 64 KiB clusters, the L1 table's offset at 40; bits 9 to 55 of an
    // L1 entry are its L2 table's offset, and bit 0 of an L2 entry marks a cluster as zeros.
    const CLUSTER: usize = 64 << 10;
    assert_eq!(file[20..24], 16u32.to_be_bytes(), "the cluster bits");
    let l1 = word(&file, 40) as usize;
    let l2 = (word(&file, l1) & 0x00ff_ffff_ffff_fe00) as usize;
    for m in TRIMMED {
        for cluster in m * MIB / CLUSTER..(m + 1) * MIB / CLUSTER {
            let at = l2 + 8 * cluster;
            let entry = word(&file, at);
            assert!(entry & 0x00ff_ffff_ffff_fe00 != 0, "cluster {cluster}");
            file[at..at + 8].copy_from_slice(&(entry | 1).to_be_bytes());
        }
    }
    std::fs::write(&disk, file).unwrap();
    disk
}

/// The ranges `qemu-img map` gives of the image `disk`.
fn mapped(img: &Path, disk: &Path) -> Vec<Mapped> {
    let args = ["map", "--output=json", "-U", "-f", "qcow2"];
    serde_json::from_slice(&super::super::output(img, &args, disk).unwrap()).unwrap()
}

/// What qemu-img's map tells of a range decides whether it is freed: only one the image itself keeps
/// a place for and reads as zeros without reading it. Ranges side by side in the file are one.
#[test]
fn only_what_the_image_reads_as_zeros_unread_is_freed() {
    let m = |length, zero, data, depth, offset| Mapped {
        length,
        depth,
        zero,
        data,
        offset,
    };
    let map = [
        m(64, true, false, 0, Some(1024)),
        m(64, false, true, 0, Some(512)),
        // Zeros read from the file, a cluster with no place, one of a file beneath.
        m(64, true, true, 0, Some(640)),
        m(64, true, false, 0, None),
        m(64, true, false, 1, Some(768)),
        m(128, true, false, 0, Some(256)),
        m(32, true, false, 0, Some(384)),
    ];
    assert_eq!(unread(&map), [(256, 416), (1024, 1088)]);
    let map = [
        m(64, true, false, 0, Some(0)),
        m(128, true, false, 0, Some(256)),
    ];
    assert_eq!(unread(&map), [(256, 384), (0, 64)], "the largest first");
    let info = Info::default();
    assert!(alone(&info));
    for with in [
        Info {
            snapshots: 1,
            ..info.clone()
        },
        Info {
            backing: true,
            ..info.clone()
        },
        Info {
            encrypted: true,
            ..info.clone()
        },
        Info {
            data_file: true,
            ..info.clone()
        },
        Info {
            corrupt: true,
            ..info.clone()
        },
    ] {
        assert!(!alone(&with), "{with:?}");
    }
}

/// The ranges found in an image a guest TRIMmed are all it TRIMmed, and whatever they hold in the
/// file, the disk reads the same: here they are filled with other bytes than zeros.
#[test]
fn the_ranges_freed_are_never_read() {
    let env = Env::new("holes-map");
    let Some(img) = qemu_img_for(&env, "the_ranges_freed_are_never_read") else {
        return;
    };
    let disk = trimmed_disk(&img, &env.root.join("t"));
    let ranges = unread(&mapped(&img, &disk));
    let bytes: u64 = ranges.iter().map(|(a, b)| b - a).sum();
    assert_eq!(bytes, 3 * MIB as u64, "{ranges:?}");
    let read = guest_bytes(&img, &disk);
    for (m, bytes) in read.chunks(MIB).enumerate() {
        let zero = TRIMMED.contains(&m);
        assert!(bytes.iter().all(|&b| (b == 0) == zero), "MiB {m}");
    }
    let mut file = std::fs::read(&disk).unwrap();
    for &(a, b) in &ranges {
        file[a as usize..b as usize].fill(0xEE);
    }
    std::fs::write(&disk, file).unwrap();
    assert!(guest_bytes(&img, &disk) == read);
}

/// The guest's bytes of the disk `disk`.
fn guest_bytes(img: &Path, disk: &Path) -> Vec<u8> {
    let out = disk.with_extension("read");
    let args = ["convert", "-f", "qcow2", "-O", "raw"].map(OsStr::new);
    let args: Vec<&OsStr> = args
        .into_iter()
        .chain([disk.as_ref(), out.as_ref()])
        .collect();
    run_qemu_img(img, &args);
    let b = std::fs::read(&out).unwrap();
    std::fs::remove_file(out).unwrap();
    b
}

/// A plain copy of a TRIMmed disk, as Explorer or a backup makes one, holds its whole length; a start
/// gives back what the guest TRIMmed, once, and the disk reads the same byte for byte. One with a
/// snapshot, one outside the VM's directory, and one another program has open to write stay as they
/// are.
#[cfg(windows)]
#[test]
fn a_plain_copy_of_a_trimmed_disk_gives_its_space_back() {
    // The file system gives a file its space as its bytes reach the drive (ReFS), so not before.
    let on_disk = |p: &Path| {
        let file = std::fs::OpenOptions::new().write(true).open(p).unwrap();
        file.sync_all().unwrap();
        crate::os::bytes_on_disk(p).unwrap()
    };
    let env = Env::new("holes-plain");
    let Some(img) = qemu_img_for(&env, "a_plain_copy_of_a_trimmed_disk") else {
        return;
    };
    let dir = env.root.join("vms").join("t");
    let made = trimmed_disk(&img, &env.root.join("made"));
    std::fs::create_dir_all(&dir).unwrap();
    let mut vm = crate::vm::Vm {
        dir,
        config: crate::vm::tests::x86_64_config(),
    };
    let disk = vm.disk();
    // A file of its own each time: one written over could stay sparse.
    let plain = |to: &Path| {
        let _ = std::fs::remove_file(to);
        std::fs::write(to, std::fs::read(&made).unwrap()).unwrap();
    };
    let start = |vm: &crate::vm::Vm| {
        let mut said = Vec::new();
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let compacted = super::super::compact(vm, &mut |s| said.push(s.to_string()), &cancel);
        assert!(!compacted.unwrap(), "{said:?}");
        said
    };

    plain(&disk);
    let writer = std::fs::OpenOptions::new().write(true).open(&disk);
    let said = start(&vm);
    drop(writer.unwrap());
    assert!(
        said.len() == 1 && said[0].contains("couldn't be given back"),
        "another program writes it: {said:?}"
    );
    let (before, read) = (on_disk(&disk), guest_bytes(&img, &disk));
    let length = std::fs::metadata(&disk).unwrap().len();
    assert!(before >= length, "{before} of {length}");
    let said = start(&vm);
    let after = on_disk(&disk);
    // What the guest TRIMmed and no more, to the units the file system frees.
    let gave = before - after;
    assert!(
        (3 * MIB as u64..=3 * MIB as u64 + (1 << 18)).contains(&gave),
        "{before} to {after}: {said:?}"
    );
    assert!(said.len() == 2 && said[1].contains("gave back"), "{said:?}");
    assert_eq!(std::fs::metadata(&disk).unwrap().len(), length);
    assert!(guest_bytes(&img, &disk) == read);
    assert!(start(&vm).is_empty(), "a sparse file is looked at once");

    plain(&disk);
    let snapshot = ["snapshot", "-c", "s"].map(OsStr::new);
    let snapshot: Vec<&OsStr> = snapshot.into_iter().chain([disk.as_ref()]).collect();
    run_qemu_img(&img, &snapshot);
    let before = on_disk(&disk);
    let said = start(&vm);
    assert!(
        said.len() == 1 && said[0].contains("the disk has snapshots"),
        "{said:?}"
    );
    assert_eq!(on_disk(&disk), before);

    let outside = env.root.join("outside.qcow2");
    plain(&outside);
    vm.config.disk = outside.clone();
    assert!(start(&vm).is_empty());
    assert!(on_disk(&outside) >= length);
}
