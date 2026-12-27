use super::*;
use crate::testenv::{Env, fake_qmp};
use serde_json::json;
use std::io::{Seek, SeekFrom, Write};
use std::sync::{Arc, Mutex};

const DATA: u64 = 2112 * 512;
const TABLE: u64 = 64 * 512;

/// A disk as a guest writes it.
struct Wrote {
    f: File,
    next: u32,
}

/// The entries of `name`, a folder's or a file's, in units a guest is free to choose.
fn entry(name: &[u16], folder: bool, first: u32, bytes: u32) -> Vec<u8> {
    let mut short = [b' '; 32];
    short[..8].copy_from_slice(b"SHORT~1 ");
    let sum = (short[..11].iter()).fold(0u8, |s, b| s.rotate_right(1).wrapping_add(*b));
    let mut units = name.to_vec();
    if units.len() % 13 != 0 {
        units.push(0);
    }
    units.resize(units.len().next_multiple_of(13), 0xffff);
    let parts: Vec<_> = units.chunks(13).enumerate().collect();
    let mut out = Vec::new();
    for (i, part) in parts.iter().rev() {
        let mut e = [0; 32];
        e[0] = (*i as u8 + 1) | if i + 1 == parts.len() { 0x40 } else { 0 };
        (e[11], e[13]) = (0x0f, sum);
        let at = [1..11, 14..26, 28..32].into_iter().flatten().step_by(2);
        for (at, u) in at.zip(*part) {
            e[at..at + 2].copy_from_slice(&u.to_le_bytes());
        }
        out.extend(e);
    }
    short[11..].fill(0);
    short[11] = if folder { 0x10 } else { 0x20 };
    short[20..22].copy_from_slice(&((first >> 16) as u16).to_le_bytes());
    short[26..28].copy_from_slice(&(first as u16).to_le_bytes());
    short[28..].copy_from_slice(&bytes.to_le_bytes());
    out.extend(short);
    out
}

fn units(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

impl Wrote {
    fn new(path: &Path) -> Wrote {
        let mut f = File::create_new(path).unwrap();
        fat::format(&mut f, NAME, 7).unwrap();
        Wrote { f, next: 3 }
    }

    fn table(&mut self, at: u32, to: u32) {
        self.put(TABLE + u64::from(at) * 4, &to.to_le_bytes());
    }

    fn put(&mut self, at: u64, what: &[u8]) {
        self.f.seek(SeekFrom::Start(at)).unwrap();
        self.f.write_all(what).unwrap();
    }

    /// Writes `what` to clusters of its own, and gives the first.
    fn data(&mut self, what: &[u8]) -> u32 {
        let first = self.next;
        for part in what.chunks(fat::CLUSTER) {
            let at = self.next;
            self.put(DATA + u64::from(at - 2) * fat::CLUSTER as u64, part);
            self.table(at, at + 1);
            self.next += 1;
        }
        self.table(self.next - 1, 0x0fff_ffff);
        first
    }

    fn file(&mut self, name: &str, what: &[u8]) -> Vec<u8> {
        let first = if what.is_empty() { 0 } else { self.data(what) };
        entry(&units(name), false, first, what.len() as u32)
    }

    fn folder(&mut self, name: &str, entries: &[Vec<u8>]) -> Vec<u8> {
        let mut own = vec![0; 64];
        own[..11].copy_from_slice(b".          ");
        own[32..43].copy_from_slice(b"..         ");
        (own[11], own[43]) = (0x10, 0x10);
        own.extend(entries.concat());
        let first = self.data(&own);
        entry(&units(name), true, first, 0)
    }

    /// Writes the root folder's `entries`, after the disk's name.
    fn root(mut self, entries: &[Vec<u8>]) {
        self.put(DATA + 32, &entries.concat());
    }
}

/// What the disk at `path` is refused for, or its files and what is left out.
fn list(path: &Path, windows: bool) -> Result<(Vec<String>, Vec<String>, usize)> {
    let mut disk = Disk::open(File::open(path)?)?.context("not put away")?;
    let found = disk.list(windows, &|| false)?;
    let items = found.items.iter().map(|i| i.path.display().to_string());
    Ok((items.collect(), found.left, found.links))
}

/// Files and folders come out whole under their own names, each with those macOS writes another
/// way: characters FAT has not, and a short name in small letters. What macOS puts on a disk for
/// itself and the links are left out, and an empty disk holds nothing.
#[test]
fn what_macos_copied_is_saved_whole() {
    let env = Env::new("outbox-saved");
    let (image, to) = (env.root.join("disk.img"), env.root.join("to"));
    std::fs::create_dir(&to).unwrap();
    let mut w = Wrote::new(&image);
    assert_eq!(list(&image, false).unwrap(), (vec![], vec![], 0));
    let long: Vec<u8> = (0..fat::CLUSTER * 2 + 5).map(|i| (i / 7) as u8).collect();
    let thirteen = "thirteen.unit";
    let mut link = b"XSym\n0004\n".to_vec();
    link.resize(1067, b' ');
    let mut small = entry(&[], false, w.data(b"small"), 5);
    small[..11].copy_from_slice(b"NOTES   TXT");
    small[12] = 0x18;
    let inner = [w.file(".DS_Store", b"x"), w.file("Größe 😀.txt", &long)];
    let inner = [
        w.folder("inner", &inner),
        w.file("a", &long[..fat::CLUSTER]),
    ];
    let mut deleted = w.file("deleted", b"x");
    for e in deleted.chunks_mut(32) {
        e[0] = 0xe5;
    }
    let all = [
        w.file("._notes.txt", b"x"),
        deleted,
        w.folder(".Trashes", &[]),
        small,
        w.folder("A folder", &inner),
        w.file("Alias", &link),
        w.file("what\u{f025} 1\u{f022}2", b"signs"),
        w.file("Icon\u{f00d}", b"x"),
        w.file(thirteen, b""),
    ];
    w.root(&all);
    let mut disk = Disk::open(File::open(&image).unwrap()).unwrap().unwrap();
    let found = disk.list(false, &|| false).unwrap();
    assert_eq!((found.left.len(), found.links), (0, 1));
    if !cfg!(windows) {
        let tops = save(&mut disk, &found, &to, &|| false).unwrap();
        assert_eq!(tops, ["notes.txt", "A folder", "what? 1:2", thirteen]);
        let read = |p: &str| std::fs::read(to.join(p)).unwrap();
        assert_eq!(read("notes.txt"), b"small");
        assert_eq!(read("A folder/inner/Größe 😀.txt"), long);
        assert_eq!(read("A folder/a"), long[..fat::CLUSTER]);
        assert_eq!(read("what? 1:2"), b"signs");
        assert_eq!(read(thirteen), b"");
        assert_eq!(std::fs::read_dir(&to).unwrap().count(), 4);
        assert_eq!(std::fs::read_dir(to.join("A folder")).unwrap().count(), 2);
    }
}

/// A disk no macOS leaves behind is refused whole: one that lies about a file's length, uses a
/// cluster twice or goes round in a loop, names what is outside the folder, or has another
/// geometry than the one it was made with. One still in use is none to read yet.
#[test]
fn a_disk_made_to_deceive_is_refused() {
    let env = Env::new("outbox-refused");
    let mut n = 0;
    let mut said = |write: &dyn Fn(&mut Wrote) -> Vec<Vec<u8>>| {
        n += 1;
        let image = env.root.join(format!("{n}.img"));
        let mut w = Wrote::new(&image);
        let entries = write(&mut w);
        w.root(&entries);
        list(&image, false).unwrap_err().to_string()
    };
    let one = |first, bytes| entry(&units("one"), false, first, bytes);
    let damaged = "the disk's folders are damaged";
    // Shorter than its length, and longer.
    let wrong = format!("{damaged}: one is not as long as it says");
    assert_eq!(said(&|w| vec![one(w.data(b"x"), 32769)]), wrong);
    assert_eq!(said(&|w| vec![one(w.data(&[1; 32769]), 1)]), wrong);
    // One cluster in two files, a file's in a loop, and a folder in itself.
    let shared = |w: &mut Wrote| {
        let at = w.data(b"x");
        vec![one(at, 1), entry(&units("two"), false, at, 1)]
    };
    assert_eq!(said(&shared), damaged);
    let looped = |w: &mut Wrote| {
        let at = w.data(b"x");
        w.table(at, at);
        vec![one(at, u32::MAX)]
    };
    assert_eq!(said(&looped), damaged);
    let folder = |first| entry(&units("folder"), true, first, 0);
    assert_eq!(said(&|_| vec![folder(2)]), damaged);
    // No cluster of the disk, and none at all.
    for first in [0, 1, 131_041, 0x0fff_ffff] {
        assert_eq!(said(&|_| vec![folder(first)]), damaged);
        assert_eq!(said(&|_| vec![one(first, 1)]), damaged);
    }
    for name in ["..", ".", "../up", "/etc", ".\u{f029}"] {
        let e = said(&|w| vec![w.file(name, b"x")]);
        assert!(e.starts_with("the disk has a file named"), "{e}");
    }
    assert_eq!(said(&|w| vec![w.file("a\nb", b"x")]), damaged);
    // A long name's part of another number or name, its last part gone, and another's short name.
    for (at, to) in [(32, 2), (13, 1), (0, 2), (64, b'T')] {
        let e = said(&|w| {
            let mut e = w.file("a name of two parts", b"x");
            e[at] = to;
            vec![e]
        });
        assert_eq!(e, damaged);
    }
    let deep = |w: &mut Wrote| {
        let x = w.file("x", b"x");
        vec![(0..34).fold(x, |e, _| w.folder("d", &[e]))]
    };
    let e = said(&deep);
    assert!(e.contains("more than 32 folders deep"), "{e}");
    let image = env.root.join("last.img");
    let mut w = Wrote::new(&image);
    w.table(1, 0x07ff_ffff);
    assert_eq!(list(&image, false).unwrap_err().to_string(), "not put away");
    w.put(13, &[1]);
    let e = list(&image, false).unwrap_err().to_string();
    assert_eq!(e, "the disk was erased or partitioned in macOS");
}

/// A name this computer can't have leaves out that file or folder alone, and is told; so does the
/// second of two names that differ in their letters' size.
#[test]
fn a_name_that_cannot_be_here_is_left_out_alone() {
    let env = Env::new("outbox-names");
    let image = env.root.join("disk.img");
    let mut w = Wrote::new(&image);
    let inner = [w.file("fine", b"x"), w.file("aux.txt", b"x")];
    let lone = w.data(b"x");
    let mut foreign = entry(&[], false, w.data(b"x"), 1);
    foreign[0] = 0x90;
    let all = [
        w.file("Notes", b"x"),
        w.file("NOTES", b"x"),
        w.file("com1", b"x"),
        w.file("COM\u{b9}.log", b"x"),
        w.file("common", b"x"),
        w.folder("dot.", &[]),
        w.folder("folder", &inner),
        entry(&[0xd800], false, lone, 1),
        foreign,
    ];
    w.root(&all);
    let (saved, left, _) = list(&image, true).unwrap();
    let sep = std::path::MAIN_SEPARATOR;
    let of = |s: &str| s.replace('/', &sep.to_string());
    assert_eq!(saved, ["Notes", "common", "folder", &of("folder/fine")]);
    let odd = [
        "NOTES",
        "com1",
        "COM\u{b9}.log",
        "dot.",
        "\u{fffd}",
        "\u{fffd}HORT~1",
        &of("folder/aux.txt"),
    ];
    assert_eq!(left, odd);
    let (saved, left, _) = list(&image, false).unwrap();
    assert_eq!((saved.len(), left.len()), (8, 3));
}

/// Nothing in the folder is replaced or written through, and what was cut off leaves nothing.
#[test]
fn what_is_there_already_is_kept() {
    let env = Env::new("outbox-there");
    let (image, to) = (env.root.join("disk.img"), env.root.join("to"));
    std::fs::create_dir(&to).unwrap();
    let mut w = Wrote::new(&image);
    let inner = [w.file("one", b"new")];
    let all = [w.folder("Folder", &inner), w.file("two", b"new")];
    w.root(&all);
    let mut disk = Disk::open(File::open(&image).unwrap()).unwrap().unwrap();
    let found = disk.list(cfg!(windows), &|| false).unwrap();
    let refused = |disk: &mut _, name: &str| {
        let e = save(disk, &found, &to, &|| false).unwrap_err().to_string();
        assert!(e.contains(&format!("has {name:?} already")), "{e}");
    };
    std::fs::create_dir(to.join("Folder")).unwrap();
    refused(&mut disk, "Folder");
    std::fs::remove_dir(to.join("Folder")).unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(env.root.join("elsewhere"), to.join("two")).unwrap();
        refused(&mut disk, "two");
        assert!(!env.root.join("elsewhere").exists());
        std::fs::remove_file(to.join("two")).unwrap();
    }
    // Cut off in its last file.
    let asked = std::cell::Cell::new(0);
    let cut = || asked.replace(asked.get() + 1) == 1;
    let e = format!("{:#}", save(&mut disk, &found, &to, &cut).unwrap_err());
    assert!(e.ends_with("cancelled"), "{e}");
    assert_eq!(std::fs::read_dir(&to).unwrap().count(), 0);
    save(&mut disk, &found, &to, &|| false).unwrap();
    assert_eq!(std::fs::read(to.join("Folder/one")).unwrap(), b"new");
}

/// The VM gets an empty disk, and what macOS put on it is saved once it is ejected there, not
/// before. The disk is gone then; macOS has it again where a file was left out, so that it can be
/// named anew.
#[test]
fn a_disk_goes_in_empty_and_is_saved_once_ejected() {
    let env = Env::new("outbox-receive");
    let dir = env.root.join("vm");
    std::fs::create_dir(&dir).unwrap();
    let config = "name = \"mac\"\nprofile = \"q35-x86_64\"\ncpus = 2\nmemory_mib = 4096\n\
                  disk = \"d\"\n[q35]\nopencore = \"o\"\nfirmware_code = \"c\"\nfirmware_vars = \"v\"\n";
    let vm = Vm {
        dir: dir.clone(),
        config: toml::from_str(config).unwrap(),
    };
    let socket = vm.qmp_socket_made();
    std::fs::create_dir_all(socket.parent().unwrap()).unwrap();
    // Whether the drive has a disk in, and its tray is open.
    let drive = Arc::new(Mutex::new((false, true)));
    let state = drive.clone();
    let _ = std::fs::remove_file(&socket);
    fake_qmp(&socket, move |a| {
        let mut s = state.lock().unwrap();
        match a["execute"].as_str().unwrap_or_default() {
            "query-block" => {
                let inserted = if s.0 { json!({}) } else { json!(null) };
                return json!({ "return": [
                    { "qdev": "outbox", "tray_open": s.1, "inserted": inserted }
                ] });
            }
            "blockdev-remove-medium" => s.0 = false,
            "blockdev-insert-medium" => s.0 = true,
            "blockdev-close-tray" => s.1 = false,
            _ => {}
        }
        json!({ "return": {} })
    });
    let to = |n: &str| {
        let to = env.root.join(n);
        let _ = std::fs::create_dir(&to);
        to
    };
    let receive = |n: &str| receive(&vm, &to(n), &|| false);
    let eject = || drive.lock().unwrap().1 = true;
    let image = dir.join(IMAGE);
    let guest = || {
        let f = File::options().read(true).write(true).open(&image).unwrap();
        Wrote { f, next: 3 }
    };
    let said = receive("one").unwrap();
    assert!(said.contains("has an empty disk now"), "{said}");
    // A VM's directory can be on FAT, which holds no file of 4 GiB.
    assert_eq!(std::fs::metadata(&image).unwrap().len(), fat::LONG);
    assert!(fat::LONG <= crate::create::FAT_LARGEST);
    assert_eq!(*drive.lock().unwrap(), (true, false));
    let e = receive("one").unwrap_err().to_string();
    assert!(e.starts_with("mac still has the disk OUTBOX"), "{e}");
    let mut w = guest();
    let both = [w.file("a.txt", b"small"), w.file("A.TXT", b"large")];
    w.root(&both);
    eject();
    let said = receive("one").unwrap();
    assert!(
        said.contains(": \"a.txt\". They come from the VM"),
        "{said}"
    );
    assert!(
        said.contains("can have the name: \"A.TXT\". mac has the disk again"),
        "{said}"
    );
    assert_eq!(*drive.lock().unwrap(), (true, false));
    // Renamed there.
    let mut w = guest();
    let both = [w.file("a.txt", b"small"), w.file("b.txt", b"large")];
    w.root(&both);
    eject();
    let e = receive("one").unwrap_err().to_string();
    assert!(e.contains("has \"a.txt\" already"), "{e}");
    let said = receive("two").unwrap();
    assert!(said.contains(": \"a.txt\", \"b.txt\". They"), "{said}");
    assert_eq!(std::fs::read(to("two").join("b.txt")).unwrap(), b"large");
    assert_eq!(
        (*drive.lock().unwrap(), image.exists()),
        ((false, true), false)
    );
    // One that macOS erased is gone, and the next is new.
    receive("two").unwrap();
    guest().put(13, &[1]);
    eject();
    let e = format!("{:#}", receive("two").unwrap_err());
    assert!(
        e.contains("receive again for a new one: the disk was erased"),
        "{e}"
    );
    assert!(receive("two").unwrap().contains("has an empty disk now"));
    // Ejected before all of it was written, macOS gets it back to put right.
    guest().table(1, 0x07ff_ffff);
    eject();
    let e = receive("two").unwrap_err().to_string();
    assert!(e.starts_with("macOS had not finished"), "{e}");
    assert_eq!(*drive.lock().unwrap(), (true, false));
}
