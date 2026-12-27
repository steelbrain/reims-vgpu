use super::*;
use crate::testenv::{Env, SocketDir, fake_qmp};
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn at(image: &[u8], sector: u32) -> &[u8] {
    &image[sector as usize * SECTOR..]
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    let le = u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    let be = u32::from_be_bytes(b[at + 4..at + 8].try_into().unwrap());
    assert_eq!(le, be, "a number's two byte orders");
    le
}

/// The files of `image`, their names, bytes and dates, as a reader walks the folder of the
/// description of `kind` (1, and 2 for Joliet's), which it finds by the list of folders too.
fn read(image: &[u8], kind: u8) -> Vec<(Vec<u8>, Vec<u8>, [u8; 7])> {
    let d = (16..)
        .map(|s| at(image, s))
        .find(|d| d[0] == kind || d[0] == 255)
        .unwrap();
    assert_eq!((d[0], &d[1..7]), (kind, &b"CD001\x01"[..]));
    assert_eq!(image.len(), u32_at(d, 80) as usize * SECTOR);
    let root = &d[156..190];
    let (start, long) = (u32_at(root, 2), u32_at(root, 10) as usize);
    let paths = u32::from_le_bytes(d[140..144].try_into().unwrap());
    assert_eq!(at(image, paths)[2..6], start.to_le_bytes());
    let paths = u32::from_be_bytes(d[148..152].try_into().unwrap());
    assert_eq!(
        at(image, paths)[2..8],
        [&start.to_be_bytes()[..], &[0, 1]].concat()
    );
    let folder = &at(image, start)[..long];
    let (mut found, mut i) = (Vec::new(), 0);
    while i < long {
        let r = &folder[i..];
        if r[0] == 0 {
            i = (i + 1).next_multiple_of(SECTOR);
            continue;
        }
        assert!(
            i % SECTOR + usize::from(r[0]) <= SECTOR,
            "a record across two sectors"
        );
        let name = r[33..33 + usize::from(r[32])].to_vec();
        let (from, bytes) = (u32_at(r, 2), u32_at(r, 10) as usize);
        if r[25] & 2 != 0 {
            assert_eq!((from, bytes), (start, long), "the folder itself");
        } else {
            let data = at(image, from)[..bytes].to_vec();
            found.push((name, data, r[18..25].try_into().unwrap()));
        }
        i += usize::from(r[0]);
    }
    found
}

/// A disc holds each file whole under its own name, Unicode ones too, in both its folders, in the
/// order of the names, with the day it last changed; so do the many files whose folder is longer
/// than a sector, and one with nothing in it. After them it is empty up to a DVD's size, and takes
/// no space for that.
#[test]
fn a_disc_holds_the_files() {
    let env = Env::new("disc-files");
    let dir = env.root.clone();
    let mut wanted = Vec::new();
    for i in 0..60 {
        let name = format!("Größe {i:02} 😀.txt");
        wanted.push((name, vec![i as u8; i * 100]));
    }
    wanted.push((format!("{}.x", "n".repeat(101)), b"long".to_vec()));
    let mut paths = Vec::new();
    for (name, data) in &wanted {
        std::fs::write(dir.join(name), data).unwrap();
        paths.insert(0, dir.join(name));
    }
    let mut files = opened(&paths).unwrap();
    for f in &mut files {
        f.changed = 1_786_000_000;
    }
    let to = dir.join("disc.iso");
    write(&mut files, blank(&to).unwrap(), 0, &|| false).unwrap();
    let is = std::fs::metadata(&to).unwrap();
    // QEMU has a CD in the drive up to this many bytes.
    assert!(is.len() > 80 * 60 * 75 * 2048, "a CD of {} bytes", is.len());
    assert!(crate::os::bytes_on_disk(&to).unwrap() < 16 << 20);
    let mut image = Vec::new();
    let mut start = File::open(&to).unwrap().take(1 << 20);
    start.read_to_end(&mut image).unwrap();
    let all = u32_at(at(&image, 16), 80) as usize * SECTOR;
    assert!(image[all..].iter().all(|b| *b == 0));
    image.truncate(all);
    let long = read(&image, 2);
    wanted.sort_by_key(|(name, _)| ucs2(name));
    assert_eq!(long.len(), wanted.len());
    for ((name, data, date), (n, d)) in long.iter().zip(&wanted) {
        assert_eq!((name, data), (&ucs2(n), d));
        // 2026-08-06, 07:06:40 UTC.
        assert_eq!(date, &[126, 8, 6, 7, 6, 40, 0]);
    }
    let mut short: Vec<_> = read(&image, 1).into_iter().map(|f| f.1).collect();
    assert_eq!(short.len(), wanted.len());
    let mut all: Vec<_> = wanted.into_iter().map(|w| w.1).collect();
    short.sort();
    all.sort();
    assert_eq!(short, all);
    let e = write(&mut files, File::create(&to).unwrap(), 0, &|| true).unwrap_err();
    assert_eq!(e.to_string(), "cancelled");
}

/// What a disc can't hold is refused by name: a folder, a file that isn't there, two files of one
/// name, a name the format has no room for, and nothing at all.
#[test]
fn what_a_disc_cannot_hold_is_refused() {
    let env = Env::new("disc-refused");
    let dir = env.root.clone();
    let (one, two) = (dir.join("one"), dir.join("two"));
    for d in [&one, &two] {
        std::fs::create_dir(d).unwrap();
    }
    let long = "a".repeat(104);
    for name in ["Notes.txt", "a;b", &long] {
        std::fs::write(one.join(name), "x").unwrap();
    }
    std::fs::write(two.join("notes.TXT"), "x").unwrap();
    let said = |paths: &[PathBuf]| format!("{:#}", opened(paths).err().unwrap());
    let folder = said(std::slice::from_ref(&one));
    assert!(folder.contains("is a folder: name the files"), "{folder}");
    assert!(said(&[one.join("none")]).starts_with("read "));
    let same = said(&[one.join("Notes.txt"), two.join("notes.TXT")]);
    assert_eq!(
        same,
        "two of the files are named notes.TXT, and a disc holds one of a name"
    );
    assert!(said(&[one.join("a;b")]).contains("';'"));
    assert!(said(&[one.join(long)]).contains("longer than 103"));
    assert!(said(&[]).ends_with("not 0"));
}

/// A file whose bytes aren't those its length says is not sent, longer or shorter, and neither is
/// a pipe, on which a read would wait for ever, nor what the disk has no room for.
#[test]
fn a_file_that_is_not_whole_is_refused() {
    let env = Env::new("disc-changing");
    let dir = env.root.clone();
    let file = dir.join("log.txt");
    let disc = |then: &str| {
        std::fs::write(&file, "four").unwrap();
        let mut files = opened(std::slice::from_ref(&file)).unwrap();
        std::fs::write(&file, then).unwrap();
        let to = File::create(dir.join("disc.iso")).unwrap();
        write(&mut files, to, 0, &|| false).map_err(|e| e.to_string())
    };
    disc("FOUR").unwrap();
    assert_eq!(
        disc("three").unwrap_err(),
        "log.txt is longer than its length says"
    );
    assert_eq!(
        disc("one").unwrap_err(),
        "log.txt is shorter than its length says"
    );
    #[cfg(target_os = "linux")]
    {
        let mut proc = opened(&[PathBuf::from("/proc/version")]).unwrap();
        let to = File::create(dir.join("disc.iso")).unwrap();
        let e = write(&mut proc, to, 0, &|| false).unwrap_err().to_string();
        assert_eq!(e, "version is longer than its length says");
    }
    #[cfg(unix)]
    {
        let pipe = dir.join("pipe");
        let made = std::process::Command::new("mkfifo").arg(&pipe).status();
        assert!(made.unwrap().success());
        let e = opened(&[pipe]).err().unwrap().to_string();
        assert!(e.ends_with("pipe is not a file"), "{e}");
    }
    // Two files that a disc holds each, but FAT not the disc's image of both.
    let large = [dir.join("a"), dir.join("b")];
    for path in &large {
        let f = File::create(path).unwrap();
        let _ = reims_restore::sys::set_sparse(&f);
        f.set_len(3 << 30).unwrap();
    }
    let two = opened(&large).unwrap();
    let fat = crate::create::tests::on_file_system(&[(&dir, "FAT32")]);
    let e = refuse_no_room(&two, &dir, u64::MAX)
        .unwrap_err()
        .to_string();
    let why = "holds no file of 4 GB or more, and the disc of these files takes 6.4 GB: send fewer \
               at a time";
    assert!(e.ends_with(why), "{e}");
    refuse_no_room(&two[..1], &dir, u64::MAX).unwrap();
    drop(fat);
    refuse_no_room(&two, &dir, u64::MAX).unwrap();
    drop(two);
    let files = opened(std::slice::from_ref(&file)).unwrap();
    refuse_no_room(&files, &dir, 2 << 20).unwrap();
    let e = refuse_no_room(&files, &dir, 1 << 20)
        .unwrap_err()
        .to_string();
    assert!(
        e.starts_with("not enough space to send them: the copy takes"),
        "{e}"
    );
}

/// A VM gets a drive with its first disc, whole before macOS sees it, and each further disc in
/// that drive once the last was ejected in macOS; before that it is refused, with nothing changed.
/// A suspend takes the drive out where it is empty alone.
#[test]
fn a_second_disc_goes_in_once_the_first_is_ejected() {
    let dir = SocketDir::new("disc-qmp");
    let socket = dir.0.join("qmp.sock");
    // The drive: none, or whether it has a disc and its tray is open.
    let drive = Arc::new(Mutex::new(None::<(bool, bool)>));
    let state = drive.clone();
    let asked = Arc::new(Mutex::new(Vec::new()));
    let noted = asked.clone();
    fake_qmp(&socket, move |a| {
        let mut s = state.lock().unwrap();
        let command = a["execute"].as_str().unwrap_or_default().to_string();
        let mut answer = json!({});
        match command.as_str() {
            "query-block" => {
                answer = match *s {
                    None => json!([{ "qdev": "/machine/peripheral/system" }]),
                    Some((disc, open)) => json!([{
                        "qdev": DRIVE.drive, "tray_open": open,
                        "inserted": if disc { json!({ "ro": true }) } else { Value::Null }
                    }]),
                };
            }
            "qom-set" => *s = Some((true, false)),
            "blockdev-remove-medium" => *s = Some((false, true)),
            "blockdev-insert-medium" => *s = Some((true, true)),
            "blockdev-close-tray" => *s = s.map(|d| (d.0, false)),
            "device_del" => *s = None,
            _ => {}
        }
        if command != "query-block" {
            let what = &a["arguments"];
            let on = what["driver"].as_str().or(what["id"].as_str());
            noted
                .lock()
                .unwrap()
                .push(format!("{command} {}", on.unwrap_or_default()));
        }
        json!({ "return": answer })
    });
    let mut q = Qmp::connect(&socket, Duration::from_secs(5)).unwrap();
    let image = Path::new("/a/disc.iso");
    let steps = || std::mem::take(&mut *asked.lock().unwrap());
    steps();
    let bus = |_: &mut Qmp| Ok("xhci.0".to_string());
    let never = |_: &mut Qmp| -> Result<String> { panic!("a second drive") };
    DRIVE.insert_on(&mut q, "mac", image, bus).unwrap();
    assert_eq!(
        steps(),
        [
            "blockdev-add raw",
            "device_add usb-bot",
            "device_add scsi-cd",
            "qom-set "
        ]
    );
    let e = take_out(&mut q, "mac").unwrap_err().to_string();
    assert!(e.starts_with("mac has the disc Files in"), "{e}");
    let swap = [
        "blockdev-remove-medium files",
        "blockdev-del ",
        "blockdev-add raw",
        "blockdev-insert-medium files",
        "blockdev-close-tray files",
    ];
    let e = refuse_a_second(&mut q, "mac").unwrap_err().to_string();
    assert!(e.ends_with("eject it in macOS, then send again"), "{e}");
    assert!(steps().is_empty());
    // Ejected there.
    *drive.lock().unwrap() = Some((true, true));
    refuse_a_second(&mut q, "mac").unwrap();
    DRIVE.insert_on(&mut q, "mac", image, never).unwrap();
    assert_eq!(steps(), swap);
    *drive.lock().unwrap() = Some((false, true));
    take_out(&mut q, "mac").unwrap();
    assert_eq!(steps(), ["device_del files-usb", "blockdev-del "]);
    take_out(&mut q, "mac").unwrap();
    assert!(steps().is_empty());
}
