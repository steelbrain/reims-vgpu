//! Files of this computer handed to a running VM on a disc: `reims-ctl send` and the MCP server's
//! `send_files`.
//!
//! The files a user names are copied to an image of a DVD, and the VM gets a USB drive with it in:
//! macOS mounts the disc as it does any, read-only, in Finder and at `/Volumes/Files`, so nothing
//! in the guest takes part, and nothing the guest does reaches the files. A VM has one such drive,
//! and one disc at a time: the next files go on a new disc once the old one was ejected in macOS.
//! Asking macOS for that, as a real drive's button does, comes to nothing: it locks a disc it has,
//! and looks at its drive for no request until the disc is out.
//!
//! The image is a DVD's by its size alone, by which QEMU tells the two ([`DVD`]). A CD's bytes
//! macOS reads with a command QEMU's USB drive has not, READ CD, and it calls such a disc
//! unreadable; a DVD's it reads as a disk's.
//!
//! The image is ISO 9660 with Joliet's second directory, whose names are Unicode: every macOS
//! reads it, and it is written from its start to its end. Its files lie flat in the disc's one
//! folder, and a folder is refused: it may hold more than its user has in mind.

use crate::build_version::civil_date;
use crate::host::Profile;
use crate::qmp::Qmp;
use crate::vm::Vm;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

const SECTOR: usize = 2048;
/// The most of one file, whose length has 32 bits, in whole sectors.
const LONGEST: u64 = u32::MAX as u64 / SECTOR as u64 * SECTOR as u64;
/// The most UTF-16 units of a name: what a directory's record, of at most 255 bytes, holds.
const LONGEST_NAME: usize = 103;
/// The most files of one disc.
const MOST_FILES: usize = 500;
/// The least size of a DVD's image, a sector past what QEMU takes for a CD (`CD_MAX_BYTES`, 80
/// minutes of 75 sectors a second).
const DVD: u64 = (80 * 60 * 75 + 1) * SECTOR as u64;
/// The disc's name, and its folder in macOS's `/Volumes`.
pub const NAME: &str = "Files";

const DRIVE: Drive = Drive {
    usb: "files-usb",
    drive: "files",
    medium: "files-disc",
    kind: "scsi-cd",
};
/// How the name of an image's directory begins, in the VM's. It is the user's alone, as a file
/// may be.
const IMAGE: &str = "files-disc-";

/// A file for a disc.
struct Sent {
    name: String,
    file: File,
    bytes: u64,
    /// When it last changed, in seconds since 1970.
    changed: i64,
}

/// Opens the files at `paths` for a disc, or says which can't be on it.
fn opened(paths: &[PathBuf]) -> Result<Vec<Sent>> {
    if paths.is_empty() || paths.len() > MOST_FILES {
        bail!("a disc holds 1 to {MOST_FILES} files, not {}", paths.len());
    }
    let mut files: Vec<Sent> = Vec::new();
    for path in paths {
        let shown = crate::paths::tilde(path);
        // Before it is opened, which waits on a pipe.
        let is = std::fs::metadata(path).with_context(|| format!("read {shown}"))?;
        if is.is_dir() {
            bail!("{shown} is a folder: name the files, or make a zip of it and send that");
        }
        if !is.is_file() {
            bail!("{shown} is not a file");
        }
        let file = File::open(path).with_context(|| format!("read {shown}"))?;
        let is = file.metadata()?;
        if !is.is_file() {
            bail!("{shown} is not a file");
        }
        let name = path.file_name().and_then(|n| n.to_str());
        let name = name.with_context(|| format!("{shown} has a name that is no text"))?;
        let bad = |c: char| c.is_control() || "*/:;?\\".contains(c);
        if let Some(c) = name.chars().find(|c| bad(*c)) {
            bail!("a disc holds no name with {c:?}, as {shown} has: rename it first");
        }
        if name.encode_utf16().count() > LONGEST_NAME {
            bail!("a disc holds no name longer than {LONGEST_NAME} characters, as {shown} has");
        }
        if is.len() > LONGEST {
            bail!("{shown} is larger than 4 GB, the most a file on a disc can be");
        }
        let lower = name.to_lowercase();
        if files.iter().any(|f| f.name.to_lowercase() == lower) {
            bail!("two of the files are named {name}, and a disc holds one of a name");
        }
        let changed = is.modified().ok();
        let changed = changed.and_then(|t| t.duration_since(UNIX_EPOCH).ok());
        files.push(Sent {
            name: name.to_string(),
            file,
            bytes: is.len(),
            changed: changed.map_or(0, |t| t.as_secs() as i64),
        });
    }
    Ok(files)
}

fn sectors(bytes: u64) -> u32 {
    bytes.div_ceil(SECTOR as u64) as u32
}

/// `n` in both byte orders, as the format has its numbers.
fn both(n: u32) -> [u8; 8] {
    let mut b = [0; 8];
    b[..4].copy_from_slice(&n.to_le_bytes());
    b[4..].copy_from_slice(&n.to_be_bytes());
    b
}

fn ucs2(s: &str) -> Vec<u8> {
    s.encode_utf16().flat_map(u16::to_be_bytes).collect()
}

/// A directory's record of what the `id` names: `bytes` at sector `at`.
fn record(id: &[u8], at: u32, bytes: u32, changed: i64, folder: bool) -> Vec<u8> {
    let (year, month, day) = civil_date(changed.div_euclid(86_400));
    let time = changed.rem_euclid(86_400);
    let mut r = vec![0, 0];
    r.extend(both(at));
    r.extend(both(bytes));
    let date = [
        (year - 1900).clamp(0, 255),
        month,
        day,
        time / 3600,
        time / 60 % 60,
        time % 60,
    ];
    r.extend(date.map(|n| n as u8));
    // The time's distance from UTC, none.
    r.push(0);
    r.extend([if folder { 2 } else { 0 }, 0, 0, 1, 0, 0, 1, id.len() as u8]);
    r.extend(id);
    r.resize(r.len().next_multiple_of(2), 0);
    r[0] = r.len() as u8;
    r
}

/// The one folder of a disc, at sector `at`: `files`, each its name as the disc has it, its first
/// sector, its length and when it changed.
fn folder(at: u32, files: &[(Vec<u8>, u32, u32, i64)], now: i64) -> Vec<u8> {
    let mut files: Vec<_> = files.iter().collect();
    files.sort();
    let mut out = Vec::new();
    // Itself and the one above it, the same, whose length is known last.
    let own = |bytes: u32| {
        [[0u8], [1]]
            .map(|id| record(&id, at, bytes, now, true))
            .concat()
    };
    out.extend(own(0));
    for (name, at, bytes, changed) in files {
        let r = record(name, *at, *bytes, *changed, false);
        // No record lies across two sectors.
        if out.len() % SECTOR + r.len() > SECTOR {
            out.resize(out.len().next_multiple_of(SECTOR), 0);
        }
        out.extend(r);
    }
    out.resize(out.len().next_multiple_of(SECTOR), 0);
    let own = own(out.len() as u32);
    out[..own.len()].copy_from_slice(&own);
    out
}

/// One of the two descriptions of a disc of `all` sectors, whose folder is `bytes` at `at`, and
/// whose list of folders is at `paths` and, in the other byte order, after it: Joliet's where
/// `unicode`.
fn descriptor(unicode: bool, all: u32, at: u32, bytes: u32, paths: u32, now: i64) -> Vec<u8> {
    let mut d = vec![0; SECTOR];
    let mut put = |at: usize, b: &[u8]| d[at..at + b.len()].copy_from_slice(b);
    put(0, &[if unicode { 2 } else { 1 }]);
    put(1, b"CD001\x01");
    // Each text to its field's end, spaces after it.
    let text = |s: &str, long: usize| -> Vec<u8> {
        let mut t = match unicode {
            true => ucs2(&format!("{s:long$}")),
            false => format!("{:long$}", s.to_uppercase()).into_bytes(),
        };
        t.truncate(long);
        t
    };
    put(8, &text("", 32));
    put(40, &text(NAME, 32));
    put(80, &both(all));
    if unicode {
        put(88, b"%/E");
    }
    put(120, &[1, 0, 0, 1, 1, 0, 0, 1]);
    put(128, &[0, 8, 8, 0]);
    put(132, &both(PATHS.len() as u32));
    put(140, &paths.to_le_bytes());
    put(148, &(paths + 1).to_be_bytes());
    put(156, &record(&[0], at, bytes, now, true));
    for (at, long) in [(190, 128), (318, 128), (446, 128), (574, 128)] {
        put(at, &text("", long));
    }
    for at in [702, 739, 776] {
        put(at, &text("", 37));
    }
    // When it was made and changed, and when it expires and starts to count: none is said.
    for at in [813, 830, 847, 864] {
        put(at, &[b'0'; 16]);
    }
    put(881, &[1]);
    d
}

/// The list of a disc's folders, its one folder's sector to be put at 2, least byte first; the
/// other order's differs in that and in the 1, which says the folder is its own parent.
const PATHS: [u8; 10] = [1, 0, 0, 0, 0, 0, 1, 0, 0, 0];

/// The start of a disc of `files`, by their names, lengths and times, up to the first one's bytes,
/// and each one's first sector.
fn head(files: &[(&str, u64, i64)], now: i64) -> Result<(Vec<u8>, Vec<u32>)> {
    // The names' lengths alone decide the folders' sizes.
    let listed = |starts: &[u32], unicode: bool, at: u32| {
        let of = |(i, f): (usize, &(&str, u64, i64))| {
            let name = match unicode {
                true => ucs2(f.0),
                // What a reader without Joliet sees, which none of macOS's is.
                false => format!("FILE{i:04}.;1").into_bytes(),
            };
            (name, starts[i], f.1 as u32, f.2)
        };
        let files: Vec<_> = files.iter().enumerate().map(of).collect();
        folder(at, &files, now)
    };
    let nowhere = vec![0; files.len()];
    let (short, long) = (listed(&nowhere, false, 0), listed(&nowhere, true, 0));
    // Two descriptions and their end, two lists in two orders, two folders, then the files.
    let (paths, first) = (19u32, 23u32);
    let second = first + sectors(short.len() as u64);
    let mut next = u64::from(second + sectors(long.len() as u64));
    let mut starts = Vec::new();
    for f in files {
        starts.push(next as u32);
        next += u64::from(sectors(f.1));
    }
    let all = u32::try_from(next).context("the files are too much for a disc")?;
    let (short, long) = (listed(&starts, false, first), listed(&starts, true, second));
    let mut out = vec![0; 16 * SECTOR];
    out.extend(descriptor(
        false,
        all,
        first,
        short.len() as u32,
        paths,
        now,
    ));
    out.extend(descriptor(
        true,
        all,
        second,
        long.len() as u32,
        paths + 2,
        now,
    ));
    out.extend(b"\xffCD001\x01");
    for at in [first, second] {
        for big in [false, true] {
            out.resize(out.len().next_multiple_of(SECTOR), 0);
            let mut p = PATHS;
            p[2..6].copy_from_slice(&if big {
                at.to_be_bytes()
            } else {
                at.to_le_bytes()
            });
            p[6..8].copy_from_slice(&if big { [0, 1] } else { [1, 0] });
            out.extend(p);
        }
    }
    out.resize(out.len().next_multiple_of(SECTOR), 0);
    out.extend(short);
    out.extend(long);
    Ok((out, starts))
}

/// Refuses a disc of `files` past the space `free` that `dir` has for it, or past what `dir`'s file
/// system holds in one file.
fn refuse_no_room(files: &[Sent], dir: &Path, free: u64) -> Result<()> {
    let need = (files.iter()).map(|f| f.bytes.next_multiple_of(SECTOR as u64) + SECTOR as u64);
    let need = need.sum::<u64>() + (1 << 20);
    let takes = format!(
        "the disc of these files takes {}",
        crate::reims_util::size(need)
    );
    crate::create::check_fits(dir, need, &takes, "send fewer at a time")?;
    if need > free {
        bail!(
            "not enough space to send them: the copy takes {}, and {} has {} free",
            crate::reims_util::size(need),
            crate::paths::tilde(dir),
            crate::reims_util::size(free)
        );
    }
    Ok(())
}

/// Makes a disc's image at `path`, as long as a DVD's at least: a hole, which takes no space where
/// the file system keeps one.
fn blank(path: &Path) -> std::io::Result<File> {
    let file = File::create(path)?;
    // One that keeps none has to have the space, or says so next.
    let _ = reims_restore::sys::set_sparse(&file);
    file.set_len(DVD)?;
    Ok(file)
}

/// Writes a disc of `files` to `to`. An error where a file holds less or more by then than its
/// length said, as those of `/proc` do, whose length is 0, or where `cut` ends it.
fn write(files: &mut [Sent], to: File, now: i64, cut: &dyn Fn() -> bool) -> Result<()> {
    let of = |f: &Sent| (f.name.clone(), f.bytes, f.changed);
    let named: Vec<_> = files.iter().map(of).collect();
    let named: Vec<_> = named.iter().map(|(n, b, c)| (n.as_str(), *b, *c)).collect();
    let mut to = BufWriter::new(to);
    to.write_all(&head(&named, now)?.0)?;
    let mut some = vec![0; 1 << 20];
    for f in files {
        let mut left = f.bytes;
        while left > 0 {
            if cut() {
                bail!("cancelled");
            }
            let n = some.len().min(left as usize);
            let read = f.file.read_exact(&mut some[..n]);
            read.with_context(|| format!("{} is shorter than its length says", f.name))?;
            to.write_all(&some[..n])?;
            left -= n as u64;
        }
        if f.file.read(&mut some[..1])? != 0 {
            bail!("{} is longer than its length says", f.name);
        }
        let after = f.bytes.next_multiple_of(SECTOR as u64) - f.bytes;
        to.write_all(&vec![0; after as usize])?;
    }
    to.flush()?;
    Ok(())
}

/// A USB drive of files in QEMU.
pub struct Drive {
    /// Its USB device, the drive on it, and the disc or disk in it.
    pub usb: &'static str,
    pub drive: &'static str,
    pub medium: &'static str,
    /// QEMU's name for its kind: `scsi-cd`, whose disc is only read, or `scsi-hd`.
    pub kind: &'static str,
}

/// Whether macOS has what is in `drive`, as [`Drive::of`] has it: false once it was ejected there.
pub fn has_disc(drive: &Value) -> bool {
    drive["tray_open"] != true && !drive["inserted"].is_null()
}

impl Drive {
    /// The drive as QEMU's `query-block` lists it, where the VM of `q` has it.
    pub fn of(&self, q: &mut Qmp) -> Result<Option<Value>> {
        let all = q.execute("query-block", None)?;
        // By its id, or by its path among QEMU's objects, which ends in it.
        let ours = |b: &&Value| {
            let named = b["qdev"].as_str().and_then(|d| d.rsplit('/').next());
            named == Some(self.drive)
        };
        Ok(all.as_array().into_iter().flatten().find(ours).cloned())
    }

    /// Takes what macOS ejected out of the drive, where the VM of `q` has it, and has QEMU close
    /// its image.
    pub fn empty(&self, q: &mut Qmp) -> Result<()> {
        if self.of(q)?.is_some_and(|d| !d["inserted"].is_null()) {
            q.execute("blockdev-remove-medium", Some(json!({ "id": self.drive })))?;
        }
        let _ = q.execute("blockdev-del", Some(json!({ "node-name": self.medium })));
        Ok(())
    }

    /// Takes the drive out of the VM of `q`; false, with nothing done, where macOS has a disc in it.
    pub fn take_out(&self, q: &mut Qmp) -> Result<bool> {
        let Some(d) = self.of(q)? else {
            return Ok(true);
        };
        if has_disc(&d) {
            return Ok(false);
        }
        q.execute("device_del", Some(json!({ "id": self.usb })))?;
        let _ = q.execute("blockdev-del", Some(json!({ "node-name": self.medium })));
        Ok(true)
    }

    /// Puts `image` in the running `vm` of `q`: in a new drive, or in the one it has, which is
    /// empty or was ejected.
    pub fn insert(&self, q: &mut Qmp, vm: &Vm, image: &Path) -> Result<()> {
        let bus = |q: &mut Qmp| match vm.config.profile {
            Profile::VmappleArm64 => Ok(crate::usb::controller_bus(Profile::VmappleArm64, 0)),
            Profile::Q35X86_64 => crate::usb::free_bus(q)?.with_context(|| {
                let name = vm.name();
                format!("{name} has no free USB port for a drive: take a device out")
            }),
        };
        self.insert_on(q, vm.name(), image, bus)
    }

    /// [`Drive::insert`] for the VM named `name`, a new drive's USB bus from `bus`.
    fn insert_on(
        &self,
        q: &mut Qmp,
        name: &str,
        image: &Path,
        bus: impl FnOnce(&mut Qmp) -> Result<String>,
    ) -> Result<()> {
        let had = self.of(q)?;
        if had.is_some() {
            self.empty(q)?;
        }
        let bus = if had.is_none() { Some(bus(q)?) } else { None };
        let (disc, on) = (self.kind == "scsi-cd", format!("{}.0", self.usb));
        let file = json!({ "driver": "file", "filename": image });
        let medium = json!({
            "driver": "raw", "node-name": self.medium, "read-only": disc, "file": file
        });
        q.execute("blockdev-add", Some(medium))?;
        let mut device = json!({
            "driver": self.kind, "id": self.drive, "bus": on, "drive": self.medium
        });
        if !disc {
            // Else macOS's ejection is no more to QEMU than a pause.
            device["removable"] = json!(true);
        }
        let steps = match bus {
            None => vec![
                (
                    "blockdev-insert-medium",
                    json!({ "id": self.drive, "node-name": self.medium }),
                ),
                ("blockdev-close-tray", json!({ "id": self.drive })),
            ],
            Some(bus) => vec![
                (
                    "device_add",
                    json!({ "driver": "usb-bot", "id": self.usb, "bus": bus }),
                ),
                ("device_add", device),
                // macOS sees the drive only now that it is whole.
                (
                    "qom-set",
                    json!({
                        "path": format!("/machine/peripheral/{}", self.usb),
                        "property": "attached", "value": true
                    }),
                ),
            ],
        };
        for (command, arguments) in steps {
            if let Err(e) = q.execute(command, Some(arguments)) {
                // A drive that is half there would stay in the next one's way.
                if had.is_none() {
                    let _ = q.execute("device_del", Some(json!({ "id": self.usb })));
                }
                let _ = q.execute("blockdev-del", Some(json!({ "node-name": self.medium })));
                return Err(e.context(format!("give {name} the files' drive")));
            }
        }
        Ok(())
    }
}

/// Takes the drive out of the VM of `q`, named `name`, for a suspend, which keeps nothing of this
/// computer's. Refused while a disc is in it.
pub fn take_out(q: &mut Qmp, name: &str) -> Result<()> {
    if !DRIVE.take_out(q)? {
        bail!("{name} has the disc {NAME} in, with files you sent it: eject it in macOS first");
    }
    Ok(())
}

/// Refuses another disc while the last one is in the VM of `q`, named `name`.
fn refuse_a_second(q: &mut Qmp, name: &str) -> Result<()> {
    if DRIVE.of(q)?.is_some_and(|d| has_disc(&d)) {
        bail!("{name} still has the disc {NAME} you sent it: eject it in macOS, then send again");
    }
    Ok(())
}

/// Copies the files at `paths` to a disc and puts it in the running `vm`, and says what is there.
pub fn send(vm: &Vm, paths: &[PathBuf], cut: &dyn Fn() -> bool) -> Result<String> {
    let mut files = opened(paths)?;
    let (name, dir) = (vm.name(), &vm.dir);
    // Those an earlier QEMU had open, which Windows keeps until it ends.
    for old in std::fs::read_dir(dir)?.flatten() {
        if old.file_name().to_string_lossy().starts_with(IMAGE) {
            let _ = std::fs::remove_dir_all(old.path());
        }
    }
    refuse_no_room(&files, dir, reims_restore::pipeline::free_space(dir)?)?;
    // Before the copy, which can take long.
    let mut q = Qmp::connect(&vm.qmp_socket(), crate::qmp::ANSWER)?;
    refuse_a_second(&mut q, name)?;
    drop(q);
    let now = std::time::SystemTime::now();
    let now = now.duration_since(UNIX_EPOCH).unwrap_or_default();
    let own = dir.join(format!("{IMAGE}{}", now.as_millis()));
    let image = own.join("disc.iso");
    let file = crate::os::create_private_dir(&own).and_then(|()| blank(&image));
    let file = file.with_context(|| format!("write {}", crate::paths::tilde(&image)))?;
    let done = write(&mut files, file, now.as_secs() as i64, cut).and_then(|()| {
        let mut q = Qmp::connect(&vm.qmp_socket(), crate::qmp::ANSWER)?;
        refuse_a_second(&mut q, name)?;
        DRIVE.insert(&mut q, vm, &image)
    });
    // QEMU has it open, and it is gone from the disk once QEMU closes it.
    let _ = std::fs::remove_dir_all(&own);
    done?;
    let named: Vec<_> = files.iter().take(20).map(|f| f.name.as_str()).collect();
    let more = match files.len().saturating_sub(20) {
        0 => String::new(),
        n => format!(" and {n} more"),
    };
    Ok(format!(
        "sent {}{more}: in a few seconds macOS shows the disc {NAME}, in Finder and at \
         /Volumes/{NAME}, which can only be read. Eject it there when done",
        named.join(", ")
    ))
}

#[cfg(test)]
mod tests;
