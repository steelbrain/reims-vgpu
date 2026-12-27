//! The disk's file system, FAT32: written empty for macOS to fill, then read back. A new x86-64
//! VM's EFI system partition is written empty here too ([`EFI`]).
//!
//! What a guest wrote is read as a stranger's. The disk's geometry is ours alone and a constant: a
//! boot sector that says another is refused, so no number of the guest's says where to read, or how
//! much. No cluster is read for two things, which ends every loop and bounds the whole by the
//! disk's size, and all the folders are read before the first byte of a file is.

use anyhow::{Context, Result, bail};
use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

const SECTOR: usize = 512;
pub const CLUSTER: usize = 64 * SECTOR;
/// The disk's length: a cluster less than 4 GiB, as a VM's directory can be on FAT itself, which
/// holds no file of 4 GiB.
pub const LONG: u64 = (1 << 32) - CLUSTER as u64;
const _: () = assert!(LONG <= crate::create::FAT_LARGEST);
/// The sectors before the first of the two tables, those of a table, and where the clusters start,
/// on a whole one.
const RESERVED: u64 = 64;
const TABLE: u64 = 1024;
const DATA: u64 = RESERVED + 2 * TABLE;
/// The clusters' numbers start at 2 and end before this, in the table of `TABLE` sectors.
const END: u32 = 2 + ((LONG / SECTOR as u64 - DATA) / (CLUSTER / SECTOR) as u64) as u32;
/// The root folder's first cluster.
const ROOT: u32 = 2;
/// A chain's last entry in the table, and the least that is read as one.
const LAST: u32 = 0x0fff_ffff;
const LAST_FROM: u32 = 0x0fff_fff8;
/// Of the table's second entry: the disk was put away whole.
const PUT_AWAY: u32 = 0x0800_0000;
/// The most clusters of a folder: 2 MiB, FAT's own limit.
const FOLDER: usize = (2 << 20) / CLUSTER;
/// The most files and folders of a disk, and the deepest a folder lies.
const MOST: usize = 10_000;
const DEEPEST: usize = 32;
/// How macOS keeps a symbolic link on a disk that has none: a file of this length and start.
const LINK: (u32, &[u8]) = (1067, b"XSym\n");

const BROKEN: &str = "the disk's folders are damaged";

/// How a file system lies on its disk, in sectors.
pub struct Shape {
    /// Those before it, on a disk with partitions.
    hidden: u32,
    sectors: u32,
    /// Those of a cluster.
    cluster: u8,
    /// Those before the first of the two tables, and those of a table.
    reserved: u16,
    table: u32,
}

const OUTBOX: Shape = Shape {
    hidden: 0,
    sectors: (LONG / SECTOR as u64) as u32,
    cluster: (CLUSTER / SECTOR) as u8,
    reserved: RESERVED as u16,
    table: TABLE as u32,
};

/// An EFI system partition as macOS makes one on a disk it erases: 200 MiB from sector 40.
pub const EFI: Shape = Shape {
    hidden: 40,
    sectors: reims_restore::gpt::EFI_SECTORS as u32,
    cluster: 1,
    reserved: 32,
    table: 3151,
};

impl Shape {
    /// The sector its clusters start at.
    fn data(&self) -> u32 {
        u32::from(self.reserved) + 2 * self.table
    }

    /// Its clusters, the root folder's among them.
    fn clusters(&self) -> u32 {
        (self.sectors - self.data()) / u32::from(self.cluster)
    }

    /// The first sector of a disk named `name`, whose number is `id`.
    fn boot_sector(&self, name: &str, id: u32) -> [u8; SECTOR] {
        let mut b = [0; SECTOR];
        let mut put = |at: usize, what: &[u8]| b[at..at + what.len()].copy_from_slice(what);
        put(0, b"\xeb\x58\x90REIMSCTL");
        put(11, &(SECTOR as u16).to_le_bytes());
        put(13, &[self.cluster]);
        put(14, &self.reserved.to_le_bytes());
        // Two tables, on a disk of no floppy's kind, with the tracks and heads a BIOS would name.
        put(16, &[2, 0, 0, 0, 0, 0xf8, 0, 0, 63, 0, 255, 0]);
        put(28, &self.hidden.to_le_bytes());
        put(32, &self.sectors.to_le_bytes());
        put(36, &self.table.to_le_bytes());
        put(44, &ROOT.to_le_bytes());
        // Where the free clusters' count is, and this sector's copy.
        put(48, &[1, 0, 6, 0]);
        put(64, &[0x80, 0, 0x29]);
        put(67, &id.to_le_bytes());
        put(71, format!("{name:11}").as_bytes());
        put(82, b"FAT32   ");
        put(510, &[0x55, 0xaa]);
        b
    }

    /// What an empty disk named `name` holds: a sector, and the bytes from there. The rest is
    /// zeros.
    pub fn empty(&self, name: &str, id: u32) -> Vec<(u32, Vec<u8>)> {
        let mut count = [0; SECTOR];
        count[..4].copy_from_slice(b"RRaA");
        count[484..488].copy_from_slice(b"rrAa");
        // All but the root folder's, and the next one.
        count[488..492].copy_from_slice(&(self.clusters() - 1).to_le_bytes());
        count[492..496].copy_from_slice(&3u32.to_le_bytes());
        count[508..].copy_from_slice(&[0, 0, 0x55, 0xaa]);
        let table: Vec<u8> = [LAST_FROM, LAST, LAST]
            .iter()
            .flat_map(|n| n.to_le_bytes())
            .collect();
        let mut named = [0; 32];
        named[..11].copy_from_slice(format!("{name:11}").as_bytes());
        named[11] = NAME;
        let mut all = Vec::new();
        for at in [0, 6] {
            all.push((at, self.boot_sector(name, id).to_vec()));
            all.push((at + 1, count.to_vec()));
        }
        let first = u32::from(self.reserved);
        all.push((first, table.clone()));
        all.push((first + self.table, table));
        all.push((self.data(), named.to_vec()));
        all
    }
}

/// Writes an empty disk named `name` to the new file `to`.
pub fn format(to: &mut File, name: &str, id: u32) -> std::io::Result<()> {
    // One that keeps no holes has to have the space, or says so next.
    let _ = reims_restore::sys::set_sparse(to);
    to.set_len(LONG)?;
    for (sector, what) in OUTBOX.empty(name, id) {
        to.seek(SeekFrom::Start(u64::from(sector) * SECTOR as u64))?;
        to.write_all(&what)?;
    }
    to.sync_all()
}

/// Bits of an entry's attributes: the disk's name, and a folder. All of [`LONG_NAME`] in one is a
/// part of the next entry's long name.
const NAME: u8 = 0x08;
const IS_FOLDER: u8 = 0x10;
const LONG_NAME: u8 = 0x0f;

/// An entry of a folder.
struct Entry {
    name: String,
    folder: bool,
    first: u32,
    bytes: u32,
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from(u16_at(b, at)) | u32::from(u16_at(b, at + 2)) << 16
}

/// What the parts of a long name hold of the short one they belong to.
fn sum(short: &[u8]) -> u8 {
    short
        .iter()
        .fold(0u8, |s, b| s.rotate_right(1).wrapping_add(*b))
}

/// An entry's short name, whose two halves can each be meant in small letters.
fn short_name(e: &[u8]) -> String {
    let half = |b: &[u8], small: bool| {
        // Beyond ASCII it is in a code page the disk does not name.
        let of = |b: &u8| match b {
            0..0x20 | 0x80.. => char::REPLACEMENT_CHARACTER,
            b if small => b.to_ascii_lowercase() as char,
            b => *b as char,
        };
        b.iter()
            .map(of)
            .collect::<String>()
            .trim_end_matches(' ')
            .to_string()
    };
    let (name, kind) = (
        half(&e[..8], e[12] & 8 != 0),
        half(&e[8..11], e[12] & 16 != 0),
    );
    match kind.is_empty() {
        true => name,
        false => format!("{name}.{kind}"),
    }
}

/// A long name's units as text. macOS puts the characters that FAT has not in a range of Unicode
/// that stands for none.
fn long_name(units: &[u16]) -> Result<String> {
    let units = units.split(|u| *u == 0).next().unwrap_or_default();
    if units.iter().any(|u| *u < 32) {
        bail!(BROKEN);
    }
    let of = |c: char| match c {
        '\u{f001}'..='\u{f01f}' => char::from((c as u32 - 0xf000) as u8),
        '\u{f020}'..='\u{f029}' => char::from(b"\"*:<>?\\| ."[c as usize - 0xf020]),
        c => c,
    };
    Ok(String::from_utf16_lossy(units).chars().map(of).collect())
}

/// A file or folder of the disk, whose path has names a folder of this computer can hold.
pub struct Item {
    pub path: PathBuf,
    /// A file's clusters and length; none of a folder.
    pub file: Option<(Vec<u32>, u32)>,
}

/// What is on a disk: folders before what is in them.
#[derive(Default)]
pub struct Found {
    pub items: Vec<Item>,
    /// Those left out for their names, a folder with all in it.
    pub left: Vec<String>,
    /// How many symbolic links there are, which are left out too.
    pub links: usize,
}

/// Whether macOS put `name` there for itself, in the disk's root folder where `top`.
fn of_macos(name: &str, top: bool) -> bool {
    let tops = [
        ".Trashes",
        ".fseventsd",
        ".Spotlight-V100",
        ".TemporaryItems",
        ".DocumentRevisions-V100",
    ];
    name.starts_with("._") || [".DS_Store", "Icon\r"].contains(&name) || top && tops.contains(&name)
}

/// Whether a file of this computer, one with Windows where `windows`, can be named `name`.
fn can_be_held(name: &str, windows: bool) -> bool {
    if name.contains(|c: char| c.is_control() || c == char::REPLACEMENT_CHARACTER) {
        return false;
    }
    if !windows {
        return true;
    }
    let stem = name.split('.').next().unwrap_or_default().trim_end();
    let stem = stem.to_uppercase();
    let port = (stem.strip_prefix("COM").or(stem.strip_prefix("LPT"))).and_then(|n| {
        let mut n = n.chars();
        n.next().filter(|_| n.next().is_none())
    });
    let device = ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"].contains(&stem.as_str())
        || port.is_some_and(|n| n.is_ascii_digit() || "¹²³".contains(n));
    !device
        && !name.contains(['"', '*', ':', '<', '>', '?', '\\', '|'])
        && !name.ends_with(['.', ' '])
}

/// A disk that macOS has put away, being read.
pub struct Disk<R> {
    image: R,
    table: Vec<u32>,
    /// The clusters read for something so far.
    used: Vec<bool>,
}

impl<R: Read + Seek> Disk<R> {
    /// The disk `image`; none where macOS has not put it away.
    pub fn open(mut image: R) -> Result<Option<Self>> {
        let mut boot = [0; SECTOR];
        image.read_exact(&mut boot)?;
        let ours = OUTBOX.boot_sector("", 0);
        // Its name, further on, can be changed in Finder.
        if (&boot[11..52], &boot[510..]) != (&ours[11..52], &ours[510..]) {
            bail!("the disk was erased or partitioned in macOS");
        }
        let mut table = vec![0; TABLE as usize * SECTOR];
        image.seek(SeekFrom::Start(RESERVED * SECTOR as u64))?;
        image.read_exact(&mut table)?;
        let table: Vec<_> = (table.as_chunks::<4>().0.iter().take(END as usize))
            .map(|b| u32::from_le_bytes(*b) & LAST)
            .collect();
        Ok((table[1] & PUT_AWAY != 0).then(|| Disk {
            image,
            used: vec![false; table.len()],
            table,
        }))
    }

    /// The chain of clusters from `first`, at most `most`.
    fn chain(&mut self, first: u32, most: usize) -> Result<Vec<u32>> {
        let (mut at, mut all) = (first, Vec::new());
        while at < LAST_FROM || all.is_empty() {
            if !(ROOT..END).contains(&at) || self.used[at as usize] || all.len() == most {
                bail!(BROKEN);
            }
            self.used[at as usize] = true;
            all.push(at);
            at = self.table[at as usize];
        }
        Ok(all)
    }

    /// Reads the start of the cluster `at` into `to`.
    fn cluster(&mut self, at: u32, to: &mut [u8]) -> Result<()> {
        let start = DATA * SECTOR as u64 + u64::from(at - ROOT) * CLUSTER as u64;
        self.image.seek(SeekFrom::Start(start))?;
        Ok(self.image.read_exact(to)?)
    }

    /// The entries of the folder from the cluster `first`.
    fn folder(&mut self, first: u32) -> Result<Vec<Entry>> {
        let (mut entries, mut some) = (Vec::new(), vec![0; CLUSTER]);
        // A long name's parts so far: the number of the next, which count down, its sum and units.
        let mut long: Option<(u8, u8, Vec<u16>)> = None;
        for at in self.chain(first, FOLDER)? {
            self.cluster(at, &mut some)?;
            for e in some.as_chunks::<32>().0 {
                match e[0] {
                    0 => return Ok(entries),
                    0xe5 => {
                        long = None;
                        continue;
                    }
                    _ => {}
                }
                if e[11] & 0x3f == LONG_NAME {
                    let n = e[0] & 0x3f;
                    if e[0] & 0x40 != 0 {
                        long = Some((n, e[13], Vec::new()));
                    }
                    match &mut long {
                        Some((next, of, units))
                            if *next == n && n > 0 && n <= 20 && *of == e[13] =>
                        {
                            let part = [1..11, 14..26, 28..32].into_iter().flatten().step_by(2);
                            units.splice(0..0, part.map(|i| u16_at(e, i)));
                            *next -= 1;
                        }
                        _ => bail!(BROKEN),
                    }
                    continue;
                }
                let name = match long.take() {
                    None => short_name(e),
                    Some((0, of, units)) if of == sum(&e[..11]) => long_name(&units)?,
                    Some(_) => bail!(BROKEN),
                };
                // The disk's name, and a folder's entries of itself and the one it is in.
                if e[11] & NAME != 0 || e[..11] == *b".          " || e[..11] == *b"..         " {
                    continue;
                }
                entries.push(Entry {
                    name,
                    folder: e[11] & IS_FOLDER != 0,
                    first: u32::from(u16_at(e, 20)) << 16 | u32::from(u16_at(e, 26)),
                    bytes: u32_at(e, 28),
                });
            }
        }
        Ok(entries)
    }

    /// Reads all of the disk's folders, for a computer with Windows where `windows`. An error where
    /// they are none that macOS writes: such a disk was damaged, or made to deceive.
    pub fn list(&mut self, windows: bool, cut: &dyn Fn() -> bool) -> Result<Found> {
        let mut found = Found::default();
        let mut names = HashSet::new();
        let mut next = vec![(PathBuf::new(), ROOT, 0)];
        while let Some((path, first, deep)) = next.pop() {
            if cut() {
                bail!("cancelled");
            }
            for e in self.folder(first)? {
                if of_macos(&e.name, deep == 0) {
                    continue;
                }
                if e.name.is_empty() || e.name.contains('/') || e.name == "." || e.name == ".." {
                    bail!(
                        "the disk has a file named {:?}, which macOS makes none of",
                        e.name
                    );
                }
                let path = path.join(&e.name);
                let shown = path.display().to_string();
                if !can_be_held(&e.name, windows) || !names.insert(shown.to_lowercase()) {
                    found.left.push(shown);
                    continue;
                }
                if deep == DEEPEST || found.items.len() == MOST {
                    bail!(
                        "it holds more than {MOST} files and folders, or some more than {DEEPEST} \
                         folders deep: put them in a zip in macOS, and copy that"
                    );
                }
                let file = match e.folder {
                    true => {
                        next.push((path.clone(), e.first, deep + 1));
                        None
                    }
                    false if e.bytes == 0 => Some((Vec::new(), 0)),
                    false => {
                        let at = self.chain(e.first, self.table.len())?;
                        if at.len() != (e.bytes as usize).div_ceil(CLUSTER) {
                            bail!("{BROKEN}: {shown} is not as long as it says");
                        }
                        let mut start = [0; LINK.1.len()];
                        if e.bytes == LINK.0 {
                            self.cluster(at[0], &mut start)?;
                        }
                        if start == *LINK.1 {
                            found.links += 1;
                            continue;
                        }
                        Some((at, e.bytes))
                    }
                };
                found.items.push(Item { path, file });
            }
        }
        Ok(found)
    }

    /// Writes the file of `bytes` in the clusters `at` to `to`.
    pub fn copy(
        &mut self,
        at: &[u32],
        bytes: u32,
        to: &mut File,
        cut: &dyn Fn() -> bool,
    ) -> Result<()> {
        let (mut some, mut left) = (vec![0; CLUSTER], bytes as usize);
        for at in at {
            if cut() {
                bail!("cancelled");
            }
            let n = left.min(CLUSTER);
            self.cluster(*at, &mut some[..n]).context("read the disk")?;
            to.write_all(&some[..n])?;
            left -= n;
        }
        Ok(())
    }
}
