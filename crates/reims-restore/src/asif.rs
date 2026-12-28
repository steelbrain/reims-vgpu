//! ASIF, Apple's sparse disk image, which macOS 26 and later make and which UTM gives a new VM
//! there: its disk, read at offsets. Apple documents no such format. What is here was measured on
//! images that macOS 27.0's `diskutil` made and that were written through their device, read back
//! and compared, 4 GB, 200 GB and 3 TB long **\[measured\]**.
//!
//! All numbers are big-endian. The file is made of chunks of 1 MiB, and so is the disk. The header,
//! `shdw` and what follows in its 512 bytes, says where two directories are: the one with the higher
//! version is the one in use, the other what was before its last change. A directory's entries are
//! the chunks of the tables, or 0 for none. Each table maps the next 63 groups of 2,048 chunks of
//! the disk: after each group's entries comes one of the chunk that holds their bitmaps, of two bits
//! a sector.
//!
//! An entry's two highest bits say what its chunk of the disk is, and its low 55 bits which chunk
//! of the file holds it. A sector never written, or written with zeros, is read as zeros, whatever
//! the file holds in its place.
//!
//! What was not measured is refused, not guessed at: another version, chunk or sector size, a flag,
//! and an entry or a sector of a kind not known.

use std::io;

use anyhow::{Context, Result, ensure};
use reims_apfs::source::ReadAt;

/// What an ASIF image begins with.
pub const MAGIC: [u8; 4] = *b"shdw";

const HEADER: usize = 0x200;
const CHUNK: u64 = 1 << 20;
const SECTOR: u64 = 512;
/// The chunks one bitmap chunk is for, and the groups of them in a table.
const GROUP: u64 = CHUNK / BITMAP as u64;
const GROUPS: u64 = CHUNK / 8 / (GROUP + 1);
/// The bytes of a chunk's bitmap.
const BITMAP: usize = (CHUNK / SECTOR / 4) as usize;
/// The bytes from the first directory to the second, which each has at most.
const DIRECTORY: u64 = 0x41200;
/// The largest disk read here, whose tables take 65 MiB of memory.
const MOST: u64 = 8 << 40;

/// Where a chunk of the disk is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    /// It reads as zeros.
    Zeros,
    /// In this chunk of the file.
    Whole(u64),
    /// In this chunk of the file, but for the sectors that its bitmap, at this byte of the file,
    /// says are zeros.
    Partly(u64, u64),
}

/// The disk in an ASIF image.
pub struct Asif<T> {
    file: T,
    len: u64,
    /// The tables of the disk's chunks, in its order; `None` for one of zeros alone.
    tables: Vec<Option<Vec<u64>>>,
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    b[at..].first_chunk().map_or(0, |b| u32::from_be_bytes(*b))
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    b[at..].first_chunk().map_or(0, |b| u64::from_be_bytes(*b))
}

/// The byte of the file at which its chunk that `entry` names begins, where nothing but the number
/// is in the entry's low 62 bits.
fn chunk(entry: u64) -> Option<u64> {
    let number = entry & ((1 << 62) - 1);
    (number != 0 && number < 1 << 43).then(|| number * CHUNK)
}

impl<T: ReadAt> Asif<T> {
    /// The disk in the image `file`.
    ///
    /// # Errors
    ///
    /// It is no ASIF image, or of a kind not known here.
    pub fn open(file: T) -> Result<Self> {
        let other = "it is in a form of Apple's ASIF format not known here";
        let mut h = [0; HEADER];
        (file.read_exact_at(0, &mut h)).context("its header can't be read")?;
        ensure!(h[..4] == MAGIC, "it is no ASIF image");
        // The version, the header's length, the flags, the chunk's and the sector's size, and a
        // number that is 0 and one that is -1 in every image measured.
        let known = [
            (4, 1),
            (8, HEADER as u32),
            (12, 0),
            (0x40, CHUNK as u32),
            (0x44, (SECTOR as u32) << 16),
            (0x48, 0),
            (0x4c, u32::MAX),
        ];
        ensure!(known.iter().all(|&(at, is)| u32_at(&h, at) == is), other);
        let len = u64_at(&h, 0x30).checked_mul(SECTOR).context(other)?;
        ensure!(len <= MOST, "its disk is larger than {} TiB", MOST >> 40);

        let per_table = GROUP * GROUPS;
        let tables = len.div_ceil(CHUNK).div_ceil(per_table);
        let mut directory = vec![0; 8 + 8 * tables as usize];
        ensure!(directory.len() as u64 <= DIRECTORY, other);
        let mut newest = Vec::new();
        for at in [0x10, 0x18] {
            (file.read_exact_at(u64_at(&h, at), &mut directory))
                .context("its directory can't be read")?;
            if newest.is_empty() || u64_at(&directory, 0) > u64_at(&newest, 0) {
                newest.clone_from(&directory);
            }
        }
        let table = |entry: &[u8]| {
            let entry = u64_at(entry, 0);
            if entry == 0 {
                return Ok(None);
            }
            let at = (chunk(entry).filter(|_| entry >> 62 == 0)).context(other)?;
            let mut b = vec![0; CHUNK as usize];
            (file.read_exact_at(at, &mut b)).context("its tables can't be read")?;
            let entries = b.as_chunks::<8>().0.iter();
            Ok(Some(entries.map(|e| u64::from_be_bytes(*e)).collect()))
        };
        let tables = (newest[8..].chunks(8).map(table)).collect::<Result<_>>()?;
        let image = Asif { file, len, tables };
        for n in 0..len.div_ceil(CHUNK) {
            image.place(n).context(other)?;
        }
        Ok(image)
    }

    /// Where the disk's chunk `n` is.
    fn place(&self, n: u64) -> io::Result<Place> {
        let unknown = || io::Error::new(io::ErrorKind::InvalidData, "an unknown kind of entry");
        let per_table = GROUP * GROUPS;
        let Some(Some(table)) = self.tables.get((n / per_table) as usize) else {
            return Ok(Place::Zeros);
        };
        let (group, in_group) = (n % per_table / GROUP, n % GROUP);
        let first = (group * (GROUP + 1)) as usize;
        let entry = table[first + in_group as usize];
        let at = || chunk(entry).ok_or_else(unknown);
        Ok(match entry >> 62 {
            0 | 2 if entry << 2 == 0 => Place::Zeros,
            1 => Place::Whole(at()?),
            3 => {
                let bitmaps = chunk(table[first + GROUP as usize]).ok_or_else(unknown)?;
                Place::Partly(at()?, bitmaps + in_group * BITMAP as u64)
            }
            _ => return Err(unknown()),
        })
    }

    /// The ranges of the disk that may hold something else than zeros, each its first byte and the
    /// one past its last.
    ///
    /// # Errors
    ///
    /// None once the image was opened.
    pub fn ranges(&self) -> io::Result<Vec<(u64, u64)>> {
        let mut out: Vec<(u64, u64)> = Vec::new();
        for n in 0..self.len.div_ceil(CHUNK) {
            if self.place(n)? == Place::Zeros {
                continue;
            }
            let (from, to) = (n * CHUNK, ((n + 1) * CHUNK).min(self.len));
            match out.last_mut() {
                Some((_, end)) if *end == from => *end = to,
                _ => out.push((from, to)),
            }
        }
        Ok(out)
    }
}

impl<T: ReadAt> ReadAt for Asif<T> {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        let in_chunk = offset % CHUNK;
        let most = (self.len.saturating_sub(offset)).min(CHUNK - in_chunk);
        let n = usize::try_from(most).map_or(buf.len(), |m| m.min(buf.len()));
        let buf = &mut buf[..n];
        if n == 0 {
            return Ok(0);
        }
        let (at, bitmap) = match self.place(offset / CHUNK)? {
            Place::Zeros => {
                buf.fill(0);
                return Ok(n);
            }
            Place::Whole(at) => (at, None),
            Place::Partly(at, bitmap) => (at, Some(bitmap)),
        };
        let Some(bitmap) = bitmap else {
            self.file.read_exact_at(at + in_chunk, buf)?;
            return Ok(n);
        };
        // The file may end after the last sector written in its last chunk.
        let there = self.file.len().saturating_sub(at + in_chunk);
        let there = usize::try_from(there).map_or(n, |t| t.min(n));
        self.file.read_exact_at(at + in_chunk, &mut buf[..there])?;
        let mut bits = [0; BITMAP];
        self.file.read_exact_at(bitmap, &mut bits)?;
        // Each sector's part of `buf`: the first may begin within it.
        let mut done = 0;
        while done < n {
            let at = in_chunk + done as u64;
            let sector = (at / SECTOR) as usize;
            let part = ((SECTOR - at % SECTOR) as usize).min(n - done);
            match bits[sector / 4] >> (sector % 4 * 2) & 3 {
                1 if done + part <= there => {}
                1 => return Err(io::ErrorKind::UnexpectedEof.into()),
                0 | 2 => buf[done..done + part].fill(0),
                _ => {
                    let e = "an unknown kind of sector";
                    return Err(io::Error::new(io::ErrorKind::InvalidData, e));
                }
            }
            done += part;
        }
        Ok(n)
    }

    fn len(&self) -> u64 {
        self.len
    }
}

/// Images of the tests' own.
#[cfg(any(test, feature = "testkit"))]
pub mod testkit {
    use super::*;
    use std::fs::File;
    use std::path::Path;

    /// Writes the disk `disk` as the ASIF image `to`, with something else than zeros where the
    /// image has none of the disk's sectors, and an older directory that says other things. The
    /// parts of the disk in `data`, each its first byte and the one past its last, are all that
    /// isn't zeros.
    pub fn write(disk: &dyn ReadAt, data: &[(u64, u64)], to: &Path) {
        let file = File::create(to).unwrap();
        let put = |at: u64, b: &[u8]| {
            reims_apfs::file_at::FileAt::write_all_at(&file, b, at).unwrap();
        };
        let mut header = vec![0; HEADER];
        header[..4].copy_from_slice(&MAGIC);
        let numbers = [
            (4, 1),
            (8, HEADER as u32),
            (0x40, CHUNK as u32),
            (0x44, 0x0200_0000),
            (0x4c, u32::MAX),
        ];
        for (at, n) in numbers {
            header[at..at + 4].copy_from_slice(&n.to_be_bytes());
        }
        let [first, second] = [HEADER as u64, HEADER as u64 + DIRECTORY];
        let sectors = disk.len() / SECTOR;
        for (at, n) in [(0x10, first), (0x18, second), (0x30, sectors), (0x38, MOST)] {
            header[at..at + 8].copy_from_slice(&n.to_be_bytes());
        }
        put(0, &header);
        put(first, &[7u64.to_be_bytes(), 1u64.to_be_bytes()].concat());

        let per_table = GROUP * GROUPS;
        // The file's next chunk, after the header's and the directories'.
        let mut next = 1;
        let mut take = || {
            next += 1;
            next - 1
        };
        let mut chunks: Vec<u64> = (data.iter())
            .flat_map(|(from, to)| from / CHUNK..to.div_ceil(CHUNK))
            .collect();
        chunks.dedup();
        let count = disk.len().div_ceil(CHUNK);
        let mut directory = vec![0; 1 + count.div_ceil(per_table) as usize];
        directory[0] = 8;
        for (t, entry) in directory[1..].iter_mut().enumerate() {
            let first = t as u64 * per_table;
            let mine: Vec<u64> = (chunks.iter().copied())
                .filter(|n| (first..first + per_table).contains(n))
                .collect();
            if mine.is_empty() {
                continue;
            }
            *entry = take();
            // Chunks of zeros are never written, and written with zeros, by turns.
            let mut table: Vec<u64> = (0..CHUNK / 8).map(|n| (n % 2) << 63).collect();
            for g in 0..GROUPS {
                table[(g * (GROUP + 1) + GROUP) as usize] = 0;
            }
            for n in mine {
                let (group, in_group) = ((n - first) / GROUP, (n - first) % GROUP);
                let at = (group * (GROUP + 1)) as usize;
                let len = CHUNK.min(disk.len() - n * CHUNK) as usize;
                let mut b = vec![0; len];
                disk.read_exact_at(n * CHUNK, &mut b).unwrap();
                let mut bitmap = [0; BITMAP];
                let mut whole = len as u64 == CHUNK;
                let mut last = 0;
                for (s, sector) in b.chunks_mut(SECTOR as usize).enumerate() {
                    let zeros = sector.iter().all(|b| *b == 0);
                    let kind = if zeros { s % 2 * 2 } else { 1 };
                    bitmap[s / 4] |= (kind as u8) << (s % 4 * 2);
                    if zeros {
                        whole = false;
                        sector.fill(0xa5);
                    } else {
                        last = (s + 1) * SECTOR as usize;
                    }
                }
                if table[at + GROUP as usize] == 0 {
                    table[at + GROUP as usize] = take();
                }
                let to = take();
                table[at + in_group as usize] = to | if whole { 1 } else { 3 } << 62;
                put(to * CHUNK, &b[..last]);
                let bitmaps = table[at + GROUP as usize] * CHUNK;
                put(bitmaps + in_group * BITMAP as u64, &bitmap);
            }
            let table: Vec<u8> = table.iter().flat_map(|e| e.to_be_bytes()).collect();
            put(*entry * CHUNK, &table);
        }
        let directory: Vec<u8> = directory.iter().flat_map(|e| e.to_be_bytes()).collect();
        put(second, &directory);
    }
}

#[cfg(test)]
mod tests {
    use super::testkit::write;
    use super::*;
    use std::fs::File;
    use std::path::PathBuf;

    /// A path for an image, removed when the test ends.
    struct Image(PathBuf);

    impl Image {
        fn new() -> Self {
            let name = format!("reims-restore-asif-{}", uuid::Uuid::new_v4());
            Image(std::env::temp_dir().join(name))
        }

        fn open(&self) -> Result<Asif<File>> {
            Asif::open(File::open(&self.0).unwrap())
        }

        /// The error of opening it with `b` at `at`, which then is as it was.
        fn refused(&self, at: u64, b: &[u8]) -> String {
            let mut was = vec![0; b.len()];
            File::open(&self.0)
                .unwrap()
                .read_exact_at(at, &mut was)
                .unwrap();
            crate::pipeline::testkit::write_at(&self.0, at, b);
            let e = self.open().map(|_| ()).unwrap_err();
            crate::pipeline::testkit::write_at(&self.0, at, &was);
            format!("{e:#}")
        }
    }

    impl Drop for Image {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// Bytes of no pattern a mistake in the place of one would keep.
    fn noise(len: usize, seed: u64) -> Vec<u8> {
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (x >> 56) as u8 | 1
        };
        (0..len).map(|_| next()).collect()
    }

    /// A disk that is zeros but for the parts written.
    struct Sparse(u64, Vec<(u64, Vec<u8>)>);

    impl ReadAt for Sparse {
        fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
            let n = buf.len().min(self.0.saturating_sub(offset) as usize);
            buf[..n].fill(0);
            for (at, b) in &self.1 {
                let from = offset.max(*at);
                let to = (offset + n as u64).min(at + b.len() as u64);
                if from < to {
                    buf[(from - offset) as usize..(to - offset) as usize]
                        .copy_from_slice(&b[(from - at) as usize..(to - at) as usize]);
                }
            }
            Ok(n)
        }
        fn len(&self) -> u64 {
            self.0
        }
    }

    impl Sparse {
        fn data(&self) -> Vec<(u64, u64)> {
            let part = |(at, b): &(u64, Vec<u8>)| (*at, at + b.len() as u64);
            self.1.iter().map(part).collect()
        }
    }

    /// The disk reads as it was written, in whole chunks and in single sectors, across chunks,
    /// groups and tables, up to an end within a chunk; and what was never written, or with zeros,
    /// reads as zeros, though the file holds something else there.
    #[test]
    fn an_image_reads_as_the_disk_written_to_it() {
        let table = GROUP * GROUPS * CHUNK;
        let len = 2 * table + 3 * CHUNK + 5 * SECTOR;
        let disk = Sparse(
            len,
            vec![
                (0, noise(512, 1)),
                (3 * CHUNK, noise(CHUNK as usize, 2)),
                (6 * CHUNK - 512, noise(1536, 3)),
                (GROUP * CHUNK - 1024, noise(2048, 4)),
                (table - 512, noise(1024, 5)),
                (len - 1024, noise(1024, 6)),
            ],
        );
        let image = Image::new();
        write(&disk, &disk.data(), &image.0);
        let read = image.open().unwrap();
        assert_eq!(read.len(), len);
        let ranges = read.ranges().unwrap();
        let chunk = |n: u64| n * CHUNK;
        assert_eq!(
            ranges,
            [
                (0, chunk(1)),
                (chunk(3), chunk(4)),
                (chunk(5), chunk(7)),
                (chunk(GROUP - 1), chunk(GROUP + 1)),
                (table - CHUNK, table + CHUNK),
                (2 * table + chunk(3), len),
            ]
        );
        let both = |at: u64, n: usize| {
            let (mut a, mut b) = (vec![1; n], vec![2; n]);
            read.read_exact_at(at, &mut a).unwrap();
            disk.read_exact_at(at, &mut b).unwrap();
            assert!(a == b, "{n} bytes at {at}");
        };
        for (from, to) in ranges {
            let from = from.saturating_sub(CHUNK);
            both(from, ((to + CHUNK).min(len) - from) as usize);
        }
        for (at, b) in &disk.1 {
            for off in [0, 1, 511, 513] {
                both(at + off, b.len().saturating_sub(off as usize));
            }
        }
        both(2 * table, CHUNK as usize);
        assert_eq!(read.read_at(len, &mut [0]).unwrap(), 0);
        assert!(read.read_exact_at(len - 1, &mut [0; 2]).is_err());
    }

    /// An image cut short is an error where its disk is read, not zeros.
    #[test]
    fn an_image_cut_short_is_an_error() {
        let disk = Sparse(8 * CHUNK, vec![(CHUNK, noise(4096, 7))]);
        let image = Image::new();
        write(&disk, &disk.data(), &image.0);
        let file = File::options().write(true).open(&image.0).unwrap();
        let len = file.metadata().unwrap().len();
        crate::sys::set_len(&file, len - 512).unwrap();
        let read = image.open().unwrap();
        read.read_exact_at(CHUNK, &mut [0; 4096 - 512]).unwrap();
        assert!(read.read_exact_at(CHUNK, &mut [0; 4096]).is_err());
        crate::sys::set_len(&file, 2 * CHUNK - 1).unwrap();
        assert!(image.open().is_err());
    }

    /// Each number of the header, and each kind of an entry or a sector, that was not measured is
    /// refused.
    #[test]
    fn a_form_not_measured_is_refused() {
        let disk = Sparse(8 * CHUNK, vec![(CHUNK, noise(4096, 8))]);
        let image = Image::new();
        write(&disk, &disk.data(), &image.0);
        assert!(image.refused(0, b"QFI").contains("no ASIF image"));
        for at in [7, 10, 15, 0x41, 0x44, 0x47, 0x4b, 0x4c] {
            let said = image.refused(at, &[0x55]);
            assert!(said.contains("not known here"), "{at:#x}: {said}");
        }
        assert!(image.refused(0x32, &[1]).contains("larger than 8 TiB"));
        // The table's chunk, the disk's second chunk in it, and the chunk of its bitmaps.
        let table = CHUNK;
        let directory = HEADER as u64 + DIRECTORY;
        let entries = [
            (directory + 8, 0x80),
            (table + 8, 0xc1),
            (table + 8, 0x41),
            (table + 16, 0xc0),
            (table + 24, 0x01),
        ];
        for (at, b) in entries {
            let said = image.refused(at, &[b]);
            assert!(said.contains("not known here"), "{at:#x}: {said}");
        }
        crate::pipeline::testkit::write_at(&image.0, 2 * CHUNK + BITMAP as u64, &[0xff]);
        assert!(
            image
                .open()
                .unwrap()
                .read_exact_at(CHUNK, &mut [0; 512])
                .is_err()
        );
    }
}
