//! A disk's GUID partition table, its header's and its entries' CRC-32s checked.

use uuid::Uuid;

use crate::le::{u32_at, u64_at, uuid_at};
use crate::source::ReadAt;
use crate::{Error, Result};

/// A partition, as the table records it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Partition {
    /// The partition's slot, from 1.
    pub index: u32,
    pub type_guid: Uuid,
    pub unique_guid: Uuid,
    pub name: String,
    pub first_lba: u64,
    pub last_lba: u64,
}

impl Partition {
    /// The partition's first byte and its length in bytes, for `sector_size`-byte sectors.
    #[must_use]
    pub const fn byte_range(&self, sector_size: u64) -> (u64, u64) {
        let sectors = (self.last_lba.saturating_add(1)).saturating_sub(self.first_lba);
        (
            self.first_lba.saturating_mul(sector_size),
            sectors.saturating_mul(sector_size),
        )
    }
}

/// A read partition table.
#[derive(Clone, Debug)]
pub struct Table {
    pub sector_size: u64,
    pub disk_guid: Uuid,
    pub partitions: Vec<Partition>,
}

/// The CRC-32 a table's header and entries are checked by.
const CRC32: crc::Crc<u32> = crc::Crc::<u32>::new(&crc::CRC_32_ISO_HDLC);

/// The most bytes of entries read: a disk's table has 128 of 128 bytes, 16 KiB.
const MOST_ENTRIES: u64 = 1 << 20;

/// Read the partition table of `src`, trying 512- and then 4096-byte sectors.
///
/// # Errors
///
/// Neither sector size finds a table, or the one found does not check.
pub fn read(src: &dyn ReadAt) -> Result<Table> {
    for sector_size in [512, 4096] {
        if let Some(table) = read_with(src, sector_size, true)? {
            return Ok(table);
        }
    }
    Err(Error::Gpt("no header in the disk's second sector".into()))
}

/// Read the partition table of `src`, a disk of 512-byte sectors, checking no CRC-32 and no more
/// than 128 entries; `None` where it has none. For an image a person may have edited: a table some
/// tool left with a wrong sum still says where its partitions lie.
///
/// # Errors
///
/// The entries are of a size no table's are, or a read fails.
pub fn read_unchecked(src: &dyn ReadAt) -> Result<Option<Table>> {
    read_with(src, 512, false)
}

/// The partition table of `src`, a disk of `sector_size`-byte sectors: its primary header, in the
/// second sector, and the entries the header names, both against their CRC-32s where `check`.
/// `None` where no header is there.
fn read_with(src: &dyn ReadAt, sector_size: u64, check: bool) -> Result<Option<Table>> {
    let bad = |what: String| Err(Error::Gpt(what));
    let mut h = vec![0u8; sector_size as usize];
    src.read_exact_at(sector_size, &mut h)?;
    if &h[..8] != b"EFI PART" {
        return Ok(None);
    }
    let (len, sum) = (u32_at(&h, 12) as usize, u32_at(&h, 16));
    if check && !(92..=h.len()).contains(&len) {
        return bad(format!("a header of {len} bytes"));
    }
    h[16..20].fill(0);
    if check && CRC32.checksum(&h[..len]) != sum {
        return bad("the header does not match its CRC-32".into());
    }
    let (at, size) = (u64_at(&h, 72), u32_at(&h, 84));
    let count = u32_at(&h, 80).min(if check { u32::MAX } else { 128 });
    let bytes = u64::from(count) * u64::from(size);
    if !(128..=4096).contains(&size) || bytes > MOST_ENTRIES {
        return bad(format!("{count} entries of {size} bytes"));
    }
    let mut entries = vec![0u8; bytes as usize];
    src.read_exact_at(at.saturating_mul(sector_size), &mut entries)?;
    if check && CRC32.checksum(&entries) != u32_at(&h, 88) {
        return bad("the entries do not match their CRC-32".into());
    }
    let guid = |b: &[u8], at| Uuid::from_bytes_le(uuid_at(b, at));
    let partitions = (1u32..)
        .zip(entries.chunks_exact(size as usize))
        .filter(|(_, e)| !guid(e, 0).is_nil())
        .map(|(index, e)| Partition {
            index,
            type_guid: guid(e, 0),
            unique_guid: guid(e, 16),
            name: name(&e[56..128]),
            first_lba: u64_at(e, 32),
            last_lba: u64_at(e, 40),
        })
        .collect();
    Ok(Some(Table {
        sector_size,
        disk_guid: guid(&h, 56),
        partitions,
    }))
}

/// A partition's name: UTF-16LE, up to a NUL.
fn name(b: &[u8]) -> String {
    let units: Vec<u16> = (b.as_chunks::<2>().0.iter())
        .map(|&u| u16::from_le_bytes(u))
        .take_while(|&u| u != 0)
        .collect();
    String::from_utf16_lossy(&units)
}
