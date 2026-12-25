//! An x86-64 guest's disk as macOS leaves one it has just erased as APFS: a partition table of an
//! EFI system partition and an APFS container with one empty volume, case-insensitive and of no
//! role, onto which a macOS installer installs as onto one Disk Utility erased. The EFI system
//! partition's file system is the caller's to write.
//!
//! OpenCore sees an APFS disk through Apple's own EFI driver, which the disk's container holds and
//! its superblock's jumpstart record points to. None is written here, and none need be: macOS's
//! installer adds it before its first restart. Measured with macOS 26.7.5 on a disk made here,
//! 2026-12-24: the record was empty as made and named the driver at that restart, after which the
//! installer went on from the disk.

use std::io::{Seek, SeekFrom, Write};

use anyhow::{Context, Result};
use reims_apfs::ondisk::apfs;
use reims_apfs::write::{self, VolumeDef, fsbuild, geometry::BLOCK_SIZE};
use uuid::Uuid;

use crate::gpt::{Partition, Table};

/// The sizes of a disk that can be written so: from 1 GiB to the largest whose container
/// reims-apfs forms, of 180 chunk-info blocks.
pub const SIZES: std::ops::RangeInclusive<u64> = 1 << 30..=2835 << 30;
/// The empty volume's name, a new Mac's.
pub const VOLUME: &str = "Macintosh HD";
/// The build the volume says it was made on: macOS 11.0.1's, the oldest an x86-64 guest runs, so
/// that no guest finds a disk of a macOS newer than itself.
const BUILD: &str = "20B29";

/// Writes the partition table and the APFS container of a disk of `size` bytes, one of [`SIZES`],
/// to `disk`, whose every other byte is zero, and gives the EFI system partition's place.
pub fn write<W: Write + Seek>(disk: &mut W, size: u64) -> Result<Partition> {
    let table = Table::mac(size)?;
    table.write(disk)?;
    let [efi, main] = &table.parts;
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    let t = t.context("read the clock")?.as_nanos() as u64;
    let volume = VolumeDef::of(
        VOLUME,
        *Uuid::new_v4().as_bytes(),
        apfs::ROLE_NONE,
        fsbuild::build(&[], t)?,
    );
    let formed = write::container(
        main.len() / BLOCK_SIZE,
        *Uuid::new_v4().as_bytes(),
        t,
        write::key_os_version(BUILD).context("a macOS build")?,
        vec![volume],
        None,
    )
    .context("lay out the container")?;
    for (block, bytes) in &formed.blocks {
        disk.seek(SeekFrom::Start(main.offset() + block * BLOCK_SIZE))?;
        disk.write_all(bytes)?;
    }
    Ok(efi.clone())
}
