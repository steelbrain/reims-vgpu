//! Writes a disk as a restore lays one out, sparse, its main container holding one volume of a
//! few files and the other two partitions left empty: `large-disk PATH GIB`. For macOS's own
//! check of what the writer forms at a size no restore was booted at: in a guest that has the
//! file as a second disk, `sudo fsck_apfs -n /dev/rdiskNs2`, before the volume is mounted and
//! again once files were written to it and it was unmounted.

use std::fs::OpenOptions;
use std::io::{Seek as _, SeekFrom, Write as _};

use anyhow::{Context as _, Result, bail};
use reims_apfs::ondisk::apfs;
use reims_apfs::write::fsbuild::{self, Item, Kind};
use reims_apfs::write::geometry::BLOCK_SIZE;
use reims_apfs::write::{self, FORMAT_TIME, VolumeDef};
use reims_restore::gpt::Table;
use reims_restore::pipeline::check_disk;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [path, gib] = args.as_slice() else {
        bail!("usage: large-disk PATH GIB");
    };
    let size = (gib.parse::<u64>()?)
        .checked_mul(1 << 30)
        .context("no disk has that size")?;
    check_disk(size)?;
    let table = Table::layout(size)?;
    let mut disk = OpenOptions::new().write(true).create_new(true).open(path)?;
    reims_restore::sys::set_len(&disk, size)?;
    table.write(&mut disk)?;

    let item = |path: String, kind, mode| Item {
        path,
        kind,
        mode,
        uid: 0,
        gid: 0,
    };
    let mut items = vec![item("files".into(), Kind::Dir, 0o755)];
    let mut bytes = vec![Vec::new()];
    for i in 0..2000usize {
        let body: Vec<u8> = (0..(i * 997) % 20_000)
            .map(|j| (i + j * 31) as u8)
            .collect();
        let len = body.len() as u64;
        items.push(item(format!("files/{i:04}"), Kind::File { len }, 0o644));
        bytes.push(body);
    }
    let built = fsbuild::build(&items, FORMAT_TIME)?;
    let stream_items = built.stream_items.clone();
    let volume = VolumeDef::of("Large", [0x44; 16], apfs::ROLE_NONE, built);
    let part = table.main();
    let formed = write::container(
        part.len() / BLOCK_SIZE,
        [0x55; 16],
        FORMAT_TIME,
        write::key_os_version("26B131").context("a build")?,
        vec![volume],
        None,
    )?;
    for (block, b) in &formed.blocks {
        disk.seek(SeekFrom::Start(part.offset() + block * BLOCK_SIZE))?;
        disk.write_all(b)?;
    }
    for (runs, &i) in formed.stream_blocks[0].iter().zip(&stream_items) {
        let mut left = &bytes[i][..];
        for run in runs {
            let n = left
                .len()
                .min(((run.end - run.start) * BLOCK_SIZE) as usize);
            disk.seek(SeekFrom::Start(part.offset() + run.start * BLOCK_SIZE))?;
            disk.write_all(&left[..n])?;
            left = &left[n..];
        }
    }
    disk.sync_all()?;
    println!("{path}: {gib} GiB, its APFS container is partition 2");
    Ok(())
}
