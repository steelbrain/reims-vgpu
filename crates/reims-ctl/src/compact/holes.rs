//! The holes a plain copy filled: on a Windows host, a disk's file that is not sparse is one another
//! program copied (Explorer, a backup, a stick), as QEMU and reims-ctl make each sparse. Such a copy
//! takes the file's whole length: the ranges QEMU had freed as the guest TRIMmed them hold zeros on
//! the host's drive again, and stay there for good. The image has their clusters marked as zeros,
//! and QEMU passes on no TRIM of a cluster marked already (`discard_in_l2_slice`, its
//! block/qcow2-cluster.c); the compaction gives them back only where the file is at least twice what
//! the disk needs.
//!
//! A start marks such a file sparse and frees those ranges in it, in place, before anything opens
//! the disk (`free`). A sparse file, as every other start finds it, is left at one look at its
//! attributes: so the file is marked last looked at once, whether it had anything to free.
//!
//! **The disk reads the same at every moment**, a crash or a power cut in the middle included: what
//! is freed are clusters the image reads as zeros by its own tables, never from the file, and the
//! tables are not written, and are on the drive before the first range is freed. What such a crash
//! leaves unfreed stays, as before, the compaction's. No program can write the file from before its
//! tables are read until the last range is freed, and one that has it open to write leaves it as it
//! is: a start holds the disk against reims-ctl's own VMs alone.
//!
//! Each range takes the host's file system a moment, and a disk can hold a hundred thousand. The
//! largest go first, and a start gives them a minute (`LIMIT`): what is left then, or at a Ctrl-C,
//! which starts the VM at once, is the smallest of them, and stays the compaction's too.
//!
//! It holds for a disk the compaction could take too: the VM's own file, with no backing file, not
//! encrypted, with no external data file, not marked corrupt. One with snapshots is left alone,
//! saying so: a snapshot can read data from a cluster the disk itself reads as zeros. A file system
//! with no sparse files (exFAT) is left alone saying nothing, as every start there finds it.

use super::Info;
use serde::Deserialize;

/// The longest a start frees ranges for: its VM waits for it.
#[cfg(windows)]
const LIMIT: std::time::Duration = std::time::Duration::from_secs(60);

/// A range of the disk, as `qemu-img map --output=json` gives it.
#[derive(Debug, Deserialize)]
struct Mapped {
    length: u64,
    /// 0 where the image itself has it, not a file beneath it.
    depth: u64,
    /// It reads as zeros.
    zero: bool,
    /// It is read from the file.
    data: bool,
    /// Where in the image's file its clusters are; None where it has none.
    offset: Option<u64>,
}

/// The ranges of the image's file, each from its first byte to the one past its last, whose clusters
/// the image keeps and reads as zeros without reading them, those side by side as one, the largest
/// first.
fn unread(map: &[Mapped]) -> Vec<(u64, u64)> {
    let mut found: Vec<(u64, u64)> = (map.iter())
        .filter(|m| m.zero && !m.data && m.depth == 0 && m.length > 0)
        .filter_map(|m| m.offset.map(|at| (at, at + m.length)))
        .collect();
    found.sort_unstable();
    let mut joined: Vec<(u64, u64)> = Vec::new();
    for (from, to) in found {
        match joined.last_mut() {
            Some(last) if last.1 == from => last.1 = to,
            _ => joined.push((from, to)),
        }
    }
    joined.sort_by_key(|&(from, to)| (std::cmp::Reverse(to - from), from));
    joined
}

/// Whether the ranges [`unread`] finds in the image `info` describes are read by nothing else.
fn alone(info: &Info) -> bool {
    info.snapshots == 0 && !info.backing && !info.encrypted && !info.data_file && !info.corrupt
}

#[cfg(windows)]
pub(super) use windows::free;

#[cfg(windows)]
mod windows {
    use super::super::{Info, NOW, Until, allocated, answer, output, size, took};
    use super::{LIMIT, Mapped, alone, unread};
    use crate::vm::Vm;
    use anyhow::{Context, Result};
    use std::path::Path;
    use std::time::Instant;

    /// Gives back what the file `disk` of `vm` holds for nothing where a plain copy filled its holes
    /// (the module's doc), with the qemu-img at `img`, telling `progress` how much. A failure is
    /// told, and the disk reads as before either way. `until` ends it at the range it is on.
    pub fn free(
        vm: &Vm,
        img: &Path,
        disk: &Path,
        progress: &mut dyn FnMut(&str),
        until: &Until,
    ) {
        let own = crate::snapshot::own(vm, &vm.config.disk).is_some()
            && std::fs::symlink_metadata(disk).is_ok_and(|m| m.is_file());
        // The one look every start takes.
        if !own || !crate::copy::plain_beside_holes(disk).unwrap_or(false) {
            return;
        }
        if let Err(e) = freed(img, disk, progress, until) {
            progress(&format!(
                "the space its disk's file holds for nothing couldn't be given back: {e:#}"
            ));
        }
    }

    fn freed(
        img: &Path,
        disk: &Path,
        progress: &mut dyn FnMut(&str),
        until: &Until,
    ) -> Result<()> {
        // Kept from before the map is read until the ranges it names are freed: a program that has
        // the disk open to write could put data in one meanwhile.
        let file = crate::copy::open_to_punch(disk)?;
        let info = Info::of(&answer(img, &["info", "--output=json", "-U"], disk)?)?;
        if info.snapshots > 0 {
            progress(
                "its disk's file is a plain copy, which can hold space for what the guest deleted; \
                 it stays as it is, since the disk has snapshots",
            );
        }
        if !alone(&info) {
            return Ok(());
        }
        let map = output(img, &["map", "--output=json", "-U", "-f", "qcow2"], disk)?;
        let map: Vec<Mapped> = serde_json::from_slice(&map).context("read qemu-img map")?;
        let ranges = unread(&map);
        let sum = |of: &[(u64, u64)]| of.iter().map(|(from, to)| to - from).sum::<u64>();
        let _ctrl_c = crate::os::first_interrupt_while(until.not_now);
        if !ranges.is_empty() {
            progress(&format!(
                "its disk's file is a plain copy, which holds space for what the guest deleted: \
                 giving back up to {}, which takes a minute or so at most; the VM starts then. \
                 {NOW}",
                size(sum(&ranges))
            ));
        }
        let (before, started) = (allocated(disk)?, Instant::now());
        // The minute starts at the first range, once the copy itself is on the drive.
        let first = std::cell::OnceCell::new();
        let go = || until.go() && first.get_or_init(Instant::now).elapsed() < LIMIT;
        let done = crate::copy::punch(&file, &ranges, &go)
            .with_context(|| format!("free ranges of {}", crate::paths::tilde(disk)))?;
        if !ranges.is_empty() {
            let gave = before.saturating_sub(allocated(disk)?);
            let left = match sum(&ranges[done..]) {
                0 => String::new(),
                left => format!(", and left {} in small pieces", size(left)),
            };
            progress(&format!(
                "gave back {} in {}{left}",
                size(gave),
                took(started.elapsed())
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
