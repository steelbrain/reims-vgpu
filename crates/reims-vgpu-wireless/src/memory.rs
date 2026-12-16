//! The chip's RAM, as BAR 2 shows it: BAR 2's offset is the ARM core's address, and the RAM sits
//! at [`RAM_BASE`], [`RAM_SIZE`] bytes in [`BANK_COUNT`] banks of [`BANK_SIZE`].
//!
//! The driver downloads its firmware image and the chip's settings into the RAM while the ARM
//! core is halted. The device keeps none of those bytes: a write is counted by the byte ranges it
//! covers ([`Download`]), and its bytes are dropped. Two things are kept, since the protocol reads
//! them back:
//! - RAM's last word, which the driver writes before it releases the ARM core and then watches:
//!   the firmware, once up, writes its shared structure's address there, and into the word the
//!   driver's download ended at, where that is short of RAM's end; a halt forgets that second
//!   word, as it forgets the area, so at most two words are kept;
//! - once the firmware is up, the firmware's own area ([`AREA_BASE`], [`AREA_SIZE`]), where the
//!   device lays out the shared structure and the rings' descriptors and indices
//!   ([`crate::rings`]), which the driver reads and writes from then on.
//!
//! A read of anything else answers zero, and is counted: a driver that read back its download
//! would show here.

use std::collections::BTreeMap;

/// Where the RAM starts in the ARM core's address space, which is BAR 2's.
pub const RAM_BASE: u32 = 0x16_0000;
/// How many RAM banks the ARM core has.
pub const BANK_COUNT: u32 = 7;
/// Each bank's size.
pub const BANK_SIZE: u32 = 0x4_0000;
/// The RAM's size.
pub const RAM_SIZE: u32 = BANK_COUNT * BANK_SIZE;
/// Where the RAM ends.
pub const RAM_END: u32 = RAM_BASE + RAM_SIZE;
/// RAM's last word.
pub const LAST_WORD: u32 = RAM_END - 4;
/// Where the firmware's own area starts.
pub const AREA_BASE: u32 = RAM_BASE + 0x1_0000;
/// The firmware's own area's size.
pub const AREA_SIZE: u32 = 0x1000;

/// How many separate byte ranges a download record tells apart; past them, a write joins the
/// last range.
const MAX_RANGES: usize = 64;

/// The byte ranges written while the ARM core was halted, and how many bytes in all.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Download {
    /// Merged `[start, end)` ranges, by start.
    pub ranges: Vec<(u32, u32)>,
    /// Every byte written, rewrites included.
    pub bytes: u64,
}

impl Download {
    fn add(&mut self, start: u32, len: u32) {
        let end = start.saturating_add(len);
        self.bytes = self.bytes.saturating_add(u64::from(len));
        let mut merged = (start, end);
        let mut kept = Vec::with_capacity(self.ranges.len() + 1);
        for &(s, e) in &self.ranges {
            if e < merged.0 || s > merged.1 {
                kept.push((s, e));
            } else {
                merged = (merged.0.min(s), merged.1.max(e));
            }
        }
        kept.push(merged);
        kept.sort_unstable();
        if kept.len() > MAX_RANGES {
            let tail = kept.split_off(MAX_RANGES - 1);
            let start = tail.first().map_or(0, |r| r.0);
            let end = tail.iter().map(|r| r.1).max().unwrap_or(0);
            kept.push((start, end));
        }
        self.ranges = kept;
    }

    /// The highest byte written, plus one; 0 for none.
    pub fn top(&self) -> u32 {
        self.ranges.iter().map(|r| r.1).max().unwrap_or(0)
    }

    /// The ranges as `offset+length` items, for the log.
    pub fn describe(&self) -> String {
        let parts: Vec<String> = self
            .ranges
            .iter()
            .map(|(s, e)| format!("0x{s:06x}+{}", e - s))
            .collect();
        parts.join(", ")
    }
}

/// The RAM's kept parts and the counts of the rest.
#[derive(Debug, Default)]
pub struct Memory {
    /// The firmware's area, once the firmware is up.
    area: Option<Vec<u8>>,
    /// Words kept outside the area, by address: RAM's last word, and the word the firmware wrote
    /// its shared structure's address into at its last start, until the next halt.
    words: BTreeMap<u32, u32>,
    download: Download,
    /// Reads of bytes the device dropped, and the first one's address.
    pub dropped_reads: u64,
    /// The address of the first read of a dropped byte.
    pub first_dropped_read: Option<u32>,
    /// Writes outside the area once the firmware is up.
    pub late_writes: u64,
}

impl Memory {
    /// Whether the firmware's area is laid out.
    pub fn area_live(&self) -> bool {
        self.area.is_some()
    }

    /// The download so far.
    pub fn download(&self) -> &Download {
        &self.download
    }

    /// A write of `data` at BAR 2 offset `addr`.
    pub fn write(&mut self, addr: u32, data: &[u8]) {
        let len = u32::try_from(data.len()).unwrap_or(u32::MAX);
        if let Some(at) = self.area_offset(addr, len) {
            if let Some(area) = self.area.as_mut() {
                crate::bytes::put(area, at, data);
            }
            return;
        }
        for (i, b) in data.iter().enumerate() {
            let a = addr.wrapping_add(u32::try_from(i).unwrap_or(0));
            let word = a & !3;
            if word == LAST_WORD || self.words.contains_key(&word) {
                let w = self.words.entry(word).or_insert(0);
                let shift = (a & 3) * 8;
                *w = (*w & !(0xff << shift)) | (u32::from(*b) << shift);
            }
        }
        if self.area.is_some() {
            self.late_writes = self.late_writes.saturating_add(1);
        } else {
            self.download.add(addr, len);
        }
    }

    /// A read of `size` bytes (1 to 8) at BAR 2 offset `addr`, little-endian.
    pub fn read(&mut self, addr: u32, size: u32) -> u64 {
        if let Some(at) = self.area_offset(addr, size)
            && let Some(area) = self.area.as_ref()
        {
            let bytes = crate::bytes::u64_at(area, at);
            return truncate(bytes, size);
        }
        let mut out = 0u64;
        let mut dropped = false;
        for i in 0..size.min(8) {
            let a = addr.wrapping_add(i);
            match self.words.get(&(a & !3)) {
                Some(w) => out |= u64::from((w >> ((a & 3) * 8)) & 0xff) << (i * 8),
                None => dropped = true,
            }
        }
        if dropped {
            self.dropped_reads = self.dropped_reads.saturating_add(1);
            self.first_dropped_read.get_or_insert(addr);
        }
        out
    }

    /// The firmware comes up: the download record ends (returned), and the area is laid out
    /// zeroed for [`crate::rings`] to fill.
    pub fn firmware_up(&mut self) -> Download {
        self.area = Some(vec![0; usize::try_from(AREA_SIZE).unwrap_or(0)]);
        std::mem::take(&mut self.download)
    }

    /// The firmware stops (the ARM core halted): its area goes, and so does every word it wrote
    /// outside it but RAM's last word, which reads as the driver or firmware last wrote it; a new
    /// download record begins.
    pub fn firmware_down(&mut self) {
        self.area = None;
        self.words.retain(|&addr, _| addr == LAST_WORD);
        self.download = Download::default();
    }

    /// Writes `value` at the kept word `addr` (outside the area).
    pub fn keep_word(&mut self, addr: u32, value: u32) {
        self.words.insert(addr & !3, value);
    }

    /// The area's bytes `[addr, addr + len)`, zero where the area does not reach.
    pub fn area_bytes(&self, addr: u32, len: usize) -> Vec<u8> {
        let mut out = vec![0; len];
        if let (Some(area), Some(at)) = (self.area.as_ref(), addr.checked_sub(AREA_BASE)) {
            let at = usize::try_from(at).unwrap_or(usize::MAX);
            for (i, o) in out.iter_mut().enumerate() {
                if let Some(v) = at.checked_add(i).and_then(|k| area.get(k)) {
                    *o = *v;
                }
            }
        }
        out
    }

    /// The little-endian `u16` at area address `addr`.
    pub fn area_u16(&self, addr: u32) -> u16 {
        crate::bytes::u16_at(&self.area_bytes(addr, 2), 0)
    }

    /// The little-endian `u32` at area address `addr`.
    pub fn area_u32(&self, addr: u32) -> u32 {
        crate::bytes::u32_at(&self.area_bytes(addr, 4), 0)
    }

    /// The little-endian `u64` at area address `addr`.
    pub fn area_u64(&self, addr: u32) -> u64 {
        crate::bytes::u64_at(&self.area_bytes(addr, 8), 0)
    }

    /// Writes `data` at area address `addr`, the bytes the area holds.
    pub fn area_put(&mut self, addr: u32, data: &[u8]) {
        if let (Some(area), Some(at)) = (self.area.as_mut(), addr.checked_sub(AREA_BASE)) {
            crate::bytes::put(area, usize::try_from(at).unwrap_or(usize::MAX), data);
        }
    }

    /// The offset into the area of `[addr, addr + len)`, where the area is live and holds it all.
    fn area_offset(&self, addr: u32, len: u32) -> Option<usize> {
        self.area.as_ref()?;
        let at = addr.checked_sub(AREA_BASE)?;
        (at.checked_add(len)? <= AREA_SIZE).then(|| usize::try_from(at).ok())?
    }
}

/// `v`'s low `size` bytes.
fn truncate(v: u64, size: u32) -> u64 {
    match size {
        1 => v & 0xff,
        2 => v & 0xffff,
        4 => v & 0xffff_ffff,
        _ => v,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A download keeps no bytes but RAM's last word, and records its ranges and size
    #[test]
    fn download_is_counted_not_kept() {
        let mut m = Memory::default();
        m.write(RAM_BASE, &[0xaa; 64]);
        m.write(RAM_BASE + 64, &[0xbb; 64]);
        m.write(RAM_END - 8, &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(m.read(RAM_BASE, 4), 0);
        assert_eq!(m.dropped_reads, 1);
        assert_eq!(m.first_dropped_read, Some(RAM_BASE));
        assert_eq!(m.read(LAST_WORD, 4), 0x0807_0605);
        assert_eq!(m.dropped_reads, 1);
        let d = m.firmware_up();
        assert_eq!(
            d.ranges,
            vec![(RAM_BASE, RAM_BASE + 128), (RAM_END - 8, RAM_END)]
        );
        assert_eq!(d.bytes, 136);
        assert_eq!(d.top(), RAM_END);
        assert_eq!(d.describe(), "0x160000+128, 0x31fff8+8");
    }

    /// Once up, the area holds what is written into it; writes elsewhere are counted and dropped
    #[test]
    fn area_keeps_writes_once_up() {
        let mut m = Memory::default();
        m.write(AREA_BASE, &[9; 4]);
        assert_eq!(m.read(AREA_BASE, 4), 0);
        m.firmware_up();
        m.write(AREA_BASE + 8, &[1, 2]);
        assert_eq!(m.read(AREA_BASE + 8, 2), 0x0201);
        assert_eq!(m.area_u16(AREA_BASE + 8), 0x0201);
        m.write(RAM_BASE, &[1]);
        assert_eq!(m.late_writes, 1);
        m.area_put(AREA_BASE + 0x10, &7u32.to_le_bytes());
        assert_eq!(m.read(AREA_BASE + 0x10, 8), 7);
        m.firmware_down();
        assert!(!m.area_live());
        assert_eq!(m.read(AREA_BASE + 0x10, 4), 0);
    }

    /// A halt forgets the words the firmware wrote outside its area but RAM's last word, so a
    /// driver that halts, downloads and releases again and again keeps no more of them
    #[test]
    fn a_halt_forgets_the_firmwares_words_but_the_last() {
        let mut m = Memory::default();
        for i in 0..100u32 {
            m.write(RAM_BASE + i * 16, &[1; 4]);
            m.firmware_up();
            m.keep_word(RAM_BASE + i * 16, AREA_BASE);
            m.keep_word(LAST_WORD, AREA_BASE);
            assert_eq!(m.read(RAM_BASE + i * 16, 4), u64::from(AREA_BASE));
            m.firmware_down();
        }
        assert_eq!(m.words.len(), 1);
        assert_eq!(m.read(LAST_WORD, 4), u64::from(AREA_BASE));
        let dropped = m.dropped_reads;
        assert_eq!(m.read(RAM_BASE + 99 * 16, 4), 0);
        assert_eq!(m.dropped_reads, dropped + 1);
    }

    /// Ranges past the bound fold into the last one, and none is lost
    #[test]
    fn many_ranges_fold_into_the_last() {
        let mut m = Memory::default();
        for i in 0..100u32 {
            m.write(RAM_BASE + i * 16, &[0; 4]);
        }
        let d = m.download();
        assert_eq!(d.ranges.len(), MAX_RANGES);
        assert_eq!(d.top(), RAM_BASE + 99 * 16 + 4);
        assert_eq!(d.bytes, 400);
    }
}
