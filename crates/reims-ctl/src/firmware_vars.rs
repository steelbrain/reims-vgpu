//! An x86-64 VM's firmware variables file, put right before a start where a QEMU killed at the
//! wrong moment left it cut off ([`put_right`]).
//!
//! OVMF keeps its variables, and macOS's NVRAM among them, in a store that fills up with each
//! change, and tidies it once it is nearly full: about once in 50 starts. It writes the tidied
//! store whole into a spare area of the file, marks that done in its work area, erases the store
//! and writes it anew from the spare. A QEMU killed, or a host that loses power, in the middle of
//! that leaves the store cut off and the spare whole, which the next start is to copy again. In
//! OVMF as it is built without SMM (edk2-stable202608), which is what reims-util gives, that
//! doesn't work:
//! - where the store's first block is missing, the flash driver, which runs first, erases the
//!   whole file, the spare with it, and writes a volume header alone. The variable driver finds
//!   no store after it, and the VM never starts again;
//! - where a later part is missing, the variable driver has read the cut-off store before the
//!   recovery copies the spare over it, and writes its next variables into the middle of the
//!   restored ones.
//!
//! So a start finishes the copy itself, from the file's own bytes, before QEMU opens the file. A
//! file whose store and spare are both gone is kept under another name, and the VM gets an empty
//! one, the bytes a new VM's file has.
//!
//! macOS's kernel keeps the text of its last panic there too, which a report reads
//! ([`last_panic`]).

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

use crate::vm::Vm;

/// Where OVMF keeps what in its variables file, by the file's length: the live store from 0, then
/// an event log's block, the work area and the spare area.
struct Layout {
    len: usize,
    /// The store's length, its volume header's included.
    store: usize,
    work: usize,
    spare: usize,
    /// The volume header's checksum.
    checksum: u16,
}

/// The layouts of OVMF's 4 MiB and 2 MiB builds (edk2's `OvmfPkgDefines.fdf.inc`).
const LAYOUTS: [Layout; 2] = [
    Layout {
        len: 0x84000,
        store: 0x40000,
        work: 0x41000,
        spare: 0x42000,
        checksum: 0xb8af,
    },
    Layout {
        len: 0x20000,
        store: 0xe000,
        work: 0xf000,
        spare: 0x10000,
        checksum: 0xf919,
    },
];

/// A flash block's length, and the work area's.
const BLOCK: usize = 0x1000;
/// The volume header's length; the store's own header follows it.
const VOLUME: usize = 72;
/// `gEfiSystemNvDataFvGuid`, the volume's.
const VOLUME_GUID: [u8; 16] = [
    0x8d, 0x2b, 0xf1, 0xff, 0x96, 0x76, 0x8b, 0x4c, 0xa9, 0x85, 0x27, 0x47, 0x07, 0x5b, 0x4f, 0x50,
];
/// `gEfiAuthenticatedVariableGuid`, the store's.
const STORE_GUID: [u8; 16] = [
    0x78, 0x2c, 0xf3, 0xaa, 0x7b, 0x94, 0x9a, 0x43, 0xa1, 0x80, 0x2e, 0x14, 0x4e, 0xc3, 0x77, 0x92,
];
/// `gEfiVariableGuid`, the store's in a build without authenticated variables.
const PLAIN_STORE_GUID: [u8; 16] = [
    0x16, 0x36, 0xcf, 0xdd, 0x75, 0x32, 0x64, 0x41, 0x98, 0xb6, 0xfe, 0x85, 0x70, 0x7f, 0xfe, 0x7d,
];
/// `gEdkiiWorkingBlockSignatureGuid`, the work area's.
const WORK_GUID: [u8; 16] = [
    0x2b, 0x29, 0x58, 0x9e, 0x68, 0x7c, 0x7d, 0x49, 0xa0, 0xce, 0x65, 0x00, 0xfd, 0x9f, 0x1b, 0x95,
];
/// A write's header in the work area, and a record's, before its private data.
const ENTRY: usize = 40;

fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

/// Whether the variable driver takes what `b` begins with for a store of `l`'s: a volume header
/// and a store header that are whole.
fn is_store(b: &[u8], l: &Layout) -> bool {
    let (words, _) = b[..VOLUME].as_chunks::<2>();
    let sum = (words.iter()).fold(0u16, |s, w| s.wrapping_add(u16::from_le_bytes(*w)));
    let guid = &b[VOLUME..VOLUME + 16];
    b[16..32] == VOLUME_GUID
        && u64_at(b, 32) == Some(l.len as u64)
        && b[40..44] == *b"_FVH"
        && b[48..50] == (VOLUME as u16).to_le_bytes()
        && sum == 0
        && (guid == STORE_GUID || guid == PLAIN_STORE_GUID)
        && b[VOLUME + 16..VOLUME + 20] == ((l.store - VOLUME) as u32).to_le_bytes()
        && b[VOLUME + 20..VOLUME + 22] == [0x5a, 0xfe]
}

/// Whether the last write the firmware noted in `work`, its work area, is one of the store that it
/// had finished in the spare area and not in the store. The flags are bits that a write clears: a
/// header's 1 (given out) and 4 (all done), a record's 2 (the spare done) and 4 (the store done).
fn copy_unfinished(work: &[u8], l: &Layout) -> bool {
    if work[..16] != WORK_GUID || work[20] & 1 != 0 {
        return false;
    }
    let mut at = 32;
    while let (Some(&flags), Some(writes), Some(private)) = (
        work.get(at),
        u64_at(work, at + 24),
        u64_at(work, at + 32).and_then(|p| usize::try_from(p).ok()),
    ) {
        if flags & 1 != 0 || private > BLOCK || writes > BLOCK as u64 {
            return false;
        }
        at += ENTRY;
        for _ in 0..writes {
            let (Some(&flags_of), Some(lba), Some(to)) =
                (work.get(at), u64_at(work, at + 8), u64_at(work, at + 32))
            else {
                return false;
            };
            if flags & 4 != 0 && flags_of & 4 != 0 {
                // `to` is the target's address less the spare area's.
                return flags_of & 2 == 0 && lba == 0 && to as i64 == -(l.spare as i64);
            }
            at += ENTRY + private;
        }
        if flags & 4 != 0 {
            return false;
        }
    }
    false
}

/// An empty variables file of `l`'s, byte for byte the one OVMF comes with, which a new VM gets.
fn empty(l: &Layout) -> Vec<u8> {
    let mut b = vec![0xff; l.len];
    b[..16].fill(0);
    b[16..32].copy_from_slice(&VOLUME_GUID);
    b[32..40].copy_from_slice(&(l.len as u64).to_le_bytes());
    b[40..50].copy_from_slice(b"_FVH\xff\xfe\x04\x00\x48\x00");
    b[50..52].copy_from_slice(&l.checksum.to_le_bytes());
    b[52..56].copy_from_slice(&[0, 0, 0, 2]);
    b[56..60].copy_from_slice(&((l.len / BLOCK) as u32).to_le_bytes());
    b[60..64].copy_from_slice(&(BLOCK as u32).to_le_bytes());
    b[64..VOLUME].fill(0);
    b[VOLUME..VOLUME + 16].copy_from_slice(&STORE_GUID);
    b[VOLUME + 16..VOLUME + 20].copy_from_slice(&((l.store - VOLUME) as u32).to_le_bytes());
    b[VOLUME + 20..VOLUME + 28].copy_from_slice(&[0x5a, 0xfe, 0, 0, 0, 0, 0, 0]);
    b[l.work..l.work + 16].copy_from_slice(&WORK_GUID);
    b[l.work + 16..l.work + 24].copy_from_slice(&[0x2c, 0xaf, 0x2c, 0x64, 0xfe, 0xff, 0xff, 0xff]);
    b[l.work + 24..l.work + 32].copy_from_slice(&((BLOCK - 32) as u64).to_le_bytes());
    b
}

/// What a variables file needs before the firmware may start on it.
#[derive(Debug, PartialEq, Eq)]
enum Need {
    Nothing,
    /// Its store copied from its spare area: the whole file as it is then.
    Copy(Vec<u8>),
    /// An empty one in its place, as its store is gone and its spare area holds none.
    New(Vec<u8>),
}

/// What the variables file that holds `b` needs. Nothing for one of a length that is no
/// [`Layout`]'s, whose parts aren't known.
fn need(b: &[u8]) -> Need {
    let Some(l) = LAYOUTS.iter().find(|l| l.len == b.len()) else {
        return Need::Nothing;
    };
    let spare = &b[l.spare..];
    if copy_unfinished(&b[l.work..l.work + BLOCK], l) && is_store(spare, l) {
        if b[..l.store] == spare[..l.store] {
            return Need::Nothing;
        }
        let mut whole = b.to_vec();
        whole[..l.store].copy_from_slice(&spare[..l.store]);
        return Need::Copy(whole);
    }
    if is_store(b, l) {
        Need::Nothing
    } else {
        Need::New(empty(l))
    }
}

/// Puts `vm`'s firmware variables file right where a start would lose variables on it or never
/// get past the firmware (this module's doc), and tells `progress`. For a start of a VM that is
/// off, not suspended, and held by it. The file is replaced whole ([`crate::record::replace`]).
/// One outside the VM's own directory, which others may use, is left alone.
pub fn put_right(vm: &Vm, progress: &mut dyn FnMut(&str)) -> Result<()> {
    let Some(q) = vm.config.q35.as_ref() else {
        return Ok(());
    };
    let file = crate::paths::real(&vm.path(&q.firmware_vars));
    if !file.starts_with(crate::paths::real(&vm.dir)) {
        return Ok(());
    }
    let shown = crate::paths::tilde(&file);
    // Any other length is no layout's, and isn't worth its reading.
    let meta = std::fs::metadata(&file).with_context(|| format!("read {shown}"))?;
    if !LAYOUTS.iter().any(|l| l.len as u64 == meta.len()) {
        return Ok(());
    }
    let old = std::fs::read(&file).with_context(|| format!("read {shown}"))?;
    let (new, said) = match need(&old) {
        Need::Nothing => return Ok(()),
        Need::Copy(new) => (
            new,
            "QEMU was stopped as the firmware rewrote its variables: they are repaired from the \
             firmware's own copy, and nothing is lost"
                .to_owned(),
        ),
        Need::New(new) => {
            let kept = keep(&file, &old)?;
            let said = format!(
                "QEMU was stopped as the firmware rewrote its variables, and they are lost, so the \
                 VM starts with new ones: the startup disk chosen in macOS and its boot arguments \
                 are to be set again, nothing on its disk changed, and the old file is kept as {}",
                crate::paths::tilde(&kept)
            );
            (new, said)
        }
    };
    crate::record::replace(&file, &new)
        .and_then(|()| std::fs::set_permissions(&file, meta.permissions()))
        .with_context(|| format!("write {shown}"))?;
    progress(&said);
    Ok(())
}

/// The start of the names of the variables macOS's kernel keeps a panic's text in, each followed by
/// its number in four hexadecimal digits.
const PANIC_VARIABLE: &str = "AAPL,PanicInfo";

/// The text of the last panic of its kernel that macOS left in `vm`'s firmware variables, or None
/// where they hold none. An x86-64 macOS writes it there before it restarts, and an installer's or
/// a kernel's that never reaches its disk leaves it nowhere else.
pub fn last_panic(vm: &Vm) -> Option<String> {
    let q = vm.config.q35.as_ref()?;
    let file = vm.path(&q.firmware_vars);
    let len = std::fs::metadata(&file).ok()?.len();
    let l = LAYOUTS.iter().find(|l| l.len as u64 == len)?;
    panic_in(&std::fs::read(file).ok()?, l)
}

/// The text of the last panic in the store `b` begins with. Each variable stands behind a header, at
/// 4 bytes from the one before it, and one that is deleted keeps its bytes until the firmware tidies
/// the store: macOS's next start deletes a panic's as it takes it into a report. A panic's variables
/// are written together, so a number seen again starts another. The text is their data in the order
/// of their numbers, its characters of 7 bits packed from the low bit up.
fn panic_in(b: &[u8], l: &Layout) -> Option<String> {
    let store = b.get(..l.store).filter(|_| is_store(b, l))?;
    let u32_at = |at: usize| {
        let word = store.get(at..at.checked_add(4)?)?;
        usize::try_from(u32::from_le_bytes(word.try_into().ok()?)).ok()
    };
    // A variable's header: its name's length, its data's, and where the name starts.
    let (sizes, header) = match store[VOLUME..VOLUME + 16] == STORE_GUID {
        true => (36, 60),
        false => (8, 32),
    };
    let mut panic = std::collections::BTreeMap::new();
    let mut at = VOLUME + 28;
    while store.get(at..at + 2) == Some(&[0xaa, 0x55]) {
        let (name, data) = (u32_at(at + sizes)?, u32_at(at + sizes + 4)?);
        let start = at + header;
        let data_at = start.checked_add(name)?;
        let end = data_at.checked_add(data)?;
        let (Some(name), Some(data)) = (store.get(start..data_at), store.get(data_at..end)) else {
            break;
        };
        let name = String::from_utf16_lossy(
            &(name.as_chunks::<2>().0.iter())
                .map(|c| u16::from_le_bytes(*c))
                .collect::<Vec<_>>(),
        );
        let number = name
            .trim_end_matches('\0')
            .strip_prefix(PANIC_VARIABLE)
            .and_then(|n| u16::from_str_radix(n, 16).ok());
        if let Some(number) = number {
            if panic.contains_key(&number) {
                panic.clear();
            }
            panic.insert(number, data);
        }
        at = end.next_multiple_of(4);
    }
    let packed: Vec<u8> = panic.into_values().flatten().copied().collect();
    let text: String = (0..packed.len() * 8 / 7)
        .map(|k| {
            let (byte, bit) = (k * 7 / 8, k * 7 % 8);
            let next = packed.get(byte + 1).copied().unwrap_or(0);
            char::from((u16::from_le_bytes([packed[byte], next]) >> bit) as u8 & 0x7f)
        })
        .take_while(|c| *c != '\0')
        .filter(|c| !c.is_control() || matches!(c, '\n' | '\t'))
        .collect();
    (!text.trim().is_empty()).then_some(text)
}

/// Keeps `old`, what `file` holds, under a name of its own beside it, `OVMF_VARS.fd.broken` or the
/// first free of `.broken-2` and on, and gives that name.
fn keep(file: &Path, old: &[u8]) -> Result<PathBuf> {
    let name = file.file_name().unwrap_or_default();
    let kept = (1..)
        .map(|n| {
            let mut name = name.to_owned();
            name.push(".broken");
            if n > 1 {
                name.push(format!("-{n}"));
            }
            file.with_file_name(name)
        })
        .find(|p| p.symlink_metadata().is_err())
        .expect("one of the names is free");
    crate::record::replace(&kept, old)
        .with_context(|| format!("write {}", crate::paths::tilde(&kept)))?;
    Ok(kept)
}

#[cfg(test)]
pub(crate) mod tests;
