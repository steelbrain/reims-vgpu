//! A container's keybags, as the Apple File System Reference has them ("Encryption"): the
//! container's own, which its superblock names, and each volume's, which an entry of the
//! container's names. No tree and no volume's count of its blocks has a volume's keybag: that entry
//! alone leads to it. macOS keeps an unlock record there for each user with a secure token, on an
//! unencrypted volume too **\[measured, 26.6.2, 27.3 and 27.3.1: in the Data volume's\]**.
//!
//! A keybag is an object encrypted with AES-XTS under the UUID of what it belongs to, so a new
//! container keeps the old one's UUID with its keybag. What is read here is where its entries lead;
//! the keys and records inside are wrapped again, and stay as they are.

use aes::Aes128;
use aes::cipher::{Array, BlockCipherDecrypt, BlockCipherEncrypt, KeyInit};

use crate::le::{u16_at, u32_at, u64_at, uuid_at};
use crate::read::{Container, check_object};
use crate::{Result, corrupt};

/// The container's keybag, and a volume's, as object types.
pub const CONTAINER: u32 = u32::from_be_bytes(*b"keys");
pub const VOLUME: u32 = u32::from_be_bytes(*b"recs");

/// An entry's tag: a volume's key, which an encrypted volume has.
pub const VOLUME_KEY: u16 = 2;
/// An entry's tag: in the container's keybag, where a volume's keybag is; in a volume's, a user's
/// unlock record.
pub const UNLOCK_RECORDS: u16 = 3;

const VERSION: u16 = 2;
/// The object header's end, where the keybag begins, and the keybag's, where its entries do.
const LOCKER: usize = 32;
const ENTRIES: usize = 48;
const ENTRY_HEADER: usize = 24;
/// The most blocks a keybag is read in: one holds some twenty users' records.
const MOST_BLOCKS: u64 = 256;
const SECTOR: usize = 512;

/// One entry of a keybag.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub uuid: [u8; 16],
    pub tag: u16,
    pub data: Vec<u8>,
}

/// AES-XTS over `data`, whole 512-byte sectors from the one numbered `first` on, both keys `key`.
fn xts(key: &[u8; 16], first: u64, data: &mut [u8], block: impl Fn(&Aes128, &mut [u8; 16])) {
    let aes = Aes128::new(&Array::from(*key));
    for (sector, b) in (first..).zip(data.chunks_mut(SECTOR)) {
        let mut t = Array::from(u128::from(sector).to_le_bytes());
        aes.encrypt_block(&mut t);
        let mut t = u128::from_le_bytes(t.into());
        for b in b.as_chunks_mut::<16>().0 {
            *b = (u128::from_le_bytes(*b) ^ t).to_le_bytes();
            block(&aes, b);
            *b = (u128::from_le_bytes(*b) ^ t).to_le_bytes();
            t = (t << 1) ^ ((t >> 127) * 0x87);
        }
    }
}

fn decrypt(key: &[u8; 16], first: u64, data: &mut [u8]) {
    xts(key, first, data, |aes, b| {
        let mut a = Array::from(*b);
        aes.decrypt_block(&mut a);
        *b = a.into();
    });
}

/// The entries of the keybag of type `kind` in the `blocks` blocks at `at`, encrypted under `uuid`.
///
/// # Errors
///
/// It doesn't read, fails its checksum, or is not such a keybag.
pub fn read(
    c: &Container,
    (at, blocks): (u64, u64),
    uuid: &[u8; 16],
    kind: u32,
) -> Result<Vec<Entry>> {
    if !(1..=MOST_BLOCKS).contains(&blocks) {
        return Err(corrupt(at, format!("a keybag of {blocks} blocks")));
    }
    let size = c.block_size() as usize;
    let mut b = vec![0; blocks as usize * size];
    c.read_bytes(at, 0, &mut b)?;
    // Past this product `read_bytes` would have refused the address.
    decrypt(uuid, at * (size / SECTOR) as u64, &mut b);
    check_object(&b, at, None, None, c.xid())?;
    let has = u32_at(&b, 24);
    if has != kind {
        return Err(corrupt(
            at,
            format!("a keybag of type {has:#x}, not {kind:#x}"),
        ));
    }
    entries(&b).ok_or_else(|| corrupt(at, "a keybag whose entries don't fit it"))
}

fn entries(b: &[u8]) -> Option<Vec<Entry>> {
    let (version, count) = (u16_at(b, LOCKER), u16_at(b, LOCKER + 2));
    if version != VERSION {
        return None;
    }
    let mut at = ENTRIES;
    let mut out = Vec::new();
    for _ in 0..count {
        let h = b.get(at..at + ENTRY_HEADER)?;
        let from = at + ENTRY_HEADER;
        let to = from + usize::from(u16_at(h, 18));
        out.push(Entry {
            uuid: uuid_at(h, 0),
            tag: u16_at(h, 16),
            data: b.get(from..to)?.to_vec(),
        });
        at = to.next_multiple_of(16);
    }
    Some(out)
}

impl Entry {
    /// Where a volume's keybag is, from its entry in the container's: a first block and a count.
    #[must_use]
    pub fn place(&self) -> Option<(u64, u64)> {
        let known = self.tag == UNLOCK_RECORDS && self.data.len() == 16;
        known.then(|| (u64_at(&self.data, 0), u64_at(&self.data, 8)))
    }
}

/// The one block of a keybag of type `kind` with `entries`, written at `at` in transaction `xid`.
#[cfg(test)]
pub(crate) fn write(at: u64, xid: u64, uuid: &[u8; 16], kind: u32, entries: &[Entry]) -> Vec<u8> {
    let mut b = vec![0; ENTRIES];
    b[16..24].copy_from_slice(&xid.to_le_bytes());
    b[24..28].copy_from_slice(&kind.to_le_bytes());
    b[LOCKER..LOCKER + 2].copy_from_slice(&VERSION.to_le_bytes());
    b[LOCKER + 2..LOCKER + 4].copy_from_slice(&(entries.len() as u16).to_le_bytes());
    for e in entries {
        b.extend(e.uuid);
        b.extend(e.tag.to_le_bytes());
        b.extend((e.data.len() as u16).to_le_bytes());
        b.extend([0; 4]);
        b.extend(&e.data);
        b.resize(b.len().next_multiple_of(16), 0);
    }
    let bytes = (b.len() - ENTRIES) as u32;
    b[LOCKER + 4..LOCKER + 8].copy_from_slice(&bytes.to_le_bytes());
    b.resize(4096, 0);
    crate::fletcher::seal(&mut b);
    xts(uuid, at * 8, &mut b, |aes, b| {
        let mut a = Array::from(*b);
        aes.encrypt_block(&mut a);
        *b = a.into();
    });
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    // IEEE 1619's first vector, whose two keys are the same, as a keybag's are.
    #[test]
    fn the_cipher_is_xts_aes_128() {
        let mut b = vec![0; SECTOR];
        xts(&[0; 16], 0, &mut b, |aes, b| {
            let mut a = Array::from(*b);
            aes.encrypt_block(&mut a);
            *b = a.into();
        });
        let want: Vec<u8> = (0..32)
            .map(|i| {
                let hex = "917cf69ebd68b2ec9b9fe9a3eadda692cd43d2f59598ed858c02c2652fbf922e";
                u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()
            })
            .collect();
        assert_eq!(b[..32], want);
        decrypt(&[0; 16], 0, &mut b);
        assert_eq!(b, [0; SECTOR]);
    }

    #[test]
    fn entries_past_the_keybags_end_are_refused() {
        let e = Entry {
            uuid: [7; 16],
            tag: UNLOCK_RECORDS,
            data: [9u64.to_le_bytes(), 1u64.to_le_bytes()].concat(),
        };
        let mut b = write(5, 3, &[1; 16], CONTAINER, &[e.clone(), e.clone()]);
        decrypt(&[1; 16], 40, &mut b);
        assert!(crate::fletcher::verify(&b));
        assert_eq!(entries(&b), Some(vec![e.clone(), e.clone()]));
        assert_eq!(e.place(), Some((9, 1)));
        b[LOCKER + 2] = 200;
        assert_eq!(entries(&b), None);
        b[LOCKER + 2] = 2;
        b[ENTRIES + 18..ENTRIES + 20].copy_from_slice(&5000u16.to_le_bytes());
        assert_eq!(entries(&b), None);
        b[LOCKER] = 3;
        assert_eq!(entries(&b), None);
    }
}
