//! Little-endian fields in byte slices: a read past the slice's end reads as zero, and a write
//! past it is dropped, so a short or malformed item from the guest never panics.

/// The `N` bytes at `at`, zero where the slice ends first.
fn take<const N: usize>(b: &[u8], at: usize) -> [u8; N] {
    let mut out = [0u8; N];
    for (i, o) in out.iter_mut().enumerate() {
        if let Some(v) = at.checked_add(i).and_then(|k| b.get(k)) {
            *o = *v;
        }
    }
    out
}

/// The byte at `at`.
pub(crate) fn u8_at(b: &[u8], at: usize) -> u8 {
    take::<1>(b, at)[0]
}

/// The little-endian `u16` at `at`.
pub(crate) fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(take(b, at))
}

/// The little-endian `u32` at `at`.
pub(crate) fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(take(b, at))
}

/// The little-endian `u64` at `at`.
pub(crate) fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(take(b, at))
}

/// Writes `v`'s bytes at `at`, the ones that fit.
pub(crate) fn put(b: &mut [u8], at: usize, v: &[u8]) {
    for (i, x) in v.iter().enumerate() {
        if let Some(slot) = at.checked_add(i).and_then(|k| b.get_mut(k)) {
            *slot = *x;
        }
    }
}

/// Writes `v` little-endian at `at`.
pub(crate) fn put_u16(b: &mut [u8], at: usize, v: u16) {
    put(b, at, &v.to_le_bytes());
}

/// Writes `v` little-endian at `at`.
pub(crate) fn put_u32(b: &mut [u8], at: usize, v: u32) {
    put(b, at, &v.to_le_bytes());
}

/// Writes `v` little-endian at `at`.
#[cfg(test)]
pub(crate) fn put_u64(b: &mut [u8], at: usize, v: u64) {
    put(b, at, &v.to_le_bytes());
}

/// `value`'s low `size` bytes, little-endian (1, 2, 4 or 8; any other size is 4).
pub(crate) fn sized(value: u64, size: u32) -> Vec<u8> {
    let n: usize = match size {
        1 => 1,
        2 => 2,
        8 => 8,
        _ => 4,
    };
    value.to_le_bytes().into_iter().take(n).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fields read little-endian, a read past the end reads zero and a write past it is dropped
    #[test]
    fn short_slices_read_zero_and_drop_writes() {
        let mut b = [0u8; 6];
        put_u32(&mut b, 0, 0x1122_3344);
        put_u32(&mut b, 4, 0xaabb_ccdd);
        assert_eq!(b, [0x44, 0x33, 0x22, 0x11, 0xdd, 0xcc]);
        assert_eq!(u16_at(&b, 4), 0xccdd);
        assert_eq!(u32_at(&b, 4), 0xccdd);
        assert_eq!(u64_at(&b, usize::MAX), 0);
        assert_eq!(u8_at(&b, 3), 0x11);
        assert_eq!(sized(0x0102_0304_0506_0708, 2), vec![0x08, 0x07]);
        assert_eq!(sized(1, 3).len(), 4);
    }
}
