//! Integer operations std has no single spelling for.
//!
//! Wrapping and overflowing arithmetic, widening, sign reinterpretation and `bool` conversions
//! use std (`wrapping_add`, `overflowing_mul`, `u64::from`, `cast_signed`). This module holds the
//! rest: the `usize` conversions that are lossless on the 64-bit target, and arm64's rule for an
//! odd operand. It is the only module of core's production code that may use `as`.
//!
//! **An odd operand** is a mask bit's shift, taken mod its register's width as on arm64
//! ([`bit32`]).

#![expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "the conversions every other module reaches by name"
)]

// The device model is for arm64: `usize` and `u64` are one width, so the conversions between
// them below are lossless.
const _: () = assert!(usize::BITS == u64::BITS);

/// Bit `n` of a 32-bit mask, as arm64's 32-bit `lsl` makes it: the count is taken mod 32, so an
/// `n` of 32 or more names bit `n mod 32`.
#[inline]
pub const fn bit32(n: u32) -> u32 {
    1u32.wrapping_shl(n)
}

/// `x` rounded up to a multiple of the power of two `align`, as `(x + align - 1) & !(align - 1)`
/// with every step wrapping: a sum past `u64::MAX` wraps to a small result, and an `align` of 0
/// gives 0.
#[inline]
pub const fn align_up_wrapping(x: u64, align: u64) -> u64 {
    let mask = align.wrapping_sub(1);
    x.wrapping_add(mask) & !mask
}

/// Lossless conversion to `usize` on the 64-bit target.
pub trait ToUsize: Copy {
    /// `self` as `usize`.
    fn to_usize(self) -> usize;
}

impl ToUsize for u64 {
    #[inline]
    fn to_usize(self) -> usize {
        self as usize
    }
}

impl ToUsize for u32 {
    #[inline]
    fn to_usize(self) -> usize {
        self as usize
    }
}

/// Lossless conversion of a `usize` to `u64` on the 64-bit target.
pub trait ToU64: Copy {
    /// `self` as `u64`.
    fn to_u64(self) -> u64;
}

impl ToU64 for usize {
    #[inline]
    fn to_u64(self) -> u64 {
        self as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_bits_take_the_shift_mod_the_width() {
        assert_eq!(bit32(0), 1);
        assert_eq!(bit32(31), 0x8000_0000);
        assert_eq!(bit32(32), 1);
        assert_eq!(bit32(33), 2);
        assert_eq!(bit32(0xa0), 1);
    }

    #[test]
    fn align_up_wraps_at_the_top_and_align_zero_gives_zero() {
        assert_eq!(align_up_wrapping(0x4001, 0x4000), 0x8000);
        assert_eq!(align_up_wrapping(0x4000, 0x4000), 0x4000);
        assert_eq!(align_up_wrapping(0, 0x4000), 0);
        assert_eq!(align_up_wrapping(u64::MAX, 0x4000), 0);
        assert_eq!(align_up_wrapping(5, 0), 0);
        assert_eq!(align_up_wrapping(0, 0), 0);
    }

    #[test]
    fn usize_conversions_are_lossless() {
        assert_eq!(u64::MAX.to_usize(), usize::MAX);
        assert_eq!(u32::MAX.to_usize(), 0xffff_ffff);
        assert_eq!(usize::MAX.to_u64(), u64::MAX);
    }
}
