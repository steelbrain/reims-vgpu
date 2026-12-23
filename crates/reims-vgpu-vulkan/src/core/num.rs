//! Integer operations std has no single spelling for.
//!
//! Wrapping and overflowing arithmetic, widening, sign reinterpretation and `bool` conversions
//! use std (`wrapping_add`, `overflowing_mul`, `u64::from`, `cast_signed`). This module holds the
//! rest: the `usize` conversions that are lossless on the 64-bit target, truncation to the low
//! bits, and arm64's rules for an odd operand. It is the only module of core's production code that
//! may use `as`.
//!
//! **Odd operands.** Each result std gives no single name is arm64's, under its own name:
//! - division by a divisor that can be zero ([`div0`], [`rem0`]);
//! - a mask bit's shift, taken mod its register's width ([`bit32`]).

#![expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "the conversions every other module reaches by name"
)]

// The device model is for arm64: `usize` and `u64` are one width, so the conversions between
// them below are lossless.
const _: () = assert!(usize::BITS == u64::BITS);

/// Division whose divisor may be zero, with arm64's results: `udiv` by zero gives 0, and the
/// remainder (`udiv` then `msub`) is then the dividend.
pub trait DivZero: Copy {
    /// `self / d`, or 0 when `d` is 0.
    fn div0(self, d: Self) -> Self;
    /// `self % d`, or `self` when `d` is 0.
    fn rem0(self, d: Self) -> Self;
}

macro_rules! div_zero {
    ($($t:ty),*) => {$(
        impl DivZero for $t {
            #[inline]
            fn div0(self, d: Self) -> Self {
                match self.checked_div(d) {
                    Some(q) => q,
                    None => 0,
                }
            }

            #[inline]
            fn rem0(self, d: Self) -> Self {
                match self.checked_rem(d) {
                    Some(r) => r,
                    None => self,
                }
            }
        }
    )*};
}

div_zero!(u32, u64);

/// `a / b`, or 0 when `b` is 0 (arm64's `udiv`).
#[inline]
pub fn div0<T: DivZero>(a: T, b: T) -> T {
    a.div0(b)
}

/// `a % b`, or `a` when `b` is 0 (arm64's `udiv` then `msub`).
#[inline]
pub fn rem0<T: DivZero>(a: T, b: T) -> T {
    a.rem0(b)
}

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

/// Truncation to the low bits, as a store from a wider register does.
pub trait Truncate: Copy {
    /// The low 32 bits.
    fn low_u32(self) -> u32;
    /// The low 16 bits.
    fn low_u16(self) -> u16;
    /// The low 8 bits.
    fn low_u8(self) -> u8;
}

macro_rules! truncate {
    ($($t:ty),*) => {$(
        impl Truncate for $t {
            #[inline]
            fn low_u32(self) -> u32 {
                self as u32
            }

            #[inline]
            fn low_u16(self) -> u16 {
                self as u16
            }

            #[inline]
            fn low_u8(self) -> u8 {
                self as u8
            }
        }
    )*};
}

truncate!(u64, usize);

impl Truncate for u32 {
    #[inline]
    fn low_u32(self) -> u32 {
        self
    }

    #[inline]
    fn low_u16(self) -> u16 {
        self as u16
    }

    #[inline]
    fn low_u8(self) -> u8 {
        self as u8
    }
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
    fn division_by_zero_gives_zero_and_the_remainder_the_dividend() {
        assert_eq!(div0(7u64, 0), 0);
        assert_eq!(rem0(7u64, 0), 7);
        assert_eq!(div0(7u64, 2), 3);
        assert_eq!(rem0(7u64, 2), 1);
        assert_eq!(div0(9u32, 0), 0);
        assert_eq!(rem0(9u32, 0), 9);
        assert_eq!(div0(9u32, 4), 2);
        assert_eq!(rem0(9u32, 4), 1);
    }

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
    fn truncation_keeps_the_low_bits() {
        assert_eq!(0x1_2345_6789u64.low_u32(), 0x2345_6789);
        assert_eq!(0x1_0002_ffffu64.low_u16(), 0xffff);
        assert_eq!(0x1ffu64.low_u8(), 0xff);
        assert_eq!(0x0001_0005u32.low_u16(), 5);
        assert_eq!(0x100u32.low_u8(), 0);
        assert_eq!(0x1_0000_0003usize.low_u32(), 3);
    }

    #[test]
    fn usize_conversions_are_lossless() {
        assert_eq!(u64::MAX.to_usize(), usize::MAX);
        assert_eq!(u32::MAX.to_usize(), 0xffff_ffff);
        assert_eq!(usize::MAX.to_u64(), u64::MAX);
    }
}
