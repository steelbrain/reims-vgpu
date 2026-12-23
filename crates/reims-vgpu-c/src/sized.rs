//! Reading a struct the host wrote, headed by `uint32_t struct_size` (docs/api.md section 1): a
//! size that is not the library's is `RVG_ERR_INVALID_ARGUMENT`. The one host is built with the
//! library's header, from the same tree, so another size is a build gone wrong.

use std::mem::MaybeUninit;

use crate::status::{RVG_ERR_INVALID_ARGUMENT, RvgStatus};

/// A struct the host writes, whose first field is `struct_size: u32`.
///
/// # Safety
/// The struct is `#[repr(C)]`, starts with a `u32`, and every field is valid all-zero (integers,
/// floats, `bool`, raw pointers, `Option` of a function pointer).
pub(crate) unsafe trait HostStruct: Copy {}

/// Reads `*p`: `Ok(None)` for NULL.
///
/// # Safety
/// `p` is NULL or points at `struct_size` readable bytes (at least 4) that start the struct.
pub(crate) unsafe fn read<T: HostStruct>(p: *const T) -> Result<Option<T>, RvgStatus> {
    if p.is_null() {
        return Ok(None);
    }
    // SAFETY: the caller's contract: the struct starts with its `u32` size.
    if unsafe { p.cast::<u32>().read() } != size_u32::<T>() {
        return Err(RVG_ERR_INVALID_ARGUMENT);
    }
    // SAFETY: the caller's contract: the whole struct is readable.
    Ok(Some(unsafe { p.read() }))
}

/// Reads `*p`, where NULL is the struct with every field zero (a callback table with every
/// callback absent).
///
/// # Safety
/// As [`read`].
pub(crate) unsafe fn read_or_zero<T: HostStruct>(p: *const T) -> Result<T, RvgStatus> {
    // SAFETY: the caller's contract.
    let read = unsafe { read(p) }?;
    // SAFETY: `HostStruct`'s contract: all-zero is valid.
    Ok(read.unwrap_or_else(|| unsafe { MaybeUninit::<T>::zeroed().assume_init() }))
}

/// A `struct_size` for a struct the library writes: its size, which is below `u32::MAX`.
pub(crate) fn size_u32<T>() -> u32 {
    u32::try_from(size_of::<T>()).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Two {
        struct_size: u32,
        a: u32,
    }
    // SAFETY: repr(C), a u32 first, integers only.
    unsafe impl HostStruct for Two {}

    /// NULL, the library's size, and one below and one above it
    #[test]
    fn sizes() {
        let two = |struct_size| Two { struct_size, a: 7 };
        // SAFETY: NULL is accepted; a live struct, of which no byte past it is read.
        unsafe {
            assert_eq!(read::<Two>(std::ptr::null()), Ok(None));
            let zero = Two {
                struct_size: 0,
                a: 0,
            };
            assert_eq!(read_or_zero::<Two>(std::ptr::null()), Ok(zero));
            assert_eq!(read(&two(8)), Ok(Some(two(8))));
            for size in [0, 4, 7, 9, 16] {
                assert_eq!(read(&two(size)), Err(RVG_ERR_INVALID_ARGUMENT), "{size}");
            }
        }
    }
}
