//! VideoToolbox's hardware decoders on a Mac host: a decoder session of an H.264 or HEVC stream
//! ([`Decoder`]) whose pictures VideoToolbox lands in IOSurfaces of its own pool ([`Picture`]),
//! which the host's arm then copies into the surfaces the guest lent.
//!
//! - A session is made from the stream's parameter sets, NAL units without their start codes,
//!   for a destination of the guest's own buffer attributes ([`Destination`]): its CoreVideo
//!   format, size, and row and plane alignments, so that a picture's planes lie as the guest's
//!   surface's do. A session that requires the hardware decoder
//!   (`kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder`) is refused where
//!   the host has none for the stream, which is how the host answers what it decodes
//!   ([`hardware_decodes`]).
//! - Each access unit is decoded synchronously, in decode order, with no temporal processing: a
//!   picture comes out of each one that shows one, before [`Decoder::decode`] returns.
//! - A picture holds its pixel buffer, and with it its IOSurface, until it goes; its surface's
//!   memory is read through [`Surface`]: its base address, its allocation's size and its planes,
//!   locked for reading while a copy reads it.
//!
//! The calls are VideoToolbox's, CoreMedia's, CoreVideo's, IOSurface's and CoreFoundation's
//! public C API ([`ffi`]), each object retained and released by [`Cf`].

use std::ffi::c_void;
use std::ptr::{self, NonNull};

use crate::core::fourcc::FourCc;

mod decoder;
mod ffi;
mod probe;

pub use decoder::{Decoder, Picture, Surface, SurfaceLock, SurfacePlane};
pub use probe::{Offer, hardware_offers};

/// A codec VideoToolbox decodes here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Codec {
    /// H.264, `avc1`: parameter sets SPS and PPS.
    H264,
    /// HEVC, `hvc1`: parameter sets VPS, SPS and PPS.
    Hevc,
}

impl Codec {
    /// The codec's `CMVideoCodecType`.
    fn codec_type(self) -> u32 {
        match self {
            Self::H264 => ffi::kCMVideoCodecType_H264,
            Self::Hevc => ffi::kCMVideoCodecType_HEVC,
        }
    }
}

/// Whether VideoToolbox has a hardware decoder of `codec` on this host (`VTIsHardwareDecodeSupported`):
/// of the codec at all, whatever its profiles; a session of a stream says whether it decodes
/// that stream's.
pub fn hardware_decodes(codec: Codec) -> bool {
    // SAFETY: a plain query of a codec type, with no pointer.
    unsafe { ffi::VTIsHardwareDecodeSupported(codec.codec_type()) != 0 }
}

/// What a session's pictures land in: the guest's output buffers' attributes (`Dpba`), so that
/// a picture's planes lie as the surface's the guest lends for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Destination {
    /// The CoreVideo pixel format: `420v`, `x420` and the like.
    pub pixel_format: FourCc,
    /// The picture's width; 0 with a height of 0 asks the stream's own size.
    pub width: u32,
    /// The picture's height.
    pub height: u32,
    /// The alignment of each plane's rows, in bytes.
    pub bytes_per_row_alignment: u32,
    /// The alignment of each plane's first byte, in bytes.
    pub plane_alignment: u32,
}

/// A call that failed, and its status.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{call} failed ({status})")]
pub struct VtError {
    /// The call.
    pub call: &'static str,
    /// Its `OSStatus`, or for a call that answers no status, -1.
    pub status: i32,
}

impl VtError {
    fn new(call: &'static str, status: i32) -> Self {
        Self { call, status }
    }
}

/// `status` as a result of `call`: `Ok` for `noErr`.
fn checked(call: &'static str, status: ffi::OSStatus) -> Result<(), VtError> {
    match status {
        0 => Ok(()),
        status => Err(VtError::new(call, status)),
    }
}

/// A CoreFoundation object this holds one retain of, released as it goes.
pub(crate) struct Cf(NonNull<c_void>);

// SAFETY: CoreFoundation's retain and release are thread-safe, and the objects held here
// (format descriptions, dictionaries, numbers, pixel buffers, surfaces) are immutable once made,
// or, a pixel buffer's or surface's bytes, read under their own locks.
unsafe impl Send for Cf {}
// SAFETY: as for `Send`: no `&Cf` call mutates the object.
unsafe impl Sync for Cf {}

impl Cf {
    /// Takes the retain a `Create` or `Copy` call returned with `object`; `None` for null.
    fn created(object: *const c_void) -> Option<Self> {
        NonNull::new(object.cast_mut()).map(Self)
    }

    /// Retains `object`, which another holds, for this to hold; `None` for null.
    ///
    /// # Safety
    /// `object` is null or a live CoreFoundation object.
    unsafe fn retained(object: *const c_void) -> Option<Self> {
        let object = NonNull::new(object.cast_mut())?;
        // SAFETY: a live object (the caller's word), retained once for this to release.
        unsafe { ffi::CFRetain(object.as_ptr()) };
        Some(Self(object))
    }

    fn as_ptr(&self) -> *const c_void {
        self.0.as_ptr()
    }
}

impl Drop for Cf {
    fn drop(&mut self) {
        // SAFETY: the one retain this holds, of a live object.
        unsafe { ffi::CFRelease(self.0.as_ptr()) };
    }
}

/// A `CFNumber` of `value`.
fn number(value: i32) -> Result<Cf, VtError> {
    // SAFETY: `value` is a live `i32` the call copies.
    let made = unsafe {
        ffi::CFNumberCreate(
            ptr::null(),
            ffi::kCFNumberSInt32Type,
            (&raw const value).cast(),
        )
    };
    Cf::created(made).ok_or(VtError::new("CFNumberCreate", -1))
}

/// A `CFDictionary` of `pairs`, its keys and values retained by it.
fn dictionary(pairs: &[(*const c_void, *const c_void)]) -> Result<Cf, VtError> {
    let keys: Vec<*const c_void> = pairs.iter().map(|&(key, _)| key).collect();
    let values: Vec<*const c_void> = pairs.iter().map(|&(_, value)| value).collect();
    // SAFETY: `keys` and `values` hold `pairs.len()` live objects each, which the dictionary
    // retains (the CFType callbacks); the callbacks' statics live for the process.
    let made = unsafe {
        ffi::CFDictionaryCreate(
            ptr::null(),
            keys.as_ptr(),
            values.as_ptr(),
            isize::try_from(pairs.len()).unwrap_or(isize::MAX),
            &raw const ffi::kCFTypeDictionaryKeyCallBacks,
            &raw const ffi::kCFTypeDictionaryValueCallBacks,
        )
    };
    Cf::created(made).ok_or(VtError::new("CFDictionaryCreate", -1))
}
