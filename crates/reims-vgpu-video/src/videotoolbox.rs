//! VideoToolbox's hardware decoders on a Mac host: a decoder session of an H.264, HEVC, VP9 or
//! AV1 stream ([`Decoder`]) whose pictures VideoToolbox lands in IOSurfaces of its own pool
//! ([`PixelBuffer`]), which the host's arm then copies into the surfaces the guest lent.
//!
//! - A session is made from the stream's parameter sets, NAL units without their start codes, or
//!   for VP9, which has none, from a `vpcC` record written here as the destination says, and for
//!   AV1 from an `av1C` record written here of its sequence header ([`obu::sequence_header_of`]), for a
//!   destination of the guest's own buffer attributes ([`Destination`]): its CoreVideo
//!   format, size, and row and plane alignments, so that a picture's planes lie as the guest's
//!   surface's do. A session that requires the hardware decoder
//!   (`kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder`) is refused where
//!   the host has none for the stream, which is how the host answers what it decodes
//!   ([`hardware_decodes`]).
//! - VP9's decoder is supplemental: a process has it once it calls
//!   `VTRegisterSupplementalVideoDecoderIfAvailable`, which the first question about VP9 does
//!   ([`register_vp9`]). On an M3 Max with macOS 27.0.1 (**measured**), a session is refused
//!   −12906 before that call and −8971 with no `vpcC`, and after it takes Profile 0 at 8 bits
//!   and Profile 2 at 10 alone. A frame of another size than its session's fails −12909, and so
//!   does each frame before the next key frame where one is missing or did not decode.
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
use std::sync::Once;

#[cfg(doc)]
use crate::codec::av1::obu;
use crate::core::fourcc::FourCc;

mod decoder;
mod encoder;
mod ffi;
mod probe;

pub use decoder::{Decoder, PixelBuffer, Surface, SurfaceLock, SurfacePlane};
pub use encoder::{Encoded, Encoder, EncoderOffer, Output, Sample, encoder_offers};
pub use probe::{Offer, hardware_offers, hardware_takes};

/// A codec VideoToolbox decodes here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Codec {
    /// H.264, `avc1`: parameter sets SPS and PPS.
    H264,
    /// HEVC, `hvc1`: parameter sets VPS, SPS and PPS.
    Hevc,
    /// VP9, `vp09`: no parameter sets, and each sample whole, a frame or a superframe.
    Vp9,
    /// AV1, `av01`: its sequence header as its one parameter set ([`obu::sequence_header_of`]), and each
    /// sample whole, a temporal unit.
    Av1,
}

impl Codec {
    /// The codec's `CMVideoCodecType`.
    fn codec_type(self) -> u32 {
        match self {
            Self::H264 => ffi::kCMVideoCodecType_H264,
            Self::Hevc => ffi::kCMVideoCodecType_HEVC,
            Self::Vp9 => ffi::kCMVideoCodecType_VP9,
            Self::Av1 => ffi::kCMVideoCodecType_AV1,
        }
    }
}

/// Whether VideoToolbox has a hardware decoder of `codec` on this host (`VTIsHardwareDecodeSupported`):
/// of the codec at all, whatever its profiles; a session of a stream says whether it decodes
/// that stream's.
pub fn hardware_decodes(codec: Codec) -> bool {
    if codec == Codec::Vp9 {
        register_vp9();
    }
    // SAFETY: a plain query of a codec type, with no pointer.
    unsafe { ffi::VTIsHardwareDecodeSupported(codec.codec_type()) != 0 }
}

/// Has VideoToolbox list its VP9 decoder in this process, once, where the host has one (module
/// doc).
fn register_vp9() {
    static ONCE: Once = Once::new();
    // SAFETY: a plain call of a codec type, with no pointer.
    ONCE.call_once(|| unsafe {
        ffi::VTRegisterSupplementalVideoDecoderIfAvailable(ffi::kCMVideoCodecType_VP9);
    });
}

/// What a session's pictures land in: the guest's output buffers' attributes (`Dpba`), so that
/// a picture's planes lie as the surface's the guest lends for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Destination {
    /// The CoreVideo pixel format: `420v`, `x420` and the like.
    pub pixel_format: FourCc,
    /// The picture's width; 0 with a height of 0 asks the stream's own size, but of a VP9 or AV1
    /// session, whose format description is made here, at the destination's size.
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

/// A `CFNumber` of `value`, 64 bits.
fn number_i64(value: i64) -> Result<Cf, VtError> {
    // SAFETY: `value` is a live `i64` the call copies.
    let made = unsafe {
        ffi::CFNumberCreate(
            ptr::null(),
            ffi::kCFNumberSInt64Type,
            (&raw const value).cast(),
        )
    };
    Cf::created(made).ok_or(VtError::new("CFNumberCreate", -1))
}

/// A `CFNumber` of `value`, a double.
fn number_f64(value: f64) -> Result<Cf, VtError> {
    // SAFETY: `value` is a live `f64` the call copies.
    let made = unsafe {
        ffi::CFNumberCreate(
            ptr::null(),
            ffi::kCFNumberFloat64Type,
            (&raw const value).cast(),
        )
    };
    Cf::created(made).ok_or(VtError::new("CFNumberCreate", -1))
}

/// A `CFString` of `text`.
fn string(text: &str) -> Result<Cf, VtError> {
    // SAFETY: `text`'s bytes, UTF-8, which the call copies.
    let made = unsafe {
        ffi::CFStringCreateWithBytes(
            ptr::null(),
            text.as_ptr(),
            isize::try_from(text.len()).unwrap_or(isize::MAX),
            ffi::kCFStringEncodingUTF8,
            0,
        )
    };
    Cf::created(made).ok_or(VtError::new("CFStringCreateWithBytes", -1))
}

/// A `CFData` holding a copy of `bytes`.
fn data(bytes: &[u8]) -> Result<Cf, VtError> {
    // SAFETY: `bytes` is live for its length, which the call copies.
    let made = unsafe {
        ffi::CFDataCreate(
            ptr::null(),
            bytes.as_ptr(),
            isize::try_from(bytes.len()).unwrap_or(isize::MAX),
        )
    };
    Cf::created(made).ok_or(VtError::new("CFDataCreate", -1))
}

/// A `CFArray` of `values`, each retained by it.
fn array(values: &[&Cf]) -> Result<Cf, VtError> {
    let pointers: Vec<*const c_void> = values.iter().map(|value| value.as_ptr()).collect();
    // SAFETY: `pointers` holds `values.len()` live objects, which the array retains (the CFType
    // callbacks, a static that lives for the process).
    let made = unsafe {
        ffi::CFArrayCreate(
            ptr::null(),
            pointers.as_ptr(),
            isize::try_from(pointers.len()).unwrap_or(isize::MAX),
            &raw const ffi::kCFTypeArrayCallBacks,
        )
    };
    Cf::created(made).ok_or(VtError::new("CFArrayCreate", -1))
}

/// Whether `object`, null or a live CoreFoundation object, is of the type `type_id` answers.
///
/// # Safety
/// `object` is null or a live CoreFoundation object.
unsafe fn is_type(object: *const c_void, type_id: unsafe extern "C" fn() -> ffi::CFTypeID) -> bool {
    // SAFETY: a live object (the caller's word); the type ID calls take nothing.
    !object.is_null() && unsafe { ffi::CFGetTypeID(object) == type_id() }
}

/// The text of `object` where it is a `CFString`; `None` for null or anything else.
///
/// # Safety
/// `object` is null or a live CoreFoundation object.
unsafe fn text_of(object: *const c_void) -> Option<String> {
    // SAFETY: as the caller says.
    if !unsafe { is_type(object, ffi::CFStringGetTypeID) } {
        return None;
    }
    // SAFETY: a live string; its UTF-16 length bounds its UTF-8 bytes at 4 a unit, with the NUL.
    let units = usize::try_from(unsafe { ffi::CFStringGetLength(object) }).ok()?;
    let mut buffer = vec![0u8; units.checked_mul(4)?.checked_add(1)?];
    // SAFETY: `buffer` holds its length in bytes, which the call writes at most.
    let done = unsafe {
        ffi::CFStringGetCString(
            object,
            buffer.as_mut_ptr(),
            isize::try_from(buffer.len()).ok()?,
            ffi::kCFStringEncodingUTF8,
        )
    };
    if done == 0 {
        return None;
    }
    let end = buffer.iter().position(|&b| b == 0)?;
    buffer.truncate(end);
    String::from_utf8(buffer).ok()
}

/// The bytes of `object` where it is a `CFData`; `None` for null or anything else.
///
/// # Safety
/// `object` is null or a live CoreFoundation object.
unsafe fn bytes_of(object: *const c_void) -> Option<Vec<u8>> {
    // SAFETY: as the caller says.
    if !unsafe { is_type(object, ffi::CFDataGetTypeID) } {
        return None;
    }
    // SAFETY: a live data object, whose bytes lie at its pointer for its length while it lives.
    unsafe {
        let length = usize::try_from(ffi::CFDataGetLength(object)).ok()?;
        let first = ffi::CFDataGetBytePtr(object);
        if length == 0 {
            return Some(Vec::new());
        }
        (!first.is_null()).then(|| std::slice::from_raw_parts(first, length).to_vec())
    }
}

/// The value of `key` in `dictionary` where both are live and the value is a `CFBoolean`.
///
/// # Safety
/// `dictionary` is null or a live CoreFoundation object; `key` a live one.
unsafe fn flag_in(dictionary: *const c_void, key: *const c_void) -> Option<bool> {
    // SAFETY: as the caller says; a dictionary's value is got, not copied, and read at once.
    unsafe {
        if !is_type(dictionary, ffi::CFDictionaryGetTypeID) {
            return None;
        }
        let value = ffi::CFDictionaryGetValue(dictionary, key);
        is_type(value, ffi::CFBooleanGetTypeID).then(|| ffi::CFBooleanGetValue(value) != 0)
    }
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
