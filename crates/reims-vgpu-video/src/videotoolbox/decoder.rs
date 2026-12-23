//! A VideoToolbox decompression session of one stream ([`Decoder`]), and the pictures it lands
//! ([`PixelBuffer`]) in IOSurfaces of its pool ([`Surface`]).

use std::ffi::c_void;
use std::ptr::{self, NonNull};

use crate::codec::encode::nal::push_length_prefixed;
use crate::core::fourcc::FourCc;
use crate::core::sync::Mutex;

use super::{Cf, Codec, Destination, VtError, checked, dictionary, ffi, number};

/// What the output callback hands the decode that waits for it: the picture's pixel buffer,
/// none for a frame VideoToolbox drops, or the status of a frame that did not decode.
type Output = Result<Option<Cf>, ffi::OSStatus>;

/// The slot the output callback writes, which the session's refcon points at.
#[derive(Default)]
struct Slot(Mutex<Option<Output>>);

/// VideoToolbox's output callback: the decoded frame's pixel buffer, retained, or its status,
/// into the [`Slot`] the session's refcon points at.
///
/// # Safety
/// `refcon` is the session's `Slot`, which outlives the session; `image` is null or a live
/// pixel buffer.
unsafe extern "C" fn output(
    refcon: *mut c_void,
    _source_frame: *mut c_void,
    status: ffi::OSStatus,
    _info: u32,
    image: ffi::CVPixelBufferRef,
    _presentation_time: ffi::CMTime,
    _presentation_duration: ffi::CMTime,
) {
    // SAFETY: the session's refcon is its decoder's boxed `Slot`, which the decoder drops only
    // after the session is invalidated, which ends its callbacks.
    let slot = unsafe { &*refcon.cast_const().cast::<Slot>() };
    let out = match status {
        // SAFETY: a live pixel buffer VideoToolbox hands the callback, or null.
        0 => Ok(unsafe { Cf::retained(image) }),
        status => Err(status),
    };
    *slot.0.lock() = Some(out);
}

/// A decompression session of one stream: its format description, made from its parameter
/// sets, and the session, whose pictures land as its [`Destination`] asks.
pub struct Decoder {
    session: Cf,
    format: Cf,
    /// The output callback's slot, boxed so that its address, the session's refcon, holds.
    slot: Box<Slot>,
}

impl Decoder {
    /// A session of `codec` whose stream starts with `parameter_sets` (NAL units without start
    /// codes: H.264's SPS and PPS, HEVC's VPS, SPS and PPS), landing its pictures as
    /// `destination` asks; on the hardware decoder alone where `hardware` says so, refused where
    /// the host has none that takes the stream.
    pub fn new(
        codec: Codec,
        parameter_sets: &[&[u8]],
        destination: &Destination,
        hardware: bool,
    ) -> Result<Self, VtError> {
        let format = format_description(codec, parameter_sets)?;
        // SAFETY: reads of the frameworks' constant keys and values, which live for the process.
        let (require_hardware, yes) = unsafe {
            (
                ffi::kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder,
                ffi::kCFBooleanTrue,
            )
        };
        let specification = match hardware {
            true => Some(dictionary(&[(require_hardware, yes)])?),
            false => None,
        };
        let attributes = destination_attributes(destination)?;
        let slot = Box::new(Slot::default());
        let record = ffi::VTDecompressionOutputCallbackRecord {
            decompression_output_callback: Some(output),
            decompression_output_ref_con: ptr::from_ref::<Slot>(&slot).cast_mut().cast(),
        };
        let mut session: ffi::VTDecompressionSessionRef = ptr::null();
        // SAFETY: the format, specification and attributes are live objects the call retains;
        // the record is copied; `session` takes the created session's retain.
        let status = unsafe {
            ffi::VTDecompressionSessionCreate(
                ptr::null(),
                format.as_ptr(),
                specification.as_ref().map_or(ptr::null(), Cf::as_ptr),
                attributes.as_ptr(),
                &raw const record,
                &raw mut session,
            )
        };
        checked("VTDecompressionSessionCreate", status)?;
        let session =
            Cf::created(session).ok_or(VtError::new("VTDecompressionSessionCreate", -1))?;
        Ok(Self {
            session,
            format,
            slot,
        })
    }

    /// Decodes the access unit of `units` (NAL units without start codes), and returns its
    /// picture once VideoToolbox has landed it: `None` for one that shows none.
    pub fn decode(&mut self, units: &[&[u8]]) -> Result<Option<PixelBuffer>, VtError> {
        let mut data = Vec::new();
        for unit in units {
            push_length_prefixed(&mut data, unit);
        }
        let sample = sample_buffer(&self.format, &data)?;
        *self.slot.0.lock() = None;
        let mut info = 0u32;
        // SAFETY: a live session and sample buffer; no source refcon; `info` is written.
        let status = unsafe {
            ffi::VTDecompressionSessionDecodeFrame(
                self.session.as_ptr(),
                sample.as_ptr(),
                0,
                ptr::null_mut(),
                &raw mut info,
            )
        };
        checked("VTDecompressionSessionDecodeFrame", status)?;
        // SAFETY: a live session.
        let status =
            unsafe { ffi::VTDecompressionSessionWaitForAsynchronousFrames(self.session.as_ptr()) };
        checked("VTDecompressionSessionWaitForAsynchronousFrames", status)?;
        match self.slot.0.lock().take() {
            None | Some(Ok(None)) => Ok(None),
            Some(Ok(Some(buffer))) => Ok(Some(PixelBuffer(buffer))),
            Some(Err(status)) => Err(VtError::new("the decoded frame", status)),
        }
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: a live session, invalidated once, which ends its output callbacks before the
        // slot goes.
        unsafe { ffi::VTDecompressionSessionInvalidate(self.session.as_ptr()) };
    }
}

/// The format description of a `codec` stream of `parameter_sets`, its samples' NAL units
/// behind four-byte lengths.
fn format_description(codec: Codec, parameter_sets: &[&[u8]]) -> Result<Cf, VtError> {
    let pointers: Vec<*const u8> = parameter_sets.iter().map(|set| set.as_ptr()).collect();
    let sizes: Vec<usize> = parameter_sets.iter().map(|set| set.len()).collect();
    let mut format: ffi::CMFormatDescriptionRef = ptr::null();
    let (call, status) = match codec {
        // SAFETY: `pointers` and `sizes` describe `parameter_sets`, which the call copies;
        // `format` takes the created description's retain.
        Codec::H264 => (
            "CMVideoFormatDescriptionCreateFromH264ParameterSets",
            unsafe {
                ffi::CMVideoFormatDescriptionCreateFromH264ParameterSets(
                    ptr::null(),
                    pointers.len(),
                    pointers.as_ptr(),
                    sizes.as_ptr(),
                    4,
                    &raw mut format,
                )
            },
        ),
        // SAFETY: as for H.264's; no extensions.
        Codec::Hevc => (
            "CMVideoFormatDescriptionCreateFromHEVCParameterSets",
            unsafe {
                ffi::CMVideoFormatDescriptionCreateFromHEVCParameterSets(
                    ptr::null(),
                    pointers.len(),
                    pointers.as_ptr(),
                    sizes.as_ptr(),
                    4,
                    ptr::null(),
                    &raw mut format,
                )
            },
        ),
    };
    checked(call, status)?;
    Cf::created(format).ok_or(VtError::new(call, -1))
}

/// The destination image buffer attributes of `destination`: its format, size, IOSurface
/// backing, and row and plane alignments.
fn destination_attributes(destination: &Destination) -> Result<Cf, VtError> {
    let signed = |n: u32| i32::try_from(n).unwrap_or(i32::MAX);
    let format = number(i32::from_ne_bytes(destination.pixel_format.0.to_ne_bytes()))?;
    let width = number(signed(destination.width))?;
    let height = number(signed(destination.height))?;
    let rows = number(signed(destination.bytes_per_row_alignment))?;
    let planes = number(signed(destination.plane_alignment))?;
    let surface = dictionary(&[])?;
    // SAFETY: reads of CoreVideo's constant keys, which live for the process.
    let keys = unsafe {
        [
            ffi::kCVPixelBufferPixelFormatTypeKey,
            ffi::kCVPixelBufferWidthKey,
            ffi::kCVPixelBufferHeightKey,
            ffi::kCVPixelBufferIOSurfacePropertiesKey,
            ffi::kCVPixelBufferBytesPerRowAlignmentKey,
            ffi::kCVPixelBufferPlaneAlignmentKey,
        ]
    };
    let values = [&format, &width, &height, &surface, &rows, &planes].map(Cf::as_ptr);
    // A size of 0 asks none: the stream's own.
    let sized = destination.width != 0 && destination.height != 0;
    let pairs: Vec<_> = (keys.into_iter().zip(values).enumerate())
        .filter(|&(n, _)| sized || !matches!(n, 1 | 2))
        .map(|(_, pair)| pair)
        .collect();
    dictionary(&pairs)
}

/// A sample buffer of `format` holding a copy of `data`, one sample of four-byte length-prefixed
/// NAL units.
fn sample_buffer(format: &Cf, data: &[u8]) -> Result<Cf, VtError> {
    let mut block: ffi::CMBlockBufferRef = ptr::null();
    // SAFETY: a block of `data.len()` bytes of the default allocator's, made now; `block`
    // takes its retain.
    let status = unsafe {
        ffi::CMBlockBufferCreateWithMemoryBlock(
            ptr::null(),
            ptr::null_mut(),
            data.len(),
            ptr::null(),
            ptr::null(),
            0,
            data.len(),
            ffi::kCMBlockBufferAssureMemoryNowFlag,
            &raw mut block,
        )
    };
    checked("CMBlockBufferCreateWithMemoryBlock", status)?;
    let block = Cf::created(block).ok_or(VtError::new("CMBlockBufferCreateWithMemoryBlock", -1))?;
    // SAFETY: `data` is live for the copy into the block's `data.len()` bytes.
    let status = unsafe {
        ffi::CMBlockBufferReplaceDataBytes(data.as_ptr().cast(), block.as_ptr(), 0, data.len())
    };
    checked("CMBlockBufferReplaceDataBytes", status)?;
    let size = data.len();
    let mut sample: ffi::CMSampleBufferRef = ptr::null();
    // SAFETY: a live block and format the sample retains; one sample of `size` bytes, no
    // timing; `sample` takes the created buffer's retain.
    let status = unsafe {
        ffi::CMSampleBufferCreateReady(
            ptr::null(),
            block.as_ptr(),
            format.as_ptr(),
            1,
            0,
            ptr::null(),
            1,
            &raw const size,
            &raw mut sample,
        )
    };
    checked("CMSampleBufferCreateReady", status)?;
    Cf::created(sample).ok_or(VtError::new("CMSampleBufferCreateReady", -1))
}

/// A pixel buffer, held until this goes: a picture VideoToolbox landed, or one of an encoder's
/// pool, which a source frame is written into before
/// [`Encoder::encode`](super::Encoder::encode) takes it.
pub struct PixelBuffer(pub(super) Cf);

impl PixelBuffer {
    /// Its CoreVideo pixel format.
    pub fn pixel_format(&self) -> FourCc {
        // SAFETY: a live pixel buffer.
        FourCc(unsafe { ffi::CVPixelBufferGetPixelFormatType(self.0.as_ptr()) })
    }

    /// Its width and height.
    pub fn size(&self) -> (usize, usize) {
        // SAFETY: a live pixel buffer.
        unsafe {
            (
                ffi::CVPixelBufferGetWidth(self.0.as_ptr()),
                ffi::CVPixelBufferGetHeight(self.0.as_ptr()),
            )
        }
    }

    /// The IOSurface its bytes lie in; `None` for a pixel buffer with none.
    pub fn surface(&self) -> Option<Surface> {
        // SAFETY: a live pixel buffer, whose surface (got, not copied) is retained for the
        // `Surface` to hold.
        unsafe { Cf::retained(ffi::CVPixelBufferGetIOSurface(self.0.as_ptr())) }.map(Surface)
    }
}

/// An IOSurface of VideoToolbox's pool, held until this goes.
pub struct Surface(pub(super) Cf);

/// Where one plane of a [`Surface`] lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfacePlane {
    /// Its first byte, from the surface's base address.
    pub offset: usize,
    /// Bytes from one row's start to the next's.
    pub bytes_per_row: usize,
    /// Its width, in elements.
    pub width: usize,
    /// Its rows.
    pub height: usize,
    /// Bytes an element.
    pub bytes_per_element: usize,
}

impl Surface {
    /// Its `IOSurfaceID`.
    pub fn id(&self) -> u32 {
        // SAFETY: a live surface.
        unsafe { ffi::IOSurfaceGetID(self.0.as_ptr()) }
    }

    /// The address of its first byte in this process.
    pub fn base_address(&self) -> Option<NonNull<u8>> {
        // SAFETY: a live surface.
        NonNull::new(unsafe { ffi::IOSurfaceGetBaseAddress(self.0.as_ptr()) }.cast())
    }

    /// The bytes of its allocation from its base address.
    pub fn alloc_size(&self) -> usize {
        // SAFETY: a live surface.
        unsafe { ffi::IOSurfaceGetAllocSize(self.0.as_ptr()) }
    }

    /// Its planes, in order; `None` where a plane lies before the base address.
    pub fn planes(&self) -> Option<Vec<SurfacePlane>> {
        let s = self.0.as_ptr();
        let base = self.base_address()?.as_ptr() as usize;
        // SAFETY: plain queries of a live surface's planes, each index below its count.
        unsafe {
            (0..ffi::IOSurfaceGetPlaneCount(s))
                .map(|p| {
                    let at = ffi::IOSurfaceGetBaseAddressOfPlane(s, p) as usize;
                    Some(SurfacePlane {
                        offset: at.checked_sub(base)?,
                        bytes_per_row: ffi::IOSurfaceGetBytesPerRowOfPlane(s, p),
                        width: ffi::IOSurfaceGetWidthOfPlane(s, p),
                        height: ffi::IOSurfaceGetHeightOfPlane(s, p),
                        bytes_per_element: ffi::IOSurfaceGetBytesPerElementOfPlane(s, p),
                    })
                })
                .collect()
        }
    }

    /// A second hold of it, for another owner: one more retain.
    pub fn retain(&self) -> Option<Surface> {
        // SAFETY: a live surface, retained once more for the new hold to release.
        unsafe { Cf::retained(self.0.as_ptr()) }.map(Surface)
    }

    /// Locks it for reading, until the lock goes.
    pub fn lock_read(&self) -> Result<SurfaceLock<'_>, VtError> {
        self.lock(ffi::kIOSurfaceLockReadOnly)
    }

    /// Locks it for writing, until the lock goes: its unlock tells the surface's other users
    /// that its bytes changed (its seed moves).
    pub fn lock_write(&self) -> Result<SurfaceLock<'_>, VtError> {
        self.lock(0)
    }

    fn lock(&self, options: u32) -> Result<SurfaceLock<'_>, VtError> {
        // SAFETY: a live surface; no seed asked.
        let status = unsafe { ffi::IOSurfaceLock(self.0.as_ptr(), options, ptr::null_mut()) };
        checked("IOSurfaceLock", status)?;
        Ok(SurfaceLock(self, options))
    }
}

/// A lock of a [`Surface`], for reading or for writing, released as it goes.
pub struct SurfaceLock<'a>(&'a Surface, u32);

impl Drop for SurfaceLock<'_> {
    fn drop(&mut self) {
        // SAFETY: the surface this locked with these options, unlocked once. An unlock's failure
        // leaves nothing to do.
        let _ = unsafe { ffi::IOSurfaceUnlock(self.0.0.as_ptr(), self.1, ptr::null_mut()) };
    }
}

#[cfg(test)]
mod tests {
    use reims_vgpu_video_conformance::md5::Md5;

    use super::*;
    use crate::codec::encode::nal::split_annex_b;
    use crate::codec::{h264, hevc};

    /// A unit's type: H.264's five bits after the forbidden bit, HEVC's six.
    fn unit_type(codec: Codec, unit: &[u8]) -> u8 {
        let first = unit.first().copied().unwrap_or(0);
        match codec {
            Codec::H264 => first & 0x1f,
            Codec::Hevc => (first >> 1) & 0x3f,
        }
    }

    /// Whether a unit is a parameter set: H.264's SPS (7) and PPS (8), HEVC's VPS (32), SPS
    /// (33) and PPS (34).
    fn parameter_set(codec: Codec, unit: &[u8]) -> bool {
        let t = unit_type(codec, unit);
        match codec {
            Codec::H264 => matches!(t, 7 | 8),
            Codec::Hevc => matches!(t, 32..=34),
        }
    }

    /// The MD5 of a picture's planes, each row's `width * bytes_per_element` bytes in order, as
    /// ffmpeg hashes a frame of the same format.
    fn picture_md5(picture: &PixelBuffer) -> String {
        let surface = picture.surface().expect("an IOSurface");
        let _lock = surface.lock_read().expect("a read lock");
        let base = surface.base_address().expect("a base address").as_ptr();
        let mut md5 = Md5::new();
        for plane in surface.planes().expect("its planes") {
            let row = plane.width * plane.bytes_per_element;
            for y in 0..plane.height {
                // SAFETY: the row lies inside the locked surface's plane.
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        base.add(plane.offset + y * plane.bytes_per_row),
                        row,
                    )
                };
                md5.update(bytes);
            }
        }
        md5.hex()
    }

    /// CoreMedia makes the format description of an HEVC stream whose parameter sets carry a
    /// prefix SEI unit beside its VPS, SPS and PPS, as an hvcC's arrays may (`paravirt` hands a
    /// guest's record's arrays to the arm whole), and VideoToolbox a session of it: the probe's
    /// sets of a 64x64 Main stream, and an SEI of one `user_data_unregistered` message.
    #[test]
    fn a_format_description_takes_a_prefix_sei_beside_the_parameter_sets() {
        let main = super::super::Offer {
            codec: Codec::Hevc,
            profile_idc: 1,
            chroma_format_idc: 1,
            bit_depth: 8,
        };
        let sets = super::super::probe::parameter_sets(&main).expect("the probe's sets");
        // A prefix SEI (type 39, layer 0, temporal ID 0) of a `user_data_unregistered` message
        // (payloadType 5) of 20 bytes, a UUID and four more, none zero, then the stop bit.
        let mut sei = vec![0x4e, 0x01, 0x05, 0x14];
        sei.extend((1..=20u8).map(|b| b.wrapping_mul(13) | 1));
        sei.push(0x80);
        let mut units: Vec<&[u8]> = sets.iter().map(Vec::as_slice).collect();
        let without = format_description(Codec::Hevc, &units).map(|_| ());
        units.push(&sei);
        let with = format_description(Codec::Hevc, &units).map(|_| ());
        eprintln!("format description: VPS, SPS and PPS {without:?}; with the SEI {with:?}");
        assert_eq!(without, Ok(()), "the VPS, SPS and PPS alone");
        assert_eq!(with, Ok(()), "CoreMedia took no prefix SEI beside them");
        let destination = Destination {
            pixel_format: FourCc::new(*b"420v"),
            width: 0,
            height: 0,
            bytes_per_row_alignment: 64,
            plane_alignment: 256,
        };
        let session = Decoder::new(Codec::Hevc, &units, &destination, false).map(|_| ());
        eprintln!("a session of them: {session:?}");
        assert_eq!(session, Ok(()), "VideoToolbox made no session of them");
    }

    /// The stream `RVG_VT_STREAM` names (Annex B: H.264 for a name ending `.264`, else HEVC),
    /// decoded on the hardware decoder into `RVG_VT_FORMAT` (`420v`, or `x420` for a 10-bit
    /// stream), each picture hashed against the lines of `RVG_VT_MD5`: ffmpeg's `framemd5` of
    /// the same stream in the same layout (`-pix_fmt nv12` or `p010le`).
    #[test]
    #[ignore = "needs VideoToolbox's hardware decoder and a stream: run on a Mac host"]
    fn a_stream_decodes_on_the_hardware_decoder_to_ffmpegs_frames() {
        let path = std::env::var("RVG_VT_STREAM").expect("RVG_VT_STREAM names a stream");
        let codec = if path.ends_with(".264") {
            Codec::H264
        } else {
            Codec::Hevc
        };
        let stream = std::fs::read(&path).expect("the stream");
        let md5s: Vec<String> = std::fs::read_to_string(
            std::env::var("RVG_VT_MD5").expect("RVG_VT_MD5 names its frames' MD5s"),
        )
        .expect("the MD5s")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| line.rsplit(',').next().map(|md5| md5.trim().to_owned()))
        .collect();
        let format = std::env::var("RVG_VT_FORMAT").unwrap_or_else(|_| "420v".to_owned());
        let format = FourCc(u32::from_be_bytes(
            format.as_bytes().try_into().expect("4 bytes"),
        ));
        let units = match codec {
            Codec::H264 => h264::nal::access_units(&stream),
            Codec::Hevc => hevc::nal::access_units(&stream),
        };
        let sets: Vec<&[u8]> = split_annex_b(&stream)
            .into_iter()
            .filter(|unit| parameter_set(codec, unit))
            .collect();
        let mut decoder: Option<Decoder> = None;
        let mut got = Vec::new();
        for au in units {
            let units: Vec<&[u8]> = split_annex_b(au)
                .into_iter()
                .filter(|unit| !parameter_set(codec, unit))
                .collect();
            if units.is_empty() {
                continue;
            }
            let decoder = match &mut decoder {
                Some(decoder) => decoder,
                None => {
                    let destination = Destination {
                        pixel_format: format,
                        width: 0,
                        height: 0,
                        bytes_per_row_alignment: 64,
                        plane_alignment: 256,
                    };
                    decoder.insert(
                        Decoder::new(codec, &sets, &destination, true).expect("a hardware session"),
                    )
                }
            };
            if let Some(picture) = decoder.decode(&units).expect("a decode") {
                got.push(picture_md5(&picture));
            }
        }
        // The session lands pictures in decode order, ffmpeg's lines are in display order: the
        // two are compared as sets of frames.
        let (mut got, mut want) = (got, md5s);
        got.sort();
        want.sort();
        assert_eq!(got, want, "every frame, decoded alike");
    }
}
