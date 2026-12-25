//! A VideoToolbox decompression session of one stream ([`Decoder`]), and the pictures it lands
//! ([`PixelBuffer`]) in IOSurfaces of its pool ([`Surface`]).

use std::borrow::Cow;
use std::ffi::c_void;
use std::ptr::{self, NonNull};

use crate::codec::av1::{obu, sequence::SequenceHeader};
use crate::codec::encode::nal::push_length_prefixed;
use crate::codec::hevc::nal::{NalUnit, nal_type};
use crate::codec::vp9;
use crate::core::backend::PixelFormat;
use crate::core::fourcc::FourCc;
use crate::core::sync::Mutex;

use super::{
    Cf, Codec, Destination, VtError, checked, data, dictionary, ffi, number, register_vp9, string,
};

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
/// sets, or for VP9 from its destination, and the session, whose pictures land as its
/// [`Destination`] asks.
pub struct Decoder {
    codec: Codec,
    session: Cf,
    format: Cf,
    /// The output callback's slot, boxed so that its address, the session's refcon, holds.
    slot: Box<Slot>,
}

impl Decoder {
    /// A session of `codec` whose stream starts with `parameter_sets` (NAL units without start
    /// codes: H.264's SPS and PPS, HEVC's VPS, SPS and PPS; AV1's sequence header OBU; VP9 has
    /// none), landing its pictures as `destination` asks, whose size is a VP9 or AV1 stream's too,
    /// and whose format a VP9 stream's; on the hardware decoder alone where `hardware` says so,
    /// refused where the host has none that takes the stream.
    pub fn new(
        codec: Codec,
        parameter_sets: &[&[u8]],
        destination: &Destination,
        hardware: bool,
    ) -> Result<Self, VtError> {
        let format = format_description(codec, parameter_sets, destination)?;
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
            codec,
            session,
            format,
            slot,
        })
    }

    /// Decodes the access unit of `units` (NAL units without start codes; for VP9 and AV1 the one
    /// sample, whole), and returns its picture once VideoToolbox has landed it: `None` for one that
    /// shows none.
    pub fn decode(&mut self, units: &[&[u8]]) -> Result<Option<PixelBuffer>, VtError> {
        let mut data = Vec::new();
        for unit in units {
            match self.codec {
                Codec::H264 | Codec::Hevc => push_length_prefixed(&mut data, unit),
                Codec::Vp9 | Codec::Av1 => data.extend_from_slice(unit),
            }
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
/// behind four-byte lengths; of a VP9 or an AV1 stream, of `destination`'s size.
fn format_description(
    codec: Codec,
    parameter_sets: &[&[u8]],
    destination: &Destination,
) -> Result<Cf, VtError> {
    let sets: Vec<Cow<'_, [u8]>> = match codec {
        Codec::Hevc => of_the_layers_there(parameter_sets),
        _ => parameter_sets.iter().map(|&set| set.into()).collect(),
    };
    let pointers: Vec<*const u8> = sets.iter().map(|set| set.as_ptr()).collect();
    let sizes: Vec<usize> = sets.iter().map(|set| set.len()).collect();
    let mut format: ffi::CMFormatDescriptionRef = ptr::null();
    let (call, status) = match codec {
        // SAFETY: `pointers` and `sizes` describe `sets`, which the call copies;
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
        Codec::Vp9 => {
            register_vp9();
            let record = vpcc_of(destination.pixel_format).map(Vec::from);
            return described_by(codec, "vpcC", record.as_deref(), destination);
        }
        Codec::Av1 => {
            let record = parameter_sets
                .first()
                .and_then(|sequence| av1c_of(sequence));
            return described_by(codec, "av1C", record.as_deref(), destination);
        }
    };
    checked(call, status)?;
    Cf::created(format).ok_or(VtError::new(call, -1))
}

/// An HEVC stream's `parameter_sets`, its VPS said to be of one layer where no SPS or PPS of a layer
/// above the base is among them. An arm64 guest's VideoToolbox decodes a video with transparency as
/// two streams, its colour and its alpha, each of a base layer alone behind the whole video's VPS,
/// which says two layers. Of such sets the host's VideoToolbox makes a description that says the
/// stream holds alpha, and refuses a session of it (-12713, measured on an M3 Max, macOS 27); with
/// the VPS of one layer it makes one, on the hardware decoder, and decodes each of the two. Only the
/// count of layers changes: the VPS's extension, which says what the second layer is, stays with
/// its flag, and VideoToolbox passes over it (measured, the same). A stream with both layers'
/// sets, which it decodes, goes as it is.
fn of_the_layers_there<'a>(parameter_sets: &[&'a [u8]]) -> Vec<Cow<'a, [u8]>> {
    let is = |set: &[u8], what: fn(&NalUnit<'_>) -> bool| {
        NalUnit::new(set).is_ok_and(|unit| what(&unit))
    };
    let above_the_base = |unit: &NalUnit<'_>| {
        matches!(unit.unit_type(), nal_type::SPS | nal_type::PPS) && unit.layer_id() != 0
    };
    let more_layers = (parameter_sets.iter()).any(|set| is(set, above_the_base));
    (parameter_sets.iter())
        .map(|&set| {
            let mut set = Cow::Borrowed(set);
            // vps_max_layers_minus1: the six bits after the header's two bytes and the VPS's first
            // six, whose last two are ones (7.3.2.1), so that no start code is made of them.
            let vps = is(&set, |unit| unit.unit_type() == nal_type::VPS);
            if let (true, false, Some(&[high, low])) = (vps, more_layers, set.get(2..4)) {
                let one = [high & !0x03, low & !0xf0];
                if one != [high, low]
                    && let Some(bytes) = set.to_mut().get_mut(2..4)
                {
                    bytes.copy_from_slice(&one);
                }
            }
            set
        })
        .collect()
}

/// The format description of the `codec` stream whose pictures land in `destination`: its size,
/// and its `record`, as the `atom` an app's own description carries it in; a stream of no record
/// is of a format the host doesn't take.
fn described_by(
    codec: Codec,
    atom: &str,
    record: Option<&[u8]>,
    destination: &Destination,
) -> Result<Cf, VtError> {
    const CALL: &str = "CMVideoFormatDescriptionCreate";
    let record = record.ok_or(VtError::new(CALL, UNSUPPORTED_FORMAT))?;
    let (atom, record) = (string(atom)?, data(record)?);
    let atoms = dictionary(&[(atom.as_ptr(), record.as_ptr())])?;
    // SAFETY: a read of CoreMedia's constant key, which lives for the process.
    let key = unsafe { ffi::kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms };
    let extensions = dictionary(&[(key, atoms.as_ptr())])?;
    let signed = |n: u32| i32::try_from(n).unwrap_or(i32::MAX);
    let mut format: ffi::CMFormatDescriptionRef = ptr::null();
    // SAFETY: the extensions are a live dictionary the call copies; `format` takes the created
    // description's retain.
    let status = unsafe {
        ffi::CMVideoFormatDescriptionCreate(
            ptr::null(),
            codec.codec_type(),
            signed(destination.width),
            signed(destination.height),
            extensions.as_ptr(),
            &raw mut format,
        )
    };
    checked(CALL, status)?;
    Cf::created(format).ok_or(VtError::new(CALL, -1))
}

/// `kVTVideoDecoderUnsupportedDataFormatErr`.
const UNSUPPORTED_FORMAT: i32 = -12910;

/// The `vpcC` payload (`codec::vp9::config`) of the VP9 stream whose pictures `format` is the
/// format of: Profile 0 at 8 bits or Profile 2 at 10, 4:2:0, in the format's range, so that
/// VideoToolbox converts none, at the top level, its colour unspecified; `None` for a format of
/// neither.
fn vpcc_of(format: FourCc) -> Option<[u8; 12]> {
    let (profile, depth, full_range) = match PixelFormat::from_fourcc(format)? {
        PixelFormat::Nv12VideoRange => (0, 8, 0),
        PixelFormat::Nv12FullRange => (0, 8, 1),
        PixelFormat::P010VideoRange => (2, 10, 0),
        PixelFormat::P010FullRange => (2, 10, 1),
        _ => return None,
    };
    // Version 1 and its flags; the profile and level; the depth in four bits, 4:2:0 with chroma
    // colocated (1) in three and the range in one; three unspecified colour codes (2); and no
    // initialization data.
    let level = u8::try_from(vp9::TOP_LEVEL).ok()?;
    let packed = (depth << 4) | (1 << 1) | full_range;
    Some([1, 0, 0, 0, profile, level, packed, 2, 2, 2, 0, 0])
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

/// The sequence header OBU of `sample`, OBUs in the low overhead format, as an AV1 stream's one
/// parameter set: the last of them, with its size and no extension; `None` for a sample that has
/// none, or whose OBUs do not read.
pub fn av1_sequence(sample: &[u8]) -> Option<Vec<u8>> {
    let mut sequence = None;
    for unit in obu::obus(sample) {
        let unit = unit.ok()?;
        if unit.obu_type == obu::SEQUENCE_HEADER {
            sequence = Some(unit.payload);
        }
    }
    let payload = sequence?;
    // The type in four bits, no extension and a size (`leb128()`).
    let mut out = vec![(obu::SEQUENCE_HEADER << 3) | 2];
    let mut size = payload.len();
    while size > 0x7f {
        out.push(0x80 | u8::try_from(size & 0x7f).ok()?);
        size >>= 7;
    }
    out.push(u8::try_from(size).ok()?);
    out.extend_from_slice(payload);
    Some(out)
}

/// The `av1C` payload (`codec::av1`'s `DecoderConfiguration`) of the AV1 stream of `sequence`,
/// its sequence header OBU; `None` for one that does not read.
fn av1c_of(sequence: &[u8]) -> Option<Vec<u8>> {
    let header = obu::obus(sequence).next()?.ok()?;
    let header = SequenceHeader::parse(header.payload).ok()?;
    let (point, color) = (header.operating_points.first()?, &header.color);
    let bit = |set: bool, at: u8| u8::from(set) << at;
    // The marker and version 1; the profile and level; the tier, depth, subsampling and siting;
    // no presentation delay; and the sequence header as the record's OBUs.
    let mut record = vec![
        0x81,
        (header.seq_profile << 5) | point.seq_level_idx,
        bit(point.seq_tier, 7)
            | bit(color.bit_depth > 8, 6)
            | bit(color.bit_depth > 10, 5)
            | bit(color.mono_chrome, 4)
            | bit(color.subsampling_x, 3)
            | bit(color.subsampling_y, 2)
            | color.chroma_sample_position,
        0,
    ];
    record.extend_from_slice(sequence);
    Some(record)
}

/// A sample buffer of `format` holding a copy of `data`, one sample: four-byte length-prefixed
/// NAL units, or VP9's or AV1's as it is.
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
    use crate::codec::encode::bits::BitWriter;
    use crate::codec::encode::nal::{escape, split_annex_b};
    use crate::codec::vp9::config::VpCodecConfiguration;
    use crate::codec::vp9::tests::{
        LAYERS_IVF, LAYERS_MD5, PROFILE_0_IVF, PROFILE_0_MD5, PROFILE_2_IVF, PROFILE_2_MD5,
        RESIZE_IVF, RESIZE_MD5, RESIZE_SIZES, ivf_frames,
    };
    use crate::codec::{av1, h264, hevc};

    /// A unit's type: H.264's five bits after the forbidden bit, HEVC's six.
    fn unit_type(codec: Codec, unit: &[u8]) -> u8 {
        let first = unit.first().copied().unwrap_or(0);
        match codec {
            Codec::H264 => first & 0x1f,
            Codec::Hevc => (first >> 1) & 0x3f,
            Codec::Vp9 | Codec::Av1 => unreachable!("no NAL units"),
        }
    }

    /// Whether a unit is a parameter set: H.264's SPS (7) and PPS (8), HEVC's VPS (32), SPS
    /// (33) and PPS (34).
    fn parameter_set(codec: Codec, unit: &[u8]) -> bool {
        let t = unit_type(codec, unit);
        match codec {
            Codec::H264 => matches!(t, 7 | 8),
            Codec::Hevc => matches!(t, 32..=34),
            Codec::Vp9 | Codec::Av1 => false,
        }
    }

    /// A destination of `format` at `size`, as the guest's decoder asks one.
    fn landing(format: [u8; 4], (width, height): (u32, u32)) -> Destination {
        Destination {
            pixel_format: FourCc::new(format),
            width,
            height,
            bytes_per_row_alignment: 64,
            plane_alignment: 256,
        }
    }

    /// Each format a VP9 stream's pictures land in here is described by the record of its own
    /// profile, depth and range, which the paravirtual sessions' own reader takes; a format of no
    /// VP9 profile VideoToolbox decodes has none, and makes no session.
    #[test]
    fn a_vp9_streams_record_is_its_formats() {
        for (format, profile, bit_depth, full_range) in [
            (*b"420v", 0, 8, false),
            (*b"420f", 0, 8, true),
            (*b"x420", 2, 10, false),
            (*b"xf20", 2, 10, true),
        ] {
            let record = vpcc_of(FourCc::new(format)).expect("a record");
            let read = VpCodecConfiguration::parse(&record).expect("a vpcC");
            assert_eq!(read.profile, profile);
            assert_eq!(read.bit_depth, bit_depth);
            assert_eq!(read.full_range, full_range);
            assert!(read.is_4_2_0());
            assert_eq!(vp9::check_supported(&read), Ok(()));
        }
        for format in [*b"tv20", *b"444v", *b"x422", *b"BGRA"] {
            assert_eq!(vpcc_of(FourCc::new(format)), None);
            let refused = format_description(Codec::Vp9, &[], &landing(format, (640, 360)));
            let refused = refused.map(|_| ());
            assert_eq!(refused.expect_err("refused").status, UNSUPPORTED_FORMAT);
        }
    }

    /// libvpx's streams of Profile 0 and Profile 2 at 10 bits, superframes of a hidden frame and a
    /// shown one among them, decode on the hardware decoder to libvpx's frames, in order, one a
    /// sample, and a Profile 0 stream into a full-range surface with its bytes as they are.
    #[test]
    #[ignore = "needs VideoToolbox's hardware decoder: run on a Mac host"]
    fn vp9_streams_decode_on_the_hardware_decoder_to_libvpxs_frames() {
        for (format, ivf, md5s) in [
            (*b"420v", PROFILE_0_IVF, PROFILE_0_MD5),
            (*b"420f", PROFILE_0_IVF, PROFILE_0_MD5),
            (*b"x420", PROFILE_2_IVF, PROFILE_2_MD5),
        ] {
            let destination = landing(format, (640, 360));
            let mut decoder =
                Decoder::new(Codec::Vp9, &[], &destination, true).expect("a hardware session");
            let got: Vec<String> = (ivf_frames(ivf).into_iter())
                .map(|sample| {
                    let picture = decoder.decode(&[sample]).expect("a decode");
                    let picture = picture.expect("a picture a sample");
                    assert_eq!(picture.pixel_format(), FourCc::new(format));
                    picture_md5(&picture)
                })
                .collect();
            let want: Vec<&str> = md5s.lines().collect();
            assert_eq!(got, want, "{}", FourCc::new(format));
        }
    }

    /// What the hardware decoder answers of a VP9 stream that is not one size from its key frame
    /// on ([`super::super`]'s doc): a stream started past its key frame fails each frame as bad
    /// data until a key frame, from which each lands in the same session; one whose inter frames
    /// change size fails from the first of another size than the session's on, and a new session
    /// at that size, with no key frame, fails too.
    #[test]
    #[ignore = "needs VideoToolbox's hardware decoder: run on a Mac host"]
    fn the_hardware_decoder_answers_a_vp9_frame_it_cannot_decode_as_bad_data() {
        let session = |size| {
            Decoder::new(Codec::Vp9, &[], &landing(*b"420v", size), true).expect("a session")
        };
        let answer = |decoder: &mut Decoder, sample: &[u8]| {
            (decoder.decode(&[sample]))
                .map(|picture| picture.map(|picture| picture_md5(&picture)))
                .map_err(|error| error.status)
        };
        let frames = ivf_frames(PROFILE_0_IVF);
        let mut late = session((640, 360));
        let started_late: Vec<_> = (frames[1..].iter())
            .map(|sample| answer(&mut late, sample))
            .collect();
        eprintln!("started past the key frame: {started_late:?}");
        let from_the_key: Vec<_> = (frames.iter())
            .map(|sample| answer(&mut late, sample))
            .collect();

        let frames = ivf_frames(RESIZE_IVF);
        let md5s: Vec<&str> = RESIZE_MD5.lines().collect();
        let [(_, first), (changed, second), ..] = RESIZE_SIZES;
        let mut one = session(first);
        let resized: Vec<_> = (frames.iter())
            .map(|sample| answer(&mut one, sample))
            .collect();
        eprintln!("sizes that change: {resized:?}");
        let anew = answer(&mut session(second), frames[changed]);
        eprintln!("a new session at the second size: {anew:?}");

        let mut layers = session((640, 360));
        let layered: Vec<_> = (ivf_frames(LAYERS_IVF).into_iter())
            .map(|sample| answer(&mut layers, sample))
            .collect();
        let same = (layered.iter().zip(LAYERS_MD5.lines()))
            .filter(|(got, want)| matches!(got, Ok(Some(md5)) if md5 == want))
            .count();
        eprintln!(
            "spatial layers: {same} of {} the largest: {layered:?}",
            layered.len()
        );

        assert!(started_late.iter().all(|got| *got == Err(BAD_DATA)));
        for (got, want) in from_the_key.iter().zip(PROFILE_0_MD5.lines()) {
            assert_eq!(*got, Ok(Some(want.to_owned())), "from the key frame on");
        }
        for (n, got) in resized.iter().enumerate() {
            let want = if n < changed {
                Ok(Some(md5s[n].to_owned()))
            } else {
                Err(BAD_DATA)
            };
            assert_eq!(*got, want, "frame {n}");
        }
        assert_eq!(anew, Err(BAD_DATA));
    }

    /// The record written of each of our AV1 streams reads back as its own sequence header says,
    /// that header its one OBU, whatever OBUs stand beside it in the sample; a sample with no
    /// sequence header has none.
    #[test]
    fn an_av1_streams_record_is_its_sequence_headers() {
        for stream in av1::tests::STREAMS {
            let samples = av1::tests::samples(stream.ivf);
            let sequence = av1_sequence(samples[0]).expect("a sequence header");
            let record = av1c_of(&sequence).expect("a record");
            let read = av1::DecoderConfiguration::parse(&record).expect("an av1C");
            assert_eq!(read.bit_depth(), stream.bit_depth, "{}", stream.name);
            assert_eq!(read.config_obus, sequence, "{}", stream.name);
            assert_eq!(av1::check_record(&read).is_ok(), read.seq_profile == 0);
            let header = obu::obus(&sequence).next().expect("an OBU").expect("reads");
            assert_eq!(header.obu_type, obu::SEQUENCE_HEADER);
            let header = SequenceHeader::parse(header.payload).expect("a header");
            assert_eq!(read.seq_profile, header.seq_profile);
            assert_eq!(read.chroma_subsampling_x, header.color.subsampling_x);
            assert_eq!(read.chroma_subsampling_y, header.color.subsampling_y);
            assert_eq!(av1_sequence(&sequence), Some(sequence));
        }
        assert_eq!(av1_sequence(&[0x12, 0x00]), None, "a temporal delimiter");
        assert_eq!(
            av1_sequence(&[0x0a, 0x05, 0x00]),
            None,
            "an OBU past its end"
        );
    }

    /// Our AV1 streams decode on the hardware decoder to dav1d's frames, film grain applied, in
    /// the decoder's order, as an MP4 track carries their samples. VideoToolbox makes no hardware
    /// session of the 98x62 one: it answers `kVTVideoDecoderMalfunctionErr`. The arm asks that
    /// before a guest's session starts ([`super::super::hardware_takes`]), so the guest's app is
    /// refused its session, as an app on the Mac is.
    #[test]
    #[ignore = "needs VideoToolbox's hardware decoder of AV1: run on a Mac host that has one"]
    fn av1_streams_decode_on_the_hardware_decoder_to_dav1ds_frames() {
        assert!(super::super::hardware_decodes(Codec::Av1), "no AV1 here");
        let (mut wrong, mut refused) = (Vec::new(), Vec::new());
        for stream in av1::tests::STREAMS.iter().filter(|s| s.decodes) {
            let format = if stream.bit_depth > 8 {
                *b"x420"
            } else {
                *b"420v"
            };
            let samples: Vec<Vec<u8>> = (av1::tests::samples(stream.ivf).into_iter())
                .map(av1::tests::without_temporal_delimiters)
                .collect();
            let sequence = av1_sequence(&samples[0]).expect("a sequence header");
            let destination = landing(format, stream.size);
            let mut decoder = match Decoder::new(Codec::Av1, &[&sequence], &destination, true) {
                Ok(decoder) => decoder,
                Err(error) => {
                    eprintln!("{}, {:?}: {error}", stream.name, stream.size);
                    refused.push((stream.name, error.status));
                    continue;
                }
            };
            let got: Vec<Result<Option<String>, i32>> = (samples.iter())
                .map(|sample| {
                    (decoder.decode(&[sample]))
                        .map(|picture| picture.map(|picture| picture_md5(&picture)))
                        .map_err(|error| error.status)
                })
                .collect();
            let shown: Vec<&str> = (got.iter())
                .filter_map(|got| got.as_ref().ok()?.as_deref())
                .collect();
            let failed: Vec<i32> = got.iter().filter_map(|got| got.clone().err()).collect();
            let want = av1::tests::md5s(stream.md5);
            let same = shown.iter().zip(&want).filter(|(a, b)| a == b).count();
            eprintln!(
                "{}: {} samples, {} shown, {same} of {} the same, failed {failed:?}",
                stream.name,
                samples.len(),
                shown.len(),
                want.len()
            );
            if shown != want {
                wrong.push(stream.name);
            }
        }
        assert_eq!(wrong, Vec::<&str>::new());
        assert_eq!(refused, [("aom-odd", -12911)]);
    }

    /// `kVTVideoDecoderBadDataErr`.
    const BAD_DATA: i32 = -12909;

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
        let sets = super::super::probe::parameter_sets(&main, (64, 64)).expect("the probe's sets");
        // A prefix SEI (type 39, layer 0, temporal ID 0) of a `user_data_unregistered` message
        // (payloadType 5) of 20 bytes, a UUID and four more, none zero, then the stop bit.
        let mut sei = vec![0x4e, 0x01, 0x05, 0x14];
        sei.extend((1..=20u8).map(|b| b.wrapping_mul(13) | 1));
        sei.push(0x80);
        let mut units: Vec<&[u8]> = sets.iter().map(Vec::as_slice).collect();
        let destination = landing(*b"420v", (0, 0));
        let without = format_description(Codec::Hevc, &units, &destination).map(|_| ());
        units.push(&sei);
        let with = format_description(Codec::Hevc, &units, &destination).map(|_| ());
        eprintln!("format description: VPS, SPS and PPS {without:?}; with the SEI {with:?}");
        assert_eq!(without, Ok(()), "the VPS, SPS and PPS alone");
        assert_eq!(with, Ok(()), "CoreMedia took no prefix SEI beside them");
        let session = Decoder::new(Codec::Hevc, &units, &destination, false).map(|_| ());
        eprintln!("a session of them: {session:?}");
        assert_eq!(session, Ok(()), "VideoToolbox made no session of them");
    }

    /// The VPS of a 64x64 Main stream of two layers, the second its alpha (AuxId 1): F.7.3.2.1's,
    /// of the values `h265::alphaVps` writes in the guest's bundle.
    fn alpha_vps() -> Vec<u8> {
        let mut w = BitWriter::new();
        w.u(4, 0); // vps_video_parameter_set_id
        w.u(2, 0b11); // vps_base_layer_internal_flag, vps_base_layer_available_flag
        w.u(6, 1); // vps_max_layers_minus1
        w.u(3, 0); // vps_max_sub_layers_minus1
        w.flag(true); // vps_temporal_id_nesting_flag
        w.u(16, 0xffff); // vps_reserved_0xffff_16bits
        w.u(8, 1); // general_profile_space, general_tier_flag, general_profile_idc: Main
        w.u(32, 0x6000_0000); // general_profile_compatibility_flag: Main and Main 10
        w.u(16, 0x9000); // progressive, frame-only
        w.u(32, 0);
        w.u(8, 90); // general_level_idc
        w.flag(true); // vps_sub_layer_ordering_info_present_flag
        w.ue(1); // vps_max_dec_pic_buffering_minus1
        w.ue(0); // vps_max_num_reorder_pics
        w.ue(0); // vps_max_latency_increase_plus1
        w.u(6, 1); // vps_max_layer_id
        w.ue(0); // vps_num_layer_sets_minus1
        w.flag(false); // vps_timing_info_present_flag
        w.flag(true); // vps_extension_flag
        while !w.byte_aligned() {
            w.flag(true); // vps_extension_alignment_bit_equal_to_one
        }
        w.u(8, 90); // profile_tier_level(0, 0): layer 0's level
        w.flag(false); // splitting_flag
        w.u(16, 1 << 12); // scalability_mask_flag: AuxId alone
        w.u(3, 0); // dimension_id_len_minus1
        w.flag(true); // vps_nuh_layer_id_present_flag
        w.u(6, 1); // layer_id_in_nuh[1]
        w.u(1, 1); // dimension_id[1][0]: AUX_ALPHA
        w.u(4, 0); // view_id_len
        w.flag(false); // direct_dependency_flag
        w.ue(1); // num_add_layer_sets
        w.u(1, 1); // highest_layer_idx_plus1
        w.flag(false); // vps_sub_layers_max_minus1_present_flag
        w.flag(false); // max_tid_ref_present_flag
        w.flag(false); // default_ref_layers_active_flag
        w.ue(1); // vps_num_profile_tier_level_minus1
        w.ue(0); // num_add_olss
        w.u(2, 0); // default_output_layer_idc
        w.flag(true); // output_layer_flag
        w.u(1, 1); // profile_tier_level_idx
        w.ue(0); // vps_num_rep_formats_minus1
        w.u(16, 64); // pic_width_vps_in_luma_samples
        w.u(16, 64); // pic_height_vps_in_luma_samples
        w.flag(true); // chroma_and_bit_depth_vps_present_flag
        w.u(2, 1); // chroma_format_vps_idc
        w.u(8, 0); // bit_depth_vps_luma_minus8, bit_depth_vps_chroma_minus8
        w.flag(false); // conformance_window_vps_flag
        w.flag(true); // max_one_active_ref_layer_flag
        w.flag(true); // vps_poc_lsb_aligned_flag
        w.flag(true); // poc_lsb_not_present_flag
        w.flag(false); // sub_layer_flag_info_present_flag
        w.ue(1); // max_vps_dec_pic_buffering_minus1
        w.ue(0); // max_vps_num_reorder_pics
        w.ue(0); // max_vps_latency_increase_plus1
        w.ue(0); // direct_dep_type_len_minus2
        w.flag(false); // direct_dependency_all_layers_flag
        w.ue(0); // vps_non_vui_extension_length
        w.flag(false); // vps_vui_present_flag
        w.flag(false); // vps_extension2_flag
        w.trailing_bits();
        escape(&[0x40, 0x01], &w.into_bytes())
    }

    /// The probe's sets of a 64x64 Main stream behind [`alpha_vps`]: either stream of a video with
    /// transparency as an arm64 guest's VideoToolbox splits it.
    fn one_of_two_layers() -> Vec<Vec<u8>> {
        let main = super::super::Offer {
            codec: Codec::Hevc,
            profile_idc: 1,
            chroma_format_idc: 1,
            bit_depth: 8,
        };
        let sets = super::super::probe::parameter_sets(&main, (64, 64)).expect("the probe's sets");
        let [_, sps, pps] = <[Vec<u8>; 3]>::try_from(sets).expect("a VPS, an SPS and a PPS");
        vec![alpha_vps(), sps, pps]
    }

    /// VideoToolbox makes a session of one layer's stream whose VPS says two, a video's colour or
    /// its alpha on an arm64 guest: with the VPS as it came it refuses one (-12713), and no
    /// picture of a video with transparency showed.
    #[test]
    fn one_layer_of_a_video_with_alpha_makes_a_session() {
        let sets = one_of_two_layers();
        let units: Vec<&[u8]> = sets.iter().map(Vec::as_slice).collect();
        let session = Decoder::new(Codec::Hevc, &units, &landing(*b"420v", (64, 64)), false);
        assert_eq!(session.map(|_| ()), Ok(()));
    }

    /// Only a VPS of more layers than the sets have is written again, in its count of layers
    /// alone, its extension and the extension's flag left: with an SPS or a PPS of the second layer
    /// beside it, or of one layer, each set goes as it came.
    #[test]
    fn a_vps_says_the_layers_whose_sets_are_there() {
        let sets = one_of_two_layers();
        let mut units: Vec<&[u8]> = sets.iter().map(Vec::as_slice).collect();
        let written = of_the_layers_there(&units);
        let mut want = sets.clone();
        assert_eq!(want[0][2..4], [0x0c, 0x11], "two layers");
        want[0][3] = 0x01;
        assert_eq!(written, want);
        let plain: Vec<&[u8]> = want.iter().map(Vec::as_slice).collect();
        assert_eq!(of_the_layers_there(&plain), plain, "one layer's");
        for second in [&[0x42, 0x09, 0x01][..], &[0x44, 0x09, 0x48]] {
            units.push(second);
            assert_eq!(of_the_layers_there(&units), units, "both layers'");
            units.pop();
        }
        let cut = [&[0x40, 0x01, 0x0c][..]];
        assert_eq!(of_the_layers_there(&cut), cut, "a VPS cut short");
    }

    /// The picture size an IVF file's header names.
    fn ivf_size(file: &[u8]) -> (u32, u32) {
        let at = |n: usize| u32::from(u16::from_le_bytes([file[n], file[n + 1]]));
        (at(12), at(14))
    }

    /// The stream `RVG_VT_STREAM` names (VP9 in IVF for a name ending `.ivf`, else Annex B: H.264
    /// for a name ending `.264`, else HEVC), decoded on the hardware decoder into
    /// `RVG_VT_FORMAT` (`420v`, or `x420` for a 10-bit stream), each picture hashed against the
    /// lines of `RVG_VT_MD5`: ffmpeg's `framemd5` of the same stream in the same layout
    /// (`-pix_fmt nv12` or `p010le`).
    #[test]
    #[ignore = "needs VideoToolbox's hardware decoder and a stream: run on a Mac host"]
    fn a_stream_decodes_on_the_hardware_decoder_to_ffmpegs_frames() {
        let path = std::env::var("RVG_VT_STREAM").expect("RVG_VT_STREAM names a stream");
        let codec = match path.rsplit('.').next() {
            Some("ivf") => Codec::Vp9,
            Some("264") => Codec::H264,
            _ => Codec::Hevc,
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
        let (units, sets, size) = match codec {
            Codec::H264 => (
                h264::nal::access_units(&stream),
                split_annex_b(&stream),
                (0, 0),
            ),
            Codec::Hevc => (
                hevc::nal::access_units(&stream),
                split_annex_b(&stream),
                (0, 0),
            ),
            Codec::Vp9 | Codec::Av1 => (ivf_frames(&stream), Vec::new(), ivf_size(&stream)),
        };
        let sets: Vec<&[u8]> = (sets.into_iter())
            .filter(|unit| parameter_set(codec, unit))
            .collect();
        let destination = Destination {
            pixel_format: format,
            ..landing(*b"420v", size)
        };
        let mut decoder: Option<Decoder> = None;
        let mut got = Vec::new();
        for au in units {
            let units: Vec<&[u8]> = match codec {
                Codec::H264 | Codec::Hevc => (split_annex_b(au).into_iter())
                    .filter(|unit| !parameter_set(codec, unit))
                    .collect(),
                Codec::Vp9 | Codec::Av1 => vec![au],
            };
            if units.is_empty() {
                continue;
            }
            let decoder = match &mut decoder {
                Some(decoder) => decoder,
                None => decoder.insert(
                    Decoder::new(codec, &sets, &destination, true).expect("a hardware session"),
                ),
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
