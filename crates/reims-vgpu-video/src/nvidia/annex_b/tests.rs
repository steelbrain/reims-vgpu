//! An [`AnnexBDecoder`] on the NVIDIA host: NVENC's access units decoded
//! in place, each picture written by the GPU into memory registered with
//! CUDA, as it reads back.

use std::alloc::Layout;
use std::ptr::NonNull;
use std::sync::Arc;

use crate::core::device_memory::{DeviceMemory, HostView, MemoryIdentity, MemoryLife};
use crate::core::runtime::Runtime;
use crate::core::surfaces::SurfaceError;

use super::*;
use crate::nvidia::cuda::GpuSelector;
use crate::nvidia::nvenc::encoder::tests::{noise, params};
use crate::nvidia::nvenc::encoder::{EncodeParams, EncodeProfile, NvencEncoder, RawFrame};
use crate::vaapi::gated::GatedRuntime;

/// The alignment of the test's memory: whole pages on every host's page size.
const PAGE: usize = 64 << 10;

/// What the GPU's writes must leave as it was: the bytes past each row.
const UNTOUCHED: u8 = 0xee;

/// Whole pages of host memory, as a device's view of a surface's pages.
struct Pages {
    first: NonNull<u8>,
    len: usize,
}

// SAFETY: the memory is the test's own allocation, which any thread may
// reach; the test reads it only once the GPU's writes into it are done.
unsafe impl Send for Pages {}
// SAFETY: as above.
unsafe impl Sync for Pages {}

impl Pages {
    fn layout(len: usize) -> Layout {
        Layout::from_size_align(len, PAGE).expect("a layout")
    }

    fn new(len: usize) -> Arc<Self> {
        // SAFETY: the layout's size is not zero.
        let at = unsafe { std::alloc::alloc(Self::layout(len)) };
        Arc::new(Self {
            first: NonNull::new(at).expect("the test's memory"),
            len,
        })
    }

    /// Sets every byte to `byte`, with no write of the GPU's in flight.
    fn fill(&self, byte: u8) {
        // SAFETY: `len` bytes allocated from `first`, which nothing borrows
        // and the GPU does not write meanwhile.
        unsafe { std::ptr::write_bytes(self.first.as_ptr(), byte, self.len) };
    }

    /// Its bytes, which nothing writes while they are borrowed: the GPU's
    /// writes are done when `write_into` returns.
    fn bytes(&self) -> &[u8] {
        // SAFETY: `len` bytes allocated from `first`, initialised by `fill`
        // first, with no write in flight while borrowed.
        unsafe { std::slice::from_raw_parts(self.first.as_ptr(), self.len) }
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        // SAFETY: allocated by `new` with this layout, freed once, after
        // the registration that held the view went.
        unsafe { std::alloc::dealloc(self.first.as_ptr(), Self::layout(self.len)) };
    }
}

/// The pages as a device takes them: their identity lives as long as this.
struct PagesMemory {
    life: MemoryLife,
    pages: Arc<Pages>,
}

impl DeviceMemory for PagesMemory {
    fn identity(&self) -> MemoryIdentity {
        self.life.identity()
    }

    fn length(&self) -> usize {
        self.pages.len
    }

    fn host_view(&self) -> Result<HostView, SurfaceError> {
        Ok(HostView {
            first: self.pages.first,
            size: self.pages.len,
            offset: 0,
            hold: Box::new(Arc::clone(&self.pages)),
        })
    }
}

/// A mapping of the pages, `len` bytes from their first, under an identity
/// the test chooses: two of one identity and two lengths are a region's
/// block granted afresh, of another size, where the old block's life was
/// kept.
struct Span {
    identity: MemoryIdentity,
    pages: Arc<Pages>,
    len: usize,
}

impl DeviceMemory for Span {
    fn identity(&self) -> MemoryIdentity {
        self.identity.clone()
    }

    fn length(&self) -> usize {
        self.len
    }

    fn host_view(&self) -> Result<HostView, SurfaceError> {
        Ok(HostView {
            first: self.pages.first,
            size: self.len,
            offset: 0,
            hold: Box::new(Arc::clone(&self.pages)),
        })
    }
}

/// Each picture of NVENC's H.264 and HEVC at 1080p, its access units with
/// the parameter sets before each IDR picture, reaches NVDEC in place, and
/// lands by the GPU in registered memory at a pitch of its own, its rows
/// alone, as the picture reads back.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn access_units_decode_in_place_and_land_by_the_gpu_as_they_read_back() {
    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
    let (width, height, pitch) = (1920u32, 1080u32, 2048usize);
    let rows = usize::try_from(height).expect("rows");
    let chroma_at = pitch * rows;
    let len = (chroma_at + pitch * rows / 2).next_multiple_of(PAGE);
    for (profile, codec) in [
        (EncodeProfile::H264High, AnnexBCodec::H264),
        (EncodeProfile::HevcMain, AnnexBCodec::Hevc),
    ] {
        let params = EncodeParams {
            width,
            height,
            b_frames: 0,
            coding_order: false,
            ..params(profile)
        };
        let mut encoder = NvencEncoder::new(Arc::clone(&gpu), &params).expect("an NVENC session");
        let mut decoder = AnnexBDecoder::new(&gpu, codec, &runtime);
        decoder
            .parameter_sets(encoder.sequence_parameters())
            .expect("the parameter sets");
        let memory = PagesMemory {
            life: MemoryLife::new(),
            pages: Pages::new(len),
        };
        let mut pictures = 0;
        for n in 0..8 {
            let (luma, chroma, row) = noise(&params, n);
            let packets = encoder
                .encode(&RawFrame {
                    luma: (&luma, row),
                    chroma: (&chroma, row),
                    index: n,
                    force_idr: n == 0,
                })
                .expect("a frame NVENC takes");
            for packet in packets {
                let packet = packet.expect("a packet");
                let picture = (decoder.decode(&packet.data))
                    .expect("a decode")
                    .expect("a picture");
                memory.pages.fill(UNTOUCHED);
                let plane = |offset, rows| MemoryPlane {
                    memory: &memory,
                    offset,
                    bytes_per_row: pitch,
                    row_bytes: 1920,
                    rows,
                };
                // SAFETY: the planes lie apart in the test's memory, which
                // nothing else writes until the call returns.
                let written = unsafe {
                    picture.write_into(
                        (width, height),
                        plane(0, height),
                        plane(chroma_at, height / 2),
                        Box::new(()),
                    )
                };
                written.expect("the decode").expect("the GPU's write");
                let read = picture.read_back((width, height)).expect("a read back");
                let bytes = memory.pages.bytes();
                for (read, at) in read.planes().iter().zip([0, chroma_at]) {
                    assert_eq!(read.bytes_per_row, 1920);
                    for row in 0..usize::try_from(read.rows).expect("rows") {
                        let written = &bytes[at + row * pitch..][..pitch];
                        assert_eq!(
                            &written[..1920],
                            &read.bytes[row * 1920..][..1920],
                            "{codec:?} picture {n}, row {row} of the plane at {at}"
                        );
                        assert!(written[1920..].iter().all(|&b| b == UNTOUCHED));
                    }
                }
                pictures += 1;
            }
        }
        assert_eq!(pictures, 8);
        assert_eq!(
            decoder.bitstreams(),
            Bitstreams {
                in_place: 8,
                gathered: 0
            },
            "{codec:?}"
        );
    }
}

/// A plane past the bytes the registration kept for its memory's identity
/// pinned is never copied: a picture written into a mapping longer than the
/// one its identity was registered for, its chroma past the registered
/// pages, is refused before any copy ([`Unwritten::past_registration`]),
/// and every byte of the pages is as it was.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_plane_past_its_registration_is_never_copied() {
    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
    let (width, height, pitch) = (1920u32, 1080u32, 2048usize);
    let rows = usize::try_from(height).expect("rows");
    let chroma_at = (pitch * rows).next_multiple_of(PAGE);
    let len = (chroma_at + pitch * rows / 2).next_multiple_of(PAGE);
    let params = EncodeParams {
        width,
        height,
        b_frames: 0,
        coding_order: false,
        ..params(EncodeProfile::H264High)
    };
    let mut encoder = NvencEncoder::new(Arc::clone(&gpu), &params).expect("an NVENC session");
    let mut decoder = AnnexBDecoder::new(&gpu, AnnexBCodec::H264, &runtime);
    decoder
        .parameter_sets(encoder.sequence_parameters())
        .expect("the parameter sets");
    let life = MemoryLife::new();
    let pages = Pages::new(len);
    let span = |bytes| Span {
        identity: life.identity(),
        pages: Arc::clone(&pages),
        len: bytes,
    };
    // The identity's registration, kept: of the luma's pages alone.
    let (first, grown) = (span(chroma_at), span(len));
    let kept = crate::nvidia::zero_copy::registered(&gpu, &first);
    assert_eq!(kept.expect("a registration").pinned(), chroma_at);
    let (luma, chroma, row) = noise(&params, 0);
    let packets = encoder
        .encode(&RawFrame {
            luma: (&luma, row),
            chroma: (&chroma, row),
            index: 0,
            force_idr: true,
        })
        .expect("a frame NVENC takes");
    let mut pictures = 0;
    for packet in packets {
        let packet = packet.expect("a packet");
        let picture = (decoder.decode(&packet.data))
            .expect("a decode")
            .expect("a picture");
        pages.fill(UNTOUCHED);
        let plane = |offset, rows| MemoryPlane {
            memory: &grown,
            offset,
            bytes_per_row: pitch,
            row_bytes: 1920,
            rows,
        };
        // SAFETY: the planes lie apart in the test's memory, which nothing
        // else writes until the call returns.
        let written = unsafe {
            picture.write_into(
                (width, height),
                plane(0, height),
                plane(chroma_at, height / 2),
                Box::new(()),
            )
        };
        let unwritten = written.expect("the decode").expect_err("a refusal");
        assert!(unwritten.past_registration, "{unwritten}");
        assert!(
            pages.bytes().iter().all(|&b| b == UNTOUCHED),
            "every byte as it was"
        );
        pictures += 1;
    }
    assert_eq!(pictures, 1);
}

/// An H.264 and an HEVC stream of NVENC's started at a P picture, as a session started or a seek
/// at one: each picture before the stream's next IDR picture is refused with one picture's error
/// ([`Error::is_picture_error`]), and the decoder decodes from the IDR picture on, each picture
/// read back whole.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_stream_started_at_a_p_picture_answers_picture_errors_until_its_idr_picture() {
    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
    for (profile, codec) in [
        (EncodeProfile::H264High, AnnexBCodec::H264),
        (EncodeProfile::HevcMain, AnnexBCodec::Hevc),
    ] {
        let params = EncodeParams {
            width: 1920,
            height: 1080,
            b_frames: 0,
            coding_order: false,
            ..params(profile)
        };
        let mut encoder = NvencEncoder::new(Arc::clone(&gpu), &params).expect("an NVENC session");
        let mut units = Vec::new();
        for n in 0..8 {
            let (luma, chroma, row) = noise(&params, n);
            let packets = encoder
                .encode(&RawFrame {
                    luma: (&luma, row),
                    chroma: (&chroma, row),
                    index: n,
                    force_idr: n == 0 || n == 5,
                })
                .expect("a frame NVENC takes");
            for packet in packets {
                units.push(packet.expect("a packet").data);
            }
        }
        assert_eq!(units.len(), 8, "{codec:?}");
        let mut decoder = AnnexBDecoder::new(&gpu, codec, &runtime);
        decoder
            .parameter_sets(encoder.sequence_parameters())
            .expect("the parameter sets");
        for (n, unit) in units.iter().enumerate().skip(2) {
            let decoded = decoder.decode(unit);
            if n < 5 {
                let error = decoded
                    .err()
                    .expect("a P picture with no reference is refused");
                assert!(error.is_picture_error(), "{codec:?} picture {n}: {error}");
                assert!(
                    matches!(error, Error::MissingReference(_)),
                    "{codec:?} picture {n}: a missing reference: {error}"
                );
                continue;
            }
            let picture = decoded.expect("a decode").expect("a picture");
            let read = picture
                .read_back((1920, 1080))
                .map(|read| read.planes()[0].rows);
            assert_eq!(read.ok(), Some(1080), "{codec:?} picture {n}");
        }
    }
}

/// An H.264 and an HEVC P picture whose slice is cut to half, which NVDEC answers failed: read
/// back as NVDEC left it, telling its status, with the pictures after it decoded, where the
/// decoder copies failed pictures; failed where it does not, an HEVC stream's next picture then
/// refused until an IRAP picture, and an H.264 stream's pictures after it decoded on from it, as
/// after any picture that does not decode (the codec module's H.264 decoder).
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_failed_picture_is_copied_and_decoded_on_from_or_refused() {
    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
    for (profile, codec) in [
        (EncodeProfile::H264High, AnnexBCodec::H264),
        (EncodeProfile::HevcMain, AnnexBCodec::Hevc),
    ] {
        let params = EncodeParams {
            width: 1920,
            height: 1080,
            b_frames: 0,
            coding_order: false,
            ..params(profile)
        };
        let mut encoder = NvencEncoder::new(Arc::clone(&gpu), &params).expect("an NVENC session");
        let mut units = Vec::new();
        for n in 0..8 {
            let (luma, chroma, row) = noise(&params, n);
            let packets = encoder
                .encode(&RawFrame {
                    luma: (&luma, row),
                    chroma: (&chroma, row),
                    index: n,
                    force_idr: n == 0,
                })
                .expect("a frame NVENC takes");
            for packet in packets {
                units.push(packet.expect("a packet").data);
            }
        }
        assert_eq!(units.len(), 8, "{codec:?}");
        // The fourth picture, a P picture, its slice cut to half.
        let cut = units[3].len() / 2;
        units[3].truncate(cut);
        for copies in [true, false] {
            let mut decoder = AnnexBDecoder::new(&gpu, codec, &runtime);
            if copies {
                decoder.copy_failed_pictures();
            }
            decoder
                .parameter_sets(encoder.sequence_parameters())
                .expect("the parameter sets");
            for (n, unit) in units.iter().enumerate() {
                let decoded = decoder.decode(unit);
                if !copies && n == 4 && matches!(codec, AnnexBCodec::Hevc) {
                    assert!(
                        decoded.is_err(),
                        "{codec:?}: the picture after the failed one is refused"
                    );
                    break;
                }
                let picture = decoded.expect("a decode").expect("a picture");
                let read = picture
                    .read_back((1920, 1080))
                    .map(|read| read.planes()[0].rows);
                match (n, copies) {
                    (3, true) => {
                        assert_eq!(read.ok(), Some(1080), "{codec:?}: copied as NVDEC left it");
                        let status = picture.copied_failed();
                        assert!(
                            matches!(status, Some(8 | 9)),
                            "{codec:?}: its status: {status:?}"
                        );
                    }
                    (3, false) => {
                        assert!(
                            matches!(read, Err(Error::DecodeFailed(_))),
                            "{codec:?}: {read:?}"
                        );
                        assert_eq!(picture.copied_failed(), None);
                    }
                    // The pictures after it decode from it, as NVDEC left it.
                    _ => assert_eq!(
                        read.ok(),
                        Some(1080),
                        "{codec:?} picture {n}, copies {copies}"
                    ),
                }
            }
        }
    }
}

/// An H.264 P picture whose sample does not decode (its first NAL unit's `forbidden_zero_bit`
/// set) is one picture's error, and each picture after it comes out and reads back whole, decoded
/// on from the last reference's surface standing in for the lost frame (the codec module's
/// `Accelerator::conceal`), as a Mac's hardware decoder answers the pictures after a damaged one
/// with no error and an image (held85's damage run, potluck job m3-max-60715). As reims-vgpu's
/// arm makes it, the decoder copies failed pictures.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn the_pictures_after_one_that_does_not_decode_come_out() {
    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
    let params = EncodeParams {
        width: 1920,
        height: 1080,
        b_frames: 0,
        coding_order: false,
        ..params(EncodeProfile::H264High)
    };
    let mut encoder = NvencEncoder::new(Arc::clone(&gpu), &params).expect("an NVENC session");
    let mut units = Vec::new();
    for n in 0..8 {
        let (luma, chroma, row) = noise(&params, n);
        let packets = encoder
            .encode(&RawFrame {
                luma: (&luma, row),
                chroma: (&chroma, row),
                index: n,
                force_idr: n == 0,
            })
            .expect("a frame NVENC takes");
        for packet in packets {
            units.push(packet.expect("a packet").data);
        }
    }
    assert_eq!(units.len(), 8);
    // The fourth picture, a P picture: its first NAL unit's header, past its start code.
    let header = (units[3].windows(3))
        .position(|w| w == [0, 0, 1])
        .expect("an Annex B start code")
        + 3;
    units[3][header] |= 0x80;
    let mut decoder = AnnexBDecoder::new(&gpu, AnnexBCodec::H264, &runtime);
    decoder.copy_failed_pictures();
    decoder
        .parameter_sets(encoder.sequence_parameters())
        .expect("the parameter sets");
    for (n, unit) in units.iter().enumerate() {
        let decoded = decoder.decode(unit);
        if n == 3 {
            let error = decoded.err().expect("the damaged picture does not decode");
            assert!(error.is_picture_error(), "{error}");
            continue;
        }
        let picture = decoded
            .unwrap_or_else(|error| panic!("picture {n}: {error}"))
            .expect("a picture");
        let read = picture
            .read_back((1920, 1080))
            .map(|read| read.planes()[0].rows);
        assert_eq!(read.ok(), Some(1080), "picture {n}");
    }
}

/// NVENC's `frames` pictures of `params`, the first an IDR picture: its parameter sets and access
/// units.
fn encoded(gpu: &Arc<Gpu>, params: &EncodeParams, frames: u64) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut encoder = NvencEncoder::new(Arc::clone(gpu), params).expect("an NVENC session");
    let mut units = Vec::new();
    for n in 0..frames {
        let (luma, chroma, row) = noise(params, n);
        let packets = encoder
            .encode(&RawFrame {
                luma: (&luma, row),
                chroma: (&chroma, row),
                index: n,
                force_idr: n == 0,
            })
            .expect("a frame NVENC takes");
        units.extend(
            packets
                .into_iter()
                .map(|packet| packet.expect("a packet").data),
        );
    }
    (encoder.sequence_parameters().to_vec(), units)
}

/// The pictures of `stream`, parameter sets and access units, decoded by `decoder`, each read
/// back at its crop and hashed.
fn picture_md5s(decoder: &mut AnnexBDecoder, stream: &(Vec<u8>, Vec<Vec<u8>>)) -> Vec<String> {
    use reims_vgpu_video_conformance::md5::Md5;

    let (sets, units) = stream;
    decoder.parameter_sets(sets).expect("the parameter sets");
    let mut hashes = Vec::new();
    for (n, unit) in units.iter().enumerate() {
        let picture = (decoder.decode(unit))
            .unwrap_or_else(|error| panic!("picture {n}: {error}"))
            .unwrap_or_else(|| panic!("picture {n} shows no frame"));
        let (_, _, width, height) = picture.crop();
        let read = picture.read_back((width, height)).expect("a read back");
        let mut md5 = Md5::new();
        for plane in read.planes() {
            md5.update(plane.bytes);
        }
        hashes.push(md5.hex());
    }
    hashes
}

/// A 400x258 H.264, HEVC Main and HEVC Main 10 stream, a movie's thumbnail's size, decodes on a
/// kept 1920x1088 decoder of its codec and bit depth, taken rather than made, to the pictures it
/// decodes to on a decoder made for it; and a 1920x1080 stream decodes on the same decoder after
/// it, last set to the small size, to its own pictures too. Prints a take's time, its
/// reconfiguration included, and a make's.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_smaller_stream_on_a_kept_larger_decoder_decodes_as_on_its_own() {
    use std::sync::atomic::Ordering;

    use crate::core::runtime::StdRuntime;
    use crate::nvidia::nvdec::NvdecCodec;
    use crate::nvidia::nvdec::decoder::{Decoder, DecoderSpec, MAX_SURFACES, TAKEN};

    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
    for (profile, codec, nvdec) in [
        (EncodeProfile::H264High, AnnexBCodec::H264, NvdecCodec::H264),
        (EncodeProfile::HevcMain, AnnexBCodec::Hevc, NvdecCodec::Hevc),
        (
            EncodeProfile::HevcMain10,
            AnnexBCodec::Hevc,
            NvdecCodec::Hevc,
        ),
    ] {
        let sized = |width, height| EncodeParams {
            width,
            height,
            b_frames: 0,
            coding_order: false,
            ..params(profile)
        };
        let small = encoded(&gpu, &sized(400, 258), 8);
        let large = encoded(&gpu, &sized(1920, 1080), 8);
        // Each on a decoder made for it, held so that neither is kept.
        let mut small_alone = AnnexBDecoder::new(&gpu, codec, &runtime);
        let small_md5s = picture_md5s(&mut small_alone, &small);
        let mut large_alone = AnnexBDecoder::new(&gpu, codec, &runtime);
        let large_md5s = picture_md5s(&mut large_alone, &large);
        let kept = DecoderSpec {
            codec: nvdec,
            chroma: ChromaFormat::Yuv420,
            bit_depth: profile.bit_depth(),
            width: 1920,
            height: 1088,
            surfaces: MAX_SURFACES,
        };
        drop(Decoder::new(Arc::clone(&gpu), &kept).expect("a decoder made"));
        let taken = TAKEN.load(Ordering::Relaxed);
        let mut decoder = AnnexBDecoder::new(&gpu, codec, &runtime);
        assert_eq!(
            picture_md5s(&mut decoder, &small),
            small_md5s,
            "{profile:?}"
        );
        assert_eq!(
            TAKEN.load(Ordering::Relaxed),
            taken + 1,
            "{profile:?}: the larger decoder taken"
        );
        drop(decoder);
        let mut decoder = AnnexBDecoder::new(&gpu, codec, &runtime);
        assert_eq!(
            picture_md5s(&mut decoder, &large),
            large_md5s,
            "{profile:?}"
        );
        assert_eq!(
            TAKEN.load(Ordering::Relaxed),
            taken + 2,
            "{profile:?}: taken again"
        );
        drop(decoder);
        // A take's time, its reconfiguration to the smaller size included, against a make's.
        let thumbnail = DecoderSpec {
            width: 400,
            height: 264,
            surfaces: 8,
            ..kept
        };
        let started = StdRuntime.now();
        let taken_kept = Decoder::new(Arc::clone(&gpu), &thumbnail).expect("a decoder taken");
        let take = StdRuntime.elapsed_since(started);
        assert_eq!(TAKEN.load(Ordering::Relaxed), taken + 3, "{profile:?}");
        let started = StdRuntime.now();
        let made = Decoder::new(Arc::clone(&gpu), &thumbnail).expect("a decoder made");
        let make = StdRuntime.elapsed_since(started);
        assert_eq!(TAKEN.load(Ordering::Relaxed), taken + 3, "{profile:?}");
        eprintln!(
            "{profile:?}: a kept 1920x1088 decoder taken for 400x264 in {take:?}, its \
             reconfiguration included; one made in {make:?}"
        );
        drop((taken_kept, made, small_alone, large_alone));
    }
}

/// The pictures `units` decode to on `decoder`, each held, until a unit finds every surface
/// held ([`Error::OutOfSurfaces`]) or the units end: each read back at its crop and hashed, or
/// `failed` where NVDEC reports its decode failed. A unit that shows no frame adds none.
pub(super) fn held_md5s<U: AsRef<[u8]>>(
    decoder: &mut AnnexBDecoder,
    units: impl IntoIterator<Item = U>,
) -> Vec<String> {
    use reims_vgpu_video_conformance::md5::Md5;

    let mut held = Vec::new();
    for (n, unit) in units.into_iter().enumerate() {
        match decoder.decode(unit.as_ref()) {
            Ok(Some(picture)) => held.push(Some(picture)),
            Ok(None) => {}
            Err(Error::OutOfSurfaces) => break,
            Err(Error::DecodeFailed(_)) => held.push(None),
            Err(error) => panic!("unit {n}: {error}"),
        }
    }
    (held.iter())
        .map(|picture| {
            let Some(picture) = picture else {
                return "failed".to_owned();
            };
            let (_, _, width, height) = picture.crop();
            match picture.read_back((width, height)) {
                Ok(read) => {
                    let mut md5 = Md5::new();
                    for plane in read.planes() {
                        md5.update(plane.bytes);
                    }
                    md5.hex()
                }
                Err(Error::DecodeFailed(_)) => "failed".to_owned(),
                Err(error) => panic!("a read back: {error}"),
            }
        })
        .collect()
}

/// Keeps a 1024x1024 4:2:0 decoder of `codec` at `bit_depth` made with 2 surfaces, the one
/// decoder kept; the counts of decoders taken and made after it.
pub(super) fn keep_one_of_2_surfaces(
    gpu: &Arc<Gpu>,
    codec: crate::nvidia::nvdec::NvdecCodec,
    bit_depth: u32,
) -> (u64, u64) {
    use std::sync::atomic::Ordering;

    use crate::nvidia::nvdec::decoder::{Decoder, DecoderSpec, MADE, TAKEN, destroy_kept};

    destroy_kept();
    let spec = DecoderSpec {
        codec,
        chroma: ChromaFormat::Yuv420,
        bit_depth,
        width: 1024,
        height: 1024,
        surfaces: 2,
    };
    drop(Decoder::new(Arc::clone(gpu), &spec).expect("a decoder made"));
    (TAKEN.load(Ordering::Relaxed), MADE.load(Ordering::Relaxed))
}

/// What `held` gives, each picture held ([`held_md5s`]), on a decoder made for its stream and
/// on a kept 1024x1024 one of `codec` at `bit_depth` made with 2 surfaces, taken and given as
/// many as the stream asks ([`keep_one_of_2_surfaces`]): the two the same, the kept one taken
/// and none made. The pictures held.
pub(super) fn held_on_a_kept_decoder_of_2_surfaces(
    gpu: &Arc<Gpu>,
    codec: crate::nvidia::nvdec::NvdecCodec,
    bit_depth: u32,
    held: &dyn Fn() -> Vec<String>,
    what: &str,
) -> usize {
    use std::sync::atomic::Ordering;

    use crate::nvidia::nvdec::decoder::{MADE, TAKEN, destroy_kept};

    destroy_kept();
    eprintln!("{what}: on a decoder made for it");
    let want = held();
    let (taken, made) = keep_one_of_2_surfaces(gpu, codec, bit_depth);
    eprintln!("{what}: on the kept decoder of 2 surfaces");
    let got = held();
    assert_eq!(
        TAKEN.load(Ordering::Relaxed),
        taken + 1,
        "{what}: the kept decoder taken"
    );
    assert_eq!(MADE.load(Ordering::Relaxed), made, "{what}: none made");
    assert_eq!(got, want, "{what}: {} pictures held", want.len());
    want.len()
}

/// A kept decoder with fewer surfaces than a new one asks for is reconfigured to as many as it
/// asks and taken (`nvdec::decoder`): a 400x258 H.264, HEVC Main and HEVC Main 10 stream, its
/// pictures held until no surface is free, more of them than the kept decoder's 2, decodes on
/// a kept 1024x1024 decoder made with 2 surfaces to the pictures it decodes to on a decoder
/// made for it. Prints the pictures held, and a take's time for 400x272 with 8 surfaces, its
/// reconfiguration to them from 2 included, against a make's.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_kept_decoder_short_of_surfaces_is_given_more_and_decodes_as_one_made() {
    use std::sync::atomic::Ordering;

    use crate::core::runtime::StdRuntime;
    use crate::nvidia::nvdec::NvdecCodec;
    use crate::nvidia::nvdec::decoder::{Decoder, DecoderSpec, MADE, TAKEN};

    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
    for (profile, codec, nvdec) in [
        (EncodeProfile::H264High, AnnexBCodec::H264, NvdecCodec::H264),
        (EncodeProfile::HevcMain, AnnexBCodec::Hevc, NvdecCodec::Hevc),
        (
            EncodeProfile::HevcMain10,
            AnnexBCodec::Hevc,
            NvdecCodec::Hevc,
        ),
    ] {
        let params = EncodeParams {
            width: 400,
            height: 258,
            b_frames: 0,
            coding_order: false,
            ..params(profile)
        };
        let (sets, units) = encoded(&gpu, &params, 16);
        let held = || {
            let mut decoder = AnnexBDecoder::new(&gpu, codec, &runtime);
            decoder.parameter_sets(&sets).expect("the parameter sets");
            held_md5s(&mut decoder, &units)
        };
        let bit_depth = profile.bit_depth();
        let what = format!("{profile:?}");
        let pictures = held_on_a_kept_decoder_of_2_surfaces(&gpu, nvdec, bit_depth, &held, &what);
        assert!(pictures > 2, "{what}: {pictures} pictures held");
        // A take's time, its reconfiguration to 8 surfaces and 400x272 included, against a
        // make's.
        let (taken, made) = keep_one_of_2_surfaces(&gpu, nvdec, bit_depth);
        let thumbnail = DecoderSpec {
            codec: nvdec,
            chroma: ChromaFormat::Yuv420,
            bit_depth,
            width: 400,
            height: 272,
            surfaces: 8,
        };
        let started = StdRuntime.now();
        let taken_kept = Decoder::new(Arc::clone(&gpu), &thumbnail).expect("a decoder taken");
        let take = StdRuntime.elapsed_since(started);
        assert_eq!(TAKEN.load(Ordering::Relaxed), taken + 1, "{what}");
        let started = StdRuntime.now();
        let one_made = Decoder::new(Arc::clone(&gpu), &thumbnail).expect("a decoder made");
        let make = StdRuntime.elapsed_since(started);
        assert_eq!(MADE.load(Ordering::Relaxed), made + 1, "{what}");
        eprintln!(
            "{what}: {pictures} pictures held; a kept 1024x1024 decoder of 2 surfaces taken for \
             400x272 with 8 in {take:?}, its reconfiguration included; one made in {make:?}"
        );
        drop((taken_kept, one_made));
    }
}

/// A picture's copy holds the decoder's handle for each call alone, not while the GPU runs the
/// copies: the next picture's decode reaches NVDEC while the picture before it is mapped and its
/// copies run (NVIDIA's NVDEC programming guide 13.0, sections 4.2.4 and 4.4;
/// `docs/video/nvidia.md`), into another surface than the mapped picture's, which no later decode
/// takes before its unmap. The first picture's copy waits, once its copies are queued, up to 2 s
/// for the second's decode to return; a decode that waited for the copy's end shows as that wait
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_decode_reaches_nvdec_while_the_picture_before_it_is_copied() {
    use std::sync::mpsc;
    use std::time::Duration;

    use crate::nvidia::nvdec::decoder::tests::{COPIES_QUEUED, MAPPED};

    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
    let params = EncodeParams {
        width: 1920,
        height: 1080,
        b_frames: 0,
        coding_order: false,
        ..params(EncodeProfile::H264High)
    };
    let (sets, units) = encoded(&gpu, &params, 2);
    let mut decoder = AnnexBDecoder::new(&gpu, AnnexBCodec::H264, &runtime);
    decoder.parameter_sets(&sets).expect("the parameter sets");
    let first = (decoder.decode(&units[0]))
        .expect("the first picture decodes")
        .expect("a picture");
    let first_index = first.picture.index();
    let (queued, copying) = mpsc::channel();
    let (decoded, decode_returned) = mpsc::channel::<()>();
    let (waited, copy_waited) = mpsc::channel();
    *COPIES_QUEUED.lock() = Some(Box::new(move || {
        queued.send(()).expect("the test waits for the copies");
        let returned = decode_returned.recv_timeout(Duration::from_secs(2)).is_ok();
        waited.send(returned).expect("the test asks");
    }));
    std::thread::scope(|scope| {
        let reader = scope.spawn(move || {
            first
                .read_back((1920, 1080))
                .map(|read| read.planes()[0].rows)
        });
        (copying.recv_timeout(Duration::from_secs(5))).expect("the first picture's copies queued");
        let second = (decoder.decode(&units[1]))
            .expect("the second picture decodes")
            .expect("a picture");
        // The copy may have given up waiting already, at base: a send nobody takes then.
        let _ = decoded.send(());
        assert!(
            copy_waited.recv().expect("the copy's wait"),
            "the second picture's decode returned while the first was mapped and copied"
        );
        assert_ne!(
            second.picture.index(),
            first_index,
            "the mapped picture's surface is no later decode's"
        );
        assert_eq!(
            reader.join().expect("the read back").ok(),
            Some(1080),
            "the first picture read back whole"
        );
        let second = second
            .read_back((1920, 1080))
            .map(|read| read.planes()[0].rows);
        assert_eq!(
            second.ok(),
            Some(1080),
            "the second picture read back whole"
        );
    });
    assert_eq!(MAPPED.lock().1, 1, "one frame mapped at a time");
}

/// No more of a decoder's pictures are mapped at once than it has output surfaces
/// (`ulNumOutputSurfaces`, 1): two pictures read back on two threads, the first's copy held
/// 200 ms once its copies are queued, map one after the other, and both read back whole
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_decoder_maps_one_picture_at_a_time() {
    use std::sync::mpsc;
    use std::time::Duration;

    use crate::nvidia::nvdec::decoder::tests::{COPIES_QUEUED, MAPPED};

    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
    let params = EncodeParams {
        width: 1920,
        height: 1080,
        b_frames: 0,
        coding_order: false,
        ..params(EncodeProfile::H264High)
    };
    let (sets, units) = encoded(&gpu, &params, 2);
    let mut decoder = AnnexBDecoder::new(&gpu, AnnexBCodec::H264, &runtime);
    decoder.parameter_sets(&sets).expect("the parameter sets");
    let pictures: Vec<AnnexBPicture> = (units.iter())
        .map(|unit| decoder.decode(unit).expect("a decode").expect("a picture"))
        .collect();
    let (queued, copying) = mpsc::channel();
    let (_never, held) = mpsc::channel::<()>();
    *COPIES_QUEUED.lock() = Some(Box::new(move || {
        queued.send(()).expect("the test waits for the copies");
        let _ = held.recv_timeout(Duration::from_millis(200));
    }));
    let [first, second] = <[AnnexBPicture; 2]>::try_from(pictures)
        .ok()
        .expect("two pictures");
    let rows = std::thread::scope(|scope| {
        let one = scope.spawn(move || {
            first
                .read_back((1920, 1080))
                .map(|read| read.planes()[0].rows)
        });
        (copying.recv_timeout(Duration::from_secs(5))).expect("the first picture's copies queued");
        let two = scope.spawn(move || {
            second
                .read_back((1920, 1080))
                .map(|read| read.planes()[0].rows)
        });
        [one, two].map(|reader| reader.join().expect("a read back").ok())
    });
    assert_eq!(rows, [Some(1080), Some(1080)], "both read back whole");
    assert_eq!(MAPPED.lock().1, 1, "one frame mapped at a time");
}
