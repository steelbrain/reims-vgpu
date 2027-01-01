//! An [`AnnexBDecoder`] on the NVIDIA host: NVENC's access units decoded
//! in place, each picture written by the GPU into memory registered with
//! CUDA, as it reads back.

use std::sync::Arc;
use std::time::Duration;

use crate::codec::encode::Profile;
use crate::core::device_memory::{DeviceMemory, HostView, MemoryIdentity, MemoryLife};
use crate::core::runtime::Runtime;
use crate::core::surfaces::SurfaceError;
use crate::core::test_memory::{PAGE, Pages, PagesMemory};

use super::*;
use crate::nvidia::cuda::{Gpu, GpuSelector};
use crate::nvidia::nvenc::encoder::tests::{noise, params};
use crate::nvidia::nvenc::encoder::{EncodeParams, NvencEncoder, RawFrame};
use crate::vaapi::gated::GatedRuntime;

/// What the GPU's writes must leave as it was: the bytes past each row.
const UNTOUCHED: u8 = 0xee;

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

    fn pinnable_view(&self) -> Result<HostView, SurfaceError> {
        self.host_view()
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
        (Profile::H264High, AnnexBCodec::H264),
        (Profile::HevcMain, AnnexBCodec::Hevc),
    ] {
        let params = EncodeParams {
            width,
            height,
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
        for n in 0..8 {
            let (luma, chroma, row) = noise(&params, n);
            let packet = encoder
                .encode(&RawFrame {
                    luma: (&luma, row),
                    chroma: (&chroma, row),
                    index: n,
                    force_idr: n == 0,
                })
                .expect("a frame NVENC takes")
                .expect("a packet");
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
        }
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
        coding_order: false,
        ..params(Profile::H264High)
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
    let packet = encoder
        .encode(&RawFrame {
            luma: (&luma, row),
            chroma: (&chroma, row),
            index: 0,
            force_idr: true,
        })
        .expect("a frame NVENC takes")
        .expect("a packet");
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
        (Profile::H264High, AnnexBCodec::H264),
        (Profile::HevcMain, AnnexBCodec::Hevc),
    ] {
        let params = EncodeParams {
            width: 1920,
            height: 1080,
            coding_order: false,
            ..params(profile)
        };
        let mut encoder = NvencEncoder::new(Arc::clone(&gpu), &params).expect("an NVENC session");
        let mut units = Vec::new();
        for n in 0..8 {
            let (luma, chroma, row) = noise(&params, n);
            let packet = encoder
                .encode(&RawFrame {
                    luma: (&luma, row),
                    chroma: (&chroma, row),
                    index: n,
                    force_idr: n == 0 || n == 5,
                })
                .expect("a frame NVENC takes")
                .expect("a packet");
            units.push(packet.data);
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
        (Profile::H264High, AnnexBCodec::H264),
        (Profile::HevcMain, AnnexBCodec::Hevc),
    ] {
        let params = EncodeParams {
            width: 1920,
            height: 1080,
            coding_order: false,
            ..params(profile)
        };
        let mut encoder = NvencEncoder::new(Arc::clone(&gpu), &params).expect("an NVENC session");
        let mut units = Vec::new();
        for n in 0..8 {
            let (luma, chroma, row) = noise(&params, n);
            let packet = encoder
                .encode(&RawFrame {
                    luma: (&luma, row),
                    chroma: (&chroma, row),
                    index: n,
                    force_idr: n == 0,
                })
                .expect("a frame NVENC takes")
                .expect("a packet");
            units.push(packet.data);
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
/// with no error and an image (held85's damage run, potluck job 60715). As reims-vgpu's
/// arm makes it, the decoder copies failed pictures.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn the_pictures_after_one_that_does_not_decode_come_out() {
    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
    let params = EncodeParams {
        width: 1920,
        height: 1080,
        coding_order: false,
        ..params(Profile::H264High)
    };
    let mut encoder = NvencEncoder::new(Arc::clone(&gpu), &params).expect("an NVENC session");
    let mut units = Vec::new();
    for n in 0..8 {
        let (luma, chroma, row) = noise(&params, n);
        let packet = encoder
            .encode(&RawFrame {
                luma: (&luma, row),
                chroma: (&chroma, row),
                index: n,
                force_idr: n == 0,
            })
            .expect("a frame NVENC takes")
            .expect("a packet");
        units.push(packet.data);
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
        let packet = encoder
            .encode(&RawFrame {
                luma: (&luma, row),
                chroma: (&chroma, row),
                index: n,
                force_idr: n == 0,
            })
            .expect("a frame NVENC takes")
            .expect("a packet");
        units.push(packet.data);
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

/// An H.264 stream that lost a picture on the host goes on right once its decoder is handed it
/// again from its IDR picture on, each picture let go of as soon as its decode was sent, as
/// reims-vgpu's sessions do after a picture the host failed: the pictures after it are those of the
/// stream decoded whole.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_stream_handed_over_again_goes_on_as_if_it_had_lost_nothing() {
    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
    let params = EncodeParams {
        width: 1920,
        height: 1080,
        coding_order: false,
        ..params(Profile::H264High)
    };
    let (sets, units) = encoded(&gpu, &params, 32);
    let whole = (sets.clone(), units.clone());
    let want = picture_md5s(
        &mut AnnexBDecoder::new(&gpu, AnnexBCodec::H264, &runtime),
        &whole,
    );
    let mut decoder = AnnexBDecoder::new(&gpu, AnnexBCodec::H264, &runtime);
    // The 21st picture never reached it.
    let first = (sets.clone(), units[..20].to_vec());
    assert_eq!(picture_md5s(&mut decoder, &first), want[..20]);
    decoder.parameter_sets(&sets).expect("the parameter sets");
    for (n, unit) in units[..=20].iter().enumerate() {
        let picture = decoder.decode(unit);
        drop(picture.unwrap_or_else(|error| panic!("picture {n} again: {error}")));
    }
    let rest = (sets, units[21..].to_vec());
    assert_eq!(picture_md5s(&mut decoder, &rest), want[21..]);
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
        (Profile::H264High, AnnexBCodec::H264, NvdecCodec::H264),
        (Profile::HevcMain, AnnexBCodec::Hevc, NvdecCodec::Hevc),
        (Profile::HevcMain10, AnnexBCodec::Hevc, NvdecCodec::Hevc),
    ] {
        let sized = |width, height| EncodeParams {
            width,
            height,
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
            bit_depth: u32::from(profile.bit_depth()),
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
        (Profile::H264High, AnnexBCodec::H264, NvdecCodec::H264),
        (Profile::HevcMain, AnnexBCodec::Hevc, NvdecCodec::Hevc),
        (Profile::HevcMain10, AnnexBCodec::Hevc, NvdecCodec::Hevc),
    ] {
        let params = EncodeParams {
            width: 400,
            height: 258,
            coding_order: false,
            ..params(profile)
        };
        let (sets, units) = encoded(&gpu, &params, 16);
        let held = || {
            let mut decoder = AnnexBDecoder::new(&gpu, codec, &runtime);
            decoder.parameter_sets(&sets).expect("the parameter sets");
            held_md5s(&mut decoder, &units)
        };
        let bit_depth = u32::from(profile.bit_depth());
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

/// The pictures `units` decode to, each landed on another thread `lands_in` after its decode, as a
/// session's landing threads do, its surface its own until then: hashed as they read back.
fn landed_md5s(decoder: &mut AnnexBDecoder, units: &[Vec<u8>], lands_in: Duration) -> Vec<String> {
    use reims_vgpu_video_conformance::md5::Md5;

    std::thread::scope(|scope| {
        let (lands, pictures) = std::sync::mpsc::channel::<AnnexBPicture>();
        let landed = scope.spawn(move || {
            let hashed = |picture: AnnexBPicture| {
                std::thread::sleep(lands_in);
                let (_, _, width, height) = picture.crop();
                let read = picture.read_back((width, height)).expect("a read back");
                let mut md5 = Md5::new();
                for plane in read.planes() {
                    md5.update(plane.bytes);
                }
                md5.hex()
            };
            pictures.into_iter().map(hashed).collect::<Vec<_>>()
        });
        for (n, unit) in units.iter().enumerate() {
            let decoded = decoder.decode(unit);
            let picture = decoded.unwrap_or_else(|error| panic!("unit {n}: {error}"));
            lands.send(picture.expect("a picture")).expect("the thread");
        }
        drop(lands);
        landed.join().expect("the landings")
    })
}

/// A session on a GPU with no memory left for its decoder gets one all the same, and every
/// picture: once the GPU's owner gave enough back, with every surface, else without the spare ones,
/// its decodes waiting for the surfaces of pictures that have yet to land. So does one whose CUDA
/// context finds the GPU full. The GPU's memory is refused by the test
/// ([`crate::nvidia::refused`]), and is free.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_session_on_a_full_gpu_waits_for_its_decoder_and_loses_no_picture() {
    use std::sync::atomic::{AtomicU32, Ordering};

    use crate::nvidia::nvdec::decoder::{destroy_kept, kept_surfaces};
    use crate::nvidia::{OnDemand, refused};

    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
    let on_demand = OnDemand::new(Arc::clone(&gpu), &runtime, |_| {});
    let asked = Arc::new(AtomicU32::new(0));
    let gives = Arc::clone(&asked);
    on_demand.give_back_by(move || {
        gives.fetch_add(1, Ordering::SeqCst);
        "nothing of a test's".to_owned()
    });
    for (profile, codec) in [
        (Profile::HevcMain10, AnnexBCodec::Hevc),
        (Profile::H264High, AnnexBCodec::H264),
    ] {
        // Too large for a spare to be made ahead of it (`nvdec::decoder`'s `reserve`).
        let params = EncodeParams {
            width: 1920,
            height: 1080,
            coding_order: false,
            ..params(profile)
        };
        let (sets, units) = encoded(&gpu, &params, 10);
        let landed = |lands_in| {
            let mut decoder = AnnexBDecoder::new(on_demand.lease(), codec, &runtime);
            decoder.parameter_sets(&sets).expect("the parameter sets");
            landed_md5s(&mut decoder, &units, lands_in)
        };
        let one_by_one = || {
            let mut decoder = AnnexBDecoder::new(on_demand.lease(), codec, &runtime);
            decoder.parameter_sets(&sets).expect("the parameter sets");
            let each = units.iter().map(std::slice::from_ref);
            each.flat_map(|unit| landed_md5s(&mut decoder, unit, Duration::ZERO))
                .collect::<Vec<_>>()
        };
        destroy_kept();
        let want = one_by_one();
        let [all] = kept_surfaces()[..] else {
            panic!("{profile:?}: one decoder kept")
        };

        destroy_kept();
        asked.store(0, Ordering::SeqCst);
        refused::DECODERS.store(3, Ordering::SeqCst);
        assert_eq!(one_by_one(), want, "{profile:?}: refused three times");
        assert_eq!(
            asked.load(Ordering::SeqCst),
            3,
            "{profile:?}: asked for more"
        );
        assert_eq!(kept_surfaces(), [all], "{profile:?}: every surface");

        destroy_kept();
        refused::MOST_SURFACES.store(all - 1, Ordering::SeqCst);
        let few = landed(Duration::from_millis(10));
        refused::MOST_SURFACES.store(0, Ordering::SeqCst);
        assert_eq!(few, want, "{profile:?}: without the spare surfaces");
        assert_eq!(
            kept_surfaces(),
            [all - 2],
            "{profile:?}: the spare ones gone"
        );
    }
    destroy_kept();
    on_demand.linger_for(Duration::ZERO);
    drop(on_demand.lease());
    while on_demand.is_open() {
        std::thread::sleep(Duration::from_millis(1));
    }
    refused::CONTEXTS.store(3, Ordering::SeqCst);
    on_demand.lease().gpu().expect("the context, opened again");
    assert_eq!(refused::CONTEXTS.load(Ordering::SeqCst), 0);
}

/// A decoder takes the GPU's memory as it is made, where a full GPU's refusal is waited out
/// (`nvidia::room`), and not once its pictures decode and land, where nothing waits for it: a 4K
/// HEVC Main 10 stream's pictures take under a surface's bytes more than its decoder did. Prints
/// the GPU's free memory at each step.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_decoder_takes_its_memory_as_it_is_made_and_little_as_it_decodes() {
    use crate::nvidia::nvdec::NvdecCodec;
    use crate::nvidia::nvdec::decoder::{Decoder, DecoderSpec, destroy_kept, kept_surfaces};

    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
    let params = EncodeParams {
        width: 3840,
        height: 2160,
        coding_order: false,
        ..params(Profile::HevcMain10)
    };
    let (sets, units) = encoded(&gpu, &params, 8);
    let pictures = || {
        let mut decoder = AnnexBDecoder::new(&gpu, AnnexBCodec::Hevc, &runtime);
        decoder.parameter_sets(&sets).expect("the parameter sets");
        let landed = landed_md5s(&mut decoder, &units, Duration::ZERO);
        assert_eq!(landed.len(), units.len());
        gpu.free_memory().expect("its free memory")
    };
    // The process's own first use of NVDEC, which a decoder after it does not take again.
    destroy_kept();
    pictures();
    let [surfaces] = kept_surfaces()[..] else {
        panic!("one decoder kept")
    };
    destroy_kept();
    let free = || gpu.free_memory().expect("its free memory");
    let before = free();
    let spec = DecoderSpec {
        codec: NvdecCodec::Hevc,
        chroma: ChromaFormat::Yuv420,
        bit_depth: 10,
        width: 3840,
        height: 2160,
        surfaces,
    };
    drop(Decoder::new(&gpu, &spec).expect("a decoder"));
    let made = free();
    // On the decoder just made, which was kept.
    let decoded = pictures();
    let mib = |bytes: u64| bytes >> 20;
    eprintln!(
        "{surfaces} surfaces: {} MiB free, {} with the decoder, {} as its last picture landed",
        mib(before),
        mib(made),
        mib(decoded)
    );
    let surface = 3840 * 2160 * 3;
    assert!(before - made > u64::from(surfaces) * surface * 9 / 10);
    assert!(made.saturating_sub(decoded) < surface);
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

    use crate::nvidia::nvdec::decoder::tests::{COPIES_QUEUED, MAPPED};

    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
    let params = EncodeParams {
        width: 1920,
        height: 1080,
        coding_order: false,
        ..params(Profile::H264High)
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
        coding_order: false,
        ..params(Profile::H264High)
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

/// Two streams of one small shape on a leased GPU, both decoders in use, have spares made
/// (`nvdec::decoder`'s `reserve`), and the next stream takes one and decodes to the pictures it
/// has on a decoder made for it.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_burst_of_leased_decoders_takes_spares_with_identical_pixels() {
    use crate::nvidia::nvdec::decoder::{TAKEN, destroy_kept, spare_count};
    use crate::nvidia::on_demand::{GpuSource, OnDemand};
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
    let owner = OnDemand::new(Arc::clone(&gpu), &runtime, |_| {});
    for (profile, codec) in [
        (Profile::H264High, AnnexBCodec::H264),
        (Profile::HevcMain, AnnexBCodec::Hevc),
        (Profile::HevcMain10, AnnexBCodec::Hevc),
    ] {
        destroy_kept();
        let input = encoded(
            &gpu,
            &EncodeParams {
                width: 384,
                height: 272,
                coding_order: false,
                ..params(profile)
            },
            8,
        );
        let leased = || AnnexBDecoder::new(GpuSource::from(owner.lease()), codec, &runtime);
        let expected = picture_md5s(&mut leased(), &input);
        assert!(!expected.is_empty());
        destroy_kept();
        let started = || {
            let mut decoder = leased();
            (decoder.parameter_sets(&input.0)).expect("the parameter sets");
            drop(decoder.decode(&input.1[0]).expect("the first picture"));
            decoder
        };
        // Two streams start one after the other. On a host so busy that they are no run, more than
        // a second apart, two more do.
        let mut streams = Vec::new();
        for _ in 0..10 {
            streams.extend([started(), started()]);
            let limit = runtime.deadline_in(Duration::from_secs(3));
            while spare_count(&gpu) < 4 && runtime.now() < limit {
                runtime.sleep_until(runtime.deadline_in(Duration::from_millis(5)));
            }
            if spare_count(&gpu) == 4 {
                break;
            }
        }
        assert_eq!(spare_count(&gpu), 4, "{profile:?}");
        let taken = TAKEN.load(Ordering::Relaxed);
        let mut third = leased();
        assert_eq!(picture_md5s(&mut third, &input), expected);
        assert_eq!(TAKEN.load(Ordering::Relaxed), taken + 1);
        drop((streams, third));
        destroy_kept();
    }
}

/// At presets from the fastest to the best, pictures of NVENC sessions that live at once, each
/// predicting from its last alone, decode in one stream as in their own
/// ([`crate::codec::hevc::place::tests::placed_pictures_decode_as_in_their_own`]).
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn pictures_placed_in_one_stream_decode_as_in_their_own() {
    use crate::codec::encode::nal::{START_CODE, length_prefixed_units};
    use crate::codec::encode::record::Record;
    use crate::codec::encode::{Codec, EncoderSettings, InputFrame, RateControl};
    use crate::codec::hevc::hvcc::DecoderConfiguration;
    use crate::codec::hevc::place::tests::placed_pictures_decode_as_in_their_own;

    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
    for (profile, preset, (width, height)) in [
        (Profile::HevcMain, 1, (640, 360)),
        (Profile::HevcMain, 4, (640, 360)),
        (Profile::HevcMain, 7, (640, 360)),
        (Profile::HevcMain10, 4, (640, 360)),
        (Profile::HevcMain444, 1, (640, 360)),
        (Profile::HevcMain44410, 1, (640, 360)),
        // Where the GPU has two NVENCs, each codes a slice of such a picture.
        (Profile::HevcMain, 1, (3840, 2160)),
    ] {
        let params = EncodeParams {
            width,
            height,
            rate_control: RateControl::at_qp(26),
            gop_length: None,
            one_reference: true,
            preset,
            ..params(profile)
        };
        let mut encoders = [(); 3].map(|()| {
            let encoder = NvencEncoder::new(Arc::clone(&gpu), &params).expect("an NVENC session");
            let record = Record::of_annex_b(Codec::Hevc, encoder.sequence_parameters());
            (encoder, record.expect("a record"), 0)
        });
        let coded = |turn: usize, frame: &InputFrame<'_>, qp| {
            let (encoder, record, index) = &mut encoders[turn];
            let rate = RateControl::at_qp(qp);
            (encoder.reconfigure(rate, params.frame_rate)).expect("a QP");
            let [luma, chroma] = [&frame.planes[0], &frame.planes[1]];
            let packet = encoder.encode(&RawFrame {
                luma: (luma.data, luma.bytes_per_row),
                chroma: (chroma.data, chroma.bytes_per_row),
                index: *index,
                force_idr: *index == 0,
            });
            let packet = packet.expect("a frame NVENC takes").expect("a packet");
            let data = record.sample_data(&packet.data, *index == 0);
            *index += 1;
            (data.expect("a sample"), record.take_due())
        };
        let decoded = |record: &[u8], samples: &[Vec<u8>]| {
            let annex_b = |units: &[&[u8]]| -> Vec<u8> {
                (units.iter())
                    .flat_map(|unit| [&START_CODE, *unit].concat())
                    .collect()
            };
            let mut decoder = AnnexBDecoder::new(&gpu, AnnexBCodec::Hevc, &runtime);
            decoder.lands_range_extensions();
            let sets = DecoderConfiguration::parse(record).expect("a record");
            (decoder.parameter_sets(&annex_b(&sets.nal_units))).expect("the parameter sets");
            let picture = |sample: &Vec<u8>| {
                let unit = annex_b(&length_prefixed_units(sample).expect("NAL units"));
                let picture = decoder.decode(&unit).expect("a decode").expect("a picture");
                let read = picture.read_back((width, height)).expect("a read back");
                let planes = read.planes();
                (planes.iter().flat_map(|plane| plane.bytes.iter().copied())).collect()
            };
            samples.iter().map(picture).collect()
        };
        let mut settings = EncoderSettings::new(profile, width, height);
        settings.frame_rate = params.frame_rate;
        placed_pictures_decode_as_in_their_own(&settings, coded, decoded);
    }
}
