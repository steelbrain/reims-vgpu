//! A VP9 [`AnnexBDecoder`] on the NVIDIA host: libvpx's streams
//! (`crate::codec::vp9::tests`) decoded, each frame read back and hashed as
//! libvpx's own decode of it hashes (NV12, P010 and P012 planes, rows
//! packed), MD5 by MD5.

use std::sync::Arc;

use reims_vgpu_video_conformance::md5::Md5;

use super::*;
use crate::codec::vp9::tests::{
    FORMAT_STREAMS, LAYERS_IVF, LAYERS_MD5, PROFILE_0_IVF, PROFILE_0_MD5, PROFILE_2_IVF,
    PROFILE_2_MD5, RESIZE_IVF, RESIZE_MD5, ivf_frames, resize_size,
};
use crate::core::runtime::Runtime;
use crate::nvidia::cuda::{Gpu, GpuSelector};
use crate::vaapi::gated::GatedRuntime;

fn gpu() -> Arc<Gpu> {
    Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"))
}

/// Decodes `file`, whose frame `n` is `size(n)`, and hashes each frame read
/// back; with the decoder's count of the bitstreams it sent.
fn decoded_md5s(
    gpu: &Arc<Gpu>,
    file: &[u8],
    size: impl Fn(usize) -> (u32, u32),
) -> (Vec<String>, Bitstreams) {
    let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
    let mut decoder = AnnexBDecoder::new(gpu, AnnexBCodec::Vp9, &runtime);
    decoder.make_room_for(size(0));
    let mut hashes = Vec::new();
    for (n, sample) in ivf_frames(file).into_iter().enumerate() {
        let picture = (decoder.decode(sample))
            .unwrap_or_else(|error| panic!("sample {n}: {error}"))
            .unwrap_or_else(|| panic!("sample {n} shows no frame"));
        let (x, y, width, height) = picture.crop();
        let (want_width, want_height) = size(n);
        assert_eq!(
            (x, y, width, height),
            (0, 0, want_width, want_height),
            "sample {n}"
        );
        let read = picture.read_back((width, height)).expect("a read back");
        let mut md5 = Md5::new();
        for plane in read.planes() {
            md5.update(plane.bytes);
        }
        hashes.push(md5.hex());
    }
    (hashes, decoder.bitstreams())
}

/// Decodes `file`, a 640x360 stream of the codec module's two, and hashes each
/// frame read back.
fn frame_md5s(gpu: &Arc<Gpu>, file: &[u8]) -> Vec<String> {
    let (hashes, bitstreams) = decoded_md5s(gpu, file, |_| (640, 360));
    assert_eq!(
        bitstreams,
        Bitstreams {
            in_place: 33,
            gathered: 0
        },
        "every frame, the superframes' hidden ones too, sent in place"
    );
    hashes
}

/// Each frame of profile 2 at 12 bits, decoded into P016, is libvpx's: NVDEC
/// puts a sample's 12 bits at the top of its word, as the stream's MD5s,
/// over P012's planes, hash them. Every frame, the hidden ones too, is sent
/// in place.
#[test]
#[ignore = "needs an NVIDIA GPU that decodes VP9 profile 2 at 12 bits: run on the NVIDIA host"]
fn a_12_bit_profile_2_stream_decodes_to_libvpx_frames() {
    let stream = &FORMAT_STREAMS[0];
    assert_eq!((stream.profile, stream.depth), (2, 12), "{}", stream.name);
    let (got, bitstreams) = decoded_md5s(&gpu(), stream.ivf, |_| (352, 288));
    let want: Vec<&str> = stream.md5.lines().collect();
    assert_eq!(got.len(), want.len(), "frames");
    for (frame, (got, want)) in got.iter().zip(&want).enumerate() {
        assert_eq!(got, want, "frame {frame}");
    }
    assert_eq!(bitstreams.gathered, 0, "every frame sent in place");
}

/// Each frame of profile 0, into NV12, and of profile 2, into P016 (P010's
/// samples for 10 bits), is libvpx's.
#[test]
#[ignore = "needs an NVIDIA GPU that decodes VP9 profiles 0 and 2: run on the NVIDIA host"]
fn libvpx_streams_decode_to_libvpx_frames() {
    let gpu = gpu();
    for (name, file, md5s) in [
        ("profile 0", PROFILE_0_IVF, PROFILE_0_MD5),
        ("profile 2", PROFILE_2_IVF, PROFILE_2_MD5),
    ] {
        let got = frame_md5s(&gpu, file);
        let want: Vec<&str> = md5s.lines().collect();
        assert_eq!(got.len(), want.len(), "{name}: frames");
        for (frame, (got, want)) in got.iter().zip(&want).enumerate() {
            assert_eq!(got, want, "{name}: frame {frame}");
        }
    }
}

/// Each frame of profile 0, of profile 2 at 10 bits, and of the stream whose
/// inter frames change size, is libvpx's on a kept 1920x1088 decoder of its bit
/// depth, taken rather than made (`nvdec::decoder`): reconfigured to the
/// stream's size as it is taken, its smaller frames mapped as on a decoder made
/// for the stream.
#[test]
#[ignore = "needs an NVIDIA GPU that decodes VP9 profiles 0 and 2: run on the NVIDIA host"]
fn libvpx_streams_on_a_kept_larger_decoder_decode_to_libvpx_frames() {
    use std::sync::atomic::Ordering;

    use crate::nvidia::nvdec::decoder::{Decoder, DecoderSpec, MAX_SURFACES, TAKEN};
    use crate::nvidia::nvdec::{ChromaFormat, NvdecCodec};

    let gpu = gpu();
    // Keeps a 1920x1088 decoder of `bit_depth`; the count of decoders taken after it.
    let keep = |bit_depth| {
        let spec = DecoderSpec {
            codec: NvdecCodec::Vp9,
            chroma: ChromaFormat::Yuv420,
            bit_depth,
            width: 1920,
            height: 1088,
            surfaces: MAX_SURFACES,
        };
        drop(Decoder::new(Arc::clone(&gpu), &spec).expect("a decoder"));
        TAKEN.load(Ordering::Relaxed)
    };
    let check =
        |name: &str, file: &[u8], md5s: &str, bit_depth, size: &dyn Fn(usize) -> (u32, u32)| {
            let taken = keep(bit_depth);
            let (got, _) = decoded_md5s(&gpu, file, size);
            assert!(
                TAKEN.load(Ordering::Relaxed) > taken,
                "{name}: the kept decoder taken"
            );
            let want: Vec<&str> = md5s.lines().collect();
            assert_eq!(got.len(), want.len(), "{name}: frames");
            for (frame, (got, want)) in got.iter().zip(&want).enumerate() {
                assert_eq!(got, want, "{name}: frame {frame}, {:?}", size(frame));
            }
        };
    check("profile 0", PROFILE_0_IVF, PROFILE_0_MD5, 8, &|_| {
        (640, 360)
    });
    check("profile 2", PROFILE_2_IVF, PROFILE_2_MD5, 10, &|_| {
        (640, 360)
    });
    check("resize", RESIZE_IVF, RESIZE_MD5, 8, &resize_size);
}

/// A VP9 stream takes no kept decoder short of the surfaces it asks
/// (`nvdec::decoder`'s `adds_surfaces`): with a 1024x1024 decoder of its bit
/// depth made with 2 surfaces kept, one is made for profile 0 and for profile 2
/// at 10 bits, and each frame, every one held until no surface is free, more of
/// them than 2, is libvpx's. The streams' second samples, superframes of two
/// frames, are the ones that kept decoder, reconfigured to the streams' 11
/// surfaces, did not decode (job 83719).
#[test]
#[ignore = "needs an NVIDIA GPU that decodes VP9 profiles 0 and 2: run on the NVIDIA host"]
fn libvpx_streams_take_no_kept_decoder_short_of_surfaces() {
    use std::sync::atomic::Ordering;

    use super::tests::{held_md5s, keep_one_of_2_surfaces};
    use crate::nvidia::nvdec::NvdecCodec;
    use crate::nvidia::nvdec::decoder::{MADE, TAKEN};

    let gpu = gpu();
    let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
    for (name, file, md5s, bit_depth) in [
        ("profile 0", PROFILE_0_IVF, PROFILE_0_MD5, 8),
        ("profile 2", PROFILE_2_IVF, PROFILE_2_MD5, 10),
    ] {
        let (taken, made) = keep_one_of_2_surfaces(&gpu, NvdecCodec::Vp9, bit_depth);
        let mut decoder = AnnexBDecoder::new(&gpu, AnnexBCodec::Vp9, &runtime);
        let got = held_md5s(&mut decoder, ivf_frames(file));
        assert_eq!(TAKEN.load(Ordering::Relaxed), taken, "{name}: none taken");
        assert_eq!(MADE.load(Ordering::Relaxed), made + 1, "{name}: one made");
        assert!(got.len() > 2, "{name}: {} pictures held", got.len());
        let want: Vec<&str> = md5s.lines().take(got.len()).collect();
        assert_eq!(got, want, "{name}: libvpx's frames");
        eprintln!("{name}: {} pictures held", got.len());
    }
}

/// Each frame of the stream whose inter frames change size is libvpx's, at its
/// own size: the frames after each change predict from frames of the size
/// before, which NVDEC scales, as it names them by their surfaces in one
/// decoder.
#[test]
#[ignore = "needs an NVIDIA GPU that decodes VP9 profile 0: run on the NVIDIA host"]
fn a_stream_whose_inter_frames_change_size_decodes_to_libvpx_frames() {
    let (got, bitstreams) = decoded_md5s(&gpu(), RESIZE_IVF, resize_size);
    let want: Vec<&str> = RESIZE_MD5.lines().collect();
    assert_eq!(got.len(), want.len(), "frames");
    for (frame, (got, want)) in got.iter().zip(&want).enumerate() {
        assert_eq!(got, want, "frame {frame}, {:?}", resize_size(frame));
    }
    assert_eq!(bitstreams.gathered, 0, "every frame sent in place");
}

/// Each picture of the stream of spatial layers is libvpx's: its largest layer,
/// which predicts from the smaller ones before it, in the one decoder made for
/// it at the first and smallest frame, and whose segment maps each start from an
/// empty one, never from another layer's. All three frames of each sample are sent
/// in place.
#[test]
#[ignore = "needs an NVIDIA GPU that decodes VP9 profile 0: run on the NVIDIA host"]
fn a_stream_of_spatial_layers_decodes_to_libvpx_frames() {
    let (got, bitstreams) = decoded_md5s(&gpu(), LAYERS_IVF, |_| (640, 360));
    let want: Vec<&str> = LAYERS_MD5.lines().collect();
    assert_eq!(got.len(), want.len(), "frames");
    for (frame, (got, want)) in got.iter().zip(&want).enumerate() {
        assert_eq!(got, want, "frame {frame}");
    }
    let (in_place, gathered) = (3 * want.len() as u64, 0);
    assert_eq!(bitstreams, Bitstreams { in_place, gathered });
}

/// A stream that starts after its key frame misses its references, as a
/// picture's error, and decodes from the key frame on.
#[test]
#[ignore = "needs an NVIDIA GPU that decodes VP9 profile 0: run on the NVIDIA host"]
fn a_stream_that_starts_after_its_key_frame_decodes_from_the_key_frame() {
    let gpu = gpu();
    let runtime: Arc<dyn Runtime> = Arc::new(GatedRuntime);
    let samples = ivf_frames(PROFILE_0_IVF);
    let mut decoder = AnnexBDecoder::new(&gpu, AnnexBCodec::Vp9, &runtime);
    let error = decoder.decode(samples[1]).err().expect("no reference");
    assert!(error.is_picture_error(), "{error}");
    assert!(
        matches!(error, Error::MissingReference(_)),
        "a missing reference: {error}"
    );
    assert!(decoder.decode(samples[0]).expect("the key frame").is_some());
    assert!(decoder.decode(samples[1]).expect("the next").is_some());
    assert!(decoder.parameter_sets(&[]).is_ok());
    assert!(matches!(
        decoder.parameter_sets(&[0, 0, 1]),
        Err(Error::Bitstream(_))
    ));
}
