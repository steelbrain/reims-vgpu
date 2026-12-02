use reims_vgpu_video::core::surfaces::PlaneLayout;
use reims_vgpu_video::paravirt::{self, Stream};
use reims_vgpu_video::videotoolbox::{Codec, Offer, SurfacePlane};

use super::{PlaneCopy, declines, decoder_list, plane_copies};

fn offer(codec: Codec, profile_idc: u8, chroma_format_idc: u8, bit_depth: u8) -> Offer {
    Offer {
        codec,
        profile_idc,
        chroma_format_idc,
        bit_depth,
    }
}

fn stream(codec: paravirt::Codec, profile: u8, chroma: u8, bits: u8) -> Stream {
    Stream {
        codec,
        profile,
        chroma_format_idc: chroma,
        luma_bits: bits,
        chroma_bits: bits,
        width: 1920,
        height: 1080,
        range_extensions: false,
    }
}

/// The decoder list names each codec the host answers once, its profiles in ascending order
/// whatever the host's order, at the codec's top level; a codec it answers none of is not
/// listed.
#[test]
fn the_decoder_list_names_what_the_host_answers() {
    let offers = [
        offer(Codec::H264, 110, 1, 10),
        offer(Codec::H264, 100, 1, 8),
        offer(Codec::H264, 66, 1, 8),
    ];
    assert_eq!(
        decoder_list(&offers),
        [paravirt::Decoder {
            codec: paravirt::Codec::H264,
            profiles: vec![66, 100, 110],
            max_level: 62,
        }]
    );
    let offers = [offer(Codec::Hevc, 2, 1, 10), offer(Codec::Hevc, 1, 1, 8)];
    assert_eq!(
        decoder_list(&offers),
        [paravirt::Decoder {
            codec: paravirt::Codec::Hevc,
            profiles: vec![1, 2],
            max_level: 186,
        }]
    );
}

/// A stream of a chroma format and depth the host answers is taken; one of a depth or chroma
/// format it answers none of, of its codec, is declined, saying so.
#[test]
fn a_stream_the_host_answers_none_of_is_declined() {
    let offers = [offer(Codec::H264, 100, 1, 8), offer(Codec::Hevc, 2, 1, 10)];
    let h264 = |chroma, bits| stream(paravirt::Codec::H264, 100, chroma, bits);
    assert_eq!(declines(&offers, Codec::H264, &h264(1, 8)), None);
    let why = declines(&offers, Codec::H264, &h264(1, 10)).expect("declined");
    assert!(why.contains("at 10 and 10 bits"), "{why}");
    assert!(declines(&offers, Codec::H264, &h264(2, 8)).is_some());
    let hevc = stream(paravirt::Codec::Hevc, 2, 1, 10);
    assert_eq!(declines(&offers, Codec::Hevc, &hevc), None);
}

fn source(offset: usize, pitch: usize, width: usize, height: usize, bpe: usize) -> SurfacePlane {
    SurfacePlane {
        offset,
        bytes_per_row: pitch,
        width,
        height,
        bytes_per_element: bpe,
    }
}

fn destination(offset: usize, pitch: usize, width: u32, height: u32) -> PlaneLayout {
    PlaneLayout {
        offset,
        bytes_per_row: pitch,
        width,
        height,
    }
}

/// A 1080p `420v` picture laid out as the guest's surface (rows of 1920 bytes, chroma at the
/// next 256-byte boundary) is one copy a plane, each from its first row's first byte to its
/// last row's last.
#[test]
fn planes_at_the_surfaces_pitch_copy_whole() {
    let chroma = 1920 * 1080;
    let source = [source(0, 1920, 1920, 1080, 1), source(chroma, 1920, 960, 540, 2)];
    let target = [destination(0, 1920, 1920, 1080), destination(chroma, 1920, 960, 540)];
    let copies = plane_copies(&source, &target, chroma * 3 / 2, chroma * 3 / 2).unwrap();
    let runs: Vec<_> = copies.iter().flat_map(PlaneCopy::runs).collect();
    assert_eq!(runs, [(0, 0, 1920 * 1080), (chroma, chroma, 1920 * 540)]);
}

/// Planes at another pitch than the surface's copy a row at a time, each row's texels alone,
/// so the bytes past them in the surface's rows stay.
#[test]
fn planes_at_another_pitch_copy_by_rows() {
    let source = [source(0, 2048, 1920, 2, 1)];
    let target = [destination(512, 1984, 1920, 2)];
    let copies = plane_copies(&source, &target, 4096, 512 + 1984 * 2).unwrap();
    let runs: Vec<_> = copies.iter().flat_map(PlaneCopy::runs).collect();
    assert_eq!(runs, [(0, 512, 1920), (2048, 512 + 1984, 1920)]);
}

/// A picture whose planes pass the guest's surface, or that has another number of planes, is
/// not copied.
#[test]
fn a_picture_that_does_not_fit_its_surface_is_refused() {
    let source = [source(0, 1920, 1920, 1080, 1)];
    let target = [destination(0, 1920, 1920, 1080)];
    assert!(plane_copies(&source, &target, 1920 * 1080, 1920 * 1079).is_err());
    assert!(plane_copies(&source, &[], 1920 * 1080, 1920 * 1080).is_err());
    let wide = [destination(0, 1024, 1920, 1080)];
    assert!(plane_copies(&source, &wide, 1920 * 1080, 1 << 24).is_err());
}
