//! What the host's hardware decoders take ([`hardware_offers`]): for each profile, bit depth and
//! chroma format the arm would list, a session that requires the hardware decoder, made for a
//! stream of parameter sets written here (a 64x64 picture's; a VP9 stream has none, an AV1 one
//! its sequence header), is the host's answer. VideoToolbox has no list of its decoders'
//! profiles; a session it refuses is a stream it does not decode in hardware. Nor does it list
//! the sizes a decoder takes: [`hardware_takes`] asks it of a VP9 or AV1 stream's own.

use crate::codec::encode::bits::BitWriter;
use crate::codec::encode::hevc::{Pps, Sps, Tools, Vui};
use crate::codec::encode::{Profile, nal};
use crate::core::fourcc::FourCc;

use super::{Codec, Decoder, Destination, VtError};

/// A stream the host's hardware decodes, as the paravirtual decoder lists name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Offer {
    /// The codec.
    pub codec: Codec,
    /// H.264's `profile_idc`, HEVC's `general_profile_idc`, VP9's `profile`, AV1's
    /// `seq_profile`.
    pub profile_idc: u8,
    /// `chroma_format_idc`: 1 for 4:2:0, 2 for 4:2:2.
    pub chroma_format_idc: u8,
    /// Bits a sample.
    pub bit_depth: u8,
}

/// The streams the arm would list: H.264's Baseline, Main and High at 8 bits and High 10, HEVC's
/// Main, Main 10 and Main 4:2:2 10, VP9's Profile 0 at 8 bits and Profile 2 at 10, and AV1's Main
/// at 8 and 10 bits, each 4:2:0 but HEVC's last.
const CANDIDATES: [Offer; 11] = [
    offer(Codec::H264, 66, 1, 8),
    offer(Codec::H264, 77, 1, 8),
    offer(Codec::H264, 100, 1, 8),
    offer(Codec::H264, 110, 1, 10),
    offer(Codec::Hevc, 1, 1, 8),
    offer(Codec::Hevc, 2, 1, 10),
    offer(Codec::Hevc, 4, 2, 10),
    offer(Codec::Vp9, 0, 1, 8),
    offer(Codec::Vp9, 2, 1, 10),
    offer(Codec::Av1, 0, 1, 8),
    offer(Codec::Av1, 0, 1, 10),
];

const fn offer(codec: Codec, profile_idc: u8, chroma_format_idc: u8, bit_depth: u8) -> Offer {
    Offer {
        codec,
        profile_idc,
        chroma_format_idc,
        bit_depth,
    }
}

/// Each of the candidates the host's hardware decodes: those whose session that requires the
/// hardware decoder VideoToolbox makes.
pub fn hardware_offers() -> Vec<Offer> {
    CANDIDATES
        .into_iter()
        .filter(|offer| super::hardware_decodes(offer.codec))
        .filter(|offer| made(offer, (PROBE_SIZE, PROBE_SIZE)).is_some_and(|made| made.is_ok()))
        .collect()
}

/// Whether the host's hardware takes a VP9 or AV1 stream of `offer` whose pictures are `width` by
/// `height`: the error VideoToolbox answers the make of its session with where it does not. The
/// pictures' size is no part of an [`Offer`], and the hardware refuses some small ones. `Ok` for
/// H.264 and HEVC, whose probes' parameter sets say one size alone.
pub fn hardware_takes(offer: &Offer, width: u32, height: u32) -> Result<(), VtError> {
    match offer.codec {
        Codec::H264 | Codec::Hevc => Ok(()),
        Codec::Vp9 | Codec::Av1 => made(offer, (width, height)).unwrap_or(Ok(())),
    }
}

/// What the make of a session of `offer`, its pictures of `size` where it is VP9's or AV1's, that
/// requires the hardware decoder answers; `None` where no writer here makes its parameter sets.
fn made(offer: &Offer, size: (u32, u32)) -> Option<Result<(), VtError>> {
    let sets = parameter_sets(offer, size)?;
    let sets: Vec<&[u8]> = sets.iter().map(Vec::as_slice).collect();
    Some(Decoder::new(offer.codec, &sets, &destination(offer, size), true).map(drop))
}

/// The size of the probes' picture, a multiple of each codec's largest block.
const PROBE_SIZE: u32 = 64;

/// The two-plane CoreVideo format a picture of `offer` lands in, as the guest's own decoder
/// lands one (`paravirt`'s `Dpba`): video range, `420v`, `x420` or `x422`; of the picture's `size`
/// for VP9 and AV1, whose sessions have it from there.
fn destination(offer: &Offer, size: (u32, u32)) -> Destination {
    let format = match (offer.chroma_format_idc, offer.bit_depth) {
        (1, 8) => *b"420v",
        (1, _) => *b"x420",
        _ => *b"x422",
    };
    let (width, height) = match offer.codec {
        Codec::H264 | Codec::Hevc => (0, 0),
        Codec::Vp9 | Codec::Av1 => size,
    };
    Destination {
        pixel_format: FourCc(u32::from_be_bytes(format)),
        width,
        height,
        bytes_per_row_alignment: 64,
        plane_alignment: 256,
    }
}

/// The parameter sets of a stream of `offer`, none for VP9, of a 64x64 picture's or AV1's of
/// `size`; `None` for one no writer here makes, or an AV1 size its sequence header cannot say.
pub(crate) fn parameter_sets(offer: &Offer, size: (u32, u32)) -> Option<Vec<Vec<u8>>> {
    match offer.codec {
        Codec::H264 => Some(h264_sets(offer)),
        Codec::Hevc => hevc_sets(offer),
        Codec::Vp9 => Some(Vec::new()),
        Codec::Av1 => Some(vec![av1_sequence_of(offer, size)?]),
    }
}

/// An AV1 sequence header OBU of `offer`'s profile and depth, 4:2:0, for pictures of `size`, up to
/// 65536 a side, at level 6.3, with no coding tool past the bare ones (5.5).
fn av1_sequence_of(offer: &Offer, (width, height): (u32, u32)) -> Option<Vec<u8>> {
    let less_one = |side: u32| side.checked_sub(1).filter(|&n| n <= 0xffff);
    let (width, height) = (less_one(width)?, less_one(height)?);
    let mut w = BitWriter::new();
    w.u(3, u32::from(offer.profile_idc));
    w.flag(false); // still_picture
    w.flag(false); // reduced_still_picture_header
    w.flag(false); // timing_info_present_flag
    w.flag(false); // initial_display_delay_present_flag
    w.u(5, 0); // operating_points_cnt_minus_1
    w.u(12, 0); // operating_point_idc
    w.u(5, 19); // seq_level_idx
    w.flag(false); // seq_tier
    w.u(4, 15); // frame_width_bits_minus_1
    w.u(4, 15); // frame_height_bits_minus_1
    w.u(16, width); // max_frame_width_minus_1
    w.u(16, height); // max_frame_height_minus_1
    w.flag(false); // frame_id_numbers_present_flag
    w.flag(false); // use_128x128_superblock
    w.flag(false); // enable_filter_intra
    w.flag(false); // enable_intra_edge_filter
    w.flag(false); // enable_interintra_compound
    w.flag(false); // enable_masked_compound
    w.flag(false); // enable_warped_motion
    w.flag(false); // enable_dual_filter
    w.flag(false); // enable_order_hint
    w.flag(true); // seq_choose_screen_content_tools
    w.flag(true); // seq_choose_integer_mv
    w.flag(false); // enable_superres
    w.flag(false); // enable_cdef
    w.flag(false); // enable_restoration
    w.flag(offer.bit_depth > 8); // high_bitdepth
    w.flag(false); // mono_chrome
    w.flag(false); // color_description_present_flag
    w.flag(false); // color_range
    w.u(2, 0); // chroma_sample_position
    w.flag(false); // separate_uv_delta_q
    w.flag(false); // film_grain_params_present
    w.trailing_bits();
    let payload = w.into_bytes();
    // OBU_SEQUENCE_HEADER with its size, of one byte.
    let mut obu = vec![0x0a, payload.len() as u8];
    obu.extend_from_slice(&payload);
    Some(obu)
}

/// An H.264 SPS and PPS of `offer`'s profile, chroma format and depth, for a 64x64 picture of
/// frames, level 3 (7.3.2.1.1, 7.3.2.2).
fn h264_sets(offer: &Offer) -> Vec<Vec<u8>> {
    let mbs = PROBE_SIZE / 16;
    let mut w = BitWriter::new();
    w.u(8, u32::from(offer.profile_idc));
    w.u(8, 0); // constraint_set flags
    w.u(8, 30); // level_idc
    w.ue(0); // seq_parameter_set_id
    if offer.profile_idc >= 100 {
        w.ue(u32::from(offer.chroma_format_idc));
        w.ue(u32::from(offer.bit_depth.saturating_sub(8))); // bit_depth_luma_minus8
        w.ue(u32::from(offer.bit_depth.saturating_sub(8))); // bit_depth_chroma_minus8
        w.flag(false); // qpprime_y_zero_transform_bypass_flag
        w.flag(false); // seq_scaling_matrix_present_flag
    }
    w.ue(0); // log2_max_frame_num_minus4
    w.ue(2); // pic_order_cnt_type
    w.ue(1); // max_num_ref_frames
    w.flag(false); // gaps_in_frame_num_value_allowed_flag
    w.ue(mbs - 1); // pic_width_in_mbs_minus1
    w.ue(mbs - 1); // pic_height_in_map_units_minus1
    w.flag(true); // frame_mbs_only_flag
    w.flag(true); // direct_8x8_inference_flag
    w.flag(false); // frame_cropping_flag
    w.flag(false); // vui_parameters_present_flag
    w.trailing_bits();
    let sps = nal::escape(&[0x67], &w.into_bytes());
    let mut w = BitWriter::new();
    w.ue(0); // pic_parameter_set_id
    w.ue(0); // seq_parameter_set_id
    w.flag(false); // entropy_coding_mode_flag
    w.flag(false); // bottom_field_pic_order_in_frame_present_flag
    w.ue(0); // num_slice_groups_minus1
    w.ue(0); // num_ref_idx_l0_default_active_minus1
    w.ue(0); // num_ref_idx_l1_default_active_minus1
    w.flag(false); // weighted_pred_flag
    w.u(2, 0); // weighted_bipred_idc
    w.se(0); // pic_init_qp_minus26
    w.se(0); // pic_init_qs_minus26
    w.se(0); // chroma_qp_index_offset
    w.flag(true); // deblocking_filter_control_present_flag
    w.flag(false); // constrained_intra_pred_flag
    w.flag(false); // redundant_pic_cnt_present_flag
    w.trailing_bits();
    let pps = nal::escape(&[0x68], &w.into_bytes());
    vec![sps, pps]
}

/// The coding tools of the probes' HEVC streams: 8x8 to 32x32 coding blocks, 4x4 to 32x32
/// transform blocks, and nothing else.
const TOOLS: Tools = Tools {
    log2_min_cb_size: 3,
    log2_ctb_size: 5,
    log2_min_tb_size: 2,
    log2_max_tb_size: 5,
    max_transform_hierarchy_depth_inter: 0,
    max_transform_hierarchy_depth_intra: 0,
    amp: false,
    sao: false,
    strong_intra_smoothing: false,
    transform_skip: false,
    cu_qp_delta: false,
    cu_qp_delta_required: false,
    constrained_intra_pred: false,
};

/// An HEVC VPS, SPS and PPS of `offer`, by the encoders' writers, for a 64x64 picture at level
/// 3; `None` for a profile they do not write.
fn hevc_sets(offer: &Offer) -> Option<Vec<Vec<u8>>> {
    let profile = match (offer.profile_idc, offer.chroma_format_idc, offer.bit_depth) {
        (1, 1, 8) => Profile::HevcMain,
        (2, 1, 10) => Profile::HevcMain10,
        (4, 2, 10) => Profile::HevcMain42210,
        _ => return None,
    };
    let sps = Sps {
        profile,
        level_idc: 90,
        width: PROBE_SIZE,
        height: PROBE_SIZE,
        crop_right: 0,
        crop_bottom: 0,
        max_dec_pic_buffering_minus1: 1,
        max_num_reorder_pics: 0,
        tools: TOOLS,
        vui: Vui::default(),
    };
    let pps = Pps {
        init_qp: 26,
        tools: TOOLS,
    };
    Some(vec![sps.vps_nal(), sps.sps_nal().ok()?, pps.to_nal().ok()?])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::av1::{obu::obus, sequence::SequenceHeader};
    use crate::codec::h264::nal::NalUnit;

    /// Each candidate's parameter sets are written: H.264's an SPS (7) and a PPS (8), HEVC's
    /// a VPS (32), an SPS (33) and a PPS (34), each a NAL unit of its type, VP9's none, and
    /// AV1's a sequence header OBU (1) that says its depth.
    #[test]
    fn every_candidate_has_its_parameter_sets() {
        for offer in CANDIDATES {
            let sets = parameter_sets(&offer, (64, 64)).expect("its parameter sets");
            let types: Vec<u8> = sets
                .iter()
                .map(|set| match offer.codec {
                    Codec::H264 => NalUnit::new(set).expect("a NAL unit").unit_type(),
                    Codec::Hevc => (set[0] >> 1) & 0x3f,
                    Codec::Vp9 => unreachable!("VP9 has no parameter sets"),
                    Codec::Av1 => {
                        let unit = obus(set).next().expect("an OBU").expect("reads");
                        let header = SequenceHeader::parse(unit.payload).expect("a header");
                        assert_eq!(header.color.bit_depth, offer.bit_depth);
                        assert_eq!((header.max_frame_width, header.max_frame_height), (64, 64));
                        unit.obu_type
                    }
                })
                .collect();
            let want: &[u8] = match offer.codec {
                Codec::H264 => &[7, 8],
                Codec::Hevc => &[32, 33, 34],
                Codec::Vp9 => &[],
                Codec::Av1 => &[1],
            };
            assert_eq!(types, want, "{offer:?}");
        }
    }

    /// The H.264 SPS of High 10 says its profile and 10-bit samples: `profile_idc` 110, and
    /// `bit_depth_luma_minus8` and `bit_depth_chroma_minus8` of 2 each (ue `011`), read back by
    /// the decoder's own SPS parser.
    #[test]
    fn the_high_10_sps_says_ten_bits() {
        let sets = h264_sets(&offer(Codec::H264, 110, 1, 10));
        let sps = crate::codec::h264::sps::Sps::parse(&sets[0]).expect("an SPS");
        assert_eq!(sps.profile_idc, 110);
        assert_eq!(sps.bit_depth_luma_minus8, 2);
        assert_eq!(sps.bit_depth_chroma_minus8, 2);
        assert_eq!(sps.chroma_format_idc, 1);
    }

    /// An AV1 sequence header says the size asked, of 1 to 65536 a side, and none past them.
    #[test]
    fn an_av1_probe_says_its_size() {
        let av1 = offer(Codec::Av1, 0, 1, 8);
        for size in [(1, 1), (98, 62), (8192, 4352), (65536, 65536)] {
            let set = av1_sequence_of(&av1, size).expect("a sequence header");
            let unit = obus(&set).next().expect("an OBU").expect("reads");
            let header = SequenceHeader::parse(unit.payload).expect("a header");
            assert_eq!((header.max_frame_width, header.max_frame_height), size);
        }
        assert_eq!(av1_sequence_of(&av1, (0, 64)), None);
        assert_eq!(av1_sequence_of(&av1, (64, 65537)), None);
    }

    /// The sizes at which the host's hardware makes no session of VP9 or AV1, printed; among
    /// them, of AV1, our 98x62 stream's, and neither 640x360 nor 1920x1080 of either.
    #[test]
    #[ignore = "needs VideoToolbox's hardware decoder of AV1: run on a Mac host that has one"]
    fn the_hardware_refuses_av1_streams_of_some_small_sizes() {
        for of in [offer(Codec::Vp9, 0, 1, 8), offer(Codec::Av1, 0, 1, 8)] {
            let sides = [2, 16, 32, 48, 62, 63, 64, 66, 98, 128];
            let small = sides.iter().flat_map(|&w| sides.map(|h| (w, h)));
            let large = [(8192, 4352), (8192, 8192), (16384, 16384)];
            let refused: Vec<_> = (small.chain(large))
                .filter_map(|(w, h)| Some((w, h, hardware_takes(&of, w, h).err()?.status)))
                .collect();
            eprintln!("{:?} sizes refused: {refused:?}", of.codec);
            for (width, height) in [(640, 360), (1920, 1080), (1080, 1920)] {
                assert!(hardware_takes(&of, width, height).is_ok(), "{of:?}");
            }
        }
        assert!(hardware_takes(&offer(Codec::Av1, 0, 1, 8), 98, 62).is_err());
    }

    /// The candidates the host's hardware decodes, printed, H.264 High and HEVC Main among them,
    /// which every Mac host's hardware decoder takes.
    #[test]
    #[ignore = "needs VideoToolbox's hardware decoder: run on a Mac host"]
    fn the_hosts_answers_are_listed() {
        let offers = hardware_offers();
        eprintln!("hardware offers: {offers:?}");
        assert!(
            offers.contains(&offer(Codec::H264, 100, 1, 8)),
            "H.264 High"
        );
        assert!(offers.contains(&offer(Codec::Hevc, 1, 1, 8)), "HEVC Main");
    }
}
