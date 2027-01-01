//! Pictures that several encoders coded, placed in one HEVC stream.
//!
//! An encoder that predicts each picture from its last alone, as a
//! low-latency one does, codes one chain of pictures. Where a stream's
//! pictures take turns, as the strips of a display do, an encoder codes each
//! chain, and their pictures are placed in the one stream here:
//! [`Sets::place`] writes a picture's slice header again, with its order
//! count and its reference picture set in that stream, and [`Sets::new`] the
//! parameter sets. The slice data stays as it was coded: without temporal
//! motion vectors, which [`Sets::new`] refuses, it has no use for order
//! counts.

use std::sync::Arc;

use super::Error;
use super::hvcc::DecoderConfiguration;
use super::nal::{NalUnit, is_idr, is_irap, nal_type, payload_reader};
use super::pps::Pps;
use super::slice::{SliceHeader, SliceType};
use super::sps::Sps;
use crate::codec::encode::bits::BitWriter;
use crate::codec::encode::nal::{escape, length_prefixed_units, push_length_prefixed};
use crate::codec::encode::{EncoderSettings, hevc as encode};
use crate::codec::h264::bits::ceil_log2;
use crate::codec::num::ToUsize;

/// A picture's place in the stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    /// Its order count: the pictures since the last IDR picture, 0 for an IDR
    /// picture itself.
    pub(crate) order: u32,
    /// The pictures the DPB keeps for it and for those after it, each by how
    /// far before it its order count is, nearest first.
    pub(crate) kept: Vec<u32>,
    /// The one of `kept` it predicts from; none for an intra picture.
    pub(crate) reference: Option<u32>,
}

/// An encoder's parameter sets, and with them those of the stream its
/// pictures are placed in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Sets {
    sps: Arc<Sps>,
    pps: Arc<Pps>,
    /// The stream's `hvcC` record.
    record: Arc<[u8]>,
}

impl Sets {
    /// The sets of `record`, an encoder's `hvcC`, for a stream at `settings`.
    pub(crate) fn new(record: &[u8], settings: &EncoderSettings) -> Result<Self, Error> {
        let units = DecoderConfiguration::parse(record)?.nal_units;
        let [_, sps, pps_unit] = units[..] else {
            return Err(Error::Unsupported("a record of other than three sets"));
        };
        let (sps, pps) = (Sps::parse(sps)?, Pps::parse(pps_unit)?);
        if sps.sps_seq_parameter_set_id > 0
            || sps.scaling_list_enabled_flag
            || sps.pcm.is_some()
            || sps.long_term_ref_pics_present_flag
            || sps.sps_temporal_mvp_enabled_flag
            || sps.sps_range_extension_flag
            || pps.dependent_slice_segments_enabled_flag
            || pps.output_flag_present_flag
            || pps.num_extra_slice_header_bits > 0
        {
            return Err(Error::Unsupported("the tools of a picture to place"));
        }
        let min_cb = sps.log2_min_luma_coding_block_size_minus3.saturating_add(3);
        let min_tb = (sps.log2_min_luma_transform_block_size_minus2).saturating_add(2);
        let (_, _, width, height) = sps.crop_rect();
        // A DPB of 16 pictures, the most there is, which takes a level of its own (A.4.2).
        let needs = encode::LevelNeeds {
            profile: settings.profile,
            width: sps.pic_width_in_luma_samples,
            height: sps.pic_height_in_luma_samples,
            frames_per_second: settings.frame_rate.as_f64(),
            bits_per_second: None,
            dpb_pictures: 16,
        };
        let level = sps.profile_tier_level.general_level_idc;
        let stream = encode::Sps {
            profile: settings.profile,
            level_idc: encode::choose_level(Some(level), &needs),
            width: needs.width,
            height: needs.height,
            crop_right: needs.width.saturating_sub(width),
            crop_bottom: needs.height.saturating_sub(height),
            max_dec_pic_buffering_minus1: needs.dpb_pictures.saturating_sub(1),
            max_num_reorder_pics: 0,
            tools: encode::Tools {
                log2_min_cb_size: min_cb,
                log2_ctb_size: min_cb.saturating_add(sps.log2_diff_max_min_luma_coding_block_size),
                log2_min_tb_size: min_tb,
                log2_max_tb_size: (min_tb)
                    .saturating_add(sps.log2_diff_max_min_luma_transform_block_size),
                max_transform_hierarchy_depth_inter: sps.max_transform_hierarchy_depth_inter,
                max_transform_hierarchy_depth_intra: sps.max_transform_hierarchy_depth_intra,
                amp: sps.amp_enabled_flag,
                sao: sps.sample_adaptive_offset_enabled_flag,
                strong_intra_smoothing: sps.strong_intra_smoothing_enabled_flag,
                // The PPS says the rest, and stays the encoder's.
                transform_skip: false,
                cu_qp_delta: false,
                cu_qp_delta_required: false,
                constrained_intra_pred: false,
            },
            vui: encode::Vui {
                sample_aspect_ratio: settings.sample_aspect_ratio,
                full_range: settings.full_range,
                colour: settings.colour,
                timing: None,
            },
        };
        let record = (stream.sps_nal().ok())
            .and_then(|sps| encode::hvcc(&stream.vps_nal(), &sps, pps_unit))
            .ok_or(Error::Unsupported("sets that make no record"))?;
        Ok(Self {
            sps: Arc::new(sps),
            pps: Arc::new(pps),
            record: record.into(),
        })
    }

    /// The stream's `hvcC` record.
    pub(crate) fn record(&self) -> Arc<[u8]> {
        Arc::clone(&self.record)
    }

    /// `sample`, the length-prefixed units of a picture of the encoder's, at
    /// `place`: each slice with its header written again, and any other unit
    /// as it is.
    pub(crate) fn place(&self, sample: &[u8], place: &Place) -> Result<Vec<u8>, Error> {
        let mut placed = Vec::with_capacity(sample.len().saturating_add(64));
        for unit in length_prefixed_units(sample).ok_or(Error::BadLengthPrefix)? {
            let nal = NalUnit::new(unit)?;
            if nal.is_vcl() {
                push_length_prefixed(&mut placed, &self.slice(nal, place)?);
            } else {
                push_length_prefixed(&mut placed, unit);
            }
        }
        Ok(placed)
    }

    /// `nal`, a slice of a picture, at `place`.
    fn slice(&self, nal: NalUnit<'_>, place: &Place) -> Result<Vec<u8>, Error> {
        let (sps, pps) = (|_| Some(self.sps.clone()), |_| Some(self.pps.clone()));
        let header = SliceHeader::parse(nal, pps, sps, None)?;
        // Each list of a P or B slice is the set's one picture in use. An I slice has none, in a
        // picture that was planned to predict from another too.
        let fits = header.slice_type == SliceType::I
            || place.reference.is_some()
                && header.num_pic_total_curr == 1
                && header.num_ref_idx_l0_active_minus1 == 0
                && header.num_ref_idx_l1_active_minus1 == 0;
        if !fits {
            return Err(Error::Unsupported("a slice of another shape to place"));
        }
        let idr = place.order == 0;
        let (mut from, mut to) = (payload_reader(&nal)?, BitWriter::new());
        let first = from.bit()?;
        to.flag(first); // first_slice_segment_in_pic_flag
        from.skip(is_irap(nal.unit_type()).into())?;
        if idr {
            to.flag(false); // no_output_of_prior_pics_flag
        }
        to.ue(from.ue()?); // slice_pic_parameter_set_id
        if !first {
            let bits = ceil_log2(self.sps.pic_size_in_ctbs().to_usize());
            to.u(bits, from.bits(bits)?); // slice_segment_address
        }
        to.ue(from.ue()?); // slice_type
        if !is_idr(nal.unit_type()) {
            // Its order count, and its own set or the number of one of the SPS's.
            from.skip(u32::from(self.sps.log2_max_pic_order_cnt_lsb_minus4) + 4)?;
            let named = from.bit()?;
            let number = ceil_log2(self.sps.short_term_ref_pic_sets.len());
            from.skip(if named { number } else { header.st_rps_bits })?;
        }
        if !idr {
            let bits = u32::from(encode::LOG2_MAX_PIC_ORDER_CNT_LSB_MINUS4) + 4;
            to.u(bits, place.order); // slice_pic_order_cnt_lsb, the count's low bits
            to.flag(false); // short_term_ref_pic_set_sps_flag
            write_set(&mut to, &place.kept, place.reference)?;
        }
        let bytes = header.header_bytes.to_usize();
        let end = (bytes.checked_mul(8)).ok_or(Error::Overflow("the slice header's length"))?;
        let mut rest = Vec::new();
        while from.position() < end {
            rest.push(from.bit()?);
        }
        while rest.pop() == Some(false) {} // byte_alignment(): a 1, then 0s
        rest.into_iter().for_each(|bit| to.flag(bit));
        to.trailing_bits();
        let unit_type = if idr {
            nal_type::IDR_W_RADL
        } else {
            nal_type::TRAIL_R
        };
        let mut placed = escape(&[unit_type << 1, 1], &to.into_bytes());
        // The header ends in a byte that is not 0, here as in the encoder's
        // unit, so the slice data is escaped as it was.
        let data = (bytes.checked_add(header.emulation_prevention_bytes.to_usize()))
            .and_then(|at| nal.bytes().get(at..))
            .ok_or(Error::Truncated)?;
        placed.extend_from_slice(data);
        Ok(placed)
    }
}

/// `st_ref_pic_set()` (7.3.7) of the pictures `kept`, one of them the picture's
/// `reference`, where the SPS has no set.
fn write_set(to: &mut BitWriter, kept: &[u32], reference: Option<u32>) -> Result<(), Error> {
    to.ue(u32::try_from(kept.len()).unwrap_or(u32::MAX)); // num_negative_pics
    to.ue(0); // num_positive_pics
    let mut nearer = 0;
    for &distance in kept {
        let minus1 = (distance.checked_sub(nearer)).and_then(|step| step.checked_sub(1));
        to.ue(minus1.ok_or(Error::OutOfRange("delta_poc_s0_minus1"))?);
        to.flag(reference == Some(distance)); // used_by_curr_pic_s0_flag
        nearer = distance;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::codec::encode::hevc::tests::{TOOLS, sps as ours};
    use crate::codec::encode::{ColourDescription, Profile};
    #[cfg(any(target_os = "linux", windows))]
    use crate::codec::encode::{InputFrame, Plane};
    use crate::codec::hevc::rps::ShortTermRps;

    /// What NVENC writes of a 3840x544 stream with a DPB of one picture (an RTX 4090 D, driver
    /// 615.78.08, through ffmpeg): its VPS, SPS and PPS, and the start of the slice of its IDR
    /// picture and of the P picture after it. Its SPS has the reference picture set that its P
    /// slices name, where our encoders' slices each have their own.
    const VPS: &str = "40010c01ffff01600000030090000003000003007bac09";
    const SPS: &str = "42010101600000030090000003000003007ba001e020088596b4a421192e30101000000300\
                       1000000303c6005de510003d0900003d0901";
    const PPS: &str = "4401c0f7c0cc90";
    const IDR: &str = "2601af13808d058078c387ffeea5280c51c39d6af1fe4b0d";
    const P: &str = "0201d00f24c038a29cb0002a5a8b630cffa4c832a3a102c7";

    fn hex(text: &str) -> Vec<u8> {
        let digits: Vec<u32> = text.chars().filter_map(|c| c.to_digit(16)).collect();
        (digits.as_chunks::<2>().0.iter())
            .map(|[high, low]| (high * 16 + low) as u8)
            .collect()
    }

    /// The `hvcC` record of the sets our encoder gives a driver for a 1920x1080 stream.
    pub(crate) fn record() -> Vec<u8> {
        let pps = encode::Pps {
            init_qp: 26,
            tools: TOOLS,
        };
        let [sps, pps] = [ours().sps_nal(), pps.to_nal()].map(|unit| unit.expect("a unit"));
        encode::hvcc(&ours().vps_nal(), &sps, &pps).expect("a record")
    }

    /// The slice our encoder gives a driver `order` pictures after its IDR picture, predicted
    /// from the picture before, with `data` after its header.
    pub(crate) fn slice(order: u32, data: &[u8]) -> Vec<u8> {
        slice_as(encode::SliceType::P, order, data)
    }

    /// [`slice`], of `predicted`'s type where it is no IDR picture's.
    fn slice_as(predicted: encode::SliceType, order: u32, data: &[u8]) -> Vec<u8> {
        let idr = order == 0;
        let header = encode::SliceHeader {
            nal_unit_type: if idr { 19 } else { 1 },
            slice_type: if idr { encode::SliceType::I } else { predicted },
            pic_order_cnt_lsb: order % 256,
            references: if idr { vec![] } else { vec![-1] },
            slice_qp_delta: 4,
            max_num_merge_cand: 5,
        };
        let bytes = header.to_bytes(&ours()).expect("a header");
        let mut unit = escape(&bytes[..2], &bytes[2..]);
        unit.extend_from_slice(data);
        unit
    }

    /// The stream's sets for the `record` of an encoder of `profile`.
    fn sets(record: &[u8], profile: Profile) -> Sets {
        let mut settings = EncoderSettings::new(profile, 3840, 540);
        settings.colour = Some(ColourDescription {
            primaries: 12,
            transfer: 13,
            matrix: 1,
        });
        Sets::new(record, &settings).expect("the encoder's sets")
    }

    fn nvencs_record() -> Vec<u8> {
        encode::hvcc(&hex(VPS), &hex(SPS), &hex(PPS)).expect("a record")
    }

    /// The header a decoder of the stream of `record` reads of `unit`.
    pub(crate) fn read(record: &[u8], unit: &[u8]) -> SliceHeader {
        let units = (DecoderConfiguration::parse(record).expect("a record")).nal_units;
        let sps = Arc::new(Sps::parse(units[1]).expect("an SPS"));
        let pps = Arc::new(Pps::parse(units[2]).expect("a PPS"));
        let nal = NalUnit::new(unit).expect("a unit");
        SliceHeader::parse(nal, |_| Some(pps.clone()), |_| Some(sps.clone()), None)
            .expect("a slice header")
    }

    /// Checks an arm's encoders and decoder: 24 pictures of a stream of `settings`, each at a QP of
    /// its own, coded in turn by three encoders and placed in one stream, each predicted from the
    /// one three before it, decode as each encoder's do in a stream of their own, byte for byte.
    /// `coded` is what one of the encoders makes of a frame at a QP, its sample's data and its
    /// record where that is new, and `decoded` the pictures of a record's samples.
    #[cfg(any(target_os = "linux", windows))]
    pub(crate) fn placed_pictures_decode_as_in_their_own(
        settings: &EncoderSettings,
        mut coded: impl FnMut(usize, &InputFrame<'_>, u8) -> (Vec<u8>, Option<Arc<[u8]>>),
        decoded: impl Fn(&[u8], &[Vec<u8>]) -> Vec<Vec<u8>>,
    ) {
        const ENCODERS: usize = 3;
        let format = settings.input_format();
        let (width, height) = (settings.width, settings.height);
        let rows = [
            (width, height),
            (format.chroma_samples(width), format.chroma_rows(height)),
        ]
        .map(|(samples, rows)| (samples as usize * format.bytes_per_sample(), rows));
        let mut own = [(); ENCODERS].map(|()| (Vec::new(), Vec::new()));
        let (mut placed, mut sets) = (Vec::new(), None);
        for order in 0..24usize {
            let turn = order % ENCODERS;
            let planes = [0, 1].map(|plane| -> Vec<u8> {
                let (row, rows) = rows[plane];
                let byte = |i: usize| (i % row + 2 * order) * (turn + plane + 1) + i / row * 3;
                let bytes = row * rows as usize;
                (0..bytes).map(|i| (byte(i) / 5) as u8).collect()
            });
            let frame = InputFrame {
                planes: [0, 1].map(|plane| Plane {
                    data: &planes[plane],
                    bytes_per_row: rows[plane].0,
                }),
                pts: 3000 * order as i64,
                duration: 3000,
                force_key_frame: false,
                id: order as u64,
            };
            let (data, record) = coded(turn, &frame, 20 + (order * 7 % 20) as u8);
            let (its_record, samples) = &mut own[turn];
            if let Some(record) = record {
                *its_record = record.to_vec();
            }
            let sets = sets.get_or_insert_with(|| {
                Sets::new(its_record, settings).expect("the first encoder's sets")
            });
            let place = Place {
                order: order as u32,
                kept: (1..=order.min(15) as u32).collect(),
                reference: (order >= ENCODERS).then_some(ENCODERS as u32),
            };
            placed.push(sets.place(&data, &place).expect("a placed picture"));
            samples.push(data);
        }
        let one = decoded(&sets.expect("pictures were placed").record, &placed);
        assert_eq!(one.len(), placed.len(), "pictures decoded");
        for (turn, (record, samples)) in own.iter().enumerate() {
            let own = decoded(record, samples);
            let same = own.iter().eq(one.iter().skip(turn).step_by(ENCODERS));
            assert!(same, "encoder {turn}'s pictures differ");
        }
    }

    /// The stream's SPS keeps all that the encoder's says of the slice data, and says a full DPB,
    /// the level that takes, no reference picture sets and the settings' colours.
    #[test]
    fn the_streams_sps_is_the_encoders_but_for_the_pictures_it_holds() {
        for (profile, record) in [
            (Profile::HevcMain10, record()),
            (Profile::HevcMain, nvencs_record()),
        ] {
            let sets = sets(&record, profile);
            let [own, units] = [&record[..], &sets.record].map(|record| {
                let record = DecoderConfiguration::parse(record).expect("a record");
                record.nal_units
            });
            assert_eq!(units[2], own[2], "the PPS");
            let mut sps = Sps::parse(units[1]).expect("an SPS");
            assert_eq!(sps.dpb_size(), 16);
            let vui = sps.vui.take().expect("a VUI");
            assert_eq!(vui.colour_description, Some((12, 13, 1)));
            assert_eq!(sps.short_term_ref_pic_sets, []);
            assert_eq!(sps.profile_tier_level.general_level_idc, 150);
            let its = &sets.sps;
            sps.vui.clone_from(&its.vui);
            (sps.short_term_ref_pic_sets).clone_from(&its.short_term_ref_pic_sets);
            sps.sub_layer_ordering.clone_from(&its.sub_layer_ordering);
            sps.profile_tier_level = its.profile_tier_level.clone();
            assert_eq!(sps, **its);
        }
    }

    /// Intra pictures and P pictures of an encoder's, each at another place than its own: the
    /// header says the place, and the slice data stays, a first byte of 1 included. A picture
    /// planned to predict that the encoder coded as intra says the same, and so does one that
    /// names its reference in both lists.
    #[test]
    fn a_picture_says_its_place_and_keeps_its_data() {
        let data = [1, 0, 0, 3, 1, 0xab, 0x80];
        let [intra, predicted] = [0, 7].map(|own| slice(own, &data));
        let from_both = slice_as(encode::SliceType::B, 7, &data);
        let [nvencs_intra, nvencs_predicted] = [IDR, P].map(hex);
        for (profile, record, intra, predicted) in [
            (Profile::HevcMain10, record(), intra.clone(), predicted),
            (Profile::HevcMain10, record(), intra, from_both),
            (
                Profile::HevcMain,
                nvencs_record(),
                nvencs_intra,
                nvencs_predicted,
            ),
        ] {
            let sets = sets(&record, profile);
            for (order, unit, reference) in [
                (0, &intra, None),
                (3, &intra, None),
                (300, &predicted, Some(4)),
                (300, &intra, Some(4)),
            ] {
                let kept = [1, 2, 3, 4, 13];
                let kept: Vec<u32> = kept.into_iter().filter(|&d| d <= order).collect();
                let place = Place {
                    order,
                    kept: kept.clone(),
                    reference,
                };
                let nal = NalUnit::new(unit).expect("a unit");
                let placed = sets.slice(nal, &place).expect("a placed slice");
                let own = read(&record, unit);
                let new = read(&sets.record, &placed);
                let after = |unit: &[u8], header: &SliceHeader| {
                    let bytes = header.header_bytes + header.emulation_prevention_bytes;
                    unit[bytes.to_usize()..].to_vec()
                };
                assert_eq!(after(&placed, &new), after(unit, &own), "the slice data");
                assert_eq!(new.nal_unit_type == nal_type::IDR_W_RADL, order == 0);
                assert_eq!(new.slice_pic_order_cnt_lsb, order % 256);
                assert_eq!(new.slice_type, own.slice_type);
                assert_eq!(new.slice_qp_delta, own.slice_qp_delta);
                let set: Vec<_> = (kept.iter())
                    .map(|&d| (-(d as i32), Some(d) == reference))
                    .collect();
                assert_eq!(new.short_term_rps.negative(), set);
            }
        }
    }

    /// A picture's later slice says where it starts, and a slice may name one of several sets of its
    /// SPS by its number, whose bits go with its order count: what follows them stays.
    #[test]
    fn a_later_slice_that_names_one_of_several_sets_says_its_place() {
        let mut sets = sets(&record(), Profile::HevcMain10);
        let set = |distance: i32| ShortTermRps {
            negative: vec![(-distance, true)],
            positive: Vec::new(),
        };
        Arc::make_mut(&mut sets.sps).short_term_ref_pic_sets = [2, 1, 3].map(set).to_vec();
        let mut header = BitWriter::new();
        header.flag(false); // first_slice_segment_in_pic_flag
        header.ue(0); // slice_pic_parameter_set_id
        header.u(9, 270); // slice_segment_address, of 510 CTBs
        header.ue(1); // slice_type: P
        header.u(8, 7); // slice_pic_order_cnt_lsb
        header.flag(true); // short_term_ref_pic_set_sps_flag
        header.u(2, 1); // short_term_ref_pic_set_idx
        header.u(3, 0b110); // the SAO flags, num_ref_idx_active_override_flag
        header.ue(2); // five_minus_max_num_merge_cand
        header.se(-9); // slice_qp_delta
        header.flag(true); // slice_loop_filter_across_slices_enabled_flag
        header.trailing_bits();
        let mut unit = escape(&[nal_type::TRAIL_R << 1, 1], &header.into_bytes());
        unit.push(0x80);
        let place = Place {
            order: 9,
            kept: vec![1, 4],
            reference: Some(4),
        };
        let placed = sets.slice(NalUnit::new(&unit).expect("a unit"), &place);
        let new = read(&sets.record, &placed.expect("a placed slice"));
        assert_eq!(new.slice_segment_address, 270);
        assert_eq!(new.short_term_rps.negative(), [(-1, false), (-4, true)]);
        assert_eq!(
            (new.five_minus_max_num_merge_cand, new.slice_qp_delta),
            (2, -9)
        );
    }

    #[test]
    fn a_picture_that_predicts_is_not_placed_as_one_that_does_not() {
        let place = Place {
            order: 5,
            kept: vec![1],
            reference: None,
        };
        let sets = sets(&record(), Profile::HevcMain10);
        let unit = slice(1, &[0xff]);
        assert!((sets.slice(NalUnit::new(&unit).expect("a unit"), &place)).is_err());
    }
}
