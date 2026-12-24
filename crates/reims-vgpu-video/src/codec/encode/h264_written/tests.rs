use super::super::h264::{self, SliceType as Coded};
use super::super::{ColourDescription, Entropy, FrameRate, Profile};
use super::*;

/// The encoder's SPS of a 1920x1080 stream, its VUI not ours.
fn sps(profile: Profile) -> h264::Sps {
    h264::Sps {
        profile,
        level_idc: 42,
        max_num_ref_frames: 3,
        width_in_mbs: 120,
        height_in_mbs: 68,
        crop_right: 0,
        crop_bottom: 8,
        vui: Vui {
            timing: Some((1, 50)),
            max_num_reorder_frames: 2,
            max_dec_frame_buffering: 4,
            ..Vui::default()
        },
    }
}

fn pps(profile: Profile, qp: u8) -> h264::Pps {
    h264::Pps {
        profile,
        entropy: Entropy::Cabac,
        pic_init_qp: qp,
        transform_8x8_mode_flag: profile == Profile::H264High,
    }
}

/// A slice of `slice_type` under `pps`, its QP `qp`, with some slice data after its header.
fn slice(slice_type: Coded, reference: bool, qp: i32, pps: &h264::Pps) -> Vec<u8> {
    let header = h264::SliceHeader {
        slice_type,
        idr: slice_type == Coded::I,
        nal_ref_idc: u8::from(reference),
        frame_num: 1,
        idr_pic_id: 0,
        pic_order_cnt_lsb: 2,
        slice_qp_delta: qp - i32::from(pps.pic_init_qp),
    };
    let (mut bytes, _) = header.to_bits(pps).unwrap();
    bytes.extend_from_slice(&[0xff, 0x12, 0x80]);
    escape(&bytes[..1], &bytes[1..])
}

/// `units` in Annex B with three-byte start codes, an access unit delimiter and an SEI before them.
fn written(units: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    for unit in [&[0x09, 0x10][..], &[0x06, 5, 1, 7, 0x80]]
        .iter()
        .chain(units)
    {
        out.extend_from_slice(&[0, 0, 1]);
        out.extend_from_slice(unit);
    }
    out
}

fn settings() -> EncoderSettings {
    let mut settings = EncoderSettings::new(Profile::H264High, 1920, 1080);
    settings.full_range = true;
    settings.colour = Some(ColourDescription {
        primaries: 12,
        transfer: 13,
        matrix: 6,
    });
    settings.frame_rate = FrameRate::new(60, 1);
    settings
}

fn units(out: &[u8]) -> Vec<Vec<u8>> {
    AnnexB::new(out).map(<[u8]>::to_vec).collect()
}

#[test]
fn an_idr_picture_goes_out_with_its_sets_and_our_vui_and_a_later_one_as_its_slices() {
    for profile in [
        Profile::H264ConstrainedBaseline,
        Profile::H264Main,
        Profile::H264High,
    ] {
        let theirs = sps(profile).to_nal().unwrap();
        let entropy = if profile == Profile::H264ConstrainedBaseline {
            Entropy::Cavlc
        } else {
            Entropy::Cabac
        };
        let set = h264::Pps {
            entropy,
            ..pps(profile, 26)
        };
        let pps = set.to_nal().unwrap();
        let mut stream = Stream::new(&settings());
        let mut out = Vec::new();

        let idr = slice(Coded::I, true, 20, &set);
        let said = stream.take(&written(&[&theirs, &pps, &idr]), 0, &mut out);
        let picture = |idr, reference, qp| Picture { idr, reference, qp };
        assert_eq!(said, Ok(picture(true, true, 20)));
        let sent = units(&out);
        // Each unit is one others need, whatever priority the encoder gave it.
        let mut sent_pps = pps.clone();
        sent_pps[0] = 0x28;
        assert_eq!(&sent[1..], [sent_pps.clone(), idr]);
        let ours = Sps::parse(&sent[0]).unwrap();
        let vui = ours.vui.clone().unwrap();
        assert!(vui.video_full_range_flag);
        assert_eq!(vui.colour_description, Some((12, 13, 6)));
        assert_eq!(vui.timing, Some((1, 120)));
        assert_eq!(vui.max_num_reorder_frames, Some(0));
        assert_eq!(vui.max_dec_frame_buffering, Some(3));
        let but_vui = |sps: Sps| Sps {
            vui: None,
            gaps_in_frame_num_value_allowed_flag: true,
            ..sps
        };
        assert_eq!(but_vui(ours), but_vui(Sps::parse(&theirs).unwrap()));

        // The encoder writes its sets with every picture: the guest has them already.
        out.clear();
        let p = slice(Coded::P, false, 44, &set);
        let second = slice(Coded::P, false, 44, &set);
        let said = stream.take(&written(&[&theirs, &pps, &p, &second]), 0, &mut out);
        assert_eq!(said, Ok(picture(false, false, 44)));
        assert_eq!(units(&out), [p, second]);

        // An IDR picture the encoder writes no sets with goes out with the last ones.
        out.clear();
        let idr = slice(Coded::I, true, 31, &set);
        let said = stream.take(&written(&[&idr]), 0, &mut out);
        assert_eq!(said, Ok(picture(true, true, 31)));
        assert_eq!(units(&out), [sent[0].clone(), sent_pps, idr]);
    }
}

/// The same picture of an encoder of one layer and of one of two, which say other references in
/// their SPS and other priorities, goes out as the same bytes. Its two reference frames make no
/// decoder hold a picture back: the VUI says that none waits for a later one.
#[test]
fn one_layer_and_two_begin_alike() {
    let set = pps(Profile::H264High, 26);
    let sent = [(1u8, 0x20u8), (2, 0x60)].map(|(references, priority)| {
        let theirs = h264::Sps {
            max_num_ref_frames: references,
            ..sps(Profile::H264High)
        };
        let idr = slice(Coded::I, true, 26, &set);
        let units = [theirs.to_nal().unwrap(), set.to_nal().unwrap(), idr].map(|mut unit| {
            unit[0] = (unit[0] & 0x1f) | priority;
            unit
        });
        let mut out = Vec::new();
        let picture = Stream::new(&settings())
            .take(&written(&[&units[0], &units[1], &units[2]]), 0, &mut out)
            .unwrap();
        assert!(picture.idr && picture.reference);
        out
    });
    assert_eq!(sent[0], sent[1]);
    let sps = Sps::parse(&units(&sent[0])[0]).unwrap();
    assert_eq!(sps.max_num_ref_frames, 2);
    assert!(sps.gaps_in_frame_num_value_allowed_flag);
    let vui = sps.vui.unwrap();
    assert_eq!(vui.max_num_reorder_frames, Some(0));
    assert_eq!(vui.max_dec_frame_buffering, Some(2));
}

#[test]
fn a_stream_the_guest_would_not_decode_is_refused_with_nothing_of_it_written() {
    let set = pps(Profile::H264High, 26);
    let (sps, first) = (
        sps(Profile::H264High).to_nal().unwrap(),
        set.to_nal().unwrap(),
    );
    let mut stream = Stream::new(&settings());
    let mut out = Vec::new();
    let idr = slice(Coded::I, true, 26, &set);
    let p = slice(Coded::P, true, 26, &set);
    assert_eq!(
        stream.take(&written(&[&idr]), 0, &mut out),
        Err(Refused::Unread(Error::MissingPps(0)))
    );
    stream
        .take(&written(&[&sps, &first, &idr]), 0, &mut out)
        .unwrap();
    out.clear();

    let other = pps(Profile::H264High, 30).to_nal().unwrap();
    assert_eq!(
        stream.take(&written(&[&other, &p]), 0, &mut out),
        Err(Refused::Changed("picture parameter set"))
    );
    let b = slice(Coded::B, false, 26, &set);
    assert_eq!(
        stream.take(&written(&[&b]), 0, &mut out),
        Err(Refused::Reordered)
    );
    assert_eq!(
        stream.take(&written(&[]), 0, &mut out),
        Err(Refused::NoSlice)
    );
    assert!(out.is_empty());
}

/// How an encoder counts its pictures' order, and how it codes its slices.
#[derive(Clone, Copy, Debug)]
struct Theirs {
    /// `pic_order_cnt_type`, and of type 0 the bits of a count.
    order: u32,
    lsb_bits: u32,
    /// `bottom_field_pic_order_in_frame_present_flag`.
    bottom: bool,
    cabac: bool,
}

impl Theirs {
    fn unit(header: u8, write: impl FnOnce(&mut BitWriter)) -> Vec<u8> {
        let mut w = BitWriter::new();
        write(&mut w);
        w.trailing_bits();
        escape(&[header], &w.into_bytes())
    }

    fn sps(self) -> Vec<u8> {
        Self::unit(0x67, |w| {
            w.u(8, 77);
            w.u(8, 0);
            w.u(8, 40);
            w.ue(0); // seq_parameter_set_id
            w.ue(0); // log2_max_frame_num_minus4
            w.ue(self.order);
            match self.order {
                0 => w.ue(self.lsb_bits - 4),
                1 => {
                    w.flag(false); // delta_pic_order_always_zero_flag
                    w.se(0);
                    w.se(0);
                    w.ue(1);
                    w.se(2);
                }
                _ => {}
            }
            w.ue(1); // max_num_ref_frames
            w.flag(false);
            w.ue(119);
            w.ue(66);
            w.flag(true); // frame_mbs_only_flag
            w.flag(true); // direct_8x8_inference_flag
            w.flag(false); // frame_cropping_flag
            w.flag(false); // vui_parameters_present_flag
        })
    }

    fn pps(self) -> Vec<u8> {
        Self::unit(0x68, |w| {
            w.ue(0);
            w.ue(0);
            w.flag(self.cabac);
            w.flag(self.bottom);
            w.ue(0); // num_slice_groups_minus1
            w.ue(0);
            w.ue(0);
            w.flag(false);
            w.u(2, 0);
            w.se(0); // pic_init_qp_minus26
            w.se(0);
            w.se(0);
            w.flag(true); // deblocking_filter_control_present_flag
            w.flag(false);
            w.flag(false);
        })
    }

    /// The slice from `first_mb` of the `n`th picture, `n` 0 an IDR picture, its data bytes that
    /// need escapes, whatever they are shifted by, and `delta` its field's order count.
    fn slice(self, first_mb: u32, n: u32, delta: i32) -> Vec<u8> {
        let idr = n == 0;
        Self::unit(if idr { 0x65 } else { 0x61 }, |w| {
            w.ue(first_mb);
            w.ue(if idr { 7 } else { 5 });
            w.ue(0);
            w.u(4, n);
            if idr {
                w.ue(0);
            }
            match self.order {
                0 => w.u(self.lsb_bits, 2 * n),
                1 => w.se(delta),
                _ => {}
            }
            if self.bottom && self.order < 2 {
                w.se(delta);
            }
            if idr {
                w.u(2, 0);
            } else {
                w.u(3, 0);
                if self.cabac {
                    w.ue(0);
                }
            }
            w.se(4); // slice_qp_delta
            w.ue(0);
            w.se(0);
            w.se(0);
            if self.cabac {
                while !w.byte_aligned() {
                    w.flag(true);
                }
            } else {
                w.u(3, 0b101);
            }
            for byte in [0x5a, 0, 0, 0, 1, 0, 0, 3, 0, 0, 0, 0, 0x81, 0xff, 0, 0, 2] {
                w.u(8, byte);
            }
        })
    }
}

/// In coding order each picture goes out at its place, whichever way the encoder counts order and
/// whatever its slices' entropy coder: the headers say the place and else what they said, the slice
/// data is the encoder's, and the SPS says one frame may wait.
#[test]
fn frames_in_coding_order_go_out_at_their_places() {
    let mut settings = settings();
    settings.coding_order = true;
    let mut tried = 0;
    for (order, lsb_bits) in (4..=16).map(|bits| (0, bits)).chain([(1, 0), (2, 0)]) {
        for (bottom, cabac) in [(false, false), (true, false), (false, true), (true, true)] {
            let theirs = Theirs {
                order,
                lsb_bits,
                bottom,
                cabac,
            };
            let (sps, pps) = (theirs.sps(), theirs.pps());
            let mut stream = Stream::new(&settings);
            // The second sequence starts at place 7, past which a frame comes before its IDR
            // picture's place.
            for (first, places) in [(0, [0, 2, 1, 4]), (7, [7, 9, 8, 6])] {
                let mut sets = None;
                for (n, place) in places.into_iter().enumerate() {
                    let n = u32::try_from(n).unwrap();
                    let slices = [theirs.slice(0, n, 0), theirs.slice(300, n, 0)];
                    let mut unit = vec![&slices[0][..], &slices[1]];
                    if n == 0 {
                        unit.splice(0..0, [&sps[..], &pps]);
                    }
                    let mut out = Vec::new();
                    let said = stream.take(&written(&unit), place, &mut out).unwrap();
                    assert_eq!((said.idr, said.qp), (n == 0, 30), "{theirs:?}");
                    let mut sent = units(&out);
                    if n == 0 {
                        let sps = Sps::parse(&sent.remove(0)).unwrap();
                        assert_eq!(sps.pic_order_cnt_type, 0, "{theirs:?}");
                        assert_eq!(sps.max_num_ref_frames, 2);
                        let vui = sps.vui.as_ref().unwrap();
                        assert_eq!(vui.max_num_reorder_frames, Some(1));
                        assert_eq!(vui.max_dec_frame_buffering, Some(2));
                        let sps = Arc::new(sps);
                        let pps = Pps::parse(&sent.remove(0), |_| Some(Arc::clone(&sps))).unwrap();
                        sets = Some((sps, Arc::new(pps)));
                    }
                    let (sps, pps) = sets.clone().unwrap();
                    assert_eq!(sent.len(), 2);
                    for (ours, theirs_unit) in sent.iter().zip(&slices) {
                        let parse = |unit: &[u8], sps: &Arc<Sps>, pps: &Arc<Pps>| {
                            let nal = NalUnit::new(unit).unwrap();
                            let pps_of = |_| Some(Arc::clone(pps));
                            SliceHeader::parse(nal, pps_of, |_| Some(Arc::clone(sps))).unwrap()
                        };
                        let was = Arc::new(Sps::parse(&theirs.sps()).unwrap());
                        let of = |_| Some(Arc::clone(&was));
                        let was_pps = Arc::new(Pps::parse(&theirs.pps(), of).unwrap());
                        let was = parse(theirs_unit, &was, &was_pps);
                        let now = parse(ours, &sps, &pps);
                        let count = u32::try_from(2 * place.saturating_sub(first)).unwrap();
                        assert_eq!(now.pic_order_cnt_lsb, count, "{theirs:?}");
                        assert_eq!(now.delta_pic_order_cnt_bottom, 0);
                        assert_eq!(
                            (now.first_mb_in_slice, now.frame_num, now.slice_qp_delta),
                            (was.first_mb_in_slice, was.frame_num, was.slice_qp_delta)
                        );
                        let data = |unit: &[u8], from: usize| {
                            let rbsp: Vec<u8> = Unescape::new(unit).collect();
                            (from..rbsp.len() * 8)
                                .map(|at| rbsp[at / 8] & (0x80 >> (at % 8)) != 0)
                                .collect::<Vec<_>>()
                        };
                        assert_eq!(
                            data(ours, now.header_bits),
                            data(theirs_unit, was.header_bits),
                            "{theirs:?}"
                        );
                    }
                    tried += 1;
                }
            }
            // A slice whose own delta is not a bit wide does not take a count in whole bytes.
            if order == 1 || (order == 0 && bottom) {
                let mut out = Vec::new();
                let odd = theirs.slice(0, 3, 1);
                let said = stream.take(&written(&[&odd]), 10, &mut out);
                assert!(
                    matches!(said, Err(Refused::Unread(_))),
                    "{theirs:?} {said:?}"
                );
                assert!(out.is_empty());
            }
        }
    }
    assert_eq!(tried, 15 * 4 * 8);
}

/// The counts are at least nine bits, which a frame one place out of order needs few of, and leave
/// the slice data at the bit it was at.
#[test]
fn a_count_takes_whole_bytes_more() {
    for (order, lsb_bits) in (4..=16).map(|bits| (0, bits)).chain([(1, 0), (2, 0)]) {
        for bottom in [false, true] {
            let theirs = Theirs {
                order,
                lsb_bits,
                bottom,
                cabac: true,
            };
            let sps = Arc::new(Sps::parse(&theirs.sps()).unwrap());
            let pps = Pps::parse(&theirs.pps(), |_| Some(Arc::clone(&sps))).unwrap();
            let counts = Counts::of(&sps, &pps);
            assert!((9..=16).contains(&counts.width), "{theirs:?} {counts:?}");
            let delta = u32::from(bottom);
            let was = match order {
                0 => lsb_bits + delta,
                1 => 1 + delta,
                _ => 0,
            };
            let now = u32::from(counts.width) + delta;
            assert_eq!(now % 8, was % 8, "{theirs:?} {counts:?}");
        }
    }
}
