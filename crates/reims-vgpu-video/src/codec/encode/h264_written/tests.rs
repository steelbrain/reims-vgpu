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
        let said = stream.take(&written(&[&theirs, &pps, &idr]), &mut out);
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
        let said = stream.take(&written(&[&theirs, &pps, &p, &second]), &mut out);
        assert_eq!(said, Ok(picture(false, false, 44)));
        assert_eq!(units(&out), [p, second]);

        // An IDR picture the encoder writes no sets with goes out with the last ones.
        out.clear();
        let idr = slice(Coded::I, true, 31, &set);
        let said = stream.take(&written(&[&idr]), &mut out);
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
            .take(&written(&[&units[0], &units[1], &units[2]]), &mut out)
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
        stream.take(&written(&[&idr]), &mut out),
        Err(Refused::Unread(Error::MissingPps(0)))
    );
    stream
        .take(&written(&[&sps, &first, &idr]), &mut out)
        .unwrap();
    out.clear();

    let other = pps(Profile::H264High, 30).to_nal().unwrap();
    assert_eq!(
        stream.take(&written(&[&other, &p]), &mut out),
        Err(Refused::Changed("picture parameter set"))
    );
    let b = slice(Coded::B, false, 26, &set);
    assert_eq!(
        stream.take(&written(&[&b]), &mut out),
        Err(Refused::Reordered)
    );
    assert_eq!(stream.take(&written(&[]), &mut out), Err(Refused::NoSlice));
    assert!(out.is_empty());
}
