use reims_vgpu_graphics::ops::video::RGFX_VIDEO_ENCODE_INTERACTIVE;
use reims_vgpu_graphics::wire::{
    RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_DECODE, RGFX_VIDEO_FORMAT_NV12, RGFX_VIDEO_FORMAT_P010,
    RGFX_VIDEO_H264_HIGH, RGFX_VIDEO_H264_MAIN, RGFX_VIDEO_HEVC_MAIN_10,
};

use reims_vgpu_video::codec::encode::{FrameRate, InputFormat};
use reims_vgpu_video::core::device_memory::MemoryLife;
use reims_vgpu_video::core::runtime::StdRuntime;
use reims_vgpu_video::core::surfaces::SurfaceLayout;
use reims_vgpu_video::core::test_memory::HostSurface;
use reims_vgpu_video::paravirt::Codec;
use reims_vgpu_video::vaapi::{H264Decoder, HevcDecoder, encoder_support};

use reims_vgpu_vulkan::RtPlatform;

use super::*;
use crate::graphics::video_choice::tested_gpu::Arm;

/// Settings of a 320x192 stream of `profile` of `codec` at a constant QP.
fn settings(codec: u32, profile: u32) -> RgfxVideoEncodeSettings {
    RgfxVideoEncodeSettings {
        width: 320,
        height: 192,
        format: if profile == RGFX_VIDEO_HEVC_MAIN_10 && codec == RGFX_VIDEO_CODEC_HEVC {
            RGFX_VIDEO_FORMAT_P010
        } else {
            RGFX_VIDEO_FORMAT_NV12
        },
        profile,
        rate_control: RGFX_VIDEO_RATE_CQP,
        qp_i: 26,
        qp_p: 28,
        qp_b: 30,
        frame_rate_num: 30,
        frame_rate_den: 1,
        ..RgfxVideoEncodeSettings::default()
    }
}

/// A sample of NAL units `units`, each behind its four-byte length.
fn sample(units: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    for unit in units {
        out.extend_from_slice(&(unit.len() as u32).to_be_bytes());
        out.extend_from_slice(unit);
    }
    out
}

/// An `hvcC` record of `units`, an array each, its fixed part zero but its version and its
/// four-byte lengths.
fn hvcc(units: &[(u8, &[u8])]) -> Vec<u8> {
    let mut record = vec![0u8; 22];
    record[0] = 1;
    record[21] = 3;
    record.push(units.len() as u8);
    for (kind, unit) in units {
        record.push(*kind);
        record.extend_from_slice(&1u16.to_be_bytes());
        record.extend_from_slice(&(unit.len() as u16).to_be_bytes());
        record.extend_from_slice(unit);
    }
    record
}

/// An H.264 sample becomes Annex B: each NAL unit after a start code, its parameter sets first
/// from the `avcC` where it is a keyframe's; an HEVC one takes its VPS, SPS and PPS from the
/// `hvcC`; a length past the sample's end is refused.
#[test]
fn a_sample_becomes_annex_b_its_keyframe_s_parameter_sets_first() {
    let (sps, pps) = ([0x67, 0x64, 0x00, 0x1f], [0x68, 0xee, 0x3c]);
    let record = reims_vgpu_video::codec::encode::h264::avcc(&sps, &pps);
    let slices = sample(&[&[0x65, 0x88, 0x84], &[0x06, 0x05]]);
    let au = annex_b(RGFX_VIDEO_CODEC_H264, Some(&record), &slices).unwrap();
    let want: Vec<u8> = [
        &START_CODE[..],
        &sps,
        &START_CODE,
        &pps,
        &START_CODE,
        &[0x65, 0x88, 0x84],
        &START_CODE,
        &[0x06, 0x05],
    ]
    .concat();
    assert_eq!(au, want);
    let au = annex_b(RGFX_VIDEO_CODEC_H264, None, &slices).unwrap();
    assert_eq!(au, want[4 + 4 + 4 + 3..]);

    let (vps, sps, pps) = ([0x40, 0x01, 0x0c], [0x42, 0x01, 0x01], [0x44, 0x01]);
    let record = hvcc(&[(0x20, &vps), (0x21, &sps), (0x22, &pps)]);
    let slice = sample(&[&[0x26, 0x01, 0xaf]]);
    let au = annex_b(RGFX_VIDEO_CODEC_HEVC, Some(&record), &slice).unwrap();
    let want: Vec<u8> = [
        &START_CODE[..],
        &vps,
        &START_CODE,
        &sps,
        &START_CODE,
        &pps,
        &START_CODE,
        &[0x26, 0x01, 0xaf],
    ]
    .concat();
    assert_eq!(au, want);

    let mut cut = sample(&[&[0x65, 0x88, 0x84]]);
    cut.pop();
    assert!(annex_b(RGFX_VIDEO_CODEC_H264, None, &cut).is_err());
    assert!(annex_b(RGFX_VIDEO_CODEC_H264, None, &[0, 0, 1]).is_err());
}

/// `quality` 0 is the driver's fastest level, its range's last, and 100 its best, 1, linearly
/// between; no range, no level. A range wider than VA's scale is none, and `quality` picks one of
/// three of its levels: the last, 2 from the middle, which an x86-64 guest asks, and 4 near the
/// best.
#[test]
fn quality_maps_onto_the_driver_s_levels() {
    assert_eq!(quality_level(0, Some(7)), Some(7));
    assert_eq!(quality_level(100, Some(7)), Some(1));
    assert_eq!(quality_level(50, Some(7)), Some(4));
    assert_eq!(quality_level(200, Some(7)), Some(1));
    assert_eq!(quality_level(30, Some(1)), Some(1));
    assert_eq!(quality_level(30, None), None);
    assert_eq!(quality_level(30, Some(0)), None);
    for (quality, level) in [(0, 32), (49, 32), (50, 2), (74, 2), (75, 4), (100, 4)] {
        assert_eq!(quality_level(quality, Some(32)), Some(level), "{quality}");
    }
}

/// The VA crate's settings of the wire's: the profile of each bit, the frame rate's numerator
/// the clock (30 a second where it says none), the level, entropy, keyframe interval, colour
/// and hard limit as given, and no B-frames of its own: frames in display order, or in the
/// guest's coding order where the settings say so.
#[test]
fn the_va_settings_of_the_wire_s() {
    let made = settings_of(
        RGFX_VIDEO_CODEC_H264,
        &RgfxVideoEncodeSettings {
            level: 41,
            entropy: RGFX_VIDEO_ENTROPY_CAVLC,
            key_frame_interval: 120,
            color_primaries: 1,
            transfer: 1,
            matrix: 1,
            full_range: 1,
            frame_rate_num: 30000,
            frame_rate_den: 1001,
            flags: RGFX_VIDEO_ENCODE_HARD_LIMIT,
            quality: 100,
            ..settings(RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_MAIN)
        },
        Some(4),
    )
    .unwrap();
    assert_eq!(made.profile, Profile::H264Main);
    assert_eq!((made.width, made.height), (320, 192));
    assert_eq!(made.level, Some(41));
    assert_eq!(made.entropy, Some(Entropy::Cavlc));
    assert_eq!(made.key_frame_interval, Some(120));
    assert_eq!(
        made.colour,
        Some(ColourDescription {
            primaries: 1,
            transfer: 1,
            matrix: 1
        })
    );
    assert!(made.full_range);
    assert_eq!(made.frame_rate, FrameRate::new(30000, 1001));
    assert_eq!(made.timescale, 30000);
    assert_eq!(made.quality_level, Some(1));
    assert!(!made.allow_frame_reordering);
    assert_eq!(made.max_frame_delay, Some(0));
    assert!(!made.coding_order);
    let reordered = settings_of(
        RGFX_VIDEO_CODEC_H264,
        &RgfxVideoEncodeSettings {
            flags: RGFX_VIDEO_ENCODE_REORDERED | RGFX_VIDEO_ENCODE_HARD_LIMIT,
            ..settings(RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_MAIN)
        },
        None,
    )
    .unwrap();
    assert!(reordered.coding_order && !reordered.allow_frame_reordering);

    let plain = settings_of(
        RGFX_VIDEO_CODEC_HEVC,
        &RgfxVideoEncodeSettings {
            frame_rate_num: 0,
            ..settings(RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_HEVC_MAIN_10)
        },
        None,
    )
    .unwrap();
    assert_eq!(plain.profile, Profile::HevcMain10);
    assert_eq!(
        (plain.frame_rate, plain.timescale),
        (FrameRate::new(30, 1), 30)
    );
    assert_eq!(
        (plain.level, plain.colour, plain.quality_level),
        (None, None, None)
    );
    assert!(
        settings_of(
            RGFX_VIDEO_CODEC_HEVC,
            &settings(0, RGFX_VIDEO_H264_HIGH),
            None
        )
        .is_err()
    );
}

/// The rate controls an encode entry lists: the wire's bit of each `VA_RC_*` its profiles'
/// configs list; and it codes frames in place and takes them in the guest's coding order,
/// H.264's and HEVC's alike. Where a config of H.264's lists a constant QP, the guest may choose
/// which of its pictures are references. A decode entry lists none of it.
#[test]
fn an_encode_entry_lists_its_configs_rate_controls() {
    let entry = RgfxVideoCodecCaps {
        codec: RGFX_VIDEO_CODEC_H264,
        direction: RGFX_VIDEO_ENCODE,
        ..RgfxVideoCodecCaps::default()
    };
    let in_place = RgfxVideoEncodeCaps {
        flags: RGFX_VIDEO_ENCODE_CAP_IN_PLACE | RGFX_VIDEO_ENCODE_CAP_REORDERED,
        ..RgfxVideoEncodeCaps::default()
    };
    assert_eq!(encode_caps(&entry, &[]), in_place);
    let hevc = RgfxVideoCodecCaps {
        codec: RGFX_VIDEO_CODEC_HEVC,
        ..entry
    };
    assert_eq!(encode_caps(&hevc, &[]), in_place);
    let supports = |rate_control| {
        [Profile::H264Main, Profile::HevcMain].map(|profile| {
            let mut listed = support(profile, 4096, 4096);
            listed.capabilities.rate_control = Some(rate_control);
            listed
        })
    };
    let flags = |entry, rates| encode_caps(entry, &supports(rates)).flags;
    let chosen = in_place.flags | RGFX_VIDEO_ENCODE_CAP_INTERACTIVE;
    assert_eq!(flags(&entry, VA_RC_CQP | VA_RC_CBR), chosen);
    assert_eq!(flags(&entry, VA_RC_CBR), in_place.flags);
    assert_eq!(flags(&hevc, VA_RC_CQP), in_place.flags);
    let decode = RgfxVideoCodecCaps {
        direction: RGFX_VIDEO_DECODE,
        ..entry
    };
    assert_eq!(encode_caps(&decode, &[]), RgfxVideoEncodeCaps::default());
}

/// The render node under test, which `RVG_VAAPI_NODE` names.
fn node() -> String {
    reims_vgpu_video::vaapi::tested_node::render_node()
}

/// The VA display on [`node`].
fn display() -> Display {
    Display::open(node(), Arc::new(StdRuntime)).expect("a VA display")
}

/// The encoders the driver of `display`, on `node`, lists (`encoder_support`, from
/// `vaQueryConfigEntrypoints`), or `None` where it lists no encode entrypoint for H.264 or HEVC,
/// said on stderr: a test of the driver's encoders passes with that note there, as on a driver
/// that only decodes.
fn listed_encoders(display: &Display, node: &str) -> Option<Arc<[EncoderSupport]>> {
    let supports = encoder_support(display);
    if supports.is_empty() {
        eprintln!("{node}: not run: the driver lists no encode entrypoint for H.264 or HEVC");
        return None;
    }
    Some(supports.into())
}

/// Frame `index` of a moving 4:2:0 picture of `settings`' size and format, its luma and chroma
/// planes at their rows' own width.
fn picture(settings: &RgfxVideoEncodeSettings, index: u64) -> (Vec<u8>, Vec<u8>) {
    let (w, h) = (settings.width as usize, settings.height as usize);
    let sample = if settings.format == RGFX_VIDEO_FORMAT_P010 {
        2
    } else {
        1
    };
    let value = |x: usize, y: usize, shift: usize| ((x + y + shift) % 220 + 16) as u16;
    let mut luma = Vec::with_capacity(w * h * sample);
    for y in 0..h {
        for x in 0..w {
            let v = value(x, y, index as usize * 4);
            if sample == 2 {
                luma.extend_from_slice(&(v << 8).to_le_bytes());
            } else {
                luma.push(v as u8);
            }
        }
    }
    let mut chroma = Vec::with_capacity(w * h / 2 * sample);
    for y in 0..h / 2 {
        for x in 0..w {
            let v = 128 + (value(x, y, 0) % 32);
            if sample == 2 {
                chroma.extend_from_slice(&(v << 8).to_le_bytes());
            } else {
                chroma.push(v as u8);
            }
        }
    }
    (luma, chroma)
}

/// The first byte of each NAL unit of an Annex-B access unit, in order.
fn nal_headers(au: &[u8]) -> Vec<u8> {
    let mut headers = Vec::new();
    let mut i = 0;
    while i + 4 < au.len() {
        if au[i..i + 4] == START_CODE {
            headers.push(au[i + 4]);
            i += 4;
        } else {
            i += 1;
        }
    }
    headers
}

/// The NAL unit types of an Annex-B access unit of `codec`, in order.
fn nal_types(codec: u32, au: &[u8]) -> Vec<u8> {
    let type_of = |header: u8| {
        if codec == RGFX_VIDEO_CODEC_H264 {
            header & 0x1f
        } else {
            (header >> 1) & 0x3f
        }
    };
    nal_headers(au).into_iter().map(type_of).collect()
}

/// On the driver, each codec and profile it encodes (8 frames of a moving picture, at a
/// constant QP): the first access unit is a keyframe with its parameter sets, Annex B, the rest
/// P pictures with none; an access unit past a capacity of 16 bytes is not written, and the
/// next one is a keyframe again; and the driver's own decoder decodes every access unit, each
/// to a picture of the size encoded.
/// Passes with a note where the driver lists no encoder (`listed_encoders`).
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn each_profile_encodes_on_the_driver_and_decodes_back() {
    let display = display();
    let Some(supports) = listed_encoders(&display, &node()) else {
        return;
    };
    let caps = display.capabilities().unwrap();
    let entries = encode_caps_of(&supports, &caps);
    assert!(
        !entries.is_empty(),
        "the driver encodes neither H.264 nor HEVC"
    );
    for entry in &entries {
        let rates = encode_caps(entry, &supports);
        assert_ne!(rates.rate_controls & (1 << RGFX_VIDEO_RATE_CQP), 0);
        for bit in (0..32)
            .map(|b| 1u32 << b)
            .filter(|b| entry.profiles & b != 0)
        {
            let s = settings(entry.codec, bit);
            let mut encoder = VaEncoder::<RtPlatform>::new(
                &display,
                entry.codec,
                Arc::clone(&supports),
                entry,
                &rates,
                Err("the test copies none by the GPU".to_owned()),
            );
            encoder.checks.check(&s).unwrap();
            let sets: &[u8] = if entry.codec == RGFX_VIDEO_CODEC_H264 {
                &[7, 8]
            } else {
                &[32, 33, 34]
            };
            let mut units = Vec::new();
            let capacity = |index: u64| if index == 4 { 16 } else { 1 << 20 };
            for index in 0..8u64 {
                let frame = EncodeFrame {
                    settings: (index == 0).then_some(s),
                    frame_index: index,
                    force_keyframe: false,
                    in_place: false,
                };
                let (luma, chroma) = picture(&s, index);
                let row = luma.len() / s.height as usize;
                let source = EncodeSource {
                    luma: SourcePlane {
                        at: luma.as_ptr(),
                        bytes_per_row: row,
                        row_bytes: row,
                        rows: s.height as usize,
                    },
                    chroma: SourcePlane {
                        at: chroma.as_ptr(),
                        bytes_per_row: row,
                        row_bytes: row,
                        rows: s.height as usize / 2,
                    },
                    width: s.width,
                    height: s.height,
                };
                let mut out = vec![0u8; capacity(index)];
                let encoded = encoder.encode_from_host(&frame, &source, &mut out).unwrap();
                assert_eq!(encoded.frame_index, index);
                let au = out[..encoded.size.min(out.len() as u64) as usize].to_vec();
                let types = nal_types(entry.codec, &au);
                let what = format!(
                    "codec {} profile {bit:#x} frame {index}: {types:?}",
                    entry.codec
                );
                match index {
                    4 => assert!(encoded.overflow, "{what}"),
                    0 | 5 => {
                        assert!(encoded.keyframe && encoded.parameter_sets, "{what}");
                        assert_eq!(encoded.picture_type, RGFX_VIDEO_PICTURE_I, "{what}");
                        assert_eq!(types.get(..sets.len()), Some(sets), "{what}");
                        units.push(au);
                    }
                    _ => {
                        assert!(!encoded.overflow && !encoded.keyframe, "{what}");
                        assert_eq!(encoded.picture_type, RGFX_VIDEO_PICTURE_P, "{what}");
                        assert!(!types.iter().any(|t| sets.contains(t)), "{what}");
                        units.push(au);
                    }
                }
            }
            // Frame 4 was not written: the decoder gets the rest, which restart at frame 5's
            // keyframe.
            let mut decoded = 0;
            if entry.codec == RGFX_VIDEO_CODEC_H264 {
                let mut decoder = H264Decoder::new_annex_b(&display);
                for (id, au) in units.iter().enumerate() {
                    for frame in decoder.decode(au, id as u64).unwrap() {
                        assert_eq!((frame.width(), frame.height()), (s.width, s.height));
                        decoded += 1;
                    }
                }
                decoded += decoder.flush().unwrap().len();
            } else {
                let mut decoder = HevcDecoder::new_annex_b(&display);
                for (id, au) in units.iter().enumerate() {
                    for frame in decoder.decode(au, id as u64).unwrap() {
                        assert_eq!((frame.width(), frame.height()), (s.width, s.height));
                        decoded += 1;
                    }
                }
                decoded += decoder.flush().unwrap().len();
            }
            assert_eq!(
                decoded,
                units.len(),
                "codec {} profile {bit:#x}",
                entry.codec
            );
        }
    }
}

/// Each frame of `frames`, `(index, in_place, qp)`, through an encoder of `codec`'s `entry`
/// on the driver, from the host bytes of [`picture`] `index`, at constant QP `qp` (settings
/// sent where it changes): each one's [`Encoded`], and its access unit where it was written.
fn encode_frames(
    display: &Display,
    supports: &Arc<[EncoderSupport]>,
    entry: &RgfxVideoCodecCaps,
    s: &RgfxVideoEncodeSettings,
    frames: &[(u64, bool, u32)],
) -> Vec<Result<(Encoded, Vec<u8>), BackendError>> {
    let frames: Vec<_> = (frames.iter())
        .map(|&(index, in_place, qp)| {
            let settings = RgfxVideoEncodeSettings {
                qp_i: qp,
                qp_p: qp,
                qp_b: qp,
                ..*s
            };
            (index, in_place, settings)
        })
        .collect();
    encode_settled(display, supports, entry, &frames)
}

/// [`encode_frames`] of frames each with its own settings, `(index, in_place, settings)`.
fn encode_settled(
    display: &Display,
    supports: &Arc<[EncoderSupport]>,
    entry: &RgfxVideoCodecCaps,
    frames: &[(u64, bool, RgfxVideoEncodeSettings)],
) -> Vec<Result<(Encoded, Vec<u8>), BackendError>> {
    let rates = encode_caps(entry, supports);
    let mut encoder = VaEncoder::<RtPlatform>::new(
        display,
        entry.codec,
        Arc::clone(supports),
        entry,
        &rates,
        Err("the test copies none by the GPU".to_owned()),
    );
    let mut last = None;
    let mut out = Vec::new();
    for (index, in_place, s) in frames {
        let (index, in_place, settings) = (*index, *in_place, *s);
        let changed = last != Some(settings);
        last = Some(settings);
        let frame = EncodeFrame {
            settings: changed.then_some(settings),
            frame_index: index,
            force_keyframe: false,
            in_place,
        };
        let (luma, chroma) = picture(s, index);
        let row = luma.len() / s.height as usize;
        let source = EncodeSource {
            luma: SourcePlane {
                at: luma.as_ptr(),
                bytes_per_row: row,
                row_bytes: row,
                rows: s.height as usize,
            },
            chroma: SourcePlane {
                at: chroma.as_ptr(),
                bytes_per_row: row,
                row_bytes: row,
                rows: s.height as usize / 2,
            },
            width: s.width,
            height: s.height,
        };
        let mut bytes = vec![0u8; 1 << 20];
        let encoded = encoder.encode_from_host(&frame, &source, &mut bytes);
        out.push(encoded.map(|e| {
            bytes.truncate(e.size as usize);
            (e, bytes)
        }));
    }
    out
}

/// On the driver, each codec and profile it encodes, frames coded again in place of the last
/// (as AppleGVA's limiter codes a frame again at a higher QP): the key frame twice, frame 2
/// three times and frame 4 once more, then frames to 7. Each try is its frame's, of its picture
/// type; the last try of each frame makes the stream, which the driver's own decoder decodes
/// whole, every frame of it. A frame coded in place with none held is refused, and the frame
/// after it is a keyframe.
/// Passes with a note where the driver lists no encoder (`listed_encoders`).
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn frames_coded_in_place_decode_back_in_their_places() {
    let display = display();
    let Some(supports) = listed_encoders(&display, &node()) else {
        return;
    };
    let caps = display.capabilities().unwrap();
    let entries = encode_caps_of(&supports, &caps);
    assert!(
        !entries.is_empty(),
        "the driver encodes neither H.264 nor HEVC"
    );
    let frames = [
        (0, false, 26),
        (0, true, 29),
        (1, false, 26),
        (2, false, 26),
        (2, true, 29),
        (2, true, 32),
        (3, false, 26),
        (4, false, 26),
        (4, true, 29),
        (5, false, 26),
        (6, false, 26),
        (7, false, 26),
    ];
    for entry in &entries {
        assert_ne!(
            encode_caps(entry, &supports).flags & RGFX_VIDEO_ENCODE_CAP_IN_PLACE,
            0
        );
        for bit in (0..32)
            .map(|b| 1u32 << b)
            .filter(|b| entry.profiles & b != 0)
        {
            let s = settings(entry.codec, bit);
            let what = format!("codec {} profile {bit:#x}", entry.codec);
            let coded = encode_frames(&display, &supports, entry, &s, &frames);
            let mut units: Vec<Vec<u8>> = Vec::new();
            let mut last = None;
            for (n, (try_, &(index, in_place, _))) in coded.iter().zip(&frames).enumerate() {
                let (encoded, au) = try_
                    .as_ref()
                    .unwrap_or_else(|e| panic!("{what} try {n}: {e}"));
                assert_eq!(encoded.frame_index, index, "{what} try {n}");
                assert!(!encoded.overflow, "{what} try {n}");
                let key = index == 0;
                assert_eq!(encoded.keyframe, key, "{what} try {n}");
                assert_eq!(
                    encoded.picture_type,
                    if key {
                        RGFX_VIDEO_PICTURE_I
                    } else {
                        RGFX_VIDEO_PICTURE_P
                    },
                    "{what} try {n}"
                );
                if in_place {
                    assert_eq!(last, Some(index), "{what} try {n}");
                    *units.last_mut().unwrap() = au.clone();
                } else {
                    units.push(au.clone());
                }
                last = Some(index);
            }
            assert_eq!(units.len(), 8, "{what}");
            let mut decoded = 0;
            if entry.codec == RGFX_VIDEO_CODEC_H264 {
                let mut decoder = H264Decoder::new_annex_b(&display);
                for (id, au) in units.iter().enumerate() {
                    decoded += decoder.decode(au, id as u64).unwrap().len();
                }
                decoded += decoder.flush().unwrap().len();
            } else {
                let mut decoder = HevcDecoder::new_annex_b(&display);
                for (id, au) in units.iter().enumerate() {
                    decoded += decoder.decode(au, id as u64).unwrap().len();
                }
                decoded += decoder.flush().unwrap().len();
            }
            assert_eq!(decoded, 8, "{what}");
            // Refused: in place of none, then a new frame is a keyframe.
            let refused = encode_frames(
                &display,
                &supports,
                entry,
                &s,
                &[
                    (0, false, 26),
                    (1, false, 26),
                    (5, true, 26),
                    (2, false, 26),
                ],
            );
            assert!(refused[2].is_err(), "{what}");
            let (encoded, _) = refused[3].as_ref().unwrap();
            assert!(encoded.keyframe, "{what}");
        }
    }
}

/// The places in display order of 30 frames as AppleGVA's encoders send them with reordering
/// allowed: each reference before the frame shown ahead of it, `0 2 1 4 3 ... 28 27 29`.
pub(super) fn coding_order_places() -> Vec<u64> {
    let mut places = vec![0];
    for pair in 0..14 {
        places.extend([pair * 2 + 2, pair * 2 + 1]);
    }
    places.push(29);
    places
}

/// Which of the pictures `candidates` (by [`picture`] index) of `s` the decoded `frame` is: the
/// one its luma is nearest, by the sum of absolute differences.
fn nearest_picture(
    frame: &reims_vgpu_video::vaapi::Frame,
    s: &RgfxVideoEncodeSettings,
    candidates: &[u64],
) -> u64 {
    let (w, h) = (s.width as usize, s.height as usize);
    let deep = s.format == RGFX_VIDEO_FORMAT_P010;
    let sample = if deep { 2 } else { 1 };
    let (mut y, mut uv) = (vec![0u8; w * h * sample], vec![0u8; w * h / 2 * sample]);
    if deep {
        frame.copy_p010_to(&mut y, w * 2, &mut uv, w * 2)
    } else {
        frame.copy_nv12_to(&mut y, w, &mut uv, w)
    }
    .expect("the frame's read back");
    let lumas = |plane: &[u8]| -> Vec<i64> {
        if deep {
            (plane.as_chunks::<2>().0.iter())
                .map(|&b| i64::from(u16::from_le_bytes(b) >> 8))
                .collect()
        } else {
            plane.iter().map(|&b| i64::from(b)).collect()
        }
    };
    let decoded = lumas(&y);
    *(candidates.iter())
        .min_by_key(|&&k| {
            let (want, _) = picture(s, k);
            let want = lumas(&want);
            (decoded.iter().zip(&want))
                .map(|(a, b)| (a - b).abs())
                .sum::<i64>()
        })
        .unwrap()
}

/// On the driver, each codec and profile it encodes, frames sent in the guest's coding order
/// (`RGFX_VIDEO_ENCODE_REORDERED`) as AppleGVA's encoders send them with reordering allowed
/// ([`coding_order_places`]): the pairs a guest's screen recording showed swapped, and the case
/// whose stream decoded back with 28 frames out of order on an Iris Xe guest (2026-11-16). Each
/// access unit is its frame's, a keyframe only first; the driver's own decoder gives each frame
/// the order count of its place (H.264's twice it), and in order-count order each frame is its
/// own picture, none before one it follows.
/// Passes with a note where the driver lists no encoder (`listed_encoders`).
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn frames_sent_in_coding_order_decode_back_in_display_order() {
    let display = display();
    let Some(supports) = listed_encoders(&display, &node()) else {
        return;
    };
    let caps = display.capabilities().unwrap();
    let entries = encode_caps_of(&supports, &caps);
    assert!(
        !entries.is_empty(),
        "the driver encodes neither H.264 nor HEVC"
    );
    let places = coding_order_places();
    let frames: Vec<(u64, bool, u32)> = places.iter().map(|&p| (p, false, 26)).collect();
    for entry in &entries {
        assert_ne!(
            encode_caps(entry, &supports).flags & RGFX_VIDEO_ENCODE_CAP_REORDERED,
            0
        );
        for bit in (0..32)
            .map(|b| 1u32 << b)
            .filter(|b| entry.profiles & b != 0)
        {
            let s = RgfxVideoEncodeSettings {
                flags: RGFX_VIDEO_ENCODE_REORDERED,
                ..settings(entry.codec, bit)
            };
            let what = format!("codec {} profile {bit:#x}", entry.codec);
            let coded = encode_frames(&display, &supports, entry, &s, &frames);
            let mut units = Vec::new();
            for (n, (try_, &place)) in coded.iter().zip(&places).enumerate() {
                let (encoded, au) = try_
                    .as_ref()
                    .unwrap_or_else(|e| panic!("{what} frame {n}: {e}"));
                assert_eq!(encoded.frame_index, place, "{what} frame {n}");
                assert!(!encoded.overflow, "{what} frame {n}");
                assert_eq!(encoded.keyframe, n == 0, "{what} frame {n}");
                units.push(au.clone());
            }
            let mut decoded = Vec::new();
            if entry.codec == RGFX_VIDEO_CODEC_H264 {
                let mut decoder = H264Decoder::new_annex_b(&display);
                for (id, au) in units.iter().enumerate() {
                    decoded.extend(decoder.decode(au, id as u64).unwrap());
                }
                decoded.extend(decoder.flush().unwrap());
            } else {
                let mut decoder = HevcDecoder::new_annex_b(&display);
                for (id, au) in units.iter().enumerate() {
                    decoded.extend(decoder.decode(au, id as u64).unwrap());
                }
                decoded.extend(decoder.flush().unwrap());
            }
            assert_eq!(decoded.len(), places.len(), "{what}");
            let scale = if entry.codec == RGFX_VIDEO_CODEC_H264 {
                2
            } else {
                1
            };
            for frame in &decoded {
                let place = places[frame.id() as usize];
                assert_eq!(
                    frame.poc(),
                    place as i32 * scale,
                    "{what} sample {}",
                    frame.id()
                );
            }
            decoded.sort_by_key(|frame| frame.poc());
            let shown: Vec<u64> = (decoded.iter())
                .map(|frame| {
                    let place = places[frame.id() as usize];
                    let near = [place.saturating_sub(1), place, place + 1];
                    nearest_picture(frame, &s, &near)
                })
                .collect();
            let backwards = shown.windows(2).filter(|w| w[1] < w[0]).count();
            println!(
                "{what}: {} frames, {backwards} backwards in POC order",
                shown.len()
            );
            assert_eq!(
                shown,
                (0..places.len() as u64).collect::<Vec<_>>(),
                "{what}"
            );
        }
    }
}

/// On the driver, each H.264 profile it encodes, frames of a guest's low-latency encoder: every
/// other one a P picture no other predicts from (`RGFX_VIDEO_ENCODE_NON_REFERENCE`), at its own
/// QP, frame 8's settings starting a new sequence. Each access unit's slices say so in `nal_ref_idc`; and the
/// driver's own decoder gives each frame its own picture, from the whole stream, and from the
/// references alone, as a receiver on a slow link gets it.
/// Passes with a note where the driver lists no encoder (`listed_encoders`), or no constant QP
/// for H.264.
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn pictures_the_guest_makes_no_references_can_be_left_out() {
    let display = display();
    let Some(supports) = listed_encoders(&display, &node()) else {
        return;
    };
    let caps = display.capabilities().unwrap();
    let entries = encode_caps_of(&supports, &caps);
    let h264 = (entries.iter())
        .find(|e| e.codec == RGFX_VIDEO_CODEC_H264)
        .expect("an H.264 encode entry");
    if encode_caps(h264, &supports).flags & RGFX_VIDEO_ENCODE_CAP_INTERACTIVE == 0 {
        eprintln!("not run: the driver lists no constant QP for H.264");
        return;
    }
    for bit in (0..32)
        .map(|b| 1u32 << b)
        .filter(|b| h264.profiles & b != 0)
    {
        let s = settings(RGFX_VIDEO_CODEC_H264, bit);
        let left_out = |index: u64| index % 2 == 1;
        let frames: Vec<_> = (0..16)
            .map(|index| {
                let (flag, qp) = if left_out(index) {
                    (RGFX_VIDEO_ENCODE_NON_REFERENCE, 33)
                } else {
                    (0, 30)
                };
                let settings = RgfxVideoEncodeSettings {
                    qp_i: qp,
                    qp_p: qp,
                    qp_b: qp,
                    key_frame_interval: if index < 8 { u32::MAX } else { 1000 },
                    flags: RGFX_VIDEO_ENCODE_INTERACTIVE | flag,
                    ..s
                };
                (index, false, settings)
            })
            .collect();
        let what = format!("profile {bit:#x}");
        let mut units = Vec::new();
        for (n, coded) in (0u64..).zip(encode_settled(&display, &supports, h264, &frames)) {
            let (encoded, au) = coded.unwrap_or_else(|e| panic!("{what} frame {n}: {e}"));
            assert_eq!(encoded.frame_index, n, "{what}");
            assert!(!encoded.overflow, "{what} frame {n}");
            assert_eq!(encoded.keyframe, n % 8 == 0, "{what} frame {n}");
            let slices: Vec<u8> = nal_headers(&au)
                .into_iter()
                .filter(|h| matches!(h & 0x1f, 1 | 5))
                .collect();
            assert!(!slices.is_empty(), "{what} frame {n}");
            for header in slices {
                assert_eq!(
                    header & 0x60 == 0,
                    left_out(n),
                    "{what} frame {n}: {header:#x}"
                );
            }
            units.push((n, au));
        }
        for all in [true, false] {
            let mut decoder = H264Decoder::new_annex_b(&display);
            let mut decoded = Vec::new();
            let sent: Vec<_> = (units.iter())
                .filter(|(n, _)| all || !left_out(*n))
                .collect();
            for (n, au) in &sent {
                decoded.extend(decoder.decode(au, *n).unwrap());
            }
            decoded.extend(decoder.flush().unwrap());
            let want: Vec<u64> = sent.iter().map(|(n, _)| *n).collect();
            let ids: Vec<u64> = decoded.iter().map(|frame| frame.id()).collect();
            assert_eq!(ids, want, "{what}, every picture: {all}");
            for frame in &decoded {
                let n = frame.id();
                let near = [n.saturating_sub(2), n.saturating_sub(1), n, n + 1, n + 2];
                assert_eq!(
                    nearest_picture(frame, &s, &near),
                    n,
                    "{what}, every picture: {all}"
                );
            }
        }
        println!("{what}: 16 frames, and the 8 references alone, decode to their own pictures");
    }
}

/// A frame the runtime device's GPU writes into an input of the encoder's (`fill`'s filler)
/// encodes as the same frame uploaded by the CPU, byte for byte: on the driver of the rt device's
/// GPU, which the arm runs on (`video_choice::tested_gpu::check_rt`), for each codec and profile
/// it encodes, 6 frames of a moving picture at a constant QP, 320x192 (no margin to the coded
/// size) and 330x202 (a margin of columns and rows), each in a buffer of the device's, its own
/// memory or over host pages, by turns, rows wider than the picture's (512 bytes apart for 8-bit
/// samples, 768 or 1024 for 16-bit) from byte 32. Two encoders of the same settings code the
/// frames, one from the host bytes, one from the filled inputs; every access unit of the second
/// is the first's.
/// Passes with a note where the driver lists no encoder (`listed_encoders`).
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn a_frame_filled_by_the_gpu_encodes_as_the_uploaded_frame_byte_for_byte() {
    use reims_vgpu_video::codec::encode::{InputFrame, Plane};
    use reims_vgpu_vulkan::core::platform::Handle as _;
    use reims_vgpu_vulkan::core::platform::HostRange;
    use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
    use reims_vgpu_vulkan::core::platform::resource::Buffer as _;

    use super::super::super::video_host::OutputPlane;
    use super::super::{GpuCopies as _, fill};

    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        reims_vgpu_vulkan::pointer_import::check(&device);
        let gpu = device.host_gpu();
        let node = reims_vgpu_vulkan::host_gpus::render_node_at(gpu.render, gpu.pci);
        let node = node.expect("a render node");
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let display =
            Display::open(&node, Arc::clone(&runtime)).expect("a VA display on the device's GPU");
        let Some(supports) = listed_encoders(&display, &node.display().to_string()) else {
            return;
        };
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::VaApi);
        let copies = fill::DeviceFills::<RtPlatform>::new(&device, &runtime);
        let mut filler = copies.filler().expect("a filler");
        let entries = encode_caps_of(&supports, &display.capabilities().unwrap());
        assert!(
            !entries.is_empty(),
            "the driver encodes neither H.264 nor HEVC"
        );
        let vm = platform.vm();
        let first = 32u64;
        let mut frames = 0;
        for entry in &entries {
            for bit in (0..32)
                .map(|b| 1u32 << b)
                .filter(|b| entry.profiles & b != 0)
            {
                for (width, height) in [(320u32, 192u32), (330, 202)] {
                    let s = RgfxVideoEncodeSettings {
                        width,
                        height,
                        ..settings(entry.codec, bit)
                    };
                    let what = format!("codec {} profile {bit:#x} {width}x{height}", entry.codec);
                    let made = settings_of(entry.codec, &s, None).expect("the VA settings");
                    let mut by_cpu = VideoEncoder::new(&display, made.clone()).expect("an encoder");
                    let mut by_gpu = VideoEncoder::new(&display, made).expect("an encoder");
                    let sample = made_sample(&s);
                    let row = u64::from(width) * sample;
                    // Rows wider than the picture's, from a byte past the buffer's start: 512
                    // apart for 8-bit samples, 768 or 1024 for 16-bit ones.
                    let pitch = (row + 128).next_multiple_of(256);
                    let chroma_at = first + pitch * u64::from(height);
                    let len = (chroma_at + pitch * u64::from(height / 2))
                        .next_multiple_of(vm.page_size());
                    for n in 0..6u64 {
                        let (luma, chroma) = picture(&s, n);
                        // The frame's bytes in a buffer: the device's own memory, or host pages.
                        let (buffer, at) = if n % 2 == 0 {
                            let buffer = device.new_buffer_of_length(len, 0).expect("a buffer");
                            let at = buffer.contents();
                            (buffer, at)
                        } else {
                            let at = vm.allocate_anywhere(len).expect("host pages");
                            let keep = Arc::clone(&platform);
                            // SAFETY: the pages stay mapped until the platform's release of the
                            // buffer runs the deallocator.
                            let bytes = unsafe { HostRange::new(at, len) };
                            let unmap: Box<dyn FnOnce() + Send> = Box::new(move || {
                                let _ = keep.vm().deallocate(at, len);
                            });
                            let buffer = device
                                .new_buffer_over_host_memory(bytes, 0, Some(unmap))
                                .expect("a buffer over the pages");
                            (buffer, at)
                        };
                        for (plane, from, rows) in [
                            (first, &luma, u64::from(height)),
                            (chroma_at, &chroma, u64::from(height / 2)),
                        ] {
                            for r in 0..rows {
                                let src = &from[(r * row) as usize..((r + 1) * row) as usize];
                                // SAFETY: the row lies in the buffer's `len` host bytes, which no
                                // GPU work reaches yet.
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        src.as_ptr(),
                                        at.wrapping_add(plane + r * pitch).as_ptr::<u8>(),
                                        src.len(),
                                    );
                                }
                            }
                        }
                        let plane = |offset: u64, rows: u64, w: u64| OutputPlane {
                            buffer: buffer.clone_ref(),
                            offset,
                            bytes_per_row: pitch,
                            row_bytes: row,
                            width: w,
                            height: rows,
                            rows_held: rows,
                            cached: false,
                            host: Some(at.wrapping_add(offset)),
                            pages: None,
                            cache: None,
                            image: None,
                            surface: None,
                        };
                        let luma_plane = plane(first, u64::from(height), u64::from(width));
                        let chroma_plane =
                            plane(chroma_at, u64::from(height / 2), u64::from(width / 2));
                        let input = InputFrame {
                            planes: [
                                Plane {
                                    data: &luma,
                                    bytes_per_row: row as usize,
                                },
                                Plane {
                                    data: &chroma,
                                    bytes_per_row: row as usize,
                                },
                            ],
                            pts: i64::try_from(n).expect("a time"),
                            duration: 1,
                            force_key_frame: false,
                            id: n,
                        };
                        let uploaded = by_cpu.encode(&input).expect("the upload's encode");
                        let written = (filler.fill(&by_gpu, &luma_plane, &chroma_plane))
                            .expect("the GPU's write");
                        let target = match written {
                            Filled::Written(target) => target,
                            Filled::Declined(why) => panic!("{what}: declined: {why}"),
                        };
                        let filled = by_gpu.encode_target(&target, &input).expect("the encode");
                        let data =
                            |coded: &[Coded<reims_vgpu_video::vaapi::Error>]| -> Vec<Vec<u8>> {
                                (coded.iter())
                                    .map(|c| c.as_ref().expect("a sample").data.to_vec())
                                    .collect()
                            };
                        let (a, b) = (data(&uploaded), data(&filled));
                        assert_eq!(a.len(), b.len(), "{what} frame {n}: samples");
                        assert!(
                            a == b,
                            "{what} frame {n}: the filled frame's access unit differs"
                        );
                        frames += 1;
                        drop((target, luma_plane, chroma_plane, buffer));
                    }
                }
            }
        }
        eprintln!("{frames} frames filled by the GPU encoded as uploaded");
        assert!(frames > 0);
    });
}

/// The bytes of a sample of `settings`' format.
fn made_sample(settings: &RgfxVideoEncodeSettings) -> u64 {
    if settings.format == RGFX_VIDEO_FORMAT_P010 {
        2
    } else {
        1
    }
}

/// A 66x50 `420v` surface laid out as CoreVideo lays out a pool's buffer, rows 128 bytes apart
/// and chroma from byte 8192, holding frame `index` of a moving picture.
fn guest_surface(index: usize) -> (SurfaceLayout, HostSurface) {
    let (w, h, pitch, chroma_at) = (66, 50, 128, 8192);
    let mut bytes = vec![0u8; chroma_at + pitch * h / 2].into_boxed_slice();
    for y in 0..h {
        for x in 0..w {
            bytes[y * pitch + x] = ((x + y + index * 4) % 220 + 16) as u8;
        }
    }
    for y in 0..h / 2 {
        for x in 0..w {
            bytes[chroma_at + y * pitch + x] = 128 + (x % 32) as u8;
        }
    }
    let plane = |offset, width, height| PlaneLayout {
        offset,
        bytes_per_row: pitch,
        width,
        height,
    };
    let layout = SurfaceLayout {
        pixel_format: reims_vgpu_video::core::fourcc::FourCc::new(*b"420v"),
        width: w as u32,
        height: h as u32,
        planes: vec![
            plane(0, w as u32, h as u32),
            plane(chroma_at, w as u32 / 2, h as u32 / 2),
        ],
        bytes_per_row: 0,
    };
    let life = MemoryLife::new();
    (layout, HostSurface { life, bytes })
}

/// On the driver, each guest encoder it answers (`guest_encoders`), at its first profile: 8
/// frames read from a guest surface wider and taller than the 64x48 stream come out as 8
/// samples, the first a sync sample with the configuration record, and the driver's own decoder
/// decodes each to a 64x48 picture; a reconfigure of the bitrate is taken after a frame, and one
/// of the profile (to the last, Main10 or Main 4:2:2 10 where the driver writes them) and one of
/// the colour (to BT.2020's primaries) are taken and left out, every configuration record the
/// first's.
/// Passes with a note where the driver lists no encoder (`listed_encoders`).
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn a_guest_encoder_encodes_the_frames_of_the_surfaces_it_is_lent() {
    let display = display();
    let Some(supports) = listed_encoders(&display, &node()) else {
        return;
    };
    let encoders = guest_encoders(&supports);
    assert!(
        !encoders.is_empty(),
        "the driver encodes neither H.264 nor HEVC"
    );
    for encoder in &encoders {
        let profile = encoder.profiles[0];
        let mut settings = EncoderSettings::new(profile, 64, 48);
        settings.timescale = 90_000;
        let config = EncoderConfig {
            settings,
            quality: Some(0.5),
        };
        let mut guest = VaGuestEncoder::<RtPlatform>::new(
            &display,
            &supports,
            &config,
            Err("no GPU copies in this test".to_owned()),
        )
        .unwrap();
        let mut samples = Vec::new();
        for index in 0..8 {
            let (layout, memory) = guest_surface(index);
            let source = GuestSource {
                layout,
                memory: &memory,
                buffer: None,
            };
            let frame = SourceFrame {
                id: index as u64,
                pts: index as i64 * 3000,
                duration: 3000,
                force_key_frame: false,
            };
            samples.extend(guest.encode(&source, &frame).unwrap());
            if index == 0 {
                let mut faster = config.clone();
                faster.settings.rate_control = RateControl::VariableBitRate {
                    average_bits_per_second: 1_000_000,
                    peak_bits_per_second: 1_500_000,
                };
                guest.reconfigure(&faster).unwrap();
                let mut other = faster.clone();
                other.settings.profile = *encoder.profiles.last().unwrap();
                guest.reconfigure(&other).unwrap();
                let mut tinted = faster.clone();
                tinted.settings.colour = Some(ColourDescription {
                    primaries: 9,
                    transfer: 1,
                    matrix: 9,
                });
                guest.reconfigure(&tinted).unwrap();
            }
        }
        samples.extend(guest.flush().unwrap());
        let samples: Vec<_> = samples.into_iter().map(Result::unwrap).collect();
        assert_eq!(samples.len(), 8, "{profile:?}");
        assert!(
            samples[0].is_sync && samples[0].configuration.is_some(),
            "{profile:?}"
        );
        assert!(
            (samples.iter())
                .all(|s| s.configuration.is_none() || s.configuration == samples[0].configuration),
            "{profile:?}: the profile's change made a new sequence"
        );
        let codec = match encoder.codec {
            Codec::H264 => RGFX_VIDEO_CODEC_H264,
            Codec::Hevc => RGFX_VIDEO_CODEC_HEVC,
            Codec::Av1 | Codec::Vp9 => unreachable!("no arm encodes AV1 or VP9"),
        };
        let units: Vec<Vec<u8>> = (samples.iter())
            .map(|s| annex_b(codec, s.configuration.as_deref(), &s.data).unwrap())
            .collect();
        let mut sizes = Vec::new();
        if codec == RGFX_VIDEO_CODEC_H264 {
            let mut decoder = H264Decoder::new_annex_b(&display);
            for (id, au) in units.iter().enumerate() {
                sizes.extend(
                    decoder
                        .decode(au, id as u64)
                        .unwrap()
                        .iter()
                        .map(|f| (f.width(), f.height())),
                );
            }
            sizes.extend(
                decoder
                    .flush()
                    .unwrap()
                    .iter()
                    .map(|f| (f.width(), f.height())),
            );
        } else {
            let mut decoder = HevcDecoder::new_annex_b(&display);
            for (id, au) in units.iter().enumerate() {
                sizes.extend(
                    decoder
                        .decode(au, id as u64)
                        .unwrap()
                        .iter()
                        .map(|f| (f.width(), f.height())),
                );
            }
            sizes.extend(
                decoder
                    .flush()
                    .unwrap()
                    .iter()
                    .map(|f| (f.width(), f.height())),
            );
        }
        assert_eq!(sizes, vec![(64, 48); 8], "{profile:?}");
    }
}

/// On the driver of the rt device's GPU, which the arm runs on
/// (`video_choice::tested_gpu::check_rt`), each guest encoder it answers, at each profile of 8-bit
/// 4:2:0 it encodes, at a constant QP: 6 frames of a 64x48 stream read from guest surfaces wider and
/// taller than it, written by the GPU (`fill`'s filler) from a buffer of the device's that holds
/// the surface's bytes, code as the same frames read by the CPU from the surface's host bytes,
/// sample for sample and byte for byte; and each of the six went by the GPU.
/// Passes with a note where the driver lists no encoder (`listed_encoders`).
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn a_guest_encoders_frames_filled_by_the_gpu_code_as_read_by_the_cpu() {
    use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
    use reims_vgpu_vulkan::core::platform::resource::Buffer as _;

    use super::super::{GpuCopies as _, fill};

    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        let gpu = device.host_gpu();
        let node = reims_vgpu_vulkan::host_gpus::render_node_at(gpu.render, gpu.pci);
        let node = node.expect("a render node");
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let display =
            Display::open(&node, Arc::clone(&runtime)).expect("a VA display on the device's GPU");
        let Some(supports) = listed_encoders(&display, &node.display().to_string()) else {
            return;
        };
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::VaApi);
        let copies = fill::DeviceFills::<RtPlatform>::new(&device, &runtime);
        let encoders = guest_encoders(&supports);
        assert!(
            !encoders.is_empty(),
            "the driver encodes neither H.264 nor HEVC"
        );
        let mut frames = 0;
        for encoder in &encoders {
            for &profile in &encoder.profiles {
                if profile.input_format() != InputFormat::Nv12 {
                    continue;
                }
                let mut settings = EncoderSettings::new(profile, 64, 48);
                settings.timescale = 90_000;
                settings.rate_control = RateControl::ConstantQp {
                    intra: 26,
                    predicted: 28,
                    bidirectional: 30,
                };
                let config = EncoderConfig {
                    settings,
                    quality: Some(0.5),
                };
                let open = |filler| {
                    VaGuestEncoder::<RtPlatform>::new(&display, &supports, &config, filler)
                        .expect("a guest encoder")
                };
                let mut by_cpu = open(Err("read by the CPU in this test".to_owned()));
                let mut by_gpu = open(copies.filler());
                let (mut read, mut filled) = (Vec::new(), Vec::new());
                for index in 0..6 {
                    let (layout, memory) = guest_surface(index);
                    let length = memory.bytes.len() as u64;
                    let buffer = device.new_buffer_of_length(length, 0).expect("a buffer");
                    // SAFETY: the buffer's `length` host bytes, which no GPU work reaches yet.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            memory.bytes.as_ptr(),
                            buffer.contents().as_ptr::<u8>(),
                            memory.bytes.len(),
                        );
                    }
                    let frame = SourceFrame {
                        id: index as u64,
                        pts: index as i64 * 3000,
                        duration: 3000,
                        force_key_frame: false,
                    };
                    let from_host = GuestSource::<RtPlatform> {
                        layout: layout.clone(),
                        memory: &memory,
                        buffer: None,
                    };
                    let from_buffer = GuestSource {
                        layout,
                        memory: &memory,
                        buffer: Some(&buffer),
                    };
                    read.extend(by_cpu.encode(&from_host, &frame).unwrap());
                    filled.extend(by_gpu.encode(&from_buffer, &frame).unwrap());
                    frames += 1;
                }
                read.extend(by_cpu.flush().unwrap());
                filled.extend(by_gpu.flush().unwrap());
                assert_eq!(
                    (by_gpu.fills.filled, by_gpu.fills.uploaded),
                    (6, 0),
                    "{profile:?}"
                );
                let data = |coded: Vec<Coded<VideoError>>| -> Vec<Vec<u8>> {
                    let samples = coded.into_iter().map(|c| c.expect("a sample").data);
                    samples.collect()
                };
                let (a, b) = (data(read), data(filled));
                assert_eq!(a.len(), 6, "{profile:?}: samples");
                assert!(a == b, "{profile:?}: a filled frame's sample differs");
            }
        }
        eprintln!("{frames} guest frames filled by the GPU coded as read by the CPU");
        assert!(frames > 0);
    });
}

/// A guest encoder's frame whose write by the GPU failed once submitted (here the test's, once
/// the fill is done: `fill::DeviceFills::filler_failing_at`) fails, and the session's later frames
/// are uploaded by the CPU and coded. Passes with a note where the driver lists no encoder
/// (`listed_encoders`).
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn a_frame_whose_fill_fails_fails_and_the_session_uploads_its_later_frames() {
    use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
    use reims_vgpu_vulkan::core::platform::resource::Buffer as _;

    use super::super::fill;

    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        let gpu = device.host_gpu();
        let node = reims_vgpu_vulkan::host_gpus::render_node_at(gpu.render, gpu.pci);
        let node = node.expect("a render node");
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let display =
            Display::open(&node, Arc::clone(&runtime)).expect("a VA display on the device's GPU");
        let Some(supports) = listed_encoders(&display, &node.display().to_string()) else {
            return;
        };
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::VaApi);
        let copies = fill::DeviceFills::<RtPlatform>::new(&device, &runtime);
        let encoders = guest_encoders(&supports);
        let profile = (encoders.iter())
            .flat_map(|encoder| encoder.profiles.iter().copied())
            .find(|profile| profile.bit_depth() == 8)
            .expect("an 8-bit profile the driver encodes");
        let mut settings = EncoderSettings::new(profile, 64, 48);
        settings.timescale = 90_000;
        settings.rate_control = RateControl::ConstantQp {
            intra: 26,
            predicted: 28,
            bidirectional: 30,
        };
        let config = EncoderConfig {
            settings,
            quality: Some(0.5),
        };
        let mut by_gpu = VaGuestEncoder::<RtPlatform>::new(
            &display,
            &supports,
            &config,
            Ok(copies.filler_failing_at(1)),
        )
        .expect("a guest encoder");
        for index in 0..4 {
            let (layout, memory) = guest_surface(index);
            let length = memory.bytes.len() as u64;
            let buffer = device.new_buffer_of_length(length, 0).expect("a buffer");
            // SAFETY: the buffer's `length` host bytes, which no GPU work reaches yet.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    memory.bytes.as_ptr(),
                    buffer.contents().as_ptr::<u8>(),
                    memory.bytes.len(),
                );
            }
            let frame = SourceFrame {
                id: index as u64,
                pts: index as i64 * 3000,
                duration: 3000,
                force_key_frame: false,
            };
            let source = GuestSource {
                layout,
                memory: &memory,
                buffer: Some(&buffer),
            };
            let encoded = by_gpu.encode(&source, &frame);
            match index {
                1 => assert!(
                    matches!(&encoded, Err(VideoError::Malfunction(why))
                        if why.contains("a fill the test failed")),
                    "{profile:?}: frame 1: {encoded:?}"
                ),
                _ => assert!(encoded.is_ok(), "{profile:?}: frame {index}: {encoded:?}"),
            }
        }
        by_gpu.flush().expect("the flush");
        assert_eq!(
            (by_gpu.fills.filled, by_gpu.fills.uploaded),
            (1, 2),
            "{profile:?}: frame 0 by the GPU, frames 2 and 3 by the CPU"
        );
        assert!(
            (by_gpu.fills.filler.as_ref().err())
                .is_some_and(|why| why.starts_with("the GPU's copy failed")),
            "{profile:?}: the session fills no more frames by it"
        );
    });
}

/// The stream of HEVC's range extensions the hardware test encodes: 330x202.
const PACKED_STREAM: (usize, usize) = (330, 202);

/// A 330x202 surface of the source format of `profile`, of HEVC's range extensions, laid out as
/// CoreVideo lays out a pool's buffer of the size the paravirtual encoder asks for (each plane's
/// rows 64-byte aligned, chroma from the luma plane's end), holding frame `index` of a moving
/// picture ([`packed_luma`], [`packed_chroma`]).
fn range_extensions_surface(profile: Profile, index: usize) -> (SurfaceLayout, HostSurface) {
    let (w, h) = PACKED_STREAM;
    let format = profile.input_format();
    let (sample, wide) = (
        format.bytes_per_sample(),
        format.chroma_samples(w as u32) as usize,
    );
    let pitches = [w, wide].map(|samples| (samples * sample).next_multiple_of(64));
    let chroma_at = pitches[0] * h;
    let mut bytes = vec![0u8; chroma_at + pitches[1] * h].into_boxed_slice();
    let mut put = |at: usize, value: u32| match sample {
        1 => bytes[at] = value as u8,
        _ => bytes[at..at + 2].copy_from_slice(&((value as u16) << 6).to_le_bytes()),
    };
    for y in 0..h {
        for x in 0..w {
            put(
                y * pitches[0] + sample * x,
                packed_luma(profile, index, x, y),
            );
        }
        for x in 0..wide {
            let at = chroma_at + y * pitches[1] + sample * x;
            put(at, packed_chroma(profile, index, x, y));
        }
    }
    let plane = |offset, bytes_per_row, width: usize| PlaneLayout {
        offset,
        bytes_per_row,
        width: width as u32,
        height: h as u32,
    };
    let pixel_format = match profile {
        Profile::HevcMain42210 => *b"x422",
        Profile::HevcMain444 => *b"444f",
        _ => *b"xf44",
    };
    let layout = SurfaceLayout {
        pixel_format: reims_vgpu_video::core::fourcc::FourCc::new(pixel_format),
        width: w as u32,
        height: h as u32,
        planes: vec![
            plane(0, pitches[0], w),
            plane(chroma_at, pitches[1], wide / 2),
        ],
        bytes_per_row: 0,
    };
    let life = MemoryLife::new();
    (layout, HostSurface { life, bytes })
}

/// Frame `index`'s luma sample at (`x`, `y`) in [`range_extensions_surface`].
fn packed_luma(profile: Profile, index: usize, x: usize, y: usize) -> u32 {
    ((x * 3 + y * 2 + index * 8) % 800 + 64) as u32 >> (10 - profile.bit_depth())
}

/// Frame `index`'s chroma sample `x`, a Cb where it is even and a Cr where odd, of row `y` in
/// [`range_extensions_surface`].
fn packed_chroma(profile: Profile, index: usize, x: usize, y: usize) -> u32 {
    let (c, pair) = (x % 2, x / 2);
    ((pair * 5 + y + index * 4 + c * 300) % 600 + 200) as u32 >> (10 - profile.bit_depth())
}

/// On the driver of the rt device's GPU, where its guest encoders list HEVC Main 4:2:2 10, Main
/// 4:4:4 or Main 4:4:4 10 (the Iris Xe's iHD): 6 frames of a 330x202 stream of each read from guest
/// surfaces, repacked by the GPU into the encoder's input of packed pixels (`fill`'s
/// `videoEncodeFillPacked`), each of the six that way and none uploaded, come out as 6 samples of a
/// stream of the profile (`hvcC`: profile 4, its chroma format and depth), which the driver's own
/// decoder gives back frame for frame within 40 dB of the source, luma and chroma. Passes with a
/// note for each the driver lists no encoder of.
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn a_guest_frame_repacked_by_the_gpu_codes_a_range_extensions_stream_that_decodes_back() {
    use reims_vgpu_video::vaapi::PlaneRows;
    use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
    use reims_vgpu_vulkan::core::platform::resource::Buffer as _;

    use super::super::{GpuCopies as _, fill};

    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        let gpu = device.host_gpu();
        let node = reims_vgpu_vulkan::host_gpus::render_node_at(gpu.render, gpu.pci);
        let node = node.expect("a render node");
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let display =
            Display::open(&node, Arc::clone(&runtime)).expect("a VA display on the device's GPU");
        let Some(supports) = listed_encoders(&display, &node.display().to_string()) else {
            return;
        };
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::VaApi);
        let copies = fill::DeviceFills::<RtPlatform>::new(&device, &runtime);
        for profile in [
            Profile::HevcMain42210,
            Profile::HevcMain444,
            Profile::HevcMain44410,
        ] {
            let listed = guest_encoders(&supports)
                .iter()
                .any(|e| e.profiles.contains(&profile));
            if !listed {
                eprintln!("the driver encodes no {profile:?}");
                continue;
            }
            let (width, height) = PACKED_STREAM;
            let mut settings = EncoderSettings::new(profile, width as u32, height as u32);
            settings.timescale = 90_000;
            settings.rate_control = RateControl::ConstantQp {
                intra: 18,
                predicted: 20,
                bidirectional: 22,
            };
            settings.allow_frame_reordering = false;
            let config = EncoderConfig {
                settings,
                quality: Some(0.5),
            };
            let mut encoder =
                VaGuestEncoder::<RtPlatform>::new(&display, &supports, &config, copies.filler())
                    .expect("a guest encoder");
            let mut coded = Vec::new();
            for index in 0..6 {
                let (layout, memory) = range_extensions_surface(profile, index);
                let length = memory.bytes.len() as u64;
                let buffer = device.new_buffer_of_length(length, 0).expect("a buffer");
                // SAFETY: the buffer's `length` host bytes, which no GPU work reaches yet.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        memory.bytes.as_ptr(),
                        buffer.contents().as_ptr::<u8>(),
                        memory.bytes.len(),
                    );
                }
                let frame = SourceFrame {
                    id: index as u64,
                    pts: index as i64 * 3000,
                    duration: 3000,
                    force_key_frame: false,
                };
                let source = GuestSource {
                    layout,
                    memory: &memory,
                    buffer: Some(&buffer),
                };
                coded.extend(encoder.encode(&source, &frame).expect("the frame taken"));
            }
            coded.extend(encoder.flush().expect("the flush"));
            assert_eq!(
                (encoder.fills.filled, encoder.fills.uploaded),
                (6, 0),
                "{profile:?}"
            );
            let samples: Vec<_> = (coded.into_iter()).map(|c| c.expect("a sample")).collect();
            assert_eq!(samples.len(), 6, "{profile:?}: samples");
            let record = (samples[0].configuration.clone()).expect("the first sample's record");
            assert_eq!(record[1] & 0x1f, 4, "general_profile_idc");
            assert_eq!(record[16] & 3, profile.chroma_format_idc(), "chromaFormat");
            let deeper = profile.bit_depth() - 8;
            assert_eq!((record[17] & 7, record[18] & 7), (deeper, deeper), "depth");
            let mut decoder =
                HevcDecoder::new(&display, &record[..]).expect("the driver's decoder");
            // A stream of the range extensions, whose packed pictures this reads back.
            decoder.lands_range_extensions();
            let mut frames = Vec::new();
            for sample in &samples {
                frames.extend((decoder.decode(&sample.data, sample.id)).expect("a decode"));
            }
            frames.extend(decoder.flush().expect("the decode's flush"));
            assert_eq!(frames.len(), 6, "{profile:?}: frames decoded");
            let format = profile.input_format();
            let (sample, wide) = (
                format.bytes_per_sample(),
                format.chroma_samples(width as u32) as usize,
            );
            for (index, frame) in frames.iter().enumerate() {
                assert!(
                    frame.is_packed() && frame.bit_depth() == u32::from(profile.bit_depth()),
                    "{profile:?}: frame {index} in another format"
                );
                let (mut y, mut cbcr) = (
                    vec![0u8; width * sample * height],
                    vec![0u8; wide * sample * height],
                );
                let rows = |bytes, row_bytes| PlaneRows {
                    bytes,
                    bytes_per_row: row_bytes,
                    rows: height,
                    row_bytes,
                };
                (frame.read_back())
                    .and_then(|read| {
                        read.copy_packed_into(
                            rows(&mut y, width * sample),
                            rows(&mut cbcr, wide * sample),
                        )
                    })
                    .expect("the frame's read");
                let value = |plane: &[u8], i: usize| match sample {
                    1 => u32::from(plane[i]),
                    _ => u32::from(u16::from_le_bytes([plane[2 * i], plane[2 * i + 1]]) >> 6),
                };
                let psnr = |pairs: Vec<(u32, u32)>| {
                    let n = pairs.len() as f64;
                    let sum: f64 = (pairs.iter())
                        .map(|&(a, b)| (f64::from(a) - f64::from(b)).powi(2))
                        .sum();
                    let peak = f64::from((1u32 << profile.bit_depth()) - 1);
                    10.0 * (peak.powi(2) / (sum / n).max(1e-9)).log10()
                };
                let luma_db = psnr(
                    (0..width * height)
                        .map(|i| {
                            let want = packed_luma(profile, index, i % width, i / width);
                            (value(&y, i), want)
                        })
                        .collect(),
                );
                let chroma_db = psnr(
                    (0..wide * height)
                        .map(|i| {
                            let want = packed_chroma(profile, index, i % wide, i / wide);
                            (value(&cbcr, i), want)
                        })
                        .collect(),
                );
                eprintln!(
                    "{profile:?}: frame {index}: luma {luma_db:.1} dB, chroma {chroma_db:.1} dB"
                );
                assert!(
                    luma_db > 40.0 && chroma_db > 40.0,
                    "{profile:?}: frame {index}: luma {luma_db} dB, chroma {chroma_db} dB"
                );
            }
        }
    });
}

/// A driver's answer for `profile` up to `max_width` by `max_height`, with no attribute but its
/// quality range.
fn support(profile: Profile, max_width: u32, max_height: u32) -> EncoderSupport {
    use reims_vgpu_video::vaapi::{EncoderCapabilities, Entrypoint, Profile as VaProfile};
    EncoderSupport {
        profile,
        capabilities: EncoderCapabilities {
            profile: VaProfile(0),
            entrypoint: Entrypoint(0),
            rt_formats: None,
            rate_control: None,
            packed_headers: None,
            max_ref_frames: None,
            quality_range: Some(7),
            max_width: None,
            max_height: None,
            hevc_features: None,
            hevc_block_sizes: None,
        },
        max_width,
        max_height,
    }
}

/// HEVC's 4:2:2 and 4:4:4 are among the encoders the guest is listed where the driver encodes them
/// and the runtime device's GPU makes an encode session's filler, which repacks their frames
/// (`repacked_profiles`), and left out where the device makes none; the driver's other profiles
/// are listed either way.
#[test]
fn hevcs_422_and_444_are_listed_where_the_gpu_repacks_their_frames() {
    use reims_vgpu_vulkan::core::testkit::FakePlatform;

    use super::super::{DisplayAt, GpuCopier, GpuCopies, GpuFiller, fill, repacked_profiles};

    /// The copies of a device that makes no filler.
    struct NoFiller;
    impl GpuCopies<FakePlatform> for NoFiller {
        fn copier(&self) -> Result<Box<dyn GpuCopier<FakePlatform>>, String> {
            Err("no copier".to_owned())
        }

        fn filler(&self) -> Result<Box<dyn GpuFiller<FakePlatform>>, String> {
            Err("no filler".to_owned())
        }
    }

    let platform = FakePlatform::new();
    let runtime: Arc<dyn reims_vgpu_video::core::runtime::Runtime> = Arc::new(StdRuntime);
    let fills = fill::DeviceFills::<FakePlatform>::new(&platform.device(), &runtime);
    assert!(fills.filler().is_ok(), "the device makes a filler");
    let encoders: Arc<[EncoderSupport]> = vec![
        support(Profile::HevcMain, 4096, 4096),
        support(Profile::HevcMain42210, 4096, 4096),
        support(Profile::HevcMain444, 4096, 4096),
        support(Profile::HevcMain10, 4096, 4096),
    ]
    .into();
    let at = DisplayAt::Node(std::path::Path::new("/dev/dri/renderD128"));
    let profiles =
        |listed: Arc<[EncoderSupport]>| -> Vec<_> { listed.iter().map(|s| s.profile).collect() };
    assert_eq!(
        profiles(repacked_profiles(Arc::clone(&encoders), &fills, &at)),
        [
            Profile::HevcMain,
            Profile::HevcMain42210,
            Profile::HevcMain444,
            Profile::HevcMain10
        ]
    );
    assert_eq!(
        profiles(repacked_profiles(encoders, &NoFiller, &at)),
        [Profile::HevcMain, Profile::HevcMain10]
    );
}

/// The guest's encoder list has one encoder for each codec the driver encodes a profile of, with
/// its profiles in the driver's order and the largest picture any of them takes; `Quality` maps
/// onto the profile's levels as `quality` does, and a constant QP the driver does not take is
/// the codec's default rate. HEVC's takes the guest's plans where the driver codes each of its
/// profiles at a constant QP.
#[test]
fn the_guest_encoders_are_the_drivers_codecs() {
    let supports = [
        support(Profile::H264Main, 4096, 2304),
        support(Profile::H264High, 4096, 4096),
        support(Profile::HevcMain, 8192, 4352),
    ];
    assert_eq!(
        guest_encoders(&supports),
        vec![
            Encoder {
                codec: Codec::H264,
                profiles: vec![Profile::H264Main, Profile::H264High],
                max_width: 4096,
                max_height: 4096,
                takes_plans: false,
            },
            Encoder {
                codec: Codec::Hevc,
                profiles: vec![Profile::HevcMain],
                max_width: 8192,
                max_height: 4352,
                takes_plans: false,
            },
        ]
    );
    for (constant_qp, takes_plans) in [([true; 3], true), ([true, true, false], false)] {
        let profiles = [Profile::H264High, Profile::HevcMain, Profile::HevcMain10];
        let mut supports = profiles.map(|profile| support(profile, 4096, 4096));
        for (support, constant_qp) in supports.iter_mut().zip(constant_qp) {
            support.capabilities.rate_control = constant_qp.then_some(VA_RC_CQP);
        }
        let encoders = guest_encoders(&supports);
        assert!(!encoders[0].takes_plans, "H.264");
        assert_eq!(encoders[1].takes_plans, takes_plans, "HEVC");
    }
    let ranges = vec![GuestProfile {
        profile: Profile::H264High,
        quality_range: Some(7),
        constant_qp: true,
    }];
    let config = |quality| EncoderConfig {
        settings: EncoderSettings::new(Profile::H264High, 64, 48),
        quality,
    };
    assert_eq!(guest_settings(&config(None), &ranges).quality_level, None);
    assert_eq!(
        guest_settings(&config(Some(1.0)), &ranges).quality_level,
        Some(1)
    );
    assert_eq!(
        guest_settings(&config(Some(0.0)), &ranges).quality_level,
        Some(7)
    );
    assert_eq!(
        guest_settings(&config(Some(0.5)), &ranges).quality_level,
        quality_level(50, Some(7))
    );
    // A constant QP is coded where the driver takes one, and is the codec's default rate where
    // it does not.
    let mut constant = config(Some(0.75));
    constant.settings.rate_control = RateControl::ConstantQp {
        intra: 21,
        predicted: 21,
        bidirectional: 21,
    };
    assert_eq!(
        guest_settings(&constant, &ranges).rate_control,
        constant.settings.rate_control
    );
    let no_constant_qp = [GuestProfile {
        constant_qp: false,
        ..ranges[0]
    }];
    assert_eq!(
        guest_settings(&constant, &no_constant_qp).rate_control,
        EncoderSettings::new(Profile::H264High, 64, 48).rate_control
    );
}

/// On the driver, an encoder it does not make fails its frame alone: the next frame, which
/// carries no settings, as the guest sends them once, makes it again, and it and the frame after
/// it are encoded, the first a keyframe with its parameter sets. The test fails the session's
/// first make before it reaches the driver (`MadeEncoder::fail_makes`).
/// Passes with a note where the driver lists no encoder (`listed_encoders`).
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn an_encoder_not_made_is_made_again_at_the_next_frame() {
    let display = display();
    let Some(supports) = listed_encoders(&display, &node()) else {
        return;
    };
    let caps = display.capabilities().unwrap();
    let entries = encode_caps_of(&supports, &caps);
    let entry = entries.first().expect("an encode entry");
    let bit = (0..32)
        .map(|b| 1u32 << b)
        .find(|b| entry.profiles & b != 0)
        .expect("a profile of the entry");
    let s = settings(entry.codec, bit);
    let mut encoder = VaEncoder::<RtPlatform>::new(
        &display,
        entry.codec,
        Arc::clone(&supports),
        entry,
        &encode_caps(entry, &supports),
        Err("the test copies none by the GPU".to_owned()),
    );
    encoder.made.fail_makes = 1;
    for index in 0..3u64 {
        let frame = EncodeFrame {
            settings: (index == 0).then_some(s),
            frame_index: index,
            force_keyframe: false,
            in_place: false,
        };
        let (luma, chroma) = picture(&s, index);
        let row = luma.len() / s.height as usize;
        let source = EncodeSource {
            luma: SourcePlane {
                at: luma.as_ptr(),
                bytes_per_row: row,
                row_bytes: row,
                rows: s.height as usize,
            },
            chroma: SourcePlane {
                at: chroma.as_ptr(),
                bytes_per_row: row,
                row_bytes: row,
                rows: s.height as usize / 2,
            },
            width: s.width,
            height: s.height,
        };
        let mut out = vec![0u8; 1 << 20];
        let encoded = encoder.encode_from_host(&frame, &source, &mut out);
        let what = format!("codec {} profile {bit:#x} frame {index}", entry.codec);
        match (index, encoded) {
            (0, encoded) => assert!(encoded.is_err(), "{what}: {encoded:?}"),
            (1, Ok(encoded)) => {
                assert!(
                    encoded.keyframe && encoded.parameter_sets,
                    "{what}: {encoded:?}"
                );
            }
            (_, Ok(encoded)) => assert!(!encoded.overflow, "{what}: {encoded:?}"),
            (_, Err(error)) => panic!("{what}: {error}"),
        }
    }
}

/// On the driver, an H.264 and an HEVC session whose frame 1 is answered 6 s after its encode
/// began, past the arm's 5 s wait (`DEVICE_WAIT`): that frame fails, and frame 2, sent while the
/// GPU may still have it, fails at once. Frame 3, sent once the GPU is done, is a keyframe with
/// its parameter sets, and frames 4 and 5 P pictures after it, on a context made while the late
/// one is still open, as radeonsi's VCN needs (the VA crate's `encoder`'s docs). The driver's own
/// decoder decodes every frame the guest got.
/// Passes with a note where the driver lists no encoder (`listed_encoders`).
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn a_late_frame_starts_the_session_again_once_the_gpu_is_done() {
    use std::time::Duration;

    use reims_vgpu_video::core::runtime::Runtime as _;
    use reims_vgpu_video::video_delay::{self, Point, Schedule};

    let display = display();
    let Some(supports) = listed_encoders(&display, &node()) else {
        return;
    };
    let caps = display.capabilities().unwrap();
    for entry in &encode_caps_of(&supports, &caps) {
        let bit = (0..32)
            .map(|b| 1u32 << b)
            .find(|b| entry.profiles & b != 0)
            .expect("a profile of the entry");
        let s = settings(entry.codec, bit);
        let mut encoder = VaEncoder::<RtPlatform>::new(
            &display,
            entry.codec,
            Arc::clone(&supports),
            entry,
            &encode_caps(entry, &supports),
            Err("the test copies none by the GPU".to_owned()),
        );
        let delays = video_delay::install(Schedule::new(), Arc::new(StdRuntime));
        let mut units = Vec::new();
        for index in 0..6u64 {
            if index == 3 {
                // Frame 1's encode is answered about 1 s after its frame failed.
                std::thread::sleep(Duration::from_secs(2));
            }
            if index == 1 {
                delays.delay_next(Point::EncodeWait, Duration::from_secs(6));
            }
            let frame = EncodeFrame {
                settings: (index == 0).then_some(s),
                frame_index: index,
                force_keyframe: false,
                in_place: false,
            };
            let (luma, chroma) = picture(&s, index);
            let row = luma.len() / s.height as usize;
            let plane = |bytes: &[u8], rows| SourcePlane {
                at: bytes.as_ptr(),
                bytes_per_row: row,
                row_bytes: row,
                rows,
            };
            let source = EncodeSource {
                luma: plane(&luma, s.height as usize),
                chroma: plane(&chroma, s.height as usize / 2),
                width: s.width,
                height: s.height,
            };
            let mut out = vec![0u8; 1 << 20];
            let start = StdRuntime.now();
            let encoded = encoder.encode_from_host(&frame, &source, &mut out);
            let took = StdRuntime.elapsed_since(start);
            let what = format!(
                "codec {} profile {bit:#x} frame {index}, in {took:?}: {encoded:?}",
                entry.codec
            );
            if matches!(index, 1 | 2) {
                assert!(encoded.is_err(), "{what}");
                assert_eq!(took.as_secs() >= 4, index == 1, "{what}");
                continue;
            }
            let Ok(encoded) = encoded else {
                panic!("{what}");
            };
            let key = matches!(index, 0 | 3);
            assert_eq!(
                (encoded.keyframe, encoded.parameter_sets, encoded.overflow),
                (key, key, false),
                "{what}"
            );
            out.truncate(encoded.size as usize);
            units.push(out);
        }
        let mut decoded = 0;
        if entry.codec == RGFX_VIDEO_CODEC_H264 {
            let mut decoder = H264Decoder::new_annex_b(&display);
            for (id, au) in units.iter().enumerate() {
                decoded += decoder.decode(au, id as u64).unwrap().len();
            }
            decoded += decoder.flush().unwrap().len();
        } else {
            let mut decoder = HevcDecoder::new_annex_b(&display);
            for (id, au) in units.iter().enumerate() {
                decoded += decoder.decode(au, id as u64).unwrap().len();
            }
            decoded += decoder.flush().unwrap().len();
        }
        assert_eq!(decoded, 4, "codec {} profile {bit:#x}", entry.codec);
    }
}

/// An encode's settings are held to their profile's own config's rate controls, not the
/// entry's, which lists those of any of the codec's configs: on a driver whose H.264 High config
/// lists CQP, CBR and VBR and whose Main config lists CQP alone, CBR and VBR are refused for Main
/// as they are checked, and taken for High; a rate held to a hard limit is taken for Main, whose
/// constant QP the VA crate's own rate control picks; and a config that lists no rate control
/// takes none.
#[test]
fn a_rate_control_is_held_to_its_profiles_own_config() {
    let with = |profile, rate_control| {
        let mut s = support(profile, 4096, 4096);
        s.capabilities.rate_control = rate_control;
        s
    };
    let supports = [
        with(Profile::H264High, Some(VA_RC_CQP | VA_RC_CBR | VA_RC_VBR)),
        with(Profile::H264Main, Some(VA_RC_CQP)),
        with(Profile::H264ConstrainedBaseline, None),
    ];
    let asked = |rate_control, flags| RgfxVideoEncodeSettings {
        rate_control,
        flags,
        ..settings(RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_MAIN)
    };
    let takes = |profile, rate_control, flags| {
        profile_takes_rate(&supports, profile, &asked(rate_control, flags)).is_ok()
    };
    for rate in [
        RGFX_VIDEO_RATE_CQP,
        RGFX_VIDEO_RATE_CBR,
        RGFX_VIDEO_RATE_VBR,
    ] {
        assert!(
            takes(Profile::H264High, rate, 0),
            "High, rate control {rate}"
        );
    }
    assert!(takes(Profile::H264Main, RGFX_VIDEO_RATE_CQP, 0));
    for rate in [RGFX_VIDEO_RATE_CBR, RGFX_VIDEO_RATE_VBR] {
        assert!(
            !takes(Profile::H264Main, rate, 0),
            "Main, rate control {rate}"
        );
        assert!(
            takes(Profile::H264Main, rate, RGFX_VIDEO_ENCODE_HARD_LIMIT),
            "Main, rate control {rate} held to a hard limit"
        );
    }
    for rate in [RGFX_VIDEO_RATE_CQP, RGFX_VIDEO_RATE_CBR] {
        for flags in [0, RGFX_VIDEO_ENCODE_HARD_LIMIT] {
            assert!(
                !takes(Profile::H264ConstrainedBaseline, rate, flags),
                "Constrained Baseline, rate control {rate}, flags {flags:#x}"
            );
        }
    }
}
