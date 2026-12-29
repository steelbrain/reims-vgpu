use super::*;
use crate::graphics::video_choice::tested_gpu::Arm;
use reims_vgpu_graphics::wire::{
    RGFX_VIDEO_FORMAT_NV12, RGFX_VIDEO_FORMAT_P010, RGFX_VIDEO_H264_BASELINE, RGFX_VIDEO_H264_HIGH,
    RGFX_VIDEO_H264_MAIN, RGFX_VIDEO_HEVC_MAIN, RGFX_VIDEO_VP9_PROFILE_0, RGFX_VIDEO_VP9_PROFILE_2,
};
use reims_vgpu_video::vaapi::{Fourcc, ImportWrite, SurfaceCapabilities, TargetFormat};
use reims_vgpu_video_conformance::marks::{Ended, Marks};

/// A VLD config of `profile`, decoding `rt_formats`, up to `max` with surfaces from `min`.
fn config(
    profile: Profile,
    rt_formats: u32,
    max: (u32, u32),
    min: Option<(u32, u32)>,
) -> ConfigCapabilities {
    ConfigCapabilities {
        profile,
        entrypoint: Entrypoint::VLD,
        rt_formats: Some(rt_formats),
        max_width: Some(max.0),
        max_height: Some(max.1),
        dec_slice_mode: None,
        rate_control: None,
        packed_headers: None,
        max_ref_frames: None,
        max_slices: None,
        surfaces: Ok(SurfaceCapabilities {
            min_width: min.map(|m| m.0),
            min_height: min.map(|m| m.1),
            ..SurfaceCapabilities::default()
        }),
    }
}

fn driver(configs: Vec<ConfigCapabilities>) -> Capabilities {
    Capabilities {
        vendor: "a stand-in".to_owned(),
        api_version: (1, 22),
        configs,
        image_formats: Vec::new(),
    }
}

/// The caps are the driver's answers: each profile it lists, at the least of their sizes, the
/// codecs' top levels and VA's picture-structure bounds, any bitstream place
#[test]
fn the_caps_are_the_driver_s_answers() {
    let caps = caps_of(&driver(vec![
        config(Profile::H264_MAIN, RT_YUV420, (4096, 4096), Some((64, 64))),
        config(Profile::H264_HIGH, RT_YUV420, (4096, 2304), None),
        config(
            Profile::HEVC_MAIN,
            RT_YUV420,
            (8192, 8192),
            Some((128, 128)),
        ),
        config(
            Profile::HEVC_MAIN10,
            RT_YUV420 | RT_YUV420_10,
            (8192, 4352),
            None,
        ),
    ]));
    assert_eq!(caps.len(), 2);
    let h264 = caps[0];
    assert_eq!(
        (h264.codec, h264.direction),
        (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_DECODE)
    );
    assert_eq!(
        h264.profiles,
        RGFX_VIDEO_H264_BASELINE | RGFX_VIDEO_H264_MAIN | RGFX_VIDEO_H264_HIGH
    );
    assert_eq!((h264.min_size, h264.max_size), ([64, 64], [4096, 2304]));
    assert_eq!(
        (h264.max_level, h264.max_dpb_pictures, h264.max_references),
        (62, 17, 16)
    );
    assert_eq!(
        (h264.formats, h264.bitstream_alignment),
        (RGFX_VIDEO_FORMAT_NV12, 1)
    );
    let hevc = caps[1];
    assert_eq!(hevc.codec, RGFX_VIDEO_CODEC_HEVC);
    assert_eq!(
        hevc.profiles,
        RGFX_VIDEO_HEVC_MAIN | RGFX_VIDEO_HEVC_MAIN_10
    );
    assert_eq!(
        hevc.formats,
        RGFX_VIDEO_FORMAT_NV12 | RGFX_VIDEO_FORMAT_P010
    );
    assert_eq!((hevc.min_size, hevc.max_size), ([128, 128], [8192, 4352]));
    assert_eq!(
        (hevc.max_level, hevc.max_dpb_pictures, hevc.max_references),
        (186, 16, 8)
    );
}

/// VP9's entry, for VideoToolbox's paravirtual decoders, is profile 0 where its config decodes
/// 8-bit 4:2:0 and profile 2 where its config decodes 10-bit, each into its format, at the least
/// of their sizes held to the codec crate's bound, VP9's top level, and the eight slots and the
/// frame; a profile 2 config of 8-bit surfaces alone gives no profile 2
#[test]
fn vp9_s_caps_are_its_profiles_configs_within_the_codec_s_bound() {
    let caps = caps_of(&driver(vec![
        config(Profile::VP9_PROFILE0, RT_YUV420, (16384, 16384), None),
        config(Profile::VP9_PROFILE2, RT_YUV420_10, (32768, 16384), None),
    ]));
    assert_eq!(caps.len(), 1);
    let vp9 = caps[0];
    assert_eq!(
        (vp9.codec, vp9.direction),
        (RGFX_VIDEO_CODEC_VP9, RGFX_VIDEO_DECODE)
    );
    assert_eq!(
        vp9.profiles,
        RGFX_VIDEO_VP9_PROFILE_0 | RGFX_VIDEO_VP9_PROFILE_2
    );
    assert_eq!(vp9.formats, RGFX_VIDEO_FORMAT_NV12 | RGFX_VIDEO_FORMAT_P010);
    assert_eq!(vp9.max_size, [16384, 16384]);
    assert_eq!(
        (vp9.max_level, vp9.max_dpb_pictures, vp9.max_references),
        (62, 9, 3)
    );
    let eight_bit_only = caps_of(&driver(vec![
        config(Profile::VP9_PROFILE0, RT_YUV420, (8192, 8192), None),
        config(Profile::VP9_PROFILE2, RT_YUV420, (8192, 8192), None),
    ]));
    assert_eq!(eight_bit_only[0].profiles, RGFX_VIDEO_VP9_PROFILE_0);
    assert_eq!(eight_bit_only[0].formats, RGFX_VIDEO_FORMAT_NV12);
    assert!(
        caps_of(&driver(vec![config(
            Profile::VP9_PROFILE2,
            RT_YUV420,
            (8192, 8192),
            None
        )]))
        .is_empty()
    );
}

/// H.264's largest size keeps its pictures to `H264_MAX_MACROBLOCKS`: radeonsi's 4096x4096, which
/// it decodes nothing at (bugs.md, U28), and iHD's 8192x8192, whose pictures past 4096 wide it
/// refuses, are both answered 4096x4080, which holds 3840x2160 and 4096x2160; sizes within the
/// bound are the driver's
#[test]
fn h264_s_largest_size_stays_under_the_macroblocks_the_drivers_decode() {
    let largest = |max| {
        caps_of(&driver(vec![config(
            Profile::H264_HIGH,
            RT_YUV420,
            max,
            None,
        )]))[0]
            .max_size
    };
    assert_eq!(largest((4096, 4096)), [4096, 4080]);
    assert_eq!(largest((8192, 8192)), [4096, 4080]);
    assert_eq!(largest((4096, 2304)), [4096, 2304]);
    assert_eq!(largest((4080, 4096)), [4080, 4096]);
    for max in [(4096, 4096), (8192, 8192)] {
        let [width, height] = largest(max);
        assert!((width / 16) * (height / 16) <= H264_MAX_MACROBLOCKS);
        for (w, h) in [(3840, 2160), (4096, 2160)] {
            assert!(w <= width && h <= height, "{w}x{h} within {width}x{height}");
        }
    }
}

/// A profile whose config decodes no format of its own is left out, and a codec of none goes
/// unanswered: Main 10 that decodes only 8-bit, Baseline on ConstrainedBaseline alone
#[test]
fn a_profile_whose_config_decodes_none_of_its_formats_is_left_out() {
    let caps = caps_of(&driver(vec![
        config(
            Profile::H264_CONSTRAINED_BASELINE,
            RT_YUV420,
            (1920, 1088),
            None,
        ),
        config(Profile::HEVC_MAIN10, RT_YUV420, (8192, 8192), None),
    ]));
    assert_eq!(caps.len(), 1);
    assert_eq!(caps[0].profiles, RGFX_VIDEO_H264_BASELINE);
    assert_eq!(caps[0].min_size, [MIN_SIZE; 2]);
    assert!(caps_of(&driver(Vec::new())).is_empty());
}

/// An HEVC range extensions stream decodes where the driver's decoder of its chroma format and
/// depth writes that decoder's surfaces of the stream's render targets at its size, as iHD's
/// answers on an Iris Xe (Main 4:4:4's AYUV and XYUV, Main 12's P012 and P016 of 4:2:0 render
/// targets at 8, 10 and 12 bits, Main 4:2:2 10's YUY2 and Y210 of 4:2:2 and 4:2:2 10-bit render
/// targets, Main 4:4:4 12's Y412, each up to 16384x16384; potluck jobs 77223 and
/// 78771): a 4:2:0 stream of 8 or 10 bits on Main 12's P012 there, its NV12 or P010 not
/// listed. It is declined, naming why, everywhere else
#[test]
fn an_hevc_range_extensions_stream_decodes_on_its_profiles_decoder_of_its_surfaces_alone() {
    use reims_vgpu_video::paravirt::Codec as StreamCodec;
    let stream = |chroma_format_idc: u8, luma_bits: u8, width: u32, height: u32| Stream {
        codec: StreamCodec::Hevc,
        profile: 4,
        chroma_format_idc,
        luma_bits,
        chroma_bits: luma_bits,
        width,
        height,
        range_extensions: true,
    };
    let named = |name: &[u8; 4]| Fourcc(u32::from_le_bytes(*name));
    let iris = |profile, pixel_formats: Vec<Fourcc>, rt_formats: u32| {
        let mut config = config(profile, rt_formats, (16384, 16384), Some((16, 16)));
        if let Ok(surfaces) = config.surfaces.as_mut() {
            surfaces.pixel_formats = pixel_formats;
        }
        config
    };
    let configs = [
        iris(
            Profile::HEVC_MAIN444,
            vec![named(b"AYUV"), Fourcc::XYUV],
            0x0000_000f,
        ),
        iris(
            Profile::HEVC_MAIN12,
            vec![Fourcc::P012, named(b"P016")],
            0x0000_1111,
        ),
        iris(
            Profile::HEVC_MAIN422_10,
            vec![Fourcc::YUY2, Fourcc::Y210],
            0x0000_0202,
        ),
        iris(Profile::HEVC_MAIN444_12, vec![Fourcc::Y412], 0x0000_4000),
    ];
    for taken in [
        stream(3, 8, 1920, 1080),
        stream(3, 8, 16384, 16),
        stream(1, 12, 1920, 1080),
        stream(1, 10, 1920, 1080),
        stream(1, 8, 1366, 766),
        stream(2, 8, 1920, 1080),
        stream(2, 10, 1920, 1080),
        stream(3, 12, 1920, 1080),
    ] {
        assert_eq!(
            declines_range_extensions(&configs, &taken),
            None,
            "{taken:?}"
        );
    }
    let declined = [
        (
            stream(3, 10, 1920, 1080),
            "VA-API: the driver has no HEVCMain444_10 decoder",
        ),
        (
            stream(3, 14, 1920, 1080),
            "VA-API decodes HEVC's range extensions of 4:2:0, 4:2:2 and 4:4:4 at 8, 10 and 12 \
             bits, not chroma_format_idc 3 at 14",
        ),
        (
            stream(3, 8, 16400, 1080),
            "VA-API decodes HEVCMain444 up to 16384x16384, not 16400x1080",
        ),
        (
            stream(2, 8, 8, 8),
            "VA-API decodes HEVCMain422_10 from 16x16, not 8x8",
        ),
    ];
    for (stream, why) in declined {
        assert_eq!(
            declines_range_extensions(&configs, &stream).as_deref(),
            Some(why)
        );
    }
    let packed_alone = [iris(
        Profile::HEVC_MAIN444,
        vec![named(b"AYUV")],
        0x0000_000f,
    )];
    assert_eq!(
        declines_range_extensions(&packed_alone, &stream(3, 8, 1920, 1080)).as_deref(),
        Some("VA-API's HEVCMain444 decoder writes [AYUV], not XYUV")
    );
    let p016_alone = [iris(
        Profile::HEVC_MAIN12,
        vec![named(b"P016")],
        0x0000_1111,
    )];
    assert_eq!(
        declines_range_extensions(&p016_alone, &stream(1, 10, 1920, 1080)).as_deref(),
        Some(
            "VA-API's HEVCMain12 decoder writes [P016], not P010; VA-API's HEVCMain12 decoder \
             writes [P016], not P012"
        )
    );
    let twelve_alone = [iris(Profile::HEVC_MAIN12, vec![Fourcc::P012], 0x0000_1000)];
    assert_eq!(
        declines_range_extensions(&twelve_alone, &stream(1, 8, 1920, 1080)),
        None
    );
    let no_4_4_4 = [iris(Profile::HEVC_MAIN444, vec![Fourcc::XYUV], RT_YUV420)];
    assert_eq!(
        declines_range_extensions(&no_4_4_4, &stream(3, 8, 1920, 1080)).as_deref(),
        Some("VA-API: the driver's HEVCMain444 decoder has no YUV444 render targets")
    );
}

/// An x86-64 guest is told of Main 10's sizes in its HEVC decode entry alone, and the driver is
/// checked for no other entry; an arm64 guest's stream is declined where it is one of Main 10 of
/// a size the driver decodes wrong, naming why, and no other stream is asked about.
#[test]
fn a_driver_that_decodes_some_main_10_sizes_wrong_is_told_of_to_either_guest() {
    use reims_vgpu_video::paravirt::Codec as StreamCodec;
    let entry = |codec, direction, profiles| RgfxVideoCodecCaps {
        codec,
        direction,
        profiles,
        ..RgfxVideoCodecCaps::default()
    };
    let both = RGFX_VIDEO_HEVC_MAIN | RGFX_VIDEO_HEVC_MAIN_10;
    let main10 = entry(RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_DECODE, both);
    assert_eq!(
        main10_flags(&main10, || false),
        RGFX_VIDEO_DECODE_CAP_MAIN10_EVEN_SIDE
    );
    assert_eq!(main10_flags(&main10, || true), 0);
    for other in [
        entry(
            RGFX_VIDEO_CODEC_HEVC,
            RGFX_VIDEO_DECODE,
            RGFX_VIDEO_HEVC_MAIN,
        ),
        entry(RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_ENCODE, both),
        entry(RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_DECODE, both),
    ] {
        assert_eq!(main10_flags(&other, || unreachable!("checked")), 0);
    }

    let stream = |luma_bits, range_extensions| Stream {
        codec: StreamCodec::Hevc,
        profile: 2,
        chroma_format_idc: 1,
        luma_bits,
        chroma_bits: luma_bits,
        width: 720,
        height: 400,
        range_extensions,
    };
    let wrong = |(width, height)| Some(format!("wrong at {width}x{height}"));
    assert_eq!(
        declines_main10(RGFX_VIDEO_CODEC_HEVC, &stream(10, false), wrong).as_deref(),
        Some("VA-API: wrong at 720x400")
    );
    assert_eq!(
        declines_main10(RGFX_VIDEO_CODEC_HEVC, &stream(10, false), |_| None),
        None
    );
    for (codec, stream) in [
        (RGFX_VIDEO_CODEC_HEVC, stream(8, false)),
        (RGFX_VIDEO_CODEC_HEVC, stream(10, true)),
        (RGFX_VIDEO_CODEC_H264, stream(10, false)),
    ] {
        assert_eq!(declines_main10(codec, &stream, wrong), None);
    }
}

/// A VP9 stream past profile 0 and profile 2 at 10 bits decodes where the driver's decoder of its
/// profile makes the render targets and surfaces of its chroma format and depth, as the Iris Xe's
/// iHD lists them for 4:4:4 and 12-bit 4:2:0 (potluck jobs 77550 and 77586); a
/// 4:2:2 one, whose surfaces iHD does not list, and the rest on a driver that lists profiles 0 and
/// 2 at 10 bits alone, as radeonsi does, are declined by the driver's own answers, naming why.
#[test]
fn a_vp9_stream_of_profiles_1_and_3_decodes_where_the_driver_lists_its_decoder() {
    use reims_vgpu_video::paravirt::Codec as StreamCodec;
    let stream = |profile: u8, chroma_format_idc: u8, luma_bits: u8| Stream {
        codec: StreamCodec::Vp9,
        profile,
        chroma_format_idc,
        luma_bits,
        chroma_bits: luma_bits,
        width: 1920,
        height: 1080,
        range_extensions: false,
    };
    let with = |profile, pixel_formats: Vec<Fourcc>, rt_formats: u32| {
        let mut config = config(profile, rt_formats, (16384, 16384), Some((16, 16)));
        if let Ok(surfaces) = config.surfaces.as_mut() {
            surfaces.pixel_formats = pixel_formats;
        }
        config
    };
    let fourcc = |name: &[u8; 4]| Fourcc(u32::from_le_bytes(*name));
    let iris = [
        with(
            Profile::VP9_PROFILE1,
            vec![fourcc(b"AYUV"), Fourcc::XYUV],
            0x0000_0006,
        ),
        with(
            Profile::VP9_PROFILE2,
            vec![fourcc(b"P010"), Fourcc::P012, fourcc(b"P016")],
            0x0000_1100,
        ),
        with(
            Profile::VP9_PROFILE3,
            vec![Fourcc::Y410, Fourcc::Y412, fourcc(b"Y416")],
            0x0000_6600,
        ),
    ];
    for (profile, chroma, bits) in [(1, 3, 8), (2, 1, 12), (3, 3, 10), (3, 3, 12)] {
        let taken = stream(profile, chroma, bits);
        assert_eq!(declines_vp9_formats(&iris, &taken), None, "{taken:?}");
    }
    for (taken, why) in [
        (
            stream(1, 2, 8),
            "VA-API's VP9Profile1 decoder writes [AYUV, XYUV], not YUY2",
        ),
        (
            stream(3, 2, 10),
            "VA-API's VP9Profile3 decoder writes [Y410, Y412, Y416], not Y210",
        ),
        (
            stream(3, 2, 12),
            "VA-API's VP9Profile3 decoder writes [Y410, Y412, Y416], not Y212",
        ),
    ] {
        assert_eq!(
            declines_vp9_formats(&iris, &taken).as_deref(),
            Some(why),
            "{taken:?}"
        );
    }
    let radeonsi = [
        with(Profile::VP9_PROFILE0, vec![Fourcc::NV12], RT_YUV420),
        with(Profile::VP9_PROFILE2, vec![], RT_YUV420_10),
    ];
    for (taken, why) in [
        (
            stream(1, 3, 8),
            "VA-API: the driver has no VP9Profile1 decoder",
        ),
        (
            stream(3, 2, 10),
            "VA-API: the driver has no VP9Profile3 decoder",
        ),
        (
            stream(2, 1, 12),
            "VA-API: the driver's VP9Profile2 decoder has no YUV420_12 render targets",
        ),
        (
            stream(1, 0, 8),
            "VA-API decodes VP9 at 4:2:0, 4:2:2 and 4:4:4, not chroma_format_idc 0",
        ),
    ] {
        assert_eq!(
            declines_vp9_formats(&radeonsi, &taken).as_deref(),
            Some(why),
            "{taken:?}"
        );
    }
    // A decoder that lists 4:2:2's surfaces takes a 4:2:2 stream, and one that lists the render
    // targets but not the surfaces a stream lands from declines it.
    let yuy2_alone = [with(Profile::VP9_PROFILE1, vec![Fourcc::YUY2], 0x0000_0006)];
    assert_eq!(declines_vp9_formats(&yuy2_alone, &stream(1, 2, 8)), None);
    assert_eq!(
        declines_vp9_formats(&yuy2_alone, &stream(1, 3, 8)).as_deref(),
        Some("VA-API's VP9Profile1 decoder writes [YUY2], not XYUV")
    );
}

/// A 4:2:0 stream of H.264, or of HEVC's Main or Main 10, is declined at its session's start
/// where the driver's decoder of it, the first of its profiles the driver lists with its render
/// targets, leaves its size out (from the least its surfaces list, none where they list none, up
/// to the least of the largest its config and its surfaces list, and H.264's 65,535 blocks), or
/// where the driver lists none, naming why; and taken within them
#[test]
fn a_4_2_0_stream_outside_the_drivers_sizes_is_declined_at_its_start() {
    use reims_vgpu_video::paravirt::Codec as StreamCodec;
    let (h264, hevc) = (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_CODEC_HEVC);
    // The device's codec and a 4:2:0 stream of it, of H.264's `profile_idc` or at HEVC's depth.
    let stream = |codec: u32, profile_or_bits: u8, width: u32, height: u32| {
        let (of, profile, bits) = if codec == h264 {
            (StreamCodec::H264, profile_or_bits, 8)
        } else {
            (
                StreamCodec::Hevc,
                1 + u8::from(profile_or_bits == 10),
                profile_or_bits,
            )
        };
        let stream = Stream {
            codec: of,
            profile,
            chroma_format_idc: 1,
            luma_bits: bits,
            chroma_bits: bits,
            width,
            height,
            range_extensions: false,
        };
        (codec, stream)
    };
    let configs = [
        config(Profile::H264_MAIN, RT_YUV420, (4096, 4096), Some((64, 64))),
        config(Profile::H264_HIGH, RT_YUV420, (4096, 2304), None),
        config(
            Profile::HEVC_MAIN,
            RT_YUV420,
            (8192, 8192),
            Some((128, 128)),
        ),
        config(
            Profile::HEVC_MAIN10,
            RT_YUV420 | RT_YUV420_10,
            (8192, 4352),
            None,
        ),
    ];
    for (codec, taken) in [
        stream(h264, 77, 64, 64),
        stream(h264, 77, 4096, 4080),
        stream(h264, 66, 64, 64),
        stream(h264, 100, 16, 16),
        stream(h264, 100, 3840, 2160),
        stream(hevc, 8, 128, 128),
        stream(hevc, 8, 8192, 8192),
        stream(hevc, 10, 8, 8),
        stream(hevc, 10, 8192, 4352),
    ] {
        assert_eq!(declines(&configs, codec, &taken), None, "{taken:?}");
    }
    for ((codec, declined), why) in [
        (
            stream(h264, 77, 48, 64),
            "VA-API decodes H264Main from 64x64, not 48x64",
        ),
        (
            stream(h264, 66, 64, 48),
            "VA-API decodes H264Main from 64x64, not 64x48",
        ),
        (
            stream(h264, 77, 4096, 4096),
            "VA-API decodes H264Main up to 4096x4096 (65535 macroblocks), not 4096x4096",
        ),
        (
            stream(h264, 100, 4096, 2320),
            "VA-API decodes H264High up to 4096x2304 (65535 macroblocks), not 4096x2320",
        ),
        (
            stream(hevc, 8, 120, 128),
            "VA-API decodes HEVCMain from 128x128, not 120x128",
        ),
        (
            stream(hevc, 8, 8200, 128),
            "VA-API decodes HEVCMain up to 8192x8192, not 8200x128",
        ),
        (
            stream(hevc, 10, 1920, 4360),
            "VA-API decodes HEVCMain10 up to 8192x4352, not 1920x4360",
        ),
    ] {
        assert_eq!(declines(&configs, codec, &declined).as_deref(), Some(why));
    }
    let eight_bits_alone = [
        config(Profile::H264_HIGH, RT_YUV420, (4096, 2304), None),
        config(Profile::HEVC_MAIN10, RT_YUV420, (8192, 4352), None),
    ];
    let (codec, ten_bits) = stream(hevc, 10, 1920, 1080);
    assert_eq!(
        declines(&eight_bits_alone, codec, &ten_bits).as_deref(),
        Some("VA-API: the driver has no HEVCMain10 decoder of YUV420_10 render targets")
    );
    // iHD's H.264 config lists 8192x8192, and its surfaces 4096x4096.
    let mut ihd = config(Profile::H264_HIGH, RT_YUV420, (8192, 8192), Some((16, 16)));
    if let Ok(surfaces) = ihd.surfaces.as_mut() {
        (surfaces.max_width, surfaces.max_height) = (Some(4096), Some(4096));
    }
    let (codec, wide) = stream(h264, 100, 4112, 2160);
    assert_eq!(
        declines(std::slice::from_ref(&ihd), codec, &wide).as_deref(),
        Some("VA-API decodes H264High up to 4096x4096 (65535 macroblocks), not 4112x2160")
    );
    let (codec, uhd) = stream(h264, 100, 4096, 2160);
    assert_eq!(declines(std::slice::from_ref(&ihd), codec, &uhd), None);
    let (codec, baseline) = stream(h264, 66, 1920, 1088);
    assert_eq!(declines(&eight_bits_alone, codec, &baseline), None);
    let (codec, main) = stream(h264, 77, 1920, 1088);
    assert_eq!(declines(&eight_bits_alone, codec, &main), None);
    assert_eq!(
        declines(&[], codec, &main).as_deref(),
        Some("VA-API: the driver has no H264Main or H264High decoder of YUV420 render targets")
    );
}

fn place(
    offset: u64,
    bytes_per_row: u64,
    row_bytes: u64,
    width: u64,
    height: u64,
    rows: u64,
) -> Place {
    Place {
        offset,
        bytes_per_row,
        row_bytes,
        width,
        height,
        rows_held: rows,
    }
}

/// A coded picture decodes straight into planes that hold its rows and that it covers: a 1080p
/// stream's 1920x1088 picture into 1080p planes holding 1088 rows; not a 720p stream's, short of
/// them, which decodes elsewhere and lands with zeros past it, nor one the planes hold too few
/// rows or bytes of.
#[test]
fn a_coded_picture_decodes_into_planes_it_covers_alone() {
    let room = |row_bytes, height| Room {
        bytes_per_row: 2048,
        row_bytes,
        height,
    };
    let planes = [(room(1920, 1080), 1088), (room(1920, 540), 544)];
    assert_eq!(takes_coded(planes, (1920, 1088), 1), Ok(()));
    assert_eq!(takes_coded(planes, (1920, 1080), 1), Ok(()));
    let short = takes_coded(planes, (1280, 720), 1).unwrap_err();
    assert!(short.contains("short of plane 0"), "{short}");
    let low = takes_coded(planes, (1920, 1064), 1).unwrap_err();
    assert!(low.contains("short of plane 0"), "{low}");
    let held = takes_coded(planes, (1920, 1096), 1).unwrap_err();
    assert!(held.contains("holds 1088 rows"), "{held}");
    // 10-bit samples: a row of twice the bytes, past the pitch.
    let wide = takes_coded(planes, (1920, 1088), 2).unwrap_err();
    assert!(wide.contains("of 2048 bytes"), "{wide}");
    // The chroma's rows alone short: an odd crop's half row.
    let chroma = [(room(1920, 1080), 1088), (room(1920, 541), 544)];
    let half = takes_coded(chroma, (1920, 1080), 1).unwrap_err();
    assert!(half.contains("short of plane 1"), "{half}");
}

/// A frame lands in place at the planes' own rows and starts, its crop's width and height each
/// rounded up to even as far as the planes hold them, `420v` or `x420` by its depth
#[test]
fn an_in_place_layout_holds_the_crop_s_even_rows_and_columns() {
    // 1080p NV12 in a surface holding the coded 1088 rows (544 chroma), rows of 2048.
    let luma = place(4096, 2048, 1920, 1920, 1080, 1088);
    let chroma = place(4096 + 2048 * 1088, 2048, 1920, 960, 540, 544);
    let layout = in_place_layout(luma, chroma, 8).unwrap();
    assert_eq!(layout.pixel_format, FourCc::new(*b"420v"));
    assert_eq!((layout.width, layout.height), (1920, 1080));
    assert_eq!(
        (layout.planes[0].offset, layout.planes[0].bytes_per_row),
        (4096, 2048)
    );
    assert_eq!(layout.planes[1].offset, 4096 + 2048 * 1088);
    assert_eq!(
        (layout.planes[1].width, layout.planes[1].height),
        (960, 540)
    );
    // 641x361 P010 in planes holding its even 642 columns and 362 rows.
    let luma = place(0, 1536, 1284, 641, 361, 362);
    let chroma = place(1536 * 362, 1536, 1284, 321, 181, 181);
    let layout = in_place_layout(luma, chroma, 10).unwrap();
    assert_eq!(layout.pixel_format, FourCc::new(*b"x420"));
    assert_eq!((layout.width, layout.height), (642, 362));
    // The same crop in planes of its odd size alone: as much as they hold.
    let luma = place(0, 1536, 1282, 641, 361, 361);
    let chroma = place(1536 * 361, 1536, 1284, 321, 181, 181);
    let layout = in_place_layout(luma, chroma, 10).unwrap();
    assert_eq!((layout.width, layout.height), (640, 361));
    assert!(in_place_layout(luma, chroma, 12).is_err());
}

/// A 1080x1920 picture's surface, whose rows of 1080 bytes a driver may write out to 1088, is
/// lent to it only where its memory holds each plane's last row to its pitch. One that ends
/// inside the last row's padding is refused, and so the picture lands by the CPU's copy, which
/// writes the row's 1080 bytes alone. A guest's memory of the same layout keeps its padding.
#[test]
fn an_upright_surface_is_lent_to_the_driver_only_where_it_holds_its_last_rows_padding() {
    struct Bytes(MemoryLife, usize);
    impl DeviceMemory for Bytes {
        fn identity(&self) -> MemoryIdentity {
            self.0.identity()
        }
        fn length(&self) -> usize {
            self.1
        }

        fn pinnable_view(&self) -> Result<HostView, SurfaceError> {
            self.host_view()
        }
    }
    const PITCH: u64 = 1280;
    let place = |offset, width, height| Place {
        offset,
        bytes_per_row: PITCH,
        row_bytes: 1080,
        width,
        height,
        rows_held: height,
    };
    let luma = place(0, 1080, 1920);
    let layout = in_place_layout(luma, place(PITCH * 1920, 540, 960), 8).expect("a layout");
    let whole = usize_of(PITCH * (1920 + 960));

    let memory = Bytes(MemoryLife::new(), whole);
    let of_ours = lent_to_the_driver(&layout, &memory, true).expect("a target");
    assert!(of_ours.padding_unobserved());
    let of_the_guests = lent_to_the_driver(&layout, &memory, false).expect("a target");
    assert!(!of_the_guests.padding_unobserved());

    // Its last row's samples lie in it, and all but the last byte of what follows them.
    for length in [whole - usize_of(PITCH) + 1080, whole - 1] {
        let short = Bytes(MemoryLife::new(), length);
        let refused = lent_to_the_driver(&layout, &short, true).expect_err("no target");
        assert!(refused.contains("past the surface's"), "{refused}");
    }
}

/// A picture whose crop fills its planes lands in place with the coded rows the planes hold
/// below the crop too ([`Place::coded`]): 1080p NV12 in a surface holding the coded 1088 rows
/// (544 chroma) is laid out 1088 rows tall, which the video processing writes as far as the
/// decoded picture holds them, as a Mac's decoder writes its coded picture into its surface;
/// planes that hold no more rows than the crop's are laid out as without it: the crop's even
/// width and height within the rows and columns they hold.
#[test]
fn a_coded_layout_holds_the_rows_the_planes_hold_below_the_crop() {
    let luma = place(4096, 2048, 1920, 1920, 1080, 1088);
    let chroma = place(4096 + 2048 * 1088, 2048, 1920, 960, 540, 544);
    let layout = in_place_layout(luma.coded(), chroma.coded(), 8).unwrap();
    assert_eq!((layout.width, layout.height), (1920, 1088));
    assert_eq!(
        (layout.planes[0].height, layout.planes[1].height),
        (1088, 544)
    );
    let luma = place(0, 1536, 1284, 641, 361, 361);
    let chroma = place(1536 * 361, 1536, 1284, 321, 181, 181);
    let layout = in_place_layout(luma.coded(), chroma.coded(), 10).unwrap();
    assert_eq!((layout.width, layout.height), (642, 361));
    let crop = in_place_layout(luma, chroma, 10).unwrap();
    assert_eq!((crop.width, crop.height), (layout.width, layout.height));
}

/// A session counts each picture it asked a cache for by its role, and those decoded there, in the
/// line it logs at its end, and logs none where it asked a cache for no picture.
#[test]
fn pictures_asked_a_cache_for_are_counted_by_role() {
    use PictureRole::{NonReference, Reference};

    let roles = RoleCounts::default();
    assert_eq!(roles.line(), None);
    for (role, decoded) in [(Reference, true), (NonReference, false), (Reference, false)] {
        roles.count(role, decoded);
    }
    let line = roles.line().expect("a line");
    assert!(
        line.ends_with(
            "2 references, 1 decoded into them, and 1 non-references, 0 decoded into them"
        ),
        "{line}"
    );
}

/// The device's caches are made dma-bufs for a driver whose check of decodes into targets passed a
/// codec and format, whose pictures are then decoded into them, and for one whose decodes passed
/// none where its import check passed a format, whose video processing then writes each picture
/// into its cache (iHD's, U30); for neither, none is, the decline naming both checks' answers
#[test]
fn caches_are_dma_bufs_where_either_of_the_drivers_checks_passed() {
    let refused = |why: &str| Err::<(), String>(why.to_owned());
    let checks = |hevc: Result<(), String>| {
        TargetChecks::of_answers(vec![
            (TargetCodec::H264, TargetFormat::Nv12, refused("Y-tiled")),
            (TargetCodec::Hevc, TargetFormat::Nv12, refused("Y-tiled")),
            (TargetCodec::Hevc, TargetFormat::P010, hevc),
        ])
    };
    let whole_rows = ImportWrite {
        alignment: 64,
        whole_rows: true,
    };
    let none = ImportWrites::of_answers(Err("no NV12".to_owned()), Err("no P010".to_owned()));
    let p010 = ImportWrites::of_answers(Err("no NV12".to_owned()), Ok(whole_rows));
    let nv12 = ImportWrites::of_answers(Ok(whole_rows), Err("no P010".to_owned()));
    assert_eq!(
        cache_writes(&checks(Ok(())), &none),
        Ok(CacheWrites::Decodes)
    );
    assert_eq!(
        cache_writes(&checks(Ok(())), &p010),
        Ok(CacheWrites::Decodes)
    );
    for writes in [&p010, &nv12] {
        assert_eq!(
            cache_writes(&checks(refused("Y-tiled")), writes),
            Ok(CacheWrites::VideoProcessing)
        );
    }
    let why = cache_writes(&checks(refused("Y-tiled")), &none).expect_err("no cache made so");
    assert!(
        why.starts_with("the driver's check: h264-nv12 not taken: Y-tiled;")
            && why.ends_with(
                "; and its video processing writes no import: NV12: no NV12; P010: no P010"
            ),
        "{why}"
    );
}

/// On the rt platform the VA-API arm answers what the driver decodes and what it encodes, as the
/// driver answers them, the encode sessions' frames written into their encoders' inputs by the
/// GPU (`fill`); and it writes into the device's caches where the driver's check of decodes into
/// targets passed a codec, or its import check a format: rt's exported blocks, as dma-bufs, take
/// the pictures decoded there, or those the driver's video processing writes there. A driver that
/// lists no encode entrypoint for H.264 or HEVC, one that decodes alone, is answered no encoder,
/// which it says on stderr.
/// The rt device must be of a GPU the arm runs on (`video_choice::tested_gpu::check_rt`).
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn the_rt_platforms_va_api_arm_answers_the_drivers_decoders_and_encoders() {
    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::VaApi);
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let video = open_on_rt(&device, runtime).expect("VA-API on the rt device's GPU");
        assert!(video.guest_decodes());
        let gpu = device.host_gpu();
        let node = reims_vgpu_vulkan::host_gpus::render_node_at(gpu.render, gpu.pci)
            .expect("a render node");
        let display = Display::open(&node, crate::video::runtime::PlatformRuntime::of(&platform))
            .expect("a VA display");
        let capabilities = display.capabilities().expect("the driver's capabilities");
        let supports = encoder_support(&display);
        let encodes = !supports.is_empty();
        if !encodes {
            eprintln!(
                "{}: the driver lists no encode entrypoint for H.264 or HEVC: no encoder is \
                 answered",
                node.display()
            );
        }
        let mut answered = caps_of(&capabilities);
        answered.extend(encode::encode_caps_of(&supports, &capabilities));
        let caps = video.caps();
        assert_eq!(caps, answered);
        assert!(
            caps.iter().any(|c| c.direction == RGFX_VIDEO_DECODE),
            "{caps:?}"
        );
        assert_eq!(
            caps.iter().any(|c| c.direction == RGFX_VIDEO_ENCODE),
            encodes,
            "{caps:?}"
        );
        let encoders = video.guest_encoders();
        assert_eq!(!encoders.is_empty(), encodes);
        assert_eq!(encoders, encode::guest_encoders(&supports));
        let checks = TargetChecks::of(&display, None);
        let passed = [
            (TargetCodec::H264, TargetFormat::Nv12),
            (TargetCodec::Hevc, TargetFormat::Nv12),
            (TargetCodec::Hevc, TargetFormat::P010),
        ]
        .into_iter()
        .any(|(codec, format)| checks.passed(codec, format).is_ok());
        let writes = display.import_writes();
        let written = writes.nv12().is_ok() || writes.p010().is_ok();
        assert_eq!(
            video.writes_into_device_caches(),
            passed || written,
            "{}; NV12 {:?}, P010 {:?}",
            checks.summary(),
            writes.nv12(),
            writes.p010()
        );
    });
}

/// Every picture of a stream is decoded into its output's device cache, those later ones predict
/// from too, and is the stream's own there though each cache is written over as soon as it is
/// read, as a guest that is done with a picture reuses its surface while the stream still
/// predicts from it: our H.264 High stream over three caches in turn, on a driver whose check of
/// decodes into targets passed H.264's. No picture waits for a copy then, which behind another
/// program's work on the GPU held a live stream's decodes until its player gave up (docs/lessons.md,
/// "A decode that waits for the GPU").
#[cfg(unix)]
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn every_picture_is_decoded_into_its_cache_and_outlives_what_the_guest_writes_there() {
    use reims_vgpu_video::codec::h264::nal::access_units;
    use reims_vgpu_video::core::device_memory::MemoryLife;
    use reims_vgpu_video_conformance::md5::Md5;
    use reims_vgpu_vulkan::RtPlatform;
    use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
    use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
    use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
    use reims_vgpu_vulkan::core::platform::event::EventRef;
    use reims_vgpu_vulkan::core::platform::event::SharedEvent as _;
    use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, NsRange};

    use crate::graphics::decode::{GraphicsVideoSession as _, VideoDecode, VideoPlane};
    use crate::graphics::video_pass::STORAGE_PRIVATE;

    const STREAM: &[u8] = include_bytes!("../video_harness/streams/high-640x360.264");
    const MD5S: &str = include_str!("../video_harness/streams/high-640x360.md5");
    /// The rows' pitch, the coded picture's luma rows, and where the chroma plane starts.
    const PITCH: usize = 768;
    const ROWS: usize = 368;
    const CHROMA: usize = PITCH * ROWS;
    const LEN: usize = CHROMA + PITCH * ROWS / 2;

    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::VaApi);
        let gpu = device.host_gpu();
        let node = reims_vgpu_vulkan::host_gpus::render_node_at(gpu.render, gpu.pci);
        let node = node.expect("a render node");
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let display = Display::open(&node, Arc::clone(&runtime)).expect("a VA display");
        let writes = display.import_writes();
        let targets = CacheTargets::new(&device, &display, &runtime, None, &writes);
        let targets = targets.filter(|targets| {
            (targets.checks)
                .passed(TargetCodec::H264, TargetFormat::Nv12)
                .is_ok()
        });
        let Some(targets) = targets else {
            eprintln!("not run: the driver's check passed no H.264 decode into a target");
            return;
        };
        let roles = Arc::new(RoleCounts::default());
        let decoder = VaDecoder::<RtPlatform> {
            stream: VaStream::new(Codec::H264(H264Decoder::new_annex_b(&display))),
            imports: Arc::new(GuestWrites::new(&display)),
            copier: Err("none for the test".to_owned()),
            targets: Some(Arc::new(targets)),
            roles: Arc::clone(&roles),
        };
        let codec = RGFX_VIDEO_CODEC_H264;
        let session = HostVideoSession::new(&device, runtime, codec, NAME, Box::new(decoder));
        let session = session.expect("a session");
        assert!(!session.lands_after_uses(), "a decode waits for its cache");
        let queue = device.new_command_queue().expect("a queue");
        let blit_and_wait = |cmd: BlitCmd<'_, RtPlatform>, what: &str| {
            let cb = queue.command_buffer().expect("a command buffer");
            let blit = cb.blit_encoder().expect("a blit encoder");
            blit.encode(cmd).go_on();
            blit.encode(BlitCmd::EndEncoding).go_on();
            cb.commit().expect("the commit");
            cb.wait_until_completed();
            assert_eq!(cb.status(), CommandBufferStatus::COMPLETED, "{what}");
        };
        let shared = |len: usize| {
            let made = device.new_buffer_of_length(len as u64, 0);
            made.expect("a Shared buffer")
        };
        let (bitstream, back) = (shared(1 << 20), shared(LEN));
        let caches = [(); 3].map(|()| {
            let made = device.new_exportable_buffer_of_length(
                LEN as u64,
                STORAGE_PRIVATE,
                Some(0),
                SurfaceHandle::DmaBuf,
                false,
            );
            (made.expect("a dma-buf cache"), MemoryLife::new())
        });
        let units = access_units(STREAM);
        let md5s: Vec<&str> = MD5S.lines().collect();
        assert_eq!(units.len(), md5s.len());
        for (n, unit) in units.iter().enumerate() {
            let (cache, life) = &caches[n % caches.len()];
            // SAFETY: the buffer's 1 MiB, which the session's last decode, signalled, let go of.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    unit.as_ptr(),
                    bitstream.contents().as_ptr::<u8>(),
                    unit.len(),
                );
            }
            let plane = |offset: usize, width, height| VideoPlane {
                buffer: cache,
                offset: offset as u64,
                bytes_per_row: PITCH as u64,
                row_bytes: 640,
                width,
                height,
                cached: true,
                pages: None,
                cache: Some(life.identity()),
                image: None,
                surface: None,
                #[cfg(windows)]
                drawn: None,
            };
            let done = session.decode(&VideoDecode {
                bitstream: &bitstream,
                offset: 0,
                size: unit.len() as u64,
                luma: plane(0, 640, 360),
                chroma: plane(CHROMA, 320, 180),
                output_rows: ROWS as u32,
                uses: None,
            });
            let done = done.expect("a decode");
            let EventRef::Shared(event) = session.event() else {
                panic!("a plain event");
            };
            assert!(event.wait_until_signaled_value(done.value, 10_000), "{n}");
            blit_and_wait(
                BlitCmd::CopyBufferToBuffer {
                    source_buffer: Some(cache),
                    source_offset: 0,
                    destination_buffer: Some(&back),
                    destination_offset: 0,
                    size: LEN as u64,
                },
                "the copy back",
            );
            blit_and_wait(
                BlitCmd::FillBuffer {
                    buffer: cache,
                    range: NsRange {
                        location: 0,
                        length: LEN as u64,
                    },
                    value: UNTOUCHED,
                },
                "the guest's writes",
            );
            let mut md5 = Md5::new();
            for (at, rows) in [(0, 360), (CHROMA, 180)] {
                for row in 0..rows {
                    // SAFETY: a row of the copy, whose command buffer completed.
                    md5.update(unsafe {
                        let row = back.contents().as_ptr::<u8>().add(at + row * PITCH);
                        std::slice::from_raw_parts(row, 640)
                    });
                }
            }
            assert_eq!(md5.hex(), md5s[n], "picture {n}");
        }
        drop(session);
        for (role, of) in [
            ("references", &roles.references),
            ("others", &roles.non_references),
        ] {
            let [asked, decoded] = [&of.asked, &of.decoded].map(|c| c.load(Ordering::Relaxed));
            assert_eq!(asked, decoded, "{role} not decoded into their caches");
            println!("{decoded} {role} decoded into their caches");
        }
        assert!(roles.references.asked.load(Ordering::Relaxed) > 0);
    });
}

/// A session made again from what another saved lands each later picture of the stream as the
/// stream's own decode does, byte for byte, from whichever picture on: our H.264 High stream, 30
/// pictures of which only the first starts afresh, cut after every tenth.
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn a_session_made_again_from_a_save_decodes_the_rest_of_its_stream() {
    use reims_vgpu_video::codec::h264::nal::access_units;
    use reims_vgpu_video_conformance::md5::Md5;
    use reims_vgpu_vulkan::RtPlatform;
    use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
    use reims_vgpu_vulkan::core::platform::event::EventRef;
    use reims_vgpu_vulkan::core::platform::event::SharedEvent as _;

    use crate::graphics::decode::{GraphicsVideoSession, VideoDecode, VideoPlane};

    const STREAM: &[u8] = include_bytes!("../video_harness/streams/high-640x360.264");
    const MD5S: &str = include_str!("../video_harness/streams/high-640x360.md5");
    /// The rows' pitch, and where the chroma plane starts.
    const PITCH: usize = 768;
    const CHROMA: usize = PITCH * 368;

    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::VaApi);
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let video = open_on_rt(&device, runtime).expect("VA-API on the rt device's GPU");
        let shared = |len: usize| {
            let made = device.new_buffer_of_length(len as u64, 0);
            made.expect("a Shared buffer")
        };
        let (bitstream, output) = (shared(1 << 20), shared(CHROMA + PITCH * 184));
        let units = access_units(STREAM);
        let md5s: Vec<&str> = MD5S.lines().collect();
        assert_eq!(units.len(), md5s.len());
        let session = || {
            let session = video.session(RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_DECODE);
            let session = session.expect("an H.264 session");
            session.keep_for_save();
            session
        };
        // The MD5 of the picture of access unit `n`, decoded on `session`.
        let picture = |session: &dyn GraphicsVideoSession<RtPlatform>, n: usize| {
            let unit = units[n];
            // SAFETY: the buffer's 1 MiB, which the session's last decode, signalled, let go of.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    unit.as_ptr(),
                    bitstream.contents().as_ptr::<u8>(),
                    unit.len(),
                );
            }
            let plane = |offset: usize, width, height| VideoPlane {
                buffer: &output,
                offset: offset as u64,
                bytes_per_row: PITCH as u64,
                row_bytes: 640,
                width,
                height,
                cached: false,
                pages: None,
                cache: None,
                image: None,
                surface: None,
                #[cfg(windows)]
                drawn: None,
            };
            let done = session.decode(&VideoDecode {
                bitstream: &bitstream,
                offset: 0,
                size: unit.len() as u64,
                luma: plane(0, 640, 360),
                chroma: plane(CHROMA, 320, 180),
                output_rows: 0,
                uses: None,
            });
            let done = done.expect("a decode");
            let EventRef::Shared(event) = session.event() else {
                panic!("a plain event");
            };
            assert!(event.wait_until_signaled_value(done.value, 10_000), "{n}");
            let mut md5 = Md5::new();
            for (at, rows) in [(0, 360), (CHROMA, 180)] {
                for row in 0..rows {
                    // SAFETY: a row of the output's plane, landed.
                    md5.update(unsafe {
                        let row = output.contents().as_ptr::<u8>().add(at + row * PITCH);
                        std::slice::from_raw_parts(row, 640)
                    });
                }
            }
            md5.hex()
        };
        for cut in (1..units.len()).step_by(10) {
            let first = session();
            for (n, md5) in md5s.iter().enumerate().take(cut) {
                assert_eq!(picture(&*first, n), *md5, "picture {n}");
            }
            assert!(first.is_savable());
            let saved = first.saved().expect("the stream kept");
            drop(first);
            let again = session();
            assert!(again.restore(&saved));
            for (n, md5) in md5s.iter().enumerate().skip(cut) {
                assert_eq!(picture(&*again, n), *md5, "picture {n}, cut at {cut}");
            }
        }
        println!("{} pictures, cut after every tenth", units.len());
    });
}

/// A picture the driver decoded into a surface of its own, written by its video processing into a
/// buffer the platform made as a dma-buf device cache
/// (`new_exportable_buffer_of_length`), through the cache's memory as the arm
/// hands it ([`CacheBytes`], [`in_place_layout`]), as a picture lands in its output's cache where
/// the driver's check refused to decode it there, is the CPU's copy of the same picture, read back
/// by a blit once the platform was told what the driver wrote (`Buffer::external_write_done`):
/// each plane's rows of the crop byte for byte, and the coded rows below them that the plane
/// holds, its rows rounded up to 16 ([`Place::coded`], `ReadBack::copy_coded_into`), and every
/// byte before the planes, past each row's even width and past the rows the picture holds as the
/// runtime's fill left it. The first [`PICTURES`] pictures of each H.264 and HEVC stream in
/// `RVG_VA_STREAMS`'s directories, 8 and 10 bits; the planes' rows a multiple of 256 bytes, each
/// plane on 256 bytes of the cache's memory and the chroma plane past a gap, as the device lays a
/// cache out at the GPU's pitch. A stream the decoder refuses is left at its refusal; a picture
/// the driver's video processing declines is counted and named.
#[test]
#[ignore = "needs a VA-API GPU and the conformance suite's streams: run on the VA-API host"]
fn a_picture_written_into_a_dma_buf_cache_by_video_processing_is_the_cpus_copy() {
    use reims_vgpu_video::core::device_memory::MemoryLife;
    use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
    use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
    use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
    use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
    use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, NsRange};

    use crate::graphics::video_pass::STORAGE_PRIVATE;

    const PAGE: u64 = 4096;
    let streams = va_streams();
    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::VaApi);
        let gpu = device.host_gpu();
        let node = reims_vgpu_vulkan::host_gpus::render_node_at(gpu.render, gpu.pci);
        let node = node.expect("a render node");
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let display = Display::open(&node, runtime).expect("a VA display on the device's GPU");
        let writes = GuestWrites::new(&display);
        let queue = device.new_command_queue().expect("a queue");
        let blit_and_wait = |cmd: BlitCmd<'_, reims_vgpu_vulkan::RtPlatform>, what: &str| {
            let cb = queue.command_buffer().expect("a command buffer");
            let blit = cb.blit_encoder().expect("a blit encoder");
            blit.encode(cmd).go_on();
            blit.encode(BlitCmd::EndEncoding).go_on();
            cb.commit().expect("the commit");
            cb.wait_until_completed();
            assert_eq!(cb.status(), CommandBufferStatus::COMPLETED, "{what}");
        };
        let (mut pictures, mut declined) = (0usize, Vec::new());
        let mut each = |stream: &std::path::Path, id: u64, frame: &Frame| -> bool {
            let sample: u64 = if frame.bit_depth() > 8 { 2 } else { 1 };
            let (width, height) = (u64::from(frame.width()), u64::from(frame.height()));
            let (even_w, even_h) = (width.next_multiple_of(2), height.next_multiple_of(2));
            let (luma_bytes, chroma_bytes) = (width * sample, width.div_ceil(2) * 2 * sample);
            let pitch = (even_w * sample).next_multiple_of(TARGET_ALIGNMENT);
            // The rows the planes hold, the coded rows below the crop among them.
            let held = height.next_multiple_of(16);
            let (luma_at, chroma_at) = (0, (pitch * held).next_multiple_of(PAGE));
            let len = (chroma_at + pitch * held / 2).next_multiple_of(PAGE);
            let cache = device
                .new_exportable_buffer_of_length(
                    len,
                    STORAGE_PRIVATE,
                    Some(luma_at),
                    SurfaceHandle::DmaBuf,
                    false,
                )
                .expect("a dma-buf cache");
            blit_and_wait(
                BlitCmd::FillBuffer {
                    buffer: &cache,
                    range: NsRange {
                        location: 0,
                        length: len,
                    },
                    value: UNTOUCHED,
                },
                "the cache's fill",
            );
            let exported = cache.export_dma_buf().expect("the cache's dma-buf");
            let life = MemoryLife::new();
            let bytes = CacheBytes::<reims_vgpu_vulkan::RtPlatform> {
                memory: Arc::new(CacheMemory {
                    dma_buf: exported.fd,
                    size: exported.allocation_size,
                    offset: exported.offset,
                    cache: CacheOf::Buffer(cache.clone_ref()),
                    last: Mutex::new(None),
                }),
                identity: life.identity(),
            };
            let place = |offset: u64, row_bytes: u64, w: u64, (h, rows_held): (u64, u64)| {
                Place {
                    offset,
                    bytes_per_row: pitch,
                    row_bytes,
                    width: w,
                    height: h,
                    rows_held,
                }
                .coded()
            };
            let layout = in_place_layout(
                place(luma_at, even_w * sample, width, (height, held)),
                place(
                    chroma_at,
                    even_w * sample,
                    width.div_ceil(2),
                    (even_h / 2, held / 2),
                ),
                frame.bit_depth(),
            )
            .expect("a layout");
            let target = GuestTarget::new(&layout, &bytes).expect("a target");
            match frame.write_to_guest(&target, &writes).expect("the write") {
                DeviceWrite::Written => {}
                DeviceWrite::Declined(why) => {
                    declined.push(format!("{} picture {id}: {why}", stream.display()));
                    return false;
                }
            }
            cache.external_write_done().expect("the acquire");
            let back = device
                .new_buffer_of_length(len, 0)
                .expect("a buffer to read the cache back into");
            blit_and_wait(
                BlitCmd::CopyBufferToBuffer {
                    source_buffer: Some(&cache),
                    source_offset: 0,
                    destination_buffer: Some(&back),
                    destination_offset: 0,
                    size: len,
                },
                "the copy back",
            );
            let mut cpu = vec![UNTOUCHED; usize_of(len)];
            let (y, uv) = cpu.split_at_mut(usize_of(chroma_at));
            (frame.read_back().expect("the read back"))
                .copy_coded_into(
                    plane_rows(&mut y[usize_of(luma_at)..], pitch, held, luma_bytes),
                    plane_rows(uv, pitch, held / 2, chroma_bytes),
                )
                .expect("the CPU's copy");
            // SAFETY: the read-back buffer's `len` bytes, which the blit finished writing
            // before its command buffer completed, and which nothing writes meanwhile.
            let gpu = unsafe {
                std::slice::from_raw_parts(back.contents().as_ptr::<u8>(), usize_of(len))
            };
            // The bytes the run may write past the CPU's copy: each luma row's samples past the
            // crop's to the even width (a chroma row's crop is its even width already), in the
            // rows both write, which the coded picture and the rows held bound alike.
            let luma_even = even_w * sample;
            let past_crop = |i: u64| {
                let Some(from) = i.checked_sub(luma_at).filter(|_| i < chroma_at) else {
                    return false;
                };
                let (row, column) = (from / pitch, from % pitch);
                row < held && column >= luma_bytes && column < luma_even
            };
            let first = (0..gpu.len()).find(|&i| gpu[i] != cpu[i] && !past_crop(i.to_u64()));
            if let Some(first) = first {
                panic!(
                    "{} picture {id} written into a cache, {width}x{height} at \
                     {sample}-byte samples, rows of {pitch}: byte {first} is {:#x} by the \
                     driver's video processing and {:#x} by the CPU's copy (luma at \
                     {luma_at}, chroma at {chroma_at})",
                    stream.display(),
                    gpu[first],
                    cpu[first]
                );
            }
            drop((bytes, life, cache, back));
            pictures += 1;
            true
        };
        let refused = each_picture(&display, &streams, PICTURES, false, &mut each);
        eprintln!(
            "{pictures} pictures of {} streams written into dma-buf caches as by the CPU; \
             declined: {declined:?}; refused: {refused:?}",
            streams.len()
        );
        assert!(pictures > 0, "no picture written: {declined:?}");
    });
}

/// A picture written by the driver's video processing in place into a tile right of the first
/// column in the bottom row of a dma-buf device cache's surface lands there, though its chroma
/// plane's whole last row runs past the surface's last byte, since the cache's buffer holds a row
/// past the surface ([`video_cache_length`]): the tile's rows are the CPU's copy of the same
/// picture, and every other byte of the surface is as the runtime's fill left it. The bytes past
/// the surface are not looked at. Each picture is its own tile, at column 512 and below a tile's
/// rows, of a surface whose rows are a power of two bytes apart, at least 2048 samples, and whose
/// chroma plane follows its luma's rows, so that the surface ends on 64 KiB as a 2048x1536 one
/// does, the buffer's memory then no longer. The first [`PICTURES`] pictures of each H.264 and
/// HEVC stream in `RVG_VA_STREAMS`'s directories, 8 and 10 bits; a stream the decoder refuses is
/// left at its refusal, and a picture the driver's video processing declines is counted and
/// named. Not run on a driver that writes a first plane at a page's start alone (iHD): no such
/// tile starts at one, so the CPU copies its picture.
#[test]
#[ignore = "needs a VA-API GPU and the conformance suite's streams: run on the VA-API host"]
fn a_picture_in_a_bottom_row_tile_right_of_the_first_column_lands_in_place_in_a_video_cache() {
    use reims_vgpu_video::core::device_memory::MemoryLife;
    use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
    use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
    use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
    use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
    use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, NsRange};
    use reims_vgpu_vulkan::core::platform::values::PagesPlane;

    use crate::graphics::decode::video_cache_length;
    use crate::graphics::video_pass::STORAGE_PRIVATE;

    // The tile's first column.
    const COLUMN: u64 = 512;
    let streams = va_streams();
    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::VaApi);
        let gpu = device.host_gpu();
        let node = reims_vgpu_vulkan::host_gpus::render_node_at(gpu.render, gpu.pci);
        let node = node.expect("a render node");
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let display = Display::open(&node, runtime).expect("a VA display on the device's GPU");
        if (display.import_writes().nv12()).is_ok_and(|write| write.whole_rows) {
            eprintln!("not run: the driver writes a first plane at a page's start alone");
            return;
        }
        let writes = GuestWrites::new(&display);
        let queue = device.new_command_queue().expect("a queue");
        let blit_and_wait = |cmd: BlitCmd<'_, reims_vgpu_vulkan::RtPlatform>, what: &str| {
            let cb = queue.command_buffer().expect("a command buffer");
            let blit = cb.blit_encoder().expect("a blit encoder");
            blit.encode(cmd).go_on();
            blit.encode(BlitCmd::EndEncoding).go_on();
            cb.commit().expect("the commit");
            cb.wait_until_completed();
            assert_eq!(cb.status(), CommandBufferStatus::COMPLETED, "{what}");
        };
        let (mut pictures, mut declined) = (0usize, Vec::new());
        let mut each = |stream: &std::path::Path, id: u64, frame: &Frame| -> bool {
            let at = format!("{} picture {id}", stream.display());
            let sample: u64 = if frame.bit_depth() > 8 { 2 } else { 1 };
            let (width, height) = (u64::from(frame.width()), u64::from(frame.height()));
            let even_w = width.next_multiple_of(2);
            let (luma_bytes, chroma_bytes) = (width * sample, width.div_ceil(2) * 2 * sample);
            // The tile's rows: the coded picture's, below the crop's.
            let held = height.next_multiple_of(16);
            let columns = (COLUMN + even_w).next_power_of_two().max(2048);
            let pitch = columns * sample;
            let rows = (2 * held).next_multiple_of(64);
            let chroma_at = pitch * rows;
            let surface = chroma_at + pitch * rows / 2;
            let planes = [
                PagesPlane {
                    offset: 0,
                    bytes_per_row: pitch,
                    row_bytes: pitch,
                    rows,
                },
                PagesPlane {
                    offset: chroma_at,
                    bytes_per_row: pitch,
                    row_bytes: pitch,
                    rows: rows / 2,
                },
            ];
            let len = video_cache_length(surface, &planes);
            let cache = device
                .new_exportable_buffer_of_length(
                    len,
                    STORAGE_PRIVATE,
                    Some(0),
                    SurfaceHandle::DmaBuf,
                    false,
                )
                .expect("a dma-buf cache");
            blit_and_wait(
                BlitCmd::FillBuffer {
                    buffer: &cache,
                    range: NsRange {
                        location: 0,
                        length: len,
                    },
                    value: UNTOUCHED,
                },
                "the cache's fill",
            );
            let exported = cache.export_dma_buf().expect("the cache's dma-buf");
            let life = MemoryLife::new();
            let bytes = CacheBytes::<reims_vgpu_vulkan::RtPlatform> {
                memory: Arc::new(CacheMemory {
                    dma_buf: exported.fd,
                    size: exported.allocation_size,
                    offset: exported.offset,
                    cache: CacheOf::Buffer(cache.clone_ref()),
                    last: Mutex::new(None),
                }),
                identity: life.identity(),
            };
            // The tile, its last rows the surface's.
            let luma_at = (rows - held) * pitch + COLUMN * sample;
            let tile_chroma_at = chroma_at + (rows - held) / 2 * pitch + COLUMN * sample;
            assert!(
                tile_chroma_at + pitch * held / 2 > surface,
                "{at}: the chroma's whole last row ends past the surface"
            );
            let place = |offset: u64, w: u64, (h, rows_held): (u64, u64)| {
                Place {
                    offset,
                    bytes_per_row: pitch,
                    row_bytes: even_w * sample,
                    width: w,
                    height: h,
                    rows_held,
                }
                .coded()
            };
            let layout = in_place_layout(
                place(luma_at, width, (height, held)),
                place(
                    tile_chroma_at,
                    width.div_ceil(2),
                    (height.div_ceil(2), held / 2),
                ),
                frame.bit_depth(),
            )
            .expect("a layout");
            let target = GuestTarget::new(&layout, &bytes);
            let target = target.unwrap_or_else(|why| panic!("{at}: no target: {why}"));
            match frame.write_to_guest(&target, &writes).expect("the write") {
                DeviceWrite::Written => {}
                DeviceWrite::Declined(why) => {
                    declined.push(format!("{at}: {why}"));
                    return false;
                }
            }
            cache.external_write_done().expect("the acquire");
            let back = device
                .new_buffer_of_length(len, 0)
                .expect("a buffer to read the cache back into");
            blit_and_wait(
                BlitCmd::CopyBufferToBuffer {
                    source_buffer: Some(&cache),
                    source_offset: 0,
                    destination_buffer: Some(&back),
                    destination_offset: 0,
                    size: len,
                },
                "the copy back",
            );
            let mut cpu = vec![UNTOUCHED; usize_of(len)];
            let (y, uv) = cpu.split_at_mut(usize_of(tile_chroma_at));
            (frame.read_back().expect("the read back"))
                .copy_coded_into(
                    plane_rows(&mut y[usize_of(luma_at)..], pitch, held, luma_bytes),
                    plane_rows(uv, pitch, held / 2, chroma_bytes),
                )
                .expect("the CPU's copy");
            // SAFETY: the read-back buffer's `len` bytes, which the blit finished writing
            // before its command buffer completed, and which nothing writes meanwhile.
            let gpu = unsafe {
                std::slice::from_raw_parts(back.contents().as_ptr::<u8>(), usize_of(len))
            };
            // The bytes the run may write past the CPU's copy: each luma row's samples past the
            // crop's to the even width (a chroma row's crop is its even width already), in the
            // tile's rows.
            let luma_even = even_w * sample;
            let past_crop = |i: u64| {
                let Some(from) = i.checked_sub(luma_at).filter(|_| i < chroma_at) else {
                    return false;
                };
                let (row, column) = (from / pitch, from % pitch);
                row < held && column >= luma_bytes && column < luma_even
            };
            let first =
                (0..usize_of(surface)).find(|&i| gpu[i] != cpu[i] && !past_crop(i.to_u64()));
            if let Some(first) = first {
                panic!(
                    "{at} written into a tile at ({COLUMN}, {}) of a cache's surface of {} \
                     bytes, {width}x{height} at {sample}-byte samples, rows of {pitch}: byte \
                     {first} is {:#x} by the driver's video processing and {:#x} by the CPU's \
                     copy (tile's luma at {luma_at}, its chroma at {tile_chroma_at})",
                    rows - held,
                    surface,
                    gpu[first],
                    cpu[first]
                );
            }
            drop((bytes, life, cache, back));
            pictures += 1;
            true
        };
        let refused = each_picture(&display, &streams, PICTURES, false, &mut each);
        eprintln!(
            "{pictures} pictures of {} streams written into bottom-row tiles of dma-buf caches as \
             by the CPU; declined: {declined:?}; refused: {refused:?}",
            streams.len()
        );
        assert!(pictures > 0, "no picture written: {declined:?}");
    });
}

/// A picture the driver decoded into a surface of its own, written by its video processing into a
/// surface the platform exported as a dma-buf, laid out as the device asks a dma-buf cache's
/// surface of the platform (`surface_cache/exported.rs`: each plane an image of `R8Unorm` and
/// `RG8Unorm`, or `R16Unorm` and `RG16Unorm`, the pitch and the chroma plane's start on 256 bytes,
/// each plane holding its coded rows below its own), through the surface's memory as the arm hands
/// it, as a picture lands in its output's cache's surface where the driver's check refused to
/// decode it there, is the CPU's copy of the same picture in each plane image's crop, read back by
/// a blit once the platform was told what the driver wrote (`SurfaceMemory::external_writes_done`).
/// The first [`PICTURES`] pictures of each H.264 and HEVC stream in `RVG_VA_STREAMS`'s
/// directories, 8 and 10 bits. The surface's luma plane lies at its memory's first byte and its
/// chroma plane whole rows after it, as a driver whose video processing writes whole rows alone
/// (iHD's, U26) takes them, and no picture is declined for rows that are not whole alignments
/// (1366 wide), whose padding is the surface's own; another the driver declines is counted and
/// named, and a stream the decoder refuses is left at its refusal.
#[test]
#[ignore = "needs a VA-API GPU and the conformance suite's streams: run on the VA-API host"]
fn a_picture_written_into_a_dma_buf_caches_surface_by_video_processing_is_the_cpus_copy() {
    use std::io::Seek as _;

    use reims_vgpu_video::core::device_memory::MemoryLife;
    use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
    use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
    use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
    use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
    use reims_vgpu_vulkan::core::platform::resource::{
        SurfaceDesc, SurfaceHandle, SurfacePlaneDesc,
    };
    use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, MtlOrigin, MtlSize};

    /// `MTLPixelFormatR8Unorm` and `RG8Unorm`, then `R16Unorm` and `RG16Unorm`: the plane images'
    /// formats, by the bytes of a sample.
    const FORMATS: [[u64; 2]; 2] = [[10, 30], [20, 60]];
    /// `ShaderRead | ShaderWrite | RenderTarget | PixelFormatView`: the planes' usage the device
    /// asks.
    const USAGE: u64 = 0x1 | 0x2 | 0x4 | 0x10;
    /// The coded rows each plane holds: its rows rounded up to these, luma's and chroma's.
    const CODED_ROWS: [u64; 2] = [64, 32];
    let streams = va_streams();
    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::VaApi);
        let gpu = device.host_gpu();
        let node = reims_vgpu_vulkan::host_gpus::render_node_at(gpu.render, gpu.pci);
        let node = node.expect("a render node");
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let display = Display::open(&node, runtime).expect("a VA display on the device's GPU");
        let writes = GuestWrites::new(&display);
        let queue = device.new_command_queue().expect("a queue");
        let blit_and_wait = |cmd: BlitCmd<'_, reims_vgpu_vulkan::RtPlatform>, what: &str| {
            let cb = queue.command_buffer().expect("a command buffer");
            let blit = cb.blit_encoder().expect("a blit encoder");
            blit.encode(cmd).go_on();
            blit.encode(BlitCmd::EndEncoding).go_on();
            cb.commit().expect("the commit");
            cb.wait_until_completed();
            assert_eq!(cb.status(), CommandBufferStatus::COMPLETED, "{what}");
        };
        let (mut pictures, mut declined) = (0usize, Vec::new());
        let mut each = |stream: &std::path::Path, id: u64, frame: &Frame| -> bool {
            let sample: u64 = if frame.bit_depth() > 8 { 2 } else { 1 };
            let (width, height) = (u64::from(frame.width()), u64::from(frame.height()));
            let (even_w, even_h) = (width.next_multiple_of(2), height.next_multiple_of(2));
            let sizes = [(even_w, even_h), (even_w / 2, even_h / 2)];
            let planes: [SurfacePlaneDesc; 2] = std::array::from_fn(|n| {
                let rows = sizes[n].1;
                SurfacePlaneDesc {
                    pixel_format: FORMATS[usize_of(sample - 1)][n],
                    width: sizes[n].0,
                    height: rows,
                    usage: USAGE,
                    rows_below: u32::try_from(rows.next_multiple_of(CODED_ROWS[n]) - rows)
                        .expect("rows"),
                }
            });
            let desc = SurfaceDesc {
                handle: SurfaceHandle::DmaBuf,
                pitch_multiple: TARGET_ALIGNMENT,
                start_multiple: TARGET_ALIGNMENT,
                planes: &planes,
            };
            let made = device
                .new_exported_surface(&desc)
                .expect("a dma-buf surface");
            let laid = made.memory.layout().to_vec();
            let exported = made.memory.export().expect("the surface's dma-buf");
            let life = MemoryLife::new();
            let cache = CacheBytes::<reims_vgpu_vulkan::RtPlatform> {
                memory: Arc::new(CacheMemory {
                    dma_buf: exported.fd,
                    size: exported.allocation_size,
                    offset: exported.offset,
                    cache: CacheOf::Surface(Arc::clone(&made.memory)),
                    last: Mutex::new(None),
                }),
                identity: life.identity(),
            };
            // Each plane's rows of the image, the luma's samples and the chroma's pairs of them
            // to the even width.
            let row = even_w * sample;
            let place = |n: usize, w: u64, h: u64| Place {
                offset: laid[n].offset,
                bytes_per_row: laid[n].row_pitch,
                row_bytes: row,
                width: w,
                height: h,
                rows_held: sizes[n].1,
            };
            let layout = in_place_layout(
                place(0, width, height),
                place(1, width.div_ceil(2), height.div_ceil(2)),
                frame.bit_depth(),
            )
            .expect("a layout");
            // Each row to its pitch, the last ones too, is the surface's own: before the next
            // plane, and inside the dma-buf as the kernel answers its size.
            let held = std::fs::File::from(cache.memory.dma_buf.try_clone().expect("a descriptor"))
                .seek(std::io::SeekFrom::End(0))
                .expect("the dma-buf's size");
            let ends = [0, 1].map(|n| laid[n].offset + laid[n].row_pitch * sizes[n].1);
            assert!(
                ends[0] <= laid[1].offset && ends[1] <= held.min(cache.memory.size),
                "{width}x{height}: planes at {laid:?} to {ends:?}, in {held} bytes"
            );
            let target = lent_to_the_driver(&layout, &cache, true).expect("a target");
            match frame.write_to_guest(&target, &writes).expect("the write") {
                DeviceWrite::Written => {}
                DeviceWrite::Declined(why) => {
                    declined.push(format!("{} picture {id}: {why}", stream.display()));
                    return false;
                }
            }
            made.memory.external_writes_done().expect("the acquire");
            let rows = [height, height.div_ceil(2)];
            let crop = [width * sample, width.div_ceil(2) * 2 * sample];
            let mut cpu = [0, 1].map(|n| vec![0u8; usize_of(row * sizes[n].1)]);
            let [luma, chroma] = &mut cpu;
            (frame.read_back().expect("the read back"))
                .copy_into(
                    plane_rows(luma, row, rows[0], crop[0]),
                    plane_rows(chroma, row, rows[1], crop[1]),
                )
                .expect("the CPU's copy");
            for n in 0..2 {
                let len = row * sizes[n].1;
                let back = device
                    .new_buffer_of_length(len, 0)
                    .expect("a buffer to read the plane back into");
                blit_and_wait(
                    BlitCmd::CopyTextureToBuffer {
                        source_texture: Some(&made.planes[n]),
                        source_slice: 0,
                        source_level: 0,
                        source_origin: MtlOrigin::new(0, 0, 0),
                        source_size: MtlSize::new(sizes[n].0, sizes[n].1, 1),
                        destination_buffer: Some(&back),
                        destination_offset: 0,
                        destination_bytes_per_row: row,
                        destination_bytes_per_image: len,
                        options: None,
                    },
                    "the plane's read back",
                );
                // SAFETY: the read-back buffer's `len` bytes, which the blit finished writing
                // before its command buffer completed, and which nothing writes meanwhile.
                let gpu = unsafe {
                    std::slice::from_raw_parts(back.contents().as_ptr::<u8>(), usize_of(len))
                };
                for y in 0..rows[n] {
                    let at = usize_of(y * row);
                    let (by_gpu, by_cpu) = (
                        &gpu[at..at + usize_of(crop[n])],
                        &cpu[n][at..at + usize_of(crop[n])],
                    );
                    if let Some(x) = (0..by_gpu.len()).find(|&x| by_gpu[x] != by_cpu[x]) {
                        panic!(
                            "{} picture {id} written into a dma-buf cache's surface, \
                             {width}x{height} at {sample}-byte samples, planes at {laid:?}: \
                             plane {n} row {y} byte {x} is {:#x} by the driver's video \
                             processing and {:#x} by the CPU's copy",
                            stream.display(),
                            by_gpu[x],
                            by_cpu[x]
                        );
                    }
                }
            }
            drop((cache, life, made));
            pictures += 1;
            true
        };
        let refused = each_picture(&display, &streams, PICTURES, false, &mut each);
        eprintln!(
            "{pictures} pictures of {} streams written into dma-buf caches' surfaces as by the \
             CPU; declined: {declined:?}; refused: {refused:?}",
            streams.len()
        );
        assert!(pictures > 0, "no picture written: {declined:?}");
        assert!(
            !declined.iter().any(|why| why.contains("rows of whole")),
            "a picture declined for its rows, whose padding is the surface's: {declined:?}"
        );
    });
}

/// A VideoToolbox decoder's 4:2:0 picture that the driver writes no surface with, its memory making
/// no dma-buf, and the GPU copies none of, is copied by the CPU: each stream's pictures at 8 and 10
/// bits lie in the guest's surface as their read back does in planes laid by hand, whole, and every
/// second one narrowed to a region of an odd width and height, and every byte outside the rows'
/// samples is left as it was. The planes are laid as tight as they go: chroma soon after luma's
/// last sample, and the surface ending with chroma's, before the last row's pitch does. Run on the
/// VA-API host over the conformance suite's streams (`RVG_VA_STREAMS`).
#[test]
#[ignore = "needs a VA-API GPU and the conformance suite's streams: run on the VA-API host"]
fn a_guest_decoders_picture_copied_by_the_cpu_lies_in_its_planes() {
    use reims_vgpu_video::codec::{h264, hevc};
    use reims_vgpu_video::core::device_memory::MemoryLife;
    use reims_vgpu_video::core::test_memory::{Pages, PagesMemory};
    use reims_vgpu_vulkan::RtPlatform;

    let (streams, marks) = (va_streams(), va_marks());
    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::VaApi);
        let gpu = device.host_gpu();
        let node = reims_vgpu_vulkan::host_gpus::render_node_at(gpu.render, gpu.pci);
        let node = node.expect("a render node");
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let display = Display::open(&node, runtime).expect("a VA display on the device's GPU");
        // Whole pictures and regions landed, by depth.
        let mut landed = std::collections::BTreeMap::<(u32, bool), usize>::new();
        for stream in &streams {
            let name = stream.file_name().expect("a name").to_string_lossy();
            if marks.is_range_extensions(&name) {
                continue;
            }
            let file = std::fs::read(stream).expect("a stream");
            let is_hevc = name.ends_with(".265");
            let units = if is_hevc {
                hevc::nal::access_units(&file)
            } else {
                h264::nal::access_units(&file)
            };
            let decoder = || {
                VaStream::new(if is_hevc {
                    Codec::Hevc(HevcDecoder::new_annex_b(&display))
                } else {
                    Codec::H264(H264Decoder::new_annex_b(&display))
                })
            };
            let mut reference = decoder();
            let mut guest = VaGuestDecoder::<RtPlatform> {
                stream: decoder(),
                imports: Arc::new(GuestWrites::new(&display)),
                copier: Err("none in this test".to_owned()),
                gathers: Err("none in this test".to_owned()),
            };
            let mut pictures = 0;
            for unit in &units {
                if pictures == PICTURES {
                    break;
                }
                // A unit of no picture, or one the decoder refuses, lands nothing.
                let frames = reference.frames(unit, None).unwrap_or_default();
                let Some(mut frame) = one_picture(frames).expect("one picture") else {
                    let _ = guest.stream.frames(unit, None);
                    continue;
                };
                let (format, sample) = match frame.bit_depth() {
                    8 => (*b"420v", 1),
                    _ => (*b"x420", 2),
                };
                let region = (pictures % 2 == 1).then(|| {
                    let region = [0, 0, frame.width() - 1, frame.height() - 1];
                    (frame.crop_within(0, 0, region[2], region[3])).expect("a region");
                    region
                });
                let (width, height) = (u64::from(frame.width()), u64::from(frame.height()));
                let (pairs, chroma_rows) = (width.div_ceil(2), height.div_ceil(2));
                let (luma_row, chroma_row) = (width * sample, 2 * pairs * sample);
                let pitch = chroma_row.next_multiple_of(64) + 64;
                let luma_at = 32;
                let chroma_at =
                    (luma_at + pitch * (height - 1) + luma_row).next_multiple_of(2 * sample);
                let len = usize_of(chroma_at + pitch * (chroma_rows - 1) + chroma_row);
                let plane = |at: u64, width: u64, height: u64| PlaneLayout {
                    offset: usize_of(at),
                    bytes_per_row: usize_of(pitch),
                    width: u32::try_from(width).expect("columns"),
                    height: u32::try_from(height).expect("rows"),
                };
                let memory = PagesMemory {
                    life: MemoryLife::new(),
                    pages: Pages::new(len),
                };
                memory.pages.fill(UNTOUCHED);
                let output = GuestOutput {
                    layout: SurfaceLayout {
                        pixel_format: FourCc::new(format),
                        width: frame.width(),
                        height: frame.height(),
                        planes: vec![
                            plane(luma_at, width, height),
                            plane(chroma_at, pairs, chroma_rows),
                        ],
                        bytes_per_row: 0,
                    },
                    memory: &memory,
                    buffer: None,
                    buffer_on_ask: None,
                };
                let at = format!("{name}: picture {pictures}, {width}x{height}");
                let decoded = guest.decode(&[], unit, &output, region);
                assert!(
                    matches!(decoded, Ok(Decoded::Landed(LandedBy::Cpu))),
                    "{at}: {decoded:?}"
                );
                let mut expected = vec![UNTOUCHED; len];
                let (y, uv) = expected.split_at_mut(usize_of(chroma_at));
                (frame.read_back().expect("the read back"))
                    .copy_into(
                        plane_rows(&mut y[usize_of(luma_at)..], pitch, height, luma_row),
                        plane_rows(uv, pitch, chroma_rows, chroma_row),
                    )
                    .expect("the CPU's copy");
                let bytes = memory.pages.bytes();
                let first = bytes.iter().zip(&expected).position(|(a, b)| a != b);
                assert_eq!(first, None, "{at}: the first byte off");
                *(landed
                    .entry((frame.bit_depth(), region.is_some()))
                    .or_default()) += 1;
                pictures += 1;
            }
        }
        eprintln!("landed by the CPU, by depth and whether a region: {landed:?}");
        for kind in [(8, false), (8, true), (10, false), (10, true)] {
            assert!(landed.contains_key(&kind), "none of {kind:?}: {landed:?}");
        }
    });
}

/// The pictures of each stream the tests of writes into caches write.
pub(super) const PICTURES: usize = 4;

/// The H.264 and HEVC streams in `RVG_VA_STREAMS`'s directories, the conformance suite's: their
/// Annex B forms but the parts a run left.
pub(super) fn va_streams() -> Vec<std::path::PathBuf> {
    let dirs = std::env::var("RVG_VA_STREAMS").expect("RVG_VA_STREAMS: the streams' directories");
    let mut streams: Vec<std::path::PathBuf> = (dirs.split(':'))
        .flat_map(|dir| std::fs::read_dir(dir).expect("a streams directory"))
        .map(|entry| entry.expect("a directory entry").path())
        .filter(|path| {
            let name = path.to_string_lossy();
            (name.ends_with(".264") || name.ends_with(".265")) && !name.contains(".part.")
        })
        .collect();
    streams.sort();
    assert!(!streams.is_empty(), "no streams in {dirs}");
    streams
}

/// What the conformance suite's scripts say of the streams in `RVG_VA_STREAMS`'s directories,
/// beside them ([`Marks`]): the streams the decoder refuses, and the range extensions' streams.
pub(super) fn va_marks() -> Marks {
    let dirs = std::env::var("RVG_VA_STREAMS").expect("RVG_VA_STREAMS: the streams' directories");
    Marks::read(dirs.split(':')).expect("the suite's lists")
}

/// The SPS of the HEVC Annex B stream `file`: its first.
fn first_hevc_sps(file: &[u8]) -> reims_vgpu_video::codec::hevc::sps::Sps {
    use reims_vgpu_video::codec::{encode::nal::split_annex_b, hevc::sps::Sps};
    let sps = split_annex_b(file)
        .into_iter()
        .find(|unit| unit.first().is_some_and(|b| b >> 1 == 33));
    Sps::parse(sps.expect("an SPS")).expect("its SPS")
}

/// Decodes each of `streams` on `display`, in decode order, and hands each frame to `each` with
/// its stream and its access unit's id, until `each` answered `true` (written) for `most` of the
/// stream's frames or the stream ends. Each stream's decode is held to what the suite's lists say
/// of it ([`va_marks`], [`Marks::judge`]): a stream they name as refused is refused as they say,
/// after the pictures they say, and answered; any other refusal, and a named stream decoded past
/// its refusal, fails the test. A leading picture the HEVC decoder skips is no refusal. The range
/// extensions' streams, which the lists name, are left out, and answered, unless
/// `four_four_four`: an HEVC decoder then lands them (`HevcDecoder::lands_range_extensions`), and
/// one is refused, naming its profile, where the arm's own check finds the driver decodes none of
/// its pictures (`declines_range_extensions`), and must decode where it finds it does.
pub(super) fn each_picture(
    display: &Display,
    streams: &[std::path::PathBuf],
    most: usize,
    four_four_four: bool,
    each: &mut dyn FnMut(&std::path::Path, u64, &Frame) -> bool,
) -> Vec<String> {
    use reims_vgpu_video::codec::{h264, hevc};
    use reims_vgpu_video::paravirt::Codec as StreamCodec;

    let marks = va_marks();
    let mut answered = Vec::new();
    for stream in streams {
        let name = (stream.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let range_extensions = marks.is_range_extensions(&name);
        if range_extensions && !four_four_four {
            answered.push(format!("{name}: left out: a range extensions stream"));
            continue;
        }
        let file = std::fs::read(stream).expect("a stream");
        let (units, decoder) = if stream.to_string_lossy().ends_with(".265") {
            let mut decoder = HevcDecoder::new_annex_b(display);
            if four_four_four {
                decoder.lands_range_extensions();
            }
            (hevc::nal::access_units(&file), Codec::Hevc(decoder))
        } else {
            let decoder = H264Decoder::new_annex_b(display);
            (h264::nal::access_units(&file), Codec::H264(decoder))
        };
        let mut decoder = VaStream::new(decoder);
        let (mut written, mut decoded, mut stopped, mut refusal) = (0, 0, false, None);
        'units: for (id, unit) in units.iter().enumerate() {
            let id = u64::try_from(id).expect("an id");
            let frames = match decoder.frames(unit, None) {
                Ok(frames) => frames,
                Err(reims_vgpu_video::vaapi::Error::HevcBitstream(
                    hevc::Error::SkippedLeadingPicture,
                )) => continue,
                Err(error) => {
                    refusal = Some(error.to_string());
                    break;
                }
            };
            decoded += frames.len();
            for frame in &frames {
                if each(stream, id, frame) {
                    written += 1;
                    if written == most {
                        stopped = true;
                        break 'units;
                    }
                }
            }
        }
        if range_extensions {
            // The arm's own check of the stream's profile, render targets, surfaces and size.
            let sps = first_hevc_sps(&file);
            let configs = display
                .capabilities()
                .expect("the driver's answers")
                .configs;
            let declined = declines_range_extensions(
                &configs,
                &Stream {
                    codec: StreamCodec::Hevc,
                    profile: sps.profile_tier_level.general_profile_idc,
                    chroma_format_idc: sps.chroma_format_idc,
                    luma_bits: sps.bit_depth_luma_minus8 + 8,
                    chroma_bits: sps.bit_depth_chroma_minus8 + 8,
                    width: sps.pic_width_in_luma_samples,
                    height: sps.pic_height_in_luma_samples,
                    range_extensions: true,
                },
            );
            let bits = sps.bit_depth_luma_minus8 + 8;
            let profiles = range_extensions_decoders(sps.chroma_format_idc, bits);
            let names_its_profile = |error: &str| {
                (profiles.iter()).any(|(profile, _, _)| {
                    let name = profile.name().unwrap_or("HEVC");
                    error.contains(&format!("the driver cannot: {name}: "))
                })
            };
            match (&declined, &refusal) {
                (Some(why), Some(error)) if decoded == 0 && names_its_profile(error) => {
                    answered.push(format!("{name}: refused: {error} (the arm: {why})"));
                }
                (None, None) => {}
                (Some(why), _) => panic!(
                    "{name}: {decoded} pictures, refused: {refusal:?}, where the arm's check \
                     finds the driver decodes none of its pictures: {why}"
                ),
                (None, Some(error)) => panic!(
                    "{name}: refused after {decoded} pictures, where the arm's check finds the \
                     driver decodes its pictures: {error}"
                ),
            }
            continue;
        }
        let ended = match (&refusal, stopped) {
            (Some(error), _) => Ended::Refused(error),
            (None, true) => Ended::Stopped,
            (None, false) => Ended::Whole,
        };
        match marks.judge(&name, decoded, ended) {
            Ok(Some(line)) => answered.push(line),
            Ok(None) => {}
            Err(why) => panic!("{why}"),
        }
    }
    answered
}

/// What the GPU's copies leave as it was: every byte past the planes' rows (`gpu_copy`'s tests
/// too).
pub(super) const UNTOUCHED: u8 = 0xee;

pub(super) fn usize_of(n: u64) -> usize {
    usize::try_from(n).expect("a size")
}

/// `rows` rows of `row_bytes` in `bytes`, `pitch` apart, for the CPU's copy.
pub(super) fn plane_rows(bytes: &mut [u8], pitch: u64, rows: u64, row_bytes: u64) -> PlaneRows<'_> {
    PlaneRows {
        bytes,
        bytes_per_row: usize_of(pitch),
        rows: usize_of(rows),
        row_bytes: usize_of(row_bytes),
    }
}

/// What VideoToolbox's decoders see of the VA crate's errors (`video_error`): a picture that
/// predicts from a reference the decoder does not hold, of each codec, and HEVC's after a picture
/// that did not decode, before the next IRAP picture, a missing reference, which the guest is
/// answered as `kVTVideoDecoderReferenceMissingErr` with the frame dropped; HEVC's RASL picture
/// skipped, as NVDEC's arm answers it; any other error of the stream bad data, VP9's among them;
/// what the driver cannot decode unsupported; and the rest the decoder's malfunction.
#[test]
fn a_missing_reference_of_each_codec_is_one_and_other_stream_errors_are_bad_data() {
    use reims_vgpu_video::codec::{av1, h264, hevc, vp9};
    use reims_vgpu_video::vaapi::Error;

    let kind = |error: VideoError| match error {
        VideoError::MissingReference(_) => "missing",
        VideoError::SkippedLeadingPicture(_) => "skipped",
        VideoError::BadData(_) => "bad data",
        VideoError::Unsupported(_) => "unsupported",
        VideoError::Malfunction(_) => "malfunction",
    };
    for (error, expected) in [
        (Error::Bitstream(h264::Error::MissingReference), "missing"),
        (
            Error::HevcBitstream(hevc::Error::MissingReference),
            "missing",
        ),
        (Error::HevcBitstream(hevc::Error::Unrecovered), "missing"),
        (Error::Vp9Bitstream(vp9::Error::MissingReference), "missing"),
        (Error::Av1Bitstream(av1::Error::MissingReference), "missing"),
        (
            Error::HevcBitstream(hevc::Error::SkippedLeadingPicture),
            "skipped",
        ),
        (Error::Bitstream(h264::Error::Truncated), "bad data"),
        (Error::HevcBitstream(hevc::Error::HvccVersion), "bad data"),
        (Error::Vp9Bitstream(vp9::Error::BadReference), "bad data"),
        (Error::Vp9Bitstream(vp9::Error::BadVpcc), "bad data"),
        (Error::Av1Bitstream(av1::Error::Truncated), "bad data"),
        (Error::Unsupported("4:2:2".to_owned()), "unsupported"),
        (Error::OutOfSurfaces, "malfunction"),
        (Error::Stalled("a decode".to_owned()), "malfunction"),
    ] {
        let said = error.to_string();
        assert_eq!(kind(video_error(error)), expected, "{said}");
    }
}

/// A 4:4:4 picture the GPU's gather writes lands in a tile right of the surface's first column in
/// its bottom row, though its chroma's whole last row runs past the surface: the gather's target
/// ends each plane with its last row's samples ([`gather_target`]), where a driver's write, of
/// whole rows, takes no such tile. A 2048x1536 `444v` surface's 512x512 tile at (512, 1024), as a
/// tile session places it; in memory a byte shorter than its chroma's last samples, refused.
#[test]
fn a_bottom_row_tile_right_of_the_first_column_is_a_gather_target() {
    use crate::graphics::vt::region_layout;
    use reims_vgpu_video::core::device_memory::{HostView, MemoryIdentity, MemoryLife};
    use reims_vgpu_video::core::surfaces::SurfaceError;
    use reims_vgpu_video::paravirt::TileRegion;

    /// Memory of a length, with no dma-buf or view.
    struct Length(MemoryLife, usize);

    impl DeviceMemory for Length {
        fn identity(&self) -> MemoryIdentity {
            self.0.identity()
        }

        fn length(&self) -> usize {
            self.1
        }

        fn pinnable_view(&self) -> Result<HostView, SurfaceError> {
            self.host_view()
        }
    }

    let (luma_pitch, chroma_pitch) = (2048, 4096);
    let chroma_at = luma_pitch * 1536;
    let length = chroma_at + chroma_pitch * 1536;
    let surface = SurfaceLayout {
        pixel_format: FourCc::new(*b"444v"),
        width: 2048,
        height: 1536,
        planes: vec![
            PlaneLayout {
                offset: 0,
                bytes_per_row: luma_pitch,
                width: 2048,
                height: 1536,
            },
            PlaneLayout {
                offset: chroma_at,
                bytes_per_row: chroma_pitch,
                width: 2048,
                height: 1536,
            },
        ],
        bytes_per_row: 0,
    };
    let region = TileRegion {
        source_x: 0,
        source_y: 0,
        width: 512,
        height: 512,
        x: 512,
        y: 1024,
    };
    let tile = region_layout(&surface, region).expect("the tile's part");
    let chroma = tile.planes[1].offset;
    assert_eq!(chroma, chroma_at + 1024 * chroma_pitch + 1024);
    let memory = Length(MemoryLife::new(), length);
    let rows_end = chroma + 512 * chroma_pitch;
    assert_eq!(
        GuestTarget::new(&tile, &memory).err(),
        Some(format!(
            "chroma: ends at {rows_end}, past the surface's {length} bytes"
        )),
        "a driver's target"
    );
    let target = gather_target(&tile, &memory).expect("the gather's target");
    let planes = target
        .planes()
        .map(|p| (p.offset, p.bytes_per_row, p.row_bytes, p.rows));
    let luma = 1024 * luma_pitch + 512;
    assert_eq!(
        planes,
        [
            (luma, luma_pitch, 512, 512),
            (chroma, chroma_pitch, 1024, 512),
        ]
    );
    let last = chroma + 511 * chroma_pitch + 1024;
    let short = Length(MemoryLife::new(), last - 1);
    assert_eq!(
        gather_target(&tile, &short).err(),
        Some(format!(
            "chroma: ends at {last}, past the surface's {} bytes",
            last - 1
        ))
    );
}
