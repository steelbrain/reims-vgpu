use std::sync::Arc;
use std::sync::atomic::Ordering;

use reims_vgpu_graphics::ops::video::{
    RGFX_VIDEO_ENCODE_OK, RGFX_VIDEO_ENCODE_OVERFLOW, RGFX_VIDEO_ENCODED_KEYFRAME,
    RGFX_VIDEO_ENCODED_PARAMETER_SETS, RgfxVideoEncodeResult,
};
use reims_vgpu_graphics::wire::{
    RGFX_VIDEO_DECODE, RGFX_VIDEO_FORMAT_NV12, RGFX_VIDEO_FORMAT_P010, RGFX_VIDEO_H264_HIGH,
    RGFX_VIDEO_H264_MAIN, RGFX_VIDEO_HEVC_MAIN, RGFX_VIDEO_HEVC_MAIN_10,
};
use reims_vgpu_video::codec::encode::{FrameRate, RateControl};
use reims_vgpu_video::core::runtime::{Runtime, StdRuntime};
use reims_vgpu_video::nvidia::{
    AnnexBCodec, AnnexBDecoder, Gpu, GpuSelector, OnDemand, Packet, encode_profiles, refused,
};
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::event::{EventRef, SharedEvent as _};
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::core::testkit::FakePlatform;
use zerocopy::FromBytes;

use super::super::super::decode::{GraphicsVideoSession, VideoEncode, VideoPlane};
use super::super::super::video_host::{H264_TOP_LEVEL, HEVC_TOP_LEVEL, HostEncodeSession};
use super::*;
use crate::graphics::video_choice::tested_gpu::Arm;
use crate::graphics::video_pass::STORAGE_PRIVATE;

/// Settings of a `width` by `height` stream of `profile` of `codec` at a constant QP.
fn settings(codec: u32, profile: u32, width: u32, height: u32) -> RgfxVideoEncodeSettings {
    RgfxVideoEncodeSettings {
        width,
        height,
        format: if profile == RGFX_VIDEO_HEVC_MAIN_10 && codec == RGFX_VIDEO_CODEC_HEVC {
            RGFX_VIDEO_FORMAT_P010
        } else {
            RGFX_VIDEO_FORMAT_NV12
        },
        profile,
        rate_control: RGFX_VIDEO_RATE_CQP,
        qp_i: 22,
        qp_p: 24,
        qp_b: 26,
        frame_rate_num: 30,
        frame_rate_den: 1,
        ..RgfxVideoEncodeSettings::default()
    }
}

/// NVENC's answer for `profile`: `min` to `max` pictures, CBR and VBR as given, several
/// references, and frames coded without advancing its state.
fn support(profile: Profile, min: u32, max: u32, cbr: bool) -> EncodeProfileSupport {
    EncodeProfileSupport {
        profile,
        min_width: min,
        min_height: min,
        max_width: max,
        max_height: max,
        constant_bit_rate: cbr,
        variable_bit_rate: true,
        max_references: 7,
        in_place: true,
    }
}

/// An encode entry codes frames in place where every profile of its codec does: where NVENC
/// refuses it for one (its caps, or the session `checked_in_place` makes), the codec's flag is
/// off, and the device answers no frame coded in place for it.
#[test]
fn frames_are_coded_in_place_where_every_profile_of_the_codec_is() {
    let mut main10 = support(Profile::HevcMain10, 129, 8192, true);
    main10.in_place = false;
    let supports = [
        support(Profile::H264Main, 145, 4096, true),
        support(Profile::H264High, 145, 4096, true),
        support(Profile::HevcMain, 129, 8192, true),
        main10,
    ];
    let entries = encode_caps_of(&supports);
    let flags = |supports: &[EncodeProfileSupport]| -> Vec<u32> {
        (entries.iter())
            .map(|e| encode_caps(e, supports).flags)
            .collect()
    };
    // Every encode entry takes frames in the guest's coding order.
    let both = RGFX_VIDEO_ENCODE_CAP_IN_PLACE | RGFX_VIDEO_ENCODE_CAP_REORDERED;
    let reordered = RGFX_VIDEO_ENCODE_CAP_REORDERED;
    let interactive = RGFX_VIDEO_ENCODE_CAP_INTERACTIVE;
    assert_eq!(flags(&supports), [both | interactive, reordered]);
    let mut all = supports;
    all[3].in_place = true;
    assert_eq!(flags(&all), [both | interactive, both]);
    let none = all.map(|s| EncodeProfileSupport {
        in_place: false,
        ..s
    });
    assert_eq!(flags(&none), [reordered | interactive, reordered]);
    let decode = RgfxVideoCodecCaps {
        direction: RGFX_VIDEO_DECODE,
        ..entries[0]
    };
    assert_eq!(encode_caps(&decode, &all).flags, 0);
}

/// A frame NVENC coded whose access unit the guest does not get, one that does not fit or whose
/// bitstream could not be read, has the next one made an IDR picture: it would predict from the
/// lost one, and the guest's stream would show wrong pictures up to the next keyframe, which a
/// stream with no interval never has. One the guest gets leaves the next as it comes.
#[test]
fn a_frame_after_one_the_guest_did_not_get_starts_afresh() {
    let packet = || {
        Ok(Packet {
            data: vec![7; 16],
            index: 3,
            picture_type: PictureType::Predicted,
            average_qp: 24,
        })
    };
    let unread = || {
        Err(reims_vgpu_video::nvidia::Error::Nvenc {
            call: "nvEncLockBitstream",
            status: 20,
            message: "NV_ENC_ERR_GENERIC".to_owned(),
        })
    };
    let mut key_next = false;
    let mut out = vec![0; 16];

    assert!(finish_frame(&mut key_next, unread(), &mut out).is_err());
    assert!(key_next, "after an access unit that could not be read");

    let got = finish_frame(&mut key_next, packet(), &mut out).expect("a frame that fits");
    assert!(!got.overflow);
    assert_eq!(out, [7; 16]);
    assert!(!key_next, "after one the guest got");

    let big = finish_frame(&mut key_next, packet(), &mut vec![0; 8]).expect("its size");
    assert!(big.overflow);
    assert!(key_next, "after one that did not fit");
}

/// An entry for each codec: its profiles, its formats, the least of their sizes and
/// references, and the codec's top level.
#[test]
fn an_entry_for_each_codec_nvenc_encodes() {
    let mut main10 = support(Profile::HevcMain10, 129, 8192, true);
    main10.max_references = 1;
    let supports = [
        support(Profile::H264Main, 33, 4096, true),
        support(Profile::H264High, 145, 4096, true),
        support(Profile::HevcMain, 65, 8192, true),
        main10,
    ];
    let entries = encode_caps_of(&supports);
    assert_eq!(entries.len(), 2);
    let (h264, hevc) = (&entries[0], &entries[1]);
    assert_eq!(
        (h264.codec, h264.direction),
        (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_ENCODE)
    );
    assert_eq!(h264.profiles, RGFX_VIDEO_H264_MAIN | RGFX_VIDEO_H264_HIGH);
    assert_eq!(h264.formats, RGFX_VIDEO_FORMAT_NV12);
    assert_eq!((h264.min_size, h264.max_size), ([145; 2], [4096; 2]));
    assert_eq!((h264.max_references, h264.max_dpb_pictures), (7, 8));
    assert_eq!(h264.max_level, H264_TOP_LEVEL);
    assert_eq!(h264.bitstream_alignment, 0);
    assert_eq!(hevc.codec, RGFX_VIDEO_CODEC_HEVC);
    assert_eq!(
        hevc.profiles,
        RGFX_VIDEO_HEVC_MAIN | RGFX_VIDEO_HEVC_MAIN_10
    );
    assert_eq!(
        hevc.formats,
        RGFX_VIDEO_FORMAT_NV12 | RGFX_VIDEO_FORMAT_P010
    );
    assert_eq!((hevc.min_size, hevc.max_size), ([129; 2], [8192; 2]));
    assert_eq!((hevc.max_references, hevc.max_dpb_pictures), (1, 2));
    assert_eq!(hevc.max_level, HEVC_TOP_LEVEL);
    assert!(encode_caps_of(&[]).is_empty());
}

/// An encode entry takes CQP, and CBR and VBR where NVENC lists them for every profile of its
/// codec, and no B-frames; a decode entry takes nothing.
#[test]
fn an_entry_s_rate_controls_are_cqp_and_what_nvenc_lists() {
    let supports = [
        support(Profile::H264High, 145, 4096, true),
        support(Profile::HevcMain, 129, 8192, false),
    ];
    let entries = encode_caps_of(&supports);
    let all = (1 << RGFX_VIDEO_RATE_CQP) | (1 << RGFX_VIDEO_RATE_CBR) | (1 << RGFX_VIDEO_RATE_VBR);
    let h264 = encode_caps(&entries[0], &supports);
    assert_eq!((h264.rate_controls, h264.max_b_frames), (all, 0));
    let hevc = encode_caps(&entries[1], &supports);
    assert_eq!(hevc.rate_controls, all & !(1 << RGFX_VIDEO_RATE_CBR));
    let decode = RgfxVideoCodecCaps {
        direction: RGFX_VIDEO_DECODE,
        ..entries[0]
    };
    assert_eq!(
        encode_caps(&decode, &supports),
        RgfxVideoEncodeCaps::default()
    );
}

/// The NVIDIA crate's settings of the wire's: the profile of each bit, 30 frames a second where
/// it says none, a VBR's peak 1.05 times its average where it sets none, a second's buffer
/// where it gives no window, the level, entropy, keyframe interval and colour as given, and preset
/// P1 for quality up to 50 and P1 to P7 over 50 to 100.
#[test]
fn the_nvenc_settings_of_the_wire_s() {
    let base = settings(RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_HIGH, 1920, 1080);
    let made = params_of(RGFX_VIDEO_CODEC_H264, &base).unwrap();
    assert_eq!(made.profile, Profile::H264High);
    assert_eq!((made.width, made.height), (1920, 1080));
    assert_eq!(made.frame_rate, FrameRate::new(30, 1));
    assert_eq!(
        made.rate_control,
        RateControl::ConstantQp {
            intra: 22,
            predicted: 24,
            bidirectional: 26
        }
    );
    assert_eq!(made.buffer_milliseconds, 1000);
    assert_eq!((made.gop_length, made.level), (None, None));
    assert_eq!(
        (made.cabac, made.colour, made.full_range),
        (None, None, false)
    );
    assert_eq!((made.preset, made.tuning), (1, Tuning::HighQuality));
    assert!(!made.coding_order);
    let reordered = RgfxVideoEncodeSettings {
        flags: RGFX_VIDEO_ENCODE_REORDERED,
        ..base
    };
    let made_reordered = params_of(RGFX_VIDEO_CODEC_H264, &reordered).unwrap();
    assert!(made_reordered.coding_order);
    let made = params_of(
        RGFX_VIDEO_CODEC_H264,
        &RgfxVideoEncodeSettings {
            rate_control: RGFX_VIDEO_RATE_VBR,
            average_bitrate: 8_000_000,
            max_bitrate_window_ms: 500,
            frame_rate_num: 0,
            level: 40,
            entropy: RGFX_VIDEO_ENTROPY_CAVLC,
            key_frame_interval: 60,
            color_primaries: 1,
            transfer: 1,
            matrix: 1,
            full_range: 1,
            quality: 50,
            ..base
        },
    )
    .unwrap();
    assert_eq!(
        made.rate_control,
        RateControl::VariableBitRate {
            average_bits_per_second: 8_000_000,
            peak_bits_per_second: 8_400_000
        }
    );
    assert_eq!(made.frame_rate, FrameRate::new(30, 1));
    assert_eq!(made.buffer_milliseconds, 500);
    assert_eq!((made.gop_length, made.level), (Some(60), Some(40)));
    assert_eq!(made.cabac, Some(false));
    assert_eq!((made.colour, made.full_range), (Some((1, 1, 1)), true));
    assert_eq!(made.preset, 1);
    let made = params_of(
        RGFX_VIDEO_CODEC_H264,
        &RgfxVideoEncodeSettings {
            rate_control: RGFX_VIDEO_RATE_CBR,
            average_bitrate: 1 << 40,
            entropy: RGFX_VIDEO_ENTROPY_CABAC,
            quality: 100,
            ..base
        },
    )
    .unwrap();
    assert_eq!(
        made.rate_control,
        RateControl::ConstantBitRate {
            bits_per_second: u32::MAX
        }
    );
    assert_eq!((made.cabac, made.preset), (Some(true), 7));
    let hevc = settings(RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_HEVC_MAIN_10, 1920, 1080);
    let made = params_of(RGFX_VIDEO_CODEC_HEVC, &hevc).unwrap();
    assert_eq!(made.profile, Profile::HevcMain10);
    assert!(params_of(RGFX_VIDEO_CODEC_HEVC, &base).is_err());
    assert_eq!(
        [0, 25, 50, 54, 55, 62, 63, 91, 95, 96, 100, 1000].map(preset_of),
        [1, 1, 1, 1, 2, 2, 3, 6, 6, 7, 7, 7]
    );
}

/// `MTLResourceStorageModeShared`.
const SHARED: u64 = 0;

/// The four-byte start code NVENC puts before each NAL unit.
const START_CODE: [u8; 4] = [0, 0, 0, 1];

/// The NAL units of an Annex-B access unit of `codec`, in order: each one's type and its bytes
/// from its header on.
fn nal_units(codec: u32, au: &[u8]) -> Vec<(u8, &[u8])> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= au.len() {
        if au[i..i + 3] == [0, 0, 1] {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    (starts.iter().enumerate())
        .map(|(n, &at)| {
            let end = starts.get(n + 1).map_or(au.len(), |&next| {
                let mut end = next - 3;
                while end > at && au[end - 1] == 0 {
                    end -= 1;
                }
                end
            });
            let unit = &au[at..end];
            let kind = if codec == RGFX_VIDEO_CODEC_H264 {
                unit[0] & 0x1f
            } else {
                (unit[0] >> 1) & 0x3f
            };
            (kind, unit)
        })
        .collect()
}

/// The parameter set types of `codec`: H.264's SPS and PPS, HEVC's VPS, SPS and PPS.
fn parameter_set_types(codec: u32) -> &'static [u8] {
    if codec == RGFX_VIDEO_CODEC_H264 {
        &[7, 8]
    } else {
        &[32, 33, 34]
    }
}

/// Sample `x`, `y` of plane `plane` (0 luma, 1 chroma, its pairs of samples a pixel each) of
/// frame `n`: smooth gradients that move, with a square that moves faster, in 8 bits.
fn sample(plane: usize, x: usize, y: usize, n: usize) -> u8 {
    let square = (x / 2 + 3 * n) % 160 < 48 && (y + 2 * n) % 120 < 48;
    let value = match plane {
        0 => 32 + (x + 2 * n) % 160 + (y + n) % 32,
        _ if x % 2 == 0 => 96 + (x / 4 + n) % 64,
        _ => 128 + (y / 2 + n) % 48,
    };
    u8::try_from(if square {
        255 - value.min(255)
    } else {
        value.min(255)
    })
    .unwrap_or(255)
}

/// Writes frame `n` of `settings`' size into `source`, its luma at 0 and its chroma at
/// `chroma_at`, rows `pitch` apart, at its format's bytes a sample (P010's high bits).
fn write_frame(
    source: &<FakePlatform as Platform>::Buffer,
    settings: &RgfxVideoEncodeSettings,
    pitch: usize,
    chroma_at: usize,
    n: usize,
) {
    write_planes::<FakePlatform>(source, settings, [(0, pitch), (chroma_at, pitch)], n);
}

/// Writes frame `n` of `settings`' size into `source`, a Shared buffer, its luma and its chroma
/// each at its (first byte, bytes from one row to the next) in `planes`, at its format's bytes
/// a sample (P010's high bits).
fn write_planes<P: Platform>(
    source: &P::Buffer,
    settings: &RgfxVideoEncodeSettings,
    planes: [(usize, usize); 2],
    n: usize,
) {
    let (w, h) = (settings.width as usize, settings.height as usize);
    let wide = settings.format == RGFX_VIDEO_FORMAT_P010;
    // SAFETY: the Shared buffer holds the luma's and chroma's rows at their pitches (the
    // caller's sizes), and nothing reads it until the encode that follows.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(source.contents().as_ptr::<u8>(), source.length() as usize)
    };
    for (plane, (at, pitch), rows) in [(0, planes[0], h), (1, planes[1], h / 2)] {
        for y in 0..rows {
            let row = &mut bytes[at + y * pitch..];
            for x in 0..w {
                let v = sample(plane, x, y, n);
                if wide {
                    row[2 * x..2 * x + 2].copy_from_slice(&(u16::from(v) << 8).to_le_bytes());
                } else {
                    row[x] = v;
                }
            }
        }
    }
}

/// The PSNR, in dB, of `got`'s rows, `bytes_per_row` apart, of plane `plane` of frame `n`, `w`
/// samples by `rows`, against the frame as [`sample`] makes it, at 8 bits (P010's high byte).
fn psnr(
    got: &[u8],
    bytes_per_row: usize,
    plane: usize,
    n: usize,
    w: usize,
    rows: usize,
    wide: bool,
) -> f64 {
    let mut squared = 0f64;
    for y in 0..rows {
        for x in 0..w {
            let at = y * bytes_per_row + if wide { 2 * x + 1 } else { x };
            let diff = f64::from(got[at]) - f64::from(sample(plane, x, y, n));
            squared += diff * diff;
        }
    }
    let mse = squared / (w * rows) as f64;
    if mse == 0.0 {
        return f64::INFINITY;
    }
    10.0 * (255.0f64 * 255.0 / mse).log10()
}

/// The least PSNR each plane of each decoded frame must reach, in dB, at QP 22 and 24.
const LEAST_PSNR: f64 = 35.0;

/// On the NVIDIA host, each codec and profile NVENC encodes, through an encode session of the
/// arm's: 30 frames of a moving picture at 1280x720 at a constant QP, H.264 High at level 4.0.
/// The first access unit, a forced one (frame 10) and the one after an access unit past its
/// capacity (frame 20, 16 bytes) are IDR pictures with their parameter sets first, Annex B; the
/// rest are P pictures with none, a change of QP (frame 15) among them. Each written access
/// unit decodes back on NVDEC to a picture whose planes reach [`LEAST_PSNR`] against the frame.
/// Settings NVENC cannot take are refused.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn each_profile_encodes_through_a_session_and_decodes_back_on_nvdec() {
    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let runtime: Arc<dyn Runtime> = StdRuntime::shared();
    let supports = encode_profiles(Arc::clone(&gpu)).expect("NVENC's profiles");
    let entries = encode_caps_of(&supports);
    let h264 = (entries.iter())
        .find(|e| e.codec == RGFX_VIDEO_CODEC_H264)
        .expect("an H.264 encode entry");
    assert_ne!(h264.profiles & RGFX_VIDEO_H264_HIGH, 0, "{h264:?}");
    let p = FakePlatform::new();
    let (width, height) = (1280u32, 720u32);
    for entry in &entries {
        let caps = encode_caps(entry, &supports);
        eprintln!("NVENC's entry {entry:?}, {caps:?}");
        assert_ne!(caps.rate_controls & (1 << RGFX_VIDEO_RATE_CQP), 0);
        for bit in (0..32)
            .map(|b| 1u32 << b)
            .filter(|b| entry.profiles & b != 0)
        {
            let what = format!("codec {} profile {bit:#x}", entry.codec);
            let mut s = settings(entry.codec, bit, width, height);
            if bit == RGFX_VIDEO_H264_HIGH && entry.codec == RGFX_VIDEO_CODEC_H264 {
                s.level = 40;
            }
            let encoder = NvencHostEncoder::<FakePlatform>::new(
                &gpu,
                entry.codec,
                &supports,
                entry,
                &caps,
                Err("the fake's buffers export nothing".to_owned()),
            );
            for refused in [
                RgfxVideoEncodeSettings { b_frames: 1, ..s },
                RgfxVideoEncodeSettings {
                    width: entry.max_size[0] + 2,
                    ..s
                },
            ] {
                assert!(
                    encoder.checks.check(&refused).is_err(),
                    "{what}: {refused:?}"
                );
            }
            encoder.checks.check(&s).expect("settings NVENC takes");
            let session = HostEncodeSession::<FakePlatform>::new(
                &p.device(),
                StdRuntime::shared(),
                entry.codec,
                "NVENC",
                Box::new(encoder),
            )
            .expect("a session");
            let event = match session.event() {
                EventRef::Shared(event) => event,
                EventRef::Event(_) => panic!("a plain event"),
            };
            let wide = s.format == RGFX_VIDEO_FORMAT_P010;
            let row = width as usize * if wide { 2 } else { 1 };
            let pitch = row.next_multiple_of(256);
            let chroma_at = pitch * height as usize;
            let len = (chroma_at + pitch * height as usize / 2) as u64;
            let buffer = |len| {
                p.device()
                    .new_buffer_of_length(len, SHARED)
                    .expect("a buffer")
            };
            let source = buffer(len);
            let (bitstream, result) = (buffer(4 << 20), buffer(64));
            let plane = |offset, rows| VideoPlane {
                buffer: &source,
                offset,
                bytes_per_row: pitch as u64,
                row_bytes: row as u64,
                width: u64::from(width),
                height: rows,
                cached: false,
                pages: None,
                cache: None,
                image: None,
                surface: None,
                #[cfg(windows)]
                drawn: None,
            };
            let mut decoder = AnnexBDecoder::new(
                &gpu,
                if entry.codec == RGFX_VIDEO_CODEC_H264 {
                    AnnexBCodec::H264
                } else {
                    AnnexBCodec::Hevc
                },
                &runtime,
            );
            let sets = parameter_set_types(entry.codec);
            let mut least = f64::INFINITY;
            for n in 0..30u64 {
                write_frame(&source, &s, pitch, chroma_at, n as usize);
                let frame_settings = match n {
                    0 => Some(s),
                    15 => Some(RgfxVideoEncodeSettings { qp_p: 26, ..s }),
                    _ => None,
                };
                if let Some(settings) = &frame_settings {
                    (session.encode_settings(settings)).expect("settings the session takes");
                }
                let encode = VideoEncode {
                    luma: plane(0, u64::from(height)),
                    chroma: plane(chroma_at as u64, u64::from(height / 2)),
                    bitstream: &bitstream,
                    bitstream_offset: 0,
                    bitstream_capacity: if n == 20 { 16 } else { 4 << 20 },
                    result: &result,
                    result_offset: 0,
                    frame_index: n,
                    force_keyframe: n == 10,
                    in_place: false,
                };
                let value = session
                    .encode(&encode)
                    .expect("an encode the session takes");
                assert!(
                    event.wait_until_signaled_value(value, 10_000),
                    "{what} frame {n}"
                );
                // SAFETY: the fake's Shared buffers hold their bytes, which the session wrote
                // before its signal and writes no more until the next encode.
                let (result_bytes, au) = unsafe {
                    (
                        std::slice::from_raw_parts(result.contents().as_ptr::<u8>(), 32),
                        std::slice::from_raw_parts(bitstream.contents().as_ptr::<u8>(), 4 << 20),
                    )
                };
                let r = RgfxVideoEncodeResult::read_from_bytes(result_bytes).expect("a result");
                let what = format!("{what} frame {n}: {r:?}");
                assert_eq!(r.frame_index, n, "{what}");
                if n == 20 {
                    assert_eq!(r.status, RGFX_VIDEO_ENCODE_OVERFLOW, "{what}");
                    assert!(r.bitstream_size > 16, "{what}");
                    continue;
                }
                assert_eq!(r.status, RGFX_VIDEO_ENCODE_OK, "{what}");
                let au = &au[..r.bitstream_size as usize];
                let units = nal_units(entry.codec, au);
                let types: Vec<u8> = units.iter().map(|(t, _)| *t).collect();
                assert_eq!(au.get(..4), Some(&START_CODE[..]), "{what}");
                if matches!(n, 0 | 10 | 21) {
                    assert_eq!(
                        r.flags,
                        RGFX_VIDEO_ENCODED_KEYFRAME | RGFX_VIDEO_ENCODED_PARAMETER_SETS,
                        "{what}"
                    );
                    assert_eq!(r.picture_type, RGFX_VIDEO_PICTURE_I, "{what}");
                    assert_eq!(types.get(..sets.len()), Some(sets), "{what}: {types:?}");
                } else {
                    assert_eq!(r.flags, 0, "{what}");
                    assert_eq!(r.picture_type, RGFX_VIDEO_PICTURE_P, "{what}");
                    assert!(!types.iter().any(|t| sets.contains(t)), "{what}: {types:?}");
                }
                if n == 0 {
                    if s.level == 40 {
                        // The SPS: its header, profile_idc (High's 100), its constraint flags
                        // and level_idc (4.0's 40).
                        let sps = units[0].1;
                        assert_eq!((sps[1], sps[3]), (100, 40), "{what}: {:02x?}", &sps[..4]);
                    }
                    let mut parameter_sets = Vec::new();
                    for (_, unit) in units.iter().filter(|(t, _)| sets.contains(t)) {
                        parameter_sets.extend_from_slice(&START_CODE);
                        parameter_sets.extend_from_slice(unit);
                    }
                    decoder
                        .parameter_sets(&parameter_sets)
                        .expect("the parameter sets");
                }
                let picture = (decoder.decode(au)).expect("a decode").expect("a picture");
                let read = picture.read_back((width, height)).expect("a read back");
                for (plane, read) in read.planes().iter().enumerate() {
                    let rows = read.rows as usize;
                    assert_eq!(rows, height as usize >> plane, "{what}");
                    let db = psnr(
                        read.bytes,
                        read.bytes_per_row,
                        plane,
                        n as usize,
                        width as usize,
                        rows,
                        wide,
                    );
                    least = least.min(db);
                    assert!(db >= LEAST_PSNR, "{what}: plane {plane} at {db:.1} dB");
                }
            }
            eprintln!("{what}: the least PSNR of a plane {least:.1} dB");
            drop(session);
        }
    }
}

/// The GPU-wide count includes other processes. A screen recorder can
/// have a session open throughout an otherwise isolated test. Require
/// the exact pre-test count, including zero on a dedicated GPU.
fn session_count(gpu: &Gpu) -> Option<u32> {
    let sessions = std::process::Command::new("nvidia-smi")
        .args([
            "-i",
            &gpu.info().pci_bus_id,
            "--query-gpu=encoder.stats.sessionCount",
            "--format=csv,noheader,nounits",
        ])
        .output();
    match sessions {
        Ok(out) => {
            assert!(
                out.status.success(),
                "nvidia-smi could not query the opened GPU"
            );
            let count = String::from_utf8_lossy(&out.stdout);
            Some(count.trim().parse().expect("one GPU's NVENC session count"))
        }
        Err(e) => {
            eprintln!("no nvidia-smi to count NVENC sessions: {e}");
            None
        }
    }
}

/// The device-start check returns every NVENC session it takes, and says,
/// five times over, how long it took. Run alone as the count is the GPU's.
#[test]
#[ignore = "needs an NVIDIA GPU, and a measurement: run it alone on the NVIDIA host"]
#[allow(clippy::disallowed_methods)] // a measurement: the wall clock's time
fn the_in_place_check_leaves_no_nvenc_session() {
    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let before = session_count(&gpu);
    let supports = encode_profiles(Arc::clone(&gpu)).expect("NVENC's profiles");
    let mut took = Vec::new();
    for _ in 0..5 {
        let start = std::time::Instant::now();
        let checked = checked_in_place(&(&gpu).into(), supports.clone());
        took.push(start.elapsed().as_secs_f64() * 1000.0);
        assert!(checked.iter().all(|s| s.in_place), "{checked:?}");
    }
    took.sort_by(f64::total_cmp);
    eprintln!(
        "the in-place check took {took:.1?} ms, median {:.1} ms",
        took[2]
    );
    let after = session_count(&gpu);
    eprintln!("NVENC sessions on the GPU before {before:?}, after {after:?}");
    assert_eq!(
        after, before,
        "the in-place check left the GPU's session count changed"
    );
}

/// On the NVIDIA host, each codec and profile NVENC encodes, which codes frames in place there
/// (`checked_in_place`; the test fails where it does not), through an encode session of the
/// arm's, 1280x720 at a constant QP: frames coded again in place of the last at a higher QP, as
/// AppleGVA's limiter codes them (the IDR picture once more, frame 5 twice and frame 9 once),
/// each try its frame's, of its picture type. The last try of each frame makes the stream,
/// which decodes back on NVDEC, every frame to a picture whose planes reach [`LEAST_PSNR`]
/// against it. A frame coded in place of another frame is refused, the guest drops the frame it
/// was to replace, and the next frame is coded from NVENC's state before that one.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn frames_coded_in_place_decode_back_on_nvdec() {
    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let runtime: Arc<dyn Runtime> = StdRuntime::shared();
    let supports = checked_in_place(
        &(&gpu).into(),
        encode_profiles(Arc::clone(&gpu)).expect("NVENC's profiles"),
    );
    let entries = encode_caps_of(&supports);
    let p = FakePlatform::new();
    let (width, height) = (1280u32, 720u32);
    // (frame, in place, QP) of each try, and the frame refused in place of frame 11.
    let tries: Vec<(u64, bool, u32)> = vec![
        (0, false, 22),
        (0, true, 24),
        (1, false, 22),
        (2, false, 22),
        (3, false, 22),
        (4, false, 22),
        (5, false, 22),
        (5, true, 24),
        (5, true, 26),
        (6, false, 22),
        (7, false, 22),
        (8, false, 22),
        (9, false, 22),
        (9, true, 24),
        (10, false, 22),
        (11, false, 22),
        (12, true, 22),
        (12, false, 22),
        (13, false, 22),
    ];
    for entry in &entries {
        let caps = encode_caps(entry, &supports);
        assert_ne!(caps.flags & RGFX_VIDEO_ENCODE_CAP_IN_PLACE, 0, "{entry:?}");
        for bit in (0..32)
            .map(|b| 1u32 << b)
            .filter(|b| entry.profiles & b != 0)
        {
            let what = format!("codec {} profile {bit:#x}", entry.codec);
            let s = settings(entry.codec, bit, width, height);
            let encoder = NvencHostEncoder::<FakePlatform>::new(
                &gpu,
                entry.codec,
                &supports,
                entry,
                &caps,
                Err("the fake's buffers export nothing".to_owned()),
            );
            let session = HostEncodeSession::<FakePlatform>::new(
                &p.device(),
                StdRuntime::shared(),
                entry.codec,
                "NVENC",
                Box::new(encoder),
            )
            .expect("a session");
            let event = match session.event() {
                EventRef::Shared(event) => event,
                EventRef::Event(_) => panic!("a plain event"),
            };
            let wide = s.format == RGFX_VIDEO_FORMAT_P010;
            let row = width as usize * if wide { 2 } else { 1 };
            let pitch = row.next_multiple_of(256);
            let chroma_at = pitch * height as usize;
            let len = (chroma_at + pitch * height as usize / 2) as u64;
            let buffer = |len| {
                p.device()
                    .new_buffer_of_length(len, SHARED)
                    .expect("a buffer")
            };
            let source = buffer(len);
            let (bitstream, result) = (buffer(4 << 20), buffer(64));
            let plane = |offset, rows| VideoPlane {
                buffer: &source,
                offset,
                bytes_per_row: pitch as u64,
                row_bytes: row as u64,
                width: u64::from(width),
                height: rows,
                cached: false,
                pages: None,
                cache: None,
                image: None,
                surface: None,
                #[cfg(windows)]
                drawn: None,
            };
            let mut qp = None;
            // The last try of each frame: its access unit.
            let mut stream: Vec<(u64, Vec<u8>)> = Vec::new();
            for (n, &(index, in_place, at)) in tries.iter().enumerate() {
                write_frame(&source, &s, pitch, chroma_at, index as usize);
                let changed = qp != Some(at);
                qp = Some(at);
                let frame_settings = changed.then_some(RgfxVideoEncodeSettings {
                    qp_i: at,
                    qp_p: at,
                    ..s
                });
                if let Some(settings) = &frame_settings {
                    (session.encode_settings(settings)).expect("settings the session takes");
                }
                let encode = VideoEncode {
                    luma: plane(0, u64::from(height)),
                    chroma: plane(chroma_at as u64, u64::from(height / 2)),
                    bitstream: &bitstream,
                    bitstream_offset: 0,
                    bitstream_capacity: 4 << 20,
                    result: &result,
                    result_offset: 0,
                    frame_index: index,
                    force_keyframe: false,
                    in_place,
                };
                let value = session
                    .encode(&encode)
                    .expect("an encode the session takes");
                assert!(
                    event.wait_until_signaled_value(value, 10_000),
                    "{what} try {n}"
                );
                // SAFETY: the fake's Shared buffers hold their bytes, which the session wrote
                // before its signal and writes no more until the next encode.
                let (result_bytes, au) = unsafe {
                    (
                        std::slice::from_raw_parts(result.contents().as_ptr::<u8>(), 32),
                        std::slice::from_raw_parts(bitstream.contents().as_ptr::<u8>(), 4 << 20),
                    )
                };
                let r = RgfxVideoEncodeResult::read_from_bytes(result_bytes).expect("a result");
                let what = format!("{what} try {n}: {r:?}");
                if index == 12 && in_place {
                    // Refused: the guest has dropped frame 11, which it asked to replace, and
                    // frame 12 is coded from NVENC's state before it.
                    assert_ne!(r.status, RGFX_VIDEO_ENCODE_OK, "{what}");
                    assert_eq!(stream.pop().map(|(index, _)| index), Some(11), "{what}");
                    continue;
                }
                assert_eq!(r.status, RGFX_VIDEO_ENCODE_OK, "{what}");
                assert_eq!(r.frame_index, index, "{what}");
                let key = index == 0;
                assert_eq!(
                    r.picture_type,
                    if key {
                        RGFX_VIDEO_PICTURE_I
                    } else {
                        RGFX_VIDEO_PICTURE_P
                    },
                    "{what}"
                );
                let au = au[..r.bitstream_size as usize].to_vec();
                if in_place {
                    let last = stream.last_mut().expect("a frame before");
                    assert_eq!(last.0, index, "{what}");
                    last.1 = au;
                } else {
                    stream.push((index, au));
                }
            }
            drop(session);
            assert_eq!(stream.len(), 13, "{what}");
            let mut decoder = AnnexBDecoder::new(
                &gpu,
                if entry.codec == RGFX_VIDEO_CODEC_H264 {
                    AnnexBCodec::H264
                } else {
                    AnnexBCodec::Hevc
                },
                &runtime,
            );
            let sets = parameter_set_types(entry.codec);
            let mut parameter_sets = Vec::new();
            for (_, unit) in nal_units(entry.codec, &stream[0].1)
                .iter()
                .filter(|(t, _)| sets.contains(t))
            {
                parameter_sets.extend_from_slice(&START_CODE);
                parameter_sets.extend_from_slice(unit);
            }
            decoder
                .parameter_sets(&parameter_sets)
                .expect("the parameter sets");
            let mut least = f64::INFINITY;
            for (index, au) in &stream {
                let picture = (decoder.decode(au)).expect("a decode").expect("a picture");
                let read = picture.read_back((width, height)).expect("a read back");
                for (plane, read) in read.planes().iter().enumerate() {
                    let rows = read.rows as usize;
                    let db = psnr(
                        read.bytes,
                        read.bytes_per_row,
                        plane,
                        *index as usize,
                        width as usize,
                        rows,
                        wide,
                    );
                    least = least.min(db);
                    assert!(
                        db >= LEAST_PSNR,
                        "{what} frame {index}: plane {plane} at {db:.1} dB"
                    );
                }
            }
            eprintln!("{what}: the least PSNR of a plane {least:.1} dB");
        }
    }
}

/// A layout of a frame's source in [`each_frame_filled_by_the_gpu_encodes_as_uploaded_on_rt`]:
/// where its planes lie and their pitches.
struct Layout {
    what: &'static str,
    /// In a device cache (a Private buffer, written by a copy from a Shared one) rather than in
    /// pages.
    cached: bool,
    /// Each plane's (first byte, bytes from one row to the next).
    planes: [(usize, usize); 2],
}

/// Each frame the GPU fills encodes as the same frame uploaded: its input is a buffer of rt's
/// exported block, which each frame's blit releases to CUDA after its copies (`fill`'s module doc).
/// The rt device must be of a GPU the arm runs on (`video_choice::tested_gpu::check_rt`).
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn each_frame_filled_by_the_gpu_encodes_as_uploaded_on_rt() {
    use reims_vgpu_vulkan::RtPlatform;

    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::Nvidia);
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let gpu = crate::graphics::video_choice::rt_nvidia_gpu(&device);
        let video = super::super::NvidiaVideo::<RtPlatform>::new(&device, gpu, &runtime)
            .expect("NVENC on the GPU");
        assert!(video.imports().is_some(), "CUDA imports no rt export");
        frames_filled_by_the_gpu_encode_as_uploaded(&device, &video);
    });
}

/// The body of the fill tests, on `P`'s `device`, NVENC's arm on it `video`.
fn frames_filled_by_the_gpu_encode_as_uploaded<P: Platform>(
    device: &P::Device,
    video: &super::super::NvidiaVideo<P>,
) {
    use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
    use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
    use reims_vgpu_vulkan::core::platform::types::CommandBufferStatus;

    let queue = device.new_command_queue().expect("a command queue");
    let (width, height) = (1920u32, 1080u32);
    let layouts = [
        Layout {
            what: "pages at one pitch",
            cached: false,
            planes: [(0x20, 2048), (0x20 + 2048 * 1080, 2048)],
        },
        Layout {
            what: "a device cache at two pitches",
            cached: true,
            planes: [(0, 1984), (1984 * 1080, 2112)],
        },
    ];
    for (codec, profile) in [
        (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_HIGH),
        (RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_HEVC_MAIN),
    ] {
        let entry = (video.encode.iter())
            .find(|e| e.codec == codec)
            .expect("an encode entry");
        let caps = encode_caps(entry, &video.encoders);
        let s = settings(codec, profile, width, height);
        for layout in &layouts {
            let what = format!("codec {codec} profile {profile:#x}, {}", layout.what);
            let [_, (chroma_at, chroma_pitch)] = layout.planes;
            let len = (chroma_at + chroma_pitch * height as usize / 2) as u64;
            let buffer =
                |len, options| device.new_buffer_of_length(len, options).expect("a buffer");
            let staging = buffer(len, SHARED);
            let cache = buffer(len, STORAGE_PRIVATE);
            let source = if layout.cached { &cache } else { &staging };
            let (bitstream, result) = (buffer(4 << 20, SHARED), buffer(64, SHARED));
            let plane = |(offset, pitch): (usize, usize), rows| VideoPlane {
                buffer: source,
                offset: offset as u64,
                bytes_per_row: pitch as u64,
                row_bytes: u64::from(width),
                width: u64::from(width),
                height: rows,
                cached: layout.cached,
                pages: None,
                cache: None,
                image: None,
                surface: None,
                #[cfg(windows)]
                drawn: None,
            };
            let mut streams = Vec::new();
            for filled in [false, true] {
                let filler = if filled {
                    Ok(Filler::new(&video.splits, video.lease(), &video.runtime))
                } else {
                    Err("uploaded by the test".to_owned())
                };
                let encoder = NvencHostEncoder::<P>::new(
                    video.lease(),
                    codec,
                    &video.encoders,
                    entry,
                    &caps,
                    filler,
                );
                let encoder = Arc::new(Mutex::new(encoder));
                let session = HostEncodeSession::<P>::new(
                    device,
                    Arc::clone(&video.runtime),
                    codec,
                    "NVENC",
                    Box::new(Arc::clone(&encoder)),
                )
                .expect("a session");
                let event = match session.event() {
                    EventRef::Shared(event) => event,
                    EventRef::Event(_) => panic!("a plain event"),
                };
                let mut units = Vec::new();
                for n in 0..12u64 {
                    write_planes::<P>(&staging, &s, layout.planes, n as usize);
                    if layout.cached {
                        let cb = queue.command_buffer().expect("a command buffer");
                        let blit = cb.blit_encoder().expect("a blit encoder");
                        let copy = BlitCmd::CopyBufferToBuffer {
                            source_buffer: Some(&staging),
                            source_offset: 0,
                            destination_buffer: Some(&cache),
                            destination_offset: 0,
                            size: len,
                        };
                        blit.encode(copy).go_on();
                        blit.encode(BlitCmd::EndEncoding).go_on();
                        cb.commit().expect("its commit");
                        cb.wait_until_completed();
                        assert_eq!(cb.status(), CommandBufferStatus::COMPLETED);
                    }
                    let frame_settings = (n == 0).then_some(s);
                    if let Some(settings) = &frame_settings {
                        (session.encode_settings(settings)).expect("settings the session takes");
                    }
                    let encode = VideoEncode {
                        luma: plane(layout.planes[0], u64::from(height)),
                        chroma: plane(layout.planes[1], u64::from(height / 2)),
                        bitstream: &bitstream,
                        bitstream_offset: 0,
                        bitstream_capacity: 4 << 20,
                        result: &result,
                        result_offset: 0,
                        frame_index: n,
                        force_keyframe: n == 6,
                        in_place: false,
                    };
                    let value = session
                        .encode(&encode)
                        .expect("an encode the session takes");
                    assert!(
                        event.wait_until_signaled_value(value, 10_000),
                        "{what} frame {n}"
                    );
                    // SAFETY: the Shared buffers hold their bytes, which the session wrote
                    // before its signal and writes no more until the next encode.
                    let (result_bytes, au) = unsafe {
                        (
                            std::slice::from_raw_parts(result.contents().as_ptr::<u8>(), 32),
                            std::slice::from_raw_parts(
                                bitstream.contents().as_ptr::<u8>(),
                                4 << 20,
                            ),
                        )
                    };
                    let r = RgfxVideoEncodeResult::read_from_bytes(result_bytes).expect("a result");
                    assert_eq!(r.status, RGFX_VIDEO_ENCODE_OK, "{what} frame {n}: {r:?}");
                    units.push(au[..r.bitstream_size as usize].to_vec());
                }
                drop(session);
                let fills = &encoder.lock().fills;
                let count = fills.filler.as_ref().map(Filler::filled);
                if filled {
                    assert_eq!(count, Ok(12), "{what}: frames the GPU filled");
                }
                streams.push(units);
            }
            let [uploaded, filled] = [&streams[0], &streams[1]];
            for (n, (up, gpu)) in uploaded.iter().zip(filled).enumerate() {
                let first = up.iter().zip(gpu.iter()).position(|(a, b)| a != b);
                assert!(
                    up == gpu,
                    "{what} frame {n}: {} bytes uploaded, {} filled, first differing at {first:?}",
                    up.len(),
                    gpu.len()
                );
            }
            eprintln!(
                "{what}: {} access units equal, {} bytes",
                filled.len(),
                filled.iter().map(Vec::len).sum::<usize>()
            );
        }
    }
}

/// [`a_frame_refused_in_place_leaves_the_gpu_fill_on`] on the rt platform, whose exported
/// buffers CUDA imports (`fill`'s module doc). The rt device must be of a GPU the arm runs on
/// (`video_choice::tested_gpu::check_rt`), and its NVENC must code frames in place.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_frame_refused_in_place_leaves_the_gpu_fill_on_rt() {
    use reims_vgpu_vulkan::RtPlatform;

    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::Nvidia);
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let gpu = crate::graphics::video_choice::rt_nvidia_gpu(&device);
        let video = super::super::NvidiaVideo::<RtPlatform>::new(&device, gpu, &runtime)
            .expect("NVENC on the GPU");
        assert!(video.imports().is_some(), "CUDA imports no rt export");
        a_frame_refused_in_place_leaves_the_gpu_fill_on(&device, &video);
    });
}

/// A frame NVENC cannot code in place (here one of another frame than the last) fails before
/// any copy of it, and the session's frames go on reaching NVENC by the GPU's copy: the frames
/// before and after it are written by the GPU, every one of them, and the filler stays the
/// session's. Before, the refusal came back from NVENC's read of the GPU's copy, which turned
/// the session's later frames to the CPU's upload.
fn a_frame_refused_in_place_leaves_the_gpu_fill_on<P: Platform>(
    device: &P::Device,
    video: &super::super::NvidiaVideo<P>,
) {
    use reims_vgpu_graphics::ops::video::RGFX_VIDEO_ENCODE_FAILED;

    let (codec, profile) = (RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_HEVC_MAIN);
    let (width, height) = (1280u32, 720u32);
    let entry = (video.encode.iter())
        .find(|e| e.codec == codec)
        .expect("an HEVC encode entry");
    let caps = encode_caps(entry, &video.encoders);
    assert_ne!(
        caps.flags & RGFX_VIDEO_ENCODE_CAP_IN_PLACE,
        0,
        "NVENC on this GPU codes no HEVC frame in place"
    );
    let s = settings(codec, profile, width, height);
    let pitch = 1536usize;
    let planes = [(0x20, pitch), (0x20 + pitch * height as usize, pitch)];
    let len = (planes[1].0 + pitch * height as usize / 2) as u64;
    let buffer = |len, options| device.new_buffer_of_length(len, options).expect("a buffer");
    let source = buffer(len, SHARED);
    let (bitstream, result) = (buffer(4 << 20, SHARED), buffer(64, SHARED));
    let plane = |(offset, pitch): (usize, usize), rows| VideoPlane {
        buffer: &source,
        offset: offset as u64,
        bytes_per_row: pitch as u64,
        row_bytes: u64::from(width),
        width: u64::from(width),
        height: rows,
        cached: false,
        pages: None,
        cache: None,
        image: None,
        surface: None,
        #[cfg(windows)]
        drawn: None,
    };
    let encoder = NvencHostEncoder::<P>::new(
        video.lease(),
        codec,
        &video.encoders,
        entry,
        &caps,
        Ok(Filler::new(&video.splits, video.lease(), &video.runtime)),
    );
    let encoder = Arc::new(Mutex::new(encoder));
    let clock = Arc::clone(&video.runtime);
    let sent = Box::new(Arc::clone(&encoder));
    let session =
        HostEncodeSession::<P>::new(device, clock, codec, "NVENC", sent).expect("a session");
    let event = match session.event() {
        EventRef::Shared(event) => event,
        EventRef::Event(_) => panic!("a plain event"),
    };
    // (frame, in place, the status its result is to read): frame 0 asked in place of frame 1.
    let tries = [
        (0u64, false, RGFX_VIDEO_ENCODE_OK),
        (1, false, RGFX_VIDEO_ENCODE_OK),
        (0, true, RGFX_VIDEO_ENCODE_FAILED),
        (2, false, RGFX_VIDEO_ENCODE_OK),
        (3, false, RGFX_VIDEO_ENCODE_OK),
    ];
    for (at, &(n, in_place, status)) in tries.iter().enumerate() {
        write_planes::<P>(&source, &s, planes, n as usize);
        let frame_settings = (at == 0).then_some(s);
        if let Some(settings) = &frame_settings {
            (session.encode_settings(settings)).expect("settings the session takes");
        }
        let encode = VideoEncode {
            luma: plane(planes[0], u64::from(height)),
            chroma: plane(planes[1], u64::from(height / 2)),
            bitstream: &bitstream,
            bitstream_offset: 0,
            bitstream_capacity: 4 << 20,
            result: &result,
            result_offset: 0,
            frame_index: n,
            force_keyframe: false,
            in_place,
        };
        let value = session
            .encode(&encode)
            .expect("an encode the session takes");
        assert!(event.wait_until_signaled_value(value, 10_000), "try {at}");
        // SAFETY: the Shared buffer holds its bytes, which the session wrote before its signal
        // and writes no more until the next encode.
        let result_bytes =
            unsafe { std::slice::from_raw_parts(result.contents().as_ptr::<u8>(), 32) };
        let r = RgfxVideoEncodeResult::read_from_bytes(result_bytes).expect("a result");
        assert_eq!(
            r.status, status,
            "try {at}, frame {n} (in place: {in_place}): {r:?}"
        );
    }
    drop(session);
    let fills = &encoder.lock().fills;
    let filled = fills.filler.as_ref().map(Filler::filled);
    assert_eq!(
        filled,
        Ok(4),
        "the frames the GPU wrote, the refused one's copy not made"
    );
}

/// Whether `ready` holds within 10 s, asked every 10 ms.
pub(super) fn within_10_s(mut ready: impl FnMut() -> bool) -> bool {
    (0..1000).any(|_| {
        ready() || {
            std::thread::sleep(std::time::Duration::from_millis(10));
            false
        }
    })
}

/// [`a_late_frames_session_goes_on_before_nvenc_is_done_with_it`] on the rt platform, whose
/// exported buffers CUDA imports (`fill`'s module doc), of an H.264 and an HEVC session. The rt
/// device must be of a GPU the arm runs on (`video_choice::tested_gpu::check_rt`).
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_late_frames_session_goes_on_before_nvenc_is_done_with_it_on_rt() {
    use reims_vgpu_vulkan::RtPlatform;

    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::Nvidia);
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let gpu = crate::graphics::video_choice::rt_nvidia_gpu(&device);
        let video = super::super::NvidiaVideo::<RtPlatform>::new(&device, gpu, &runtime)
            .expect("NVENC on the GPU");
        assert!(video.imports().is_some(), "CUDA imports no rt export");
        for (codec, profile) in [
            (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_HIGH),
            (RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_HEVC_MAIN),
        ] {
            a_late_frames_session_goes_on_before_nvenc_is_done_with_it(
                &device, &video, codec, profile,
            );
        }
    });
}

/// A session whose frame 1 NVENC answers 6 s after it began, past the arm's 5 s wait
/// (`DEVICE_WAIT`): that frame fails, and frame 2, sent while NVENC still has it, is an IDR picture
/// with its parameter sets, at the QP its settings give, coded on another CUDA context; frames 3
/// and 4 are P pictures after it. The frames the guest got decode back on NVDEC to pictures that
/// reach [`LEAST_PSNR`], and the GPU goes on writing the session's frames. Frame 5 is late again,
/// and the guest closes the session then. The memory NVENC reads each late frame from is held
/// until NVENC is done, and is then let go of.
fn a_late_frames_session_goes_on_before_nvenc_is_done_with_it<P: Platform>(
    device: &P::Device,
    video: &super::super::NvidiaVideo<P>,
    codec: u32,
    profile: u32,
) {
    use std::time::Duration;

    use reims_vgpu_graphics::ops::video::RGFX_VIDEO_ENCODE_FAILED;
    use reims_vgpu_video::video_delay::{self, Point, Schedule};

    let (width, height) = (1280u32, 720u32);
    let entry = (video.encode.iter())
        .find(|e| e.codec == codec)
        .expect("the codec's encode entry");
    let caps = encode_caps(entry, &video.encoders);
    let s = settings(codec, profile, width, height);
    let changed = RgfxVideoEncodeSettings { qp_p: 26, ..s };
    let pitch = 1536usize;
    let planes = [(0x20, pitch), (0x20 + pitch * height as usize, pitch)];
    let len = (planes[1].0 + pitch * height as usize / 2) as u64;
    let buffer = |len| device.new_buffer_of_length(len, SHARED).expect("a buffer");
    let source = buffer(len);
    let (bitstream, result) = (buffer(4 << 20), buffer(64));
    let plane = |(offset, pitch): (usize, usize), rows| VideoPlane {
        buffer: &source,
        offset: offset as u64,
        bytes_per_row: pitch as u64,
        row_bytes: u64::from(width),
        width: u64::from(width),
        height: rows,
        cached: false,
        pages: None,
        cache: None,
        image: None,
        surface: None,
        #[cfg(windows)]
        drawn: None,
    };
    let encoder = NvencHostEncoder::<P>::new(
        video.lease(),
        codec,
        &video.encoders,
        entry,
        &caps,
        Ok(Filler::new(&video.splits, video.lease(), &video.runtime)),
    );
    let encoder = Arc::new(Mutex::new(encoder));
    let clock = Arc::clone(&video.runtime);
    let sent = Box::new(Arc::clone(&encoder));
    let session =
        HostEncodeSession::<P>::new(device, clock, codec, "NVENC", sent).expect("a session");
    let event = match session.event() {
        EventRef::Shared(event) => event,
        EventRef::Event(_) => panic!("a plain event"),
    };
    let delays = video_delay::install(Schedule::new(), Arc::clone(&video.runtime));
    let mut units = Vec::new();
    let input_of = |encoder: &NvencHostEncoder<P>| {
        let filler = encoder.fills.filler.as_ref().expect("the session's filler");
        filler.input().expect("its input")
    };
    let mut late_input = std::sync::Weak::new();
    for n in 0..6u64 {
        if n == 2 {
            late_input = input_of(&encoder.lock());
            assert!(late_input.strong_count() > 0, "frame 1's memory is gone");
        }
        // Each frame is answered before the next is sent.
        match n {
            1 => delays.delay_next(Point::EncodeWait, Duration::from_secs(6)),
            5 => delays.delay_next(Point::EncodeWait, Duration::from_secs(7)),
            _ => {}
        }
        write_planes::<P>(&source, &s, planes, n as usize);
        let frame_settings = match n {
            0 => Some(s),
            2 => Some(changed),
            _ => None,
        };
        if let Some(settings) = &frame_settings {
            (session.encode_settings(settings)).expect("settings the session takes");
        }
        let encode = VideoEncode {
            luma: plane(planes[0], u64::from(height)),
            chroma: plane(planes[1], u64::from(height / 2)),
            bitstream: &bitstream,
            bitstream_offset: 0,
            bitstream_capacity: 4 << 20,
            result: &result,
            result_offset: 0,
            frame_index: n,
            force_keyframe: false,
            in_place: false,
        };
        let start = StdRuntime.now();
        let value = session
            .encode(&encode)
            .expect("an encode the session takes");
        assert!(event.wait_until_signaled_value(value, 10_000), "frame {n}");
        let took = StdRuntime.elapsed_since(start);
        // SAFETY: the Shared buffers hold their bytes, which the session wrote before its signal
        // and writes no more until the next encode.
        let (result_bytes, au) = unsafe {
            (
                std::slice::from_raw_parts(result.contents().as_ptr::<u8>(), 32),
                std::slice::from_raw_parts(bitstream.contents().as_ptr::<u8>(), 4 << 20),
            )
        };
        let r = RgfxVideoEncodeResult::read_from_bytes(result_bytes).expect("a result");
        let what = format!("codec {codec} frame {n}, in {took:?}: {r:?}");
        let late = matches!(n, 1 | 5);
        assert_eq!(took.as_secs() >= 4, late, "{what}");
        if late {
            assert_eq!(r.status, RGFX_VIDEO_ENCODE_FAILED, "{what}");
            continue;
        }
        assert_eq!(r.status, RGFX_VIDEO_ENCODE_OK, "{what}");
        let (flags, picture_type) = if n > 2 {
            (0, RGFX_VIDEO_PICTURE_P)
        } else {
            (
                RGFX_VIDEO_ENCODED_KEYFRAME | RGFX_VIDEO_ENCODED_PARAMETER_SETS,
                RGFX_VIDEO_PICTURE_I,
            )
        };
        assert_eq!((r.flags, r.picture_type), (flags, picture_type), "{what}");
        units.push((n, au[..r.bitstream_size as usize].to_vec()));
    }
    let rate = (encoder.lock().made.get()).map(|e| e.params().rate_control);
    assert_eq!(
        rate.ok(),
        Some(rate_of(&changed)),
        "the settings sent meanwhile"
    );
    drop(session);
    // NVENC's encoder goes before the filler, as in the session's own end.
    encoder.lock().made = MadeEncoder::default();
    let (filled, input) = {
        let encoder = encoder.lock();
        let filler = encoder.fills.filler.as_ref().expect("the session's filler");
        (filler.filled(), input_of(&encoder))
    };
    assert_eq!(filled, 6, "a frame not copied");
    drop(encoder);
    assert_eq!(input.strong_count(), 1, "NVENC still has frame 5's memory");
    assert!(
        within_10_s(|| input.strong_count() == 0 && late_input.strong_count() == 0),
        "the memory is still held"
    );
    let of_codec = if codec == RGFX_VIDEO_CODEC_H264 {
        AnnexBCodec::H264
    } else {
        AnnexBCodec::Hevc
    };
    let mut decoder = AnnexBDecoder::new(video.lease(), of_codec, &video.runtime);
    let mut sets = Vec::new();
    for (_, unit) in (nal_units(codec, &units[0].1).iter())
        .filter(|(kind, _)| parameter_set_types(codec).contains(kind))
    {
        sets.extend_from_slice(&START_CODE);
        sets.extend_from_slice(unit);
    }
    decoder.parameter_sets(&sets).expect("the parameter sets");
    for (n, au) in &units {
        let picture = (decoder.decode(au)).expect("a decode").expect("a picture");
        let read = picture.read_back((width, height)).expect("a read back");
        for (plane, read) in read.planes().iter().enumerate() {
            let (w, rows) = (width as usize, read.rows as usize);
            let db = psnr(
                read.bytes,
                read.bytes_per_row,
                plane,
                *n as usize,
                w,
                rows,
                false,
            );
            assert!(
                db >= LEAST_PSNR,
                "codec {codec} frame {n} plane {plane}: {db:.1} dB"
            );
        }
    }
}

/// An encoder NVENC does not make fails its frame alone: the next frame, which carries no
/// settings, as the guest sends them once, makes it again, and it and the frames after it are
/// encoded, the first an IDR picture with its parameter sets. The test fails the session's first
/// make before it reaches NVENC (`MadeEncoder::fail_makes`).
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn an_encoder_not_made_is_made_again_at_the_next_frame() {
    use reims_vgpu_graphics::ops::video::RGFX_VIDEO_ENCODE_FAILED;

    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    let supports = encode_profiles(Arc::clone(&gpu)).expect("NVENC's profiles");
    let entries = encode_caps_of(&supports);
    let (codec, profile) = (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_HIGH);
    let entry = (entries.iter())
        .find(|e| e.codec == codec)
        .expect("an H.264 encode entry");
    let caps = encode_caps(entry, &supports);
    let p = FakePlatform::new();
    let (width, height) = (640u32, 360u32);
    let s = settings(codec, profile, width, height);
    let mut encoder = NvencHostEncoder::<FakePlatform>::new(
        &gpu,
        codec,
        &supports,
        entry,
        &caps,
        Err("the fake's buffers export nothing".to_owned()),
    );
    encoder.made.fail_makes = 1;
    let (device, clock) = (p.device(), StdRuntime::shared());
    let session = HostEncodeSession::new(&device, clock, codec, "NVENC", Box::new(encoder))
        .expect("a session");
    let event = match session.event() {
        EventRef::Shared(event) => event,
        EventRef::Event(_) => panic!("a plain event"),
    };
    let pitch = (width as usize).next_multiple_of(256);
    let planes = [(0, pitch), (pitch * height as usize, pitch)];
    let len = (planes[1].0 + pitch * height as usize / 2) as u64;
    let buffer = |len| {
        p.device()
            .new_buffer_of_length(len, SHARED)
            .expect("a buffer")
    };
    let source = buffer(len);
    let (bitstream, result) = (buffer(1 << 20), buffer(64));
    let plane = |(offset, pitch): (usize, usize), rows| VideoPlane {
        buffer: &source,
        offset: offset as u64,
        bytes_per_row: pitch as u64,
        row_bytes: u64::from(width),
        width: u64::from(width),
        height: rows,
        cached: false,
        pages: None,
        cache: None,
        image: None,
        surface: None,
        #[cfg(windows)]
        drawn: None,
    };
    for n in 0..4u64 {
        write_planes::<FakePlatform>(&source, &s, planes, n as usize);
        let frame_settings = (n == 0).then_some(s);
        if let Some(settings) = &frame_settings {
            (session.encode_settings(settings)).expect("settings the session takes");
        }
        let encode = VideoEncode {
            luma: plane(planes[0], u64::from(height)),
            chroma: plane(planes[1], u64::from(height / 2)),
            bitstream: &bitstream,
            bitstream_offset: 0,
            bitstream_capacity: 1 << 20,
            result: &result,
            result_offset: 0,
            frame_index: n,
            force_keyframe: false,
            in_place: false,
        };
        let value = session
            .encode(&encode)
            .expect("an encode the session takes");
        assert!(event.wait_until_signaled_value(value, 10_000), "frame {n}");
        // SAFETY: the Shared buffer holds its bytes, which the session wrote before its signal
        // and writes no more until the next encode.
        let result_bytes =
            unsafe { std::slice::from_raw_parts(result.contents().as_ptr::<u8>(), 32) };
        let r = RgfxVideoEncodeResult::read_from_bytes(result_bytes).expect("a result");
        match n {
            0 => assert_eq!(r.status, RGFX_VIDEO_ENCODE_FAILED, "frame 0: {r:?}"),
            1 => {
                assert_eq!(r.status, RGFX_VIDEO_ENCODE_OK, "frame 1: {r:?}");
                let wanted = RGFX_VIDEO_ENCODED_KEYFRAME | RGFX_VIDEO_ENCODED_PARAMETER_SETS;
                assert_eq!(
                    r.flags & wanted,
                    wanted,
                    "frame 1, the new encoder's first: {r:?}"
                );
            }
            _ => assert_eq!(r.status, RGFX_VIDEO_ENCODE_OK, "frame {n}: {r:?}"),
        }
    }
}

/// What came of a frame of [`coded_on_a_full_gpu`]: its status, how long it took, and its access
/// unit.
struct Came {
    status: u32,
    took: std::time::Duration,
    unit: Vec<u8>,
}

/// Eight frames of 640x360 of `codec` through a session of the arm's, the QP another from frame 4
/// on, the NVENC `call` answered out of memory `times` times from frame `from` on, and no more from
/// `until` on: what came of each.
#[allow(clippy::disallowed_methods)] // how long a frame waits: the wall clock's time
fn coded_on_a_full_gpu(
    gpu: &Arc<Gpu>,
    (codec, profile): (u32, u32),
    (call, times): (&'static str, u32),
    (from, until): (u64, u64),
) -> Vec<Came> {
    let runtime: Arc<dyn Runtime> = StdRuntime::shared();
    // One of its own: a wait that ran out is not repeated for a while on the same GPU.
    let on_demand = OnDemand::new(Arc::clone(gpu), &runtime, |_| {});
    let supports = encode_profiles(gpu).expect("NVENC's profiles");
    let entries = encode_caps_of(&supports);
    let entry = (entries.iter())
        .find(|e| e.codec == codec)
        .expect("an encode entry");
    let caps = encode_caps(entry, &supports);
    let p = FakePlatform::new();
    let (width, height) = (640u32, 360u32);
    let s = settings(codec, profile, width, height);
    let encoder = NvencHostEncoder::<FakePlatform>::new(
        on_demand.lease(),
        codec,
        &supports,
        entry,
        &caps,
        Err("the fake's buffers export nothing".to_owned()),
    );
    let (device, clock) = (p.device(), StdRuntime::shared());
    let session = HostEncodeSession::new(&device, clock, codec, "NVENC", Box::new(encoder))
        .expect("a session");
    let event = match session.event() {
        EventRef::Shared(event) => event,
        EventRef::Event(_) => panic!("a plain event"),
    };
    let pitch = (width as usize).next_multiple_of(256);
    let planes = [(0, pitch), (pitch * height as usize, pitch)];
    let len = (planes[1].0 + pitch * height as usize / 2) as u64;
    let buffer = |len| {
        p.device()
            .new_buffer_of_length(len, SHARED)
            .expect("a buffer")
    };
    let source = buffer(len);
    let (bitstream, result) = (buffer(1 << 20), buffer(64));
    let plane = |(offset, pitch): (usize, usize), rows| VideoPlane {
        buffer: &source,
        offset: offset as u64,
        bytes_per_row: pitch as u64,
        row_bytes: u64::from(width),
        width: u64::from(width),
        height: rows,
        cached: false,
        pages: None,
        cache: None,
        image: None,
        surface: None,
        #[cfg(windows)]
        drawn: None,
    };
    let mut came = Vec::new();
    for n in 0..8u64 {
        if n == from {
            *refused::ENCODER.lock() = Some((call, times));
        }
        if n == until {
            *refused::ENCODER.lock() = None;
        }
        write_planes::<FakePlatform>(&source, &s, planes, n as usize);
        let frame_settings = match n {
            0 => Some(s),
            4 => Some(RgfxVideoEncodeSettings { qp_p: 23, ..s }),
            _ => None,
        };
        if let Some(settings) = &frame_settings {
            (session.encode_settings(settings)).expect("settings the session takes");
        }
        let encode = VideoEncode {
            luma: plane(planes[0], u64::from(height)),
            chroma: plane(planes[1], u64::from(height / 2)),
            bitstream: &bitstream,
            bitstream_offset: 0,
            bitstream_capacity: 1 << 20,
            result: &result,
            result_offset: 0,
            frame_index: n,
            force_keyframe: false,
            in_place: false,
        };
        let start = std::time::Instant::now();
        let value = session
            .encode(&encode)
            .expect("an encode the session takes");
        assert!(
            event.wait_until_signaled_value(value, 10_000),
            "{call}: frame {n}"
        );
        let took = start.elapsed();
        // SAFETY: the Shared buffers hold their bytes, which the session wrote before its signal
        // and writes no more until the next encode.
        let (result_bytes, unit) = unsafe {
            (
                std::slice::from_raw_parts(result.contents().as_ptr::<u8>(), 32),
                std::slice::from_raw_parts(bitstream.contents().as_ptr::<u8>(), 1 << 20),
            )
        };
        let r = RgfxVideoEncodeResult::read_from_bytes(result_bytes).expect("a result");
        if r.status == RGFX_VIDEO_ENCODE_OK {
            assert_eq!(r.frame_index, n, "{call}: {r:?}");
        } else {
            assert_eq!(r.bitstream_size, 0, "{call}: frame {n}: {r:?}");
        }
        came.push(Came {
            status: r.status,
            took,
            unit: unit[..r.bitstream_size as usize].to_vec(),
        });
    }
    came
}

/// Whether the frames that came of `codec`, in order, decode back on NVDEC each to its own picture.
fn each_decodes_to_its_own(gpu: &Arc<Gpu>, codec: u32, came: &[Came], what: &str) {
    let runtime: Arc<dyn Runtime> = StdRuntime::shared();
    let of = if codec == RGFX_VIDEO_CODEC_H264 {
        AnnexBCodec::H264
    } else {
        AnnexBCodec::Hevc
    };
    let mut decoder = AnnexBDecoder::new(gpu, of, &runtime);
    let sets = parameter_set_types(codec);
    for (n, frame) in came.iter().enumerate().filter(|(_, f)| !f.unit.is_empty()) {
        let mut parameter_sets = Vec::new();
        for (_, unit) in nal_units(codec, &frame.unit)
            .iter()
            .filter(|(t, _)| sets.contains(t))
        {
            parameter_sets.extend_from_slice(&START_CODE);
            parameter_sets.extend_from_slice(unit);
        }
        if !parameter_sets.is_empty() {
            (decoder.parameter_sets(&parameter_sets)).expect("the parameter sets");
        }
        let picture = (decoder.decode(&frame.unit))
            .expect("a decode")
            .expect("a picture");
        let read = picture.read_back((640, 360)).expect("a read back");
        for (plane, read) in read.planes().iter().enumerate() {
            let rows = read.rows as usize;
            let db = psnr(read.bytes, read.bytes_per_row, plane, n, 640, rows, false);
            assert!(
                db >= LEAST_PSNR,
                "{what}: frame {n}, plane {plane} at {db:.1} dB"
            );
        }
    }
}

/// A GPU with no memory for what NVENC takes of it loses an export no frame where it has some
/// again within the wait, whichever call found none: each frame is coded, the first alone a key
/// frame, and decodes to its own picture. Where it has none for good, the frame fails once the wait
/// is over and the next at once, with no access unit, and the session codes again, each frame its
/// own picture, once the GPU has memory. The memory is refused by the test (`refused::ENCODER`), and
/// is free.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn an_encode_on_a_full_gpu_waits_for_memory_and_fails_honestly_without() {
    use std::time::Duration;

    use reims_vgpu_graphics::ops::video::RGFX_VIDEO_ENCODE_FAILED;

    let gpu = Arc::new(Gpu::open(&GpuSelector::First).expect("an NVIDIA GPU"));
    for of in [
        (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_HIGH),
        (RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_HEVC_MAIN),
    ] {
        let sets = parameter_set_types(of.0);
        for (call, from) in [
            ("nvEncOpenEncodeSessionEx", 0),
            ("nvEncInitializeEncoder", 0),
            ("nvEncCreateInputBuffer", 0),
            ("nvEncCreateBitstreamBuffer", 0),
            ("nvEncLockInputBuffer", 2),
            ("nvEncEncodePicture", 2),
            ("nvEncReconfigureEncoder", 4),
        ] {
            let what = format!("codec {}, {call}", of.0);
            let came = coded_on_a_full_gpu(&gpu, of, (call, 3), (from, 8));
            assert_eq!(*refused::ENCODER.lock(), Some((call, 0)), "{what}: asked");
            *refused::ENCODER.lock() = None;
            for (n, frame) in came.iter().enumerate() {
                assert_eq!(frame.status, RGFX_VIDEO_ENCODE_OK, "{what}: frame {n}");
                let units = nal_units(of.0, &frame.unit);
                let key = units.iter().any(|(t, _)| sets.contains(t));
                assert_eq!(key, n == 0, "{what}: frame {n}");
            }
            each_decodes_to_its_own(&gpu, of.0, &came, &what);

            let until = from + 2;
            let came = coded_on_a_full_gpu(&gpu, of, (call, u32::MAX), (from, until));
            // Refused new settings have the next frame make a session of them.
            let failed = match call {
                "nvEncReconfigureEncoder" => from..from + 1,
                _ => from..until,
            };
            for (n, frame) in (0u64..).zip(&came) {
                let took = frame.took;
                if !failed.contains(&n) {
                    assert_eq!(frame.status, RGFX_VIDEO_ENCODE_OK, "{what}: frame {n}");
                    continue;
                }
                assert_eq!(frame.status, RGFX_VIDEO_ENCODE_FAILED, "{what}: frame {n}");
                let waited = took >= Duration::from_secs(2);
                assert_eq!(waited, n == from, "{what}: frame {n} took {took:?}");
            }
            each_decodes_to_its_own(&gpu, of.0, &came, &what);
        }
    }
}

/// [`a_frame_the_gpu_does_not_hand_nvenc_is_uploaded`] on the rt platform, whose exported
/// buffers CUDA imports (`fill`'s module doc). The rt device must be of a GPU the arm runs on
/// (`video_choice::tested_gpu::check_rt`).
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_frame_whose_copy_or_registration_is_refused_is_uploaded_on_rt() {
    use reims_vgpu_vulkan::RtPlatform;

    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::Nvidia);
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let gpu = crate::graphics::video_choice::rt_nvidia_gpu(&device);
        let video = super::super::NvidiaVideo::<RtPlatform>::new(&device, gpu, &runtime)
            .expect("NVENC on the GPU");
        assert!(video.imports().is_some(), "CUDA imports no rt export");
        a_frame_the_gpu_does_not_hand_nvenc_is_uploaded(&device, &video, Ok(3));
        // NVENC's own refusal of the copy's memory as its input, of whatever kind it is: the
        // frame it came with is uploaded too, and so are the session's later ones.
        reims_vgpu_video::nvidia::REFUSE_REGISTRATIONS.store(true, Ordering::SeqCst);
        let uploaded = Err("NVENC's read of the GPU's copy");
        a_frame_the_gpu_does_not_hand_nvenc_is_uploaded(&device, &video, uploaded);
        reims_vgpu_video::nvidia::REFUSE_REGISTRATIONS.store(false, Ordering::SeqCst);
        // A GPU with no memory for what NVENC keeps of it: waited for, and the frames still go the
        // GPU's way; refused for good, they are uploaded. In this order, as a wait that ran out is
        // not repeated on the GPU for a while.
        let calls = ["nvEncRegisterResource", "nvEncMapInputResource"];
        for call in calls {
            *refused::ENCODER.lock() = Some((call, 3));
            a_frame_the_gpu_does_not_hand_nvenc_is_uploaded(&device, &video, Ok(3));
            assert_eq!(*refused::ENCODER.lock(), Some((call, 0)), "{call}");
        }
        for call in calls {
            *refused::ENCODER.lock() = Some((call, u32::MAX));
            a_frame_the_gpu_does_not_hand_nvenc_is_uploaded(&device, &video, uploaded);
        }
        *refused::ENCODER.lock() = None;
    });
}

/// A frame whose copy into NVENC's input the platform refuses (here the test, in its stead:
/// `Filler::refuse_copies`), which submits nothing, is uploaded by the CPU and encoded, its
/// result OK as any frame's, and the session's next frames are copied by the GPU as before, `want`
/// of them; or, where NVENC then refuses the input the copies go to, they are uploaded too, each
/// result OK, and `want` begins the reason the session keeps for it.
fn a_frame_the_gpu_does_not_hand_nvenc_is_uploaded<P: Platform>(
    device: &P::Device,
    video: &super::super::NvidiaVideo<P>,
    want: Result<u64, &str>,
) {
    let (codec, profile) = (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_HIGH);
    let (width, height) = (1280u32, 720u32);
    let entry = (video.encode.iter())
        .find(|e| e.codec == codec)
        .expect("an H.264 encode entry");
    let caps = encode_caps(entry, &video.encoders);
    let s = settings(codec, profile, width, height);
    let pitch = 1536usize;
    let planes = [(0x20, pitch), (0x20 + pitch * height as usize, pitch)];
    let len = (planes[1].0 + pitch * height as usize / 2) as u64;
    let buffer = |len, options| device.new_buffer_of_length(len, options).expect("a buffer");
    let source = buffer(len, SHARED);
    let (bitstream, result) = (buffer(4 << 20, SHARED), buffer(64, SHARED));
    let plane = |(offset, pitch): (usize, usize), rows| VideoPlane {
        buffer: &source,
        offset: offset as u64,
        bytes_per_row: pitch as u64,
        row_bytes: u64::from(width),
        width: u64::from(width),
        height: rows,
        cached: false,
        pages: None,
        cache: None,
        image: None,
        surface: None,
        #[cfg(windows)]
        drawn: None,
    };
    let mut filler = Filler::new(&video.splits, video.lease(), &video.runtime);
    filler.refuse_copies = 1;
    let encoder = NvencHostEncoder::<P>::new(
        video.lease(),
        codec,
        &video.encoders,
        entry,
        &caps,
        Ok(filler),
    );
    let encoder = Arc::new(Mutex::new(encoder));
    let clock = Arc::clone(&video.runtime);
    let sent = Box::new(Arc::clone(&encoder));
    let session =
        HostEncodeSession::<P>::new(device, clock, codec, "NVENC", sent).expect("a session");
    let event = match session.event() {
        EventRef::Shared(event) => event,
        EventRef::Event(_) => panic!("a plain event"),
    };
    for n in 0..4u64 {
        write_planes::<P>(&source, &s, planes, n as usize);
        let frame_settings = (n == 0).then_some(s);
        if let Some(settings) = &frame_settings {
            (session.encode_settings(settings)).expect("settings the session takes");
        }
        let encode = VideoEncode {
            luma: plane(planes[0], u64::from(height)),
            chroma: plane(planes[1], u64::from(height / 2)),
            bitstream: &bitstream,
            bitstream_offset: 0,
            bitstream_capacity: 4 << 20,
            result: &result,
            result_offset: 0,
            frame_index: n,
            force_keyframe: false,
            in_place: false,
        };
        let value = session
            .encode(&encode)
            .expect("an encode the session takes");
        assert!(event.wait_until_signaled_value(value, 10_000), "frame {n}");
        // SAFETY: the Shared buffer holds its bytes, which the session wrote before its signal
        // and writes no more until the next encode.
        let result_bytes =
            unsafe { std::slice::from_raw_parts(result.contents().as_ptr::<u8>(), 32) };
        let r = RgfxVideoEncodeResult::read_from_bytes(result_bytes).expect("a result");
        assert_eq!(r.status, RGFX_VIDEO_ENCODE_OK, "frame {n}: {r:?}");
        if n == 0 {
            let wanted = RGFX_VIDEO_ENCODED_KEYFRAME | RGFX_VIDEO_ENCODED_PARAMETER_SETS;
            assert_eq!(r.flags & wanted, wanted, "frame 0, uploaded: {r:?}");
        }
    }
    drop(session);
    let fills = &encoder.lock().fills;
    let filled = fills.filler.as_ref().map(Filler::filled);
    match (filled, want) {
        (Ok(filled), Ok(want)) => assert_eq!(filled, want, "copied by the GPU after it"),
        (Err(why), Err(want)) => assert!(why.starts_with(want), "{why}"),
        (filled, want) => panic!("{filled:?}, not {want:?}"),
    }
}

/// On rt: [`a_frame_whose_copy_fails_fails_and_the_rest_are_uploaded`]. The rt device must be of a
/// GPU the arm runs on (`video_choice::tested_gpu::check_rt`).
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_frame_whose_copy_fails_fails_and_the_rest_are_uploaded_on_rt() {
    use reims_vgpu_vulkan::RtPlatform;

    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::Nvidia);
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let gpu = crate::graphics::video_choice::rt_nvidia_gpu(&device);
        let video = super::super::NvidiaVideo::<RtPlatform>::new(&device, gpu, &runtime)
            .expect("NVENC on the GPU");
        assert!(video.imports().is_some(), "CUDA imports no rt export");
        a_frame_whose_copy_fails_fails_and_the_rest_are_uploaded(&device, &video);
    });
}

/// A frame whose copy into NVENC's input failed once submitted (here the test's, once the copy is
/// done: `Filler::fail_copies`) fails, and the session's later frames are uploaded by the CPU and
/// encoded, their results OK (`fill`'s module doc).
fn a_frame_whose_copy_fails_fails_and_the_rest_are_uploaded<P: Platform>(
    device: &P::Device,
    video: &super::super::NvidiaVideo<P>,
) {
    use reims_vgpu_graphics::ops::video::RGFX_VIDEO_ENCODE_FAILED;

    let (codec, profile) = (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_HIGH);
    let (width, height) = (1280u32, 720u32);
    let entry = (video.encode.iter())
        .find(|e| e.codec == codec)
        .expect("an H.264 encode entry");
    let caps = encode_caps(entry, &video.encoders);
    let s = settings(codec, profile, width, height);
    let pitch = 1536usize;
    let planes = [(0x20, pitch), (0x20 + pitch * height as usize, pitch)];
    let len = (planes[1].0 + pitch * height as usize / 2) as u64;
    let buffer = |len, options| device.new_buffer_of_length(len, options).expect("a buffer");
    let source = buffer(len, SHARED);
    let (bitstream, result) = (buffer(4 << 20, SHARED), buffer(64, SHARED));
    let plane = |(offset, pitch): (usize, usize), rows| VideoPlane {
        buffer: &source,
        offset: offset as u64,
        bytes_per_row: pitch as u64,
        row_bytes: u64::from(width),
        width: u64::from(width),
        height: rows,
        cached: false,
        pages: None,
        cache: None,
        image: None,
        surface: None,
        #[cfg(windows)]
        drawn: None,
    };
    let filler = Filler::new(&video.splits, video.lease(), &video.runtime);
    let encoder = NvencHostEncoder::<P>::new(
        video.lease(),
        codec,
        &video.encoders,
        entry,
        &caps,
        Ok(filler),
    );
    let encoder = Arc::new(Mutex::new(encoder));
    let clock = Arc::clone(&video.runtime);
    let sent = Box::new(Arc::clone(&encoder));
    let session =
        HostEncodeSession::<P>::new(device, clock, codec, "NVENC", sent).expect("a session");
    let event = match session.event() {
        EventRef::Shared(event) => event,
        EventRef::Event(_) => panic!("a plain event"),
    };
    for n in 0..4u64 {
        if n == 1 {
            let mut encoder = encoder.lock();
            encoder.fills.filler.as_mut().expect("a filler").fail_copies = 1;
        }
        write_planes::<P>(&source, &s, planes, n as usize);
        let frame_settings = (n == 0).then_some(s);
        if let Some(settings) = &frame_settings {
            (session.encode_settings(settings)).expect("settings the session takes");
        }
        let encode = VideoEncode {
            luma: plane(planes[0], u64::from(height)),
            chroma: plane(planes[1], u64::from(height / 2)),
            bitstream: &bitstream,
            bitstream_offset: 0,
            bitstream_capacity: 4 << 20,
            result: &result,
            result_offset: 0,
            frame_index: n,
            force_keyframe: false,
            in_place: false,
        };
        let value = session
            .encode(&encode)
            .expect("an encode the session takes");
        assert!(event.wait_until_signaled_value(value, 10_000), "frame {n}");
        // SAFETY: the Shared buffer holds its bytes, which the session wrote before its signal
        // and writes no more until the next encode.
        let result_bytes =
            unsafe { std::slice::from_raw_parts(result.contents().as_ptr::<u8>(), 32) };
        let r = RgfxVideoEncodeResult::read_from_bytes(result_bytes).expect("a result");
        let status = match n {
            1 => RGFX_VIDEO_ENCODE_FAILED,
            _ => RGFX_VIDEO_ENCODE_OK,
        };
        assert_eq!(r.status, status, "frame {n}: {r:?}");
    }
    assert!(
        (encoder.lock().fills.filler.as_ref().err())
            .is_some_and(|why| why.starts_with("the GPU's copy failed")),
        "the session's later frames uploaded"
    );
    drop(session);
}
