//! The reims-graphics device's hardware encode on NVENC: H.264 and HEVC on the NVIDIA crate's
//! `NvencEncoder`, in a [`HostEncodeSession`](crate::graphics::video_host::HostEncodeSession)
//! whose event the host signals, as the VA-API arm encodes.
//!
//! - **What it answers** ([`encode_caps_of`]) is NVENC's: an entry for each codec of which it
//!   encodes a profile (the NVIDIA crate's `encode_profiles`), with those profiles, NV12 sources
//!   (and P010 for HEVC Main 10), the least of their sizes, the codec's top level, and the
//!   references NVENC takes. Its rate controls ([`encode_caps`]) are CQP, and CBR and VBR where
//!   NVENC lists them, and no B-frames of its own: the encoder keeps frames in the order they
//!   come, a frame in and its access unit out. They come in display order, or in the order the
//!   guest codes them where its settings say so (`RGFX_VIDEO_ENCODE_CAP_REORDERED`), each at its
//!   place, its `frame_index`, which the NVIDIA crate's session codes in coding order, its
//!   picture type decision off (`EncodeParams::coding_order`). It codes a frame in place of the
//!   last one
//!   (`RGFX_VIDEO_ENCODE_CAP_IN_PLACE`) where NVENC says it codes a frame without advancing its
//!   state for every profile of the codec, and a session of the codec with a state buffer did
//!   so at the device's start ([`checked_in_place`]); a driver that refuses either leaves the
//!   flag off. A session then codes each frame without advancing NVENC's state, and advances it
//!   (`nvEncRestoreEncoderState`) as the next frame comes: a frame coded in place is coded from
//!   the state before the last one (the NVIDIA crate's `NvencEncoder::new_in_place`). A frame
//!   coded in place that fails, or is refused, drops the last one: the next frame is coded from
//!   the state before it. One NVENC cannot code in place (none to replace, another frame, an IDR
//!   picture in place of one that is not) is refused before any copy of it
//!   (`NvencEncoder::check_in_place`): the refusal is the frame's, and the session's frames go
//!   on reaching NVENC the way they did.
//! - **The settings** ([`params_of`]) map onto the NVIDIA crate's: the profile, size, level,
//!   entropy coder and colour; a VBR with no peak peaks at 1.05 times its average, as the VA-API
//!   arm's does; `quality` 0 to 100 onto NVENC's presets ([`preset_of`]): P1 (the fastest) up
//!   to the middle, 50, which an x86 guest's encodes and VideoToolbox's default ask, then P2 to
//!   P7 (the best) above it, at its high-quality tuning, whose lookahead the crate turns off;
//!   the keyframe interval onto the GOP, and with none NVENC places no IDR picture of its own.
//!   NVENC holds every stream to its VBV buffer, the window's length at the peak, so the wire's
//!   `HARD_LIMIT` asks nothing more. A change of what makes a new sequence makes a new encoder,
//!   whose first access unit is an IDR picture with its parameter sets; a change of the
//!   bitrates, QPs or frame rate goes to the encoder from the next frame. `min_qp`, `max_qp` and
//!   a change of `quality` alone are not taken, as the VA-API arm takes none of them. An encoder
//!   NVENC does not make fails its frame, and each later frame that carries no settings makes it
//!   again until one is made, as the guest sends its settings once: a refusal that passes (the
//!   GPU's encode sessions taken elsewhere on the host) fails the frames up to its end alone.
//! - **A frame** ([`NvencFrame`]) reaches NVENC on the session's encode thread one of two ways.
//!   By the runtime device's GPU, where CUDA imports the device's exportable buffers
//!   (`super::imports_caches`): a copy of the source's planes, where they lie, in the surface's
//!   pages or its device caches, into memory NVENC registers as input ([`fill`]), so that no CPU
//!   copies the frame. Else, and where the copy or NVENC's read of it is declined, or the
//!   platform refuses a command of the copy (said once a session, with why, at info), from the
//!   source's host bytes, which NVENC's input buffer takes by the CPU's copy. NVENC encodes the
//!   same bytes either way. It writes the access unit in Annex-B form, its parameter sets before
//!   each IDR picture (the crate's `repeatSPSPPS`), so it is written as it comes. One that does
//!   not fit the capacity is not written, and the next frame is made an IDR picture, as it is
//!   after one that could not be read from NVENC.
//! - **VideoToolbox's paravirtual encoders** ([`guest`]) take the same preset and tuning of the
//!   device's quality ([`speed_of`]), and their frames reach NVENC the same two ways
//!   ([`Fills::encode_filled`]).

use std::sync::Arc;

use reims_vgpu_graphics::ops::video::{
    RGFX_VIDEO_ENCODE_INTERACTIVE, RGFX_VIDEO_ENCODE_NON_REFERENCE, RGFX_VIDEO_ENCODE_REORDERED,
    RGFX_VIDEO_ENTROPY_CABAC, RGFX_VIDEO_ENTROPY_CAVLC, RGFX_VIDEO_PICTURE_B, RGFX_VIDEO_PICTURE_I,
    RGFX_VIDEO_PICTURE_P, RGFX_VIDEO_RATE_CBR, RGFX_VIDEO_RATE_CQP, RGFX_VIDEO_RATE_VBR,
    RgfxVideoEncodeSettings,
};
use reims_vgpu_graphics::wire::{
    RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_ENCODE,
    RGFX_VIDEO_ENCODE_CAP_IN_PLACE, RGFX_VIDEO_ENCODE_CAP_INTERACTIVE,
    RGFX_VIDEO_ENCODE_CAP_REORDERED, RGFX_VIDEO_FORMAT_NV12, RGFX_VIDEO_FORMAT_P010,
    RGFX_VIDEO_H264_BASELINE, RGFX_VIDEO_H264_HIGH, RGFX_VIDEO_H264_MAIN, RGFX_VIDEO_HEVC_MAIN,
    RGFX_VIDEO_HEVC_MAIN_10, RgfxVideoCodecCaps, RgfxVideoEncodeCaps,
};
use reims_vgpu_video::nvidia::{
    Bitstream, DeviceFrame, EncodeParams, EncodeProfile, EncodeProfileSupport, EncodeRateControl,
    Gpu, NvencEncoder, PictureType, RawFrame, Tuning, codes_in_place,
};
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::sync::Mutex;

use super::super::video_host::{
    BackendError, EncodeFrame, Encoded, FrameSource, HostEncodedFrame, HostEncoder, OutputPlane,
    SourcePlane,
};
use super::{ENCODE_NAME, H264_TOP_LEVEL, HEVC_TOP_LEVEL};
use fill::Filled;
pub(super) use fill::Filler;
pub(super) use guest::{NvGuestEncoder, guest_encoders};

mod fill;
mod guest;

/// Ours, as the VA-API arm's: a VBR's peak where the guest sets none, as a share of its
/// average: 1.05.
const PEAK_NUMERATOR: u64 = 21;
const PEAK_DENOMINATOR: u64 = 20;

/// Ours, as the VA-API arm's: the frame rate where the guest says none.
const DEFAULT_FRAME_RATE: (u32, u32) = (30, 1);

/// The VBV buffer's length, at the peak, where the guest gives no window: a second.
const DEFAULT_BUFFER_MILLISECONDS: u32 = 1000;

/// The wire's profile bit and codec of an encode profile.
fn wire_profile(profile: EncodeProfile) -> (u32, u32) {
    match profile {
        EncodeProfile::H264Baseline => (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_BASELINE),
        EncodeProfile::H264Main => (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_MAIN),
        EncodeProfile::H264High => (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_HIGH),
        EncodeProfile::HevcMain => (RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_HEVC_MAIN),
        EncodeProfile::HevcMain10 => (RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_HEVC_MAIN_10),
    }
}

/// The encode profile of the wire's `profile` bit of `codec`.
fn encode_profile(codec: u32, profile: u32) -> Option<EncodeProfile> {
    Some(match (codec, profile) {
        (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_BASELINE) => EncodeProfile::H264Baseline,
        (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_MAIN) => EncodeProfile::H264Main,
        (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_HIGH) => EncodeProfile::H264High,
        (RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_HEVC_MAIN) => EncodeProfile::HevcMain,
        (RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_HEVC_MAIN_10) => EncodeProfile::HevcMain10,
        _ => return None,
    })
}

/// The caps of H.264 and HEVC encode `supports` gives (module doc): an entry for each codec of
/// which NVENC encodes a profile, at the least of its profiles' sizes and references.
pub(super) fn encode_caps_of(supports: &[EncodeProfileSupport]) -> Vec<RgfxVideoCodecCaps> {
    let mut entries: Vec<RgfxVideoCodecCaps> = Vec::new();
    for support in supports {
        let (codec, bit) = wire_profile(support.profile);
        let index = match entries.iter().position(|e| e.codec == codec) {
            Some(index) => index,
            None => {
                entries.push(RgfxVideoCodecCaps {
                    codec,
                    direction: RGFX_VIDEO_ENCODE,
                    max_level: if codec == RGFX_VIDEO_CODEC_H264 {
                        H264_TOP_LEVEL
                    } else {
                        HEVC_TOP_LEVEL
                    },
                    min_size: [1; 2],
                    max_size: [u32::MAX; 2],
                    max_references: u32::MAX,
                    ..RgfxVideoCodecCaps::default()
                });
                entries.len() - 1
            }
        };
        let entry = &mut entries[index];
        entry.profiles |= bit;
        entry.formats |= if support.profile == EncodeProfile::HevcMain10 {
            RGFX_VIDEO_FORMAT_P010
        } else {
            RGFX_VIDEO_FORMAT_NV12
        };
        entry.min_size = [
            entry.min_size[0].max(support.min_width),
            entry.min_size[1].max(support.min_height),
        ];
        entry.max_size = [
            entry.max_size[0].min(support.max_width),
            entry.max_size[1].min(support.max_height),
        ];
        entry.max_references = entry.max_references.min(support.max_references.max(1));
        entry.max_dpb_pictures = entry.max_references.saturating_add(1);
    }
    entries
}

/// `supports` with each codec's `in_place` as a session on `gpu` shows it (module doc): where
/// NVENC says so for every profile of a codec, a session of its first profile codes a frame in
/// place ([`codes_in_place`]), at its smallest size from 256x256; where it does not, no profile
/// of the codec is, which is said at info.
pub(super) fn checked_in_place(
    gpu: &Arc<Gpu>,
    mut supports: Vec<EncodeProfileSupport>,
) -> Vec<EncodeProfileSupport> {
    for codec in [RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_CODEC_HEVC] {
        let of_codec = |s: &EncodeProfileSupport| wire_profile(s.profile).0 == codec;
        let Some(first) = supports.iter().find(|s| of_codec(s)).copied() else {
            continue;
        };
        let size = |min: u32, max: u32| min.max(256).min(max) & !1;
        let checked = if supports.iter().filter(|s| of_codec(s)).all(|s| s.in_place) {
            let (width, height) = (
                size(first.min_width, first.max_width),
                size(first.min_height, first.max_height),
            );
            codes_in_place(Arc::clone(gpu), first.profile, width, height).map_err(|e| e.to_string())
        } else {
            Err("NVENC does not say it codes a frame without advancing its state".to_owned())
        };
        if let Err(why) = checked {
            log::info!(
                "hardware video: {ENCODE_NAME} codes no frame of {codec:#x} in place: {why}"
            );
            for support in supports.iter_mut().filter(|s| of_codec(s)) {
                support.in_place = false;
            }
        }
    }
    supports
}

/// What an encode of `codec`, an entry [`encode_caps_of`] made, takes beyond it: CQP, and CBR
/// and VBR where NVENC lists them for each of its profiles, no B-frames, frames in the guest's
/// coding order, and frames coded in place where every profile codes them
/// ([`checked_in_place`]; module doc); all zero for a decode entry.
pub(super) fn encode_caps(
    codec: &RgfxVideoCodecCaps,
    supports: &[EncodeProfileSupport],
) -> RgfxVideoEncodeCaps {
    if codec.direction != RGFX_VIDEO_ENCODE {
        return RgfxVideoEncodeCaps::default();
    }
    let profiles = || (supports.iter()).filter(|s| wire_profile(s.profile).0 == codec.codec);
    let mut rate_controls = 1 << RGFX_VIDEO_RATE_CQP;
    if profiles().all(|s| s.constant_bit_rate) {
        rate_controls |= 1 << RGFX_VIDEO_RATE_CBR;
    }
    if profiles().all(|s| s.variable_bit_rate) {
        rate_controls |= 1 << RGFX_VIDEO_RATE_VBR;
    }
    let in_place = profiles().next().is_some() && profiles().all(|s| s.in_place);
    RgfxVideoEncodeCaps {
        rate_controls,
        max_b_frames: 0,
        flags: RGFX_VIDEO_ENCODE_CAP_REORDERED
            | if codec.codec == RGFX_VIDEO_CODEC_H264 {
                RGFX_VIDEO_ENCODE_CAP_INTERACTIVE
            } else {
                0
            }
            | if in_place {
                RGFX_VIDEO_ENCODE_CAP_IN_PLACE
            } else {
                0
            },
        reserved_0c: 0,
    }
}

/// A rate in bits a second as the NVIDIA crate's settings take it: a u32's largest past one, and
/// at least one.
fn bits(rate: u64) -> u32 {
    u32::try_from(rate).unwrap_or(u32::MAX).max(1)
}

/// The rate control `settings` asks for (module doc).
fn rate_of(settings: &RgfxVideoEncodeSettings) -> EncodeRateControl {
    let qp = |qp: u32| qp.min(51);
    match settings.rate_control {
        RGFX_VIDEO_RATE_CQP => EncodeRateControl::ConstantQp {
            intra: qp(settings.qp_i),
            predicted: qp(settings.qp_p),
            bidirectional: qp(settings.qp_b),
        },
        RGFX_VIDEO_RATE_CBR => EncodeRateControl::ConstantBitRate {
            bits_per_second: bits(settings.average_bitrate),
        },
        _ => {
            let average = bits(settings.average_bitrate);
            let peak = match settings.max_bitrate {
                0 => (u64::from(average).checked_mul(PEAK_NUMERATOR))
                    .map_or(u32::MAX, |b| bits(b / PEAK_DENOMINATOR)),
                peak => bits(peak),
            };
            EncodeRateControl::VariableBitRate {
                average_bits_per_second: average,
                peak_bits_per_second: peak.max(average),
                target_quality: None,
            }
        }
    }
}

/// The frame rate `settings` asks for; [`DEFAULT_FRAME_RATE`] where it says none.
fn frame_rate_of(settings: &RgfxVideoEncodeSettings) -> (u32, u32) {
    match (settings.frame_rate_num, settings.frame_rate_den) {
        (0, _) | (_, 0) => DEFAULT_FRAME_RATE,
        rate => rate,
    }
}

/// NVENC's preset of `quality`, 0 the fastest to 100 the best: P1 up to the middle, 50, then
/// P1 to P7 over 50 to 100, the nearest.
///
/// A guest encodes one frame at a time: AppleGVA submits a frame and waits for it before the
/// next, on a real Mac as here, so a frame's encode time is its rate, and the preset is NVENC's
/// one lever on it (on the host alone, no QP, entropy coder, slice count, adaptive quantisation,
/// reference count or low-latency tuning moved it). **Measured** on the RTX 3090 (driver
/// 620.70.06, 2026-11-17), an x86 guest's 300-frame encodes at the middle quality with the
/// preset set by hand, against a MacBook Pro's Radeon Pro 5300M, the same source (PSNR Y
/// against it, at matched bitrates):
///
/// | size, bitrate | P4 | P2 | P1 | the 5300M |
/// |---|---|---|---|---|
/// | 3840x2160, 30 Mbit/s | 41-42 fps, 44.95 dB | 45-46 fps, 44.72 dB | 45-47 fps, 44.73 dB | 72-76 fps, 43.40 dB |
/// | 2560x1440, 16 Mbit/s | 86-87 fps, 45.77 dB | 96-100 fps, 45.50 dB | 97-103 fps, 45.50 dB | 118-120 fps, 44.42 dB |
/// | 1920x1080, 6 Mbit/s | 162 fps, 43.61 dB | | 155-175 fps, 43.44 dB | 177-275 fps, 41.91 dB |
///
/// P1 is the fastest and still beats the Mac's quality by 1.3 to 1.5 dB, so the middle quality
/// takes it. NVENC's own single-frame time at P1 for 4K is about 15 ms, above the Mac's whole
/// chain of about 13 ms a frame, so the 3090 does not reach the Mac's 4K rate one frame at a
/// time. A guest that asks for more quality than the middle gets the slower presets.
///
/// No slower preset earns its time at the settings AppleGVA's plug-in forces on an x86 guest's
/// encodes: constant QP, an IDR every 60 frames, no B-frames. **Measured** on the same 3090 and
/// driver (2026-11-27, m3-max-77665, read in m3-max-77677): NVENC alone, one frame in flight,
/// tuning hq, QP 22 to 34, P1 to P7. The bar was a preset that gains 0.5 dB of luma over P1 at
/// equal bits (BD-PSNR Y) at one of the two sizes and loses nothing at the other, its encoder
/// within 3% of P1's rate at both and faster than the guest round trip above (45 to 47 fps at
/// 3840x2160, 155 to 175 at 1920x1080). The best rows:
///
/// | codec, preset | gain at 1080p / 2160p | encoder at 1080p / 2160p | misses |
/// |---|---|---|---|
/// | HEVC Main, P5 | +0.57 / +0.49 dB | 169-183 / 42.6-47.2 fps | the rate |
/// | HEVC Main 10, P5 | +0.64 / +0.60 dB | 118-132 / 29.5-35.1 fps | the rate |
/// | every codec, P6 and P7 | +0.19 to +1.02 / +0.77 to +0.99 dB | 82-155 / 21.8-40.1 fps | the rate |
/// | H.264 High, P2 and P3 | +0.10, +0.22 / +0.78, +0.92 dB | 250.2, 243.1 / 65.7, 64.5 fps | the rate at 1080p |
///
/// H.264's P2 and P3 run 3.4% and 6.2% under P1's 259.1 fps at 1080p (medians over the four QPs
/// on the clean source; at 2160p P1 runs 65.3), so neither is within 3%. HEVC's P2 and P3 code
/// the same streams as P1, byte for byte, at both depths and sizes.
/// P1 runs at 165-267 and 42.6-76.5 fps. The gains are a clean source's, a moving test pattern;
/// the same pattern under temporal noise gains 0.15 dB or less at every preset, since its noise
/// is not coded at these QPs. HEVC's P4 gains +0.23 to +0.34 dB over P1 on the clean source:
/// about a third or less of the 0.95 dB (Main) and 1.54 dB (Main 10) by which a guest's HEVC on
/// this 3090 trails the host's own P4 encodes in docs/graphics-kext/design.md (m3-max-77477).
/// The rest of that gap is unread; **inferred**: the host's own runs differ from the plug-in's in
/// rate control and GOP as well as preset.
fn preset_of(quality: u32) -> u8 {
    let above_middle = quality.min(100).saturating_sub(50);
    u8::try_from(1 + (above_middle * 6 + 25) / 50).unwrap_or(7)
}

/// NVENC's preset and tuning of the device's `quality` (module doc): an x86 guest's encodes
/// and VideoToolbox's (`guest`) both.
fn speed_of(quality: u32) -> (u8, Tuning) {
    (preset_of(quality), Tuning::HighQuality)
}

/// The NVIDIA crate's settings of `settings` of `codec` (module doc).
pub(super) fn params_of(
    codec: u32,
    settings: &RgfxVideoEncodeSettings,
) -> Result<EncodeParams, String> {
    let profile = encode_profile(codec, settings.profile)
        .ok_or_else(|| format!("profile {:#x} of codec {codec}", settings.profile))?;
    let (primaries, transfer, matrix) =
        (settings.color_primaries, settings.transfer, settings.matrix);
    let (preset, tuning) = speed_of(settings.quality);
    Ok(EncodeParams {
        profile,
        width: settings.width,
        height: settings.height,
        frame_rate: frame_rate_of(settings),
        rate_control: rate_of(settings),
        buffer_milliseconds: match settings.max_bitrate_window_ms {
            0 => DEFAULT_BUFFER_MILLISECONDS,
            window => window,
        },
        gop_length: (settings.key_frame_interval > 0).then_some(settings.key_frame_interval),
        b_frames: 0,
        coding_order: settings.flags & RGFX_VIDEO_ENCODE_REORDERED != 0,
        level: (settings.level > 0).then_some(settings.level),
        cabac: match settings.entropy {
            RGFX_VIDEO_ENTROPY_CAVLC => Some(false),
            RGFX_VIDEO_ENTROPY_CABAC => Some(true),
            _ => None,
        },
        full_range: settings.full_range != 0,
        colour: (primaries != 0 || transfer != 0 || matrix != 0)
            .then_some((primaries, transfer, matrix)),
        display_aspect: None,
        preset,
        tuning,
    })
}

/// Whether `new` starts a new sequence after `old` (the wire's settings doc): another size,
/// format, profile, level, entropy coder, B-frames, keyframe interval, colour or frame order
/// (`RGFX_VIDEO_ENCODE_REORDERED`).
fn new_sequence(old: &RgfxVideoEncodeSettings, new: &RgfxVideoEncodeSettings) -> bool {
    let sequence = |s: &RgfxVideoEncodeSettings| {
        (
            (s.width, s.height, s.format, s.profile, s.level),
            (s.entropy, s.b_frames, s.key_frame_interval),
            (s.color_primaries, s.transfer, s.matrix, s.full_range),
            s.flags & (RGFX_VIDEO_ENCODE_REORDERED | RGFX_VIDEO_ENCODE_INTERACTIVE),
        )
    };
    sequence(old) != sequence(new)
}

/// A session's encoder, as its frames share it.
struct State {
    gpu: Arc<Gpu>,
    codec: u32,
    encoder: Option<NvencEncoder>,
    settings: Option<RgfxVideoEncodeSettings>,
    /// Settings a frame carried whose encoder was not made: each later frame that carries none
    /// makes it again, until one is made (module doc). Set only while `encoder` is `None`.
    unmade: Option<RgfxVideoEncodeSettings>,
    /// Whether the next frame is made an IDR picture: the guest did not get the last one, which
    /// did not fit or whose access unit could not be read.
    key_next: bool,
    /// Whether its encoders code frames in place (module doc).
    in_place: bool,
    /// The makes the test fails before they reach NVENC.
    #[cfg(test)]
    fail_makes: usize,
}

impl State {
    /// Takes the settings a frame carries, `settings`, from it on; where it carries none and the
    /// encoder of the last settings was not made, makes it again (module doc).
    fn take(&mut self, settings: Option<&RgfxVideoEncodeSettings>) -> Result<(), BackendError> {
        match settings.copied().or(self.unmade) {
            Some(settings) => self.apply(&settings),
            None => Ok(()),
        }
    }

    /// Takes `settings` from the next frame on (module doc).
    fn apply(&mut self, settings: &RgfxVideoEncodeSettings) -> Result<(), BackendError> {
        match (self.encoder.as_mut(), self.settings.as_ref()) {
            (Some(encoder), Some(old)) if !new_sequence(old, settings) => {
                let (rate, frame_rate) = (rate_of(settings), frame_rate_of(settings));
                if rate_of(old) != rate || frame_rate_of(old) != frame_rate {
                    encoder.reconfigure(rate, frame_rate)?;
                }
            }
            _ => {
                self.encoder = None;
                self.unmade = Some(*settings);
                let params = params_of(self.codec, settings)?;
                #[cfg(test)]
                if self.fail_makes > 0 {
                    self.fail_makes -= 1;
                    return Err("a make the test fails".into());
                }
                let gpu = Arc::clone(&self.gpu);
                self.encoder = Some(if settings.flags & RGFX_VIDEO_ENCODE_INTERACTIVE != 0 {
                    NvencEncoder::new_interactive(gpu, &params)?
                } else if self.in_place {
                    NvencEncoder::new_in_place(gpu, &params)?
                } else {
                    NvencEncoder::new(gpu, &params)?
                });
                self.unmade = None;
            }
        }
        if let Some(encoder) = self.encoder.as_mut() {
            encoder.set_disposable(settings.flags & RGFX_VIDEO_ENCODE_NON_REFERENCE != 0);
        }
        self.settings = Some(*settings);
        Ok(())
    }
}

/// A session's GPU filler, its frames' to share, or why it has none; the reasons a frame was
/// uploaded instead, each said once; and the filler whose copy failed, if one did.
struct Fills<P: Platform> {
    filler: Result<Filler<P>, String>,
    said: Vec<String>,
    /// The filler whose copy failed on the GPU, which may write its input still: kept, and its
    /// input with it, while the session lives. The session's frames are uploaded from then on, so
    /// it is the one filler a session keeps so.
    _failed: Option<Filler<P>>,
}

impl<P: Platform> Fills<P> {
    /// Says, once a session, and at info once per process (`kind`), why a frame was uploaded by
    /// the CPU.
    fn uploaded_because(&mut self, why: String) {
        if !self.said.contains(&why) {
            log::info!(
                kind:% = why;
                "hardware video: {ENCODE_NAME}: a frame uploaded by the CPU: {why}"
            );
            self.said.push(why);
        }
    }

    /// The packets of frame `index` of `size`, encoded by `encoder` from `planes`, luma and
    /// chroma, where they lie, copied by the GPU into memory NVENC reads (module doc); `None`
    /// where the copy or NVENC's read of it was declined, or the platform refused a command of
    /// the copy, nothing encoded, which is said once a session: the frame is uploaded. `Err`
    /// where the copy failed once on the GPU.
    fn encode_filled(
        &mut self,
        encoder: &mut NvencEncoder,
        [luma, chroma]: [&OutputPlane<P>; 2],
        size: (u32, u32),
        (index, force_idr, in_place): (u64, bool, bool),
    ) -> Result<Option<Vec<Bitstream>>, BackendError> {
        let declined = match &mut self.filler {
            Ok(filler) => {
                let sample = if encoder.params().profile.bit_depth() > 8 {
                    2
                } else {
                    1
                };
                match filler.fill(luma, chroma, size, sample) {
                    Ok(Filled::Written { input, pitch }) => {
                        let frame = DeviceFrame {
                            input: &input,
                            pitch,
                            index,
                            force_idr,
                        };
                        let encoded = if in_place {
                            encoder.encode_device_in_place(&frame)
                        } else {
                            encoder.encode_device(&frame)
                        };
                        match encoded {
                            Ok(packets) => return Ok(Some(packets)),
                            // NVENC took nothing of the frame: it is uploaded, and so are the
                            // session's frames from here on.
                            Err(error) => {
                                let why = format!("NVENC's read of the GPU's copy: {error}");
                                self.filler = Err(why.clone());
                                why
                            }
                        }
                    }
                    Ok(Filled::Declined(why)) => format!("the GPU's copy: {why}"),
                    // Nothing was submitted, and NVENC is handed nothing of the copy: the frame
                    // is uploaded, as a declined one is, and the session's next frames are copied
                    // as before.
                    Ok(Filled::Refused(why)) => {
                        format!("the platform refused the GPU's copy: {why}")
                    }
                    // The GPU may write the input still: the filler is kept, and its input with it,
                    // while the session lives, and the session's frames are uploaded from here on.
                    Err(error) => {
                        let why = format!("the GPU's copy failed: {error}");
                        if let Ok(filler) = std::mem::replace(&mut self.filler, Err(why)) {
                            self._failed = Some(filler);
                        }
                        return Err(error);
                    }
                }
            }
            Err(why) => why.clone(),
        };
        self.uploaded_because(declined);
        Ok(None)
    }
}

/// A session's encoder on NVENC ([`HostEncoder`]).
pub(super) struct NvencHostEncoder<P: Platform> {
    state: Arc<Mutex<State>>,
    /// What writes its frames into memory NVENC reads, on the GPU (module doc).
    fills: Arc<Mutex<Fills<P>>>,
    /// The profiles NVENC encodes of the codec, which [`HostEncoder::check`] holds settings to.
    /// They code frames in place where `encode` says so.
    profiles: Vec<EncodeProfile>,
    /// The sizes the codec's entry gives.
    min_size: [u32; 2],
    max_size: [u32; 2],
    /// The rate controls the entry lists, `1 << RGFX_VIDEO_RATE_*` bits.
    rate_controls: u32,
}

impl<P: Platform> NvencHostEncoder<P> {
    /// An encoder of `codec` on `gpu`, which encodes `supports`, as its entry `entry` and
    /// `encode` list them, its frames written into memory NVENC reads by `filler` where it is
    /// given (or why not).
    pub(super) fn new(
        gpu: &Arc<Gpu>,
        codec: u32,
        supports: &[EncodeProfileSupport],
        entry: &RgfxVideoCodecCaps,
        encode: &RgfxVideoEncodeCaps,
        filler: Result<Filler<P>, String>,
    ) -> Self {
        Self {
            state: Arc::new(Mutex::new(State {
                gpu: Arc::clone(gpu),
                codec,
                encoder: None,
                settings: None,
                unmade: None,
                key_next: false,
                in_place: encode.flags & RGFX_VIDEO_ENCODE_CAP_IN_PLACE != 0,
                #[cfg(test)]
                fail_makes: 0,
            })),
            fills: Arc::new(Mutex::new(Fills {
                filler,
                said: Vec::new(),
                _failed: None,
            })),
            profiles: (supports.iter())
                .map(|s| s.profile)
                .filter(|p| wire_profile(*p).0 == codec)
                .collect(),
            min_size: entry.min_size,
            max_size: entry.max_size,
            rate_controls: encode.rate_controls,
        }
    }
}

impl<P: Platform> HostEncoder<P> for NvencHostEncoder<P> {
    fn check(&self, settings: &RgfxVideoEncodeSettings) -> Result<(), BackendError> {
        let codec = self.state.lock().codec;
        let interactive = settings.flags & RGFX_VIDEO_ENCODE_INTERACTIVE != 0;
        if (interactive
            && (codec != RGFX_VIDEO_CODEC_H264
                || settings.flags & RGFX_VIDEO_ENCODE_REORDERED != 0))
            || (!interactive && settings.flags & RGFX_VIDEO_ENCODE_NON_REFERENCE != 0)
        {
            return Err("invalid interactive H.264 settings".into());
        }
        let profile = encode_profile(codec, settings.profile)
            .filter(|p| self.profiles.contains(p))
            .ok_or_else(|| {
                format!(
                    "profile {:#x}, which NVENC does not encode",
                    settings.profile
                )
            })?;
        let (width, height) = (settings.width, settings.height);
        let fits = (self.min_size[0]..=self.max_size[0]).contains(&width)
            && (self.min_size[1]..=self.max_size[1]).contains(&height);
        if !fits {
            return Err(format!(
                "{width}x{height} of {profile:?}, outside {}x{} to {}x{}",
                self.min_size[0], self.min_size[1], self.max_size[0], self.max_size[1]
            )
            .into());
        }
        if settings.b_frames > 0 {
            return Err(format!("{} B-frames: the encoder has none", settings.b_frames).into());
        }
        if self.rate_controls & (1 << settings.rate_control) == 0 {
            return Err(format!(
                "rate control {}, which NVENC does not list",
                settings.rate_control
            )
            .into());
        }
        Ok(())
    }

    fn encode(&mut self, frame: EncodeFrame) -> Result<Box<dyn HostEncodedFrame<P>>, BackendError> {
        Ok(Box::new(NvencFrame {
            state: Arc::clone(&self.state),
            fills: Arc::clone(&self.fills),
            frame,
        }))
    }
}

/// One frame's encode on NVENC, which the session's encode thread finishes (module doc).
struct NvencFrame<P: Platform> {
    state: Arc<Mutex<State>>,
    fills: Arc<Mutex<Fills<P>>>,
    frame: EncodeFrame,
}

impl<P: Platform> HostEncodedFrame<P> for NvencFrame<P> {
    fn finish(
        self: Box<Self>,
        source: &mut FrameSource<'_, P>,
        out: &mut [u8],
    ) -> Result<Encoded, BackendError> {
        let mut state = self.state.lock();
        let encoded = self.encode_into(&mut state, source, out);
        // The guest dropped the frame this one was to replace: the next frame is coded from
        // NVENC's state before it.
        if self.frame.in_place
            && encoded.is_err()
            && let Some(encoder) = state.encoder.as_mut()
        {
            encoder.drop_last();
        }
        encoded
    }
}

impl<P: Platform> NvencFrame<P> {
    /// [`HostEncodedFrame::finish`] on the locked `state`. A new frame first takes the last one
    /// as the stream's, before its settings change NVENC's (module doc); a frame coded in place
    /// replaces the last one, which may be one that did not fit, and one NVENC cannot code in its
    /// place fails before any copy of it (module doc).
    fn encode_into(
        &self,
        state: &mut State,
        source: &mut FrameSource<'_, P>,
        out: &mut [u8],
    ) -> Result<Encoded, BackendError> {
        let in_place = self.frame.in_place;
        if !in_place
            && let Some(encoder) = state.encoder.as_mut()
            && let Err(e) = encoder.keep()
        {
            log::warn!(
                kind:% = e;
                "hardware video: {ENCODE_NAME}: NVENC's state after a frame: {e}; the next frame \
                 is an IDR picture"
            );
        }
        state.take(self.frame.settings.as_ref())?;
        let force_idr = self.frame.force_keyframe || (state.key_next && !in_place);
        if in_place {
            let encoder = state.encoder.as_mut().ok_or("an encode with no settings")?;
            encoder.check_in_place(self.frame.frame_index, force_idr)?;
        }
        if let Some(packets) = self.filled(state, source, force_idr)? {
            return finish_packets(&mut state.key_next, packets, out);
        }
        let source = source.host()?;
        let encoder = state.encoder.as_mut().ok_or("an encode with no settings")?;
        let raw = RawFrame {
            luma: (plane(&source.luma)?, source.luma.bytes_per_row),
            chroma: (plane(&source.chroma)?, source.chroma.bytes_per_row),
            index: self.frame.frame_index,
            force_idr,
        };
        let packets = if in_place {
            encoder.encode_in_place(&raw)?
        } else {
            encoder.encode(&raw)?
        };
        finish_packets(&mut state.key_next, packets, out)
    }

    /// The frame's packets, encoded from `source`'s planes where they lie, copied by the GPU into
    /// memory NVENC reads (module doc); `None` where the copy or NVENC's read of it was declined,
    /// nothing encoded, which is said once a session. `Err` where the copy failed once on the
    /// GPU, or NVENC did not take the frame it read.
    fn filled(
        &self,
        state: &mut State,
        source: &FrameSource<'_, P>,
        force_idr: bool,
    ) -> Result<Option<Vec<Bitstream>>, BackendError> {
        let encoder = state.encoder.as_mut().ok_or("an encode with no settings")?;
        (self.fills.lock()).encode_filled(
            encoder,
            source.planes(),
            source.size(),
            (self.frame.frame_index, force_idr, self.frame.in_place),
        )
    }
}

/// Writes the one access unit of `packets`, the frame's, into `out` where it fits (module doc),
/// and answers what came of it, and in `key_next` ([`State`]) whether the next frame starts
/// afresh.
fn finish_packets(
    key_next: &mut bool,
    mut packets: Vec<Bitstream>,
    out: &mut [u8],
) -> Result<Encoded, BackendError> {
    // NVENC took the frame, which is in its references: where the guest does not get it, one that
    // did not fit or whose access unit could not be read, the next one predicts from nothing.
    *key_next = true;
    let packet = match (packets.pop(), packets.len()) {
        (Some(Ok(packet)), 0) => packet,
        (Some(Err(error)), 0) => return Err(format!("the frame's access unit: {error}").into()),
        (None, _) => return Err("NVENC gave no access unit for the frame".into()),
        (Some(_), n) => return Err(format!("NVENC gave {} access units", n + 1).into()),
    };
    let keyframe = packet.picture_type == PictureType::Idr;
    let mut encoded = Encoded {
        size: packet.data.len() as u64,
        overflow: false,
        keyframe,
        // NVENC writes the parameter sets before each IDR picture (module doc).
        parameter_sets: keyframe,
        frame_index: packet.index,
        picture_type: match packet.picture_type {
            PictureType::Idr | PictureType::Intra => RGFX_VIDEO_PICTURE_I,
            PictureType::Predicted | PictureType::NonReferencePredicted => RGFX_VIDEO_PICTURE_P,
            PictureType::Bidirectional => RGFX_VIDEO_PICTURE_B,
        },
    };
    match out.get_mut(..packet.data.len()) {
        Some(to) => {
            to.copy_from_slice(&packet.data);
            *key_next = false;
        }
        None => encoded.overflow = true,
    }
    Ok(encoded)
}

/// The rows of `p` as NVENC's upload reads a plane: from its first row's first byte to its last
/// row's last.
fn plane(p: &SourcePlane) -> Result<&[u8], BackendError> {
    let len = (p.rows.checked_sub(1))
        .and_then(|rows| rows.checked_mul(p.bytes_per_row))
        .and_then(|before| before.checked_add(p.row_bytes))
        .ok_or("an empty source plane")?;
    // SAFETY: the plane's rows lie in host bytes the session holds until the frame's signal,
    // which nothing writes before it (`video_host::encode`'s module doc), for as long as `p`,
    // the encode thread's, lives.
    Ok(unsafe { std::slice::from_raw_parts(p.at, len) })
}

#[cfg(test)]
mod tests;
