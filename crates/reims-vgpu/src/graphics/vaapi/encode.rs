//! The reims-graphics device's hardware encode on VA-API: H.264 and HEVC on the VA crate's
//! `VideoEncoder` (`EncSlice`, else `EncSliceLP`), in a
//! [`HostEncodeSession`](crate::graphics::video_host::HostEncodeSession) whose event the host
//! signals.
//!
//! - **What it answers** ([`encode_caps_of`]) is the driver's: an entry for each codec of which
//!   it encodes a profile (the VA crate's `encoder_support`), with those profiles, the sizes their
//!   configs and surfaces give, NV12 sources (and P010 for HEVC Main 10), and the references
//!   their configs take. Its rate controls ([`encode_caps`]) are those `VAConfigAttribRateControl`
//!   lists of CQP, CBR and VBR for any of its profiles, and an encode's settings are held to their
//!   profile's own as they are checked ([`profile_takes_rate`]); no B-frames of its own: the
//!   encoder keeps frames in the order they come. They come in display order, or in the order the
//!   guest codes them where its settings say so (`RGFX_VIDEO_ENCODE_CAP_REORDERED`), each at its
//!   place, its `frame_index`, which the VA crate's encoder codes in coding order
//!   (`EncoderSettings::coding_order`). H.264 at a constant QP takes the guest's choice of which
//!   P pictures are references too (`RGFX_VIDEO_ENCODE_CAP_INTERACTIVE`), as VideoToolbox's
//!   low-latency rate control makes it: a frame whose settings say
//!   `RGFX_VIDEO_ENCODE_NON_REFERENCE` is a P picture no other predicts from
//!   (`VideoEncoder::set_disposable`). It codes a frame in place of the last one
//!   (`RGFX_VIDEO_ENCODE_CAP_IN_PLACE`): the VA crate's encoder holds its last picture back from
//!   its stream until the next frame, and codes the frame again in its place
//!   (`VideoEncoder::encode_in_place`). A frame coded in place that fails, or is refused, starts
//!   the stream again: the next frame is an IDR picture.
//! - **The settings** ([`settings_of`]) map onto the VA crate's: the profile, size and colour; a
//!   VBR with no peak peaks at 1.05 times its average; `quality` 0 to 100 onto
//!   `VAConfigAttribEncQualityRange`'s levels, the fastest to 1, the best, and onto three of them
//!   where the driver's levels are no such scale ([`quality_level`]). A change of what makes a
//!   new sequence makes a new encoder, whose first access unit is a keyframe with its parameter
//!   sets; a change of the bitrates, QPs, frame rate or whether a P picture is a reference goes to
//!   the encoder from the next frame.
//!   `min_qp`, `max_qp` and a change of `quality` alone are not taken: the VA crate's encoder has
//!   no such setting. An encoder the driver does not make fails its frame, and each later frame
//!   that carries no settings makes it again until one is made, as the guest sends its settings
//!   once: a refusal that passes fails the frames up to its end alone. A change the encoder
//!   refuses fails its frame too, and the next frame makes a new encoder of the new settings.
//! - **A frame** ([`VaEncoder::encode_into`]) reaches the encoder on the session's encode
//!   thread one of two ways. By the device's GPU, where the session's copies give a filler
//!   (`super::GpuCopies`; on Linux the rt platform's, `super::fill`, and on Windows none, as rt
//!   imports no shared Direct3D 12 texture): the source's planes, read where they lie, in the
//!   surface's pages or its device caches, written into an input of the encoder's, a buffer of the
//!   device's that the encoder's display imports (the VA crate's `VideoEncoder::import_input`), its
//!   margin to the coded size filled as an upload fills it, so the encoder codes the same bytes
//!   either way (`VideoEncoder::encode_target`). Else, and where the write is declined (said once a
//!   session, with why, at info), from the source's host bytes, which the VA crate's encoder
//!   uploads. A write that failed once on the GPU fails its frame, and the session's later
//!   frames are uploaded. The session logs at its end how many frames went each way. Its sample,
//!   NAL units behind four-byte lengths, is written as Annex B: a keyframe's parameter sets first,
//!   from the encoder's configuration record (`avcC`, `hvcC`). One that does not fit the capacity
//!   is not written, and the next frame is made a keyframe.
//! - **VideoToolbox's paravirtual encoders** (`VaGuestEncoder`, `super::super::vt`): an arm64
//!   guest's encoders, one for each codec the driver encodes a profile of ([`guest_encoders`]),
//!   whose settings the guest's session properties make, `Quality` onto the quality levels as
//!   `quality` maps. Each source frame reaches the encoder as an x86 guest's frame does: written
//!   by the runtime device's GPU from a Shared buffer over the IOSurface's pages, which the guest
//!   lent, or from the stage's of a frame in its device cache (`super::super::vt_stage`), into an
//!   input of the encoder's; else, and where the write is declined (said once a
//!   session), from the host's view of either, which the VA crate's encoder uploads.
//!   A change of the bitrate, frame rate or key-frame interval goes to the encoder from the next
//!   frame; one that makes a new sequence, or changes the rate control's mode, makes a new
//!   encoder before the first frame, and after it is answered as taken and left out, the running
//!   sequence keeping its settings to its end, as Apple's hardware encoders keep theirs. Past the
//!   first frame a constant QP, a `Quality`'s, stays as it is. A constant QP the driver does not
//!   code at is the codec's default rate.

use std::sync::Arc;

use reims_vgpu_graphics::ops::video::{
    RGFX_VIDEO_ENCODE_HARD_LIMIT, RGFX_VIDEO_ENCODE_NON_REFERENCE, RGFX_VIDEO_ENCODE_REORDERED,
    RGFX_VIDEO_ENTROPY_CABAC, RGFX_VIDEO_ENTROPY_CAVLC, RGFX_VIDEO_PICTURE_B, RGFX_VIDEO_PICTURE_I,
    RGFX_VIDEO_PICTURE_P, RGFX_VIDEO_RATE_CBR, RGFX_VIDEO_RATE_CQP, RGFX_VIDEO_RATE_VBR,
    RgfxVideoEncodeSettings,
};
use reims_vgpu_graphics::wire::{
    RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_ENCODE, RGFX_VIDEO_ENCODE_CAP_IN_PLACE,
    RGFX_VIDEO_ENCODE_CAP_INTERACTIVE, RGFX_VIDEO_ENCODE_CAP_REORDERED, RgfxVideoCodecCaps,
    RgfxVideoEncodeCaps,
};
use reims_vgpu_video::codec::encode::{
    Coded, ColourDescription, EncoderSettings, Entropy, FailedSample, FrameType, InputFrame, Plane,
    Profile, RateControl,
};
use reims_vgpu_video::core::backend::BackendError as VideoError;
use reims_vgpu_video::core::surfaces::PlaneLayout;
use reims_vgpu_video::paravirt::{Encoder, EncoderConfig, SourceFrame};
use reims_vgpu_video::vaapi::{
    Capabilities, Display, EncoderSupport, QualityLevel, Target, VideoEncoder,
};
use reims_vgpu_vulkan::core::platform::Platform;

use super::super::decode::{GuestEncoder, GuestSource, running_takes};
use super::super::video_host::{
    BackendError, EncodeChecks, EncodeFrame, EncodeSource, Encoded, FrameSource, HostEncoder,
    Limits, MadeEncoder, OutputPlane, QUALITY_ADJUSTED_CODE, SourcePlane, encode_entry,
    encode_profile, frame_rate_of, rate_of, source_format, wire_profile,
};
use super::super::vt_encode::{
    buffer_planes, encoders_of, host_planes, quality_percent, source_planes,
};
use super::{Filled, GpuFiller, MIN_SIZE, NAME};

/// `VA_RC_CBR`, `VA_RC_VBR` and `VA_RC_CQP` (va.h): rate control bits of
/// `VAConfigAttribRateControl`.
const VA_RC_CBR: u32 = 0x0000_0002;
const VA_RC_VBR: u32 = 0x0000_0004;
const VA_RC_CQP: u32 = 0x0000_0010;

/// The four-byte start code each NAL unit of an Annex-B access unit follows.
const START_CODE: [u8; 4] = [0, 0, 0, 1];

/// The caps of H.264 and HEVC encode `supports` gives, with the surface sizes `caps` lists for
/// each profile's config (module doc): an entry for each codec of which it encodes a profile.
pub(super) fn encode_caps_of(
    supports: &[EncoderSupport],
    caps: &Capabilities,
) -> Vec<RgfxVideoCodecCaps> {
    let mut entries: Vec<RgfxVideoCodecCaps> = Vec::new();
    for support in supports {
        let Some((codec, bit)) = wire_profile(support.profile) else {
            continue;
        };
        let entry = encode_entry(&mut entries, codec, MIN_SIZE);
        entry.profiles |= bit;
        entry.formats |= source_format(support.profile);
        let va = &support.capabilities;
        let surfaces =
            (caps.find(va.profile, va.entrypoint)).and_then(|c| c.surfaces.as_ref().ok());
        let (max_width, max_height) = (
            va.max_width.or(surfaces.and_then(|s| s.max_width)),
            va.max_height.or(surfaces.and_then(|s| s.max_height)),
        );
        if let (Some(width), Some(height)) = (max_width, max_height) {
            entry.max_size = [entry.max_size[0].min(width), entry.max_size[1].min(height)];
        }
        let min = |of: Option<u32>| of.unwrap_or(MIN_SIZE).max(1);
        entry.min_size[0] = entry.min_size[0].max(min(surfaces.and_then(|s| s.min_width)));
        entry.min_size[1] = entry.min_size[1].max(min(surfaces.and_then(|s| s.min_height)));
        // List 0's references: no B-frames, so list 1 is never used.
        let (l0, _) = va.max_references();
        entry.max_references = entry.max_references.min(l0.max(1));
        entry.max_dpb_pictures = entry.max_references.saturating_add(1);
    }
    // A codec no config gives a largest picture for is not listed.
    entries.retain(|e| e.max_size != [u32::MAX; 2]);
    entries
}

/// What an encode of `codec`, an entry [`encode_caps_of`] made, takes beyond it: the rate
/// controls the configs of its profiles list, no B-frames, frames coded in place, and, of H.264
/// at a constant QP, the guest's choice of references (module doc); all zero for a decode entry.
pub(super) fn encode_caps(
    codec: &RgfxVideoCodecCaps,
    supports: &[EncoderSupport],
) -> RgfxVideoEncodeCaps {
    if codec.direction != RGFX_VIDEO_ENCODE {
        return RgfxVideoEncodeCaps::default();
    }
    let rate = (supports.iter())
        .filter(|s| wire_profile(s.profile).is_some_and(|(c, _)| c == codec.codec))
        .fold(0, |rate, s| rate | s.capabilities.rate_control.unwrap_or(0));
    let mut rate_controls = 0;
    for (va, wire) in [
        (VA_RC_CQP, RGFX_VIDEO_RATE_CQP),
        (VA_RC_CBR, RGFX_VIDEO_RATE_CBR),
        (VA_RC_VBR, RGFX_VIDEO_RATE_VBR),
    ] {
        if rate & va != 0 {
            rate_controls |= 1 << wire;
        }
    }
    let mut flags = RGFX_VIDEO_ENCODE_CAP_IN_PLACE | RGFX_VIDEO_ENCODE_CAP_REORDERED;
    if codec.codec == RGFX_VIDEO_CODEC_H264 && rate & VA_RC_CQP != 0 {
        flags |= RGFX_VIDEO_ENCODE_CAP_INTERACTIVE;
    }
    RgfxVideoEncodeCaps {
        rate_controls,
        max_b_frames: 0,
        flags,
        reserved_0c: 0,
    }
}

/// Whether the config of `profile`, one of `supports`, takes the rate control `settings` ask
/// for: the entry lists the rate controls any of the codec's configs lists ([`encode_caps`]), but
/// each profile's encoder is made on its own config, which the VA crate's encoder holds a stream
/// to as it is made, so an encode's settings are held to it when they are checked, and refused
/// there, as VideoToolbox refuses a property its encoder does not take as it is set, rather than
/// failing every frame. A rate held to a hard limit (`RGFX_VIDEO_ENCODE_HARD_LIMIT`) is taken by
/// a config that codes at a constant QP, whose QP the VA crate's own rate control picks then.
fn profile_takes_rate(
    supports: &[EncoderSupport],
    profile: Profile,
    settings: &RgfxVideoEncodeSettings,
) -> Result<(), String> {
    let listed = (supports.iter())
        .find(|s| s.profile == profile)
        .and_then(|s| s.capabilities.rate_control)
        .unwrap_or(0);
    let mode = match settings.rate_control {
        RGFX_VIDEO_RATE_CQP => VA_RC_CQP,
        RGFX_VIDEO_RATE_CBR => VA_RC_CBR,
        RGFX_VIDEO_RATE_VBR => VA_RC_VBR,
        other => return Err(format!("rate control {other}")),
    };
    let held_by_ours = settings.flags & RGFX_VIDEO_ENCODE_HARD_LIMIT != 0
        && mode != VA_RC_CQP
        && listed & VA_RC_CQP != 0;
    if listed & mode == 0 && !held_by_ours {
        return Err(format!(
            "rate control {} of {profile:?}, which its config does not list ({listed:#x})",
            settings.rate_control
        ));
    }
    Ok(())
}

/// The most levels a driver lists whose levels are VA's scale, from 1, the best, to the fastest.
const SCALE: u32 = 7;
/// Of a wider range, the level of a `quality` from the middle up, and of one near the best
/// ([`quality_level`]).
const WIDE: [u32; 2] = [2, 4];

/// VA's quality level of `quality`, 0 the fastest to 100 the best, onto `range` levels, 1 the
/// best (module doc); `None` where the driver lists no range.
///
/// A range wider than [`SCALE`] is no scale from the best to the fastest: radeonsi's 32 levels are
/// presets and tools of its encoder in no order. On an RX 7900 XTX, in H.264 at equal bitrates, 2
/// gave film 0.5 to 1.2 dB more and a desktop 1.6 to 3.8 dB more than 16 and 17, the middle of the
/// range, at the same pace; 4 gave up to 0.4 dB more than 2 at half its pace at 3840x2160; 1 was
/// worse than either, and 32 is what the driver does with no level (measured with ffmpeg, Mesa
/// 26.3.2, 2026-12-24). A macOS 26.7.2 guest's H.264 on a Radeon 780M gained less from 2: film
/// 0.03 to 0.31 dB in as many bytes, and a desktop 0.16 to 1.01 dB in up to 8.4 % fewer (1280x720
/// and 1920x1080, 0.8 to 10 Mbit/s, 2026-12-24). Its HEVC there came the same in size and PSNR at 2
/// as at the middle in twelve cases: that guest codes at a constant QP, where the driver leaves
/// out the middle's one tool, and with SAO, for which it raises the middle's preset to 2's on VCN
/// 2 to 4 (read, Mesa 26.3.2). So on a wide range `quality` picks one of three: the last level
/// below the middle, and [`WIDE`]'s from the middle and from three quarters up.
fn quality_level(quality: u32, range: Option<u32>) -> Option<u32> {
    let levels = range.filter(|&r| r > 0)?;
    if levels > SCALE {
        return Some(match quality {
            0..50 => levels,
            50..75 => WIDE[0],
            _ => WIDE[1],
        });
    }
    let quality = u64::from(quality.min(100));
    let steps = u64::from(levels - 1);
    let below_fastest = (quality * steps + 50) / 100;
    u32::try_from(u64::from(levels) - below_fastest).ok()
}

/// The VA crate's settings of `settings` of `codec`, the frame rate's numerator its clock
/// (module doc), at the quality `range` the driver lists for the profile.
pub(in crate::graphics) fn settings_of(
    codec: u32,
    settings: &RgfxVideoEncodeSettings,
    range: Option<u32>,
) -> Result<EncoderSettings, String> {
    let profile = encode_profile(codec, settings.profile)
        .ok_or_else(|| format!("profile {:#x} of codec {codec}", settings.profile))?;
    let mut out = EncoderSettings::new(profile, settings.width, settings.height);
    out.full_range = settings.full_range != 0;
    let (primaries, transfer, matrix) =
        (settings.color_primaries, settings.transfer, settings.matrix);
    out.colour = (primaries != 0 || transfer != 0 || matrix != 0).then_some(ColourDescription {
        primaries,
        transfer,
        matrix,
    });
    out.frame_rate = frame_rate_of(settings);
    out.timescale = out.frame_rate.numerator;
    out.rate_control = rate_of(settings);
    if settings.max_bitrate_window_ms > 0 {
        out.buffer_milliseconds = settings.max_bitrate_window_ms;
    }
    out.set_hard_limit(settings.flags & RGFX_VIDEO_ENCODE_HARD_LIMIT != 0);
    if settings.key_frame_interval > 0 {
        out.key_frame_interval = Some(settings.key_frame_interval);
    }
    out.allow_frame_reordering = false;
    out.max_frame_delay = Some(0);
    out.coding_order = settings.flags & RGFX_VIDEO_ENCODE_REORDERED != 0;
    out.level = (settings.level > 0)
        .then(|| u8::try_from(settings.level).ok())
        .flatten();
    out.entropy = match settings.entropy {
        RGFX_VIDEO_ENTROPY_CAVLC => Some(Entropy::Cavlc),
        RGFX_VIDEO_ENTROPY_CABAC => Some(Entropy::Cabac),
        _ => None,
    };
    out.quality_level = quality_level(settings.quality, range);
    Ok(out)
}

/// A session's GPU filler, or why it has none; and how many frames went each way, which the
/// session logs at its end.
struct Fills<P: Platform> {
    filler: Result<Box<dyn GpuFiller<P>>, String>,
    filled: u64,
    uploaded: u64,
}

impl<P: Platform> Fills<P> {
    /// A session's fills by `filler` where it is given (or why not).
    fn new(filler: Result<Box<dyn GpuFiller<P>>, String>) -> Self {
        Self {
            filler,
            filled: 0,
            uploaded: 0,
        }
    }

    /// Says, at info once per process (`kind`), why a frame was uploaded by the CPU.
    fn uploaded_because(why: &str) {
        log::info!(kind:% = why; "hardware video: {NAME}: a frame uploaded by the CPU: {why}");
    }

    /// The input of `encoder`'s that the session's filler wrote the frame into from `luma` and
    /// `chroma` where they lie (module doc); `None` where the write was declined, nothing
    /// written, which is said once a process. `Err` where it failed once on the GPU: the
    /// session's frames are uploaded from here on.
    fn fill(
        &mut self,
        encoder: &VideoEncoder,
        luma: &OutputPlane<P>,
        chroma: &OutputPlane<P>,
    ) -> Result<Option<Target>, BackendError> {
        let filled = match &mut self.filler {
            Ok(filler) => filler.fill(encoder, luma, chroma),
            Err(why) => {
                Self::uploaded_because(why);
                return Ok(None);
            }
        };
        match filled {
            Ok(Filled::Written(target)) => {
                self.filled += 1;
                Ok(Some(target))
            }
            Ok(Filled::Declined(why)) => {
                Self::uploaded_because(&format!("the GPU's copy: {why}"));
                Ok(None)
            }
            Err(error) => {
                let why = format!("the GPU's copy failed: {error}");
                self.filler = Err(why);
                Err(error)
            }
        }
    }
}

impl<P: Platform> Drop for Fills<P> {
    fn drop(&mut self) {
        if self.filled + self.uploaded > 0 {
            log::info!(
                "hardware video: {NAME}: an encode session's frames: {} written by the GPU, {} \
                 uploaded by the CPU",
                self.filled,
                self.uploaded
            );
        }
    }
}

/// What the driver takes of a session's settings.
#[derive(Clone)]
struct VaChecks {
    codec: u32,
    /// The profiles the driver encodes.
    supports: Arc<[EncoderSupport]>,
    /// What the codec's entry says it takes.
    limits: Limits,
}

impl EncodeChecks for VaChecks {
    fn check(&self, settings: &RgfxVideoEncodeSettings) -> Result<(), BackendError> {
        let profile = encode_profile(self.codec, settings.profile)
            .filter(|p| self.supports.iter().any(|s| s.profile == *p))
            .ok_or_else(|| {
                format!(
                    "profile {:#x}, which the driver does not encode",
                    settings.profile
                )
            })?;
        self.limits.take(settings, profile, "the driver")?;
        profile_takes_rate(&self.supports, profile, settings)?;
        Ok(())
    }
}

/// A session's encoder on VA-API ([`HostEncoder`]).
pub(super) struct VaEncoder<P: Platform> {
    display: Display,
    checks: VaChecks,
    /// The quality range of each profile the driver encodes, by the wire's profile bit.
    ranges: Vec<(u32, Option<u32>)>,
    made: MadeEncoder<VideoEncoder>,
    /// Whether the next frame is made a keyframe: the last one did not fit.
    key_next: bool,
    /// Whether the session said the driver took another quality level ([`said_quality`]).
    quality_said: bool,
    /// What writes its frames into the encoder's inputs on the GPU (module doc).
    fills: Fills<P>,
}

impl<P: Platform> VaEncoder<P> {
    /// An encoder of `codec` on `display`, which encodes `supports`, as its entry `entry` and
    /// `encode` list them, its frames written into its inputs by `filler` where it is
    /// given (or why not).
    pub(super) fn new(
        display: &Display,
        codec: u32,
        supports: Arc<[EncoderSupport]>,
        entry: &RgfxVideoCodecCaps,
        encode: &RgfxVideoEncodeCaps,
        filler: Result<Box<dyn GpuFiller<P>>, String>,
    ) -> Self {
        let ranges = (supports.iter())
            .filter_map(|s| Some((wire_profile(s.profile)?, s.capabilities.quality_range)))
            .filter(|((c, _), _)| *c == codec)
            .map(|((_, bit), range)| (bit, range))
            .collect();
        Self {
            display: display.clone_ref(),
            checks: VaChecks {
                codec,
                supports,
                limits: Limits::of(entry, encode),
            },
            ranges,
            made: MadeEncoder::default(),
            key_next: false,
            quality_said: false,
            fills: Fills::new(filler),
        }
    }

    /// [`HostEncoder::encode`].
    fn encode_into(
        &mut self,
        frame: &EncodeFrame,
        source: &mut FrameSource<'_, P>,
        out: &mut [u8],
    ) -> Result<Encoded, BackendError> {
        let input = self.taken(frame)?;
        if let Some(encoded) = self.filled(&input, source, out, frame.in_place)? {
            return Ok(encoded);
        }
        self.fills.uploaded += 1;
        let host = source.host()?;
        self.encode_host(&input, &host, out, frame.in_place)
    }

    /// Takes the settings `frame` carries, from it on (module doc), and answers its times,
    /// key-frame demand and tag as the encoder takes them, with no planes. A frame coded in place
    /// replaces the last one, which may be one that did not fit.
    fn taken(&mut self, frame: &EncodeFrame) -> Result<InputFrame<'static>, BackendError> {
        let (display, codec) = (&self.display, self.checks.codec);
        let make = |settings: &RgfxVideoEncodeSettings| -> Result<VideoEncoder, BackendError> {
            let range = (self.ranges.iter())
                .find(|(bit, _)| *bit == settings.profile)
                .and_then(|(_, range)| *range);
            let mut encoder = VideoEncoder::new(display, settings_of(codec, settings, range)?)?;
            encoder.set_disposable(disposable(settings));
            Ok(encoder)
        };
        let encoder = (self.made).take(frame.settings.as_ref(), make, change)?;
        let duration = i64::from(encoder.settings().frame_rate.denominator);
        let index = i64::try_from(frame.frame_index).unwrap_or(i64::MAX);
        let none = Plane {
            data: &[],
            bytes_per_row: 0,
        };
        Ok(InputFrame {
            planes: [none, none],
            pts: index.saturating_mul(duration),
            duration,
            force_key_frame: frame.force_keyframe || (self.key_next && !frame.in_place),
            id: frame.frame_index,
        })
    }

    /// The frame of `input`'s times encoded from `source`'s planes where they lie, written by the
    /// GPU into an input of the encoder's (module doc), into `out`: in place of the last one where
    /// `in_place`. `None` where the write was declined, nothing written, which is said once a
    /// process. `Err` where the encode failed, or the write failed once on the GPU.
    fn filled(
        &mut self,
        input: &InputFrame<'_>,
        source: &FrameSource<'_, P>,
        out: &mut [u8],
        in_place: bool,
    ) -> Result<Option<Encoded>, BackendError> {
        let encoder = self.made.get()?;
        let [luma, chroma] = source.planes();
        let Some(target) = self.fills.fill(encoder, luma, chroma)? else {
            return Ok(None);
        };
        let coded = if in_place {
            encoder.encode_target_in_place(&target, input)?
        } else {
            encoder.encode_target(&target, input)?
        };
        self.finish_coded(coded, out).map(Some)
    }

    /// The frame of `input`'s times encoded from `source`'s host bytes, which the encoder uploads,
    /// into `out`: in place of the last one where `in_place`.
    fn encode_host(
        &mut self,
        input: &InputFrame<'_>,
        source: &EncodeSource,
        out: &mut [u8],
        in_place: bool,
    ) -> Result<Encoded, BackendError> {
        let encoder = self.made.get()?;
        let input = InputFrame {
            planes: [plane(&source.luma)?, plane(&source.chroma)?],
            ..*input
        };
        let coded = if in_place {
            encoder.encode_in_place(&input)?
        } else {
            encoder.encode(&input)?
        };
        self.finish_coded(coded, out)
    }

    /// Writes the one sample of `coded`, the frame's, into `out` as an Annex-B access unit where
    /// it fits (module doc), and answers what came of it.
    fn finish_coded(
        &mut self,
        mut coded: Vec<Coded<reims_vgpu_video::vaapi::Error>>,
        out: &mut [u8],
    ) -> Result<Encoded, BackendError> {
        let encoder = self.made.get()?;
        said_quality(encoder, &mut self.quality_said);
        let sample = match (coded.pop(), coded.len()) {
            (Some(Ok(sample)), 0) => sample,
            (Some(Err(failed)), 0) => {
                let why = failed
                    .error
                    .map_or_else(|| "lost".to_owned(), |e| e.to_string());
                return Err(format!("the frame's picture: {why}").into());
            }
            (None, _) => return Err("the encoder gave no sample for the frame".into()),
            (Some(_), n) => return Err(format!("the encoder gave {} samples", n + 1).into()),
        };
        let configuration = sample.is_sync.then(|| encoder.configuration());
        let au = annex_b(self.checks.codec, configuration.as_deref(), &sample.data)?;
        let mut encoded = Encoded {
            size: au.len() as u64,
            overflow: false,
            keyframe: sample.is_sync,
            parameter_sets: sample.is_sync,
            frame_index: sample.id,
            picture_type: match sample.frame_type {
                FrameType::Idr => RGFX_VIDEO_PICTURE_I,
                FrameType::P => RGFX_VIDEO_PICTURE_P,
                FrameType::B => RGFX_VIDEO_PICTURE_B,
            },
        };
        match out.get_mut(..au.len()) {
            Some(to) => {
                to.copy_from_slice(&au);
                self.key_next = false;
            }
            None => {
                // The frame is in the encoder's references: the next one starts afresh.
                encoded.overflow = true;
                self.key_next = true;
            }
        }
        Ok(encoded)
    }

    /// Where `frame` was to be coded in place and was not (`encoded`), the guest has dropped the
    /// frame it replaces: the stream starts again, its next frame an IDR picture.
    fn failed_in_place(&mut self, frame: &EncodeFrame, encoded: &Result<Encoded, BackendError>) {
        if frame.in_place
            && encoded.is_err()
            && let Ok(encoder) = self.made.get()
        {
            encoder.start_again();
        }
    }

    /// [`HostEncoder::encode`] from `source`'s host bytes, which the encoder uploads.
    #[cfg(test)]
    #[cfg(unix)]
    fn encode_from_host(
        &mut self,
        frame: &EncodeFrame,
        source: &EncodeSource,
        out: &mut [u8],
    ) -> Result<Encoded, BackendError> {
        let encoded = (self.taken(frame))
            .and_then(|input| self.encode_host(&input, source, out, frame.in_place));
        self.failed_in_place(frame, &encoded);
        encoded
    }
}

/// Takes `encoder` from the settings `old` to `new`, of the same sequence, from the next frame on
/// (module doc).
fn change(
    encoder: &mut VideoEncoder,
    old: &RgfxVideoEncodeSettings,
    new: &RgfxVideoEncodeSettings,
) -> Result<(), BackendError> {
    if rate_of(old) != rate_of(new) {
        encoder.set_rate_control(rate_of(new))?;
    }
    if frame_rate_of(old) != frame_rate_of(new) {
        encoder.set_frame_rate(frame_rate_of(new))?;
    }
    encoder.set_disposable(disposable(new));
    Ok(())
}

/// Whether the P pictures of `settings` are pictures no other predicts from
/// ([`RGFX_VIDEO_ENCODE_NON_REFERENCE`]).
fn disposable(settings: &RgfxVideoEncodeSettings) -> bool {
    settings.flags & RGFX_VIDEO_ENCODE_NON_REFERENCE != 0
}

impl<P: Platform> HostEncoder<P> for VaEncoder<P> {
    fn checks(&self) -> Box<dyn EncodeChecks> {
        Box::new(self.checks.clone())
    }

    fn encode(
        &mut self,
        frame: &EncodeFrame,
        source: &mut FrameSource<'_, P>,
        out: &mut [u8],
    ) -> Result<Encoded, BackendError> {
        let encoded = self.encode_into(frame, source, out);
        self.failed_in_place(frame, &encoded);
        encoded
    }
}

/// The rows of `p` as the VA crate's encoder reads a plane.
fn plane(p: &SourcePlane) -> Result<Plane<'_>, BackendError> {
    Ok(Plane {
        data: p.bytes()?,
        bytes_per_row: p.bytes_per_row,
    })
}

/// The Annex-B access unit of `sample`, NAL units behind four-byte big-endian lengths, of
/// `codec`, the parameter sets of `configuration` (an `avcC` or `hvcC` record) before them where
/// it is given.
pub(super) fn annex_b(
    codec: u32,
    configuration: Option<&[u8]>,
    sample: &[u8],
) -> Result<Vec<u8>, BackendError> {
    let mut au = Vec::with_capacity(sample.len() + 256);
    if let Some(record) = configuration {
        let sets: Vec<&[u8]> = if codec == RGFX_VIDEO_CODEC_H264 {
            let config = reims_vgpu_video::codec::h264::avcc::DecoderConfiguration::parse(record)
                .map_err(|e| format!("the encoder's avcC: {e:?}"))?;
            (config.sequence_parameter_sets.into_iter())
                .chain(config.picture_parameter_sets)
                .collect()
        } else {
            let config = reims_vgpu_video::codec::hevc::hvcc::DecoderConfiguration::parse(record)
                .map_err(|e| format!("the encoder's hvcC: {e:?}"))?;
            config.nal_units
        };
        for set in sets {
            au.extend_from_slice(&START_CODE);
            au.extend_from_slice(set);
        }
    }
    let mut rest = sample;
    while !rest.is_empty() {
        let (Some(len), Some(after)) = (rest.get(..4), rest.get(4..)) else {
            return Err("a sample's NAL unit length cut short".into());
        };
        let len = u32::from_be_bytes([len[0], len[1], len[2], len[3]]) as usize;
        let unit = after.get(..len).ok_or("a sample's NAL unit past its end")?;
        au.extend_from_slice(&START_CODE);
        au.extend_from_slice(unit);
        rest = &after[len..];
    }
    Ok(au)
}

/// VideoToolbox's paravirtual encoders the driver's profiles make (module doc): one for each
/// codec of which it encodes a profile, with those profiles and the largest picture any of them
/// takes.
pub(super) fn guest_encoders(supports: &[EncoderSupport]) -> Vec<Encoder> {
    let support = |s: &EncoderSupport| (s.profile, s.max_width, s.max_height, takes_constant_qp(s));
    encoders_of(supports.iter().map(support))
}

/// Whether the driver codes the profile of `support` at a constant QP (`VA_RC_CQP`).
fn takes_constant_qp(support: &EncoderSupport) -> bool {
    support.capabilities.rate_control.unwrap_or(0) & VA_RC_CQP != 0
}

/// A VideoToolbox paravirtual encoder on the VA crate's `VideoEncoder` (module doc), its source
/// frames read from the surfaces the guest lends.
pub(super) struct VaGuestEncoder<P: Platform> {
    display: Display,
    /// Each profile the driver encodes, with its quality range and whether it codes at a
    /// constant QP.
    ranges: Vec<GuestProfile>,
    encoder: VideoEncoder,
    settings: EncoderSettings,
    /// Whether a frame was encoded: until then, settings that make a new sequence make a new
    /// encoder.
    encoded: bool,
    /// What writes its source frames into the encoder's inputs on the GPU (module doc).
    fills: Fills<P>,
    /// Whether the session said the driver took another quality level ([`said_quality`]).
    quality_said: bool,
}

impl<P: Platform> VaGuestEncoder<P> {
    /// An encoder of `config` on `display`, whose driver encodes `supports`, its frames written
    /// into its inputs by `filler` where it is given (or why not).
    pub(super) fn new(
        display: &Display,
        supports: &[EncoderSupport],
        config: &EncoderConfig,
        filler: Result<Box<dyn GpuFiller<P>>, String>,
    ) -> Result<Self, VideoError> {
        let ranges: Vec<_> = (supports.iter())
            .map(|s| GuestProfile {
                profile: s.profile,
                quality_range: s.capabilities.quality_range,
                constant_qp: takes_constant_qp(s),
            })
            .collect();
        let settings = guest_settings(config, &ranges);
        let encoder = VideoEncoder::new(display, settings.clone()).map_err(super::video_error)?;
        Ok(Self {
            display: display.clone_ref(),
            ranges,
            encoder,
            settings,
            encoded: false,
            fills: Fills::new(filler),
            quality_said: false,
        })
    }

    /// The frame of `times` encoded from `planes`, the source surface's luma and chroma in
    /// `buffer`, over its pages, written by the GPU into an input of the encoder's (module doc);
    /// `None` where the write was declined, nothing written, which is said once a process. `Err`
    /// where the encode failed, or the write failed once on the GPU.
    fn filled(
        &mut self,
        buffer: &P::Buffer,
        planes: &[PlaneLayout; 2],
        times: &InputFrame<'_>,
    ) -> Result<Option<Vec<Coded<reims_vgpu_video::vaapi::Error>>>, VideoError> {
        let (width, height) = (self.settings.width, self.settings.height);
        let format = self.settings.input_format();
        let [luma, chroma] = buffer_planes(buffer, planes, (width, height), format);
        let filled = self.fills.fill(&self.encoder, &luma, &chroma);
        let Some(target) = filled.map_err(|error| VideoError::Malfunction(error.to_string()))?
        else {
            return Ok(None);
        };
        let coded = (self.encoder.encode_target(&target, times)).map_err(super::video_error)?;
        said_quality(&self.encoder, &mut self.quality_said);
        Ok(Some(coded))
    }
}

/// Says once a session, where `said` is false, that `encoder`'s driver refused the quality level
/// its settings ask for and took another or none (the VA crate's encoder docs, "The quality
/// level"), and counts the session ([`QUALITY_ADJUSTED_CODE`]).
fn said_quality(encoder: &VideoEncoder, said: &mut bool) {
    let Some(QualityLevel { asked, taken }) = encoder.quality_level() else {
        return;
    };
    if *said || taken == Some(asked) {
        return;
    }
    *said = true;
    reims_vgpu_vulkan::answer::count_kind(QUALITY_ADJUSTED_CODE);
    match taken {
        Some(taken) => log::info!(
            "hardware video: VA-API: an encode session's driver refused quality level {asked}; \
             the session codes at {taken}, the nearest level it takes"
        ),
        None => log::info!(
            "hardware video: VA-API: an encode session's driver refused quality level {asked} and \
             every other level of its range; the session codes at the driver's own"
        ),
    }
}

/// A profile a guest encoder codes, as the driver answers it.
#[derive(Clone, Copy, Debug)]
struct GuestProfile {
    profile: Profile,
    /// `VAConfigAttribEncQualityRange`.
    quality_range: Option<u32>,
    /// Whether its rate controls take a constant QP (`VA_RC_CQP`).
    constant_qp: bool,
}

/// The VA crate's settings of `config`: its settings, `Quality` (0 to 1) onto the profile's
/// quality levels as the device's `quality` (0 to 100) maps onto them. A constant QP the
/// profile's driver does not code at is the codec's default rate instead.
fn guest_settings(config: &EncoderConfig, ranges: &[GuestProfile]) -> EncoderSettings {
    let mut settings = config.settings.clone();
    let profile = (ranges.iter()).find(|p| p.profile == settings.profile);
    let range = profile.and_then(|p| p.quality_range);
    settings.quality_level =
        (config.quality).and_then(|quality| quality_level(quality_percent(quality), range));
    if matches!(settings.rate_control, RateControl::ConstantQp { .. })
        && !profile.is_some_and(|p| p.constant_qp)
    {
        let defaults = EncoderSettings::new(settings.profile, settings.width, settings.height);
        settings.rate_control = defaults.rate_control;
    }
    settings
}

/// `coded`'s errors as a guest's session sees them.
fn guest_coded(coded: Vec<Coded<reims_vgpu_video::vaapi::Error>>) -> Vec<Coded<VideoError>> {
    (coded.into_iter())
        .map(|coded| {
            coded.map_err(|failed| FailedSample {
                id: failed.id,
                error: failed.error.map(super::video_error),
            })
        })
        .collect()
}

impl<P: Platform> GuestEncoder<P> for VaGuestEncoder<P> {
    fn encode(
        &mut self,
        source: &GuestSource<'_, P>,
        frame: &SourceFrame,
    ) -> Result<Vec<Coded<VideoError>>, VideoError> {
        let [luma, chroma] = source_planes(source, &self.settings)?;
        let none = Plane {
            data: &[],
            bytes_per_row: 0,
        };
        let times = InputFrame {
            planes: [none, none],
            pts: frame.pts,
            duration: frame.duration,
            force_key_frame: frame.force_key_frame,
            id: frame.id,
        };
        if let Some(buffer) = source.buffer
            && let Some(coded) = self.filled(buffer, &[luma, chroma], &times)?
        {
            self.encoded = true;
            return Ok(guest_coded(coded));
        }
        self.fills.uploaded += 1;
        let view = (source.memory.host_view())
            .map_err(|error| VideoError::Malfunction(error.to_string()))?;
        let [y, uv] = host_planes(&view, &[luma, chroma])?;
        let input = InputFrame {
            planes: [
                Plane {
                    data: y,
                    bytes_per_row: luma.bytes_per_row,
                },
                Plane {
                    data: uv,
                    bytes_per_row: chroma.bytes_per_row,
                },
            ],
            ..times
        };
        let coded = self.encoder.encode(&input).map_err(super::video_error)?;
        said_quality(&self.encoder, &mut self.quality_said);
        drop(view);
        self.encoded = true;
        Ok(guest_coded(coded))
    }

    fn flush(&mut self) -> Result<Vec<Coded<VideoError>>, VideoError> {
        Ok(guest_coded(self.encoder.flush()))
    }

    fn set_qp(&mut self, qp: u8) -> Result<(), VideoError> {
        (self.encoder.set_rate_control(RateControl::at_qp(qp))).map_err(super::video_error)
    }

    /// The bitrate, the frame rate and the key-frame interval go to the encoder from the next
    /// frame; anything else, a change of the rate control's mode among it, makes a new encoder
    /// before the first frame, and after it is taken and left out: the running sequence keeps
    /// its own to its end (`running_takes`).
    fn reconfigure(&mut self, config: &EncoderConfig) -> Result<(), VideoError> {
        let asked = guest_settings(config, &self.ranges);
        let new = running_takes(&self.settings, &asked);
        if new != asked && !self.encoded {
            self.encoder =
                VideoEncoder::new(&self.display, asked.clone()).map_err(super::video_error)?;
            self.settings = asked;
            return Ok(());
        }
        if new.rate_control != self.settings.rate_control {
            (self.encoder.set_rate_control(new.rate_control)).map_err(super::video_error)?;
        }
        if new.frame_rate != self.settings.frame_rate {
            (self.encoder.set_frame_rate(new.frame_rate)).map_err(super::video_error)?;
        }
        (self.encoder)
            .set_key_frame_interval(new.key_frame_interval, new.key_frame_interval_duration);
        self.settings = new;
        Ok(())
    }
}

#[cfg(test)]
#[cfg(unix)]
mod tests;
