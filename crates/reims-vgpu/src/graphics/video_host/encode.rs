//! The host's own encode sessions on the reims-graphics device ([`HostEncodeSession`]): hardware
//! encode on a host API whose work no runtime queue carries (VA-API, NVENC), whose access units
//! the host writes into the guest's buffers, and whose session event the host signals. A backend
//! gives the encoder ([`HostEncoder`]); the rest, here, is the same for every backend:
//!
//! - **An encode** ([`GraphicsVideoSession::encode`]) checks the op on the thread that takes the
//!   command buffer: the settings it carries (the session's first encode carries them, and each
//!   change after), the source's size against them, and the buffers the access unit and its
//!   result go in, and sends the frame to the session's encode thread
//!   (`reims-vgpu.graphics-video-encode`). A refusal faults the command buffer and spends no value
//!   of the event. The settings come first, on their own
//!   ([`GraphicsVideoSession::encode_settings`]), and stay the session's whatever becomes of the
//!   frame they came with: the first frame the encode thread is sent after them carries them.
//! - **The encode thread** has the encoder, and encodes each frame in the order taken: the backend
//!   reads the source's planes where they lie, in the surface's pages or its device caches, by a
//!   device of its own ([`FrameSource::planes`]), or as host bytes ([`FrameSource::host`]): in the
//!   surface's pages, or, for a plane in the surface's device cache, in a staging buffer the GPU
//!   copies the plane into first. The encode writes the access unit into the bitstream buffer
//!   where it fits; the thread writes the frame's
//!   [`RgfxVideoEncodeResult`] after it, and then signals the encode's value. An access unit
//!   past the capacity is not written ([`RGFX_VIDEO_ENCODE_OVERFLOW`]), and a frame the encode
//!   fails gets [`RGFX_VIDEO_ENCODE_FAILED`]: the command buffer completes as any other.
//! - **The source** is read once its command buffer's waits are done: the guest writes it again
//!   only after the command buffer completes, which waits for the encode's value, so the encode
//!   thread may read it in place.
//! - **An end** ([`Drop`]) closes the encode thread's queue and waits up to [`TEARDOWN_WAIT`] for
//!   the last value: the thread finishes every frame it was given first.
//! - **A frame that never comes back** ([`ENCODE_WAIT`]). The backend bounds its own waits for its
//!   hardware, but a call into its driver may stand for good, whatever it waits for. So another
//!   thread of the session (`reims-vgpu.graphics-video-watch`) looks at how long the encode thread
//!   is at a frame. Past the bound, and [`AWAKE`] beside it, the session is lost: every frame it holds is answered as one the
//!   encode failed, and so is each later one at once, so the guest's app gets its error and makes
//!   another session or encodes by itself. The encode thread is left where it stands, with the one
//!   frame's source and buffers, writes nothing more into the guest's ([`Frames::answer`],
//!   [`AccessUnit::put`]), and neither the session's end nor the process's exit waits for it. Where
//!   the call returns after all, the thread lets go of it all and ends.
//!
//! The session logs the first frame of each result at `info` ("hardware video: ..."), and its
//! counts and its frames' times at its end.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use reims_vgpu_graphics::ops::video::{
    RGFX_VIDEO_ENCODE_FAILED, RGFX_VIDEO_ENCODE_INTERACTIVE, RGFX_VIDEO_ENCODE_NON_REFERENCE,
    RGFX_VIDEO_ENCODE_OK, RGFX_VIDEO_ENCODE_OVERFLOW, RGFX_VIDEO_ENCODE_REORDERED,
    RGFX_VIDEO_ENCODED_KEYFRAME, RGFX_VIDEO_ENCODED_PARAMETER_SETS, RGFX_VIDEO_ENTROPY_CABAC,
    RGFX_VIDEO_ENTROPY_CAVLC, RGFX_VIDEO_RATE_CBR, RGFX_VIDEO_RATE_CQP, RGFX_VIDEO_RATE_VBR,
    RgfxVideoEncodeResult, RgfxVideoEncodeSettings,
};
use reims_vgpu_graphics::wire::{
    RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_ENCODE,
    RGFX_VIDEO_ENCODE_CAP_INTERACTIVE, RGFX_VIDEO_FORMAT_NV12, RGFX_VIDEO_FORMAT_P010,
    RGFX_VIDEO_H264_BASELINE, RGFX_VIDEO_H264_HIGH, RGFX_VIDEO_H264_MAIN, RGFX_VIDEO_HEVC_MAIN,
    RGFX_VIDEO_HEVC_MAIN_10, RgfxVideoCodecCaps, RgfxVideoEncodeCaps,
};
use reims_vgpu_video::codec::encode::{FrameRate, Profile, RateControl};
use reims_vgpu_video::core::device_wait::DEVICE_WAIT;
use reims_vgpu_video::core::runtime::{Bell, MonoTime, Runtime};
use reims_vgpu_vulkan::core::host::HostPtr;
use reims_vgpu_vulkan::core::platform::Handle as _;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::event::{EventRef, SharedEvent as _};
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::raise::{Raise, RaiseResult};
use reims_vgpu_vulkan::core::sync::{Mutex, MutexGuard};
use reims_vgpu_vulkan::core::work::standby;
use zerocopy::IntoBytes;

use super::super::decode::{Decoded, GraphicsVideoSession, VideoDecode, VideoEncode, op_fault};
use super::{
    BackendError, FAILURES_LOGGED, H264_TOP_LEVEL, HEVC_TOP_LEVEL, OutputPlane, SourcePlane, Stage,
    Staged, TEARDOWN_WAIT, output_plane_of, plane_end,
};

/// One frame a backend's encoder takes ([`HostEncoder::encode`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct EncodeFrame {
    /// The settings from this frame on, where they changed since the last frame; the first
    /// frame's are always here.
    pub(crate) settings: Option<RgfxVideoEncodeSettings>,
    /// The frame's place in display order.
    pub(crate) frame_index: u64,
    /// Whether it must be a keyframe.
    pub(crate) force_keyframe: bool,
    /// Whether it is coded in place of the last frame taken, which the guest drops
    /// (`RGFX_VIDEO_ENCODE_IN_PLACE`): from the references that frame was coded from. A backend
    /// that cannot (no frame held, B pictures) fails the frame's encode.
    pub(crate) in_place: bool,
}

/// What a backend's hardware takes of the settings an encode carries, asked on the thread that
/// takes the encode's command buffer.
pub(crate) trait EncodeChecks: Send + Sync + 'static {
    /// Checks `settings` beyond what the session checks of every backend's (their size, format,
    /// profile, rate control and entropy). `Err` faults the encode's command buffer.
    fn check(&self, settings: &RgfxVideoEncodeSettings) -> Result<(), BackendError>;
}

/// A backend's encoder of one codec, which its session's encode thread has
/// ([`HostEncodeSession`]).
pub(crate) trait HostEncoder<P: Platform>: Send + 'static {
    /// What its hardware takes of the settings, as it answers for as long as the session lives.
    fn checks(&self) -> Box<dyn EncodeChecks>;

    /// Encodes the next frame taken, in display order, from `source`'s planes, with the settings
    /// it carries applied from it on, and writes its access unit, NAL units in Annex-B form, its
    /// keyframe's parameter sets before its slices, into `out` where it fits there. Answers what
    /// came of it; `Err` where the hardware did not encode it, which the session logs.
    fn encode(
        &mut self,
        frame: &EncodeFrame,
        source: &mut FrameSource<'_, P>,
        out: &mut dyn AccessUnit,
    ) -> Result<Encoded, BackendError>;
}

/// Where a frame's access unit goes ([`HostEncoder::encode`]).
pub(crate) trait AccessUnit {
    /// Writes `unit`, the frame's whole, and answers whether it fits: nothing is written of one
    /// that does not, nor of a frame whose session was lost meanwhile (the module docs).
    fn put(&mut self, unit: &[u8]) -> bool;
}

/// A test's own memory.
#[cfg(test)]
impl AccessUnit for Vec<u8> {
    fn put(&mut self, unit: &[u8]) -> bool {
        let to = self.get_mut(..unit.len());
        to.map(|to| to.copy_from_slice(unit)).is_some()
    }
}

/// An encoder a test reaches into while its session has it.
#[cfg(test)]
impl<P: Platform, E: HostEncoder<P>> HostEncoder<P> for Arc<Mutex<E>> {
    fn checks(&self) -> Box<dyn EncodeChecks> {
        self.lock().checks()
    }

    fn encode(
        &mut self,
        frame: &EncodeFrame,
        source: &mut FrameSource<'_, P>,
        out: &mut dyn AccessUnit,
    ) -> Result<Encoded, BackendError> {
        self.lock().encode(frame, source, out)
    }
}

/// An encoder `E` of a backend's API as its frames' settings make it and make it again.
pub(crate) struct MadeEncoder<E> {
    encoder: Option<E>,
    /// The settings in force: the last ones `encoder` took.
    settings: Option<RgfxVideoEncodeSettings>,
    /// Settings a frame carried whose encoder was not made, or which the encoder there was refused:
    /// each later frame that carries none makes one of them, until one is made, as the guest sends
    /// its settings once. Set only while `encoder` is `None`.
    unmade: Option<RgfxVideoEncodeSettings>,
    /// Why no encoder is made or used any more (`Self::give_up`, which Windows alone has).
    given_up: Option<String>,
    /// The makes the test fails before they reach the backend.
    #[cfg(test)]
    pub(crate) fail_makes: usize,
}

impl<E> Default for MadeEncoder<E> {
    fn default() -> Self {
        Self {
            encoder: None,
            settings: None,
            unmade: None,
            given_up: None,
            #[cfg(test)]
            fail_makes: 0,
        }
    }
}

impl<E> MadeEncoder<E> {
    /// The encoder; `Err` where none is made.
    pub(crate) fn get(&mut self) -> Result<&mut E, BackendError> {
        if let Some(why) = &self.given_up {
            return Err(why.clone().into());
        }
        let encoder = self.encoder.as_mut();
        encoder.ok_or_else(|| "an encode with no settings".into())
    }

    /// The settings in force: the last ones the encoder took.
    #[cfg(any(windows, test))]
    pub(crate) fn settings(&self) -> Option<RgfxVideoEncodeSettings> {
        self.encoder.as_ref().and(self.settings)
    }

    /// Lets go of an encoder that failed a frame: the next frame makes one of the settings in
    /// force, or of those it carries.
    #[cfg(any(windows, test))]
    pub(crate) fn unmake(&mut self) {
        if self.encoder.take().is_some() {
            self.unmade = self.settings;
        }
    }

    /// Lets go of an encoder that missed a deadline, and makes no other: its device may still be at
    /// the frame, so each later frame of the session fails with `why`, and none is put behind it.
    #[cfg(any(windows, test))]
    pub(crate) fn give_up(&mut self, why: String) {
        self.encoder = None;
        self.given_up = Some(why);
    }

    /// Takes the settings a frame carries, `carried`, from it on, and answers the encoder: `make`
    /// makes one where they start a new sequence ([`new_sequence`]) or none is made, else `change`
    /// takes them from the old ones, its second argument, to the new. Where the frame carries none
    /// and the encoder of the last settings was not made, makes it again. An encoder that refuses a
    /// change goes, as it may have taken part of it, and the next frame makes one of the new
    /// settings.
    pub(crate) fn take(
        &mut self,
        carried: Option<&RgfxVideoEncodeSettings>,
        make: impl FnOnce(&RgfxVideoEncodeSettings) -> Result<E, BackendError>,
        change: impl FnOnce(
            &mut E,
            &RgfxVideoEncodeSettings,
            &RgfxVideoEncodeSettings,
        ) -> Result<(), BackendError>,
    ) -> Result<&mut E, BackendError> {
        if self.given_up.is_some() {
            return self.get();
        }
        let Some(settings) = carried.copied().or(self.unmade) else {
            return self.get();
        };
        match (self.encoder.as_mut(), self.settings.as_ref()) {
            (Some(encoder), Some(old)) if !new_sequence(old, &settings) => {
                if let Err(refused) = change(encoder, old, &settings) {
                    self.encoder = None;
                    self.unmade = Some(settings);
                    return Err(refused);
                }
            }
            _ => {
                self.encoder = None;
                self.unmade = Some(settings);
                #[cfg(test)]
                if self.fail_makes > 0 {
                    self.fail_makes -= 1;
                    return Err("a make the test fails".into());
                }
                self.encoder = Some(make(&settings)?);
                self.unmade = None;
            }
        }
        self.settings = Some(settings);
        self.get()
    }
}

/// One frame's source as a backend's encode reads it ([`HostEncoder::encode`]): its planes
/// where they lie, or their host bytes. Either way they hold the frame until its value is
/// signalled (the module docs).
pub(crate) struct FrameSource<'a, P: Platform> {
    source: &'a Source<P>,
    stage: &'a mut Stage<P>,
    /// Where the planes in a device cache are staged, once [`Self::host`] staged them.
    staged: Option<Staged>,
    clock: &'a dyn Runtime,
    /// How long that copy took, its wait included.
    staging: Duration,
}

impl<P: Platform> FrameSource<'_, P> {
    /// The luma plane and the chroma plane where they lie: in the surface's pages, or in its
    /// device caches. Each holds the frame's rows from its first.
    pub(crate) fn planes(&self) -> [&OutputPlane<P>; 2] {
        [&self.source.luma, &self.source.chroma]
    }

    /// The frame's width and height, the settings'.
    pub(crate) fn size(&self) -> (u32, u32) {
        (self.source.width, self.source.height)
    }

    /// The planes' host bytes: each plane's own in the surface's pages, and, for a plane in a
    /// device cache, the session's staging buffer, which the GPU copies the plane into at its own
    /// pitch, once.
    pub(crate) fn host(&mut self) -> Result<EncodeSource, BackendError> {
        let staged = match self.staged {
            Some(staged) => staged,
            None => {
                let start = self.clock.now();
                let staged =
                    (self.stage).copy_out_of_caches(&self.source.luma, &self.source.chroma)?;
                self.staging = self.clock.elapsed_since(start);
                self.staged = Some(staged);
                staged
            }
        };
        let stage = &*self.stage;
        let plane = |p: &OutputPlane<P>, at: Option<u64>| -> Result<SourcePlane, BackendError> {
            let first = match (at, p.host) {
                (Some(at), _) => {
                    let buffer = stage.buffer.as_ref().ok_or("no staging buffer")?;
                    buffer.contents().wrapping_add(at)
                }
                (None, Some(host)) => host,
                (None, None) => return Err("a source plane with no host bytes".into()),
            };
            let (Ok(bytes_per_row), Ok(row_bytes), Ok(rows)) = (
                usize::try_from(p.bytes_per_row),
                usize::try_from(p.row_bytes),
                usize::try_from(p.height),
            ) else {
                return Err("a source plane past the host's address space".into());
            };
            Ok(SourcePlane {
                at: first.as_ptr::<u8>().cast_const(),
                bytes_per_row,
                row_bytes,
                rows,
            })
        };
        Ok(EncodeSource {
            luma: plane(&self.source.luma, staged.luma)?,
            chroma: plane(&self.source.chroma, staged.chroma)?,
            width: self.source.width,
            height: self.source.height,
        })
    }

    /// How long the copy of a plane out of its device cache took for [`Self::host`]; `None` where
    /// none was copied.
    fn staged(&self) -> Option<Duration> {
        self.staged
            .filter(|staged| staged.luma.is_some() || staged.chroma.is_some())
            .map(|_| self.staging)
    }
}

/// The source of one frame, as host bytes ([`FrameSource::host`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct EncodeSource {
    /// The luma plane: `height` rows of `width` samples.
    pub(crate) luma: SourcePlane,
    /// The chroma plane: half as many rows of `width / 2` pairs of samples.
    pub(crate) chroma: SourcePlane,
    /// The frame's width, the settings'.
    pub(crate) width: u32,
    /// The frame's height, the settings'.
    pub(crate) height: u32,
}

/// What came of one frame's encode ([`HostEncoder::encode`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Encoded {
    /// The access unit's bytes: written at the front of `out`, or, where `overflow`, the bytes
    /// it needed.
    pub(crate) size: u64,
    /// The access unit did not fit, and nothing of it was written; the encoder's next one is a
    /// keyframe.
    pub(crate) overflow: bool,
    /// The access unit is a keyframe.
    pub(crate) keyframe: bool,
    /// It carries the parameter sets.
    pub(crate) parameter_sets: bool,
    /// The frame it holds, by its encode's `frame_index`.
    pub(crate) frame_index: u64,
    /// `RGFX_VIDEO_PICTURE_*`.
    pub(crate) picture_type: u32,
}

impl Encoded {
    /// The result the guest reads.
    fn result(self) -> RgfxVideoEncodeResult {
        let mut flags = 0;
        if self.keyframe {
            flags |= RGFX_VIDEO_ENCODED_KEYFRAME;
        }
        if self.parameter_sets {
            flags |= RGFX_VIDEO_ENCODED_PARAMETER_SETS;
        }
        RgfxVideoEncodeResult {
            status: if self.overflow {
                RGFX_VIDEO_ENCODE_OVERFLOW
            } else {
                RGFX_VIDEO_ENCODE_OK
            },
            flags,
            bitstream_size: self.size,
            frame_index: self.frame_index,
            picture_type: self.picture_type,
            reserved_1c: 0,
        }
    }
}

/// A command-buffer fault for an encode the session could not take.
fn encode_fault(what: impl std::fmt::Display) -> Raise {
    op_fault(format_args!("a video encode: {what}"))
}

/// Checks `settings` of a session of `codec` as every backend takes them: an even size of at
/// least one sample pair, one profile of the codec, the format its bit depth has, a rate control
/// the wire names, and an entropy coder the profile has.
pub(crate) fn check_settings(codec: u32, settings: &RgfxVideoEncodeSettings) -> Result<(), String> {
    let s = settings;
    if s.width == 0 || s.height == 0 || s.width % 2 != 0 || s.height % 2 != 0 {
        return Err(format!(
            "a 4:2:0 frame of {}x{}: not an even size",
            s.width, s.height
        ));
    }
    let format = match (codec, s.profile) {
        (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_BASELINE | RGFX_VIDEO_H264_MAIN)
        | (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_HIGH)
        | (RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_HEVC_MAIN) => RGFX_VIDEO_FORMAT_NV12,
        (RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_HEVC_MAIN_10) => RGFX_VIDEO_FORMAT_P010,
        (codec, profile) => return Err(format!("profile {profile:#x} of codec {codec}")),
    };
    if s.format != format {
        return Err(format!(
            "a source of format {:#x} for profile {:#x}",
            s.format, s.profile
        ));
    }
    if !matches!(
        s.rate_control,
        RGFX_VIDEO_RATE_CQP | RGFX_VIDEO_RATE_CBR | RGFX_VIDEO_RATE_VBR
    ) {
        return Err(format!("rate control {}", s.rate_control));
    }
    let entropy_taken = match (codec, s.entropy) {
        // The profile's own.
        (_, 0) => true,
        (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_ENTROPY_CAVLC) => true,
        (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_ENTROPY_CABAC) => s.profile != RGFX_VIDEO_H264_BASELINE,
        _ => false,
    };
    if !entropy_taken {
        return Err(format!(
            "entropy {} for profile {:#x} of codec {codec}",
            s.entropy, s.profile
        ));
    }
    Ok(())
}

/// The profiles the wire names, each by its codec and its bit: HEVC Main 4:2:2 10, which
/// VideoToolbox's paravirtual encoders alone take, has none.
const PROFILES: [(Profile, u32, u32); 5] = [
    (
        Profile::H264ConstrainedBaseline,
        RGFX_VIDEO_CODEC_H264,
        RGFX_VIDEO_H264_BASELINE,
    ),
    (
        Profile::H264Main,
        RGFX_VIDEO_CODEC_H264,
        RGFX_VIDEO_H264_MAIN,
    ),
    (
        Profile::H264High,
        RGFX_VIDEO_CODEC_H264,
        RGFX_VIDEO_H264_HIGH,
    ),
    (
        Profile::HevcMain,
        RGFX_VIDEO_CODEC_HEVC,
        RGFX_VIDEO_HEVC_MAIN,
    ),
    (
        Profile::HevcMain10,
        RGFX_VIDEO_CODEC_HEVC,
        RGFX_VIDEO_HEVC_MAIN_10,
    ),
];

/// The wire's codec and profile bit of an encode profile, where it names one ([`PROFILES`]).
pub(crate) fn wire_profile(profile: Profile) -> Option<(u32, u32)> {
    (PROFILES.iter())
        .find(|(p, ..)| *p == profile)
        .map(|&(_, codec, bit)| (codec, bit))
}

/// The encode profile of the wire's `profile` bit of `codec`.
pub(crate) fn encode_profile(codec: u32, profile: u32) -> Option<Profile> {
    (PROFILES.iter())
        .find(|&&(_, c, bit)| (c, bit) == (codec, profile))
        .map(|&(p, ..)| p)
}

/// The encode entry of `codec` in `entries`, made where there is none yet: to the codec's top
/// level, from `min_size` by `min_size`, its most sizes, references and pictures not yet bounded,
/// which the caller holds to each profile's.
pub(crate) fn encode_entry(
    entries: &mut Vec<RgfxVideoCodecCaps>,
    codec: u32,
    min_size: u32,
) -> &mut RgfxVideoCodecCaps {
    let index = (entries.iter().position(|e| e.codec == codec)).unwrap_or_else(|| {
        entries.push(RgfxVideoCodecCaps {
            codec,
            direction: RGFX_VIDEO_ENCODE,
            max_level: if codec == RGFX_VIDEO_CODEC_H264 {
                H264_TOP_LEVEL
            } else {
                HEVC_TOP_LEVEL
            },
            min_size: [min_size; 2],
            max_size: [u32::MAX; 2],
            max_dpb_pictures: u32::MAX,
            max_references: u32::MAX,
            ..RgfxVideoCodecCaps::default()
        });
        entries.len() - 1
    });
    &mut entries[index]
}

/// The wire's source format of an encode profile, by its bit depth.
pub(crate) fn source_format(profile: Profile) -> u32 {
    if profile.bit_depth() > 8 {
        RGFX_VIDEO_FORMAT_P010
    } else {
        RGFX_VIDEO_FORMAT_NV12
    }
}

/// Ours: the frame rate where the guest says none.
const DEFAULT_FRAME_RATE: FrameRate = FrameRate::new(30, 1);

/// The frame rate `settings` asks for; [`DEFAULT_FRAME_RATE`] where it says none.
pub(crate) fn frame_rate_of(settings: &RgfxVideoEncodeSettings) -> FrameRate {
    match (settings.frame_rate_num, settings.frame_rate_den) {
        (0, _) | (_, 0) => DEFAULT_FRAME_RATE,
        (num, den) => FrameRate::new(num, den),
    }
}

/// The rate control `settings` asks for.
pub(crate) fn rate_of(settings: &RgfxVideoEncodeSettings) -> RateControl {
    let qp = |qp: u32| u8::try_from(qp.min(51)).unwrap_or(51);
    match settings.rate_control {
        RGFX_VIDEO_RATE_CQP => RateControl::ConstantQp {
            intra: qp(settings.qp_i),
            predicted: qp(settings.qp_p),
            bidirectional: qp(settings.qp_b),
        },
        RGFX_VIDEO_RATE_CBR => RateControl::ConstantBitRate {
            bits_per_second: rate_bits(settings.average_bitrate),
        },
        _ => {
            let (average, peak) = variable_rates(settings);
            RateControl::VariableBitRate {
                average_bits_per_second: average,
                peak_bits_per_second: peak,
            }
        }
    }
}

/// A rate in bits a second as the arms' encoders take one: a u32's largest past one, and at least
/// one.
fn rate_bits(rate: u64) -> u32 {
    u32::try_from(rate).unwrap_or(u32::MAX).max(1)
}

/// Ours: a VBR's peak where the guest sets none, as a share of its average: 1.05.
const PEAK_NUMERATOR: u64 = 21;
const PEAK_DENOMINATOR: u64 = 20;

/// What a codec's entry and its encode caps say its sessions take, which [`EncodeChecks::check`]
/// holds settings to.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    /// The sizes the codec's entry gives.
    min_size: [u32; 2],
    max_size: [u32; 2],
    /// The rate controls the entry lists, `1 << RGFX_VIDEO_RATE_*` bits.
    rate_controls: u32,
    /// Whether the entry lets the guest choose which pictures are references
    /// (`RGFX_VIDEO_ENCODE_CAP_INTERACTIVE`).
    interactive: bool,
}

impl Limits {
    /// The limits of a codec's `entry` and its `encode`.
    pub(crate) fn of(entry: &RgfxVideoCodecCaps, encode: &RgfxVideoEncodeCaps) -> Limits {
        Limits {
            min_size: entry.min_size,
            max_size: entry.max_size,
            rate_controls: encode.rate_controls,
            interactive: encode.flags & RGFX_VIDEO_ENCODE_CAP_INTERACTIVE != 0,
        }
    }

    /// Whether `settings`, of `profile`, lie in them: their size, no B-frame, a rate control
    /// `lister`, the encoder's API as the refusal names it, lists, and pictures the guest chooses
    /// as references ([`RGFX_VIDEO_ENCODE_INTERACTIVE`]) where the entry takes them, in display
    /// order; [`RGFX_VIDEO_ENCODE_NON_REFERENCE`] is such a stream's alone.
    pub(crate) fn take(
        &self,
        settings: &RgfxVideoEncodeSettings,
        profile: impl std::fmt::Debug,
        lister: &str,
    ) -> Result<(), BackendError> {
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
                "rate control {}, which {lister} does not list",
                settings.rate_control
            )
            .into());
        }
        let asks = |flag| settings.flags & flag != 0;
        let interactive = asks(RGFX_VIDEO_ENCODE_INTERACTIVE);
        if interactive && !self.interactive {
            return Err(format!(
                "references the guest chooses, of {profile:?}, which {lister} does not list"
            )
            .into());
        }
        if interactive && asks(RGFX_VIDEO_ENCODE_REORDERED) {
            return Err("references the guest chooses, of frames in coding order".into());
        }
        if !interactive && asks(RGFX_VIDEO_ENCODE_NON_REFERENCE) {
            return Err("a picture that is no reference, of references the encoder chooses".into());
        }
        Ok(())
    }
}

/// The average and the peak of `settings`' VBR, in bits a second, the peak no less than the
/// average.
fn variable_rates(settings: &RgfxVideoEncodeSettings) -> (u32, u32) {
    let average = rate_bits(settings.average_bitrate);
    let peak = match settings.max_bitrate {
        0 => (u64::from(average).checked_mul(PEAK_NUMERATOR))
            .map_or(u32::MAX, |b| rate_bits(b / PEAK_DENOMINATOR)),
        peak => rate_bits(peak),
    };
    (average, peak.max(average))
}

/// Whether `new` starts a new sequence after `old` (the wire's settings doc): another size,
/// format, profile, level, entropy coder, B-frames, keyframe interval, colour or frame order
/// ([`RGFX_VIDEO_ENCODE_REORDERED`], and [`RGFX_VIDEO_ENCODE_INTERACTIVE`]).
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

/// The bytes a sample of `settings`' format takes.
fn bytes_per_sample(settings: &RgfxVideoEncodeSettings) -> u64 {
    if settings.format == RGFX_VIDEO_FORMAT_P010 {
        2
    } else {
        1
    }
}

/// An encode's source: its planes, held until its value is signalled.
struct Source<P: Platform> {
    luma: OutputPlane<P>,
    chroma: OutputPlane<P>,
    width: u32,
    height: u32,
}

impl<P: Platform> Source<P> {
    /// The source of `encode` at `settings`' size: each plane's rows of the frame, from its
    /// first; a fault where a plane holds fewer rows or narrower ones.
    fn of(encode: &VideoEncode<'_, P>, settings: &RgfxVideoEncodeSettings) -> RaiseResult<Self> {
        let sample = bytes_per_sample(settings);
        let (width, height) = (u64::from(settings.width), u64::from(settings.height));
        let row = width * sample;
        let luma = output_plane_of(&encode.luma, height, row).map_err(encode_fault)?;
        let chroma = output_plane_of(&encode.chroma, height / 2, row).map_err(encode_fault)?;
        Ok(Self {
            luma,
            chroma,
            width: settings.width,
            height: settings.height,
        })
    }
}

/// Where an encode's access unit and result go.
struct Out<P: Platform> {
    _bitstream: P::Buffer,
    at: HostPtr,
    capacity: usize,
    _result: P::Buffer,
    result_at: HostPtr,
}

impl<P: Platform> Out<P> {
    /// The access unit's bytes and the result's of `encode`, which it holds; a fault where either
    /// buffer has no host bytes, or the two overlap.
    fn of(encode: &VideoEncode<'_, P>) -> RaiseResult<Self> {
        let host = |buffer: &P::Buffer, what| {
            let contents = buffer.contents();
            if contents.is_null() {
                return Err(encode_fault(format_args!(
                    "{what} in a buffer with no host bytes"
                )));
            }
            Ok(contents)
        };
        let bitstream = host(encode.bitstream, "an access unit")?;
        let result = host(encode.result, "a result")?;
        let capacity = usize::try_from(encode.bitstream_capacity)
            .map_err(|_| encode_fault("a capacity past the host's address space"))?;
        let at = bitstream.wrapping_add(encode.bitstream_offset);
        let result_at = result.wrapping_add(encode.result_offset);
        let span = |p: HostPtr, len: u64| {
            let first = u64::try_from(p.addr()).unwrap_or(u64::MAX);
            (first, first.saturating_add(len))
        };
        let au = span(at, encode.bitstream_capacity);
        let res = span(result_at, size_of::<RgfxVideoEncodeResult>() as u64);
        if au.0 < res.1 && res.0 < au.1 {
            return Err(encode_fault("a result inside the access unit's capacity"));
        }
        Ok(Self {
            _bitstream: encode.bitstream.clone_ref(),
            at,
            capacity,
            _result: encode.result.clone_ref(),
            result_at,
        })
    }
}

impl<P: Platform> Out<P> {
    /// Writes `result`, the frame's.
    fn write_result(&self, result: &RgfxVideoEncodeResult) {
        // SAFETY: the result's 32 bytes from `result_at` lie in its Shared buffer's host bytes
        // (the op's check), which this holds, apart from the access unit's; the guest reads them
        // once the frame's value is signalled, which comes after.
        unsafe {
            std::ptr::copy_nonoverlapping(
                result.as_bytes().as_ptr(),
                self.result_at.as_ptr::<u8>(),
                size_of::<RgfxVideoEncodeResult>(),
            );
        }
    }
}

/// How long the encode thread may be at one frame, or at its encoder's end, before the session is
/// lost (the module docs): twice what a backend waits for its hardware's work on one
/// ([`DEVICE_WAIT`]), as a frame may make its encoder first, which waits for memory and for the
/// GPU's context. Ours.
const ENCODE_WAIT: Duration = Duration::from_secs(2 * DEVICE_WAIT.as_secs());

/// How long the encode thread has past [`ENCODE_WAIT`], from when its watch sees it late: where the
/// host slept meanwhile, which the clock counts, a frame that was coding then ends well within it.
/// Ours.
const AWAKE: Duration = Duration::from_secs(1);

// The session's end waits for its last frame's answer, which a lost one has by then.
const _: () = assert!(ENCODE_WAIT.as_nanos() + AWAKE.as_nanos() < TEARDOWN_WAIT.as_nanos());

/// One encode's work for the encode thread.
struct Job<P: Platform> {
    value: u64,
    frame: EncodeFrame,
    source: Source<P>,
    /// When the session took the encode, on the session's clock ([`Counts::waited`]).
    taken: MonoTime,
}

/// A session's frames not answered yet, which the guest's thread, the encode thread and the one
/// that watches it share (the module docs).
struct Frames<P: Platform> {
    clock: Arc<dyn Runtime>,
    event: P::SharedEvent,
    /// The last value signalled: two threads may answer frames as a session is lost, and the event
    /// only ever goes on.
    signalled: Mutex<u64>,
    state: Mutex<Unanswered<P>>,
    /// Rung as the encode thread has something to do.
    work: Bell,
    /// Rung as a frame is answered, as the session is lost and as the encode thread ends.
    answered: Bell,
    /// Rung as the encode thread is at something while the watch rests, and as it ends.
    watch: Bell,
}

/// What [`Frames`] guards.
struct Unanswered<P: Platform> {
    /// Each frame's value and where its answer goes, the oldest first.
    outs: VecDeque<(u64, Out<P>)>,
    /// Those the encode thread has not taken.
    jobs: VecDeque<Job<P>>,
    /// Since when the encode thread is at the oldest, or at its encoder's end, and what gives its
    /// step of the exit gate up.
    at: Option<(MonoTime, Option<reims_vgpu_vulkan::exit_gate::Waiver>)>,
    /// The watch waits for no time: it is rung as the thread is at something.
    watch_rests: bool,
    /// No frame comes after those there are: the session ends.
    closed: bool,
    /// The encode thread stands (the module docs).
    lost: bool,
    /// The encode thread let go of its encoder.
    ended: bool,
}

impl<P: Platform> Frames<P> {
    fn new(clock: Arc<dyn Runtime>, event: P::SharedEvent) -> Self {
        Self {
            clock,
            event,
            signalled: Mutex::new(0),
            state: Mutex::new(Unanswered {
                outs: VecDeque::new(),
                jobs: VecDeque::new(),
                at: None,
                watch_rests: false,
                closed: false,
                lost: false,
                ended: false,
            }),
            work: Bell::new(),
            answered: Bell::new(),
            watch: Bell::new(),
        }
    }

    /// Signals `value`, its frame answered, all it held let go of.
    fn signal(&self, value: u64) {
        let mut signalled = self.signalled.lock();
        if *signalled < value {
            *signalled = value;
            self.event.set_signaled_value(value);
        }
        drop(signalled);
        self.answered.ring();
    }

    /// Takes `job` for the encode thread, its answer to go to `out`, once it holds [`QUEUED`]
    /// beside the one it is at, at most. Of a lost session the frame is answered here.
    fn take(&self, job: Job<P>, out: Out<P>) {
        let value = job.value;
        let mut job = Some((job, out));
        self.answered.wait(&*self.clock, || {
            let mut state = self.state.lock();
            if state.lost {
                return Some(());
            }
            if state.outs.len() > QUEUED {
                return None;
            }
            if let Some((job, out)) = job.take() {
                state.outs.push_back((value, out));
                state.jobs.push_back(job);
            }
            Some(())
        });
        match job {
            None => self.work.ring(),
            Some((job, out)) => {
                out.write_result(&failed());
                drop((job, out));
                self.signal(value);
            }
        }
    }

    /// The encode thread's next frame; `None` once there is none to come, and where the session
    /// was lost.
    fn next(&self) -> Option<Job<P>> {
        let next = self.work.wait(&*self.clock, || {
            let mut state = self.state.lock();
            match state.jobs.pop_front() {
                Some(job) => Some(Some(job)),
                None => (state.closed || state.lost).then_some(None),
            }
        });
        next.flatten()
    }

    /// The encode thread is at its next frame, or at its encoder's end, from now, in `step`.
    fn begin(&self, step: &reims_vgpu_vulkan::exit_gate::Step) {
        let rests = {
            let mut state = self.state.lock();
            let waiver = step.waiver();
            // Nothing watches the thread of a lost session any more.
            if let (true, Some(waiver)) = (state.lost, &waiver) {
                waiver.give_up();
            }
            state.at = Some((self.clock.now(), waiver));
            state.watch_rests
        };
        if rests {
            self.watch.ring();
        }
    }

    /// Answers the frame of `value` with `result`, which the guest reads once [`Self::signal`] is
    /// told of it, after what this gives back went. `None`, and nothing written, where the session
    /// was lost, which answered it.
    fn answer(&self, value: u64, result: &RgfxVideoEncodeResult) -> Option<Out<P>> {
        let mut state = self.state.lock();
        if state.lost {
            return None;
        }
        state.at = None;
        let (_, out) = state.outs.pop_front_if(|(oldest, _)| *oldest == value)?;
        out.write_result(result);
        Some(out)
    }

    /// The encode thread let go of its encoder.
    fn end(&self) {
        {
            let mut state = self.state.lock();
            state.at = None;
            state.ended = true;
        }
        self.answered.ring();
        self.watch.ring();
    }

    /// The watch of the encode thread (the module docs), until it ends or the session is lost: the
    /// frames that lost it, answered.
    fn watch(&self) -> Option<usize> {
        // What the thread was at, by when it began, as it was seen late, and until when it has.
        let mut late: Option<(MonoTime, MonoTime)> = None;
        loop {
            let until = {
                let mut state = self.state.lock();
                if state.ended {
                    return None;
                }
                let now = self.clock.now();
                let since = state.at.as_ref().map(|(since, _)| *since);
                let until = match (since, late) {
                    (None, _) => None,
                    (Some(since), Some((seen, until))) if since == seen => {
                        if now >= until {
                            return Some(self.lose(state));
                        }
                        Some(until)
                    }
                    (Some(since), _) if now >= since.saturating_add(ENCODE_WAIT) => {
                        let until = now.saturating_add(AWAKE);
                        late = Some((since, until));
                        Some(until)
                    }
                    (Some(since), _) => Some(since.saturating_add(ENCODE_WAIT)),
                };
                state.watch_rests = until.is_none();
                until
            };
            // Past its time the thread may be at another frame, or at none.
            self.watch
                .wait_until(&*self.clock, until.unwrap_or(MonoTime::END), || {
                    let state = self.state.lock();
                    (state.ended || (state.watch_rests && state.at.is_some())).then_some(())
                });
        }
    }

    /// The session of `state` is lost: answers every frame it holds as failed, and says how many.
    fn lose(&self, mut state: MutexGuard<'_, Unanswered<P>>) -> usize {
        state.lost = true;
        let outs = std::mem::take(&mut state.outs);
        let jobs = std::mem::take(&mut state.jobs);
        let at = state.at.take();
        drop(state);
        if let Some((_, Some(waiver))) = at {
            waiver.give_up();
        }
        let (lost, last) = (outs.len(), outs.back().map(|(value, _)| *value));
        for (_, out) in &outs {
            out.write_result(&failed());
        }
        drop((outs, jobs));
        if let Some(last) = last {
            self.signal(last);
        }
        self.answered.ring();
        lost
    }
}

/// The result of a frame the hardware did not encode.
fn failed() -> RgfxVideoEncodeResult {
    RgfxVideoEncodeResult {
        status: RGFX_VIDEO_ENCODE_FAILED,
        ..RgfxVideoEncodeResult::default()
    }
}

/// The capacity of the frame `value`'s access unit, the oldest not answered.
struct Capacity<'a, P: Platform> {
    frames: &'a Frames<P>,
    value: u64,
}

impl<P: Platform> AccessUnit for Capacity<'_, P> {
    fn put(&mut self, unit: &[u8]) -> bool {
        let state = self.frames.state.lock();
        let Some((_, out)) = state.outs.front().filter(|(value, _)| *value == self.value) else {
            return false;
        };
        if unit.len() > out.capacity {
            return false;
        }
        // SAFETY: the capacity's bytes from `at` lie in the bitstream's Shared buffer's host bytes
        // (the op's check), which `out` holds until the signal, and nothing else reads or writes
        // them until then: the guest's command buffer waits for the signal, the result lies apart,
        // and a session lost meanwhile took the frame out under the lock held here.
        unsafe { std::ptr::copy_nonoverlapping(unit.as_ptr(), out.at.as_ptr::<u8>(), unit.len()) };
        true
    }
}

/// What became of a frame, which the session counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Written,
    Overflowed,
    Failed,
}

impl Outcome {
    const ALL: [Outcome; 3] = [Outcome::Written, Outcome::Overflowed, Outcome::Failed];

    fn says(self) -> &'static str {
        match self {
            Outcome::Written => "written",
            Outcome::Overflowed => "past its capacity",
            Outcome::Failed => "failed",
        }
    }
}

/// A session's counts of its frames, by [`Outcome`] (its index in [`Outcome::ALL`]), and of
/// those whose source the GPU copied out of a device cache first.
#[derive(Debug, Default)]
struct Counts {
    /// Why the last frame that failed did.
    last_failure: String,
    frames: [u64; 3],
    staged: u64,
    /// The time those copies took, all told.
    staging: Duration,
    /// The time from each encode's take to the encode thread's start on it, behind the session's
    /// earlier frames, all told.
    waited: Duration,
    /// The time the thread took over each frame, a copy of its source out of a device cache
    /// included, all told, and the longest.
    encoding: Duration,
    encoding_most: Duration,
}

impl Counts {
    /// Whether the log says a frame's failure `why`, before it is counted: the session's first
    /// [`FAILURES_LOGGED`], but a run of the same once, as each frame past an encoder that missed
    /// a deadline fails alike.
    fn is_new_failure(&mut self, why: String) -> bool {
        let is_new = self.frames[2] < FAILURES_LOGGED && why != self.last_failure;
        self.last_failure = why;
        is_new
    }

    /// What the end's line says of the frames' times; nothing where there were none.
    fn times(&self) -> String {
        let frames = u32::try_from(self.frames.iter().sum::<u64>()).unwrap_or(u32::MAX);
        if frames == 0 {
            return String::new();
        }
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let staged = u32::try_from(self.staged).unwrap_or(u32::MAX);
        let staging = match self.staging.checked_div(staged) {
            Some(each) => format!(" (the copy out of the cache {:.3} ms)", ms(each)),
            None => String::new(),
        };
        format!(
            "; {:.3} ms each to encode{staging}, {:.3} ms at most, after a wait of {:.3} ms each",
            ms(self.encoding / frames),
            ms(self.encoding_most),
            ms(self.waited / frames)
        )
    }
}

/// An encode session on a host API ([`HostEncoder`]): its frames encoded by its encode
/// thread, which signals its shared event from the host.
pub(crate) struct HostEncodeSession<P: Platform> {
    codec: u32,
    /// The backend's name, which the log lines say.
    name: &'static str,
    /// The clock the frames' times are read on.
    clock: Arc<dyn Runtime>,
    checks: Box<dyn EncodeChecks>,
    state: Mutex<State>,
    frames: Arc<Frames<P>>,
    counts: Arc<Mutex<Counts>>,
    thread: Option<standby::Running>,
}

/// The last value an encode answered, and the settings in force: the last the guest sent.
struct State {
    value: u64,
    settings: Option<RgfxVideoEncodeSettings>,
    /// The encode thread was sent no frame since the settings came: the next one carries them.
    unsent: bool,
}

/// The frames a session holds unfinished, queued for the encode thread, beside the one it
/// finishes: each holds its source and its buffers until then.
const QUEUED: usize = 2;

impl<P: Platform> HostEncodeSession<P> {
    /// A session of `codec` (`RGFX_VIDEO_CODEC_*`) on `encoder`, the backend `name`'s, its event
    /// and its copies out of device caches on `device`, its frames timed on `clock`'s clock;
    /// `None`, logged, where the device makes no shared event or no thread starts.
    pub(crate) fn new(
        device: &P::Device,
        clock: Arc<dyn Runtime>,
        codec: u32,
        name: &'static str,
        encoder: Box<dyn HostEncoder<P>>,
    ) -> Option<Self> {
        let Some(event) = device.new_shared_event() else {
            log::warn!("hardware video: {name}: no shared event for an encode session");
            return None;
        };
        let checks = encoder.checks();
        let counts = Arc::new(Mutex::new(Counts::default()));
        let stage = Stage::new(device.clone_ref());
        let frames = Arc::new(Frames::<P>::new(Arc::clone(&clock), event));
        let watched = {
            let (frames, counts) = (Arc::clone(&frames), Arc::clone(&counts));
            crate::singleton::start_waited("reims-vgpu.graphics-video-watch", move || {
                watch_frames(&frames, &counts, name);
            })
        };
        let thread = watched.and_then(|_watch| {
            let (frames, counts) = (Arc::clone(&frames), Arc::clone(&counts));
            crate::singleton::start_waited("reims-vgpu.graphics-video-encode", move || {
                encode_frames(&frames, encoder, stage, &counts, name);
            })
        });
        let thread = match thread {
            Ok(thread) => thread,
            Err(error) => {
                frames.end();
                log::warn!("hardware video: {name}: no encode thread for a session ({error})");
                return None;
            }
        };
        log::info!("hardware video: {name}: an encode session started");
        Some(Self {
            codec,
            name,
            clock,
            checks,
            state: Mutex::new(State {
                value: 0,
                settings: None,
                unsent: false,
            }),
            frames,
            counts,
            thread: Some(thread),
        })
    }
}

impl<P: Platform> GraphicsVideoSession<P> for HostEncodeSession<P> {
    fn event(&self) -> EventRef<'_, P> {
        EventRef::Shared(&self.frames.event)
    }

    fn codec(&self) -> u32 {
        self.codec
    }

    fn decode(&self, _decode: &VideoDecode<'_, P>) -> RaiseResult<Decoded> {
        Err(op_fault("a video decode on a session that encodes"))
    }

    fn encode_settings(&self, settings: &RgfxVideoEncodeSettings) -> RaiseResult<()> {
        check_settings(self.codec, settings)
            .map_err(|why| encode_fault(format_args!("its settings: {why}")))?;
        (self.checks.check(settings))
            .map_err(|why| encode_fault(format_args!("its settings: {why}")))?;
        let mut state = self.state.lock();
        state.settings = Some(*settings);
        state.unsent = true;
        Ok(())
    }

    fn encode(&self, encode: &VideoEncode<'_, P>) -> RaiseResult<u64> {
        let mut state = self.state.lock();
        let Some(settings) = state.settings else {
            return Err(encode_fault("a first encode with no settings"));
        };
        let source = Source::of(encode, &settings)?;
        let out = Out::of(encode)?;
        let frame = EncodeFrame {
            settings: state.unsent.then_some(settings),
            frame_index: encode.frame_index,
            force_keyframe: encode.force_keyframe,
            in_place: encode.in_place,
        };
        let value = state.value + 1;
        let job = Job {
            value,
            frame,
            source,
            taken: self.clock.now(),
        };
        self.frames.take(job, out);
        state.value = value;
        state.unsent = false;
        Ok(value)
    }
}

impl<P: Platform> Drop for HostEncodeSession<P> {
    fn drop(&mut self) {
        let last = self.state.lock().value;
        self.frames.state.lock().closed = true;
        self.frames.work.ring();
        let millis = u64::try_from(TEARDOWN_WAIT.as_millis()).unwrap_or(u64::MAX);
        let done = last == 0 || self.frames.event.wait_until_signaled_value(last, millis);
        // Then for its encoder's end, which the watch bounds as it does a frame.
        let ended = done
            && self.frames.answered.wait(&*self.clock, || {
                let state = self.frames.state.lock();
                (state.ended || state.lost).then_some(state.ended)
            }) == Some(true);
        let name = self.name;
        match self.thread.take() {
            Some(thread) if ended => {
                if thread.join().is_err() {
                    log::error!("hardware video: {name}: an encode session's thread panicked");
                }
            }
            // Lost, which the log said: its thread is left where it stands.
            Some(_) if done => {}
            Some(_) => log::error!(
                "hardware video: {name}: an encode session's last frame was not done within \
                 {TEARDOWN_WAIT:?}"
            ),
            None => {}
        }
        let counts = self.counts.lock();
        let frames = (Outcome::ALL.iter().zip(counts.frames))
            .filter(|(_, n)| *n > 0)
            .map(|(outcome, n)| format!("{n} {}", outcome.says()))
            .collect::<Vec<_>>();
        log::info!(
            "hardware video: {name}: an encode session ended after {last} encodes: {}; {} read \
             from a device cache{}",
            if frames.is_empty() {
                "none".to_owned()
            } else {
                frames.join(", ")
            },
            counts.staged,
            counts.times()
        );
    }
}

/// The watch of a session's encode thread ([`Frames::watch`]), which says what it lost.
fn watch_frames<P: Platform>(frames: &Frames<P>, counts: &Mutex<Counts>, name: &'static str) {
    let Some(lost) = frames.watch() else { return };
    if let Some(failed) = counts.lock().frames.last_mut() {
        *failed += lost as u64;
    }
    log::error!(
        "hardware video: {name}: an encode session's thread is at one frame, or at its encoder's end, \
         for more than {ENCODE_WAIT:?}: the session is lost, {lost} frames of it failed, and each \
         later one fails at once"
    );
}

/// The encode thread: encodes each frame, in the order taken, writes its result, and signals its
/// value.
fn encode_frames<P: Platform>(
    frames: &Frames<P>,
    mut encoder: Box<dyn HostEncoder<P>>,
    mut stage: Stage<P>,
    counts: &Mutex<Counts>,
    name: &'static str,
) {
    let clock = &*frames.clock;
    while let Some(job) = frames.next() {
        // A step of the exit gate's, as a picture's landing is (`land_pictures`).
        let Some(step) = reims_vgpu_vulkan::exit_gate::step() else {
            reims_vgpu_vulkan::exit_gate::stay()
        };
        frames.begin(&step);
        let Job {
            value,
            frame,
            source,
            taken,
        } = job;
        let began = clock.now();
        let mut out = Capacity { frames, value };
        let encoded = encode_frame(&mut *encoder, &frame, &source, &mut out, &mut stage, clock);
        let (outcome, result, staged) = match encoded {
            Ok((encoded, staged)) => {
                let outcome = if encoded.overflow {
                    Outcome::Overflowed
                } else {
                    Outcome::Written
                };
                (outcome, encoded.result(), staged)
            }
            Err(error) => {
                let said = counts.lock().is_new_failure(error.to_string());
                if said {
                    log::error!(
                        kind:% = error;
                        "hardware video: {name}: a frame was not encoded: {error}"
                    );
                }
                (Outcome::Failed, failed(), None)
            }
        };
        let took = clock.elapsed_since(began);
        let Some(out) = frames.answer(value, &result) else {
            log::warn!(
                "hardware video: {name}: the call an encode session was lost in returned after {} s",
                took.as_secs()
            );
            break;
        };
        {
            let mut counts = counts.lock();
            if let Some(i) = Outcome::ALL.iter().position(|o| *o == outcome) {
                // A session's first of each outcome; once per process at info (`kind`).
                if counts.frames[i] == 0 && outcome != Outcome::Failed {
                    log::info!(
                        kind = outcome.says();
                        "hardware video: {name}: a frame encoded, {}",
                        outcome.says()
                    );
                }
                counts.frames[i] += 1;
            }
            counts.staged += u64::from(staged.is_some());
            counts.staging += staged.unwrap_or_default();
            counts.waited += began.saturating_duration_since(taken);
            counts.encoding += took;
            counts.encoding_most = counts.encoding_most.max(took);
        }
        // The holds go, and the brackets end, before the guest may read them.
        drop((source, out));
        frames.signal(value);
    }
    // The encoder's end calls the driver, so it is a step too: none past the process' exit, which
    // frees all it holds and may join this thread.
    if let Some(step) = reims_vgpu_vulkan::exit_gate::step() {
        frames.begin(&step);
        drop(encoder);
    } else {
        std::mem::forget(encoder);
    }
    frames.end();
}

/// Encodes `frame` from `source` into `out`, and answers what came of it and, where a plane was
/// copied out of its device cache for its host bytes, how long that took on `clock`.
fn encode_frame<P: Platform>(
    encoder: &mut dyn HostEncoder<P>,
    frame: &EncodeFrame,
    source: &Source<P>,
    out: &mut dyn AccessUnit,
    stage: &mut Stage<P>,
    clock: &dyn Runtime,
) -> Result<(Encoded, Option<Duration>), BackendError> {
    let mut source = FrameSource {
        source,
        stage,
        staged: None,
        clock,
        staging: Duration::ZERO,
    };
    let encoded = encoder.encode(frame, &mut source, out)?;
    Ok((encoded, source.staged()))
}

/// The bytes a source plane takes staged out of its device cache: its rows at its pitch.
fn staged_source_len<P: Platform>(p: &OutputPlane<P>) -> u64 {
    plane_end(0, p.bytes_per_row, p.height, p.row_bytes).unwrap_or(0)
}

impl<P: Platform> Stage<P> {
    /// Copies each of `luma` and `chroma` that lies in a device cache into the staging buffer
    /// by the GPU, at its own pitch, and waits for the copy; answers where each such plane is
    /// staged.
    fn copy_out_of_caches(
        &mut self,
        luma: &OutputPlane<P>,
        chroma: &OutputPlane<P>,
    ) -> Result<Staged, BackendError> {
        if !luma.cached && !chroma.cached {
            return Ok(Staged::default());
        }
        let luma_len = luma.cached.then(|| staged_source_len(luma));
        let chroma_len = chroma.cached.then(|| staged_source_len(chroma));
        let chroma_at = (luma_len.unwrap_or(0))
            .checked_next_multiple_of(super::STAGING_ALIGNMENT)
            .ok_or("a staged plane past 2^64 bytes")?;
        let total = match chroma_len {
            Some(len) => chroma_at
                .checked_add(len)
                .ok_or("a staged plane past 2^64 bytes")?,
            None => luma_len.unwrap_or(0),
        };
        self.buffer_of(total)?;
        let staged = Staged {
            luma: luma_len.map(|_| 0),
            chroma: chroma_len.map(|_| chroma_at),
            rows: [0; 2],
        };
        self.copy_with_caches(luma, chroma, staged, false)?;
        if luma.image.is_some() || chroma.image.is_some() {
            reims_vgpu_vulkan::answer::count_measure(super::ENCODE_FILLS_FROM_PLANE_CODE);
        }
        Ok(staged)
    }
}

#[cfg(test)]
mod tests;
